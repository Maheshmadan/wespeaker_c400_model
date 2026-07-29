"""Evaluate speaker-verification EER from a saved checkpoint (runs alongside training).

Example (training on GPU 3, EER on GPU 2):
  CUDA_VISIBLE_DEVICES=2 python model_train/eval_eer.py \\
    --checkpoint model_train/checkpoints_wespeaker_c400/checkpoint_best.pt

Example (CPU — no GPU contention):
  python model_train/eval_eer.py --device cpu --max-utterances 2000
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from audio_features import (
    cache_key,
    feature_cache_path,
    index_feature_cache,
    load_feature_cache,
    mel_frames_for_chunk,
    slice_center_chunk,
)
from data_utils import load_label_map, speaker_id_for
from model import ECAPA_TDNN


class ValEmbeddingDataset(Dataset):
    def __init__(
        self,
        files: list[Path],
        data_root: Path,
        cache_root: Path,
        cache_index: set[str],
        chunk_seconds: float,
        sample_rate: int,
    ):
        self.files = files
        self.data_root = data_root
        self.cache_root = cache_root
        self.cache_index = cache_index
        self.chunk_frames = mel_frames_for_chunk(chunk_seconds, sample_rate)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        audio_path = self.files[index]
        speaker = speaker_id_for(audio_path, self.data_root)
        key = cache_key(audio_path, self.data_root)
        if key not in self.cache_index:
            raise FileNotFoundError(f"Missing cached feature for {audio_path}. Run precompute or use cached val files.")
        features = load_feature_cache(feature_cache_path(audio_path, self.data_root, self.cache_root))
        features = slice_center_chunk(features, self.chunk_frames)
        return features, speaker


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Return (eer_fraction, eer_threshold). labels: 1=target, 0=non-target."""
    if scores.size == 0:
        return float("nan"), float("nan")
    tar_count = int(np.sum(labels == 1))
    non_tar_count = int(np.sum(labels == 0))
    if tar_count == 0 or non_tar_count == 0:
        return float("nan"), float("nan")

    thresholds = np.sort(np.unique(scores))
    best_index = 0
    best_distance = float("inf")
    for index, threshold in enumerate(thresholds):
        frr = np.sum((labels == 1) & (scores < threshold)) / tar_count
        far = np.sum((labels == 0) & (scores >= threshold)) / non_tar_count
        distance = abs(far - frr)
        if distance < best_distance:
            best_distance = distance
            best_index = index
    threshold = float(thresholds[best_index])
    frr = np.sum((labels == 1) & (scores < threshold)) / tar_count
    far = np.sum((labels == 0) & (scores >= threshold)) / non_tar_count
    return float((far + frr) / 2.0), threshold


def build_trials(
    speaker_to_indices: dict[str, list[int]],
    num_trials: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (index_pairs[N,2], labels[N]) where label 1=same speaker."""
    speakers = [speaker for speaker, indices in speaker_to_indices.items() if len(indices) >= 2]
    if len(speakers) < 2:
        raise ValueError("Need at least two speakers with two or more validation utterances.")

    rng = random.Random(seed)
    pairs: list[tuple[int, int]] = []
    labels: list[int] = []
    num_targets = num_trials // 2
    num_nontargets = num_trials - num_targets

    for _ in range(num_targets):
        speaker = rng.choice(speakers)
        left, right = rng.sample(speaker_to_indices[speaker], 2)
        pairs.append((left, right))
        labels.append(1)

    all_speakers = list(speaker_to_indices.keys())
    for _ in range(num_nontargets):
        speaker_a, speaker_b = rng.sample(all_speakers, 2)
        left = rng.choice(speaker_to_indices[speaker_a])
        right = rng.choice(speaker_to_indices[speaker_b])
        pairs.append((left, right))
        labels.append(0)

    pair_array = np.asarray(pairs, dtype=np.int64)
    label_array = np.asarray(labels, dtype=np.int64)
    order = list(range(len(labels)))
    rng.shuffle(order)
    order_array = np.asarray(order, dtype=np.int64)
    return pair_array[order_array], label_array[order_array]


@torch.no_grad()
def extract_embeddings(
    backbone: ECAPA_TDNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, list[str]]:
    embeddings: list[np.ndarray] = []
    speakers: list[str] = []
    backbone.eval()
    for features, batch_speakers in loader:
        features = features.to(device, non_blocking=True)
        batch_embeddings = backbone(features)
        batch_embeddings = torch.nn.functional.normalize(batch_embeddings, dim=1)
        embeddings.append(batch_embeddings.cpu().numpy())
        speakers.extend(batch_speakers)
    return np.concatenate(embeddings, axis=0), speakers


def load_backbone(checkpoint_path: Path, config: dict, device: torch.device) -> tuple[ECAPA_TDNN, int | None]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "backbone_state_dict" in checkpoint:
        backbone_state = checkpoint["backbone_state_dict"]
        epoch = int(checkpoint["epoch"]) if "epoch" in checkpoint else None
    else:
        backbone_state = checkpoint
        epoch = None

    backbone = ECAPA_TDNN(
        channels=config["channels"],
        embedding_dim=config["embedding_dim"],
        attention_channels=config["attention_channels"],
        res2net_scale=config["res2net_scale"],
        global_context_att=config.get("global_context_att", True),
    ).to(device)
    backbone.load_state_dict(backbone_state)
    backbone.eval()
    return backbone, epoch


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute speaker-verification EER on the validation split.")
    parser.add_argument("--config", default=Path(__file__).with_name("config.yaml"))
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="train.py checkpoint (.pt). Defaults to checkpoint_best.pt in config checkpoint_dir.",
    )
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-utterances", type=int, default=5000, help="Cap val utterances for faster side-by-side eval.")
    parser.add_argument("--num-trials", type=int, default=20000, help="Verification trial pairs (half target, half non-target).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    checkpoint_path = Path(
        args.checkpoint or Path(config["checkpoint_dir"]).expanduser() / "checkpoint_best.pt"
    ).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda:0" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        print("WARNING: CUDA requested but unavailable; using CPU.")

    data_root = Path(config["data_path"]).expanduser()
    cache_root = Path(config["feature_cache_dir"]).expanduser()
    split_manifest = Path(config["split_manifest_path"]).expanduser()
    load_label_map(Path(config["speaker_label_map_path"]).expanduser())

    with split_manifest.open("r", encoding="utf-8") as handle:
        split = json.load(handle)
    val_files = [data_root / rel for rel in split["val_files"]]

    cache_index = index_feature_cache(cache_root)
    val_files = [path for path in val_files if cache_key(path, data_root) in cache_index]
    if not val_files:
        raise RuntimeError("No cached validation utterances found. Run: python model_train/precompute_features.py --val-only")

    rng = random.Random(args.seed)
    rng.shuffle(val_files)
    if args.max_utterances is not None:
        val_files = val_files[: args.max_utterances]

    dataset = ValEmbeddingDataset(
        val_files,
        data_root=data_root,
        cache_root=cache_root,
        cache_index=cache_index,
        chunk_seconds=config["chunk_seconds"],
        sample_rate=config["sample_rate"],
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}")
    print(f"Validation utterances (cached): {len(val_files)}")
    backbone, epoch = load_backbone(checkpoint_path, config, device)
    embeddings, speakers = extract_embeddings(backbone, loader, device)

    speaker_to_indices: dict[str, list[int]] = defaultdict(list)
    for index, speaker in enumerate(speakers):
        speaker_to_indices[speaker].append(index)

    pair_indices, labels = build_trials(speaker_to_indices, args.num_trials, args.seed)
    left = embeddings[pair_indices[:, 0]]
    right = embeddings[pair_indices[:, 1]]
    scores = np.sum(left * right, axis=1)
    eer, threshold = compute_eer(scores, labels)

    print("")
    print("=== EER evaluation ===")
    if epoch is not None:
        print(f"epoch: {epoch}")
    print(f"trials: {len(labels)} ({int(labels.sum())} target, {int(len(labels) - labels.sum())} non-target)")
    print(f"EER: {eer * 100:.2f}%")
    print(f"threshold (cosine): {threshold:.4f}")
    print("lower EER is better")


if __name__ == "__main__":
    main()
