"""Standalone ECAPA-TDNN + AAM-Softmax training entry point."""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import time
from pathlib import Path

# Default GPU 3 on node1; override with CUDA_VISIBLE_DEVICES before launch for another GPU.
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import torch
import torch.nn.functional as F
import torchaudio
import yaml
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from audio_features import (
    apply_cmn,
    apply_spec_augment,
    cache_key,
    feature_cache_path,
    index_feature_cache,
    load_feature_cache,
    load_mono_16k,
    mel_frames_for_chunk,
    save_feature_cache,
    slice_center_chunk,
    slice_random_chunk,
    waveform_to_fbank,
)
from data_utils import find_audio_files, load_label_map, save_split_manifest, speaker_id_for, split_utterances_by_speaker
from model import SpeakerVerificationModel

torch.backends.cudnn.benchmark = True

# OpenSLR RIRS_NOISES: convolve only with impulse responses, not pointsource_noises/.
RIR_SUBDIRS = ("simulated_rirs", "real_rirs_isotropic_noises")


def default_num_workers(config_value: int | None) -> int:
    if config_value is not None:
        return int(config_value)
    # Loading is audio-decode bound, so scale with cores rather than capping low.
    cpu_count = os.cpu_count() or 4
    return max(4, min(cpu_count - 4, 32))


def checkpoint_compatible(config: dict, checkpoint: dict) -> tuple[bool, str]:
    """Reject checkpoints from older model layouts (e.g. embedding_dim=256)."""
    ckpt_config = checkpoint.get("config", {})
    for key in ("architecture", "channels", "embedding_dim"):
        expected = config.get(key)
        actual = ckpt_config.get(key)
        if expected is not None and actual is not None and actual != expected:
            return False, f"{key} mismatch (checkpoint={actual!r}, config={expected!r})"
    if ckpt_config.get("architecture") is None and config.get("architecture"):
        return False, "checkpoint predates architecture tag (likely embedding_dim=256 layout)"
    state = checkpoint.get("model_state_dict", {})
    linear_key = "backbone.linear.weight"
    if linear_key in state:
        expected_embed = int(config["embedding_dim"])
        actual_embed = int(state[linear_key].shape[0])
        if actual_embed != expected_embed:
            return False, f"embedding_dim mismatch in weights ({actual_embed} vs {expected_embed})"
    return True, ""


def describe_augmentation(config: dict) -> str:
    if not config.get("augment", False):
        return "OFF (clean-only training)"
    musan = config.get("musan_path")
    rir = config.get("rir_path")
    musan_path = Path(musan).expanduser() if musan else None
    if musan_path and musan_path.is_dir():
        noise, speech, music = VoxCeleb2Dataset._categorize_musan_files(musan)
        musan_status = f"found ({len(noise)} noise, {len(speech)} speech, {len(music)} music)"
    else:
        musan_status = "missing"
    rir_path_obj = Path(rir).expanduser() if rir else None
    if rir_path_obj and rir_path_obj.is_dir():
        rir_count = len(VoxCeleb2Dataset._optional_rir_files(rir))
        rir_status = f"found ({rir_count} impulses)" if rir_count else "missing (no RIR .wav under simulated_rirs/ or real_rirs_isotropic_noises/)"
    else:
        rir_status = "missing"
    aug_prob = config.get("aug_prob", 0.6)
    speed = "ON" if config.get("speed_perturb", True) else "OFF"
    return (
        f"ON (prob={aug_prob}, MUSAN={musan_status}, RIR={rir_status}, "
        f"speed_perturb={speed})"
    )


class VoxCeleb2Dataset(Dataset):
    def __init__(
        self,
        files: list[Path],
        data_root: Path,
        speaker_to_label: dict[str, int],
        cache_root: Path | None = None,
        chunk_seconds: float = 2.0,
        sample_rate: int = 16000,
        n_mels: int = 80,
        augment: bool = False,
        aug_prob: float = 0.6,
        speed_perturb: bool = True,
        fbank_dither: float = 1.0,
        musan_path: str | None = None,
        rir_path: str | None = None,
        waveform_aug_when_cached_prob: float = 0.25,
        use_spec_augment_on_cache: bool = True,
        preload_in_memory: bool = False,
        center_chunk: bool = False,
        warn_on_fallback: bool = True,
        cache_index: set[str] | None = None,
        write_through_cache: bool = True,
    ):
        self.files = files
        self.data_root = data_root
        self.cache_root = cache_root.expanduser() if cache_root else None
        self.cache_index = cache_index
        self.speaker_to_label = speaker_to_label
        self.chunk_seconds = chunk_seconds
        self.sample_rate = sample_rate
        self.chunk_samples = round(chunk_seconds * sample_rate)
        self.chunk_frames = mel_frames_for_chunk(chunk_seconds, sample_rate)
        self.augment = augment
        self.aug_prob = aug_prob
        self.speed_perturb = speed_perturb
        self.fbank_dither = fbank_dither
        self.waveform_aug_when_cached_prob = waveform_aug_when_cached_prob
        self.use_spec_augment_on_cache = use_spec_augment_on_cache
        self.center_chunk = center_chunk
        self.warn_on_fallback = warn_on_fallback
        self.write_through_cache = write_through_cache and cache_root is not None
        self.musan_noise, self.musan_speech, self.musan_music = self._categorize_musan_files(musan_path)
        self.rir_files = self._optional_rir_files(rir_path)
        if augment and not (self.musan_noise or self.musan_speech or self.musan_music):
            print("WARNING: augment=true but MUSAN path missing or empty; noise augmentation disabled.")
        if augment and not self.rir_files:
            print("WARNING: augment=true but RIR path missing or empty; reverb augmentation disabled.")
        self._fallback_warning_count = 0
        self._memory_cache: list[torch.Tensor | None] = [None] * len(files)
        if preload_in_memory:
            self._preload_to_memory()

    @staticmethod
    def _optional_audio_files(directory: str | None) -> list[Path]:
        path = Path(directory).expanduser() if directory else None
        return find_audio_files(path) if path and path.is_dir() else []

    @staticmethod
    def _optional_rir_files(directory: str | None) -> list[Path]:
        """Load RIR wavs from an OpenSLR RIRS_NOISES tree (or a flat RIR folder)."""
        path = Path(directory).expanduser() if directory else None
        if not path or not path.is_dir():
            return []
        if any((path / subdir).is_dir() for subdir in RIR_SUBDIRS):
            files: list[Path] = []
            for subdir in RIR_SUBDIRS:
                subpath = path / subdir
                if subpath.is_dir():
                    files.extend(find_audio_files(subpath))
            return files
        return find_audio_files(path)

    @staticmethod
    def _categorize_musan_files(musan_path: str | None) -> tuple[list[Path], list[Path], list[Path]]:
        """Group MUSAN clips by category for WeSpeaker-style SNR ranges."""
        files = VoxCeleb2Dataset._optional_audio_files(musan_path)
        noise, speech, music = [], [], []
        for path in files:
            parts = {part.lower() for part in path.parts}
            if "noise" in parts:
                noise.append(path)
            elif "speech" in parts:
                speech.append(path)
            elif "music" in parts:
                music.append(path)
        return noise, speech, music

    @staticmethod
    def _musan_snr_range(path: Path) -> tuple[float, float]:
        parts = {part.lower() for part in path.parts}
        if "speech" in parts:
            return 10.0, 30.0
        if "music" in parts:
            return 5.0, 15.0
        return 0.0, 15.0

    def _pick_musan_file(self) -> Path | None:
        pools = [
            (self.musan_noise, 1.0),
            (self.musan_speech, 1.0),
            (self.musan_music, 1.0),
        ]
        available = [(pool, weight) for pool, weight in pools if pool]
        if not available:
            return None
        files, weights = zip(*available)
        pool = random.choices(files, weights=weights, k=1)[0]
        return random.choice(pool)

    def _is_cached(self, audio_path: Path) -> bool:
        if not self.cache_root:
            return False
        key = cache_key(audio_path, self.data_root)
        if self.cache_index is not None and key in self.cache_index:
            return True
        cache_path = feature_cache_path(audio_path, self.data_root, self.cache_root)
        if cache_path.is_file():
            if self.cache_index is not None:
                self.cache_index.add(key)
            return True
        return False

    def cache_coverage(self) -> tuple[int, int]:
        if not self.cache_root:
            return 0, len(self.files)
        return sum(1 for path in self.files if self._is_cached(path)), len(self.files)

    def _preload_to_memory(self) -> None:
        print(f"Preloading {len(self.files)} cached validation spectrograms into memory...")
        for index, audio_path in enumerate(self.files):
            cache_path = feature_cache_path(audio_path, self.data_root, self.cache_root)
            if not cache_path.is_file():
                raise FileNotFoundError(
                    f"Validation preload requires cached features for {audio_path}. "
                    f"Run: python model_train/precompute_features.py --val-only"
                )
            self._memory_cache[index] = load_feature_cache(cache_path)
        print("Validation feature preload complete.")

    def _warn_fallback(self, audio_path) -> None:
        if not self.warn_on_fallback:
            return
        self._fallback_warning_count += 1
        if self._fallback_warning_count <= 5:
            print(f"WARNING: on-the-fly audio decode fallback for {audio_path}")
        elif self._fallback_warning_count == 6:
            print("WARNING: additional on-the-fly decode fallbacks will not be printed individually.")

    def _chunk_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.size(1) < self.chunk_samples:
            waveform = F.pad(waveform, (0, self.chunk_samples - waveform.size(1)))
        elif waveform.size(1) > self.chunk_samples:
            start = random.randint(0, waveform.size(1) - self.chunk_samples)
            waveform = waveform[:, start : start + self.chunk_samples]
        return waveform

    def _apply_aug_transforms(self, waveform: torch.Tensor) -> torch.Tensor:
        """Speed / MUSAN / RIR transforms (caller already decided to augment this sample)."""
        if self.speed_perturb:
            speed = random.choice((0.9, 1.0, 1.1))
            if speed != 1.0:
                waveform = torchaudio.functional.resample(
                    waveform, self.sample_rate, round(self.sample_rate * speed)
                )
                waveform = self._chunk_waveform(waveform)
        has_musan = bool(self.musan_noise or self.musan_speech or self.musan_music)
        if self.rir_files and has_musan:
            use_reverb = random.randint(1, 2) == 1
        else:
            use_reverb = bool(self.rir_files)
        if use_reverb:
            rir = load_mono_16k(random.choice(self.rir_files), self.sample_rate).squeeze(0)
            rir = rir / rir.norm().clamp_min(1e-8)
            waveform = F.conv1d(waveform.unsqueeze(0), rir.flip(0).view(1, 1, -1), padding=rir.numel() - 1).squeeze(0)
            waveform = self._chunk_waveform(waveform)
        elif has_musan:
            musan_path = self._pick_musan_file()
            if musan_path is not None:
                noise = self._chunk_waveform(load_mono_16k(musan_path, self.sample_rate))
                snr_min, snr_max = self._musan_snr_range(musan_path)
                snr_db = random.uniform(snr_min, snr_max)
                noise = noise * (waveform.norm() / (noise.norm().clamp_min(1e-8) * 10 ** (snr_db / 20)))
                waveform = waveform + noise
        return waveform

    def _augment_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self.augment or random.random() > self.aug_prob:
            return waveform
        return self._apply_aug_transforms(waveform)

    def _maybe_cache_clean_features(self, audio_path: Path, waveform: torch.Tensor) -> None:
        """Save full-utterance clean fbank so later epochs can skip decode on non-augmented samples."""
        if not self.write_through_cache or self._is_cached(audio_path):
            return
        self._maybe_save_cache(audio_path, self._waveform_to_features(waveform, dither=0.0))

    def _waveform_to_features(self, waveform: torch.Tensor, dither: float) -> torch.Tensor:
        return waveform_to_fbank(waveform, sample_rate=self.sample_rate, dither=dither)

    def _load_cached_features(self, audio_path: Path) -> torch.Tensor | None:
        if not self._is_cached(audio_path):
            return None
        cache_path = feature_cache_path(audio_path, self.data_root, self.cache_root)
        try:
            return load_feature_cache(cache_path)
        except Exception as error:
            # A corrupt or partially written cache entry must not kill training.
            self._warn_fallback(f"{audio_path} (unreadable cache: {error})")
            return None

    def _features_from_audio(self, audio_path: Path, apply_augment: bool) -> torch.Tensor:
        waveform = load_mono_16k(audio_path, self.sample_rate)
        self._maybe_cache_clean_features(audio_path, waveform)
        waveform = self._chunk_waveform(waveform)
        if apply_augment:
            waveform = self._apply_aug_transforms(waveform)
        dither = self.fbank_dither if apply_augment else 0.0
        features = self._waveform_to_features(waveform, dither=dither)
        features = slice_random_chunk(features, self.chunk_frames)
        return apply_cmn(features)

    def _maybe_save_cache(self, audio_path: Path, features: torch.Tensor) -> None:
        if not self.write_through_cache:
            return
        cache_path = feature_cache_path(audio_path, self.data_root, self.cache_root)
        if cache_path.is_file():
            return
        try:
            save_feature_cache(cache_path, features)
            if self.cache_index is not None:
                self.cache_index.add(cache_key(audio_path, self.data_root))
        except OSError:
            pass

    def _load_full_mel(self, audio_path: Path) -> torch.Tensor:
        """Decode the full utterance, write-through clean cache, return fbank without CMN."""
        waveform = load_mono_16k(audio_path, self.sample_rate)
        features = self._waveform_to_features(waveform, dither=0.0)
        self._maybe_save_cache(audio_path, features)
        return features

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        audio_path = self.files[index]
        label = self.speaker_to_label[speaker_id_for(audio_path, self.data_root)]

        if self._memory_cache[index] is not None:
            features = self._memory_cache[index]
            chunk = slice_center_chunk if self.center_chunk else slice_random_chunk
            features = chunk(features, self.chunk_frames)
            return apply_cmn(features), label

        apply_augment = self.augment and not self.center_chunk and random.random() <= self.aug_prob
        if apply_augment:
            cached = self._load_cached_features(audio_path) if self.cache_root is not None else None
            use_waveform_aug = cached is None or random.random() < self.waveform_aug_when_cached_prob
            if cached is not None and self.use_spec_augment_on_cache and not use_waveform_aug:
                features = apply_spec_augment(slice_random_chunk(cached, self.chunk_frames))
                return apply_cmn(features), label
            return self._features_from_audio(audio_path, apply_augment=True), label

        features = self._load_cached_features(audio_path) if self.cache_root is not None else None
        if features is None:
            if self.cache_root is not None and not self.write_through_cache:
                self._warn_fallback(audio_path)
            if self.cache_root is not None:
                features = self._load_full_mel(audio_path)
            else:
                return self._features_from_audio(audio_path, apply_augment=False), label

        chunk = slice_center_chunk if self.center_chunk else slice_random_chunk
        features = chunk(features, self.chunk_frames)
        return apply_cmn(features), label


class MarginScheduler:
    """WeSpeaker-style ArcMargin schedule: 0 -> 0.2 between epochs 20-40."""

    def __init__(
        self,
        model: SpeakerVerificationModel,
        initial_margin: float,
        final_margin: float,
        increase_start_epoch: int,
        fix_start_epoch: int,
    ):
        self.model = model
        self.initial_margin = initial_margin
        self.final_margin = final_margin
        self.increase_start_epoch = increase_start_epoch
        self.fix_start_epoch = fix_start_epoch

    def step(self, epoch_number: int) -> float:
        if epoch_number < self.increase_start_epoch:
            margin = self.initial_margin
        elif epoch_number >= self.fix_start_epoch:
            margin = self.final_margin
        else:
            progress = (epoch_number - self.increase_start_epoch) / (
                self.fix_start_epoch - self.increase_start_epoch
            )
            margin = self.initial_margin + (self.final_margin - self.initial_margin) * progress
        self.model.aam_softmax.set_margin(margin)
        return margin


class WarmupExponentialScheduler:
    def __init__(self, optimizer, peak_lr: float, final_lr: float, warmup_epochs: int, total_epochs: int):
        if not 0 < warmup_epochs < total_epochs:
            raise ValueError("warmup_epochs must be positive and less than total_epochs.")
        self.optimizer, self.peak_lr, self.final_lr = optimizer, peak_lr, final_lr
        self.warmup_epochs, self.total_epochs = warmup_epochs, total_epochs

    def step(self, epoch_number: int):
        if epoch_number <= self.warmup_epochs:
            lr = self.peak_lr * epoch_number / self.warmup_epochs
        else:
            progress = (epoch_number - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.peak_lr * (self.final_lr / self.peak_lr) ** progress
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr


class EarlyStopping:
    """Stop when a validation metric stops improving for `patience` epochs."""

    def __init__(
        self,
        metric: str = "val_acc",
        patience: int = 10,
        min_epochs: int = 1,
    ):
        if metric not in {"val_acc", "val_loss"}:
            raise ValueError("early_stopping_metric must be 'val_acc' or 'val_loss'.")
        if patience < 1:
            raise ValueError("early_stopping_patience must be >= 1.")
        self.metric = metric
        self.patience = patience
        self.min_epochs = min_epochs
        self.best_value: float | None = None
        self.best_epoch = 0
        self.epochs_without_improvement = 0

    def _is_improvement(self, value: float) -> bool:
        if self.best_value is None:
            return True
        if self.metric == "val_acc":
            return value > self.best_value
        return value < self.best_value

    def step(self, epoch: int, val_loss: float, val_acc: float) -> tuple[bool, bool]:
        """Return (is_best, should_stop)."""
        value = val_acc if self.metric == "val_acc" else val_loss
        if self._is_improvement(value):
            self.best_value = value
            self.best_epoch = epoch
            self.epochs_without_improvement = 0
            return True, False
        self.epochs_without_improvement += 1
        should_stop = epoch >= self.min_epochs and self.epochs_without_improvement >= self.patience
        return False, should_stop

    def state_dict(self) -> dict:
        return {
            "metric": self.metric,
            "patience": self.patience,
            "min_epochs": self.min_epochs,
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "epochs_without_improvement": self.epochs_without_improvement,
        }

    def load_state_dict(self, payload: dict) -> None:
        self.metric = payload.get("metric", self.metric)
        self.patience = int(payload.get("patience", self.patience))
        self.min_epochs = int(payload.get("min_epochs", self.min_epochs))
        self.best_value = payload.get("best_value")
        self.best_epoch = int(payload.get("best_epoch", 0))
        self.epochs_without_improvement = int(payload.get("epochs_without_improvement", 0))


def build_dataloader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, prefetch_factor: int):
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": True,
        "drop_last": shuffle,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(dataset, **loader_kwargs)


@torch.no_grad()
def evaluate(model, loader, criterion, device, max_batches: int | None = None):
    model.eval()
    total_loss = total_correct = total = 0
    for batch_index, (features, labels) in enumerate(loader, start=1):
        features, labels = features.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with autocast("cuda"):
            _, logits = model(features, labels)
            loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
        if max_batches and batch_index >= max_batches:
            break
    return total_loss / max(total, 1), total_correct / max(total, 1)


def train_step(model, features, labels, criterion, optimizer, scaler: GradScaler):
    optimizer.zero_grad(set_to_none=True)
    with autocast("cuda"):
        _, logits = model(features, labels)
        loss = criterion(logits, labels)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss, logits


def profile_pipeline(
    model,
    optimizer,
    train_loader,
    dataset: VoxCeleb2Dataset,
    device,
    criterion,
    scaler: GradScaler,
    steps_per_epoch: int,
    label: str,
):
    model.train()
    iterator = iter(train_loader)

    data_start = time.perf_counter()
    features, labels = next(iterator)
    data_seconds = time.perf_counter() - data_start

    features = features.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    compute_start = time.perf_counter()
    train_step(model, features, labels, criterion, optimizer, scaler)
    if device.type == "cuda":
        torch.cuda.synchronize()
    compute_seconds = time.perf_counter() - compute_start

    sample_start = time.perf_counter()
    dataset[0]
    single_sample_seconds = time.perf_counter() - sample_start

    total_step_seconds = data_seconds + compute_seconds
    print(f"\n=== Profiling ({label}) ===")
    print(f"single __getitem__: {single_sample_seconds:.3f}s")
    print(f"DataLoader batch fetch: {data_seconds:.3f}s")
    print(f"forward+backward+optimizer (AMP): {compute_seconds:.3f}s")
    print(f"estimated train step: {total_step_seconds:.3f}s")
    print(f"estimated epoch ({steps_per_epoch} steps): {total_step_seconds * steps_per_epoch / 3600:.2f} hours")
    return data_seconds, compute_seconds, total_step_seconds


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    config,
    labels,
    label_map_path,
    scaler: GradScaler,
    epoch_completed: bool,
    step: int = 0,
    early_stopping: EarlyStopping | None = None,
):
    payload = {
        "epoch": epoch,
        "step": step,
        "epoch_completed": epoch_completed,
        "model_state_dict": model.state_dict(),
        "backbone_state_dict": model.backbone.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": config,
        "speaker_to_label": labels,
        "speaker_label_map_path": str(label_map_path),
    }
    if early_stopping is not None:
        payload["early_stopping"] = early_stopping.state_dict()
    path = Path(path)
    # Atomic replace keeps the previous checkpoint valid if the process dies mid-write.
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--resume", default=None, help="Path to a checkpoint saved by this script.")
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="Resume from checkpoints/checkpoint_latest.pt when it exists.",
    )
    parser.add_argument("--profile-only", action="store_true", help="Profile one step and exit.")
    parser.add_argument("--max-steps", type=int, default=None, help="Stop each epoch after N steps (smoke tests).")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader worker count from config.")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Training requires CUDA_VISIBLE_DEVICES=3 mapped to cuda:0.")
    device = torch.device("cuda:0")
    root = Path(config["data_path"]).expanduser()
    cache_root = Path(config["feature_cache_dir"]).expanduser()
    split_manifest = Path(config["split_manifest_path"]).expanduser()
    speaker_to_label = load_label_map(Path(config["speaker_label_map_path"]).expanduser())

    if split_manifest.is_file():
        print(f"Loading train/val split from {split_manifest}")
        with split_manifest.open("r", encoding="utf-8") as handle:
            split = json.load(handle)
        train_files = [root / rel for rel in split["train_files"]]
        val_files = [root / rel for rel in split["val_files"]]
    else:
        print("Split manifest missing; scanning audio tree once to build it (this can take 10-30 minutes)...")
        files = find_audio_files(root)
        if not files:
            raise FileNotFoundError(
                f"No extracted audio found below {root}. Extract VoxCeleb2 first; archive files alone cannot be loaded."
            )
        discovered_speakers = {speaker_id_for(path, root) for path in files}
        missing_speakers = discovered_speakers.difference(speaker_to_label)
        if missing_speakers:
            raise ValueError(
                f"Label map is missing {len(missing_speakers)} discovered speakers. "
                "Run model_train/prepare_data.py to update it."
            )
        train_files, val_files = split_utterances_by_speaker(
            files, root, config["validation_fraction"], config["seed"]
        )
        save_split_manifest(split_manifest, root, train_files, val_files)
        print(f"Saved split manifest to {split_manifest}")

    num_classes = config.get("num_classes") or len(speaker_to_label)
    if num_classes != len(speaker_to_label):
        raise ValueError(f"num_classes ({num_classes}) differs from detected speakers ({len(speaker_to_label)}).")

    print("Indexing feature cache...")
    cache_index = index_feature_cache(cache_root)
    print(f"Feature cache entries on disk: {len(cache_index)}")

    if config.get("train_cached_only", False):
        before = len(train_files)
        train_files = [path for path in train_files if cache_key(path, root) in cache_index]
        print(
            f"train_cached_only: using {len(train_files)}/{before} train files with cached fbank "
            f"({before - len(train_files)} uncached skipped — run precompute to add them)"
        )
        if not train_files:
            raise RuntimeError("train_cached_only is set but no cached train files were found.")

    dataset_options = dict(
        data_root=root,
        speaker_to_label=speaker_to_label,
        cache_root=cache_root,
        cache_index=cache_index,
        chunk_seconds=config["chunk_seconds"],
        sample_rate=config["sample_rate"],
        n_mels=80,
        aug_prob=config.get("aug_prob", 0.6),
        speed_perturb=config.get("speed_perturb", True),
        fbank_dither=config.get("fbank_dither", 1.0),
        musan_path=config.get("musan_path"),
        rir_path=config.get("rir_path"),
        waveform_aug_when_cached_prob=config.get("waveform_aug_when_cached_prob", 0.25),
        use_spec_augment_on_cache=config.get("use_spec_augment_on_cache", True),
        write_through_cache=config.get("cache_on_load", True),
    )
    train_set = VoxCeleb2Dataset(train_files, augment=config["augment"], warn_on_fallback=True, **dataset_options)
    val_cached_count = sum(1 for path in val_files if cache_key(path, root) in cache_index)
    preload_val = config.get("preload_val_features", True) and val_cached_count == len(val_files)
    if config.get("preload_val_features", True) and not preload_val:
        print(
            f"Validation preload skipped: only {val_cached_count}/{len(val_files)} val features cached. "
            "Run: python model_train/precompute_features.py --val-only"
        )
    val_set = VoxCeleb2Dataset(
        val_files,
        augment=False,
        center_chunk=True,
        preload_in_memory=preload_val,
        warn_on_fallback=True,
        **dataset_options,
    )
    train_cached, train_total = train_set.cache_coverage()
    val_cached, val_total = val_set.cache_coverage()
    num_workers = args.num_workers if args.num_workers is not None else default_num_workers(config.get("num_workers"))
    prefetch_factor = int(config.get("prefetch_factor", 4))

    train_loader = build_dataloader(
        train_set, config["batch_size"], shuffle=True, num_workers=num_workers, prefetch_factor=prefetch_factor
    )
    val_loader = build_dataloader(
        val_set, config["batch_size"], shuffle=False, num_workers=num_workers, prefetch_factor=prefetch_factor
    )
    steps_per_epoch = len(train_loader)

    model = SpeakerVerificationModel(
        num_classes=num_classes,
        channels=config["channels"],
        embedding_dim=config["embedding_dim"],
        attention_channels=config["attention_channels"],
        res2net_scale=config["res2net_scale"],
        global_context_att=config.get("global_context_att", True),
    ).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.0,
        momentum=config["momentum"],
        weight_decay=config.get("weight_decay", 0.0001),
        nesterov=config.get("nesterov", True),
    )
    scheduler = WarmupExponentialScheduler(
        optimizer, config["peak_lr"], config["final_lr"], config["warmup_epochs"], config["num_epochs"]
    )
    margin_scheduler = MarginScheduler(
        model,
        initial_margin=config.get("margin_initial", 0.0),
        final_margin=config.get("margin_final", 0.2),
        increase_start_epoch=config.get("margin_increase_start_epoch", 20),
        fix_start_epoch=config.get("margin_fix_start_epoch", 40),
    )
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler("cuda")
    checkpoint_dir = Path(config["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest_path = checkpoint_dir / "checkpoint_latest.pt"
    best_path = checkpoint_dir / "checkpoint_best.pt"
    start_epoch = 1
    early_stopping = None
    if config.get("early_stopping", False):
        early_stopping = EarlyStopping(
            metric=config.get("early_stopping_metric", "val_acc"),
            patience=int(config.get("early_stopping_patience", 10)),
            min_epochs=int(config.get("early_stopping_min_epochs", 1)),
        )

    resume_path = args.resume
    if resume_path is None and args.auto_resume and latest_path.is_file():
        resume_path = latest_path
        print(f"Auto-resuming from {latest_path}")
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        compatible, reason = checkpoint_compatible(config, checkpoint)
        if not compatible:
            raise ValueError(
                f"Cannot resume from {resume_path}: {reason}. "
                "Start a fresh run (new checkpoint_dir) or pass a compatible checkpoint via --resume."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        saved_epoch = checkpoint["epoch"]
        # A mid-epoch checkpoint keeps every applied weight update; the interrupted
        # epoch simply restarts with a fresh shuffle instead of losing that work.
        if checkpoint.get("epoch_completed", True):
            start_epoch = saved_epoch + 1
            print(f"Resumed after completed epoch {saved_epoch}; starting epoch {start_epoch}.")
        else:
            start_epoch = saved_epoch
            print(
                f"Resumed from mid-epoch checkpoint (epoch {saved_epoch}, "
                f"step {checkpoint.get('step', 0)}); restarting epoch {saved_epoch}."
            )
        if early_stopping is not None and "early_stopping" in checkpoint:
            early_stopping.load_state_dict(checkpoint["early_stopping"])

    print(f"Detected {num_classes} speakers; train={len(train_set)}, val={len(val_set)}.")
    print(f"Augmentation: {describe_augmentation(config)}")
    print(f"Feature cache: train {train_cached}/{train_total}, val {val_cached}/{val_total} at {cache_root}")
    if config.get("cache_on_load", True):
        if config.get("augment", False):
            aug_prob = config.get("aug_prob", 0.6)
            spec_on_cache = config.get("use_spec_augment_on_cache", True)
            wf_cached = config.get("waveform_aug_when_cached_prob", 0.25)
            print(
                f"Hybrid cache: ON — {(1 - aug_prob) * 100:.0f}% clean from cache; "
                f"{aug_prob * 100:.0f}% augmented "
                f"({'SpecAug on cached fbank' if spec_on_cache else 'always decode'}, "
                f"MUSAN/RIR on {wf_cached * 100:.0f}% of cached aug). "
                "First decode per file is saved to cache."
            )
        else:
            print(
                "Feature cache: ON — each first-time decode saves full log-fbank to disk; "
                "later epochs reuse cached files automatically."
            )
    print(
        f"DataLoader: batch_size={config['batch_size']} num_workers={num_workers} "
        f"prefetch_factor={prefetch_factor} pin_memory=True persistent_workers={num_workers > 0}"
    )
    print(f"Batch size {config['batch_size']} is single-GPU (the paper used global batch size 512 across 4 GPUs).")
    if early_stopping is not None:
        print(
            f"Early stopping: ON — monitor {early_stopping.metric}, patience={early_stopping.patience}, "
            f"min_epochs={early_stopping.min_epochs}, best checkpoint -> {best_path.name}"
        )
    else:
        print(f"Early stopping: OFF — will run all {config['num_epochs']} epochs unless stopped manually.")

    if args.profile_only:
        if train_cached < train_total:
            baseline_options = {**dataset_options, "cache_root": None, "cache_index": None}
            baseline_set = VoxCeleb2Dataset(
                train_files[:1], augment=False, warn_on_fallback=False, **baseline_options
            )
            start = time.perf_counter()
            baseline_set[0]
            print(f"\nBaseline on-the-fly single sample decode+mel: {time.perf_counter() - start:.3f}s")
        profile_pipeline(
            model,
            optimizer,
            train_loader,
            train_set,
            device,
            criterion,
            scaler,
            steps_per_epoch,
            label="current pipeline",
        )
        return

    save_every_steps = int(config.get("save_every_steps", 500))
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        if interrupted:
            # Second signal: exit immediately (DataLoader workers may block graceful shutdown).
            raise SystemExit(0)
        interrupted = True
        print("\nInterrupt received: saving checkpoint after the current step, then exiting.", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    for epoch in range(start_epoch, config["num_epochs"] + 1):
        lr = scheduler.step(epoch)
        margin = margin_scheduler.step(epoch)
        model.train()
        running_loss = running_correct = running_count = 0
        epoch_start = time.perf_counter()
        step = 0
        stopped_early = False
        print(f"epoch {epoch:03d}: starting training ({steps_per_epoch} steps)...", flush=True)
        for step, (features, labels) in enumerate(train_loader, start=1):
            features, labels = features.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            loss, logits = train_step(model, features, labels, criterion, optimizer, scaler)
            running_loss += loss.item() * labels.size(0)
            running_correct += (logits.argmax(dim=1) == labels).sum().item()
            running_count += labels.size(0)
            if step == 1 or step % config["log_every_steps"] == 0:
                elapsed = time.perf_counter() - epoch_start
                steps_per_sec = step / max(elapsed, 1e-6)
                eta_hours = (steps_per_epoch - step) / max(steps_per_sec, 1e-6) / 3600
                print(
                    f"epoch {epoch:03d} step {step:05d}/{steps_per_epoch}: lr={lr:.6g} margin={margin:.4f} "
                    f"loss={running_loss/running_count:.4f} acc={running_correct/running_count:.4f} "
                    f"({steps_per_sec:.2f} steps/s, ETA {eta_hours:.2f}h)"
                )
            if step % save_every_steps == 0:
                save_checkpoint(
                    latest_path, model, optimizer, epoch, config, speaker_to_label,
                    config["speaker_label_map_path"], scaler, epoch_completed=False, step=step,
                )
            if interrupted or (args.max_steps and step >= args.max_steps):
                save_checkpoint(
                    latest_path, model, optimizer, epoch, config, speaker_to_label,
                    config["speaker_label_map_path"], scaler, epoch_completed=False, step=step,
                )
                print(f"Stopped at epoch {epoch} step {step}. Checkpoint: {latest_path}")
                if interrupted:
                    return
                stopped_early = True
                break

        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device, max_batches=2 if args.max_steps else None
        )
        train_loss, train_acc = running_loss / max(running_count, 1), running_correct / max(running_count, 1)
        epoch_hours = (time.perf_counter() - epoch_start) / 3600
        print(
            f"epoch {epoch:03d} complete in {epoch_hours:.2f}h: "
            f"train loss={train_loss:.4f} acc={train_acc:.4f}; "
            f"val loss={val_loss:.4f} acc={val_acc:.4f}"
        )
        cache_count = len(index_feature_cache(cache_root))
        print(f"Feature cache on disk: {cache_count} files")
        epoch_completed = not stopped_early

        is_best = False
        stop_for_plateau = False
        if early_stopping is not None:
            is_best, stop_for_plateau = early_stopping.step(epoch, val_loss, val_acc)
            if is_best:
                save_checkpoint(
                    best_path, model, optimizer, epoch, config, speaker_to_label,
                    config["speaker_label_map_path"], scaler, epoch_completed=True, step=step,
                    early_stopping=early_stopping,
                )
                torch.save(model.backbone.state_dict(), checkpoint_dir / "backbone_best.pt")
                print(
                    f"New best {early_stopping.metric}={early_stopping.best_value:.4f} "
                    f"at epoch {epoch} -> saved {best_path.name} and backbone_best.pt"
                )
            elif stop_for_plateau:
                print(
                    f"Early stopping at epoch {epoch}: no {early_stopping.metric} improvement for "
                    f"{early_stopping.patience} epochs (best={early_stopping.best_value:.4f} "
                    f"at epoch {early_stopping.best_epoch}). Use {best_path.name} for review."
                )

        save_checkpoint(
            checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pt",
            model, optimizer, epoch, config, speaker_to_label,
            config["speaker_label_map_path"], scaler, epoch_completed=epoch_completed, step=step,
            early_stopping=early_stopping,
        )
        save_checkpoint(
            latest_path, model, optimizer, epoch, config, speaker_to_label,
            config["speaker_label_map_path"], scaler, epoch_completed=epoch_completed, step=step,
            early_stopping=early_stopping,
        )
        torch.save(model.backbone.state_dict(), checkpoint_dir / f"backbone_epoch_{epoch:03d}.pt")
        if stop_for_plateau:
            return
        if args.max_steps:
            print("max-steps smoke test finished.")
            return


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        raise
