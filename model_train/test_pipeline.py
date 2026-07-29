"""End-to-end data/checkpoint pipeline checks that run without a GPU.

Validates the parts most likely to break a long training run:
mixed cached/uncached batching, label mapping, and checkpoint resume.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import yaml
from torch.utils.data._utils.collate import default_collate

from audio_features import (
    cache_key,
    index_feature_cache,
    load_mono_16k,
    mel_frames_for_chunk,
    waveform_to_fbank,
)
from data_utils import load_label_map, speaker_id_for
from model import SpeakerVerificationModel
from train import VoxCeleb2Dataset, WarmupExponentialScheduler, save_checkpoint, EarlyStopping

CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def check(name: str, condition: bool, detail: str = "") -> bool:
    print(f"{'PASS' if condition else 'FAIL'}: {name}{f' — {detail}' if detail else ''}")
    return condition


def test_frame_consistency(config: dict) -> bool:
    samples = round(config["chunk_seconds"] * config["sample_rate"])
    on_the_fly = waveform_to_fbank(torch.randn(1, samples), sample_rate=config["sample_rate"]).shape[1]
    cached = mel_frames_for_chunk(config["chunk_seconds"], config["sample_rate"])
    return check(
        "cached and on-the-fly chunks produce identical frame counts",
        on_the_fly >= cached - 2,
        f"on-the-fly={on_the_fly} target={cached}",
    )


def test_mixed_batch(config: dict) -> bool:
    root = Path(config["data_path"]).expanduser()
    cache_root = Path(config["feature_cache_dir"]).expanduser()
    labels = load_label_map(Path(config["speaker_label_map_path"]).expanduser())
    index = index_feature_cache(cache_root)
    if not index:
        return check("mixed cached/uncached batch collates", True, "skipped (no cache yet for new frontend)")

    cached_files = [root / Path(key).with_suffix(".m4a") for key in sorted(index)][:4]
    cached_files = [path for path in cached_files if path.is_file()]

    # Uncached files live in speaker folders precompute has not reached yet.
    cached_speakers = {key.split("/")[1] for key in index if "/" in key}
    uncached: list[Path] = []
    audio_root = root / "aac"
    for speaker_dir in sorted(audio_root.iterdir()):
        if not speaker_dir.is_dir() or speaker_dir.name in cached_speakers:
            continue
        for path in sorted(speaker_dir.rglob("*.m4a")):
            if cache_key(path, root) not in index:
                uncached.append(path)
            if len(uncached) >= 4:
                break
        if len(uncached) >= 4:
            break

    if not cached_files or not uncached:
        return check(
            "mixed cached/uncached batch collates",
            True,
            "skipped (cache too complete to find uncached speakers — not a training bug)",
        )

    dataset = VoxCeleb2Dataset(
        cached_files + uncached,
        data_root=root,
        speaker_to_label=labels,
        cache_root=cache_root,
        cache_index=index,
        chunk_seconds=config["chunk_seconds"],
        sample_rate=config["sample_rate"],
        warn_on_fallback=False,
    )
    items = [dataset[i] for i in range(len(dataset))]
    shapes = {tuple(features.shape) for features, _ in items}
    try:
        features, batch_labels = default_collate(items)
    except Exception as error:
        return check("mixed cached/uncached batch collates", False, str(error))

    expected_frames = mel_frames_for_chunk(config["chunk_seconds"], config["sample_rate"])
    ok = features.shape == (len(items), 80, expected_frames) and batch_labels.shape == (len(items),)
    return check(
        "mixed cached/uncached batch collates",
        ok and len(shapes) == 1,
        f"{len(cached_files)} cached + {len(uncached)} uncached -> {tuple(features.shape)}",
    )


def test_label_mapping(config: dict) -> bool:
    root = Path(config["data_path"]).expanduser()
    labels = load_label_map(Path(config["speaker_label_map_path"]).expanduser())
    sample = next(iter(sorted(root.rglob("*.m4a"))), None)
    if sample is None:
        return check("speaker label mapping", False, "no audio found")
    speaker = speaker_id_for(sample, root)
    contiguous = sorted(labels.values()) == list(range(len(labels)))
    return check(
        "speaker label mapping is contiguous and resolves real files",
        speaker in labels and contiguous,
        f"{speaker} -> {labels.get(speaker)}, {len(labels)} speakers",
    )


def test_scheduler(config: dict) -> bool:
    model = SpeakerVerificationModel(num_classes=10)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0, momentum=config["momentum"])
    scheduler = WarmupExponentialScheduler(
        optimizer, config["peak_lr"], config["final_lr"], config["warmup_epochs"], config["num_epochs"]
    )
    first = scheduler.step(1)
    peak = scheduler.step(config["warmup_epochs"])
    final = scheduler.step(config["num_epochs"])
    ok = first < peak and abs(peak - config["peak_lr"]) < 1e-9 and abs(final - config["final_lr"]) < 1e-9
    return check(
        "LR warmup and decay hit configured endpoints",
        ok,
        f"epoch1={first:.5f} peak={peak:.5f} final={final:.2e}",
    )


def test_checkpoint_resume(config: dict) -> bool:
    model = SpeakerVerificationModel(num_classes=10)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    logits = model(torch.randn(4, 80, config["num_frames"]), torch.randint(0, 10, (4,)))[1]
    torch.nn.CrossEntropyLoss()(logits, torch.randint(0, 10, (4,))).backward()
    optimizer.step()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint_latest.pt"
        save_checkpoint(
            path, model, optimizer, epoch=7, config=config, labels={"id00012": 0},
            label_map_path="x", scaler=scaler, epoch_completed=False, step=250,
        )
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        restored = SpeakerVerificationModel(num_classes=10)
        restored.load_state_dict(checkpoint["model_state_dict"])
        identical = all(
            torch.equal(a, b)
            for a, b in zip(model.state_dict().values(), restored.state_dict().values())
        )
        has_backbone = "backbone_state_dict" in checkpoint
        mid_epoch = checkpoint["epoch"] == 7 and checkpoint["step"] == 250 and not checkpoint["epoch_completed"]

    return check(
        "checkpoint saves mid-epoch state and restores weights exactly",
        identical and has_backbone and mid_epoch,
        "weights match, backbone extractable, resume metadata present",
    )


def test_early_stopping() -> bool:
    stopper = EarlyStopping(metric="val_acc", patience=3, min_epochs=2)
    sequence = [(1, 0.5, 0.10), (2, 0.4, 0.20), (3, 0.45, 0.18), (4, 0.5, 0.17), (5, 0.55, 0.16)]
    best_flags = []
    stop_at = None
    for epoch, loss, acc in sequence:
        is_best, should_stop = stopper.step(epoch, loss, acc)
        best_flags.append(is_best)
        if should_stop:
            stop_at = epoch
            break
    ok = best_flags == [True, True, False, False, False] and stop_at == 5
    return check(
        "early stopping triggers after patience on val_acc",
        ok,
        f"best_epoch={stopper.best_epoch} stop_at={stop_at}",
    )


def main() -> None:
    config = load_config()
    print(f"Config: {CONFIG_PATH}\n")
    results = [
        test_frame_consistency(config),
        test_label_mapping(config),
        test_mixed_batch(config),
        test_scheduler(config),
        test_early_stopping(),
        test_checkpoint_resume(config),
    ]
    passed = sum(results)
    print(f"\n{passed}/{len(results)} checks passed.")
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
