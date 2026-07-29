"""Shared VoxCeleb2 discovery and stable label-mapping helpers."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path


AUDIO_EXTENSIONS = {".wav", ".flac", ".m4a", ".aac", ".mp3", ".ogg"}


def find_audio_files(data_root: Path) -> list[Path]:
    return sorted(path for path in data_root.rglob("*") if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS)


def speaker_id_for(path: Path, data_root: Path) -> str:
    """Return the original VoxCeleb speaker ID without changing its text value."""
    relative = path.relative_to(data_root)
    if len(relative.parts) < 2:
        raise ValueError(f"Audio file does not have a speaker parent directory: {path}")
    for directory in relative.parts[:-1]:
        if re.fullmatch(r"id\d+", directory):
            return directory
    return relative.parts[0]


def load_or_update_label_map(mapping_path: Path, speaker_ids: set[str]) -> dict[str, int]:
    """Preserve existing IDs and append newly discovered speaker IDs deterministically."""
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    if mapping_path.exists():
        with mapping_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        mapping = {speaker: int(index) for speaker, index in payload["speaker_id_to_label"].items()}
        expected = list(range(len(mapping)))
        if sorted(mapping.values()) != expected:
            raise ValueError(f"Invalid non-contiguous label indices in {mapping_path}.")
    else:
        mapping = {}

    for speaker_id in sorted(speaker_ids):
        if speaker_id not in mapping:
            mapping[speaker_id] = len(mapping)

    ordered_ids = [speaker for speaker, _ in sorted(mapping.items(), key=lambda item: item[1])]
    payload = {
        "format": "voxceleb2-speaker-label-map-v1",
        "label_index_to_speaker_id": ordered_ids,
        "speaker_id_to_label": mapping,
    }
    with mapping_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return mapping


def load_label_map(mapping_path: Path) -> dict[str, int]:
    if not mapping_path.is_file():
        raise FileNotFoundError(
            f"Speaker label map not found at {mapping_path}. Run model_train/prepare_data.py first."
        )
    with mapping_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    mapping = {speaker: int(index) for speaker, index in payload["speaker_id_to_label"].items()}
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError(f"Invalid non-contiguous label indices in {mapping_path}.")
    return mapping


def split_utterances_by_speaker(files: list[Path], root: Path, val_fraction: float, seed: int):
    by_speaker: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        by_speaker[speaker_id_for(path, root)].append(path)
    rng = random.Random(seed)
    train, validation = [], []
    for paths in by_speaker.values():
        rng.shuffle(paths)
        val_count = min(len(paths) - 1, max(1, round(len(paths) * val_fraction))) if len(paths) > 1 else 0
        validation.extend(paths[:val_count])
        train.extend(paths[val_count:])
    return train, validation


def save_split_manifest(path: Path, data_root: Path, train_files: list[Path], val_files: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "train_files": [str(file.relative_to(data_root)) for file in train_files],
        "val_files": [str(file.relative_to(data_root)) for file in val_files],
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle)
        handle.write("\n")
