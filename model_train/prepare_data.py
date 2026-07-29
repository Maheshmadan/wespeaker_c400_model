"""Extract VoxCeleb2 AAC archives and create a stable training label manifest."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import av
import yaml

from data_utils import find_audio_files, load_or_update_label_map, speaker_id_for


def archive_volumes(root: Path) -> list[Path]:
    return sorted(path for path in root.glob("aac.7z.*") if path.is_file())


def check_storage(root: Path, archives: list[Path], minimum_free_gb: float) -> None:
    minimum_bytes = int(minimum_free_gb * 1024**3)
    available_bytes = shutil.disk_usage(root).free
    if available_bytes < minimum_bytes:
        raise RuntimeError(
            f"Only {available_bytes / 1024**3:.1f} GiB free at {root}; "
            f"need at least {minimum_free_gb:.1f} GiB before extracting."
        )
    print(
        f"Archive volumes: {len(archives)} ({sum(path.stat().st_size for path in archives) / 1024**3:.1f} GiB); "
        f"free space: {available_bytes / 1024**3:.1f} GiB."
    )


def extract_archives(root: Path, archives: list[Path]) -> None:
    if not archives:
        raise FileNotFoundError(f"No aac.7z.* volumes found in {root}.")
    expected_names = [f"aac.7z.{number:03d}" for number in range(1, len(archives) + 1)]
    if [path.name for path in archives] != expected_names:
        raise RuntimeError(f"Archive volumes are incomplete or misnumbered: {[path.name for path in archives]}")
    try:
        import multivolumefile
        import py7zr
    except ImportError as error:
        raise RuntimeError(
            "py7zr is required for extraction. Install it in venv311 with "
            "`python -m pip install py7zr` and rerun this command."
        ) from error

    print(f"Extracting {archives[0].name} and its {len(archives) - 1} continuation volumes into {root}...")
    # multivolumefile expects the shared basename and discovers <basename>.001, etc.
    with multivolumefile.open(str(archives[0].with_suffix("")), mode="rb") as source:
        with py7zr.SevenZipFile(source, mode="r") as archive:
            archive.extractall(path=root)


def inspect_and_write_manifest(root: Path, mapping_path: Path, manifest_path: Path) -> None:
    files = find_audio_files(root)
    if not files:
        raise FileNotFoundError(f"Extraction completed but no supported audio files were found in {root}.")
    speaker_ids = {speaker_id_for(path, root) for path in files}
    mapping = load_or_update_label_map(mapping_path, speaker_ids)
    unmapped = speaker_ids.difference(mapping)
    if unmapped:
        raise RuntimeError(f"Speaker IDs missing from label mapping: {sorted(unmapped)[:5]}")

    extension_counts = Counter(path.suffix.lower() for path in files)
    samples = []
    for path in files[:3]:
        try:
            with av.open(str(path)) as container:
                stream = container.streams.audio[0]
                sample_rate = int(stream.rate)
                num_channels = int(stream.channels)
                num_frames = int(stream.frames or 0)
            samples.append(
                {
                    "path": str(path.relative_to(root)),
                    "sample_rate": sample_rate,
                    "num_frames": num_frames,
                    "num_channels": num_channels,
                }
            )
        except Exception as error:  # Preserve the manifest while clearly exposing unreadable files.
            samples.append({"path": str(path.relative_to(root)), "inspection_error": str(error)})

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "voxceleb2-training-manifest-v1",
        "data_root": str(root.resolve()),
        "audio_file_count": len(files),
        "speaker_count": len(speaker_ids),
        "extensions": dict(sorted(extension_counts.items())),
        "speaker_label_map": str(mapping_path.resolve()),
        "samples": samples,
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"Prepared {len(files)} files from {len(speaker_ids)} speakers.")
    print(f"Stable raw speaker-ID mapping: {mapping_path}")
    print(f"Training manifest: {manifest_path}")
    for sample in samples:
        print(f"Sample: {sample}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=Path(__file__).with_name("config.yaml"))
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract split aac.7z volumes when no audio files are present.",
    )
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    root = Path(config["data_path"]).expanduser()
    mapping_path = Path(config["speaker_label_map_path"]).expanduser()
    manifest_path = Path(config["data_manifest_path"]).expanduser()
    files = find_audio_files(root)
    if not files:
        if not args.extract:
            raise FileNotFoundError(
                f"No extracted audio in {root}. Rerun with --extract to unpack the aac.7z volumes."
            )
        archives = archive_volumes(root)
        check_storage(root, archives, config["minimum_free_gb"])
        extract_archives(root, archives)
    inspect_and_write_manifest(root, mapping_path, manifest_path)


if __name__ == "__main__":
    main()
