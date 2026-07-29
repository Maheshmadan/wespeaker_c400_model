"""
Download VoxCeleb2 dataset from Hugging Face for speaker recognition training.

Dataset: https://huggingface.co/datasets/Reverb/voxceleb2
Full size: ~346 GB (15 split 7z audio archives)

Usage:
    python download_dataset.py --audio --parts 1   # first archive (~23 GB)
    python download_dataset.py --audio             # all 15 parts (~346 GB)
    python download_dataset.py --output D:\\data     # save to external drive
"""

import argparse
import os
import shutil
from pathlib import Path
from typing import List

from huggingface_hub import hf_hub_download, login

REPO_ID = "Reverb/voxceleb2"
AUDIO_PARTS = [f"aac.7z.{i:03d}" for i in range(1, 16)]
METADATA_FILES = ["vox2_meta.csv", "vox2_dev_txt.zip", "vox2_test_txt.zip"]


def get_free_space_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def download_metadata(output_dir: Path) -> None:
    print("Downloading metadata files...")
    for name in METADATA_FILES:
        print(f"  {name}...")
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=name,
            local_dir=str(output_dir),
        )
    print("Metadata downloaded.\n")


def download_audio(output_dir: Path, parts: List[str]) -> None:
    free_gb = get_free_space_gb(output_dir)
    print(f"Free disk space at {output_dir}: {free_gb:.1f} GB")
    print(f"Downloading {len(parts)} audio archive part(s)...")
    print("Note: full dataset is ~346 GB. Each part is roughly 20-25 GB.\n")

    for part in parts:
        print(f"Downloading {part}...")
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=part,
            local_dir=str(output_dir),
        )
        print(f"  Done: {part}")

    print("\nAudio archives downloaded.")
    print("To extract (requires 7-Zip installed):")
    print(f"  cd {output_dir}")
    print("  7z x aac.7z.001")


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if token:
        login(token=token, add_to_git_credential=False)

    parser = argparse.ArgumentParser(description="Download VoxCeleb2 from Hugging Face")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/voxceleb2"),
        help="Output directory (default: data/voxceleb2)",
    )
    parser.add_argument(
        "--parts",
        type=int,
        default=1,
        help="Number of audio parts to download (1-15). Default: 1",
    )
    parser.add_argument(
        "--audio",
        action="store_true",
        help="Download audio archives",
    )
    parser.add_argument(
        "--metadata",
        action="store_true",
        help="Download metadata (csv, txt zips)",
    )
    args = parser.parse_args()

    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.metadata or not args.audio:
        download_metadata(output_dir)

    if args.audio:
        n = min(args.parts, len(AUDIO_PARTS))
        download_audio(output_dir, AUDIO_PARTS[:n])


if __name__ == "__main__":
    main()
