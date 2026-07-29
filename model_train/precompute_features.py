"""One-time parallel log-Mel feature precomputation for VoxCeleb2 utterances."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

from audio_features import (
    cache_key,
    feature_cache_path,
    index_feature_cache,
    load_mono_16k,
    save_feature_cache,
    waveform_to_fbank,
)
from data_utils import find_audio_files, save_split_manifest, split_utterances_by_speaker


def default_workers(config_value: int | None) -> int:
    if config_value is not None:
        return max(1, int(config_value))
    cpu_count = os.cpu_count() or 4
    return max(4, min(cpu_count - 4, 56))


def precompute_one(audio_path: str, data_root: str, cache_root: str, sample_rate: int) -> str:
    path = Path(audio_path)
    root = Path(data_root)
    cache = Path(cache_root)
    cache_path = feature_cache_path(path, root, cache)
    if cache_path.is_file():
        return "skipped"
    try:
        waveform = load_mono_16k(path, sample_rate=sample_rate)
        features = waveform_to_fbank(waveform, sample_rate=sample_rate, dither=0.0)
        if cache_path.is_file():
            return "skipped"
        save_feature_cache(cache_path, features)
        return "processed"
    except Exception as error:
        return f"failed:{path}:{error}"


def load_split_files(split_path: Path, data_root: Path) -> list[Path]:
    with split_path.open("r", encoding="utf-8") as handle:
        split = json.load(handle)
    return [data_root / rel for rel in split["train_files"]] + [data_root / rel for rel in split["val_files"]]


def collect_files(args, config: dict, data_root: Path) -> list[Path]:
    split_path = Path(config["split_manifest_path"]).expanduser()

    if args.val_only or args.train_only:
        if not split_path.is_file():
            print("Building train/val split manifest (first run scans all audio files)...")
            all_files = find_audio_files(data_root)
            train_files, val_files = split_utterances_by_speaker(
                all_files, data_root, config["validation_fraction"], config["seed"]
            )
            save_split_manifest(split_path, data_root, train_files, val_files)
            print(f"Split manifest saved: {split_path}")
        with split_path.open("r", encoding="utf-8") as handle:
            split = json.load(handle)
        key = "val_files" if args.val_only else "train_files"
        files = [data_root / rel for rel in split[key]]
    elif split_path.is_file():
        print(f"Loading file list from split manifest: {split_path}")
        files = load_split_files(split_path, data_root)
    else:
        print("Split manifest missing; scanning audio tree (this can take 10-30 minutes)...")
        files = find_audio_files(data_root)

    if args.limit is not None:
        files = files[: args.limit]
    return files


def estimate_cache_bytes(cache_root: Path, pending_count: int, already_cached: int) -> float:
    if already_cached == 0:
        return pending_count * 250_000
    total_bytes = sum(path.stat().st_size for path in cache_root.rglob("*.pt") if path.is_file())
    return total_bytes / already_cached * pending_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Decode each .m4a once, save full-utterance log-Mel spectrograms to feature_cache/, "
            "and skip files that are already cached. Safe to stop and restart."
        )
    )
    parser.add_argument("--config", default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N files.")
    parser.add_argument("--val-only", action="store_true", help="Only precompute validation split files.")
    parser.add_argument("--train-only", action="store_true", help="Only precompute training split files.")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel CPU worker processes (default: most cores minus 4, capped at 32).",
    )
    parser.add_argument(
        "--failures-log",
        default=None,
        help="Append decode failures here (default: <feature_cache_dir>/precompute_failures.log).",
    )
    args = parser.parse_args()
    if args.val_only and args.train_only:
        raise ValueError("Use only one of --val-only or --train-only.")

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    data_root = Path(config["data_path"]).expanduser()
    cache_root = Path(config["feature_cache_dir"]).expanduser()
    cache_root.mkdir(parents=True, exist_ok=True)
    sample_rate = config["sample_rate"]
    workers = default_workers(args.workers if args.workers is not None else config.get("precompute_workers"))
    failures_log = (
        Path(args.failures_log).expanduser()
        if args.failures_log
        else cache_root / "precompute_failures.log"
    )

    files = collect_files(args, config, data_root)
    cache_index = index_feature_cache(cache_root)
    pending = [path for path in files if cache_key(path, data_root) not in cache_index]
    skipped = len(files) - len(pending)

    scope = "val" if args.val_only else "train" if args.train_only else "all"
    est_gb = estimate_cache_bytes(cache_root, len(pending), skipped) / (1024**3)
    print(
        f"Precompute scope={scope} total={len(files)} pending={len(pending)} "
        f"already_cached={skipped} workers={workers}",
        flush=True,
    )
    print(f"Estimated additional cache size: ~{est_gb:.1f} GB (cache_root={cache_root})")
    print(f"Failures log: {failures_log}")
    if not pending:
        print("Nothing to do — full cache already present.")
        return

    processed = failed = 0
    start = time.perf_counter()
    # Submit in batches — queuing 300k+ futures at once can exhaust RAM and freeze the node.
    submit_batch = max(workers * 8, 512)
    data_root_s, cache_root_s = str(data_root), str(cache_root)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        index = 0
        for batch_start in range(0, len(pending), submit_batch):
            batch = pending[batch_start : batch_start + submit_batch]
            futures = [
                executor.submit(precompute_one, str(path), data_root_s, cache_root_s, sample_rate)
                for path in batch
            ]
            for future in as_completed(futures):
                index += 1
                result = future.result()
                if result == "processed":
                    processed += 1
                elif result.startswith("failed:"):
                    failed += 1
                    with failures_log.open("a", encoding="utf-8") as handle:
                        handle.write(result + "\n")
                if index % 500 == 0 or index == len(pending):
                    elapsed = time.perf_counter() - start
                    rate = index / max(elapsed, 1e-6)
                    remaining = (len(pending) - index) / max(rate, 1e-6)
                    print(
                        f"progress {index}/{len(pending)} processed={processed} skipped={skipped} "
                        f"failed={failed} ({rate:.1f} files/s, ETA {remaining/3600:.2f}h)",
                        flush=True,
                    )

    elapsed_hours = (time.perf_counter() - start) / 3600
    print(
        f"Done in {elapsed_hours:.2f}h. total={len(files)} processed={processed} "
        f"skipped={skipped} failed={failed} cache_root={cache_root}"
    )


if __name__ == "__main__":
    main()
