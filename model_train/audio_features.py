"""Shared audio decoding, Kaldi fbank, and feature-cache helpers (WeSpeaker-aligned)."""

from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.compliance.kaldi as kaldi

FRAME_LENGTH_MS = 25.0
FRAME_SHIFT_MS = 10.0
N_MELS = 80
NUM_FRMS = 200  # WeSpeaker num_frms for 2 s chunks


def mel_frames_for_chunk(chunk_seconds: float, sample_rate: int) -> int:
    """WeSpeaker uses a fixed 200-frame crop for 2 s training chunks."""
    del chunk_seconds, sample_rate
    return NUM_FRMS


def feature_cache_path(audio_path: Path, data_root: Path, cache_root: Path) -> Path:
    return cache_root / audio_path.relative_to(data_root).with_suffix(".pt")


def load_mono_16k(path: Path, sample_rate: int = 16000) -> torch.Tensor:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        source_rate = int(stream.rate)
        chunks = []
        for frame in container.decode(stream):
            chunk = torch.from_numpy(frame.to_ndarray())
            if not torch.is_floating_point(chunk):
                chunk = chunk.float() / float(torch.iinfo(chunk.dtype).max)
            chunks.append(chunk)
    if not chunks:
        raise RuntimeError(f"No decodable audio frames in {path}.")
    waveform = torch.cat(chunks, dim=1)
    waveform = waveform.mean(dim=0, keepdim=True)
    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)
    return waveform


def waveform_to_fbank(waveform: torch.Tensor, sample_rate: int = 16000, dither: float = 0.0) -> torch.Tensor:
    """Kaldi-style log-fbank [n_mels, time], matching WeSpeaker fbank_args."""
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    wav = waveform.squeeze(0)
    feats = kaldi.fbank(
        wav.unsqueeze(0),
        num_mel_bins=N_MELS,
        frame_length=FRAME_LENGTH_MS,
        frame_shift=FRAME_SHIFT_MS,
        dither=dither,
        sample_frequency=sample_rate,
        use_energy=False,
    )
    return feats.transpose(0, 1).contiguous()


def apply_cmn(features: torch.Tensor) -> torch.Tensor:
    return features - features.mean(dim=1, keepdim=True)


def apply_spec_augment(
    features: torch.Tensor,
    num_t_mask: int = 1,
    num_f_mask: int = 1,
    max_t: int = 10,
    max_f: int = 8,
) -> torch.Tensor:
    """WeSpeaker-style spec augmentation on [n_mels, time] fbank (in-place safe copy)."""
    augmented = features.clone()
    time_frames = augmented.size(1)
    freq_bins = augmented.size(0)
    for _ in range(num_t_mask):
        start = random.randint(0, max(0, time_frames - 1))
        length = random.randint(1, max_t)
        augmented[:, start : min(time_frames, start + length)] = 0
    for _ in range(num_f_mask):
        start = random.randint(0, max(0, freq_bins - 1))
        length = random.randint(1, max_f)
        augmented[start : min(freq_bins, start + length), :] = 0
    return augmented


def slice_random_chunk(features: torch.Tensor, chunk_frames: int, rng: random.Random | None = None) -> torch.Tensor:
    if features.size(1) < chunk_frames:
        features = F.pad(features, (0, chunk_frames - features.size(1)))
    elif features.size(1) > chunk_frames:
        start = (rng or random).randint(0, features.size(1) - chunk_frames)
        features = features[:, start : start + chunk_frames]
    return features


def slice_center_chunk(features: torch.Tensor, chunk_frames: int) -> torch.Tensor:
    if features.size(1) < chunk_frames:
        return F.pad(features, (0, chunk_frames - features.size(1)))
    if features.size(1) == chunk_frames:
        return features
    start = (features.size(1) - chunk_frames) // 2
    return features[:, start : start + chunk_frames]


def save_feature_cache(path: Path, features: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(features.cpu(), temporary)
    temporary.replace(path)


def index_feature_cache(cache_root: Path, *, rebuild: bool = False) -> set[str]:
    if not cache_dir_is_valid(cache_root):
        return set()
    index_file = cache_root / ".feature_cache_keys.txt"
    if not rebuild and index_file.is_file():
        return {line for line in index_file.read_text(encoding="utf-8").splitlines() if line}
    keys = {str(path.relative_to(cache_root)) for path in cache_root.rglob("*.pt") if path.is_file()}
    index_file.write_text("\n".join(sorted(keys)), encoding="utf-8")
    return keys


def cache_dir_is_valid(cache_root: Path) -> bool:
    return cache_root.is_dir()


def cache_key(audio_path: Path, data_root: Path) -> str:
    return str(audio_path.relative_to(data_root).with_suffix(".pt"))


def load_feature_cache(path: Path) -> torch.Tensor:
    return torch.load(path, map_location="cpu", weights_only=True)
