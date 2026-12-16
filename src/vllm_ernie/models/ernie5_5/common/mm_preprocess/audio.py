# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE-5.5-Flash log-mel features and quiet-boundary chunking."""

from functools import lru_cache

import numpy as np
import torch
from transformers.audio_utils import mel_filter_bank

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_FRAMES = 2704
MAX_CHUNKS = 45
MIN_TAIL_FRAMES = 100


@lru_cache(maxsize=4)
def _mel_basis(n_mels: int) -> tuple[torch.Tensor, torch.Tensor]:
    window = torch.hann_window(N_FFT, dtype=torch.float32, device="cpu")
    filters = mel_filter_bank(
        N_FFT // 2 + 1,
        n_mels,
        0,
        SAMPLE_RATE / 2,
        SAMPLE_RATE,
        norm="slaney",
        mel_scale="slaney",
    )
    return window, torch.from_numpy(filters.T.astype(np.float32))


def log_mel(waveform: np.ndarray, n_mels: int) -> torch.Tensor:
    """Match the reference 400-point Hann STFT and clip-relative 80 dB range."""
    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
        raise ValueError(
            "ERNIE-5.5-Flash audio must be a nonempty, finite mono waveform"
        )
    window, filters = _mel_basis(n_mels)
    stft = torch.stft(
        torch.from_numpy(waveform),
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        window=window,
        pad_mode="constant",
        return_complex=True,
    )
    mel = filters @ stft.abs().square()
    db = 10 * mel.clamp_min(1e-10).log10()
    return (db - db.amax()).clamp_min(-80)


def split_mel(
    mel: torch.Tensor, *, enabled: bool, max_time_steps: int, fixed: bool = False
) -> list[torch.Tensor]:
    if not enabled:
        return [mel[:, :max_time_steps].contiguous()]

    chunk_frames = min(CHUNK_FRAMES, max_time_steps)
    total = mel.shape[1]
    if fixed:
        retained = min(total, MAX_CHUNKS * chunk_frames)
        starts = list(range(0, retained, chunk_frames))
        if (
            len(starts) > 1
            and retained - starts[-1] < MIN_TAIL_FRAMES
            and retained - starts[-2] <= max_time_steps
        ):
            starts.pop()
        ends = [*starts[1:], retained]
        return [
            mel[:, start:end].contiguous()
            for start, end in zip(starts, ends, strict=True)
        ]

    spans = []
    start = 0
    while start < total and len(spans) < MAX_CHUNKS:
        end = min(start + chunk_frames, total)
        if end < total:
            # Find the quietest 80 ms in the last 6% of the proposed segment.
            lo = start + int(chunk_frames * 0.94)
            if end - lo >= 8:
                energy = mel[:, lo:end].mean(dim=0)
                kernel = energy.new_full((1, 1, 8), 1 / 8)
                smoothed = torch.nn.functional.conv1d(energy.view(1, 1, -1), kernel)
                end = lo + int(smoothed.argmin()) + 4
        spans.append((start, end))
        start = end

    if len(spans) > 1 and spans[-1][1] - spans[-1][0] < MIN_TAIL_FRAMES:
        start, end = spans[-2][0], spans[-1][1]
        if end - start <= max_time_steps:
            spans[-2:] = [(start, end)]
    return [mel[:, start:end].contiguous() for start, end in spans]
