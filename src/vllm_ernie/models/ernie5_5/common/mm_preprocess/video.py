# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE-5.5-Flash video frame sampling with vLLM's media decoders."""

import math
from collections.abc import Mapping
from io import BytesIO

import numpy as np
import torch

from vllm.multimodal.video import VIDEO_LOADER_REGISTRY, VideoBackend
from vllm.multimodal.video_decoders import base as video_decoder_base
from vllm.multimodal.video_decoders.base import (
    VideoSourceMetadata,
    VideoTargetMetadata,
    check_frame_pixel_limit,
)

from .audio import SAMPLE_RATE

VIDEO_BACKEND = "ernie_flash"
RELEASE_VIDEO_BACKEND = "ernie_flash_release"
BASE_FPS = 0.5
SEGMENT_SECONDS = 54.08
DEFAULT_VIDEO_FRAMES = 32
RELEASE_SEGMENT_SECONDS = 10.0
RELEASE_DEFAULT_FPS = 2.0
RELEASE_DEFAULT_MAX_FRAMES = 500
_RELEASE_SEGMENTS_KEY = "ernie_flash_frame_segments"
SEGMENT_AUDIO_KEY = "ernie_flash_segment_audio"


def _release_text_reserve(duration: float) -> int:
    return int(min(24576, 8192 + 4 * duration))


def _release_view_budget(seq_len: int, latents: int, duration: float = 0) -> int:
    return (seq_len - _release_text_reserve(duration)) // (latents + 2)


def video_frame_limit(
    seq_len: int,
    latents: int,
    num_frames: int | None,
    *,
    release: bool = False,
) -> int:
    if num_frames is None or num_frames == -1:
        num_frames = RELEASE_DEFAULT_MAX_FRAMES if release else DEFAULT_VIDEO_FRAMES
    if num_frames < 1:
        raise ValueError("ERNIE-5.5-Flash video num_frames must be positive or -1")
    budget = (
        _release_view_budget(seq_len, latents) if release else seq_len // (latents + 2)
    )
    return max(1, min(num_frames, budget))


def video_view_limit(seq_len: int, latents: int, frame_limit: int) -> int:
    # Every release segment has at least one frame and at most one audio view.
    return max(1, min(2 * frame_limit, _release_view_budget(seq_len, latents)))


def dummy_video_metadata(num_frames: int, num_audio_views: int) -> dict[str, object]:
    # Each audio view needs a separate segment containing at least one frame.
    if num_audio_views == 0:
        return {}
    counts = [num_frames - num_audio_views + 1, *([1] * (num_audio_views - 1))]
    seconds = RELEASE_SEGMENT_SECONDS
    segments = [
        (count, i * seconds, (i + 1) * seconds) for i, count in enumerate(counts)
    ]
    silence = np.zeros(round(seconds * SAMPLE_RATE), dtype=np.float32)
    return {
        _RELEASE_SEGMENTS_KEY: segments,
        SEGMENT_AUDIO_KEY: [silence] * num_audio_views,
    }


def segment_count(duration: float, seconds: float) -> int:
    return max(1, math.ceil((duration - 1e-3) / seconds))


def _segment_bounds(duration: float, index: int, seconds: float) -> tuple[float, float]:
    return index * seconds, min((index + 1) * seconds, duration)


@VIDEO_LOADER_REGISTRY.register(VIDEO_BACKEND)
class FlashVideoBackend(VideoBackend):
    segment_seconds = SEGMENT_SECONDS
    default_fps = BASE_FPS

    @classmethod
    def compute_frames_index_to_sample(
        cls, source: VideoSourceMetadata, target: VideoTargetMetadata, **kwargs
    ) -> list[int]:
        duration = source.duration
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("ERNIE-5.5-Flash video must have a positive duration")
        n_segments = segment_count(duration, cls.segment_seconds)
        fps = target.fps if target.fps > 0 else cls.default_fps
        wanted = max(n_segments, round(duration * fps))
        frame_budget = min(target.num_frames, source.total_frames_num)
        if target.num_frames < 0:
            frame_budget = source.total_frames_num
        n_frames = min(wanted, frame_budget)
        if n_frames < n_segments:
            raise ValueError(
                f"ERNIE-5.5-Flash video needs at least {n_segments} frames for its "
                f"duration, but only {n_frames} fit the frame limit"
            )
        _, indices = _sample_segments(source, duration, cls.segment_seconds, n_frames)
        return list(dict.fromkeys(indices))


def _sample_segments(source, duration, seconds, n_frames):
    n_segments = segment_count(duration, seconds)
    bounds = [_segment_bounds(duration, idx, seconds) for idx in range(n_segments)]
    total = sum(end - start for start, end in bounds)
    shares = [(n_frames - n_segments) * (end - start) / total for start, end in bounds]
    counts = [1 + math.floor(share) for share in shares]
    order = sorted(range(n_segments), key=lambda i: shares[i] % 1, reverse=True)
    for idx in order[: n_frames - sum(counts)]:
        counts[idx] += 1

    indices = []
    segments = []
    for (start, end), count in zip(bounds, counts, strict=True):
        segments.append((count, start, end))
        for idx in range(count):
            time = start + (end - start) * (idx + 0.5) / count
            index = int(time * source.original_fps + 1e-6)
            indices.append(min(index, source.total_frames_num - 1))
    return segments, indices


def _release_plan(source, num_frames, fps, seq_len, latents, use_audio=False):
    source_fps = source.original_fps
    if not math.isfinite(source_fps) or source_fps <= 0 or source.total_frames_num < 1:
        raise ValueError(
            "ERNIE-5.5-Flash video requires a positive frame count and FPS"
        )
    duration = int(source.total_frames_num / source_fps * 1e6) / 1e6
    if duration < 1e-3:
        raise ValueError("ERNIE-5.5-Flash video must have at least 1 ms of frames")
    max_frames = RELEASE_DEFAULT_MAX_FRAMES if num_frames == -1 else num_frames
    if max_frames < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("ERNIE-5.5-Flash requires positive video FPS and frame cap")
    n_segments = segment_count(duration, RELEASE_SEGMENT_SECONDS)
    budget = _release_view_budget(seq_len, latents, duration)
    if use_audio:
        budget -= n_segments
    if budget < n_segments:
        raise ValueError(
            f"ERNIE-5.5-Flash video needs one frame per segment: "
            f"{n_segments} segments do not fit the {budget}-frame context budget"
        )
    wanted = min(max_frames, round(duration * fps))
    n_frames = min(budget, max(n_segments, wanted))
    return _sample_segments(source, duration, RELEASE_SEGMENT_SECONDS, n_frames)


@VIDEO_LOADER_REGISTRY.register(RELEASE_VIDEO_BACKEND)
class ReleaseVideoBackend(VideoBackend):
    @classmethod
    def compute_frames_index_to_sample(
        cls,
        source: VideoSourceMetadata,
        target: VideoTargetMetadata,
        *,
        seq_len: int = 1048576,
        latents: int = 256,
        use_audio: bool = False,
        **kwargs,
    ) -> list[int]:
        fps = RELEASE_DEFAULT_FPS if target.fps == -1 else target.fps
        _, indices = _release_plan(
            source, target.num_frames, fps, seq_len, latents, use_audio
        )
        return list(dict.fromkeys(indices))

    @classmethod
    def load_bytes(
        cls,
        data: bytes,
        *,
        num_frames=-1,
        fps=-1,
        seq_len=1048576,
        latents=256,
        backend="torchcodec",
        use_audio=False,
        **kwargs,
    ):
        if not isinstance(use_audio, bool):
            raise ValueError("ERNIE-5.5-Flash video use_audio must be a boolean")
        fps = RELEASE_DEFAULT_FPS if fps == -1 else fps
        if backend == "decord":
            frames, metadata = cls._load_decord(
                data, num_frames, fps, seq_len, latents, use_audio
            )
        else:
            frames, metadata = super().load_bytes(
                data,
                backend=backend,
                num_frames=num_frames,
                fps=fps,
                seq_len=seq_len,
                latents=latents,
                use_audio=use_audio,
                **kwargs,
            )
        source = VideoSourceMetadata(
            metadata["total_num_frames"], metadata["fps"], metadata["duration"]
        )
        segments, indices = _release_plan(
            source, num_frames, fps, seq_len, latents, use_audio
        )
        if metadata["frames_indices"] != list(dict.fromkeys(indices)):
            raise ValueError(
                "ERNIE-5.5-Flash could not decode all planned video frames"
            )
        if len(indices) != len(frames):
            # Restore the plan when two sample times land on the same source frame.
            height, width = frames.shape[1:3]
            _charge_frames(len(indices) - len(frames), width, height)
            positions = {index: i for i, index in enumerate(metadata["frames_indices"])}
            selection = [positions[index] for index in indices]
            if isinstance(frames, torch.Tensor):
                frames = frames[selection]
            else:
                frames = np.take(frames, selection, axis=0)
        metadata[_RELEASE_SEGMENTS_KEY] = segments
        metadata["frames_indices"] = indices
        metadata["do_sample_frames"] = False
        if use_audio:
            metadata[SEGMENT_AUDIO_KEY] = _decode_segment_audio(data, segments)
        return frames, metadata

    @classmethod
    def _load_decord(cls, data, num_frames, fps, seq_len, latents, use_audio):
        # Match SGLang installations that use Decord's FFmpeg build and probe.
        try:
            from decord import VideoReader, cpu
        except ImportError as exc:
            raise ValueError("The Decord video backend requires decord2") from exc

        reader = VideoReader(BytesIO(data), ctx=cpu(0), num_threads=1)
        source_fps = reader.get_avg_fps()
        source = VideoSourceMetadata(len(reader), source_fps, 0.0)
        _, indices = _release_plan(source, num_frames, fps, seq_len, latents, use_audio)
        source = source._replace(duration=len(reader) / source_fps)
        height, width, _ = reader[0].shape
        check_frame_pixel_limit(width, height)
        unique_indices = list(dict.fromkeys(indices))
        _charge_frames(len(unique_indices), width, height)
        frames = reader.get_batch(unique_indices).asnumpy()
        return frames, cls.create_hf_metadata(source, unique_indices, "decord")


def _decode_segment_audio(data: bytes, segments) -> list[np.ndarray]:
    try:
        from torchcodec.decoders import AudioDecoder, get_container_metadata
    except (ImportError, RuntimeError) as exc:
        raise ValueError(
            "ERNIE-5.5-Flash video audio requires TorchCodec 0.17+"
        ) from exc

    stream = get_container_metadata(data).best_audio_stream_index
    decoder = (
        AudioDecoder(data, stream_index=stream, sample_rate=SAMPLE_RATE)
        if stream is not None
        else None
    )
    audio_start = 0.0
    audio_end = math.inf
    if decoder is not None:
        metadata = decoder.metadata
        audio_start = metadata.begin_stream_seconds or 0.0
        if metadata.duration_seconds is not None:
            audio_end = audio_start + metadata.duration_seconds

    waveforms = []
    for _, start, end in segments:
        # The reference rounds clip duration to milliseconds before padding.
        waveform = np.zeros(round(round(end - start, 3) * SAMPLE_RATE), np.float32)
        if decoder is not None and start < audio_end and end > audio_start:
            decoded = decoder.get_samples_played_in_range(start, end)
            offset = round((decoded.pts_seconds - start) * SAMPLE_RATE)
            dst_start = max(0, offset)
            src_start = max(0, -offset)
            count = min(len(waveform) - dst_start, decoded.data.shape[-1] - src_start)
            if count > 0:
                samples = decoded.data[:, src_start : src_start + count].numpy()
                waveform[dst_start : dst_start + count] = samples.mean(axis=0)
        waveforms.append(waveform)
    return waveforms


def _charge_frames(count: int, width: int, height: int) -> None:
    # vLLM 0.32 releases before decoded media budgets omit this hook.
    charge = getattr(video_decoder_base, "charge_sampled_frames", None)
    if charge is not None:
        charge(count, width, height)


def frame_segments(
    num_frames: int, metadata: Mapping[str, object], *, release: bool = False
) -> list[tuple[int, float, float]]:
    """Partition selected frames by video time, preserving their decoder order."""
    if release and (segments := metadata.get(_RELEASE_SEGMENTS_KEY)) is not None:
        if sum(count for count, _, _ in segments) != num_frames:
            raise ValueError("Invalid ERNIE-5.5-Flash video segment plan")
        return segments
    fps = float(metadata.get("fps") or (RELEASE_DEFAULT_FPS if release else BASE_FPS))
    indices = metadata.get("frames_indices")
    if indices is None:
        indices = range(num_frames)
    duration = float(metadata.get("duration") or (num_frames / fps))
    if (
        not math.isfinite(fps)
        or fps <= 0
        or not math.isfinite(duration)
        or duration <= 0
        or len(indices) != num_frames
    ):
        raise ValueError("Invalid ERNIE-5.5-Flash video frame metadata")

    counts: dict[int, int] = {}
    seconds = RELEASE_SEGMENT_SECONDS if release else SEGMENT_SECONDS
    last_segment = segment_count(duration, seconds) - 1
    previous = -1
    for index in indices:
        time = int(index) / fps
        if not 0 <= time < duration or index < previous:
            raise ValueError(
                "ERNIE-5.5-Flash video frame indices must be in source order"
            )
        segment = min(int(time / seconds), last_segment)
        counts[segment] = counts.get(segment, 0) + 1
        previous = index
    return [
        (count, *_segment_bounds(duration, idx, seconds))
        for idx, count in counts.items()
    ]
