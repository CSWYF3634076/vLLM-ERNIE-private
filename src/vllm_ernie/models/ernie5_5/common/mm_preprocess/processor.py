# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE-5.5-Flash media processing and decoder placeholder expansion for vLLM."""

import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cached_property
from importlib.util import find_spec
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature

from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import ModalityData, MultiModalDataDict, MultiModalHashes
from vllm.multimodal.audio import AudioSpec, normalize_audio
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.image import convert_image_mode, normalize_image
from vllm.multimodal.inputs import (
    AudioItem,
    HfImageItem,
    ImageItem,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    VideoItem,
)
from vllm.multimodal.media.base import MediaWithBytes
from vllm.multimodal.parse import (
    ImageProcessorItems,
    ModalityDataItems,
    MultiModalDataItems,
    MultiModalDataParser,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    ProcessorInputs,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.multimodal.processing.processor import MultiModalIsCached
from vllm.multimodal.video import DecodedFrames

from ..encoder_config import MultimodalEncoderConfig, resolve_encoder_config
from .audio import CHUNK_FRAMES, HOP_LENGTH, MAX_CHUNKS, SAMPLE_RATE, log_mel, split_mel
from .image import (
    IMAGE_CROP_MAX_AREA,
    patch_aligned_size,
    plan_image_crops,
    plan_image_views,
    split_image,
)
from .profile import uses_release_preprocessing
from .video import (
    SEGMENT_AUDIO_KEY,
    dummy_video_metadata,
    frame_segments,
    video_frame_limit,
    video_view_limit,
)

MAX_IMAGE_CROPS = 16
_START = "<|ernie:context_start|>"
_CONTEXT = "<|ernie:context@placeholder|>"
_END = "<|ernie:context_end|>"
# The Python chat protocol emits the image span for all modalities. Before
# processor expansion, the inner marker distinguishes audio and video slots.
_MARKERS = {
    "image": _CONTEXT,
    "audio": "<|ernie:tile_start|>",
    "video": "<|ernie:tile_end|>",
}
_RELEASE_MARKERS = {"audio": "<tile_start>", "video": "<tile_end>"}
_TILE_NAMES = ("tile_start", "tile_end", "tile_newline")
_FEATURE_FIELDS = {
    "image": "image_pixel_values",
    "audio": "audio_mel_features",
    "video": "video_features",
}
_PROCESSOR_FIELDS = {"image": "images", "audio": "audio", "video": "videos"}


def remap_chat_placeholders(token_ids, tokenizer, modalities) -> list[int]:
    """Tag the trusted context spans with their original media modality."""
    encode = tokenizer.encode
    start, context, end = encode(
        get_placeholder_str("image", 1), add_special_tokens=False
    )
    offsets = [
        i
        for i in range(len(token_ids) - 2)
        if token_ids[i : i + 3] == [start, context, end]
    ]
    if len(offsets) != len(modalities):
        raise ValueError(
            "ERNIE-5.5-Flash requires one matching prompt placeholder per media item"
        )
    for offset, modality in reversed(list(zip(offsets, modalities, strict=True))):
        token_ids[offset + 1 : offset + 2] = encode(
            _chat_marker(tokenizer, modality), add_special_tokens=False
        )
    return token_ids


def get_placeholder_str(modality: str, i: int) -> str:
    """Used by SupportsMultiModal.get_placeholder_str and tokenized prompts."""
    if modality not in _MARKERS:
        raise ValueError(f"Unsupported ERNIE-5.5-Flash modality {modality!r}")
    return f"{_START}{_MARKERS[modality]}{_END}"


def _chat_marker(tokenizer, modality: str) -> str:
    marker = _MARKERS[modality]
    if modality in _RELEASE_MARKERS:
        vocab = tokenizer.get_vocab()
        alternate = _RELEASE_MARKERS[modality]
        if marker not in vocab and alternate in vocab:
            return alternate
    return marker


def get_tokenized_placeholder_str(tokenizer, modality: str) -> str:
    return f"{_START}{_chat_marker(tokenizer, modality)}{_END}"


def _as_rgb(image: HfImageItem) -> Image.Image:
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    if not isinstance(image, Image.Image):
        pixels = np.asarray(image)
        if pixels.ndim == 3:
            if pixels.shape[-1] not in (1, 3, 4):
                pixels = np.moveaxis(pixels, 0, -1)
            if pixels.shape[-1] not in (1, 3, 4):
                raise ValueError("ERNIE-5.5-Flash expects 1, 3, or 4 image channels")
            if pixels.shape[-1] == 1:
                pixels = pixels[..., 0]
        if pixels.ndim == 2 and pixels.dtype == np.uint16:
            pixels = (pixels >> 8).astype(np.uint8)
        if pixels.ndim not in (2, 3) or pixels.dtype != np.uint8:
            raise ValueError("ERNIE-5.5-Flash expects uint8 grayscale or color pixels")
        image = Image.fromarray(pixels)
    if image.mode == "I;16":
        image = Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
    return convert_image_mode(image, "RGB")


class FlashDataParser(MultiModalDataParser):
    def __init__(self, *, release: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.release = release

    def _get_audio_with_sr(self, audio: AudioItem) -> tuple[np.ndarray, float | None]:
        waveform, orig_sr = super()._get_audio_with_sr(audio)
        if not self.release or orig_sr is None or orig_sr == SAMPLE_RATE:
            return waveform, orig_sr
        # librosa mixes first and fixes SoXR's output length to ceil(N * ratio).
        mono = normalize_audio(waveform, AudioSpec(target_channels=1))
        length = int(np.ceil(len(mono) * SAMPLE_RATE / orig_sr))
        samples = self.audio_resampler.resample(mono, orig_sr=orig_sr)[:length]
        if len(samples) < length:
            samples = np.pad(samples, (0, length - len(samples)))
        return samples, None

    def _parse_image_data(
        self, data: ModalityData[ImageItem]
    ) -> ModalityDataItems[Any, Any] | None:
        # Preserve 16-bit images until the processor can scale them to 8 bits.
        if data is None or self.is_embeddings(data):
            return super()._parse_image_data(data)
        if (
            isinstance(data, (Image.Image, MediaWithBytes))
            or getattr(data, "ndim", None) == 3
        ):
            data = [data]
        return ImageProcessorItems(
            [
                normalize_image(item) if isinstance(item, Image.Image) else item
                for item in data
            ]
        )

    def _get_video_with_metadata(
        self, video: VideoItem
    ) -> tuple[DecodedFrames | MediaWithBytes[DecodedFrames], dict[str, Any]]:
        frames, metadata = super()._get_video_with_metadata(video)
        # The direct engine API also accepts decoded frames with no metadata.
        return frames, {} if metadata is None else metadata


class FlashProcessingInfo(BaseProcessingInfo):
    @cached_property
    def encoder_config(self) -> MultimodalEncoderConfig:
        return resolve_encoder_config(self.get_hf_config())

    @cached_property
    def release(self) -> bool:
        return uses_release_preprocessing(self.get_hf_config())

    @cached_property
    def image_crop_token_ids(self) -> tuple[int, int, int]:
        cfg = self.get_hf_config()
        encoder = cfg.encoder_config
        if not isinstance(encoder, Mapping):
            encoder = vars(encoder)
        default = (
            43,
            44,
            45,
        )  # Image crop delimiters used by the ERNIE-5.5-Flash export.
        names = ("tile_start_token_id", "tile_end_token_id", "tile_newline_token_id")
        if self.release:
            vocab = self.get_tokenizer().get_vocab()
            for pattern in ("<|ernie:{}|>", "<{}>"):
                native = tuple(vocab.get(pattern.format(name)) for name in _TILE_NAMES)
                if all(token is not None for token in native):
                    default = native
                    break
        configured = []
        for name, fallback in zip(names, default, strict=True):
            value = getattr(cfg, name, None)
            if value is None or value < 0:
                value = encoder.get(name)
            configured.append(fallback if value is None or value < 0 else int(value))
        override = os.getenv(
            "ERNIE_FLASH_IMAGE_TOKEN_IDS", os.getenv("ERNIE_FLASH_TILE_TOKEN_IDS", "")
        ).strip()
        ids = list(map(int, override.split(","))) if override else configured
        reserved = {
            self.encoder_config.context_start_token_id,
            self.encoder_config.context_end_token_id,
            self.encoder_config.latent_sentinel_token_id,
        }
        if (
            len(ids) != 3
            or len(set(ids)) != 3
            or min(ids) < 0
            or reserved.intersection(ids)
        ):
            raise ValueError(
                "ERNIE-5.5-Flash image crop token IDs must be distinct non-context IDs"
            )
        return ids[0], ids[1], ids[2]

    def get_data_parser(self) -> MultiModalDataParser:
        return FlashDataParser(
            release=self.release,
            target_sr=SAMPLE_RATE,
            target_channels=1,
            audio_resample_method="soxr" if find_spec("soxr") else "torchaudio",
            video_needs_metadata=True,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return dict.fromkeys(_MARKERS)

    def get_supported_mm_processor_kwargs(self) -> dict[str, set[str]]:
        # The media processor is implemented here and takes no HF processor.
        return {
            "images_kwargs": {"enable_tiling", "detail", "image_details"},
            "audio_kwargs": {"chunk_audio"},
        }

    def video_frame_limit(self, seq_len: int) -> int:
        config = self.ctx.model_config.get_multimodal_config()
        frames = (config.media_io_kwargs or {}).get("video", {}).get("num_frames")
        return video_frame_limit(
            seq_len,
            self.encoder_config.n_queries_short,
            frames,
            release=self.release,
        )

    def video_view_limit(self, seq_len: int, frames: int) -> int:
        if not self.release:
            return frames
        return video_view_limit(seq_len, self.encoder_config.n_queries_short, frames)

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int]:
        n = self.encoder_config.n_queries_short
        views = {
            "image": MAX_IMAGE_CROPS + 1,
            "audio": MAX_CHUNKS,
            "video": self.video_view_limit(seq_len, self.video_frame_limit(seq_len)),
        }
        return {modality: views[modality] * n for modality in mm_counts}


class FlashDummyInputsBuilder(BaseDummyInputsBuilder[FlashProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return "".join(
            get_placeholder_str(modality, 1) * mm_counts.get(modality, 0)
            for modality in _MARKERS
        )

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        config = self.info.encoder_config
        # A 4x4 grid at the crop area limit exercises the largest image group.
        crop_edge = 512 // config.patch_size * config.patch_size
        # Cross the 15-crop area threshold even at the default 14px patch.
        side = 4 * crop_edge + config.patch_size
        clip_frames = min(CHUNK_FRAMES, config.audio_max_time_steps) * MAX_CHUNKS
        videos = self._get_dummy_videos(
            width=config.img_size,
            height=config.img_size,
            num_frames=self.info.video_frame_limit(seq_len),
            num_videos=mm_counts.get("video", 0),
            overrides=mm_options.get("video"),
        )
        video_data = []
        if videos:
            frames = len(videos[0])
            views = self.info.video_view_limit(seq_len, frames)
            metadata = dummy_video_metadata(frames, views - frames)
            video_data = [(video, metadata) for video in videos]
        return {
            "image": self._get_dummy_images(
                width=side,
                height=side,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            ),
            "audio": self._get_dummy_audios(
                length=clip_frames * HOP_LENGTH,
                num_audios=mm_counts.get("audio", 0),
                overrides=mm_options.get("audio"),
            ),
            "video": video_data,
        }


class FlashMultiModalProcessor(BaseMultiModalProcessor[FlashProcessingInfo]):
    """Keep each original item and its views together in vLLM's media cache."""

    def _image_features(self, image: Image.Image, *, resize: bool) -> torch.Tensor:
        config = self.info.encoder_config
        if resize:
            width, height = image.size
            scale = min(1, config.img_size / max(width, height))
            patch = config.patch_size
            size = tuple(
                max(patch, (int(edge * scale) // patch) * patch)
                for edge in (width, height)
            )
            if self.info.release:
                size = patch_aligned_size(width, height, patch, config.img_size**2)
            if size != image.size:
                image = image.resize(size, Image.Resampling.LANCZOS)
        return torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous()

    def _image_views(
        self, item: HfImageItem, *, crop_enabled: bool, detail: str
    ) -> list[torch.Tensor]:
        image = _as_rgb(item)
        if self.info.release:
            patch = self.info.encoder_config.patch_size
            size, plan = plan_image_views(*image.size, patch, MAX_IMAGE_CROPS, detail)
            crops = (
                split_image(
                    image, patch_size=patch, max_crops=MAX_IMAGE_CROPS, plan=plan
                )
                if crop_enabled and plan is not None
                else []
            )
            whole = (
                image
                if image.size == size
                else image.resize(size, Image.Resampling.LANCZOS)
            )
            return [
                self._image_features(view, resize=False) for view in [*crops, whole]
            ]
        views = []
        if crop_enabled and image.width * image.height > IMAGE_CROP_MAX_AREA:
            crops = split_image(
                image,
                patch_size=self.info.encoder_config.patch_size,
                max_crops=MAX_IMAGE_CROPS,
            )
            views.extend(self._image_features(crop, resize=False) for crop in crops)
        views.append(self._image_features(image, resize=True))
        return views

    def _video_views(
        self, item: tuple[DecodedFrames, Mapping[str, Any]]
    ) -> list[torch.Tensor]:
        frames, metadata = item
        if not len(frames):
            raise ValueError("ERNIE-5.5-Flash video must have at least one frame")
        seq_len = self.info.ctx.model_config.max_model_len
        limit = self.info.video_frame_limit(seq_len)
        if len(frames) > limit:
            raise ValueError(
                f"ERNIE-5.5-Flash video exceeds the {limit}-frame encoder limit"
            )
        waveforms = metadata.get(SEGMENT_AUDIO_KEY)
        if waveforms is not None:
            view_limit = self.info.video_view_limit(seq_len, limit)
            if len(frames) + len(waveforms) > view_limit:
                raise ValueError(
                    f"ERNIE-5.5-Flash video exceeds the {view_limit}-view encoder limit"
                )

        views = [self._image_features(_as_rgb(frame), resize=True) for frame in frames]
        if waveforms is None:
            return views

        segments = frame_segments(len(frames), metadata, release=True)
        interleaved = []
        offset = 0
        for (count, _, _), waveform in zip(segments, waveforms, strict=True):
            interleaved.extend(views[offset : offset + count])
            interleaved.extend(self._audio_views(waveform, chunk_audio=False))
            offset += count
        return interleaved

    def _audio_views(
        self, item: np.ndarray, *, chunk_audio: bool
    ) -> list[torch.Tensor]:
        cfg = self.info.encoder_config
        return split_mel(
            log_mel(item, cfg.num_mel_bins),
            enabled=chunk_audio,
            max_time_steps=cfg.audio_max_time_steps,
            fixed=self.info.release,
        )

    def _call_hf_processor(
        self, hf_data: Mapping[str, Any], hf_kwargs: Mapping[str, object]
    ) -> BatchFeature:
        options = self.info._merge_and_resolve_mm_processor_kwargs(hf_kwargs)
        output = {}
        for modality, feature_field in _FEATURE_FIELDS.items():
            items = hf_data.get(_PROCESSOR_FIELDS[modality])
            if not items:
                continue
            if any(item is None for item in items):
                raise ValueError(
                    f"Missing {modality} media on an ERNIE-5.5-Flash cache miss"
                )
            if modality == "image":
                image_options = options.get("images_kwargs", {})
                crop_enabled = image_options.get("enable_tiling", True)
                details = image_options.get("image_details")
                if details is None:
                    details = [image_options.get("detail", "auto")] * len(items)
                if len(details) != len(items):
                    raise ValueError(
                        "ERNIE-5.5-Flash needs one detail setting per image"
                    )
                views = [
                    self._image_views(item, crop_enabled=crop_enabled, detail=detail)
                    for item, detail in zip(items, details, strict=True)
                ]
            elif modality == "audio":
                chunk = options.get("audio_kwargs", {}).get("chunk_audio", True)
                views = [self._audio_views(item, chunk_audio=chunk) for item in items]
            else:
                views = [self._video_views(item) for item in items]

            output[feature_field] = views
            output[f"{modality}_context_ids"] = [
                [self._context_ids(modality, view) for view in group] for group in views
            ]
        return BatchFeature(output)

    def _context_ids(self, modality: str, feature: torch.Tensor) -> torch.Tensor:
        config = self.info.encoder_config
        if modality == "audio" or (modality == "video" and feature.ndim == 2):
            count = (feature.shape[1] + 1) // 2
            token = config.audio_patch_token_id
        else:
            height, width = feature.shape[-2:]
            count = (height // config.patch_size) * (width // config.patch_size)
            token = config.image_patch_token_id
        return torch.full((count,), token, dtype=torch.long, device="cpu")

    def _get_mm_fields_config(
        self, hf_inputs: BatchFeature, hf_processor_mm_kwargs: Mapping[str, object]
    ) -> Mapping[str, MultiModalFieldConfig]:
        fields = {}
        for modality, feature_field in _FEATURE_FIELDS.items():
            fields[feature_field] = MultiModalFieldConfig.batched(modality)
            fields[f"{modality}_context_ids"] = MultiModalFieldConfig.batched(
                modality, keep_on_cpu=True
            )
        return fields

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        config = self.info.encoder_config
        latent = config.latent_sentinel_token_id
        latents = [latent] * config.n_queries_short
        span = [config.context_start_token_id, *latents, config.context_end_token_id]
        crop_start, crop_end, crop_newline = self.info.image_crop_token_ids
        crop_span = [crop_start, *latents, crop_end]
        encode = self.info.get_tokenizer().encode
        newline = encode("\n", add_special_tokens=False)
        options = self.info._merge_and_resolve_mm_processor_kwargs(
            hf_processor_mm_kwargs
        )
        image_options = options.get("images_kwargs", {})
        details = image_options.get("image_details")

        def replacement(modality: str, index: int) -> PromptUpdateDetails:
            field = _FEATURE_FIELDS[modality]
            num_views = len(out_mm_kwargs[modality][index][field].data)
            full: list[int] = []
            if modality == "image":
                if num_views > 1:
                    width, height = mm_items[modality].get_image_size(index)
                    if self.info.release:
                        detail = (
                            image_options.get("detail", "auto")
                            if details is None
                            else details[index]
                        )
                        _, plan = plan_image_views(
                            width, height, config.patch_size, MAX_IMAGE_CROPS, detail
                        )
                        assert plan is not None
                    else:
                        plan = plan_image_crops(
                            width,
                            height,
                            IMAGE_CROP_MAX_AREA,
                            config.patch_size,
                            max_crops=MAX_IMAGE_CROPS,
                        )
                    cols = plan.grid[0]
                    for i in range(num_views - 1):
                        if i and i % cols == 0:
                            full.append(crop_newline)
                        full.extend(crop_span)
                full.extend(span)
            elif modality == "audio":
                full = span + crop_span * (num_views - 1)
            else:
                frames, metadata = mm_items[modality].get(index)
                segments = frame_segments(
                    len(frames), metadata, release=self.info.release
                )
                has_audio = SEGMENT_AUDIO_KEY in metadata
                for i, (count, start, end) in enumerate(segments):
                    timestamp = f"[{round(start, 1)}, {round(end, 1)}]"
                    if self.info.release:
                        num_segment_views = count + int(has_audio)
                        full.extend((span + newline) * (num_segment_views - 1) + span)
                        suffix = "\n" if i + 1 < len(segments) else ""
                        full.extend(
                            encode(f"\n{timestamp}{suffix}", add_special_tokens=False)
                        )
                    else:
                        full.extend((span + newline) * count)
                        full.extend(encode(timestamp, add_special_tokens=False))
                        if i + 1 < len(segments):
                            full.extend(newline)
            return PromptUpdateDetails.select_token_id(full, latent)

        return [
            PromptReplacement(
                modality=modality,
                target=target,
                replacement=lambda idx, modality=modality: replacement(modality, idx),
            )
            for modality in out_mm_kwargs
            for target in self._placeholder_targets(modality)
        ]

    def _get_mm_hashes(self, inputs: ProcessorInputs) -> MultiModalHashes:
        if "image" not in inputs.mm_data_items:
            return super()._get_mm_hashes(inputs)
        options = self.info._merge_and_resolve_mm_processor_kwargs(
            inputs.hf_processor_mm_kwargs
        )
        details = options.get("images_kwargs", {}).get("image_details")
        if details is None:
            return super()._get_mm_hashes(inputs)
        if len(details) != inputs.mm_data_items.get_count("image"):
            raise ValueError("ERNIE-5.5-Flash needs one detail setting per image")

        # Hash each image with its own detail, independent of the rest of the batch.
        options["images_kwargs"].pop("image_details")
        if not options["images_kwargs"]:
            del options["images_kwargs"]
        hashes = super()._get_mm_hashes(replace(inputs, hf_processor_mm_kwargs=options))
        algorithm = self.info.ctx.get_mm_config().mm_hasher_algorithm
        hashes["image"] = [
            MultiModalHasher.hash_kwargs(algorithm, image_hash=key, image_detail=detail)
            for key, detail in zip(hashes["image"], details, strict=True)
        ]
        return hashes

    def _get_cache_missing_processor_kwargs(
        self, inputs: ProcessorInputs, mm_is_cached: MultiModalIsCached
    ) -> Mapping[str, object]:
        kwargs = super()._get_cache_missing_processor_kwargs(inputs, mm_is_cached)
        if "image" not in mm_is_cached:
            return kwargs
        options = self.info._merge_and_resolve_mm_processor_kwargs(kwargs)
        image_options = options.get("images_kwargs", {})
        details = image_options.get("image_details")
        if details is None:
            return kwargs
        image_options["image_details"] = [
            detail
            for detail, cached in zip(details, mm_is_cached["image"], strict=True)
            if not cached
        ]
        return options

    def _placeholder_targets(self, modality: str) -> list[list[int]]:
        tokenizer = self.info.get_tokenizer()
        spellings = dict.fromkeys(
            (
                get_tokenized_placeholder_str(tokenizer, modality),
                get_placeholder_str(modality, 1),
            )
        )
        return [
            tokenizer.encode(spelling, add_special_tokens=False)
            for spelling in spellings
        ]

    def _apply_prompt_updates_via_text(self, token_ids, mm_prompt_updates, **kwargs):
        # Every target consists of literal tokenizer control IDs. Decoding and
        # re-encoding here could turn markers quoted in text into control IDs.
        raise ValueError(
            "ERNIE-5.5-Flash requires one matching prompt placeholder per media item"
        )

    def _maybe_apply_prompt_updates(self, mm_items, mm_res):
        ids, placeholders = super()._maybe_apply_prompt_updates(mm_items, mm_res)
        # The decoder also uses the real sentinel to select its multimodal
        # router bias. Reject sentinels that have no matching encoder latents.
        num_embeds = sum(
            item.to_range().get_num_embeds()
            for items in placeholders.values()
            for item in items
        )
        if ids.count(self.info.encoder_config.latent_sentinel_token_id) != num_embeds:
            raise ValueError("ERNIE-5.5-Flash prompt contains an unpaired latent token")
        return ids, placeholders
