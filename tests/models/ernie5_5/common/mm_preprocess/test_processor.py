# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regressions for ERNIE-5.5-Flash input grouping and prompt expansion."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from vllm.config.multimodal import MultiModalConfig, VideoDummyOptions
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.processing import InputProcessingContext
from vllm.multimodal.utils import group_and_batch_mm_kwargs

from vllm_ernie.models.ernie5_5.common.mm_preprocess.audio import (
    CHUNK_FRAMES,
    HOP_LENGTH,
    SAMPLE_RATE,
)
from vllm_ernie.models.ernie5_5.common.mm_preprocess.processor import (
    FlashDummyInputsBuilder,
    FlashMultiModalProcessor,
    FlashProcessingInfo,
    get_placeholder_str,
    remap_chat_placeholders,
)


def _processor(monkeypatch, *, release=False, legacy_tiles=False):
    monkeypatch.delenv("ERNIE_FLASH_IMAGE_TOKEN_IDS", raising=False)
    special = [
        "<|ernie:context_start|>",
        "<|ernie:context@placeholder|>",
        "<|ernie:context_end|>",
        "<|ernie:tile_start|>",
        "<|ernie:tile_newline|>",
        "<|ernie:tile_end|>",
    ]
    if legacy_tiles:
        special[3:] = ["<tile_start>", "<tile_newline>", "<tile_end>"]
    vocab = {token: i for i, token in enumerate(special, start=100)}
    vocab["[UNK]"] = 0
    vocab["text"] = 1
    vocab.update({f"unused-{i}": i for i in range(2, 100)})
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.add_special_tokens([AddedToken(token, special=True) for token in special])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    mm_config = MultiModalConfig()
    model_config = SimpleNamespace(
        model="ernie-5.5-flash-test",
        hf_config=PretrainedConfig(encoder_config={}),
        encoder_config={},
        multimodal_config=mm_config,
        get_multimodal_config=lambda: mm_config,
        max_model_len=32768,
    )
    if release:
        model_config.hf_config.loop_num_iterations = 2
    info = FlashProcessingInfo(InputProcessingContext(model_config, tokenizer))
    return FlashMultiModalProcessor(info, FlashDummyInputsBuilder(info))


def test_mixed_prompt_uses_decoder_latent_ids_and_masks_only_latents(monkeypatch):
    processor = _processor(monkeypatch)
    images = [Image.new("RGB", (980, 980)), Image.new("RGBA", (28, 28))]
    audio = np.zeros((CHUNK_FRAMES + 200) * HOP_LENGTH, dtype=np.float32)
    video = np.zeros((2, 28, 28, 3), dtype=np.uint8)
    items = processor.info.parse_mm_data(
        {"image": images, "audio": (audio, SAMPLE_RATE), "video": video}
    )
    prompt = " text ".join(
        get_placeholder_str(mod, 1) for mod in ("video", "image", "audio", "image")
    )
    result = processor(prompt, items)
    ids = result["prompt_token_ids"]
    positions = result["mm_placeholders"]
    assert [r.get_num_embeds() for r in positions["image"]] == [5 * 256, 256]
    assert positions["video"][0].get_num_embeds() == 2 * 256
    assert positions["audio"][0].get_num_embeds() == 2 * 256
    assert (
        positions["video"][0].offset
        < positions["image"][0].offset
        < positions["audio"][0].offset
        < positions["image"][1].offset
    )
    for ranges in positions.values():
        for r in ranges:
            assert torch.equal(
                r.is_embed, torch.tensor(ids[r.offset : r.offset + r.length]) == 101
            )
    assert ids.count(45) == 1
    assert ids.count(103) == ids.count(105) == 0

    m, n, batch = next(
        group_and_batch_mm_kwargs(
            [("image", item) for item in result["mm_kwargs"]["image"]]
        )
    )
    assert (m, n) == ("image", 2)
    assert [len(views) for views in batch["image_context_ids"]] == [5, 1]
    assert [len(views) for views in batch["image_pixel_values"]] == [5, 1]
    assert batch["image_context_ids"][0][-1].unique().tolist() == [128847]
    assert batch["image_pixel_values"][0][-1].shape == (3, 728, 728)
    assert batch["image_pixel_values"][1][0].unique().tolist() == [255]


def test_cached_image_keeps_image_crop_layout_with_uuid_only(monkeypatch):
    processor = _processor(monkeypatch)
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    prompt = get_placeholder_str("image", 1)
    original = processor.info.parse_mm_data({"image": Image.new("RGB", (980, 980))})
    cached_only = processor.info.parse_mm_data({"image": [None]})
    first = processor(prompt, original, {"image": ["image-1"]}, cache=cache)
    second = processor(prompt, cached_only, {"image": ["image-1"]}, cache=cache)
    assert first["prompt_token_ids"] == second["prompt_token_ids"]
    assert second["mm_placeholders"]["image"][0].get_num_embeds() == 5 * 256
    assert cache.make_stats().hits == 1


@pytest.mark.parametrize("legacy_tiles", [False, True])
def test_release_image_layout_and_native_tile_ids(monkeypatch, legacy_tiles):
    processor = _processor(monkeypatch, release=True, legacy_tiles=legacy_tiles)
    images = [Image.new("RGB", (700, 700)), Image.new("RGB", (980, 980))]
    items = processor.info.parse_mm_data({"image": images})
    prompt = " text ".join([get_placeholder_str("image", 1)] * 2)
    result = processor(prompt, items)
    ids = result["prompt_token_ids"]
    assert ids.count(103) == ids.count(105) == 4
    assert ids.count(104) == 1
    assert ids.count(43) == 0
    views = [item["image_pixel_values"].data for item in result["mm_kwargs"]["image"]]
    assert [len(group) for group in views] == [1, 5]
    assert views[0][0].shape == (3, 700, 700)
    assert views[1][-1].shape == (3, 728, 728)
    assert processor._image_views(images[0], crop_enabled=True, detail="low")[
        0
    ].shape == (3, 756, 756)


def test_release_audio_uses_fixed_mel_boundaries():
    from vllm_ernie.models.ernie5_5.common.mm_preprocess.audio import split_mel

    mel = torch.arange(2 * CHUNK_FRAMES + 99).unsqueeze(0)
    chunks = split_mel(mel, enabled=True, max_time_steps=5408, fixed=True)
    assert [chunk.shape[-1] for chunk in chunks] == [CHUNK_FRAMES, CHUNK_FRAMES + 99]
    assert torch.equal(torch.cat(chunks, dim=-1), mel)


def test_release_tags_python_chat_slots_with_checkpoint_tile_names(monkeypatch):
    processor = _processor(monkeypatch, release=True, legacy_tiles=True)
    tokenizer = processor.info.get_tokenizer()
    placeholder = [100, 101, 102]
    tokens = remap_chat_placeholders(
        placeholder * 3, tokenizer, ["audio", "video", "image"]
    )
    assert tokens == [100, 103, 102, 100, 105, 102, *placeholder]
    items = processor.info.parse_mm_data(
        {
            "audio": (np.zeros(1600, dtype=np.float32), SAMPLE_RATE),
            "video": np.zeros((1, 28, 28, 3), dtype=np.uint8),
            "image": Image.new("RGB", (28, 28)),
        }
    )
    result = processor(tokens, items)
    assert result["prompt_token_ids"].count(101) == 3 * 256
    offsets = result["mm_placeholders"]
    assert (
        offsets["audio"][0].offset
        < offsets["video"][0].offset
        < offsets["image"][0].offset
    )


@pytest.mark.parametrize("nested", [False, True])
def test_release_image_details_keep_layout_through_partial_cache_hits(
    monkeypatch, nested
):
    processor = _processor(monkeypatch, release=True, legacy_tiles=True)
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    prompt = get_placeholder_str("image", 1) * 2
    kwargs = {"image_details": ["low", "high"]}
    if nested:
        kwargs = {"images_kwargs": kwargs}
    image = Image.new("RGB", (100, 100))
    for images, uuids, expected_hits in (
        ([image, image], ["same", "same"], 0),
        ([None, image], ["same", "other"], 1),
    ):
        items = processor.info.parse_mm_data({"image": images})
        result = processor(prompt, items, {"image": uuids}, kwargs, cache=cache)
        assert [r.get_num_embeds() for r in result["mm_placeholders"]["image"]] == [
            256,
            17 * 256,
        ]
        assert cache.make_stats().hits == expected_hits


def test_release_video_budget_and_dummy_include_audio_views(monkeypatch):
    processor = _processor(monkeypatch, release=True)
    info = processor.info
    info.ctx.model_config.multimodal_config.media_io_kwargs = {
        "video": {"num_frames": 2}
    }
    counts = {"video": 1}
    budget = info.get_mm_max_tokens_per_item(32768, counts)["video"]
    dummy_data = processor.dummy_inputs.get_dummy_mm_data(
        32768, counts, {"video": VideoDummyOptions(width=28, height=28)}
    )
    items = info.parse_mm_data(dummy_data)
    result = processor(get_placeholder_str("video", 1), items)
    assert result["mm_placeholders"]["video"][0].get_num_embeds() == budget == 4 * 256


def test_grayscale_video_frames_are_converted_to_rgb(monkeypatch):
    processor = _processor(monkeypatch, release=True)
    frames = np.full((1, 28, 28), 127, dtype=np.uint8)
    items = processor.info.parse_mm_data({"video": (frames, {})})
    result = processor(get_placeholder_str("video", 1), items)
    (view,) = result["mm_kwargs"]["video"][0]["video_features"].data
    assert view.shape == (3, 28, 28)
    assert view.unique().tolist() == [127]


def test_release_video_audio_respects_stream_timestamp(monkeypatch):
    decoders = pytest.importorskip("torchcodec.decoders")

    from vllm_ernie.models.ernie5_5.common.mm_preprocess.video import (
        _decode_segment_audio,
    )

    decoder = SimpleNamespace(
        metadata=SimpleNamespace(begin_stream_seconds=1.0, duration_seconds=1.0),
        get_samples_played_in_range=lambda *_: SimpleNamespace(
            data=torch.ones(2, SAMPLE_RATE), pts_seconds=1.0
        ),
    )
    monkeypatch.setattr(decoders, "AudioDecoder", lambda *args, **kwargs: decoder)
    monkeypatch.setattr(
        decoders,
        "get_container_metadata",
        lambda _: SimpleNamespace(best_audio_stream_index=1),
    )
    (waveform,) = _decode_segment_audio(b"sample", [(1, 0.0, 2.0)])
    np.testing.assert_array_equal(waveform[:SAMPLE_RATE], 0)
    np.testing.assert_array_equal(waveform[SAMPLE_RATE:], 1)


def test_release_video_uses_segment_midpoints():
    from vllm.multimodal.video_decoders.base import (
        VideoSourceMetadata,
        VideoTargetMetadata,
    )

    from vllm_ernie.models.ernie5_5.common.mm_preprocess.video import (
        ReleaseVideoBackend,
        frame_segments,
    )

    source = VideoSourceMetadata(total_frames_num=120, original_fps=10, duration=12)
    target = VideoTargetMetadata(num_frames=6, fps=-1, max_duration=300)
    indices = ReleaseVideoBackend.compute_frames_index_to_sample(source, target)
    assert indices == [12, 37, 62, 87, 105, 115]
    assert frame_segments(
        6, {"fps": 10, "duration": 12, "frames_indices": indices}, release=True
    ) == [(4, 0.0, 10.0), (2, 10.0, 12)]


def test_release_video_repeats_planned_frames_and_uses_context_budget(monkeypatch):
    from vllm.multimodal.video import VideoBackend
    from vllm.multimodal.video_decoders.base import (
        VideoSourceMetadata,
        VideoTargetMetadata,
    )

    from vllm_ernie.models.ernie5_5.common.mm_preprocess.video import (
        ReleaseVideoBackend,
        frame_segments,
    )

    def fake_load(cls, data, *, num_frames, fps, **kwargs):
        source = VideoSourceMetadata(12, 1.0, 12.0)
        target = VideoTargetMetadata(num_frames, fps, 300)
        indices = cls.compute_frames_index_to_sample(source, target, **kwargs)
        frames = np.broadcast_to(
            np.array(indices)[:, None, None, None], (len(indices), 14, 14, 3)
        )
        return frames, cls.create_hf_metadata(source, indices, "mock")

    monkeypatch.setattr(VideoBackend, "load_bytes", classmethod(fake_load))
    frames, metadata = ReleaseVideoBackend.load_bytes(b"sample", seq_len=32768)
    assert frames[:, 0, 0, 0].tolist() == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
        3,
        4,
        5,
        5,
        6,
        6,
        7,
        7,
        8,
        8,
        9,
        9,
        10,
        10,
        11,
        11,
        11,
    ]
    assert frame_segments(len(frames), metadata, release=True) == [
        (19, 0.0, 10.0),
        (5, 10.0, 12.0),
    ]
    source = VideoSourceMetadata(3600, 30.0, 120.0)
    target = VideoTargetMetadata(500, 2.0, 300)
    assert (
        len(
            ReleaseVideoBackend.compute_frames_index_to_sample(
                source, target, seq_len=32768
            )
        )
        == 93
    )


def test_release_video_audio_follows_each_segments_frames(monkeypatch):
    from vllm_ernie.models.ernie5_5.common.mm_preprocess.video import SEGMENT_AUDIO_KEY

    processor = _processor(monkeypatch, release=True)
    frames = np.zeros((3, 28, 28, 3), dtype=np.uint8)
    waveforms = [np.zeros(1600, dtype=np.float32), np.ones(800, dtype=np.float32)]
    metadata = {
        "fps": 1,
        "duration": 12.0,
        "frames_indices": [1, 6, 11],
        SEGMENT_AUDIO_KEY: waveforms,
    }
    items = processor.info.parse_mm_data({"video": (frames, metadata)})
    result = processor(get_placeholder_str("video", 1), items)
    ranges = result["mm_placeholders"]["video"]
    assert ranges[0].get_num_embeds() == 5 * 256
    video = result["mm_kwargs"]["video"][0]
    features = video["video_features"].data
    assert [feature.ndim for feature in features] == [3, 3, 2, 3, 2]
    assert torch.count_nonzero(features[2]) == 0
    config = processor.info.encoder_config
    assert [int(ids[0]) for ids in video["video_context_ids"].data] == [
        config.image_patch_token_id,
        config.image_patch_token_id,
        config.audio_patch_token_id,
        config.image_patch_token_id,
        config.audio_patch_token_id,
    ]
