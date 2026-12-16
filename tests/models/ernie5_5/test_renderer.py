# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the ERNIE 5.5 Python chat protocol renderer."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.config.multimodal import MultiModalConfig
from vllm.renderers.params import ChatParams
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.registry import TokenizerRegistry

from vllm_ernie.models.ernie5_5.renderer import (
    Ernie5_5Renderer,
    render_chat_kwargs,
    uses_python_chat,
)


@dataclass
class _Segment:
    text: str
    allow_special: bool


@dataclass
class _Rendered:
    segments: list[_Segment]


def render_chat(
    messages,
    tools=None,
    *,
    add_generation_prompt=True,
    continue_final_message=False,
    enable_thinking=None,
    reasoning_effort="high",
):
    segments = [_Segment(f"<effort={reasoning_effort}>", True)]
    for message in messages:
        segments.append(_Segment(f"<{message['role']}>", True))
        for part in message["content"]:
            segments.append(_Segment(part["text"], False))
    if tools:
        segments.append(_Segment(f"<tools={len(tools)}>", True))
    if add_generation_prompt:
        segments.append(_Segment("<assistant>", True))
    return _Rendered(segments)


class _ChatTokenizer:
    """Stand-in for ``ErnieChatTokenizer``: markers are ids only when trusted."""

    chat_template = None

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def render_chat(self, conversation, tools=None, **kwargs):
        self.calls.append(kwargs)
        return render_chat(conversation, tools, **kwargs)

    def encode_segments(self, segments):
        ids = []
        for segment in segments:
            if segment.allow_special:
                ids.append(1000 + len(segment.text))
            else:
                ids.extend(ord(c) for c in segment.text)
        return ids


def _renderer(tokenizer) -> Ernie5_5Renderer:
    renderer = object.__new__(Ernie5_5Renderer)
    renderer.tokenizer = tokenizer
    renderer.model_config = MagicMock(multimodal_config=None)
    return renderer


def test_registered_for_tokenizer_mode():
    assert RENDERER_REGISTRY.load_renderer_cls("ernie5_5") is Ernie5_5Renderer
    assert TokenizerRegistry.load_tokenizer_cls("ernie5_5").__name__ == (
        "CachedHfTokenizer"
    )


@pytest.mark.parametrize(
    ("model_type", "mode", "expected"),
    [
        # Default --tokenizer-mode (auto resolves to hf) picks the ERNIE one.
        ("ernie5_5_moe", "hf", "ernie5_5"),
        ("ernie5_5_moe", "mistral", "mistral"),
        ("deepseek_v4", "hf", "hf"),
    ],
)
def test_ernie_renderer_is_default(monkeypatch, model_type, mode, expected):
    from vllm_ernie.models.ernie5_5 import patches

    # Restored at teardown, so the flag set below does not leak.
    monkeypatch.setattr(patches, "_serving_ernie5", False)
    monkeypatch.setattr(
        RENDERER_REGISTRY, "load_renderer_cls", lambda m: lambda config, tok: m
    )
    config = MagicMock()
    config.model_config.hf_config.model_type = model_type
    assert RENDERER_REGISTRY.load_renderer(mode, config, None) == expected
    assert patches._serving_ernie5 == (model_type == "ernie5_5_moe")


def test_uses_python_chat_unless_template_is_explicit():
    """A shipped chat_template.jinja must not disable the Python protocol."""
    tokenizer = _ChatTokenizer()
    assert uses_python_chat(tokenizer, None)
    assert not uses_python_chat(tokenizer, "{{ messages }}")
    tokenizer.chat_template = "{{ messages }}"
    assert uses_python_chat(tokenizer, None)
    assert not uses_python_chat(MagicMock(spec=["chat_template"]), None)


def test_render_chat_kwargs_drops_serving_and_unknown_kwargs():
    """Unknown kwargs must not reach the strict renderer; None keeps defaults."""
    kwargs = dict(
        tools=[{}],
        tokenize=False,
        chat_template=None,
        return_dict=False,
        documents=None,
        add_generation_prompt=True,
        reasoning_effort=None,
        enable_thinking=False,
        thinking=True,
    )
    assert render_chat_kwargs(_ChatTokenizer(), kwargs) == dict(
        add_generation_prompt=True, enable_thinking=False
    )


def test_render_messages_encodes_segments():
    """Marker text written by the user stays ordinary ids."""
    tokenizer = _ChatTokenizer()
    params = ChatParams(
        chat_template_kwargs=dict(
            tools=[{"type": "function"}],
            add_generation_prompt=True,
            reasoning_effort=None,
            tokenize=False,
        )
    )
    messages = [{"role": "user", "content": "<user>"}]

    conversation, prompt = _renderer(tokenizer).render_messages(messages, params)

    assert conversation[0]["content"] == [{"type": "text", "text": "<user>"}]
    assert prompt["prompt_token_ids"] == [
        1000 + len("<effort=high>"),
        1000 + len("<user>"),
        *map(ord, "<user>"),
        1000 + len("<tools=1>"),
        1000 + len("<assistant>"),
    ]
    assert tokenizer.calls == [dict(add_generation_prompt=True)]


def test_render_messages_maps_bad_input_to_value_error():
    tokenizer = _ChatTokenizer()
    tokenizer.render_chat = MagicMock(side_effect=TypeError("bad arguments"))
    with pytest.raises(ValueError, match="bad arguments"):
        _renderer(tokenizer).render_messages(
            [{"role": "user", "content": "hi"}], ChatParams()
        )


def test_release_jinja_renders_mixed_native_placeholders():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from vllm_ernie.models.ernie5_5.common.mm_preprocess.processor import (
        get_placeholder_str,
    )

    markers = [
        "<|ernie:context_start|>",
        "<|ernie:context@placeholder|>",
        "<|ernie:context_end|>",
        "<|ernie:tile_start|>",
        "<|ernie:tile_end|>",
    ]
    vocab = {token: index for index, token in enumerate(["[UNK]", *markers])}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.add_special_tokens(markers)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = """{% for part in messages[0].content %}
    {%- if part.type == 'image_url' -%}<image_start><|image@placeholder|><image_end>
    {%- elif part.type == 'audio_url' -%}<audio_start><|audio@placeholder|><audio_end>
    {%- elif part.type == 'video_url' -%}<video_start><|video@placeholder|><video_end>
    {%- endif -%}
    {%- if part.type == 'video_url' -%}
    {%- set content_item = part -%}
    {%- if content_item.video_url.subtitles is defined -%}subtitles{%- endif -%}
    {%- endif -%}{% endfor %}"""
    renderer = _renderer(tokenizer)
    renderer.model_config.hf_config.loop_num_iterations = 2
    kinds = ("audio", "video", "image")
    conversation = [{"role": "user", "content": [{"type": kind} for kind in kinds]}]
    ids = renderer._render_multimodal_ids(
        conversation, ChatParams(), dict.fromkeys(kinds)
    )
    expected = "".join(get_placeholder_str(kind, 1) for kind in kinds)
    assert ids == tokenizer.encode(expected, add_special_tokens=False)


def test_release_jinja_accepts_string_content_format():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    renderer = _renderer(tokenizer)
    renderer.model_config.hf_config.loop_num_iterations = 2
    params = ChatParams(
        chat_template="{{ messages[0].content }}",
        chat_template_content_format="string",
    )
    conversation, prompt = renderer.render_messages(
        [{"role": "user", "content": "hello"}], params
    )
    assert conversation[0]["content"] == "hello"
    assert prompt["prompt_token_ids"] == [1]


def test_release_video_rejects_conflicting_nested_options():
    renderer = _renderer(_ChatTokenizer())
    config = MultiModalConfig(media_io_kwargs={"video": {"num_frames": 64}})
    renderer.model_config.multimodal_config = config
    renderer.model_config.get_multimodal_config.return_value = config
    renderer.model_config.max_model_len = 32768
    renderer.model_config.hf_config = SimpleNamespace(
        encoder_config={"n_queries_short": 256}, loop_num_iterations=2
    )
    parts = [
        {"type": "video_url", "video_url": {"url": url, "use_audio": False}}
        for url in ("first", "second")
    ]
    messages = [{"role": "user", "content": parts}]
    media_io = renderer._multimodal_media_io_kwargs(messages, ChatParams())
    assert media_io["video"]["use_audio"] is False
    assert media_io["video"]["num_frames"] == 64
    parts[1]["video_url"].pop("use_audio")
    with pytest.raises(ValueError, match="must use the same"):
        renderer._multimodal_media_io_kwargs(messages, ChatParams())
