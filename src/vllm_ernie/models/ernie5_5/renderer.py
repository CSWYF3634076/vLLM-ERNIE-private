# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE 5.5 chat renderer.

Newer ERNIE 5.5 checkpoints ship a Python chat protocol (``ErnieChatTokenizer``
with ``render_chat`` / ``encode_segments``) instead of a Jinja template.
Rendering to text and re-tokenizing would turn marker strings quoted in user or
tool text into control tokens, so such prompts are encoded segment by segment:
only renderer-emitted markers become added-token ids.

The Python protocol is used even when the checkpoint also ships
``chat_template.jinja``. An explicit ``--chat-template`` (or a trusted request
``chat_template``) renders that Jinja through ``HfRenderer`` and HF's own
``apply_chat_template``, since ``ErnieChatTokenizer`` rejects template overrides.
"""

import functools
import inspect
from collections.abc import Sequence
from types import MethodType
from typing import Any

from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from vllm.inputs import MultiModalDataDict, MultiModalUUIDDict
from vllm.logger import init_logger
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ChatTemplateContentFormat,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.renderers.hf import (
    HfRenderer,
    resolve_chat_template_content_format,
    safe_apply_chat_template,
)
from vllm.renderers.inputs import DictPrompt, TokPrompt
from vllm.renderers.inputs.preprocess import parse_dec_only_prompt
from vllm.renderers.params import ChatParams
from vllm.utils.async_utils import make_async

logger = init_logger(__name__)

_MEDIA_MODALITIES = ("image", "audio", "video")
# Passed by vLLM to every HF chat template, not chat protocol options.
_SERVING_KWARGS = frozenset({"chat_template", "return_dict", "tokenize", "documents"})


def uses_python_chat(tokenizer: Any, chat_template: str | None) -> bool:
    """Whether to render with the tokenizer's Python chat protocol.

    A template shipped with the tokenizer does not count; only an explicit
    ``chat_template`` selects Jinja.
    """
    return (
        chat_template is None
        and callable(getattr(tokenizer, "render_chat", None))
        and callable(getattr(tokenizer, "encode_segments", None))
    )


@functools.cache
def _accepted_kwargs(tokenizer_cls: type) -> frozenset[str] | None:
    """Keyword names accepted by the protocol's ``render_chat``.

    ``ErnieChatTokenizer.render_chat`` forwards ``**kwargs`` to the
    module-level ``render_chat`` of its remote-code module, whose signature is
    explicit. ``None`` means the accepted names are unknown.
    """
    module = inspect.getmodule(tokenizer_cls.render_chat)
    for fn in (getattr(module, "render_chat", None), tokenizer_cls.render_chat):
        if not callable(fn):
            continue
        try:
            params = inspect.signature(fn).parameters.values()
        except (TypeError, ValueError):
            continue
        if any(p.kind is p.VAR_KEYWORD for p in params):
            continue
        return frozenset(
            p.name
            for p in params
            if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
        )
    return None


def render_chat_kwargs(tokenizer: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop the kwargs ``render_chat`` would reject.

    Jinja silently ignores variables a template never reads; the Python
    renderer raises instead. ``None`` values are dropped too, so that vLLM's
    request defaults (e.g. ``reasoning_effort=None``) keep the protocol's own
    defaults.
    """
    accepted = _accepted_kwargs(type(tokenizer))
    kept: dict[str, Any] = {}
    for key, value in kwargs.items():
        if key == "tools" or value is None or key in _SERVING_KWARGS:
            continue
        if accepted is not None and key not in accepted:
            logger.warning_once(
                "Ignoring chat_template_kwargs[%r]: not accepted by %s.render_chat",
                key,
                type(tokenizer).__name__,
            )
            continue
        kept[key] = value
    return kept


class Ernie5_5Renderer(HfRenderer):
    """``HfRenderer`` that renders the ERNIE Python chat protocol to ids."""

    def __init__(self, config, tokenizer) -> None:
        super().__init__(config, tokenizer)
        self._render_ids_async = make_async(
            self._render_multimodal_ids, executor=self._executor
        )
        if uses_python_chat(self.tokenizer, None):
            # The HfRenderer path is only reached with an explicit template.
            self.tokenizer.apply_chat_template = MethodType(
                PreTrainedTokenizerBase.apply_chat_template, self.tokenizer
            )

    def _render_ids(
        self,
        conversation: list[ConversationMessage],
        params: ChatParams,
    ) -> list[int]:
        tokenizer = self.get_tokenizer()
        kwargs = params.chat_template_kwargs
        try:
            rendered = tokenizer.render_chat(
                conversation,
                tools=kwargs.get("tools"),
                **render_chat_kwargs(tokenizer, kwargs),
            )
            return list(tokenizer.encode_segments(rendered.segments))
        except ValueError:
            raise
        except (TypeError, KeyError) as e:
            # Malformed request content; surface as a request error.
            raise ValueError(str(e)) from e

    def _uses_release_preprocessing(self) -> bool:
        from .common.mm_preprocess.profile import uses_release_preprocessing

        return uses_release_preprocessing(getattr(self.model_config, "hf_config", None))

    def _get_content_format(self, params: ChatParams) -> ChatTemplateContentFormat:
        tokenizer = self.get_tokenizer()
        if uses_python_chat(tokenizer, params.chat_template):
            return "openai"
        return resolve_chat_template_content_format(
            chat_template=params.chat_template,
            tools=params.chat_template_kwargs.get("tools"),
            given_format=params.chat_template_content_format,
            tokenizer=tokenizer,
            model_config=self.model_config,
        )

    def _render_multimodal_ids(
        self,
        conversation: list[ConversationMessage],
        params: ChatParams,
        mm_data: MultiModalDataDict | None,
    ) -> list[int]:
        python_chat = uses_python_chat(self.tokenizer, params.chat_template)
        if python_chat and (
            not mm_data or mm_data.keys().isdisjoint(_MEDIA_MODALITIES)
        ):
            return self._render_ids(conversation, params)

        from vllm_ernie.models.ernie5_5.common.mm_preprocess.processor import (
            get_tokenized_placeholder_str,
            remap_chat_placeholders,
        )

        rendered_conversation = []
        modalities = []
        for message in conversation:
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    kind = part["type"]
                    if kind in _MEDIA_MODALITIES:
                        modalities.append(kind)
                        part = {**part, "type": f"{kind}_url"}
                    parts.append(part)
                message = {**message, "content": parts}
            rendered_conversation.append(message)

        tokenizer = self.get_tokenizer()
        if python_chat:
            ids = self._render_ids(rendered_conversation, params)
            return remap_chat_placeholders(ids, tokenizer, modalities)

        kwargs = params.get_apply_chat_template_kwargs()
        template = tokenizer.get_chat_template(
            params.chat_template, tools=kwargs.get("tools")
        )
        # vLLM's OpenAI parser keeps the video slot but strips the URL object.
        template = template.replace(
            "if content_item.video_url.subtitles is defined",
            "if content_item.video_url is defined and "
            "content_item.video_url.subtitles is defined",
        )
        placeholders = {}
        for kind in _MEDIA_MODALITIES:
            placeholder = get_tokenized_placeholder_str(tokenizer, kind)
            template = template.replace(
                f"<{kind}_start><|{kind}@placeholder|><{kind}_end>", placeholder
            )
            placeholders[kind] = tokenizer.encode(placeholder, add_special_tokens=False)
        kwargs.update(chat_template=template, tokenize=True)
        ids = safe_apply_chat_template(
            self.model_config, tokenizer, rendered_conversation, **kwargs
        )
        if not modalities:
            # String templates receive placeholders inserted by vLLM's parser.
            return ids
        rendered_modalities = [
            kind
            for offset in range(len(ids))
            for kind, marker in placeholders.items()
            if ids[offset : offset + len(marker)] == marker
        ]
        if rendered_modalities != modalities:
            raise ValueError(
                "ERNIE-5.5-Flash requires one matching prompt placeholder per media "
                "item"
            )
        return ids

    def _multimodal_media_io_kwargs(
        self, messages: list[ChatCompletionMessageParam], params: ChatParams
    ) -> dict[str, dict[str, Any]] | None:
        hf_config = self.model_config.hf_config
        if self.model_config.multimodal_config is None or not getattr(
            hf_config, "encoder_config", None
        ):
            return params.media_io_kwargs

        from vllm.multimodal.media.connector import merge_media_io_kwargs

        from vllm_ernie.models.ernie5_5.common.encoder_config import (
            resolve_encoder_config,
        )
        from vllm_ernie.models.ernie5_5.common.mm_preprocess.video import (
            RELEASE_DEFAULT_FPS,
            RELEASE_VIDEO_BACKEND,
            VIDEO_BACKEND,
            video_frame_limit,
        )

        config = self.model_config.get_multimodal_config()
        media_io_kwargs = (
            merge_media_io_kwargs(config.media_io_kwargs, params.media_io_kwargs) or {}
        )
        video = media_io_kwargs.setdefault("video", {})
        release_preprocessing = self._uses_release_preprocessing()
        video.setdefault(
            "video_backend",
            RELEASE_VIDEO_BACKEND if release_preprocessing else VIDEO_BACKEND,
        )
        release_backend = video["video_backend"] == RELEASE_VIDEO_BACKEND
        sampling_options = {"fps": "fps", "max_frames": "num_frames"}
        if release_backend:
            sampling_options["use_audio"] = "use_audio"
            video.setdefault("use_audio", True)
            video.setdefault("backend", "torchcodec")
            video.setdefault("fps", RELEASE_DEFAULT_FPS)
        latents = resolve_encoder_config(hf_config).n_queries_short
        seq_len = self.model_config.max_model_len
        limit = video_frame_limit(
            seq_len,
            latents,
            (config.media_io_kwargs or {}).get("video", {}).get("num_frames"),
            release=release_preprocessing,
        )

        # vLLM's media connector decodes all videos in a request with one policy.
        policies = []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, (list, tuple)):
                continue
            for part in content:
                if not isinstance(part, dict) or "video_url" not in part:
                    continue
                source = part["video_url"]
                overrides = (
                    {
                        dest: source[key]
                        for key, dest in sampling_options.items()
                        if source.get(key) is not None
                    }
                    if isinstance(source, dict)
                    else {}
                )
                policies.append({**video, **overrides})

        for policy in policies or [video]:
            frames = policy.get("num_frames", limit)
            if frames != -1 and frames < 1:
                raise ValueError(
                    "ERNIE-5.5-Flash video num_frames must be positive or -1"
                )
            policy["num_frames"] = limit if frames == -1 else min(frames, limit)
        if policies:
            if any(policy != policies[0] for policy in policies[1:]):
                raise ValueError(
                    "ERNIE-5.5-Flash videos in one request must use the same "
                    "fps, max_frames and use_audio settings"
                )
            video.update(policies[0])
        if release_backend:
            video.update(seq_len=seq_len, latents=latents)
        media_io_kwargs.setdefault("image", {}).setdefault("image_mode", None)
        return media_io_kwargs

    def _apply_prompt_extras(
        self, prompts: Sequence[TokPrompt], prompt_extras: dict[str, Any] | None
    ) -> None:
        for prompt in prompts:
            extras = dict(prompt_extras or {})
            for key in ("media_io_kwargs", "mm_processor_kwargs"):
                if key in prompt:
                    extras[key] = prompt[key]
            super()._apply_prompt_extras([prompt], extras)

    def _image_detail_kwargs(
        self, messages: list[ChatCompletionMessageParam], params: ChatParams
    ) -> dict[str, Any] | None:
        if not self._uses_release_preprocessing():
            return None
        details = []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, (list, tuple)):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                if any(
                    key in part for key in ("image_url", "image_pil", "image_embeds")
                ):
                    image = part.get("image_url")
                    details.append(
                        image.get("detail") if isinstance(image, dict) else None
                    )
                elif part.get("type") == "input_image":
                    details.append(part.get("detail"))
        if not any(detail is not None for detail in details):
            return None
        kwargs = params.mm_processor_kwargs or {}
        image_options = kwargs.get("images_kwargs", {})
        default = image_options.get("detail", kwargs.get("detail", "auto"))
        return {
            **kwargs,
            "images_kwargs": {
                **image_options,
                "image_details": [
                    default if detail is None else detail for detail in details
                ],
            },
        }

    def _to_prompt(
        self,
        token_ids: list[int],
        mm_data: MultiModalDataDict | None,
        mm_uuids: MultiModalUUIDDict | None,
        media_io: dict[str, dict[str, Any]] | None,
        image_detail_kwargs: dict[str, Any] | None,
    ) -> DictPrompt:
        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
            if media_io:
                prompt["media_io_kwargs"] = media_io
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        if image_detail_kwargs is not None:
            prompt["mm_processor_kwargs"] = image_detail_kwargs
        return prompt

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        if not (
            uses_python_chat(self.tokenizer, params.chat_template)
            or self._uses_release_preprocessing()
        ):
            return super().render_messages(messages, params)

        media_io = self._multimodal_media_io_kwargs(messages, params)
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format=self._get_content_format(params),
            media_io_kwargs=media_io,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        token_ids = self._render_multimodal_ids(conversation, params, mm_data)
        return conversation, self._to_prompt(
            token_ids,
            mm_data,
            mm_uuids,
            media_io,
            self._image_detail_kwargs(messages, params),
        )

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        if not (
            uses_python_chat(self.tokenizer, params.chat_template)
            or self._uses_release_preprocessing()
        ):
            return await super().render_messages_async(messages, params)

        media_io = self._multimodal_media_io_kwargs(messages, params)
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format=self._get_content_format(params),
            media_io_kwargs=media_io,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        token_ids = await self._render_with_timeout(
            self._render_ids_async(conversation, params, mm_data)
        )
        return conversation, self._to_prompt(
            token_ids,
            mm_data,
            mm_uuids,
            media_io,
            self._image_detail_kwargs(messages, params),
        )
