# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ERNIE-5.5-Flash with a multimodal encoder and an ERNIE decoder."""

from collections.abc import Iterable, Sequence
from typing import ClassVar, Literal

import torch
from torch import nn
from torch.nn import functional as F

from vllm.config import VllmConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    StageMissingLayer,
    WeightsMapper,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors

from vllm_ernie.models.ernie5_5.common.encoder_config import (
    resolve_encoder_config,
)
from vllm_ernie.models.ernie5_5.common.mm_preprocess.processor import (
    FlashDummyInputsBuilder,
    FlashMultiModalProcessor,
    FlashProcessingInfo,
    get_placeholder_str,
)

from .encoder import ENCODER_WEIGHT_PREFIX, MultimodalEncoder
from .model import Ernie5_5AuxOutput, Ernie5_5ForCausalLM


@MULTIMODAL_REGISTRY.register_processor(
    FlashMultiModalProcessor,
    info=FlashProcessingInfo,
    dummy_inputs=FlashDummyInputsBuilder,
)
class Ernie5_5FlashForConditionalGeneration(
    nn.Module, SupportsMultiModal, SupportsPP, SupportsEagle3
):
    # Keep ids alongside merged embeddings so the decoder can select its
    # multimodal router bias on the latent rows during graph replay.
    requires_raw_input_tokens: ClassVar[Literal[True]] = True

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            ENCODER_WEIGHT_PREFIX: "encoder.",
            "model.projector.": "projector.",
            "model.mtp.": None,
            "model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
        }
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str:
        return get_placeholder_str(modality, i)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        encoder_config = resolve_encoder_config(config)
        self.configure_mm_token_handling(
            config.vocab_size, [config.latent_sentinel_token_id]
        )
        with self._mark_tower_model(vllm_config, {"image", "audio", "video"}):
            self.encoder = MultimodalEncoder(encoder_config)
            self.projector = nn.Linear(encoder_config.hidden_size, config.hidden_size)

        with self._mark_language_model(vllm_config):
            self.language_model = Ernie5_5ForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="projector",
            tower_model="encoder",
        )

    @property
    def secondary_weights(self) -> Iterable[DefaultModelLoader.Source]:
        return getattr(self.language_model, "secondary_weights", ())

    def _project(self, latents: torch.Tensor) -> torch.Tensor:
        # The checkpoint's aligner adds its bias after the GEMM has rounded.
        return F.linear(latents, self.projector.weight) + self.projector.bias

    def embed_multimodal(
        self,
        *,
        image_pixel_values: Sequence[Sequence[torch.Tensor]] | None = None,
        image_context_ids: Sequence[Sequence[torch.Tensor]] | None = None,
        audio_mel_features: Sequence[Sequence[torch.Tensor]] | None = None,
        audio_context_ids: Sequence[Sequence[torch.Tensor]] | None = None,
        video_features: Sequence[Sequence[torch.Tensor]] | None = None,
        video_context_ids: Sequence[Sequence[torch.Tensor]] | None = None,
    ) -> MultiModalEmbeddings:
        outputs: list[torch.Tensor] = []
        for features, context_ids, encode in (
            (image_pixel_values, image_context_ids, self.encoder.forward_images),
            (audio_mel_features, audio_context_ids, self.encoder.forward_audio),
            (video_features, video_context_ids, self._encode_video),
        ):
            if features is None:
                continue
            if context_ids is None:
                raise ValueError(
                    "ERNIE-5.5-Flash media features require encoder context IDs"
                )
            counts = [len(views) for views in features]
            pairs = [
                (ids, view)
                for item_ids, views in zip(context_ids, features, strict=True)
                for ids, view in zip(item_ids, views, strict=True)
            ]
            if pairs:
                latents = self._project(encode(pairs))
                outputs.extend(batch.flatten(0, 1) for batch in latents.split(counts))
        return outputs

    def _encode_video(
        self, pairs: Sequence[tuple[torch.Tensor, torch.Tensor]]
    ) -> torch.Tensor:
        frame_indices = []
        audio_indices = []
        for index, (_, view) in enumerate(pairs):
            if view.ndim == 3:
                frame_indices.append(index)
            elif view.ndim == 2:
                audio_indices.append(index)
            else:
                raise ValueError("Expected a CHW video frame or an audio mel feature")
        if not audio_indices:
            return self.encoder.forward_video(pairs)

        frames = self.encoder.forward_video([pairs[i] for i in frame_indices])
        audio = self.encoder.forward_audio([pairs[i] for i in audio_indices])
        by_index = dict(zip(frame_indices, frames.unbind(), strict=True))
        by_index.update(zip(audio_indices, audio.unbind(), strict=True))
        return torch.stack([by_index[i] for i in range(len(pairs))])

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | Ernie5_5AuxOutput:
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
        )

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.language_model.set_aux_hidden_state_layers(layers)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def process_weights_after_loading(self) -> None:
        if not isinstance(self.encoder, StageMissingLayer):
            self.encoder.process_weights_after_loading()
        if not isinstance(self.language_model, StageMissingLayer):
            self.language_model.process_weights_after_loading()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        language_model = self.language_model
        if isinstance(language_model, StageMissingLayer):
            return AutoWeightsLoader(self).load_weights(
                weights, mapper=self.hf_to_vllm_mapper
            )
        # InstantTensor can interleave encoder and decoder shards. A recursive
        # loader call sees only the current contiguous run of decoder weights.
        language_model._nested_weight_loader = True
        try:
            loaded = AutoWeightsLoader(self).load_weights(
                weights, mapper=self.hf_to_vllm_mapper
            )
        finally:
            language_model._nested_weight_loader = False
        prefix = "language_model."
        language_model.validate_loaded_weights(
            {name.removeprefix(prefix) for name in loaded if name.startswith(prefix)}
        )
        return loaded

    @staticmethod
    def is_unused_checkpoint_weight(name: str) -> bool:
        # The bundled draft is outside the target model's weight tree.
        return name.startswith("model.mtp.")
