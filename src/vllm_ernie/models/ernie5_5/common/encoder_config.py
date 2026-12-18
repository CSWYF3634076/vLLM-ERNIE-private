# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for the multimodal tower in ERNIE-5.5-Flash exports."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace


@dataclass(frozen=True)
class MultimodalEncoderConfig:
    img_size: int = 728
    patch_size: int = 14
    embed_dim: int = 768
    num_mel_bins: int = 128
    audio_max_position_embeddings: int = 1500
    audio_max_time_steps: int = 5408

    hidden_size: int = 1280
    intermediate_size: int = 6848
    moe_intermediate_size: int = 896
    num_hidden_layers: int = 12
    num_attention_heads: int = 10
    num_key_value_heads: int = 10
    first_k_dense_replace: int = 1
    n_routed_experts: int = 64
    n_shared_experts: int = 2
    num_experts_per_tok: int = 6
    routed_scaling_factor: float = 1.0
    norm_topk_prob: bool = False
    vocab_size: int = 129280
    max_position_embeddings: int = 8192
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    n_queries_short: int = 256
    n_queries_long: int = 4096
    disable_long_query: bool = False
    image_patch_token_id: int = 128847
    audio_patch_token_id: int = 128848
    context_start_token_id: int = 100
    context_token_id: int = 101
    context_end_token_id: int = 102
    latent_sentinel_token_id: int = 101

    def __post_init__(self) -> None:
        if self.num_attention_heads != self.num_key_value_heads:
            raise ValueError("multimodal encoder requires full multi-head attention")
        if self.num_attention_heads <= 0 or self.hidden_size % (
            2 * self.num_attention_heads
        ):
            raise ValueError("multimodal encoder requires an even attention head dim")
        if self.n_queries_short <= 0 or (
            not self.disable_long_query and self.n_queries_long <= 0
        ):
            raise ValueError("multimodal encoder query sets must have positive lengths")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def n_queries(self, use_long_query: bool) -> int:
        if use_long_query and self.disable_long_query:
            raise ValueError("This encoder checkpoint contains only short queries")
        return self.n_queries_long if use_long_query else self.n_queries_short


def _config_fields(config) -> Mapping:
    return config if isinstance(config, Mapping) else vars(config)


def resolve_encoder_config(config) -> MultimodalEncoderConfig:
    """Read the encoder block of an HF composite config or its JSON mapping."""
    if isinstance(config, MultimodalEncoderConfig):
        return config
    root = _config_fields(config)
    sentinel = root.get("latent_sentinel_token_id")
    legacy_sentinel = root.get("hyperbody_context_token_id")
    if sentinel is None:
        sentinel = legacy_sentinel
    elif legacy_sentinel is not None and int(legacy_sentinel) != int(sentinel):
        raise ValueError("ERNIE-5.5-Flash latent sentinel IDs must agree")
    raw = root.get("encoder_config")
    if raw is None:
        raise ValueError("ERNIE-5.5-Flash config is missing encoder_config")
    if isinstance(raw, MultimodalEncoderConfig):
        return (
            raw
            if sentinel is None
            else replace(raw, latent_sentinel_token_id=int(sentinel))
        )
    raw = _config_fields(raw)
    vision = _config_fields(raw.get("vision_config") or {})
    audio = _config_fields(raw.get("audio_config") or {})
    combined = {**vision, **audio, **raw}
    values = {
        f.name: combined[f.name]
        for f in fields(MultimodalEncoderConfig)
        if f.name in combined
    }

    # Read legacy checkpoint keys into the encoder's query fields.
    lengths = raw.get("hyperencoder_query_lengths")
    if lengths:
        if len(lengths) != 2:
            raise ValueError("hyperencoder_query_lengths must contain [short, long]")
        values.setdefault("n_queries_short", int(lengths[0]))
        values.setdefault("n_queries_long", int(lengths[1]))
    else:
        values.setdefault(
            "n_queries_short", int(raw.get("hyperencoder_query_length", 256))
        )
    values.setdefault(
        "disable_long_query",
        bool(
            raw.get("hyperencoder_disable_long_query", "n_queries_long" not in values)
        ),
    )
    for field, key in (
        ("context_start_token_id", "context_start_token_id"),
        ("context_token_id", "multimodal_context_token_id"),
        ("context_end_token_id", "context_end_token_id"),
    ):
        if root.get(key) is not None:
            values.setdefault(field, int(root[key]))
    if legacy_sentinel is not None:
        values.setdefault("context_token_id", int(legacy_sentinel))
    if sentinel is None:
        values.setdefault(
            "latent_sentinel_token_id", values.get("context_token_id", 101)
        )
    else:
        values["latent_sentinel_token_id"] = int(sentinel)
    return MultimodalEncoderConfig(**values)
