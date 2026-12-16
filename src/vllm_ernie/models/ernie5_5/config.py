# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from copy import deepcopy
from typing import Any

from transformers import PretrainedConfig

from . import ERNIE_FLASH_ARCH


class Ernie5_5Config(PretrainedConfig):
    """Config for ERNIE 5 hybrid MLA (`Ernie5_5_MoeForCausalLM`, `ernie5_5_moe`)."""

    model_type = "ernie5_5_moe"

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs):
        if (
            cls is Ernie5_5Config
            and isinstance(config_dict.get("encoder_config"), dict)
            and any(
                isinstance(config_dict.get(key), dict)
                for key in ("text_config", "decoder_config")
            )
        ):
            return Ernie5_5FlashConfig.from_dict(config_dict, **kwargs)
        return super().from_dict(config_dict, **kwargs)

    def __init__(
        self,
        vocab_size: int = 201216,
        hidden_size: int = 4096,
        num_hidden_layers: int = 43,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 1,
        head_dim: int = 512,
        q_lora_rank: int = 1024,
        kv_lora_rank: int = 512,
        qk_nope_head_dim: int = 448,
        qk_rope_head_dim: int = 64,
        o_groups: int = 8,
        o_lora_rank: int = 1024,
        sliding_window: int = 128,
        compress_ratios: list[int] | None = None,
        hybrid_mla_num_attention_heads: int = 64,
        hybrid_mla_q_lora_rank: int = 1024,
        hybrid_mla_kv_lora_rank: int = 512,
        hybrid_mla_qk_nope_head_dim: int = 192,
        hybrid_mla_qk_rope_head_dim: int = 64,
        hybrid_mla_v_head_dim: int = 256,
        index_n_heads: int = 64,
        index_head_dim: int = 128,
        index_topk: int = 2048,
        enable_flashindexer: bool = False,
        max_position_embeddings: int = 200192,
        rope_theta: float = 2500000.0,
        compress_rope_theta: float = 160000.0,
        rope_scaling: dict[str, Any] | None = None,
        rope_parameters: dict[str, Any] | None = None,
        rms_norm_eps: float = 1e-6,
        hc_mult: int = 4,
        hc_sinkhorn_iters: int = 20,
        hc_eps: float = 1e-6,
        intermediate_size: int = 14336,
        moe_intermediate_size: int = 2048,
        moe_latent_size: int = 2048,
        n_routed_experts: int = 512,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 10,
        first_k_dense_replace: int = 1,
        routed_scaling_factor: float = 3.0,
        norm_topk_prob: bool = True,
        hidden_act: str = "situ",
        activation_situ_beta: float = 4.0,
        activation_situ_linear_beta: float = 25.0,
        multimax: str | None = "lm_head",
        num_nextn_predict_layers: int = 1,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.o_groups = o_groups
        self.o_lora_rank = o_lora_rank
        self.sliding_window = sliding_window
        self.compress_ratios = (
            compress_ratios
            if compress_ratios is not None
            else [128] * (num_hidden_layers + num_nextn_predict_layers)
        )
        self.hybrid_mla_num_attention_heads = hybrid_mla_num_attention_heads
        self.hybrid_mla_q_lora_rank = hybrid_mla_q_lora_rank
        self.hybrid_mla_kv_lora_rank = hybrid_mla_kv_lora_rank
        self.hybrid_mla_qk_nope_head_dim = hybrid_mla_qk_nope_head_dim
        self.hybrid_mla_qk_rope_head_dim = hybrid_mla_qk_rope_head_dim
        self.hybrid_mla_v_head_dim = hybrid_mla_v_head_dim
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_topk = index_topk
        self.enable_flashindexer = enable_flashindexer
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.compress_rope_theta = compress_rope_theta
        # Consumed by the HCA layers only; DSA layers use mla_rope_parameters.
        self.rope_parameters = (
            rope_scaling
            or rope_parameters
            or {
                "rope_type": "default",
                "rope_theta": rope_theta,
            }
        )
        self.rms_norm_eps = rms_norm_eps
        self.hc_mult = hc_mult
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.hc_eps = hc_eps
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.first_k_dense_replace = first_k_dense_replace
        self.routed_scaling_factor = routed_scaling_factor
        self.norm_topk_prob = norm_topk_prob
        self.hidden_act = hidden_act
        self.activation_situ_beta = activation_situ_beta
        self.activation_situ_linear_beta = activation_situ_linear_beta
        self.multimax = multimax
        self.num_nextn_predict_layers = num_nextn_predict_layers
        if dspark := kwargs.get("dspark_draft"):
            # DSpark draft checkpoint: expose the fields the speculator reads.
            self.dspark_target_layer_ids = dspark["feature_layer_ids"]
            self.dspark_markov_rank = dspark.get("markov_rank", 0)
            self.enable_confidence_head = dspark.get("enable_confidence_head", False)
            kwargs.setdefault("mask_token_id", dspark["mask_token_id"])
        # The trainer computes logits (and multimax) in fp32.
        kwargs.setdefault("head_dtype", "float32")
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    @property
    def bundles_dspark_draft(self) -> bool:
        """Whether this is a target config whose checkpoint bundles a DSpark
        draft under `model.mtp.*`, described by the top-level `dspark_*` keys.
        """
        layer_ids = getattr(self, "dspark_target_layer_ids", None)
        return bool(layer_ids) and self.num_hidden_layers > len(layer_ids)

    def to_bundled_dspark_draft(self) -> None:
        """Reshape a target config that bundles a DSpark draft into the
        draft's, matching a standalone draft export."""
        num_layers = len(self.dspark_target_layer_ids)
        self.num_hidden_layers = num_layers
        # The draft layers are HCA layers.
        self.compress_ratios = [max(self.compress_ratios)] * num_layers
        self.first_k_dense_replace = 0
        if getattr(self, "mask_token_id", None) is None:
            self.mask_token_id = self.dspark_noise_token_id
        # Assume the head is present and let weight loading drop it if missing.
        if getattr(self, "enable_confidence_head", None) is None:
            self.enable_confidence_head = True
        self.dspark_bundled_in_target = True

    def decoder_loop_range(self) -> range:
        iterations = int(getattr(self, "loop_num_iterations", 1) or 1)
        if iterations < 1:
            raise ValueError("loop_num_iterations must be positive")
        if iterations == 1:
            return range(0)
        start = int(getattr(self, "loop_layer_start", 0) or 0)
        end = getattr(self, "loop_layer_end", None)
        end = self.num_hidden_layers if end is None or end < 0 else end
        if not 0 <= start < end <= self.num_hidden_layers:
            raise ValueError(f"Invalid decoder loop range [{start}, {end})")
        for key, default in (
            ("loop_fusion_type", "concat_proj"),
            ("loop_fusion_x_source", "range_input"),
            ("loop_output_residual", False),
            ("loop_layer_residual", False),
            ("loop_separate_qb", False),
            ("loop_indexer_reuse", "none"),
        ):
            value = getattr(self, key, None)
            if value is not None and value != default:
                raise NotImplementedError(
                    f"Unsupported decoder loop option {key}={value!r}"
                )
        reuse = getattr(self, "loop_kv_reuse", None) or "none"
        if reuse not in ("none", "lowrank"):
            raise NotImplementedError(f"Unsupported decoder loop KV mode {reuse!r}")
        return range(start, end)

    def decoder_lowrank_offsets(self, loop_range: range) -> tuple[int, ...]:
        if not loop_range or getattr(self, "loop_kv_reuse", None) != "lowrank":
            return ()
        if (
            self.loop_num_iterations != 2
            or getattr(self, "loop_kv_reuse_rank", None) != 128
        ):
            raise NotImplementedError(
                "Lowrank KV reuse requires two passes and rank 128"
            )
        offsets = getattr(self, "loop_kv_reuse_layers", None)
        offsets = tuple(range(len(loop_range)) if offsets is None else offsets)
        if (
            not offsets
            or len(set(offsets)) != len(offsets)
            or any(
                not 0 <= offset < len(loop_range)
                or not self.is_dsa_layer(loop_range.start + offset)
                for offset in offsets
            )
        ):
            raise ValueError(
                "Lowrank KV offsets must identify distinct DSA loop layers"
            )
        return offsets

    def is_dsa_layer(self, layer_id: int) -> bool:
        # Layers past `compress_ratios` (DSpark draft layers) are SWA-only.
        return (
            layer_id < len(self.compress_ratios) and self.compress_ratios[layer_id] <= 0
        )

    # DSA layer dims, kept apart from the HCA fields of the same names.
    @property
    def mla_num_heads(self) -> int:
        return self.hybrid_mla_num_attention_heads

    @property
    def mla_q_lora_rank(self) -> int:
        return self.hybrid_mla_q_lora_rank

    @property
    def mla_kv_lora_rank(self) -> int:
        return self.hybrid_mla_kv_lora_rank

    @property
    def mla_qk_nope_head_dim(self) -> int:
        return self.hybrid_mla_qk_nope_head_dim

    @property
    def mla_qk_rope_head_dim(self) -> int:
        return self.hybrid_mla_qk_rope_head_dim

    @property
    def mla_v_head_dim(self) -> int:
        return self.hybrid_mla_v_head_dim

    @property
    def mla_rope_parameters(self) -> dict[str, Any]:
        # YaRN is HCA-only (at compress_rope_theta); DSA, its indexer and MTP
        # use plain RoPE at rope_theta.
        return {"rope_type": "default", "rope_theta": self.rope_theta}


class Ernie5_5FlashConfig(Ernie5_5Config):
    """Nested multimodal checkpoint with a flat view for the ERNIE attention code."""

    has_no_defaults_at_init = True
    sub_configs = {"text_config": Ernie5_5Config}

    def __init__(
        self,
        *,
        encoder_config: dict[str, Any],
        text_config: dict[str, Any] | Ernie5_5Config | None = None,
        decoder_config: dict[str, Any] | None = None,
        latent_sentinel_token_id: int | None = None,
        architectures: list[str] | None = None,
        **kwargs,
    ) -> None:
        decoder = text_config if text_config is not None else decoder_config
        if decoder is None:
            raise ValueError("ERNIE-5.5-Flash requires text_config or decoder_config")
        decoder = decoder.to_dict() if isinstance(decoder, Ernie5_5Config) else decoder
        decoder = deepcopy(decoder)
        decoder.pop("model_type", None)
        # The on-disk release and Preview exports share this type. Keeping it at
        # runtime also selects the existing ERNIE MLA config converter.
        kwargs.pop("model_type", None)

        # vLLM and the shared HCA kernels also read decoder fields at the root.
        # The nested decoder block is authoritative for the decoder layout.
        # The training export serializes unset torch_dtype as a string.
        if decoder.get("torch_dtype") == "None":
            del decoder["torch_dtype"]
        for key in (
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "dtype",
            "torch_dtype",
        ):
            if key in kwargs:
                decoder.setdefault(key, kwargs[key])

        # The original export only declares these IDs in the decoder tokenizer.
        # Some adapted exports also carry the sentinel in their config.
        encoder_sentinel = encoder_config.get("latent_sentinel_token_id")
        sentinel_ids = [
            int(value)
            for value in (
                latent_sentinel_token_id,
                kwargs.get("multimodal_context_token_id"),
                kwargs.get("hyperbody_context_token_id"),
                decoder.get("latent_sentinel_token_id"),
                encoder_sentinel if encoder_sentinel != -1 else None,
            )
            if value is not None
        ]
        sentinel = sentinel_ids[0] if sentinel_ids else 101
        if any(value != sentinel for value in sentinel_ids):
            raise ValueError(
                "ERNIE-5.5-Flash decoder and encoder sentinel IDs must agree"
            )
        decoder["latent_sentinel_token_id"] = sentinel

        text_arch = "Ernie5_5_MoeForCausalLM"
        decoder.setdefault("architectures", [text_arch])
        for key, value in kwargs.items():
            if key.startswith(
                ("loop_", "compress_", "hybrid_mla_", "index_")
            ) or key in (
                "sliding_window",
                "rope_scaling",
                "rope_type",
                "rotary_base",
            ):
                decoder.setdefault(key, value)
        self.text_config = Ernie5_5Config(**deepcopy(decoder))
        if not 0 <= sentinel < self.text_config.vocab_size:
            raise ValueError(
                "ERNIE-5.5-Flash sentinel ID is outside the decoder vocabulary"
            )
        self.encoder_config = deepcopy(encoder_config)
        self.encoder_config["latent_sentinel_token_id"] = sentinel
        self.latent_sentinel_token_id = sentinel

        if not architectures or architectures[0] in (
            text_arch,
            "Ernie5_5_OmniFlashForConditionalGeneration",
        ):
            architectures = [ERNIE_FLASH_ARCH]
        root = kwargs | decoder
        root["architectures"] = architectures
        super().__init__(**root)

    def to_bundled_dspark_draft(self) -> None:
        super().to_bundled_dspark_draft()
        for field in (
            "num_hidden_layers",
            "compress_ratios",
            "first_k_dense_replace",
            "mask_token_id",
            "enable_confidence_head",
            "dspark_bundled_in_target",
        ):
            setattr(self.text_config, field, getattr(self, field))
