# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decoder loop fusion and pass-local attention state."""

import copy

import torch
from torch import nn

from .attention import Ernie5_5DSAAttention
from .lowrank_kv import RANK, LoopDeltaCache, extend_absorbed_weights


class LoopFusion(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.h_norm_weight = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        self.x_norm_weight = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        # The checkpoint uses [input, output] layout.
        self.proj_weight = nn.Parameter(
            torch.zeros(2 * hidden_size, hidden_size), requires_grad=False
        )

    def add_lowrank_weights(self, offset: int, attn: Ernie5_5DSAAttention) -> None:
        for kind, shape in (
            ("v", (attn.kv_lora_rank, RANK)),
            ("uk", (RANK, attn.num_heads * attn.qk_nope_head_dim)),
            ("uv", (RANK, attn.num_heads * attn.v_head_dim)),
        ):
            self.register_parameter(
                f"kv_lowrank_{kind}_{offset}",
                nn.Parameter(torch.empty(shape), requires_grad=False),
            )

    def lowrank_weights(self, offset: int, source):
        v, uk, uv = (
            getattr(self, f"kv_lowrank_{kind}_{offset}") for kind in ("v", "uk", "uv")
        )
        return v, *extend_absorbed_weights(source, uk, uv)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        def normalize(t: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            t_fp32 = t.float()
            inv_rms = (t_fp32.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()
            return (t_fp32 * inv_rms * weight.float()).to(t.dtype)

        features = torch.cat(
            (normalize(h, self.h_norm_weight), normalize(x, self.x_norm_weight)),
            dim=-1,
        )
        hidden = x.shape[-1]
        # Match the BF16 loop fusion epilogue: add the range input before the
        # GEMM result is rounded to the activation dtype.
        return torch.addmm(
            x.reshape(-1, hidden),
            features.reshape(-1, 2 * hidden),
            self.proj_weight.to(features.dtype),
        ).view_as(x)


def _copy_module(module: nn.Module) -> nn.Module:
    # Share parameters and weight-bearing child modules. Pass-local children
    # are replaced explicitly, leaving the checkpoint tree canonical.
    clone = copy.copy(module)
    clone._modules = module._modules.copy()
    clone._parameters = module._parameters.copy()
    clone._buffers = module._buffers.copy()
    return clone


def make_pass_attention(
    attn: nn.Module, forward_context: dict, prefix: str, *, lowrank: bool = False
) -> nn.Module:
    def register_cache(module: nn.Module, name: str, attr: str = "prefix") -> nn.Module:
        if name in forward_context:
            raise ValueError(f"Duplicate loop cache name: {name}")
        clone = _copy_module(module)
        setattr(clone, attr, name)
        forward_context[name] = clone
        return clone

    if isinstance(attn, Ernie5_5DSAAttention):
        clone = _copy_module(attn)
        clone.indexer = _copy_module(attn.indexer)
        clone.indexer.k_cache = register_cache(
            attn.indexer.k_cache, f"{prefix}.indexer.k_cache"
        )
        clone.indexer.indexer_op = _copy_module(attn.indexer.indexer_op)
        clone.indexer.indexer_op.k_cache = clone.indexer.k_cache
        # CustomOp stores a bound dispatch method at construction.
        clone.indexer.indexer_op._forward_method = (
            attn.indexer.indexer_op._forward_method.__func__.__get__(
                clone.indexer.indexer_op
            )
        )
        if lowrank:
            del clone.mla_attn
            name = f"{prefix}.attn"
            if name in forward_context:
                raise ValueError(f"Duplicate loop cache name: {name}")
            clone.loop_delta_cache = LoopDeltaCache(attn.mla_attn, name)
            forward_context[name] = clone.loop_delta_cache
            return clone
        clone.mla_attn = register_cache(attn.mla_attn, f"{prefix}.attn", "layer_name")
        clone.mla_attn.indexer = clone.indexer
        clone.mla_attn.impl = copy.copy(attn.mla_attn.impl)
        clone.mla_attn.impl.indexer = clone.indexer
        return clone

    # HCA uses distinct compressed, sliding-window and compressor-state caches.
    if attn.indexer is not None:
        raise NotImplementedError("Decoder looping does not support C4 HCA layers")
    clone = register_cache(attn, prefix)
    clone.swa_cache_layer = register_cache(attn.swa_cache_layer, f"{prefix}.swa_cache")
    method = attn._prepare_and_attn_fn.__func__
    clone._prepare_and_attn_fn = method.__get__(clone, type(clone))
    if attn.compressor is not None:
        clone.compressor = _copy_module(attn.compressor)
        clone.compressor.prefix = f"{prefix}.compressor"
        clone.compressor.k_cache_prefix = prefix
        clone.compressor.state_cache = register_cache(
            attn.compressor.state_cache, f"{prefix}.compressor.state_cache"
        )
    return clone
