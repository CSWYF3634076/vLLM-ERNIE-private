# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Activation, reduction, pixel conversion and rotary kernels for the encoder."""

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

if TYPE_CHECKING:
    from .encoder import PackedContexts


def _use_triton(*tensors: torch.Tensor) -> bool:
    return all(
        t.is_cuda and t.dtype in (torch.bfloat16, torch.float16) for t in tensors
    )


@triton.jit
def _moe_combine_kernel(
    per_expert_ptr,
    weights_ptr,
    shared_ptr,
    out_ptr,
    hidden,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < hidden
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        w = tl.load(weights_ptr + row * TOP_K + k)
        e = tl.load(
            per_expert_ptr + (row * TOP_K + k) * hidden + cols, mask=mask, other=0.0
        )
        acc += e.to(tl.float32) * w
    routed = acc.to(out_ptr.dtype.element_ty)
    shared = tl.load(shared_ptr + row * hidden + cols, mask=mask, other=0.0)
    out = (routed.to(tl.float32) + shared.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * hidden + cols, out, mask=mask)


def moe_combine(
    per_expert: torch.Tensor, weights: torch.Tensor, shared: torch.Tensor
) -> torch.Tensor:
    """``(per_expert.float() * weights[..., None]).sum(1).to(dtype) + shared``.

    per_expert [T, K, hidden] (the un-summed expert outputs), weights [T, K]
    fp32, shared [T, hidden]. The reference materialises a [T, K, hidden] fp32
    copy and runs four kernels; this is one pass with the same fp32 weighted
    sum, the same bf16 rounding of the routed sum, then the bf16 add.
    """
    if not _use_triton(per_expert, shared) or weights.dtype != torch.float32:
        routed = per_expert.float().mul_(weights.unsqueeze(-1)).sum(dim=1)
        return routed.to(shared.dtype) + shared
    tokens, top_k, hidden = per_expert.shape
    out = torch.empty((tokens, hidden), dtype=shared.dtype, device=shared.device)
    block = 512
    _moe_combine_kernel[(tokens, triton.cdiv(hidden, block))](
        per_expert.contiguous(),
        weights.contiguous(),
        shared.contiguous(),
        out,
        hidden,
        TOP_K=top_k,
        BLOCK=block,
        num_warps=4,
    )
    return out


@triton.jit
def _silu_mul_fp32_kernel(
    gate_up_ptr,
    out_ptr,
    inter,
    BLOCK: tl.constexpr,
    ROUTED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < inter
    base = gate_up_ptr + row * 2 * inter
    g = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + inter + cols, mask=mask, other=0.0).to(tl.float32)
    if ROUTED:
        # The routed SwiGLU uses approximate intrinsics, which
        # affect BF16 rounding along with the order of division and multiplication.
        exp_neg = tl.inline_asm_elementwise(
            "{ mul.ftz.f32 $0, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 $0, $0; }",
            "=f,f",
            [g],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        silu = tl.inline_asm_elementwise(
            "div.approx.ftz.f32 $0, $1, $2;",
            "=f,f,f",
            [g, 1.0 + exp_neg],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        out = silu * u
    else:
        # Keep the dense and shared expert computation in PyTorch's FP32 order.
        den = libdevice.exp(-g) + 1.0
        out = libdevice.div_rn(g * u, den)
    tl.store(out_ptr + row * inter + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


def silu_mul_fp32(gate_up: torch.Tensor, *, routed: bool = False) -> torch.Tensor:
    """Apply SwiGLU in FP32 and cast the product to the input dtype."""
    inter = gate_up.shape[-1] // 2
    if not _use_triton(gate_up):
        gate, up = gate_up.split(inter, dim=-1)
        act = gate.to(torch.float32, copy=True)
        den = act.neg().exp_().add_(1)
        act = act.div_(den).mul_(up) if routed else act.mul_(up).div_(den)
        return act.to(gate_up.dtype)
    gate_up = gate_up.contiguous()
    tokens = gate_up.shape[0]
    out = torch.empty((tokens, inter), dtype=gate_up.dtype, device=gate_up.device)
    block = 1024
    _silu_mul_fp32_kernel[(tokens, triton.cdiv(inter, block))](
        gate_up,
        out,
        inter,
        BLOCK=block,
        ROUTED=routed,
        num_warps=4,
        enable_reflect_ftz=False,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _pixel_lut_kernel(pixels_ptr, table_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    level = tl.load(pixels_ptr + offs, mask=mask, other=0).to(tl.int32)
    tl.store(out_ptr + offs, tl.load(table_ptr + level, mask=mask), mask=mask)


def pixel_lut(pixels: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """``table[pixels.long()]`` for uint8 pixels, [256] table."""
    if not pixels.is_cuda:
        return table[pixels.long()]
    pixels = pixels.contiguous()
    out = torch.empty(pixels.shape, dtype=table.dtype, device=pixels.device)
    numel = pixels.numel()
    block = 4096
    _pixel_lut_kernel[(triton.cdiv(numel, block),)](
        pixels, table, out, numel, BLOCK=block, num_warps=4
    )
    return out


@triton.jit
def _rope_neox_qk_kernel(  # pragma: no cover - Triton body runs on the GPU, untraceable
    qkv_ptr,
    pos_ptr,
    cos_sin_ptr,
    tokens,
    row_stride,
    cos_sin_stride,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = rows < tokens
    mask = row_mask[:, None]
    cols = tl.arange(0, HALF)[None, :]
    pos = tl.load(pos_ptr + rows, mask=row_mask, other=0)
    table = cos_sin_ptr + pos[:, None] * cos_sin_stride + cols
    cos = tl.load(table, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(table + HALF, mask=mask, other=0.0).to(tl.float32)
    base = qkv_ptr + rows.to(tl.int64)[:, None] * row_stride + cols
    for head in tl.static_range(HEADS):
        ptr = base + head * 2 * HALF
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(ptr + HALF, mask=mask, other=0.0).to(tl.float32)
        # each product and the sum round to bf16, as in sgl_kernel
        xc = (x * cos).to(tl.bfloat16).to(tl.float32)
        ys = (y * sin).to(tl.bfloat16).to(tl.float32)
        yc = (y * cos).to(tl.bfloat16).to(tl.float32)
        xs = (x * sin).to(tl.bfloat16).to(tl.float32)
        tl.store(ptr, (xc - ys).to(tl.bfloat16), mask=mask)
        tl.store(ptr + HALF, (yc + xs).to(tl.bfloat16), mask=mask)


def rope_neox_qk_(
    positions: torch.Tensor,
    qkv: torch.Tensor,
    num_heads: int,
    head_dim: int,
    cos_sin_cache: torch.Tensor,
) -> bool:
    """Apply NeoX RoPE to q/k in place, returning False for unsupported inputs."""
    if not (
        qkv.is_cuda
        and qkv.dtype == torch.bfloat16
        and qkv.stride(1) == 1
        and qkv.shape[1] >= 2 * num_heads * head_dim
        and cos_sin_cache.dtype == torch.bfloat16
        and cos_sin_cache.is_contiguous()
        and cos_sin_cache.shape[1] == head_dim
        and positions.is_contiguous()
        and head_dim % 2 == 0
        and (head_dim // 2) & (head_dim // 2 - 1) == 0
    ):
        return False
    tokens = qkv.shape[0]
    block_t = 16
    _rope_neox_qk_kernel[(triton.cdiv(tokens, block_t),)](
        qkv,
        positions,
        cos_sin_cache,
        tokens,
        qkv.stride(0),
        cos_sin_cache.stride(0),
        HEADS=2 * num_heads,
        HALF=head_dim // 2,
        BLOCK_T=block_t,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return True


def route_experts(
    logits: torch.Tensor, top_k: int, renormalize: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.is_cuda:
        from vllm import _custom_ops as ops

        weights = logits.new_empty((logits.shape[0], top_k))
        ids = torch.empty_like(weights, dtype=torch.int32)
        slots = torch.empty_like(ids)
        ops.topk_softmax(weights, ids, slots, logits, renormalize)
        return weights, ids
    weights, ids = logits.softmax(dim=-1).topk(top_k, dim=-1, sorted=False)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, ids


def packed_experts(
    x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, ids: torch.Tensor
) -> torch.Tensor:
    """Compute unweighted routed outputs in [token, slot, hidden] order."""
    if _use_triton(x):
        return _cuda_packed_experts(x, w13, w2, ids)

    out = x.new_empty((*ids.shape, x.shape[-1]))
    for expert in range(w13.shape[0]):
        tokens, slots = (ids == expert).nonzero(as_tuple=True)
        if tokens.numel():
            gate_up = F.linear(x.index_select(0, tokens), w13[expert])
            out[tokens, slots] = F.linear(
                silu_mul_fp32(gate_up, routed=True), w2[expert]
            )
    return out


def _cuda_packed_experts(x, w13, w2, ids) -> torch.Tensor:
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        invoke_fused_moe_triton_kernel,
        try_get_optimal_moe_config,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    tokens, top_k = ids.shape
    experts, channels, _ = w13.shape
    config = try_get_optimal_moe_config(w13.shape, w2.shape, top_k, None, tokens)
    sorted_tokens, expert_ids, padded_tokens = moe_align_block_size(
        ids, config["BLOCK_SIZE_M"], experts
    )
    compute_type = tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float16
    args = dict(
        A_scale=None,
        B_scale=None,
        topk_weights=None,
        sorted_token_ids=sorted_tokens,
        expert_ids=expert_ids,
        num_tokens_post_padded=padded_tokens,
        mul_routed_weight=False,
        config=config,
        compute_type=compute_type,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
    )
    # Keep router weights out of both GEMMs. The encoder combines the unweighted
    # BF16 outputs with the FP32 router scores and rounds the sum once.
    out = x.new_empty((tokens * top_k * max(channels, x.shape[-1]),))
    gate_up = out[: tokens * top_k * channels].view(tokens, top_k, channels)
    invoke_fused_moe_triton_kernel(x, w13, gate_up, top_k=top_k, **args)
    act = silu_mul_fp32(gate_up.view(-1, channels), routed=True)
    per_expert = out[: tokens * top_k * x.shape[-1]].view(tokens, top_k, -1)
    invoke_fused_moe_triton_kernel(act, w2, per_expert, top_k=1, **args)
    return per_expert


def rotate_qk(qkv, heads: int, head_dim: int, packed: "PackedContexts"):
    q, k, v = qkv.view(-1, 3, heads, head_dim).unbind(1)
    if rope_neox_qk_(packed.positions, qkv, heads, head_dim, packed.cos_sin_cache):
        return q, k, v

    cos, sin = (
        packed.cos_sin_cache.index_select(0, packed.positions)
        .unsqueeze(1)
        .chunk(2, dim=-1)
    )

    def rotate(x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    return rotate(q), rotate(k), v


def _flash_attention(q, k, v, packed: "PackedContexts") -> torch.Tensor | None:
    if not _use_triton(q) or q.shape[-1] % 8 or q.shape[-1] > 256:
        return None
    try:
        from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
        from vllm.vllm_flash_attn import flash_attn_varlen_func
    except ImportError:
        return None

    version = get_flash_attn_version(head_size=q.shape[-1])
    if version is None:
        return None
    max_context = max(packed.context_lens)
    max_seqlen = max_context + packed.num_queries
    # Bottom-right causal alignment gives each query the full prefix and all
    # queries through its own position. SGLang uses one split for both passes.
    query_out = flash_attn_varlen_func(
        q.index_select(0, packed.query_rows),
        k,
        v,
        max_seqlen_q=packed.num_queries,
        cu_seqlens_q=packed.query_cu_seqlens,
        max_seqlen_k=max_seqlen,
        cu_seqlens_k=packed.cu_seqlens,
        causal=True,
        fa_version=version,
        num_splits=1,
    )
    if max_context == 0:
        return query_out

    if version == 4:
        from vllm.vllm_flash_attn.cute import flash_attn_varlen_func as fa4_varlen

        # Keep SGLang's packed offsets and cut off both query tails. The Cute
        # API exposes seqused_q, which vLLM's wrapper does not pass through.
        out, _ = fa4_varlen(
            q,
            k,
            v,
            cu_seqlens_q=packed.cu_seqlens,
            cu_seqlens_k=packed.cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            seqused_q=packed.context_used_lens,
            seqused_k=packed.context_used_lens,
            causal=False,
            num_splits=1,
        )
        return out.index_copy_(0, packed.query_rows, query_out)

    # The FA2/FA3 wrapper uses separate packed offsets for context rows.
    context_out = flash_attn_varlen_func(
        q.index_select(0, packed.context_rows),
        k.index_select(0, packed.context_rows),
        v.index_select(0, packed.context_rows),
        max_seqlen_q=max_context,
        cu_seqlens_q=packed.context_cu_seqlens,
        max_seqlen_k=max_context,
        cu_seqlens_k=packed.context_cu_seqlens,
        causal=False,
        fa_version=version,
        num_splits=1,
    )
    out = torch.empty_like(q)
    out.index_copy_(0, packed.context_rows, context_out)
    return out.index_copy_(0, packed.query_rows, query_out)


def prefix_attention(q, k, v, packed: "PackedContexts") -> torch.Tensor:
    out = _flash_attention(q, k, v, packed)
    if out is not None:
        return out

    outputs = []
    start = 0
    query_rows = torch.arange(packed.num_queries, device=q.device).unsqueeze(1)
    for length in packed.context_lens:
        end = start + length + packed.num_queries
        q_seq, k_seq, v_seq = (t[start:end].transpose(0, 1) for t in (q, k, v))
        if length:
            outputs.append(
                F.scaled_dot_product_attention(
                    q_seq[:, :length], k_seq[:, :length], v_seq[:, :length]
                ).transpose(0, 1)
            )
        keys = torch.arange(end - start, device=q.device)
        outputs.append(
            F.scaled_dot_product_attention(
                q_seq[:, length:],
                k_seq,
                v_seq,
                attn_mask=keys <= length + query_rows,
            ).transpose(0, 1)
        )
        start = end
    return torch.cat(outputs)
