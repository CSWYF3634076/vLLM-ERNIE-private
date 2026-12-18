# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-128 delta storage and absorbed sparse attention for the decoder loop."""

import dataclasses
import math

import torch
from torch import nn

from vllm.distributed import get_tensor_model_parallel_rank
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index,
)
from vllm.v1.kv_cache_interface import KVQuantMode

RANK = 128


@triton.jit
def _store_delta(
    rows,
    slots,
    cache,
    page_stride,
    row_stride,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(slots + token).to(tl.int64)
    col = tl.arange(0, TILE)
    row = tl.load(rows + token * WIDTH + col, col < WIDTH, 0)
    dst = cache + slot // BLOCK * page_stride + slot % BLOCK * row_stride
    tl.store(dst + col, row, (slot >= 0) & (col < WIDTH))


def pack_delta(delta):
    values = delta.float()
    scale = (values.abs().amax(-1, keepdim=True) / 448).clamp_min(1e-8)
    return torch.cat(
        (
            (values / scale).to(torch.float8_e4m3fn).view(torch.uint8),
            scale.contiguous().view(torch.uint8),
        ),
        dim=-1,
    )


def unpack_delta(rows):
    values = rows[..., :RANK].view(torch.float8_e4m3fn).float()
    scale = rows[..., RANK:].contiguous().view(torch.float32)
    return (values * scale).to(torch.bfloat16)


def unpack_latent(rows):
    values = rows[..., :512].view(torch.float8_e4m3fn).float()
    scales = rows[..., 512:528].contiguous().view(torch.float32)
    latent = values * scales.repeat_interleave(128, dim=-1)
    rope = rows[..., 528:].contiguous().view(torch.bfloat16).float()
    return torch.cat((latent, rope), dim=-1)


def gather_paged(cache, slots):
    block_size = cache.shape[1]
    slots = slots.clamp_min(0).long()
    return cache[slots // block_size, slots % block_size]


def sparse_attention(q, rows, delta, valid, sink, scale):
    """One softmax over both key terms, with a zero-value sink."""
    latent_rank = rows.shape[-1] - 64
    rows = rows.masked_fill(~valid[..., None], 0)
    delta = delta.masked_fill(~valid[..., None], 0)
    q_base, q_delta = q.float().split((rows.shape[-1], RANK), dim=-1)
    rows, delta = rows.float(), delta.float()
    scores = torch.bmm(q_base, rows.mT) + torch.bmm(q_delta, delta.mT)
    logits = (scores * scale).masked_fill(~valid[:, None], -torch.inf)
    sink = sink.float().view(1, -1, 1).expand(q.shape[0], -1, -1)
    probs = torch.cat((logits, sink), dim=-1).softmax(-1)[..., :-1]
    probs = probs.masked_fill(~valid[:, None], 0)
    latent = rows[..., :latent_rank]
    return torch.cat((torch.bmm(probs, latent), torch.bmm(probs, delta)), dim=-1).to(
        q.dtype
    )


class LoopDeltaCache(nn.Module, AttentionLayerBase):
    """A paged cache with one rank-128 state per token."""

    # FlashMLA builds the block metadata. Pass 2 supplies its own attention.
    prefill_backend = None
    supports_dcp = False

    def __init__(self, source, prefix):
        super().__init__()
        self.prefix = prefix
        self.fp8 = source.kv_cache_dtype == "fp8_ds_mla"
        self.kv_cache = torch.empty(0)
        self.row_width = RANK + 4 if self.fp8 else RANK
        # The source attention is already registered under its physical name.
        object.__setattr__(self, "source", source)

    def get_attn_backend(self):
        return self.source.get_attn_backend()

    def get_kv_cache_spec(self, vllm_config):
        spec = self.source.get_kv_cache_spec(vllm_config)
        return dataclasses.replace(
            spec,
            head_size=RANK,
            dtype=torch.uint8 if self.fp8 else torch.bfloat16,
            cache_dtype_str=None,
            kv_quant_mode=KVQuantMode.NONE,
            state_content_bytes=self.row_width if self.fp8 else None,
            is_index_group_leader=False,
        )

    def bind_kv_cache(self, kv_cache):
        self.kv_cache = kv_cache.squeeze(1)

    def store(self, delta, slots):
        cache = self.kv_cache
        rows = pack_delta(delta) if self.fp8 else delta.contiguous()
        _store_delta[(slots.numel(),)](
            rows,
            slots,
            cache,
            cache.stride(0),
            cache.stride(1),
            cache.shape[1],
            self.row_width,
            triton.next_power_of_2(self.row_width),
        )

    def attend(self, q, c1, kpe1, c2, weights, topk, metadata, slot_mapping):
        source_meta = metadata[self.source.layer_name]
        delta_meta = metadata[self.prefix]
        n = delta_meta.num_actual_tokens
        if not n:
            return q.new_zeros((q.shape[0], q.shape[1], weights[2].shape[-1]))
        v, wk, wv = weights
        delta = (c2[:n] - c1[:n]) @ v
        write_slots = slot_mapping[self.prefix][:n]
        self.store(delta, write_slots.contiguous())
        lq, rope = q[:n].split((wk.shape[1], 64), dim=-1)
        q_latent, q_delta = (
            torch.bmm(lq.transpose(0, 1), wk)
            .transpose(0, 1)
            .split(
                (c1.shape[-1], RANK),
                dim=-1,
            )
        )
        query = torch.cat((q_latent, rope, q_delta), dim=-1)
        req_ids = source_meta.req_id_per_token[:n]
        topk = topk[:n].masked_fill(write_slots[:, None] < 0, -1)

        def slots(meta):
            return triton_convert_req_index_to_global_index(
                meta.req_id_per_token[:n],
                meta.block_table,
                topk,
                BLOCK_SIZE=meta.block_size,
                NUM_TOPK_TOKENS=topk.shape[1],
                BLOCK_N=math.gcd(128, topk.shape[1]),
            )

        latent_slots = slots(source_meta)
        delta_slots = slots(delta_meta)
        source = self.source.kv_cache
        output = q.new_zeros((q.shape[0], q.shape[1], wv.shape[-1]))
        if self.fp8:
            # SGLang uses ragged BF16 latents when the full batch is an
            # initial prefill. FlashMLA counts short prompts as decodes, so
            # check device sequence lengths and ignore empty padding requests.
            starts = source_meta.query_start_loc
            query_lens = starts[1:] - starts[:-1]
            fresh = ((query_lens == source_meta.seq_lens) | (query_lens == 0)).all()
            current_starts = starts[req_ids.long(), None]
            current = torch.cat((c1[:n], kpe1[:n].squeeze(1)), dim=-1)
        chunk = max(1, (64 << 20) // (4 * topk.shape[1] * query.shape[-1]))
        for start in range(0, n, chunk):
            # The graph output can have more rows than the current KV metadata.
            batch = slice(start, min(start + chunk, n))
            rows = gather_paged(
                source.view(torch.uint8) if self.fp8 else source, latent_slots[batch]
            )
            dr = gather_paged(self.kv_cache, delta_slots[batch])
            if self.fp8:
                rows, dr = unpack_latent(rows), unpack_delta(dr)
                ids = current_starts[batch] + topk[batch]
                rows = torch.where(fresh, current[ids.clamp(0, n - 1).long()], rows)
            valid = (latent_slots[batch] >= 0) & (delta_slots[batch] >= 0)
            absorbed = sparse_attention(
                query[batch],
                rows,
                dr,
                valid,
                self.source.impl.sinks,
                self.source.impl.softmax_scale,
            )
            output[batch] = torch.bmm(absorbed.transpose(0, 1), wv).transpose(0, 1)
        return output


def extend_absorbed_weights(source, uk, uv):
    wk, wv = source.W_UK_T, source.W_UV
    heads, nope, _ = wk.shape
    value = wv.shape[-1]
    start = get_tensor_model_parallel_rank() * heads
    local = slice(start, start + heads)
    uk = uk.reshape(RANK, -1, nope)[:, local].permute(1, 2, 0)
    uv = uv.reshape(RANK, -1, value)[:, local].transpose(0, 1)
    return torch.cat((wk, uk), dim=-1), torch.cat((wv, uv), dim=1)
