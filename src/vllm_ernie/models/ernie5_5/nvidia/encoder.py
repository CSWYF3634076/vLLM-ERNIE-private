# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone multimodal query-compression tower for ERNIE-5.5-Flash."""

from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import async_tensor_h2d

from ..common.encoder_config import MultimodalEncoderConfig
from .encoder_ops import (
    moe_combine,
    packed_experts,
    pixel_lut,
    prefix_attention,
    rotate_qk,
    route_experts,
    silu_mul_fp32,
)

ENCODER_WEIGHT_PREFIX = "model.encoder."
_TOWER_PREFIX = "decoder.model.model."
_PACK_MAX_TOKENS = 32768


def _to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if tensor.is_cpu and device.type == "cuda":
        return async_tensor_h2d(tensor, device)
    return tensor.to(device, non_blocking=device.type == "cuda")


class ImagePatchEmbed(nn.Module):
    def __init__(self, patch_size: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.proj(pixels).permute(0, 2, 3, 1).contiguous()


class ImageEncoder(nn.Module):
    def __init__(self, config: MultimodalEncoderConfig):
        super().__init__()
        grid = config.img_size // config.patch_size
        self.patch_embed = ImagePatchEmbed(config.patch_size, config.embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid, grid, config.embed_dim))
        self._pos_cache: OrderedDict[tuple[int, int], torch.Tensor] = OrderedDict()

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        features = self.patch_embed(pixels)
        grid = (features.shape[1], features.shape[2])
        if grid == self.pos_embed.shape[1:3]:
            return features + self.pos_embed
        pos = self._pos_cache.get(grid)
        if pos is None:
            pos = (
                F.interpolate(
                    self.pos_embed.permute(0, 3, 1, 2).float(),
                    size=grid,
                    mode="bilinear",
                    align_corners=False,
                )
                .to(self.pos_embed.dtype)
                .permute(0, 2, 3, 1)
            )
            if len(self._pos_cache) == 64:
                self._pos_cache.popitem(last=False)
            self._pos_cache[grid] = pos
        else:
            self._pos_cache.move_to_end(grid)
        return features + pos


class AudioEncoder(nn.Module):
    def __init__(self, config: MultimodalEncoderConfig):
        super().__init__()
        self.conv1 = nn.Conv1d(config.num_mel_bins, config.embed_dim, 3, padding=1)
        self.conv2 = nn.Conv1d(
            config.embed_dim, config.embed_dim, 3, stride=2, padding=1
        )
        self.pos_embed = nn.Parameter(
            torch.zeros(1, config.audio_max_position_embeddings, config.embed_dim)
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        features = F.gelu(self.conv1(mel))
        features = F.gelu(self.conv2(features)).transpose(1, 2)
        pos = self.pos_embed
        if pos.shape[1] != features.shape[1]:
            pos = (
                F.interpolate(
                    pos.transpose(1, 2).float(),
                    size=features.shape[1],
                    mode="linear",
                    align_corners=False,
                )
                .to(pos.dtype)
                .transpose(1, 2)
            )
        return features + pos


class MultimodalProjector(nn.Module):
    def __init__(self, config: MultimodalEncoderConfig):
        super().__init__()
        self.layers = nn.Linear(config.embed_dim, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Ernie5_5EncoderRMSNorm(nn.Module):
    def __init__(self, config: MultimodalEncoderConfig):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(config.hidden_size))
        self.eps = config.rms_norm_eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The tower applies the weight in fp32 before rounding back to x.dtype.
        if (
            x.is_cuda
            and torch.version.cuda is not None
            and x.dtype in (torch.bfloat16, torch.float16)
            and x.dtype == self.weight.dtype
            and x.numel()
        ):
            from flashinfer.norm import rmsnorm

            # Match the standalone RMSNorm used by the reference encoder.
            rows = x.reshape(-1, x.shape[-1]).contiguous()
            return rmsnorm(rows, self.weight, self.eps).view_as(x)
        return F.rms_norm(
            x.float(), self.weight.shape, self.weight.float(), self.eps
        ).to(x.dtype)


def _fuse_weights(*projections: nn.Linear) -> torch.Tensor:
    """One GEMM, with each original parameter name still loadable as a view."""
    weights = [proj.weight for proj in projections]
    fused = torch.cat(weights, dim=0)
    for weight, rows in zip(
        weights, fused.split([w.shape[0] for w in weights]), strict=True
    ):
        weight.data = rows
    return fused


class Ernie5_5EncoderMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.register_buffer("_gate_up_weight", None, persistent=False)

    def fuse(self) -> None:
        if self._gate_up_weight is None:
            self._gate_up_weight = _fuse_weights(self.gate_proj, self.up_proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._gate_up_weight is None:
            gate_up = torch.cat((self.gate_proj(x), self.up_proj(x)), dim=-1)
        else:
            gate_up = F.linear(x, self._gate_up_weight)
        return self.down_proj(silu_mul_fp32(gate_up))


class Ernie5_5EncoderMoE(nn.Module):
    def __init__(self, config: MultimodalEncoderConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob
        experts = config.n_routed_experts
        inter = config.moe_intermediate_size
        hidden = config.hidden_size
        self.gate = nn.Linear(hidden, experts, bias=False)
        self.w13 = nn.Parameter(torch.empty(experts, 2 * inter, hidden))
        self.w2 = nn.Parameter(torch.empty(experts, hidden, inter))
        set_weight_attrs(self.w13, {"weight_loader": self.load_expert_weight})
        set_weight_attrs(self.w2, {"weight_loader": self.load_expert_weight})
        self.shared_experts = Ernie5_5EncoderMLP(
            hidden, inter * config.n_shared_experts
        )
        # Derived from the gate after loading, outside vLLM's reload buffers.
        self._gate_weight_f32: torch.Tensor | None = None

    @staticmethod
    def load_expert_weight(
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        expert_id: int | None = None,
        shard_id: int | None = None,
    ) -> None:
        target = param if expert_id is None else param[expert_id]
        if shard_id is not None:
            rows = target.shape[0] // 2
            target = target.narrow(0, shard_id * rows, rows)
        default_weight_loader(target, loaded_weight)

    def fuse(self) -> None:
        self._gate_weight_f32 = self.gate.weight.detach().float()
        self.shared_experts.fuse()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_weight = self._gate_weight_f32
        if gate_weight is None:
            gate_weight = self.gate.weight.float()
        logits = F.linear(x.float(), gate_weight)
        weights, ids = route_experts(logits, self.top_k, self.norm_topk_prob)
        per_expert = packed_experts(x, self.w13, self.w2, ids)
        return moe_combine(
            per_expert, weights * self.routed_scaling_factor, self.shared_experts(x)
        )


class EncoderRotaryEmbedding(nn.Module):
    def __init__(self, config: MultimodalEncoderConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.theta = config.rope_theta
        self.register_buffer("_table", None, persistent=False)

    def forward(self, length: int, x: torch.Tensor) -> torch.Tensor:
        table = self._table
        if (
            table is None
            or table.dtype != x.dtype
            or table.device != x.device
            or table.shape[0] < length
        ):
            # Compute frequencies on the activation device in fp32 as in training.
            steps = torch.arange(
                0, self.head_dim, 2, dtype=torch.float32, device=x.device
            )
            inv_freq = 1.0 / (self.theta ** (steps / self.head_dim))
            positions = torch.arange(-(-length // 1024) * 1024, device=x.device)
            freqs = positions.float().unsqueeze(1) * inv_freq
            table = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(x.dtype)
            self._table = table
        return table


@dataclass(frozen=True)
class PackedContexts:
    """Rows laid out as [ctx_0, queries, ctx_1, queries, ...]."""

    context_lens: Sequence[int]
    num_queries: int
    cu_seqlens: torch.Tensor
    context_used_lens: torch.Tensor
    context_cu_seqlens: torch.Tensor
    query_cu_seqlens: torch.Tensor
    context_rows: torch.Tensor
    query_rows: torch.Tensor
    positions: torch.Tensor
    cos_sin_cache: torch.Tensor


class Ernie5_5EncoderAttention(nn.Module):
    def __init__(self, config: MultimodalEncoderConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        hidden = config.hidden_size
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.register_buffer("_qkv_weight", None, persistent=False)

    def fuse(self) -> None:
        if self._qkv_weight is None:
            self._qkv_weight = _fuse_weights(self.q_proj, self.k_proj, self.v_proj)

    def forward(self, x: torch.Tensor, packed: PackedContexts) -> torch.Tensor:
        if self._qkv_weight is None:
            qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
        else:
            qkv = F.linear(x, self._qkv_weight)
        q, k, v = rotate_qk(qkv, self.num_heads, self.head_dim, packed)
        return self.o_proj(prefix_attention(q, k, v, packed).reshape(x.shape))


class Ernie5_5EncoderLayer(nn.Module):
    def __init__(self, config: MultimodalEncoderConfig, index: int):
        super().__init__()
        self.self_attn = Ernie5_5EncoderAttention(config)
        self.mlp = (
            Ernie5_5EncoderMLP(config.hidden_size, config.intermediate_size)
            if index < config.first_k_dense_replace
            else Ernie5_5EncoderMoE(config)
        )
        self.input_layernorm = Ernie5_5EncoderRMSNorm(config)
        self.post_attention_layernorm = Ernie5_5EncoderRMSNorm(config)

    def forward(self, x: torch.Tensor, packed: PackedContexts) -> torch.Tensor:
        # Round residual adds to the activation dtype before the next norm.
        x = x + self.self_attn(self.input_layernorm(x), packed)
        return x + self.mlp(self.post_attention_layernorm(x))


class Ernie5_5EncoderTower(nn.Module):
    def __init__(self, config: MultimodalEncoderConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Ernie5_5EncoderLayer(config, i) for i in range(config.num_hidden_layers)
        )
        self.norm = Ernie5_5EncoderRMSNorm(config)
        self.query_short = nn.Embedding(config.n_queries_short, config.hidden_size)
        self.query_long = (
            None
            if config.disable_long_query
            else nn.Embedding(config.n_queries_long, config.hidden_size)
        )
        self.rotary_emb = EncoderRotaryEmbedding(config)

    def forward_pieces(
        self, contexts: Sequence[Sequence[torch.Tensor]], use_long_query: bool
    ) -> torch.Tensor:
        num_queries = self.config.n_queries(use_long_query)
        queries = (self.query_long if use_long_query else self.query_short).weight
        if not contexts:
            return queries.new_empty((0, num_queries, queries.shape[-1]))
        lengths = [sum(piece.shape[0] for piece in context) for context in contexts]
        pieces = [piece for context in contexts for piece in (*context, queries)]
        x = torch.cat(pieces)
        packed = self._pack(lengths, num_queries, x)
        for layer in self.layers:
            x = layer(x, packed)
        # The final RMSNorm is rowwise and only query rows are returned.
        return self.norm(x.index_select(0, packed.query_rows)).view(
            len(contexts), num_queries, queries.shape[-1]
        )

    def _pack(
        self, lengths: Sequence[int], num_queries: int, x: torch.Tensor
    ) -> PackedContexts:
        seq_offsets = [0]
        context_offsets = [0]
        context_rows = []
        query_rows = []
        positions = []
        for length in lengths:
            start = seq_offsets[-1]
            end = start + length + num_queries
            context_rows.append(torch.arange(start, start + length, device="cpu"))
            query_rows.append(torch.arange(start + length, end, device="cpu"))
            positions.append(torch.arange(end - start, device="cpu"))
            seq_offsets.append(end)
            # Skip empty prefixes for FlashAttention's context-only pass.
            if length:
                context_offsets.append(context_offsets[-1] + length)
        query_offsets = [i * num_queries for i in range(len(seq_offsets))]
        cu_seqlens, used_lens, context_cu_seqlens, query_cu_seqlens = _to_device(
            torch.tensor(
                seq_offsets + list(lengths) + context_offsets + query_offsets,
                dtype=torch.int32,
                device="cpu",
            ),
            x.device,
        ).split(
            [len(seq_offsets), len(lengths), len(context_offsets), len(query_offsets)]
        )
        context_rows, query_rows, positions = _to_device(
            torch.cat(context_rows + query_rows + positions), x.device
        ).split([sum(lengths), query_offsets[-1], seq_offsets[-1]])
        return PackedContexts(
            context_lens=lengths,
            num_queries=num_queries,
            cu_seqlens=cu_seqlens,
            context_used_lens=used_lens,
            context_cu_seqlens=context_cu_seqlens,
            query_cu_seqlens=query_cu_seqlens,
            context_rows=context_rows,
            query_rows=query_rows,
            positions=positions,
            cos_sin_cache=self.rotary_emb(max(lengths) + num_queries, x),
        )


class MultimodalEncoder(nn.Module):
    """Image, audio and text contexts compressed to learned query latents."""

    def __init__(self, config: MultimodalEncoderConfig):
        super().__init__()
        self.config = config
        self.image_encoder = ImageEncoder(config)
        self.audio_encoder = AudioEncoder(config)
        self.projector = MultimodalProjector(config)
        self.decoder = Ernie5_5EncoderTower(config)
        self.requires_grad_(False)
        self._expert_shards: dict[str, set[tuple[int, str]]] = {}
        self.register_buffer("_pixel_table", None, persistent=False)

    def _prefix_ids(self, ids: torch.Tensor, patch_id: int) -> torch.Tensor:
        ids = ids.reshape(-1)
        positions = torch.where(ids == patch_id)[0]
        if positions.numel() == 0:
            raise ValueError(f"context_ids carry no patch token {patch_id}")
        return ids[: int(positions[0])]

    def _batch_feature(self, feature: torch.Tensor, dims: int) -> torch.Tensor:
        if feature.ndim == dims:
            return feature.unsqueeze(0)
        if feature.ndim == dims + 1 and feature.shape[0] == 1:
            return feature
        raise ValueError(
            f"Expected one feature with {dims} dimensions and optional batch"
        )

    def _image_features(self, pixels: torch.Tensor) -> torch.Tensor:
        weight = self.image_encoder.patch_embed.proj.weight
        pixels = _to_device(self._batch_feature(pixels, 3), weight.device)
        if pixels.dtype == torch.uint8:
            if self._pixel_table is None:
                table = torch.arange(256, device="cpu", dtype=torch.float32)
                self._pixel_table = _to_device(
                    table.div_(255.0).to(weight.dtype), weight.device
                )
            pixels = pixel_lut(pixels, self._pixel_table)
        features = self.projector(self.image_encoder(pixels.to(weight.dtype)))
        return features.flatten(1, 2)[0]

    def _audio_features(self, mel: torch.Tensor) -> torch.Tensor:
        weight = self.audio_encoder.conv1.weight
        mel = _to_device(self._batch_feature(mel, 2), weight.device).to(weight.dtype)
        return self.projector(self.audio_encoder(mel))[0]

    def _run_contexts(
        self,
        items: Sequence[tuple[torch.Tensor, torch.Tensor]],
        is_audio: bool,
        use_long_query: bool,
    ) -> torch.Tensor:
        patch_id = (
            self.config.audio_patch_token_id
            if is_audio
            else self.config.image_patch_token_id
        )
        encode = self._audio_features if is_audio else self._image_features
        embed = self.decoder.embed_tokens
        query_count = self.config.n_queries(use_long_query)
        if not items:
            return self.decoder.forward_pieces([], use_long_query)
        prefixes = [self._prefix_ids(ids, patch_id) for ids, _ in items]
        lengths = [ids.numel() for ids in prefixes]
        if any(lengths):
            prefix_ids = _to_device(torch.cat(prefixes), embed.weight.device)
            embedded = embed(prefix_ids).split(lengths)
        else:
            empty = embed.weight.new_empty((0, embed.embedding_dim))
            embedded = (empty,) * len(prefixes)
        outputs = []
        chunk = []
        chunk_tokens = 0
        patch = self.config.patch_size
        for prefix, (_, raw) in zip(embedded, items, strict=True):
            feature_tokens = (
                (raw.shape[-1] + 1) // 2
                if is_audio
                else (raw.shape[-2] // patch) * (raw.shape[-1] // patch)
            )
            tokens = prefix.shape[0] + feature_tokens + query_count
            if chunk and chunk_tokens + tokens > _PACK_MAX_TOKENS:
                outputs.append(self.decoder.forward_pieces(chunk, use_long_query))
                chunk = []
                chunk_tokens = 0
            chunk.append((prefix, encode(raw)))
            chunk_tokens += tokens
        outputs.append(self.decoder.forward_pieces(chunk, use_long_query))
        return torch.cat(outputs) if len(outputs) > 1 else outputs[0]

    def forward_images(
        self,
        images: Sequence[tuple[torch.Tensor, torch.Tensor]],
        use_long_query: bool = False,
    ) -> torch.Tensor:
        """Pairs of context IDs and CHW images in, [items, queries, hidden] out."""
        return self._run_contexts(images, False, use_long_query)

    def forward_audio(
        self,
        audio: Sequence[tuple[torch.Tensor, torch.Tensor]],
        use_long_query: bool = False,
    ) -> torch.Tensor:
        """Pairs of context IDs and [mel, time] chunks in, in playback order."""
        return self._run_contexts(audio, True, use_long_query)

    def forward_video(
        self,
        frames: Sequence[tuple[torch.Tensor, torch.Tensor]],
        use_long_query: bool = False,
    ) -> torch.Tensor:
        """Encode frames through the image path, preserving their input order."""
        return self.forward_images(frames, use_long_query)

    def forward(
        self,
        context_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        mel_features: torch.Tensor | None = None,
        use_long_query: bool = False,
    ) -> torch.Tensor:
        if pixel_values is not None and mel_features is not None:
            raise ValueError("Pass at most one of pixel_values and mel_features")
        if pixel_values is not None:
            return self.forward_images([(context_ids, pixel_values)], use_long_query)
        if mel_features is not None:
            return self.forward_audio([(context_ids, mel_features)], use_long_query)
        if context_ids.ndim == 1:
            context_ids = context_ids.unsqueeze(0)
        embed = self.decoder.embed_tokens
        contexts = embed(_to_device(context_ids, embed.weight.device))
        return self.decoder.forward_pieces(
            [(context,) for context in contexts], use_long_query
        )

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        """Validate streamed expert shards and fuse after loading or dummy init."""
        for name, seen in self._expert_shards.items():
            projections = (
                ("down_proj",) if name.endswith(".w2") else ("gate_proj", "up_proj")
            )
            missing = [
                (expert, projection)
                for expert in range(self.config.n_routed_experts)
                for projection in projections
                if (expert, projection) not in seen
            ]
            if missing:
                raise ValueError(
                    f"Incomplete encoder weight {name}: missing {missing[:8]}"
                )
        self._expert_shards.clear()
        for layer in self.decoder.layers:
            layer.self_attn.fuse()
            layer.mlp.fuse()
        self.image_encoder._pos_cache.clear()

    def _apply(self, fn, recurse=True):
        # Moving/casting separate parameters would otherwise break the fused views.
        self.image_encoder._pos_cache.clear()
        self.decoder.rotary_emb._table = None
        self._pixel_table = None
        for layer in self.decoder.layers:
            layer.self_attn._qkv_weight = None
            mlp = layer.mlp
            if isinstance(mlp, Ernie5_5EncoderMoE):
                mlp._gate_weight_f32 = None
                mlp = mlp.shared_experts
            mlp._gate_up_weight = None
        return super()._apply(fn, recurse=recurse)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Consume one weight stream and report parameters complete so far in it."""
        params = dict(self.named_parameters())
        loaded = set()
        for raw_name, weight in weights:
            name = raw_name.removeprefix(ENCODER_WEIGHT_PREFIX)
            if name.startswith(_TOWER_PREFIX):
                name = "decoder." + name.removeprefix(_TOWER_PREFIX)
            layer, sep, expert_key = name.partition(".mlp.experts.")
            if sep:
                expert_id, proj, suffix = expert_key.split(".")
                expert_id = int(expert_id)
                experts = self.config.n_routed_experts
                if not 0 <= expert_id < experts or suffix != "weight":
                    raise ValueError(f"Invalid encoder expert weight {raw_name}")
                shard_id = {"down_proj": None, "gate_proj": 0, "up_proj": 1}[proj]
                name = f"{layer}.mlp.w2" if shard_id is None else f"{layer}.mlp.w13"
                param = params[name]
                param.weight_loader(param, weight, expert_id, shard_id)
                seen = self._expert_shards.setdefault(name, set())
                seen.add((expert_id, proj))
                expected = experts if shard_id is None else 2 * experts
                if len(seen) == expected:
                    loaded.add(name)
                continue
            param = params[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, weight)
            self._expert_shards.pop(name, None)
            if name == "image_encoder.pos_embed":
                self.image_encoder._pos_cache.clear()
            if name.endswith(".mlp.gate.weight"):
                self.get_submodule(
                    name.removesuffix(".gate.weight")
                )._gate_weight_f32 = None
            loaded.add(name)
        return loaded
