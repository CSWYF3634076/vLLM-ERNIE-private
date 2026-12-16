# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.core.kv_cache_utils import (
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import allocate_kv_cache, customize_attention_spec

from vllm_ernie.models.ernie5_5.config import Ernie5_5Config
from vllm_ernie.models.ernie5_5.nvidia import lowrank_kv
from vllm_ernie.models.ernie5_5.nvidia.attention import Ernie5_5FlashMLASparseBackend
from vllm_ernie.models.ernie5_5.nvidia.decoder_loop import LoopFusion
from vllm_ernie.models.ernie5_5.nvidia.lowrank_kv import (
    RANK,
    LoopDeltaCache,
    pack_delta,
)


def test_lowrank_loop_offsets_are_relative():
    cfg = SimpleNamespace(
        loop_num_iterations=2,
        loop_kv_reuse="lowrank",
        loop_kv_reuse_rank=RANK,
        loop_kv_reuse_layers=[1, 3],
        is_dsa_layer=lambda layer: layer in (9, 11),
    )
    parse = Ernie5_5Config.decoder_lowrank_offsets
    assert parse(cfg, range(8, 12)) == (1, 3)
    cfg.loop_kv_reuse_layers = [9, 11]
    with pytest.raises(ValueError, match="offsets"):
        parse(cfg, range(8, 12))


def test_absorb_weights_use_head_major_tp_slice(monkeypatch):
    monkeypatch.setattr(lowrank_kv, "get_tensor_model_parallel_rank", lambda: 1)
    n, d_nope, d_value = 2, 3, 4
    source = SimpleNamespace(
        W_UK_T=torch.randn(n, d_nope, 512), W_UV=torch.randn(n, 512, d_value)
    )
    uk = torch.randn(RANK, 2 * n, d_nope)
    uv = torch.randn(RANK, 2 * n, d_value)
    wk, wv = lowrank_kv.extend_absorbed_weights(source, uk.flatten(1), uv.flatten(1))
    torch.testing.assert_close(wk[..., :512], source.W_UK_T)
    torch.testing.assert_close(wv[:, :512], source.W_UV)
    torch.testing.assert_close(wk[..., 512:], uk[:, n:].permute(1, 2, 0))
    torch.testing.assert_close(wv[:, 512:], uv[:, n:].transpose(0, 1))


def test_bf16_fusion_adds_residual_before_rounding():
    generator = torch.Generator().manual_seed(1)

    def rand(*shape):
        return torch.randn(shape, generator=generator).bfloat16()

    h, x = rand(4, 3, 12), rand(4, 3, 12)
    fusion = LoopFusion(12, 1e-6).to(torch.bfloat16)
    fusion.h_norm_weight.copy_(rand(12))
    fusion.x_norm_weight.copy_(rand(12))
    fusion.proj_weight.copy_(rand(24, 12))

    def norm(rows, weight):
        fp32 = rows.float()
        return (
            fp32 * (fp32.square().mean(-1, True) + fusion.eps).rsqrt() * weight
        ).bfloat16()

    features = torch.cat(
        (norm(h, fusion.h_norm_weight), norm(x, fusion.x_norm_weight)), -1
    )
    expected = (features.float() @ fusion.proj_weight.float() + x.float()).bfloat16()
    assert not torch.equal(x + features @ fusion.proj_weight, expected)
    torch.testing.assert_close(fusion(h, x), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
@pytest.mark.parametrize("fp8", [False, True])
def test_pass_two_paged_attention_matches_explicit_keys_and_values(
    fp8, device, monkeypatch
):
    torch.manual_seed(12)
    dtype = torch.bfloat16
    block = 64
    layout = KVCacheLayout.BLNHC if device == "cuda" else KVCacheLayout.BLHNC
    heads, nope, value = 2, 16, 12
    source = SimpleNamespace(
        layer_name="source",
        kv_cache_dtype="fp8_ds_mla" if fp8 else "bfloat16",
        get_attn_backend=lambda: Ernie5_5FlashMLASparseBackend,
        get_kv_cache_spec=lambda _: MLAAttentionSpec(
            block_size=block,
            num_kv_heads=1,
            head_size=576,
            dtype=dtype,
            block_stride_alignment=4608,
        ),
        impl=SimpleNamespace(
            sinks=torch.tensor([0.0, 1.0], device=device),
            softmax_scale=0.11,
        ),
    )
    cache = LoopDeltaCache(source, "delta")
    spec = customize_attention_spec(
        cache.get_attn_backend(), cache.get_kv_cache_spec(None)
    )
    assert spec.state_content_size_bytes == (132 if fp8 else 256)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: layout,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    source_spec = source.get_kv_cache_spec(config)
    if fp8:
        from dataclasses import replace

        source_spec = replace(source_spec, state_content_bytes=656, dtype=torch.uint8)
    groups = get_kv_cache_groups(config, {"source": source_spec, "delta": spec})
    allocation = get_kv_cache_config_from_groups(config, groups, 8 << 20)
    views = allocate_kv_cache(allocation, torch.device(device), layout)
    cache.bind_kv_cache(views["delta"])
    source.kv_cache = views["source"].squeeze(1)
    assert cache.kv_cache.shape[1:] == (block, cache.row_width)

    if device == "cpu":
        # Emulate only the two CUDA cache-addressing kernels.
        def remap(req, table, indices, BLOCK_SIZE, **kwargs):
            safe = indices.clamp_min(0)
            slots = table[req.long()[:, None], (safe // BLOCK_SIZE).long()]
            return (slots * BLOCK_SIZE + safe % BLOCK_SIZE).masked_fill(indices < 0, -1)

        def store(delta, slots):
            live = slots >= 0
            valid_slots = slots[live]
            rows = pack_delta(delta) if fp8 else delta
            cache.kv_cache[valid_slots // block, valid_slots % block] = rows[live]

        monkeypatch.setattr(
            lowrank_kv, "triton_convert_req_index_to_global_index", remap
        )
        monkeypatch.setattr(cache, "store", store)

    def rand(*shape):
        return (torch.randn(shape, device=device) * 0.2).to(dtype)

    c1, c2, rope = rand(2, 512), rand(2, 512), rand(2, 1, 64)
    v, wk, wv = rand(512, RANK), rand(heads, nope, 640), rand(heads, 640, value)
    q = rand(2, heads, nope + 64)
    latent = torch.cat((c1, rope.squeeze(1)), dim=-1)
    if fp8:
        # Explicit source rows with known FP8 values and group scales.
        scale = torch.full((2, 4), 0.0078125, device=device)
        quantized = (c1.float() / scale[:, :1]).to(torch.float8_e4m3fn)
        stored = torch.cat(
            (
                quantized.view(torch.uint8),
                scale.view(torch.uint8),
                rope.squeeze(1).view(torch.uint8),
            ),
            dim=-1,
        )
    else:
        stored = latent
    source.kv_cache[1, :2] = stored

    def i32(values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    def metadata(page, decode):
        return SimpleNamespace(
            num_actual_tokens=2,
            num_decode_tokens=2 if decode else 0,
            req_id_per_token=i32([0, 0]),
            block_table=i32([[page]]),
            block_size=block,
            query_start_loc=i32([0, 2]),
            seq_lens=i32([2]),
        )

    topk = i32([[0, -1] + [-1] * 126, [0, 1] + [-1] * 126])
    slots = {"delta": i32([3 * block, 3 * block + 1]).long()}
    # FlashMLA can label all short initial prefill tokens as decodes.
    for with_prefix in (False, True):
        source_meta = metadata(1, decode=True)
        # A one-token extension with a cache hit is verified separately below.
        if with_prefix:
            source_meta.query_start_loc = i32([0, 1, 2])
            source_meta.seq_lens = i32([1, 2])
            source_meta.req_id_per_token = i32([0, 1])
            source_meta.block_table = i32([[1], [1]])
        delta_meta = metadata(3, decode=True)
        if with_prefix:
            delta_meta.req_id_per_token = i32([0, 1])
            delta_meta.block_table = i32([[3], [3]])
        actual = cache.attend(
            q,
            c1,
            rope,
            c2,
            (v, wk, wv),
            topk,
            {"source": source_meta, "delta": delta_meta},
            slots,
        )
        delta = (c2 - c1) @ v
        c = c1
        if fp8:
            packed = pack_delta(delta)
            torch.testing.assert_close(cache.kv_cache[3, :2], packed)
            ds = packed[:, -4:].contiguous().view(torch.float32)
            delta = (packed[:, :RANK].view(torch.float8_e4m3fn).float() * ds).to(dtype)
            if with_prefix:
                c = quantized.float() * scale[:, :1]
        z = torch.cat((c, delta), dim=-1).float()
        keys = torch.einsum("kc,hpc->khp", z, wk.float())
        values = torch.einsum("kc,hcv->khv", z, wv.float())
        logits = torch.einsum("thp,khp->thk", q[..., :nope].float(), keys)
        logits += torch.einsum("thd,kd->thk", q[..., nope:].float(), rope[:, 0].float())
        logits *= source.impl.softmax_scale
        logits[0, :, 1] = -torch.inf
        sinks = source.impl.sinks.view(1, heads, 1).expand(2, -1, -1)
        probs = torch.cat((logits, sinks), dim=-1).softmax(-1)[..., :2]
        expected = torch.einsum("thk,khv->thv", probs, values)
        # The explicit calculation stays in fp32. The serving path rounds
        # the absorbed query and value reduction to bf16 before projection.
        torch.testing.assert_close(actual.float(), expected, atol=7e-3, rtol=2e-2)

        q_absorbed = torch.einsum("thp,hpc->thc", q[..., :nope].float(), wk.float())
        logits = torch.einsum("thc,kc->thk", q_absorbed.to(dtype).float(), z)
        logits += torch.einsum("thd,kd->thk", q[..., nope:].float(), rope[:, 0].float())
        logits *= source.impl.softmax_scale
        logits[0, :, 1] = -torch.inf
        probs = torch.cat((logits, sinks), dim=-1).softmax(-1)[..., :2]
        absorbed = torch.einsum("thk,kc->thc", probs, z).to(dtype)
        expected = torch.einsum("thc,hcv->thv", absorbed.float(), wv.float()).to(dtype)
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-2)

    # Run a one-token extend with a cached prefix and only update the new slot.
    previous = cache.kv_cache[3, 0].clone()
    prefix_metadata = {}
    for name, page in (("source", 1), ("delta", 3)):
        meta = metadata(page, False)
        meta.num_actual_tokens = 1
        meta.req_id_per_token = i32([0])
        meta.query_start_loc = i32([0, 1])
        prefix_metadata[name] = meta
    actual = cache.attend(
        q[1:],
        c1[1:],
        rope[1:],
        c2[1:],
        (v, wk, wv),
        topk[1:],
        prefix_metadata,
        {"delta": slots["delta"][1:]},
    )
    torch.testing.assert_close(cache.kv_cache[3, 0], previous)
    torch.testing.assert_close(actual, expected[1:], atol=2e-3, rtol=1e-2)

    # Piecewise replay uses a capture-size output with fewer live KV rows.
    padded_q = torch.cat((q, q.new_zeros((14, heads, nope + 64))))
    wide_topk = torch.nn.functional.pad(topk, (0, 2176 - topk.shape[1]), value=-1)
    actual = cache.attend(
        padded_q,
        c1,
        rope,
        c2,
        (v, wk, wv),
        wide_topk,
        {"source": metadata(1, True), "delta": metadata(3, True)},
        slots,
    )
    assert actual.shape == (16, heads, value)
    torch.testing.assert_close(actual[2:], torch.zeros_like(actual[2:]))

    if fp8 and device == "cuda":
        # Same graph shape, different request lengths and write slots.
        source_meta = metadata(1, decode=True)
        delta_meta = metadata(3, decode=True)
        write_slots = slots["delta"].clone()

        def attend():
            return cache.attend(
                q,
                c1,
                rope,
                c2,
                (v, wk, wv),
                topk,
                {"source": source_meta, "delta": delta_meta},
                {"delta": write_slots},
            )

        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = attend()
        for seq_len, last_slot in ((3, -1), (2, 3 * block + 1)):
            source_meta.seq_lens.fill_(seq_len)
            write_slots[-1] = last_slot
            expected = attend()
            graph.replay()
            torch.testing.assert_close(captured, expected)


def test_multimodal_loader_validates_complete_decoder_stream():
    from torch import nn

    from vllm_ernie.models.ernie5_5.nvidia.vl_model import (
        Ernie5_5FlashForConditionalGeneration,
    )

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.validated = []

        def load_weights(self, weights):
            assert self._nested_weight_loader
            return {name for name, _ in weights}

        def validate_loaded_weights(self, loaded):
            self.validated.append(loaded)

    model = nn.Module()
    model.language_model = Decoder()
    model.encoder = nn.Linear(1, 1, bias=False)
    model.hf_to_vllm_mapper = None
    weights = [
        ("language_model.model.layers.14.ffn.pass_biases.0", torch.ones(1)),
        ("encoder.weight", torch.ones(1, 1)),
        ("language_model.model.loop_fusion.kv_lowrank_v_6", torch.ones(1)),
    ]
    loaded = Ernie5_5FlashForConditionalGeneration.load_weights(model, iter(weights))
    assert loaded == {name for name, _ in weights}
    assert model.language_model.validated == [
        {
            weights[0][0].removeprefix("language_model."),
            weights[2][0].removeprefix("language_model."),
        }
    ]
    assert not model.language_model._nested_weight_loader


def test_multimodal_loader_reads_decoder_secondary_weights():
    from torch import nn

    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    from vllm_ernie.models.ernie5_5.nvidia.vl_model import (
        Ernie5_5FlashForConditionalGeneration,
    )

    model = Ernie5_5FlashForConditionalGeneration.__new__(
        Ernie5_5FlashForConditionalGeneration
    )
    nn.Module.__init__(model)
    model.language_model = nn.Module()
    source = DefaultModelLoader.Source(
        "checkpoint", revision=None, subfolder="flashindexer"
    )
    model.language_model.secondary_weights = [source]

    loader = DefaultModelLoader.__new__(DefaultModelLoader)
    loader._get_weights_iterator = lambda src: iter([(src.subfolder, torch.ones(1))])
    config = SimpleNamespace(model="checkpoint", revision=None)
    assert [name for name, _ in loader.get_all_weights(config, model)] == [
        None,
        "flashindexer",
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_delta_cache_flashmla_metadata_builder():
    from vllm.v1.attention.backend import CommonAttentionMetadata

    device = torch.device("cuda", torch.cuda.current_device())
    spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    source = SimpleNamespace(
        kv_cache_dtype="fp8_ds_mla",
        get_attn_backend=lambda: Ernie5_5FlashMLASparseBackend,
        get_kv_cache_spec=lambda _: spec,
    )
    cache = LoopDeltaCache(source, "delta")
    model_config = SimpleNamespace(
        hf_text_config=Ernie5_5Config(),
        model_arch_config=SimpleNamespace(total_num_attention_heads=64),
        get_num_attention_heads=lambda _: 64,
        max_model_len=1024,
        dtype=torch.bfloat16,
    )
    config = SimpleNamespace(
        model_config=model_config,
        cache_config=SimpleNamespace(block_size=64, cache_dtype="fp8_ds_mla"),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=128, max_num_seqs=2),
        compilation_config=SimpleNamespace(static_forward_context={"delta": cache}),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
        speculative_config=None,
    )
    builder = cache.get_attn_backend().get_builder_cls()(
        cache.get_kv_cache_spec(config), ["delta"], config, device
    )
    query_start = torch.tensor([0, 1, 2], dtype=torch.int32)
    seq_lens = torch.tensor([4, 8], dtype=torch.int32)
    block_table = torch.tensor([[1], [3]], dtype=torch.int32, device=device)
    slot_mapping = torch.tensor([67, 199], device=device)
    metadata = builder.build(
        0,
        CommonAttentionMetadata(
            query_start_loc=query_start.to(device),
            query_start_loc_cpu=query_start,
            seq_lens=seq_lens.to(device),
            seq_lens_cpu_upper_bound=seq_lens,
            num_reqs=2,
            num_actual_tokens=2,
            max_query_len=1,
            max_seq_len=8,
            block_table_tensor=block_table,
            slot_mapping=slot_mapping,
        ),
    )
    assert metadata.block_size == 64
    torch.testing.assert_close(metadata.block_table, block_table)
    torch.testing.assert_close(metadata.slot_mapping, slot_mapping)
    assert metadata.req_id_per_token[:2].tolist() == [0, 1]
