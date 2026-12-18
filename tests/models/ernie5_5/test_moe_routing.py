# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

from vllm_ernie.models.ernie5_5.nvidia.moe import (
    _ernie5_5_routing_torch,
    ernie5_5_routing,
    split_sigmoid_sum,
)

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="CUDA required",
)


def _router_logits(num_tokens):
    logits = torch.randn(num_tokens, 1024, device="cuda", dtype=torch.float32) * 4
    if num_tokens:
        # Saturated, denormal-result and infinite sigmoid inputs.
        edges = torch.tensor(
            [float("inf"), -float("inf"), 0.0, -0.0, 30.0, -88.0, -95.0, -104.0],
            device="cuda",
        )
        logits[0, : edges.numel()] = edges
        logits[-1, 512 : 512 + edges.numel()] = edges.flip(0)
        # Both halves in (-88.7, -87.3): denormal sigmoids that torch keeps.
        tiny = torch.tensor([-88.0, -87.5, -88.5, -float("inf")], device="cuda")
        logits[:, 16:20] = tiny
        logits[:, 528:532] = tiny.roll(1)
    return logits


@pytest.mark.parametrize("num_tokens", [0, 1, 7, 256, 65536])
@requires_cuda
def test_split_sigmoid_sum(num_tokens):
    """Bitwise torch's ``sigmoid(l0) + sigmoid(l1)``."""
    set_random_seed(0)
    logits = _router_logits(num_tokens)
    ref = logits[:, :512].sigmoid() + logits[:, 512:].sigmoid()
    assert torch.equal(split_sigmoid_sum(logits, 512), ref)


@requires_cuda
def test_split_sigmoid_sum_strided():
    set_random_seed(0)
    logits = (torch.randn(7, 2048, device="cuda", dtype=torch.float32) * 4)[:, ::2]
    ref = logits[:, :512].sigmoid() + logits[:, 512:].sigmoid()
    torch.testing.assert_close(split_sigmoid_sum(logits, 512), ref)


@pytest.mark.parametrize("num_tokens", [0, 1, 7, 256, 65536])
@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("topk", [10, 8, 3])
@pytest.mark.parametrize("ties", [False, True])
@requires_cuda
def test_fused_routing_matches_torch(num_tokens, renormalize, topk, ties):
    """Bitwise the torch routing, ids in the same torch.topk(sorted=False) slots."""
    set_random_seed(0)
    scores = split_sigmoid_sum(_router_logits(num_tokens), 512)
    bias = torch.randn(512, device="cuda") * 0.1
    if ties:
        # Many equal biased scores, also at the k-th value.
        scores = (scores * 4).round() / 4
        bias = (bias * 8).round() / 8
    scale = torch.rand(512, device="cuda") + 2.5
    weights, ids = ernie5_5_routing(
        None, scores, topk, renormalize, bias=bias, scale=scale
    )
    ref_w, ref_ids = _ernie5_5_routing_torch(scores, topk, renormalize, bias, scale)
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    assert torch.equal(ids, ref_ids)
    assert torch.equal(weights, ref_w)


@pytest.mark.parametrize("fused", [True, False])
@requires_cuda
def test_routing_masks_padding_rows(monkeypatch, fused):
    from vllm_ernie.models.ernie5_5.nvidia import moe

    set_random_seed(0)
    logits = torch.randn(8, 1024, device="cuda", dtype=torch.float32) * 4
    scores = split_sigmoid_sum(logits, 512)
    if not fused:
        scores = scores.double()
    bias = torch.randn(512, device="cuda", dtype=scores.dtype) * 0.1
    scale = torch.rand(512, device="cuda", dtype=scores.dtype) + 2.5
    ref_w, ref_ids = ernie5_5_routing(None, scores, 10, True, bias=bias, scale=scale)
    is_padding = torch.zeros(16, dtype=torch.bool, device="cuda")
    is_padding[5:] = True
    monkeypatch.setattr(moe, "_padding_mask", lambda n: is_padding[:n])
    weights, ids = ernie5_5_routing(None, scores, 10, True, bias=bias, scale=scale)
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    torch.testing.assert_close(ids[:5], ref_ids[:5])
    torch.testing.assert_close(weights[:5], ref_w[:5])
    assert (ids[5:] == -1).all() and (weights[5:] == 0).all()


def test_padding_mask_shorter_than_tokens(monkeypatch):
    from types import SimpleNamespace

    from vllm_ernie.models.ernie5_5.nvidia import moe

    is_padding = torch.zeros(16, dtype=torch.bool)
    monkeypatch.setattr(moe.envs, "VLLM_MOE_SKIP_PADDING", True)
    monkeypatch.setattr(moe, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        moe, "get_forward_context", lambda: SimpleNamespace(is_padding=is_padding)
    )
    assert moe._padding_mask(8).shape == (8,)
    assert moe._padding_mask(16).shape == (16,)
    # Naive DP dispatch: the router sees all DP ranks' tokens.
    assert moe._padding_mask(64) is None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_loop_routing_selects_pass_bias_and_breaks_ties_by_expert_id(device):
    # With k=3, the tied fourth expert must be left out even though its raw
    # routing score is large. Cover both media and text rows in both passes.
    scores = torch.tensor([0.25, 0.5, 0.75, 1.0, 0.25, 0.5, 0.75, 1.0], device=device)
    ids = torch.tensor([100, 101, 100, 101], device=device)
    passes = torch.tensor([0, 0, 1, 1], device=device)
    packed = torch.column_stack((scores.expand(4, -1), ids == 101, passes))
    first = torch.tensor([3.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0], device=device)
    second = first.roll(1)
    mm_first, mm_second = first.roll(4), second.roll(4)
    scale = torch.arange(1, 9, device=device, dtype=torch.float32)
    weights, expert_ids = ernie5_5_routing(
        None,
        packed,
        3,
        True,
        bias=first - scores,
        scale=scale,
        multimodal_bias=mm_first - scores,
        pass_biases=torch.nn.ParameterList([second - scores]),
        multimodal_pass_biases=torch.nn.ParameterList([mm_second - scores]),
    )
    expected_ids = torch.tensor(
        [[0, 1, 2], [4, 5, 6], [1, 2, 3], [0, 5, 6]], device=device, dtype=torch.int32
    )
    raw_weights = scores[expected_ids.long()]
    expected_weights = raw_weights / raw_weights.sum(-1, keepdim=True)
    expected_weights *= scale[expected_ids.long()]
    torch.testing.assert_close(expert_ids, expected_ids)
    torch.testing.assert_close(weights, expected_weights)


@pytest.mark.parametrize("fused", [True, False])
@requires_cuda
def test_multimodal_routing_replays_with_new_mask(monkeypatch, fused):
    from vllm_ernie.models.ernie5_5.nvidia import moe

    logits = torch.arange(-12, 12, dtype=torch.float32, device="cuda").view(3, 8) / 4
    logits = torch.cat((logits, logits), dim=1)
    scores = logits[:, :8].sigmoid() + logits[:, 8:].sigmoid()
    text_bias = torch.zeros(8, dtype=scores.dtype, device="cuda")
    multimodal_bias = -torch.arange(8, dtype=scores.dtype, device="cuda")
    scale = torch.arange(1, 9, dtype=scores.dtype, device="cuda")
    input_ids = torch.zeros(3, dtype=torch.long, device="cuda")
    padding = torch.tensor([False, False, True], device="cuda")
    monkeypatch.setattr(moe, "_padding_mask", lambda n: padding[:n])

    def route():
        packed = split_sigmoid_sum(logits, 8, input_ids == 101)
        return ernie5_5_routing(
            None,
            packed if fused else packed.double(),
            3,
            True,
            bias=text_bias,
            scale=scale,
            multimodal_bias=multimodal_bias,
        )

    route()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = route()
    for tokens in ([100, 101, 101], [101, 102, 101]):
        input_ids.copy_(torch.tensor(tokens, device="cuda"))
        graph.replay()
        bias = torch.where(input_ids[:, None] == 101, multimodal_bias, text_bias)
        expected_weights, expected_ids = _ernie5_5_routing_torch(
            scores, 3, True, bias, scale, padding
        )
        torch.testing.assert_close(ids, expected_ids)
        torch.testing.assert_close(weights, expected_weights)


@pytest.mark.parametrize("topk", [10, 3])
@requires_cuda
def test_fused_routing_nonfinite_rows(topk):
    """NaN and all -inf rows still give TOPK distinct in-range experts."""
    set_random_seed(0)
    scores = split_sigmoid_sum(_router_logits(6), 512)
    scores[0] = float("nan")
    scores[1] = float("-inf")
    scores[2, ::2] = float("nan")
    scores[3, :500] = float("nan")
    bias = torch.randn(512, device="cuda") * 0.1
    scale = torch.rand(512, device="cuda") + 2.5
    weights, ids = ernie5_5_routing(None, scores, topk, True, bias=bias, scale=scale)
    assert ((ids >= 0) & (ids < 512)).all()
    assert all(len(set(row.tolist())) == topk for row in ids)
    clean = scores[2:].nan_to_num(nan=-1e30)
    ref_w, ref_ids = _ernie5_5_routing_torch(clean, topk, True, bias, scale)
    assert torch.equal(ids[2:], ref_ids)
    assert torch.equal(weights[2:], ref_w)
