# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark draft bundled in the target checkpoint under ``model.mtp.*``."""

import json
import os
import re
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_ernie.models.ernie5_5.config import Ernie5_5Config
from vllm_ernie.models.ernie5_5.patches import _default_bundled_dspark_tokens

# Optional real checkpoints: a bundling target and a standalone draft export.
BUNDLED_CKPT = os.environ.get("ERNIE5_BUNDLED_DSPARK_CKPT")
STANDALONE_CKPT = os.environ.get("ERNIE5_STANDALONE_DSPARK_CKPT")


def _bundling_config(**kwargs) -> Ernie5_5Config:
    return Ernie5_5Config(
        num_hidden_layers=4,
        num_nextn_predict_layers=0,
        compress_ratios=[128, -2, 128, 4],
        dspark_target_layer_ids=[1, 2, 3],
        dspark_noise_token_id=1024,
        dspark_markov_rank=256,
        dspark_block_size=7,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("method", "model", "tokens", "expected"),
    [
        ("dspark", None, None, 7),
        ("dspark", None, 3, 3),
        ("dspark", "/some/draft", None, None),
        ("mtp", None, None, None),
    ],
)
def test_bundled_dspark_tokens_default_to_block_size(method, model, tokens, expected):
    spec = SimpleNamespace(
        method=method,
        model=model,
        num_speculative_tokens=tokens,
        target_model_config=SimpleNamespace(hf_config=_bundling_config()),
    )
    _default_bundled_dspark_tokens(spec)
    assert spec.num_speculative_tokens == expected


def test_multimodal_dspark_sets_aux_layers_outside_decoder_loop():
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
        set_eagle3_aux_hidden_state_layers,
    )

    from vllm_ernie.models.ernie5_5.nvidia.model import (
        Ernie5_5ForCausalLM,
        Ernie5_5Model,
    )
    from vllm_ernie.models.ernie5_5.nvidia.vl_model import (
        Ernie5_5FlashForConditionalGeneration,
    )

    model = Ernie5_5FlashForConditionalGeneration.__new__(
        Ernie5_5FlashForConditionalGeneration
    )
    nn.Module.__init__(model)
    decoder = Ernie5_5ForCausalLM.__new__(Ernie5_5ForCausalLM)
    nn.Module.__init__(decoder)
    decoder.config = SimpleNamespace(num_hidden_layers=43)
    decoder.model = Ernie5_5Model.__new__(Ernie5_5Model)
    nn.Module.__init__(decoder.model)
    decoder.model.loop_range = range(8, 29)
    model.language_model = decoder
    draft_config = SimpleNamespace(dspark_target_layer_ids=[40, 41, 42])
    spec = SimpleNamespace(draft_model_config=SimpleNamespace(hf_config=draft_config))

    set_eagle3_aux_hidden_state_layers(model, spec)
    assert decoder.model.aux_hidden_state_layers == (41, 42, 43)

    draft_config.dspark_target_layer_ids = [14, 41, 42]
    with pytest.raises(ValueError, match="outside the decoder loop"):
        set_eagle3_aux_hidden_state_layers(model, spec)


def _index_names(ckpt: str) -> list[str]:
    with open(os.path.join(ckpt, "model.safetensors.index.json")) as f:
        return list(json.load(f)["weight_map"])


def _fake_draft():
    return SimpleNamespace(
        model=SimpleNamespace(
            confidence_head=object(),
            markov_head=SimpleNamespace(markov_w1=nn.Embedding(4, 2)),
        )
    )


@pytest.mark.parametrize("transposed", [False, True])
def test_dspark_markov_embedding_layout(transposed):
    from vllm_ernie.models.ernie5_5.nvidia.dspark import Ernie5_5DSparkForCausalLM

    name = "model.markov_head.markov_w1.weight"
    expected = torch.arange(8).view(4, 2)
    weight = expected.T if transposed else expected

    [(mapped_name, mapped_weight)] = Ernie5_5DSparkForCausalLM._map_weights(
        _fake_draft(), [(name, weight)]
    )
    assert mapped_name == name
    torch.testing.assert_close(mapped_weight, expected)


@pytest.mark.parametrize("draft_expert_dtype", ["mxfp4", "fp8"])
def test_dspark_uses_draft_expert_dtype(monkeypatch, draft_expert_dtype):
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    from vllm_ernie.models.ernie5_5.nvidia import dspark

    mxfp4 = draft_expert_dtype == "mxfp4"
    target = SimpleNamespace(
        hf_config=_bundling_config(expert_dtype="fp8" if mxfp4 else "mxfp4")
    )
    draft_hf_config = _bundling_config(
        quantization_config={"expert_dtype": draft_expert_dtype}
    )
    quant_config = Fp8Config(True, "dynamic", weight_block_size=[128, 128])
    config = SimpleNamespace(
        model_config=target,
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=draft_hf_config)
        ),
        quant_config=quant_config,
    )

    def build_model(*, vllm_config, prefix):
        assert vllm_config.model_config is target
        assert vllm_config.quant_config.store_dtype == ("mxfp4" if mxfp4 else None)
        return nn.Module()

    monkeypatch.setattr(dspark, "Ernie5_5DSparkModel", build_model)
    monkeypatch.setattr(dspark, "Ernie5_5ParallelLMHead", lambda *a, **kw: nn.Module())
    monkeypatch.setattr(dspark, "LogitsProcessor", lambda *a, **kw: nn.Module())
    monkeypatch.setattr(dspark, "patch_dspark_sample_logits", lambda: None)
    draft = dspark.Ernie5_5DSparkForCausalLM(vllm_config=config)
    assert draft.mxfp4_experts is mxfp4


def test_bundled_dspark_maps_kv_weight_and_scale_to_both_projections():
    from vllm_ernie.models.ernie5_5.nvidia.dspark import (
        Ernie5_5DSparkForCausalLM,
        _unbundle_dspark_weights,
    )

    for leaf in ("weight", "weight_scale_inv"):
        weight = torch.ones(1, 1)
        weights = [
            (
                f"model.layers.2.self_attn.linear_kv_proj.{leaf}",
                torch.zeros_like(weight),
            ),
            (f"model.mtp.2.self_attn.linear_kv_proj.{leaf}", weight),
        ]
        [(context_name, context), (attn_name, attn)] = (
            Ernie5_5DSparkForCausalLM._map_weights(
                _fake_draft(), _unbundle_dspark_weights(weights)
            )
        )
        assert context_name == f"model.context_wkv_proj.{leaf}"
        assert attn_name == f"model.layers.2.attn.fused_wqa_wkv.{leaf}"
        assert context.shard_id == 2 and attn.shard_id == 1
        torch.testing.assert_close(context, weight)
        torch.testing.assert_close(attn, weight)


def _map_names(names: list[str], bundled: bool) -> list[str]:
    from vllm_ernie.models.ernie5_5.nvidia.dspark import (
        Ernie5_5DSparkForCausalLM,
        _unbundle_dspark_weights,
    )

    weights = ((n, torch.empty(1, 1)) for n in names)
    if bundled:
        weights = _unbundle_dspark_weights(weights)
    return [
        n for n, _ in Ernie5_5DSparkForCausalLM._map_weights(_fake_draft(), weights)
    ]


def _shape(name: str) -> str:
    # One entry per expert projection; FP8 scales are ckpt-format only.
    return re.sub(r"\.experts\.\d+\.", ".experts.E.", name.replace("_scale_inv", ""))


@pytest.mark.skipif(
    not (BUNDLED_CKPT and STANDALONE_CKPT), reason="needs real checkpoints"
)
def test_bundled_names_match_standalone_export():
    """Every `model.mtp.*` tensor maps like the standalone export's tensor."""
    bundled = [n for n in _index_names(BUNDLED_CKPT) if n.startswith("model.mtp.")]
    standalone = [
        n
        for n in _index_names(STANDALONE_CKPT)
        if not n.startswith("model.lm_head.")  # target-owned multimax
    ]
    mapped_bundled = _map_names(bundled, bundled=True)
    mapped_standalone = _map_names(standalone, bundled=False)
    # Each bundled tensor yields a weight (linear_kv_proj yields two).
    kv = sum(".self_attn.linear_kv_proj." in n for n in bundled)
    assert len(mapped_bundled) == len(bundled) + kv
    assert {_shape(n) for n in mapped_bundled} == {_shape(n) for n in mapped_standalone}
    # The FP8 linears bring their scales, including the shared projections.
    for name in (
        "model.main_proj.weight_scale_inv",
        "model.context_wkv_proj.weight_scale_inv",
    ):
        assert name in mapped_bundled, name
