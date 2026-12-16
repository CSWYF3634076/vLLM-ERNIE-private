# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from torch.nn import functional as F

from vllm_ernie.models.ernie5_5.common.encoder_config import (
    MultimodalEncoderConfig,
    resolve_encoder_config,
)
from vllm_ernie.models.ernie5_5.config import Ernie5_5FlashConfig
from vllm_ernie.models.ernie5_5.nvidia.encoder import (
    Ernie5_5EncoderRMSNorm,
    Ernie5_5EncoderTower,
    MultimodalEncoder,
)
from vllm_ernie.models.ernie5_5.nvidia.encoder_ops import prefix_attention


def test_legacy_checkpoint_sentinel_is_shared_by_encoder_and_decoder():
    raw = {"encoder_config": {}, "text_config": {}, "hyperbody_context_token_id": 117}
    config = Ernie5_5FlashConfig(**raw)
    assert config.text_config.latent_sentinel_token_id == 117
    for source in (raw, config):
        encoder_config = resolve_encoder_config(source)
        assert encoder_config.latent_sentinel_token_id == 117
        assert encoder_config.context_token_id == 117
    with pytest.raises(ValueError, match="sentinel IDs must agree"):
        Ernie5_5FlashConfig(**raw, latent_sentinel_token_id=101)


def test_encoder_parameter_loaders_participate_in_layerwise_reload():
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    config = MultimodalEncoderConfig(
        img_size=14,
        embed_dim=8,
        hidden_size=8,
        vocab_size=8,
        num_mel_bins=4,
        audio_max_position_embeddings=4,
        num_attention_heads=1,
        num_key_value_heads=1,
        num_hidden_layers=1,
        first_k_dense_replace=0,
        n_routed_experts=2,
        n_shared_experts=1,
        moe_intermediate_size=4,
        n_queries_short=2,
        disable_long_query=True,
    )
    encoder = MultimodalEncoder(config)
    record_metadata_for_reloading(encoder)
    encoder.process_weights_after_loading()
    layer = encoder.decoder.layers[0]
    q_proj = "decoder.layers.0.self_attn.q_proj.weight"
    experts = "decoder.layers.0.mlp.experts"
    # Load each module completely so layerwise reload can finalize it in one pass.
    weights = [
        (name, torch.full_like(param, 7))
        for name, param in encoder.named_parameters()
        if param is not layer.mlp.w13 and param is not layer.mlp.w2
    ]
    for expert in range(config.n_routed_experts):
        weights.extend(
            (f"{experts}.{expert}.{projection}.weight", torch.full(shape, value))
            for projection, shape, value in (
                ("gate_proj", (4, 8), 2.0),
                ("up_proj", (4, 8), 3.0),
                ("down_proj", (8, 4), 4.0),
            )
        )

    initialize_layerwise_reload(encoder)
    loaded = encoder.load_weights(weights)
    finalize_layerwise_reload(encoder, model_config=None)
    encoder.process_weights_after_loading()
    assert q_proj in loaded
    torch.testing.assert_close(layer.self_attn._qkv_weight[:8], torch.full((8, 8), 7.0))
    torch.testing.assert_close(layer.mlp.w13[:, :4], torch.full((2, 4, 8), 2.0))
    torch.testing.assert_close(layer.mlp.w13[:, 4:], torch.full((2, 4, 8), 3.0))
    torch.testing.assert_close(layer.mlp.w2, torch.full((2, 8, 4), 4.0))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("context_lens", [[0, 5, 17], [0, 0]])
def test_packed_prefix_attention(device, context_lens):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        from vllm.v1.attention.backends.fa_utils import get_flash_attn_version

        if get_flash_attn_version(head_size=64) != 4:
            pytest.skip("requires FA4")
    config = MultimodalEncoderConfig(
        vocab_size=1,
        hidden_size=64,
        num_attention_heads=1,
        num_key_value_heads=1,
        num_hidden_layers=0,
        n_queries_short=5,
        disable_long_query=True,
    )
    with torch.device(device):
        tower = Ernie5_5EncoderTower(config)
    queries = config.n_queries_short
    tokens = sum(context_lens) + len(context_lens) * queries
    rng = torch.Generator().manual_seed(1353)
    qkv = torch.randn(tokens, 3, 1, 64, generator=rng).to(device, torch.bfloat16)
    q, k, v = qkv.unbind(dim=1)
    packed = tower._pack(context_lens, queries, q)
    assert packed.context_used_lens.dtype == torch.int32
    assert packed.context_used_lens.tolist() == context_lens

    got = prefix_attention(q, k, v, packed)
    expected = []
    start = 0
    for length in context_lens:
        end = start + length + queries
        positions = torch.arange(end - start, device=device)
        mask = (positions < length) | (
            (positions[:, None] >= length) & (positions <= positions[:, None])
        )
        q_seq, k_seq, v_seq = (t[start:end].transpose(0, 1).float() for t in (q, k, v))
        expected.append(
            F.scaled_dot_product_attention(q_seq, k_seq, v_seq, attn_mask=mask)
            .transpose(0, 1)
            .bfloat16()
        )
        start = end
    torch.testing.assert_close(got, torch.cat(expected), atol=2e-3, rtol=8e-3)


def test_encoder_rmsnorm_uses_flashinfer_on_cuda():
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("requires CUDA")
    from flashinfer.norm import rmsnorm

    config = MultimodalEncoderConfig()
    norm = Ernie5_5EncoderRMSNorm(config).to("cuda", torch.bfloat16)
    rng = torch.Generator().manual_seed(10000)
    x = torch.randn(3, 257, config.hidden_size, generator=rng).to(
        "cuda", torch.bfloat16
    )
    with torch.no_grad():
        norm.weight.copy_(torch.randn(config.hidden_size, generator=rng))
        expected = rmsnorm(x.flatten(0, 1), norm.weight, config.rms_norm_eps).view_as(x)
        torch.testing.assert_close(norm(x), expected, rtol=0, atol=0)
