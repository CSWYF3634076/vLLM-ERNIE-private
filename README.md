<p align="center">
  <img src="assets/logo.png" alt="Baidu ERNIE" width="600">
</p>

# vLLM-ERNIE

vLLM plugin for ERNIE models, one package per model under
`src/vllm_ernie/models/`. It currently serves ERNIE 5.5
(`Ernie5_5_MoeForCausalLM`: HCA + MLA-DSA, mHC, MoE), base and chat
checkpoints, with ECHO (MTP) and DSpark speculative decoding, the ERNIE chat
renderer and the `ernie5` reasoning / tool-call parsers. It runs on
the released vLLM **0.32.0** wheel, unmodified, on NVIDIA GPUs only.

## News

- [2026/11] vLLM blog: [ERNIE-5.5-Flash-Preview on vLLM](https://vllm.ai/blog/2026-11-24-ernie-5-5-flash-preview)

## Supported Models

| Model | Weights | Use |
|---|---|---|
| ERNIE-5.5-Flash-Base | [FP8](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base) / [BF16](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base-BF16) | Base model, completions, ECHO |
| ERNIE-5.5-Flash-Preview | [FP4](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) / [FP8](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-FP8) / [BF16](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview-BF16) | Chat, reasoning, tool calling, DSpark |
| ERNIE-5.5-Flash | BF16 / W4A8 / W8A8 | Text, image, audio, and video input with text generation |

Set `VLLM_USE_MODELSCOPE=True` to download from
[ModelScope](https://www.modelscope.cn/models/baidu/ERNIE-5.5-Flash-Base); the
repo names are the same on both hubs.

## Model Introduction

ERNIE-5.5-Flash is a sparse Mixture-of-Experts language model from Baidu, with
280B total and 14B activated parameters per token (excluding the 0.36B ECHO
layer), pre-trained from scratch on 33.5T tokens with a context of up to 128K.
Inference supports up to 1,048,576 tokens.



- **Hybrid HCA + MLA-DSA Attention.** 37 of the 43 layers use Heavily
  Compressed Attention (one cached entry per 128 tokens plus a 128-token
  sliding window); 6 layers keep full-context access through MLA with DSA
  sparse attention (top-2048 tokens).
- **Gated Attention and Virtual Head Attention (VHA).** Every attention layer
  adds a low-rank output gate, a low-rank post-mix across heads and QK-norm.
- **Multi-Router Latent MoE.** 42 MoE layers, each with 512 routed experts
  (top-10) and 1 shared expert in a 2048-d latent space, with SiTU-GLU
  activations.
- **mHC.** Manifold-constrained hyper-connections (expansion rate 4) replace
  the residual stream.
- **MultiMax Output Head.** with a learnable piece-wise temperature.
- **ECHO.** The final layer, trained to predict future tokens, doubles as a
  built-in draft; vLLM runs it through its MTP path.
- **DSpark.** The chat models bundle a 3-layer DSpark draft, conditioned on
  the target's last 3 layers, that proposes a block of 7 tokens per step.

## Install

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install vllm==0.32.0
uv pip install git+https://github.com/baidu/vLLM-ERNIE.git
```

The plugin is loaded through the `vllm.general_plugins` entry point in every
vLLM process. `VLLM_PLUGINS=""` disables it. If `vllm serve` reports
`Model architectures ['Ernie5_5_MoeForCausalLM'] are not supported`, the plugin
is not installed in the environment that runs `vllm`, or `VLLM_PLUGINS` is set
and does not include `ernie`.

## Serve

### ERNIE-5.5-Flash

Pass the original ERNIE-5.5-Flash checkpoint directory with `config.json`, the
tokenizer files, and the safetensors shards. The plugin recognizes the nested
text and encoder configs and loads both from the same checkpoint.

```bash
VLLM_USE_BREAKABLE_CUDAGRAPH=1 vllm serve "$ERNIE_FLASH_MODEL_PATH" \
    --trust-remote-code \
    --served-model-name ernie-5.5-flash \
    --api-server-count 1 \
    --cudagraph-metrics \
    --dtype bfloat16 --kv-cache-dtype fp8 \
    --data-parallel-size 4 --enable-expert-parallel --enable-ep-weight-filter \
    --max-model-len 32768 --max-num-seqs 8 --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.80 \
    --skip-mm-profiling \
    --limit-mm-per-prompt '{"image":4,"audio":2,"video":1}' \
    --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,16,64,128,256,512]}'
```

Use `/v1/chat/completions` with `image_url`, `input_audio` or `audio_url`, and
`video_url` content parts. The original Omni Flash checkpoint samples video at
0.5 FPS with a default cap of 32 frames. For the BF16 `step_10000` checkpoint,
the release processor samples at 2 FPS in 10-second segments. The frame budget
depends on the context length. Set `fps` and `max_frames` in `video_url` to
adjust sampling. Each segment places the MP4 audio track after its frames and
uses silence for a missing track. Set `"use_audio": false` in `video_url` for
frames-only input. The segment audio path uses TorchCodec 0.17 or newer.

For SGLang-compatible standalone audio decoding, install `soundfile` and `soxr`
in the serving environment and pass
`--media-io-kwargs '{"audio":{"audio_backend":"soundfile"}}'`.

The `step_10000` decoder uses two passes and rank-128 KV reuse with pipeline
parallel size 1 and local paged KV caches. To use the bundled DSpark draft with
five proposals per verification step, add
`--speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}'`
and include `6,12,24,48` in `cudagraph_capture_sizes`. The decoder uses
breakable CUDA graphs for prefill within the configured capture sizes and full
CUDA graphs for decode and verification.

The merged `step_10000-w8a8-dspark` and `step_10000-w4a8-dspark` checkpoints
carry their quantization settings and the DSpark draft in the same directory.
Set `ERNIE_FLASH_MODEL_PATH` to the checkpoint directory and use the command
above with the DSpark and capture settings. vLLM uses the checkpoint's 128×128
block FP8 settings. W4A8 uses packed MXFP4 for routed expert weights in the
decoder and draft. The multimodal encoder and HCA grouped output projection
are BF16 in both exports. On Blackwell, pass `--moe-backend deep_gemm` for
W4A8 to use the DeepGEMM MXFP4 path. The auto-selected FlashInfer TRT-LLM
backend can require downloading GEMM cubins on first use.
Set `VLLM_DEEP_GEMM_WARMUP=skip` to skip bulk FP8 kernel precompilation at
startup. The kernels can still compile on first use.

### ERNIE-5.5-Flash-Preview and Base text checkpoints

Attention runs data parallel and the MoE expert parallel
(`--data-parallel-size N --enable-expert-parallel`); attention tensor
parallelism (`--tensor-parallel-size` 2, 4 or 8) also works, see Configuration
Tips. The commands below are for one 4-GPU node and use the 128K training
context (`--max-model-len 131072`), with speculative decoding on: DSpark for
the chat models, ECHO (MTP) for the Base models. The smallest GPU counts
that hold the weights:

| GPU memory | FP4 (~155 GB weights) | FP8 (~280 GB weights) | BF16 (~560 GB weights) |
|---|---|---|---|
| 288 GB | 1 GPU | 2 GPUs | 4 GPUs |
| 192 GB | 2 GPUs | 4 GPUs | 8 GPUs (or 2 nodes × 4 GPUs) |
| 80 GB | 4 GPUs | 8 GPUs | 2 nodes × 8 GPUs |

For FP8 weights, `--moe-backend humming` is recommended on
Blackwell-architecture GPUs; without it vLLM uses its default MoE kernel. On
Hopper-architecture GPUs, keep the default. On 80 GB GPUs, serve FP8 on 8
GPUs with `--data-parallel-size 8` and `--gpu-memory-utilization 0.93`; up to
`--max-model-len 262144` fits, 1M does not.


### ERNIE-5.5-Flash-Preview

The chat models need `--trust-remote-code`.

#### FP4

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=3600
vllm serve baidu/ERNIE-5.5-Flash-Preview \
    --trust-remote-code \
    --host 0.0.0.0 \
    --port 8000 \
    --data-parallel-size 4 \
    --enable-expert-parallel \
    --kv-cache-dtype fp8 \
    --max-model-len 131072 \
    --reasoning-parser ernie5 \
    --tool-call-parser ernie5 \
    --enable-auto-tool-choice \
    --attention-config '{"indexer_kv_dtype":"mxfp4"}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
```

#### FP8

`--moe-backend humming` is recommended.

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=3600
vllm serve baidu/ERNIE-5.5-Flash-Preview-FP8 \
    --trust-remote-code \
    --host 0.0.0.0 \
    --port 8000 \
    --data-parallel-size 4 \
    --enable-expert-parallel \
    --moe-backend humming \
    --kv-cache-dtype fp8 \
    --max-model-len 131072 \
    --reasoning-parser ernie5 \
    --tool-call-parser ernie5 \
    --enable-auto-tool-choice \
    --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
```

#### BF16

Same layout as the Base BF16 weights: run on the first node, and
on the second node add `--data-parallel-start-rank 4`.

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export GLOO_SOCKET_IFNAME=${IFACE_NAME}
export NCCL_SOCKET_IFNAME=${IFACE_NAME}
vllm serve baidu/ERNIE-5.5-Flash-Preview-BF16 \
    --trust-remote-code \
    --host 0.0.0.0 \
    --port 8000 \
    --data-parallel-size 8 \
    --data-parallel-size-local 4 \
    --data-parallel-address ${HEAD_IP} \
    --data-parallel-hybrid-lb \
    --enable-expert-parallel \
    --kv-cache-dtype fp8 \
    --max-model-len 131072 \
    --reasoning-parser ernie5 \
    --tool-call-parser ernie5 \
    --enable-auto-tool-choice \
    --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
```

The chat models use DSpark speculative decoding. Drop
`--speculative-config` to serve without a draft.

The FP4 command passes `--attention-config '{"indexer_kv_dtype":"mxfp4"}'`,
which keeps the DSA indexer's query and key cache in MXFP4. It needs
Blackwell-architecture data-center GPUs and the default context parallel
sizes; elsewhere, drop it to keep the FP8 indexer.

Thinking is returned in `reasoning_content`, the answer in `content` and tool
calls in `message.tool_calls`. Thinking is on by default; pass
`"chat_template_kwargs": {"enable_thinking": false}` in a request to turn it
off. `"parallel_tool_calls": false` limits a response to one tool call.

### ERNIE-5.5-Flash-Base

#### FP8

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=3600
vllm serve baidu/ERNIE-5.5-Flash-Base \
    --host 0.0.0.0 \
    --port 8000 \
    --data-parallel-size 4 \
    --enable-expert-parallel \
    --moe-backend humming \
    --kv-cache-dtype fp8 \
    --max-model-len 131072 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```

Drop `--speculative-config` to serve without a draft. ECHO drafts 2 steps
here; 1 or 3 also work.

#### BF16

BF16 runs on two 4-GPU nodes (DP8 + EP8). Set `HEAD_IP` to the first node's
address and `IFACE_NAME` to the network interface between the nodes, then run
on the first node:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export GLOO_SOCKET_IFNAME=${IFACE_NAME}
export NCCL_SOCKET_IFNAME=${IFACE_NAME}
vllm serve baidu/ERNIE-5.5-Flash-Base-BF16 \
    --host 0.0.0.0 \
    --port 8000 \
    --data-parallel-size 8 \
    --data-parallel-size-local 4 \
    --data-parallel-address ${HEAD_IP} \
    --data-parallel-hybrid-lb \
    --enable-expert-parallel \
    --kv-cache-dtype fp8 \
    --max-model-len 131072 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```

The second node runs the same command with `--data-parallel-start-rank 4`.
One 4-GPU node also holds the BF16 weights, but leaves little room for the KV
cache: there, pass `--gpu-memory-utilization 0.95`, `--max-model-len 65536`,
`--max-num-seqs 16`, `--max-num-batched-tokens 8192` and
`--max-cudagraph-capture-size 512` instead.

### **FlashIndexer**

FlashIndexer attaches a lightweight head router to the indexer. For each token the router looks only at that token's own hidden state and selects 8 of the 64 indexer heads for sparse selection, which substantially reduces sparse-indexing computation and keeps the routing cost independent of context length. The DSA interface and the downstream sparse attention are unchanged. The gate weights are read from `<model>/flashindexer/`, and a checkpoint without that subfolder exits at startup. To enable it:

```
    --hf-overrides '{"enable_flashindexer": true}'
```

### 1M Context

The model allows 1,048,576 tokens. Pass `--max-model-len 1048576`; a 1M-token
prefill needs tens of GB of temporary memory on top, so lower
`--gpu-memory-utilization` from the default 0.92 to 0.85, and lower
`--max-num-seqs` so each rank's KV cache holds whole 1M-token requests. The
values are for GPUs with 184 GiB of memory; 80 GB GPUs do not fit 1M:

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=3600
vllm serve baidu/ERNIE-5.5-Flash-Base \
    --host 0.0.0.0 \
    --port 8000 \
    --data-parallel-size 4 \
    --enable-expert-parallel \
    --moe-backend humming \
    --kv-cache-dtype fp8 \
    --max-model-len 1048576 \
    --gpu-memory-utilization 0.85 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```

### Prefill-Decode (PD) Disaggregation

One prefill (P) and one decode (D) 4-GPU node, each DP4 + EP4, move the KV
cache over RDMA with `MooncakeConnector`, behind vllm-router 0.1.16. Install
the Mooncake transfer engine on both nodes and the router on any host that
reaches both:

```bash
uv pip install mooncake-transfer-engine-cuda13   # P and D
uv pip install vllm-router==0.1.16               # router host
```

Set these on both nodes. `IB_DEVICES` lists the InfiniBand HCAs only
(`ibdev2netdev` shows them):

```bash
export P_IP=10.0.0.1
export D_IP=10.0.0.2
export IB_DEVICES=mlx5_0,mlx5_1,mlx5_4,mlx5_5
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=1800        # keep idle router connections
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=600  # fail a stuck KV transfer
```

P node (D is the same with `D_IP` and `kv_consumer`):

```bash
VLLM_HOST_IP=${P_IP} vllm serve baidu/ERNIE-5.5-Flash-Base \
    --host ${P_IP} \
    --port 8000 \
    --data-parallel-size 4 \
    --enable-expert-parallel \
    --moe-backend humming \
    --kv-cache-dtype fp8 \
    --max-model-len 131072 \
    --gpu-memory-utilization 0.85 \
    --max-num-seqs 128 \
    --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"device_name":"'${IB_DEVICES}'"}}'
```

Router:

```bash
vllm-router \
    --host 0.0.0.0 \
    --port 8080 \
    --policy round_robin \
    --vllm-pd-disaggregation \
    --kv-connector mooncake \
    --prefill http://${P_IP}:8000 8998 \
    --decode http://${D_IP}:8000 \
    --intra-node-data-parallel-size 4
```

P serves the Mooncake bootstrap on port 8998. With speculative decoding, pass
the same `--speculative-config` to both nodes. For the chat models, also
pass `--trust-remote-code` and the parser flags to both nodes. The `model`
field of each request must match the served model name; otherwise the request
fails mid-stream instead of returning a 404.

### KV Cache Offload

Long shared prefixes can be kept outside GPU memory and loaded back instead of
recomputed. With `SimpleCPUOffloadConnector`, `cpu_bytes_to_use_per_rank` is
pinned per DP rank, so the rank count times this value must fit in host RAM;
for example, 128 GiB per rank with 4 ranks:

```bash
    --kv-transfer-config '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":137438953472}}'
```

## Request

The Base models continue text, so send prompts to `/v1/completions`; for
few-shot use, put the examples in the prompt and stop at the end of one answer.
The model's `generation_config.json` sets `do_sample=false`,
`temperature=1.0`, `top_p=0.95`. vLLM applies `temperature` and `top_p` from it
but not `do_sample`, so pass `"temperature": 0` for greedy decoding.

```bash
curl http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "baidu/ERNIE-5.5-Flash-Base",
        "prompt": "Question: What is 15% of 240?\nAnswer:",
        "max_tokens": 64,
        "temperature": 0,
        "stop": ["\n"]
    }'
```

The completion text in the response is ` 36`. For the BF16 weights, set
`"model"` to `baidu/ERNIE-5.5-Flash-Base-BF16`. The tokenizer prepends `<|ERNIE_MASK|>`
(id 2) to completions prompts itself; do not add it to the prompt.

The chat models take messages at `/v1/chat/completions`.
Their `generation_config.json` sets `temperature=1.0` and `top_p=0.95`, which
vLLM applies when a request leaves them out.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "baidu/ERNIE-5.5-Flash-Preview",
        "messages": [{"role": "user", "content": "What is 15% of 240?"}],
        "max_tokens": 4096
    }'
```

## Configuration Tips

- **Parallelism.** Data parallel attention with `--data-parallel-size` and
  `--enable-expert-parallel` holds the most KV cache and gives the highest
  throughput. Attention tensor parallelism (`--tensor-parallel-size`, which
  must divide 8) lowers latency at low concurrency; the single KV head is
  replicated on every rank of the TP group, so it holds less KV cache.
- **MoE kernel.** For FP8 weights, `--moe-backend humming` is recommended
  on Blackwell-architecture GPUs. On Hopper-architecture GPUs, keep vLLM's
  default.
- **Long context.** The commands pass `--max-model-len 131072`, the 128K
  training length. The model allows 1,048,576: pass
  `--max-model-len 1048576`, lower `--max-num-seqs` so each rank's KV cache
  holds whole 1M-token requests, and pass `--gpu-memory-utilization 0.85`.
  On 80 GB GPUs 1M does not fit; they reach 262,144 at
  `--gpu-memory-utilization 0.93`.
- **KV cache.** Every command passes `--kv-cache-dtype fp8`, which stores the
  KV cache in FP8; `auto` keeps it in BF16.

## License

Apache License 2.0, see [LICENSE](LICENSE).
