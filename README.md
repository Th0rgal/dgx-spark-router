# DGX Spark Router

OpenAI-compatible API router for the NVIDIA DGX Spark (GB10). It serves one
chat model through vLLM and speech-to-text through a second, always-on vLLM
instance.

## Models

| Primary `model` name | Aliases | Backend | Notes |
|---|---|---|---|
| **`qwen4-35b-a3b-heretic-v3`** *(default)* | `qwen4`, `heretic-v3`, `qwen`, `qwen3.8-flash-next`, `flash-next`, `builtin/private` | **lean-infer** (`linfer-heretic.service`, Blackwell `sm_121a` NVFP4 + 27L Qwen4 ViT + distilled `DFlash 2` + `Engram`, port 8001) | 35B/3B-active MoE + multimodal ViT + 64K+ INT8 QSA KV + device-resident CUDA Graph speculative decode; cold start `< 4 s` |
| **`mistral-5-nano`** *(optional swap)* | `nemochonk`, `mistral-5`, `mistral-5-nano-95b-a7b`, `mistralai/nemochonk-nano-95b-a7b-preview`, `mistral-5-nano-derisked` | **lean-infer** (`linfer-nemochonk.service`, Blackwell `sm_121a` MXFP4/MXFP8 + 30L Pixtral ViT + `mtp_layers.0` + `Q2` head screen, port 8001) | 95.2B/6.7B-active hybrid GDP + DSA Sparse MQA + LatentMoE (`55.35 GiB` `.lmn5`); memory-safe unload/load check (`>= 62 GiB` free before start); `mistral-5-nano-derisked` toggles reversible runtime orthogonal projection (`0 ms` reload, `0` weight requantization) |
| **`leanstral-1.5-119b-a6b`** | `leanstral`, `leanstral-1.5`, `lean4`, `proving` | llama.cpp (GGUF NVFP4, port 8001) | Lean 4 proving, tool calls via `chat-templates/leanstral-1.5.jinja`; 128K context; load ~3.6 min. Weights: `Frosty40/Leanstral-1.5-119B-A6B-GGUF-NVFP4` in `~/models` |
| **`glm-5.3-flash`** | `glm`, `glm-5.3`, `glm5`, full HF repo ID | **SparkLab** native engine (not vLLM), NVMe expert streaming, port 8001 | GLM-5.3-Flash-Uncensored-NVFP4, 320B/18B-active, text + image input; ~4-5 tok/s, 8K context, load ~35 s. See [`sparklab/README.md`](sparklab/README.md) |
| **`cohere-transcribe`** | `cohere-transcribe-2.0` | **lean-infer** (`linfer-asr.service`, `< 1.8 GiB` CUDA, port 8002) | `/v1/audio/transcriptions` (JSON, text, verbose_json + 10 ms CTC word timestamps, SSE) |
| **`lighton-ocr-3-4b`** | `thomas-handwriting-specialist` | **lean-infer** (`spark-memory-ocr.service`, `< 250 ms/page` CUDA + hot-swappable LoRA, port 8003) | `/v1/ocr` and `/v1/lora/reload` |

An unknown `model` is rejected with `Unknown model: <name>`. A request without
`model` uses `qwen4-35b-a3b-heretic-v3` (`qwen3.8-flash-next` and `/swap-ple.img` were retired in December 2026; legacy `qwen3.8-flash-next` aliases map seamlessly to `qwen4-35b-a3b-heretic-v3`). Audio and OCR requests never swap the chat model.

A loaded chat model that served a request in the last `ROUTER_SWAP_GRACE_SEC`
(600 s) is not evicted: a request for another chat model gets `503` with
`Retry-After` instead of a swap, which stops retrying clients from bouncing the
box between models. Only one chat model is loaded at a time; switching between qwen3.8-flash-next
and Leanstral 1.5 takes the load time of the target model.

GPT-OSS 120B, Leanstral 2603, Nemotron-3 Super, Gemma-4 and Qwen3.8 27B
OrcaRouter were retired in October 2026 (see git history to
restore one).

## Layout on the Spark

- `/opt/spark/inference`: `router.py`, `swap-model.sh`, `vllm-registry.sh`,
  `launch-vllm.sh`, `asr/` (installed copies of this repo).
- `/etc/spark/inference.env`: model and state paths.
- `/var/lib/spark/inference`: current model, watchdog log.
- `dgx-router.service` runs `router.py` on port 8000; reachable over the
  `lean-mesh` WireGuard overlay at `http://10.88.0.2:8000`.

## Authentication

The router requires an API key (`Authorization: Bearer <key>` or
`x-api-key: <key>`) according to `ROUTER_AUTH`:

- `external` (current): clients outside trusted overlay networks (`10.88.0.0/16`
  `lean-mesh` and `100.64.0.0/10`) need the key; mesh peers and local processes
  on the Spark do not.
- `all`: everyone except local processes on the Spark needs the key.
- `off`: no authentication.

Keys come from `ROUTER_API_KEYS` (comma-separated, for rotation) in
`/etc/spark/router.env` (root, 0600), loaded by the
`dgx-router.service.d/zz-api-key.conf` drop-in. The key is stored in Bitwarden
as `SPARK_ROUTER_API_KEY` (project `sensitive`). `GET /health` stays open.
When behind a reverse proxy, the client is identified by the last
`X-Forwarded-For` entry; direct loopback connections without it are local.

Rotate: add the new key next to the old one, restart `dgx-router`, update
clients (Orb's Spark provider, Bitwarden), then remove the old key.

## Usage

```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/models

curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Hello"}]}'

curl http://localhost:8000/v1/audio/transcriptions \
  -F file=@clip.wav -F model=cohere-transcribe -F language=fr   # -F stream=true for SSE
```

Chat and audio requests take a shared GPU foreground lock
(`arbiter/gpu_idle.py` in dgx-spark-arbiter) so background GPU work yields.

## How it works

- `router.py`: stdlib HTTP server. Resolves aliases, asks `swap-model.sh` to
  (re)start the chat backend if needed, streams chat SSE, proxies `/v1/audio/*`
  to port 8002.
- `swap-model.sh`: start/stop/status of the chat backend. A model is
  preflighted (`launch-vllm.sh` with `PRINT_ONLY=1`) before the running one is
  stopped, so a broken entry cannot take down a working model.
- `vllm-registry.sh`: declarative vLLM model entries (image, weights, flags).
- `launch-vllm.sh`: `docker run` for a registry entry, plus a MemAvailable
  watchdog that removes the container below 2 GiB to avoid a host OOM.
- `install-vllm.sh`, `hf-download.sh`: fetch images and weights for an entry.

### Adding a vLLM model

Add its key to `vllm_keys()` and a case arm in `vllm_config()` in
`vllm-registry.sh`, run `bash install-vllm.sh <key>`, then add the key and
aliases to `MODELS`, `VALID_MODELS` and `MODEL_INFO` in `router.py`.

## Files

- `router.py`, `swap-model.sh`, `vllm-registry.sh`, `launch-vllm.sh`
- `install-vllm.sh`, `hf-download.sh`
- `super_v3_reasoning_parser.py`: vLLM reasoning-parser plugin, loaded only for
  registry entries that set `VR_REASONING_PARSER=super_v3`
- `chat-templates/leanstral-1.5.jinja`: Mistral's official template (the GGUF has none)
- `asr/`: Cohere Transcribe NVFP4 service
- `benchmark.py`, `router.service`
- `spark-daemon/`: Formally verified pure-Lean native router & GPU arbitration daemon (`0 import Lean`, `0 sorryAx`, `supportInterpreter := false`, built on `Th0rgal/lean-sys` `relayHttpStream` + `leansys_verify_stream_relay`):
  - `Spark/Kernel.lean`: Scalar `LNIR`->LLVM gates (`spark_gpu_permit_gate`, `spark_swap_admit`, `spark_swap_retry_after_sec`, `spark_prefill_budget_ms`, `spark_auth_gate`).
  - `Spark/Spec.lean`: `6/6` `non_vacuous_and_tight` proofs audited by `turbo-lean --json audit-spec`.
  - `Spark/Main.lean`: Native HTTP/SSE splice (`spark-daemon serve` / `spark-daemon self-test`).

## License

MIT
