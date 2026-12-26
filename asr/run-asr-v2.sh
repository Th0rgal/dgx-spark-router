#!/bin/sh
# vllm-asr-v2 (Cohere Transcribe 2.0) on 127.0.0.1:8002
# Default 1 GiB KV cache; pass an explicit byte count as $1 to override.
set -e
KV="${1:-1073741824}"
docker rm -f vllm-asr-v2 || true
docker run -d --name vllm-asr-v2 --restart unless-stopped --gpus all --network host --ipc host \
  --security-opt label=disable \
  -v /home/th0rgal/models/cohere-transcribe-2.0-vllm:/models/cohere:ro \
  -v /home/th0rgal/.cache/vllm-asr-v2:/root/.cache/vllm \
  -e HF_HUB_OFFLINE=1 -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_MAX_AUDIO_PREPROCESS_WORKERS=3 \
  -e VLLM_MAX_AUDIO_DECODE_DURATION_S=4000 -e VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=700 \
  -e VLLM_MAX_AUDIO_DECODE_BYTES=536870912 \
  vllm/vllm-openai@sha256:e9017cae8e0c7ef40f68fe4dd811b355a327fb88bf5d0449b9e6d5f4b3480901 \
  /models/cohere --served-model-name cohere-transcribe --host 127.0.0.1 --port 8002 \
  --trust-remote-code --max-num-seqs 2 --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.1 --kv-cache-memory "$KV" --enforce-eager \
  --disable-uvicorn-access-log --no-enable-flashinfer-autotune
