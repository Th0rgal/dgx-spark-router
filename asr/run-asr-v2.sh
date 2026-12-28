#!/bin/sh
# Cohere Transcribe 2.0 NVFP4 (`linfer-asr.service`, < 1.8 GiB VRAM) on 127.0.0.1:8002.
# Replaces the legacy 6.1 GiB `vllm-asr-v2` Docker container.
set -e
docker rm -f vllm-asr-v2 >/dev/null 2>&1 || true
sudo -n systemctl restart linfer-asr.service
