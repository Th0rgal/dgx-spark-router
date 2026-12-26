# Speech-to-text on the Spark: Cohere Transcribe 2.0

- Single active ASR service on `dgx-spark`: container `vllm-asr-v2`
  (`CohereLabs/cohere-transcribe-2.0-vllm`, `CohereAsrV2ForConditionalGeneration`,
  2.15B, 14 languages, native 10 ms CTC word timestamps), bound to `127.0.0.1:8002`
  (`--served-model-name cohere-transcribe`, `restart: unless-stopped`).
- Start/recreate: `sudo sh /opt/spark/inference/asr/run-asr-v2.sh`.
- Calibrated NVIDIA ModelOpt NVFP4 weights (`Haki0x/cohere-transcribe-2.0-NVFP4`,
  `2.21 GiB`) are also staged at `/home/th0rgal/models/cohere-transcribe-2.0-nvfp4-vllm`
  for `lean-infer` NVFP4 / vLLM `cohere_asr_v2` quantized execution; the older
  March 2026 v1 `cohere-transcribe-03-2026` checkpoint and container `vllm-asr`
  are retired.
- Router (`/opt/spark/inference/router.py`) forwards `/v1/audio/*` to `:8002`
  under the GPU foreground lock and `ASR_SEMAPHORE` (concurrency 2, temp-file
  replay on 5xx/restart), with Raw-First personal voice spooling to
  `/var/lib/spark/voice-spool` (`spark-memory` `:8890/api/voice/ingest`,
  excluding PPL/healthcheck sources or `X-Spark-Voice-Capture: 0`).
  Mesh endpoint: `http://10.88.0.2:8000/v1/audio/transcriptions`
- Benchmark: `python3 bench.py http://127.0.0.1:8000 <label>` (needs `refs.json` + `audio/`).
