# Build switches, runtime knobs, and diagnostics

Every switch that changes which code path runs, in one place. Defaults are what
you want; the rest exist for bisection and debugging.

## Build

| CMake option | Default | Effect |
|---|---|---|
| `NEMO_SPEECH_GGML_PATCHED` | `ON` (`cuda-*`, `cpu-*` presets), `OFF` (`metal-*`, `vulkan-*`) | Apply [`patches/`](../../patches/README.md) to llama.cpp and ggml and, on CUDA, use the fused kernels. `OFF` builds pristine upstream llama.cpp with stock ggml operations. |
| `NEMO_SPEECH_LLAMA_CPP_SOURCE_DIR` | unset | Build ggml and llama.cpp from this tree as-is (for example a `scripts/llama-patches.sh edit` worktree). |
| `GGML_CUDA_GRAPHS` | `ON` | Capture and replay CUDA graphs (upstream option; this project turns it on). |
| `GGML_LLAMAFILE` | `ON` | Tiled CPU matrix multiplication (upstream option; this project turns it on). |
| `NEMO_SPEECH_CUBLAS_SHIM` | `OFF` | Build the drop-in cuBLAS replacement ([cuBLAS shim](cublas-shim.md)). |

Component options (`NEMO_SPEECH_BUILD_*`, `NEMO_SPEECH_WITH_*`) are listed in
[the build guide](../build.md). `NEMO_SPEECH_WITH_NMT` and `NEMO_SPEECH_WITH_GRPC`
are deprecated spellings of `NEMO_SPEECH_BUILD_NMT` and `NEMO_SPEECH_BUILD_GRPC`.

## Runtime (patched CUDA backend)

| Variable | Default | Effect |
|---|---|---|
| `GGML_CUDA_GRAPH_EVICT_AFTER_MS` | `10000`; `0` once a server loads TTS, and for VoiceChat | Drop CUDA graphs idle for this long; `0` keeps them. Read when a CUDA backend is created. |
| `GGML_CUDA_GRAPH_REINSTANTIATE_AFTER_MS` | `250` on integrated GPUs, `0` on discrete GPUs | After this long without ggml work on the GPU, instantiate cached CUDA graphs again before they run. Prevents Jetson Thor faults (Xid 13) and wrong results after idle power gating. `0` turns it off. |
| `GGML_SKINNY_Q8=0` | enabled | Disable the skinny Q8_0 GEMM for block Q8_0 weights. Planar Q8 weights always use it. |
| `GGML_SKINNY_Q8_INPLACE=0` | in place; `0` when ASR and NMT share a process | Keep repacked skinny-Q8 weights in a separate buffer. |
| `NEMO_SPEECH_CONV1D_IMPL` | unset: by shape | Fused 1-D convolution kernel for grouped problems (the NanoCodec residual layers). Unset picks by shape: the window kernel for streams of 128 or more outputs, the pack kernel for batched short streams, the original kernel otherwise. `1` forces the original kernel, `2` the new kernels wherever they apply. |
| `NEMO_SPEECH_CONV1D_FUSED_MULTI=0` | enabled | Original fused-conv kernel: one stream per tile in batched calls instead of packing several short streams into a tile. |
| `NEMO_SPEECH_CONV1D_FUSED_PACK=0` | enabled | Original fused-conv kernel: activate the input inside every tile instead of one pack pass (slower; for comparisons). |
| `NEMO_SPEECH_CONV1D_FUSED_LOG=1` | off | Print one line per distinct fused-conv launch shape, with a running count. |

The SALM engine reads no environment variables; its settings are `asr.salm.*` keys (see
[SALM configuration](../salm/configuration.md)).

Upstream switches that are useful for bisecting a CUDA problem:
`GGML_CUDA_DISABLE_GRAPHS=1`, `GGML_CUDA_DISABLE_FUSION=1`, and
`GGML_SCHED_DEBUG=2`.

## MagpieTTS in-flight batching

Settings that matter in production are `tts.*` keys (see
[TTS configuration](../tts/configuration.md)). These variables exist for
comparisons and diagnosis:

| Variable | Default | Effect |
|---|---|---|
| `NEMO_SPEECH_BATCH_TRACE=1` | off | Per-request timeline on stderr (`BTRACE` lines: submit, slot, prefill start and end, first audio, decode steps, codec calls). |
| `NEMO_SPEECH_TTS_PREFILL_BUCKETS=0` | on | Build the text encoder and prefill graphs per text length instead of per length bucket (no CUDA-graph replay). |
| `NEMO_SPEECH_TTS_REQUEST_POOL=0` | on | Allocate each request's buffers and codec context instead of reusing pooled ones. |
| `NEMO_SPEECH_TTS_PREFILL_FA=0` | on | Unfused self-attention in the batched prefill. |
| `NEMO_SPEECH_TTS_FUSED_ROWS_PER_LAUNCH` | `32` | Cap on requests per fused decoder launch. |
| `NEMO_SPEECH_TTS_CODEC_BATCH_MAX` | `8` | Chunks per batched codec call. |
| `NEMO_SPEECH_TTS_CODEC_BATCH_WORKERS` | `1` | Batched codec calls that run concurrently, each on its own stream. |
| `NEMO_SPEECH_TTS_CODEC_FENCE=1` | off | Codec fence before the runtime sets `tts.codec-fence`. |
| `NEMO_SPEECH_TTS_LT_ROW_SAMPLING=1` | off | Sample each row separately on the ggml local-transformer path. |
| `NEMO_SPEECH_TTS_PREFILL_PRIORITY=1`, `NEMO_SPEECH_TTS_PREFILL_HOLD_CODEC=1`, `NEMO_SPEECH_TTS_JOINED_CONV=1` | off | Experiments measured without a gain on GB10: prefill on a top-priority stream, holding new codec work during a prefill pass, the encoder convolution taps as one GEMM. |

## Other variables

- `NEMO_SPEECH_MODEL_DIR`, `NEMO_SPEECH_MODEL_INDEX`, `NEMO_SPEECH_HF_BASE_URL`: the CLI model store.
- `NEMO_SPEECH_<CONFIG_KEY>`: overrides one configuration key.
- `S2S_*`: VoiceChat tuning; see [VoiceChat configuration](../s2s/configuration.md).
- `MAGPIETTS_LOGIT_DUMP` and `MAGPIETTS_FORCE_CODES`: file paths used for MagpieTTS parity testing.
- `EDGE_SHIM_TRACE_SHAPES`: logs every call in the cuBLAS shim.

## Backend coverage

`check_backend_coverage` loads an ASR GGUF and exercises the frontend and
encoder Sessions used by its CTC or streaming-transducer path, including the
compact CTC head, RNNT/TDT predictor and joint, and cache-aware encoder when
applicable. It then prints their per-op backend assignment.
Use it to catch **silent CPU fallbacks** when enabling a new GPU backend or
updating llama.cpp - a single fallback op mid-graph adds a GPU↔CPU roundtrip per
audio chunk and can significantly increase streaming latency. The lazy offline
transducer path is outside this diagnostic's coverage.

```bash
scripts/configure.sh cuda-asr -DNEMO_SPEECH_BUILD_TOOLS=ON
cmake --build --preset cuda-asr --target check_backend_coverage
build/cuda-asr/bin/check_backend_coverage \
  nemotron-speech-streaming-en-0.6b.q8_0.gguf --gpu 0
# --gpu N    GPU device index (default 0). -1 forces CPU.
```

Append `--diar diar_streaming_sortformer_4spk-v2.q8_0.gguf` to exercise the
optional Sortformer Session in the same run.

Sample output:

```
== CacheStreamRunner cache-aware encoder Session (RNNT) ==
backend summary:
  CUDA0: 2837 nodes
  CPU:     0 nodes
sample (first 20 nodes):
  RESHAPE  encoder.pre_encode.conv.5.weight (reshaped)  -> CUDA0
  ...
CPU-fallback ops (none) ✓
```

Exit code is 0 when no GPU-targeted Session has ops on CPU and nonzero
otherwise, so scripts can use it as a gate.

## Speech-LLM concurrency check

`tests/ci/salm_concurrency_check.py` runs the speech-LLM with real weights. It
transcribes a directory of clips one request at a time, then several at once on
the batched path, with MTP drafting off, and on the upstream llama.cpp path, and
compares each clip's transcript with its own single-request transcript. It fails
when a request returns another request's text or a configuration changes the
output, and names the clips. The unit tests run the engine without weights, so
only this check covers the decoder paths after a llama.cpp update or a change to
`patches/`.

The clips must have different content: with one clip repeated, a swapped
transcript looks correct.

```bash
python3 tests/ci/salm_concurrency_check.py \
  --cli build/cuda-speech/bin/nemo-speech \
  --model NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf \
  --audio-dir clips/
# --encoder FILE   encoder GGUF, if not next to the decoder
# --refs DIR       <clip>.txt references: also scores the single-request run
# --variants LIST  batched,no-mtp,upstream (default: all)
```

`ctest` registers it as `salm_concurrency` when `NEMO_SPEECH_TEST_SALM_MODEL`
and `NEMO_SPEECH_TEST_SALM_AUDIO_DIR` (and optionally
`NEMO_SPEECH_TEST_SALM_ENCODER`) are set at configure time.
