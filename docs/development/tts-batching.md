# TTS in-flight batching

MagpieTTS supports in-flight (continuous) batching: concurrent synthesis
requests share batched decoder steps while each one keeps its own text, voice,
sampling settings, random stream and streamed audio. A request joins the batch
as soon as a slot is free. It leaves in the step where it ends (EOS, its step
limit or a cancellation), and its slot goes to the next waiting request.
Batching is opt-in: with `tts.max-batch-size` at `1` (the default) the runtime
synthesizes one request at a time exactly as before.

## Enabling

Set `tts.max-batch-size` to the number of requests that may decode together:

```bash
nemo-speech serve --config config/tts.example.yaml --tts.max-batch-size 8
```

The HTTP server, `riva_server`, the C API (`nemo_speech_tts_synthesizer_config.max_batch_size`)
and the C++ `MagpieTtsRuntime` (`MagpieRuntimeConfig::max_batch_size`) all use
the same setting. Concurrent `synthesize` calls are batched automatically,
with no other client change.

To measure it:

```bash
nemo-speech bench tts --text-file utterances.txt \
    --magpie-model magpie.q8_0.gguf --codec-model codec.gguf --tokenizer-dir extracted \
    --concurrency 1,4,8 --max-batch-size 8
```

Requirements and limits:

- The local transformer must be enabled. All requests use the engine's
  `tts.use-cfg` setting: every request runs classifier-free guidance, or none
  does.
- Each text window (sentence chunk plus up to 20 tokens of history) must fit
  the engine's text capacity of 512 tokens; the total length of the text is not
  limited. If the attention prior lags further behind, the engine keeps only the
  history that fits the capacity. Its decoder steps must fit the per-slot cache,
  sized for the model's `max_decoder_steps`. Requests outside these limits are
  rejected at submission.
- Memory: each slot holds an F32 self-attention cache per lane (about 45 MB per
  lane for the 357M model, twice that with CFG) and its text's cross-attention
  rows.
- Failure isolation: requests that share a decoder step share its outcome. If a
  step fails (a kernel or graph error, or running out of device memory), every
  request in that step fails, not only the one that triggered it; the serial
  runtime fails one request at a time. Keep `tts.max-batch-size` at 1 where one
  request must not be able to fail others.

## Fast path and fallback

With a Q8_0 model on an sm_80+ GPU, each decoder step runs two persistent CUDA
kernels for the whole batch (`src/tts/magpietts/magpietts_batch_fused.cu`):
- the decoder step;
- the local-transformer frame, including in-kernel top-k sampling.

Each lane runs exactly the arithmetic of the single-request kernels. A request's
codes are therefore the same whether it decodes alone or with 15 others, and the
same as the serial runtime's (`test_magpietts_batch_fused`,
`test_magpietts_batch_longform`), as long as both see the same text window. The
engine caps each window at its text capacity (512 tokens), while serial
decoding caps it at the model context (`n_ctx`, 2048). When the attention prior
asks for more history than fits under the engine cap, the batched window keeps
less history than the serial one and the codes can differ from serial.

When the fused kernels are enabled, requests with an effective top-k above 256
use ggml graphs for prefill and decode. Other requests in the same batch can
still use the fused kernels.

The batch engine uses ggml graphs on F16 models, CPU, or other GPUs. It also
uses graphs for `--tts.lt-fp32`, for a CPU local transformer paired with a GPU
model, or for `--tts.sampling-backend=cpu`. The local-transformer setting affects
only that stage. The text encoder and decoder keep the model's backend.

With `--tts.sampling-backend=auto`, sampling follows the local transformer's
backend in both fused and graph steps. `--tts.sampling-backend=cpu` uses CPU
sampling. A CPU local transformer always uses CPU sampling, even when
`--tts.sampling-backend=cuda` is set. The graph decoder's cached attention uses
`fused_attn_cached` (`kernels/cuda/custom_ops.h`), which also has a CPU implementation.

Graph steps keep the projection matrix width fixed as requests join and finish.
The request count changes the number of matrix products in the batch, so seeded
sampling sees consistent logits across batch sizes.

## Architecture

The scheduler, the slot pool and the K/V arena layout are the shared batching
library in `src/batching/` ([`batching.md`](batching.md)). MagpieTTS supplies
its step rows and the model side. All files below are in
`src/tts/magpietts/batch/` unless noted.

| file | role |
|---|---|
| `batch_scheduler.h` | MagpieTTS rows (`MagpieBatchRowInput` / `MagpieBatchRowOutput`) of the shared `batching::Scheduler`: admission (FCFS), prefill budget, batched decode, eviction, cancellation, finishing threads |
| `src/batching/slot_pool.h` | slot ownership, planar lane layout (`[cond_0..cond_{B-1} \| uncond_0..uncond_{B-1}]`, two lanes per slot with CFG), bucket choice |
| `batch_decoder.*` | the ggml step graph over a `batching::SlotRingCache` (self-attention ring caches per lane) and `batching::SlotMemory` (cross-attention rows per slot) |
| `batch_lt.*` | the ggml batched local transformer with per-row host sampling |
| `batch_backend.*` | prefill into shared scratch caches and the handoff to a slot; batched steps on the fused kernels or the graphs |
| `batch_request.h` + `magpietts.cpp` | the request adapter: `MagpieRequestRunner` in engine mode, so the per-request logic is the serial runtime's |
| `batch_engine.*` | the public `submit` / `cancel` / `synthesize` API |

A request moves through these states:

```
QUEUED -> PREFILL -> DECODING --(EOS | step limit | cancel)--> draining audio -> done
                       ^   |
                       +---+  longform chunk boundary: re-prefill on the same slot
```

Each scheduler iteration does four things:
1. Admits waiting requests into free slots.
2. Runs prefill for up to `max_prefills_per_iter` requests: the text encoder, the
   baked-context decoder prefill and the first frame. While other requests are
   decoding, this waits until `max_decode_steps_before_prefill` decode steps have
   run since the last prefill.
3. Decodes one stacked frame for every decoding request in one batched step.
4. Evicts the requests that ended.

NanoCodec runs per request on its own worker thread. Magpie admits at most
twice the decoder slot count, including requests still draining audio or
running a completion callback. At that limit, requests stay in the waiting
queue until a completion frees capacity. Requests are spread over
four codec streams (the codec model's backend plus three more instances on the
same GPU), so decodes on different streams overlap. Requests sharing a stream
take turns.

## Performance notes (RTX A4500, v2607 Q8_0)

- **Kernel step:** 2.15 / 3.49 / 5.31 / 8.91 ms for 1 / 4 / 8 / 16 requests with
  CFG. That is 2.5x / 3.2x / 3.9x the rows per millisecond of a single request
  (no CFG: 4.5x at 8, 5.9x at 16).
- **End to end** (`bench tts`, LJSpeech, 30 requests per concurrency level):

  | `--max-batch-size` | concurrency 1 / 4 / 8 | mean TTFA at 8 |
  |---|---|---|
  | 1 | RTFx 34.3 / 34.2 / 34.0 | 1078.6 ms |
  | 8 | RTFx 34.9 / 62.2 / 73.4 | 70.2 ms |

  See [BENCHMARK.md](../../BENCHMARK.md) for p99 latency and inter-chunk timings.

- **What limits throughput today:**
  1. Prefill, about 13 ms per request and serialized.
  2. NanoCodec, now four streams.
  3. In the kernels, F32 KV-cache reads in self-attention and the
     order-preserving per-lane-pair reductions.
- **Tried and not kept:**
  - *Prefill on a side CUDA stream, overlapped with decode steps.* The
    persistent decode kernels occupy every SM, so the overlapped prefill ran
    slower and the batch filled more slowly. It gave no gain on the ggml path
    either.
  - *Warp-per-(lane, head) self-attention.* It was slower than one item per
    block at the cache lengths measured.
- **Next steps:**
  - Batched prefill: every request's baked-context prefill has the same length,
    and only the text differs.
  - A batched NanoCodec.
  - An F16 self-attention arena. This halves the KV traffic, but the engine
    would no longer reproduce the serial runtime bit for bit.
