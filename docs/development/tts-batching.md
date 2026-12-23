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

One launch holds up to 32 lanes (16 requests with CFG). A larger batch runs
consecutive launches of up to 16 requests per step over the same K/V arenas
(their lanes address the arenas by slot), so `--tts.max-batch-size` above 16
keeps the fused kernels: on GB10 batch 32 and 64 run about 18% faster than on
the ggml graphs they used before.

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
queue until a completion frees capacity. Requests are spread round robin over
codec lanes (`tts.codec-lanes`: the codec model's backend plus more instances on
the same GPU, each with its own stream), so decodes on different lanes overlap.
Requests sharing a lane take turns, so by default there is one lane per slot (4
to 64): with fewer lanes the decoder produces chunks faster than the lanes
decode them, chunks queue and audio arrives in bursts.

The decoder also competes with the codec for the GPU. The fused decoder and
local-transformer kernels are persistent: one block per SM holding about 100 KB
of shared memory, so no NanoCodec kernel (about 38 KB per block) can share an SM
with them; codec kernels run only in the gaps between persistent launches, and a
chunk (a chain of codec kernels) waits about one persistent kernel per codec
kernel. The ggml graph path keeps the GPU busy step after step. With the codec
fence (`tts.codec-fence`, on by default) each lane records a CUDA event after
enqueuing a chunk, and the decoder's stream waits for those events before each
step's GPU work, so queued chunks run as one burst first. Neither setting
changes the audio.

The graph path samples all rows of a local-transformer round in one launch
(`magpietts_cuda_batch_sample_round`) and writes the codes straight into the
next round's input on the device, so a step reads its codes back once instead
of once per row and round. Each row runs the single-row sampler's arithmetic and
RNG stream, so the codes are unchanged; `NEMO_SPEECH_TTS_LT_ROW_SAMPLING=1`
restores the per-row sampler.

Prefill runs on the scheduler thread by default: the decoder waits while a new
request's baked context is prefilled. With `tts.async-prefill` the prefill and
the slot seeding run on a worker thread with their own CUDA stream (priority
above the decoder, below the codec lanes), on a non-owning view of the model
(`MagpieModel::view`), and the scheduler samples each prefilled slot's first
frame when it collects it. Every MagpieTTS graph compute publishes itself to the
GPU fence, so a queued prefill graph runs before the next decode step. Decode
steps then no longer stall, but a prefill waits for a decode step at each of its
internal synchronizations, so it finishes later: on GB10 at batch 8-16 the p99
inter-chunk headroom rose by 20-35 ms while p99 time to first audio about
doubled, and throughput stayed within 3%. It is off by default.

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
- **Prefill graphs (GB10):** the CUDA backend keys a captured CUDA graph on its
  first node's address and shape, so a graph built anew for every request (and
  every text length) was rarely replayed. The text encoder and the
  baked-context prefill (cross K/V build plus the CFG pair's conditional lane)
  now run as graphs built once per text-length bucket (16-token steps to 128,
  32 to 256, then 64) and replayed. The encoder is causal, so padding cannot
  change the text's outputs; the prefill masks the padded cross-attention keys
  with an additive softmax bias that also carries the log attention prior.
  Request buffers and codec stream contexts are pooled per codec lane instead
  of allocated and freed per request (about 7 cudaMalloc/cudaFree pairs per
  request; cudaFree waits for the whole device). Prefill kernel launches fell
  from about 1,050 to 50 per request. Set `NEMO_SPEECH_TTS_PREFILL_BUCKETS=0`
  or `NEMO_SPEECH_TTS_REQUEST_POOL=0` to compare against the old behaviour.
- **Batched prefill (GB10):** `MagpieDecoder::prefillBatched` runs the text
  encoder, the cross K/V build and the baked-context prefill of all requests
  admitted in one iteration as a single graph with a batch dimension (each
  request attends only to its own text and context: 4-D attention, causal
  convolutions padded per request, padded text masked). Graphs are prebuilt
  per (power-of-two request count, text bucket) and replayed; the first frames
  sample in one fused local-transformer launch. Matmul work grows with the
  token count, so a pass costs about as much GPU time per request as single
  prefills once those replay their graphs; the gain is fewer decode pauses and
  draining a burst. A pass delays its first request until the last is done, so
  only a backlog of 8+ waiting requests prefills 8 at a time
  (`burst_prefills_per_iter`); otherwise 2 per iteration.
- **Batched codec (GB10):** the fused convolution packs several streams into a
  64-row tile when a layer's time extent is short (32 or less): each stream
  keeps its own input window, channel-chunk order and split-K partition, so the
  audio is bit-identical with the original kernel (the default kernels below pick
  other kernels for batched residual layers than for single streams, which round
  differently; `test_nanocodec_batch_stream`), and each weight chunk in shared memory serves up to 16
  streams (convolution GPU time per second of audio 7.8 -> 5.5 ms batched,
  11.4 ms per request). The batched decoder takes at most 8 chunks of one frame
  count per call (oldest first), pads to 1/2/4/8, and returns each call's chunks
  as soon as it finishes. One worker stream is enough (2-4 measured slightly
  slower); the codec fence must stay on (without it decoding outruns the codec).
  Used automatically from 16 slots (`tts.codec-batch-min-slots`).
- **Codec stream state in the convolutions (GB10):** each causal convolution of the
  batched codec keeps its streams' histories (the last `(K - 1) * dilation`
  inputs) in a slot arena. The fused convolution op now reads a stream's history
  straight from its arena row and its first kernel writes the next history,
  replacing a `get_rows` gather and a `set_rows` scatter (and a `concat` for chunks
  shorter than the history) per convolution: about 48% of the codec graph's
  launches. Each slot owns two rows of every arena and alternates between them
  (`slot_rw`: rows read, rows written), so a call never overwrites a history it
  may still read. Bit-identical audio; batched codec alone 299 -> 315 s of audio
  per second (16 streams), end to end RTFx +1% at 64 concurrent requests (within
  noise at 16): the codec runs between the persistent decoder launches.
- **Fused kernels, 32 requests per launch (GB10):** the GEMV phases quantize and
  multiply lanes in groups of 32 against the weight tile staged once in shared
  memory (each group reloads its register fragments from there: keeping them live
  across the next group's prologue spilled registers), so up to 32 CFG requests
  share one read of every weight tile. Bit-identical to 16 per launch; batch 64
  decode step 54 -> 15 ms, RTFx +2-4% at 16-64 (the codec then limits).
  `NEMO_SPEECH_TTS_FUSED_ROWS_PER_LAUNCH` caps it for A/B tests.
- **Batched prefill attention:** encoder and decoder self-attention use
  `ggml_flash_attn_ext` (F16 K/V, F32 accumulation; `NEMO_SPEECH_TTS_PREFILL_FA=0`
  restores the unfused graph): prefill GPU time 10.8 -> 9.5 ms per pass.
- **Codec convolution kernels (GB10):** the residual layers' grouped convolutions
  now pick a kernel by shape (`kernels/cuda/conv1d_fused.cu`):
  - *Window kernel* (streams of >= 128 outputs, batched; single streams of >= 2048):
    per 32-channel chunk a block reads its F32 input window once (coalesced along
    time), applies the snake/leaky activation, stores it transposed as F16 and
    every tap reads it at its shift (no packed copy of the input through DRAM);
    weights stream per (chunk, tap) through a 3-stage cp.async ring; ldmatrix
    fragments, mma.m16n8k16, 8-warp 128x64 tiles (128x32 for 27 channels); n tiles
    adjacent in the grid for L2 reuse, heaviest branch (11 taps) first.
  - *Pack + shifted-load kernel* (batched short streams): a coalesced tiled
    transpose packs the activated input once, then a multistage implicit GEMM
    whose tap-k A tile is the packed input shifted by k * dilation (rows flatten
    stream x time).
  - The original kernel for single short streams and non-grouped convolutions.
  Harness (NanoCodec shapes, batch 1 and 8): 4.58 -> 3.29 ms per pass of every
  shape, 1.3-2.1x on the batched long layers; end to end +11-13% RTFx at 16-64
  concurrent requests, quality unchanged. `NEMO_SPEECH_CONV1D_IMPL=1` restores the
  original kernel. Remaining limit: the window prefetch is one chunk deep (36% of
  stalls are its loads at 2 blocks per SM).
- **Tried and not kept:**
  - *Codec convolution: activation folded into tile staging* (no pack pass): conv
    GPU time 5.6 -> 7.6 ms per s of audio. *Three cp.async stages:* 4.3 -> 6.5 ms
    (occupancy). *128-register cap:* within noise.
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
