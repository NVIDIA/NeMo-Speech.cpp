# Phonon TTS: in-flight (continuous) batching on GPU

## Context
Phonon generates audio autoregressively, one 80 ms frame per flow-LM step. On GPU, one step for one stream is ~48 (31m) / 63 (40m) tiny kernels that are latency- and weight-read-bound. Today `PhononRuntime::synthesize_chunks` holds `mutex_` for a whole request (`src/tts/phonon/runtime.cpp:153`), so concurrent gRPC/HTTP/bench requests queue behind each other.

The goal is to let up to N concurrent requests share every flow-LM step and every Mimi decode on GPU:
- Streams join and leave at frame boundaries.
- One weight read serves all streams.
- Each stream's latents stay **bit-identical** to a solo run with the same text, voice and seed.

Decisions taken with the user:
- GPU first; CPU keeps today's serial path (executor thread) for now.
- HTTP stays non-streaming; gRPC `SynthesizeOnline` already streams.

### Facts that shape the design (from exploration)
- **CUDA step** (`flow_step_cuda.cu`). Everything is built for a single row:
  - `Params{pos, noise[64]}` in device memory.
  - Scratch vectors sized for one row.
  - The prologue loads one input vector into `Smem::xs[2048]`.
  - `attn_kernel` grid is `n_heads*kAttnSplit` and attends exactly `[0,pos]`, so no mask and n_kv unused.
  - 3 captured graph slots; `submit`/`collect` via events and pinned `params_host_`/`out_host_`.
  - `EPI_FINAL` writes `prev_` on the device, which is what makes speculation possible.
  - The GEMV already reads each weight once per launch. Lanes=32, 8 rows per block.
- **Flow KV** is per-layer `[hd=64, cap=1280, H=8]` F16 on GPU. Per stream that is 15 MiB (31m) / 22.5 MiB (40m).
  - The voice prefix lives in rows `[0, voice_rows)` of the same cache, primed once per voice (`prime_voice`, runtime.cpp:111).
  - Text prefill (`FlowLm::prefill_tokens`, cached graphs keyed by {rows, n_kv}) writes rows from `voice_rows`.
- **Mimi** (`mimi.cpp`):
  - One stream's state: KV ring `[64, 512, 8]` F32 ×2 layers, plus ~57 KB conv/convtr state.
  - Its "batch" is consecutive frames of that one stream.
  - Graphs exist per frame count, each with its own gallocr.
- **ggml/CUDA batching facts:**
  - Batched ggml GEMV changes kernel and warp count with B (MMVQ ≤ 8 columns, MMQ beyond).
  - `flash_attn_ext` switches from the VEC to the MMA kernel when ne3 > 1.
  - So a ggml-batched step would **not** be bit-exact. Our own kernels can be.
- **Reference:** xn-ptts has no cross-request batching. Its servers run requests side by side behind a semaphore, with an RNG per request.
- **Patterns to reuse:**
  - ASR slot arenas with `ggml_get_rows`/`ggml_set_rows` gather and scatter (`src/asr/encoder/fastconformer.cpp:1225-1235, 1461, 1550`).
  - Slot pool and `zero_slots` (`src/asr/encoder/cache_aware_encoder.cpp:296-340`).
  - S2S `TTSStepBatcher` (`src/s2s/pipeline.cpp:367-524`) and its `max_streams` admission CAS (`:719-760`).
- **Bench:** `bench tts -c 1,2,4,8,16` already drives concurrent requests (`app/bench.cpp:316-345`) and reports `first_audio_ms`, `chunk_gap_ms` and aggregate RTFx.
- **Servers:**
  - The HTTP worker pool defaults to 4 threads (`server/http/http_server.h:16`).
  - The gRPC sync server gives each in-flight RPC its own handler thread.

---

## Design

### Overview
```
request threads ──submit Stream──▶ PhononScheduler (one "stepper" thread, GPU)
   ▲  (each waits on its own        ├─ admission: slot alloc → staging prefill → KV row copy into slot
   │   PCM queue, runs on_pcm)      ├─ batched flow step over active slots (BatchedFlowStep, 3-deep pipeline)
   │                                ├─ per-stream: RNG draw, snapshot, EOS policy, budget, chunk transitions
   └──── PCM per stream ◀────────── codec thread: batched Mimi decode over streams (MimiBatch, slot arena)
```
- `PhononRuntime` keeps its public API (`synthesize`, `synthesize_chunks`, callbacks, stats).
  - On GPU with the fast CUDA step, requests go to the scheduler.
  - Otherwise (CPU, or `PHONON_GGML_STEP`), they use today's serial `synthesize_locked`, unchanged.
- **`max_streams`** is a new config option, default 16 on GPU, and sets the slot count.
  - A request that arrives while all slots are busy waits FIFO; it does not error.
  - An optional `max_queue` (default unlimited) rejects with `RESOURCE_EXHAUSTED` / HTTP 503.

### 1. Batched CUDA flow step: `BatchedFlowStep` (extend `flow_step_cuda.{h,cu}`)
- **Slot arenas, indexed by slot:**
  - `kc/vc[l]`: `[hd, cap, H, S]` F16. One `cudaMalloc` per layer, or a ggml `StateBuffer` on the flow backend so prefill copies stay simple.
  - `prev`: `[S, ldim]`.
- **Batch scratch, indexed by batch position b < Bcap:**
  - `x, qkv, attn, ff, y, xf, hh, ada, out` become `[Bcap × dim]` (~75 KB per row, so ~1.2 MB at 16).
- **Per-step params, one H2D memcpy from pinned memory per pipeline slot:**
  - `BatchParams{int n; int slot[Bmax]; int pos[Bmax]; float noise[Bmax][64];}`.
- **GEMV kernel:** `gemv_kernel<PRO,EPI,G>`.
  - Grid is `(ceil(out/8), ceil(n/G))`. The block's prologue loads G input vectors into dynamic shared memory (`G*in` floats; opt in with `cudaFuncSetAttribute(MaxDynamicSharedMemorySize)`, up to 99 KB on sm_86, so G=8 at in=2048).
  - Each lane loads its weights once and accumulates `acc[G]`.
  - The per-stream reduction uses **the same lane split and shuffle tree as the solo kernel**, so each (row, stream) result is bit-identical to B=1.
  - Blocks or streams with `b ≥ n` exit early.
  - Prologue variants run per stream with the same block-reduction order:
    - `PRO_LN` / `PRO_LN_MOD`: per-stream LN.
    - `PRO_ATTN`: per-stream merge of the split partials.
  - Epilogues index `y[b]`; `EPI_FINAL` writes `out[b]` and `prev[slot[b]]`.
  - The G=1 instantiation is the solo path. Check that it matches today's speed.
- **Attention:** grid `(H*kAttnSplit, n)`.
  - Each block reads `pos[b]` and `slot[b]`.
  - KV base is `slot*H*cap*hd`. The same per-stream code path (split chunk `(pos+4)/4`, RoPE, K/V append at row `pos`) keeps it bit-exact.
- **Graphs:**
  - Captured lazily per batch bucket `Bcap ∈ {1,2,4,8,16,32}` × 3 pipeline slots. Kernel arguments are baked; `n`, slots and positions come from device memory.
  - `submit(batch)` picks the smallest bucket ≥ n. `collect()` returns `[n × (ldim+1)]` from pinned memory and the host-side batch manifest (stream ids).
- **Stream ordering:**
  - Every mutation of a slot is enqueued on the step stream, so all slot updates stay in stream order behind in-flight steps:
    - KV prefix and text-row copy at admission or chunk start.
    - BOS reset of `prev[slot]`.
  - The flow step keeps its high stream priority.
- **`supported()`:** add checks on the shared-memory budget and on `S*per-slot KV` fitting in free VRAM. Fail over to the serial path with a warning.

### 2. Admission and prefill (reuse the existing single-stream `FlowLm` as a staging area)
- The scheduler keeps today's `FlowLm` (`flow_` in `PhononRuntime`) as **staging**, along with its voice priming and cached prefill graphs. Prefill numerics therefore stay exactly as they are today.
- **Per chunk start**, on the stepper thread between submits:
  1. `prime_voice(voice)` on staging. This is cached when the voice is unchanged.
  2. `staging.prefill_tokens(tokens, voice_rows)`. This is synchronous ggml.
  3. `cudaMemcpy3DAsync` / 2D copies of rows `[0, voice_rows+n_tokens)` per layer, K and V, from staging into the slot's arena. That is ~2 MB, a few µs.
  4. A BOS write into `prev[slot]`.
  5. The stream enters the active set from the next submitted step.
- Steps 1–2 stall stepping for the prefill duration (~sub-ms). That is acceptable for phase 1; the 3 in-flight steps keep the GPU busy meanwhile.
- **Later optimizations** (phase 5):
  - A prefill worker thread on its own staging `FlowLm`.
  - An LRU voice-prefix cache in device memory (~1.5 MB per voice for 31m) that replaces `prime_voice` recompute when voices alternate.

### 3. Scheduler: `PhononScheduler` (new `src/tts/phonon/scheduler.{h,cpp}`)
- **Per-stream state:**
  - Request inputs: chunks, voice, `NormalRng` (seeded per request as today), temperature and replay noise.
  - Progress: slot, chunk index, `pos`, collected and submitted counts, `EosPolicy`, snapshot deque `(rng, replay_index)`.
  - Flags: `stopping`, `cancelled`, plus an `in_flight` counter per slot.
  - Output: a PCM queue to the request thread, and stats.
- **Stepper loop:**
  - Admit waiting streams while slots are free.
  - While pipeline depth < 3 and the active set is non-empty, for each active stream:
    - draw `ldim` noise from **its own RNG**, in that stream's step order exactly as solo;
    - snapshot the RNG;
    - add `(slot, pos+submitted)` to the batch;
    - then submit.
  - Collect the oldest step. For each stream in it:
    - If the stream already stopped, it is a speculative leftover: discard it and decrement `in_flight`.
    - Otherwise hand the latent to the codec queue and call `on_frame`.
    - Then apply EOS or budget, and check cancel.
  - **On stop:** rewind the RNG to the last kept snapshot, as today (`runtime.cpp:330-334`), and mark the chunk done.
    - If there is a next chunk, re-admit the stream for chunk start once `in_flight == 0`. The KV and prev writes are ordered on the step stream anyway, but this keeps the bookkeeping simple.
    - Otherwise release the slot once `in_flight == 0`.
- **Cancellation:** `on_pcm` returning false, or a client disconnect, sets `cancelled`. The stream stops at its next collect, and its slot drains like EOS.
- **Errors:**
  - A per-stream error (bad voice, capacity exceeded) fails only that request.
  - A CUDA or step failure fails all active streams and resets the scheduler.
- **PCM delivery:** callbacks run on the **request's own thread**. It blocks in `synthesize_chunks`, pops its PCM queue and calls `on_pcm`. One slow client (a gRPC write blocked on flow control) can then never stall the shared stepper or codec thread.
- **Stats:**
  - Keep the existing fields, and add `queue_ms` (wait for a slot).
  - `ttfa_ms` is measured from request entry, so it includes queueing.
  - `flow_ms` and `codec_ms` become the stream's share of batch time (batch time / n).

### 4. Batched Mimi decode: `MimiDecoder` → slot arena (`mimi.cpp`, `model.h`)
- **State arena** with a slot dimension, following the ASR pattern:
  - KV ring `[hd, ring, H, S]`. Ring drops to `align16(250 + Fmax*16)`, so ~2–2.5 MiB per stream F32 at Fmax=4.
  - Conv/convtr state `[elems, S]`.
  - Host-side per-slot `steps_done`, `ring_head`, `ring_step[]`.
  - `reset(slot)` zeroes one slot, like `zero_slots`.
- **Decode graph keyed by (Bcap, F):**
  - x is `[C, F*16, B]`.
  - Conv state is gathered with `ggml_get_rows(arena, slot_ids)` and scattered with `ggml_set_rows`.
  - Transformer KV:
    - Write new K/V rows with `set_rows` at per-stream ring rows.
    - Attend with `q [hd, T, H, B]` over K/V gathered for the B active slots (`get_rows`, ~2 MiB/stream per call).
    - Use a per-stream window mask `[ring, T, 1, B]`.
  - One shared gallocr reserved at the largest graph, so compute buffers are not duplicated per graph. This also trims the GPU-memory overhead measured earlier.
- **Codec scheduling (one codec thread):**
  - Streams with their first frame pending go first, F=1, for TTFA.
  - Otherwise pick F = the largest power of two ≤ 4 such that ≥1 stream has F queued. Batch all streams with ≥F queued; the rest wait for the next call.
  - A chunk boundary resets that slot before its next frames.
  - Keep `codec_min_batch` semantics per stream.
- **Exactness:** Mimi batched output is not bit-identical to solo (ggml kernel selection changes with B), so the target is sample-count equality and ≥ 60 dB SNR vs solo. Today's B=1 slot path should stay bit-identical to the current decoder; verify this.

### 5. Integration and config
- **Config:**
  - `PhononRuntimeConfig` adds `max_streams` and `max_queue`.
  - `phonon_config()` (`src/tts/synthesizer.cpp:65`) also maps `gpu_device`, `kv_capacity` and `codec_min_batch`, which it currently drops.
  - New server/CLI keys in the TTS config registration (`src/tts/magpietts/config.cpp`): `tts.max-streams` / `--max-streams` and `tts.max-queue`.
- **`app/serve.cpp`:** when the TTS model is Phonon, raise the HTTP worker threads to ≥ `max_streams + 2`, as is done for S2S (`serve.cpp:521`). Preemption (`tts.preempt`) keeps its single-active-request semantics.
- **`riva_server`:** no change needed; it already runs one thread per RPC.
- **`tools/phonon_tts.cpp`:** add `--concurrency N`, which runs the input lines as N concurrent requests, and `--check-solo`, which re-runs each line alone and compares latents bitwise and PCM by SNR.
- **Engine README and `BENCHMARK.md`:** document the design, memory per stream and scaling results.

---

## Phases (each ends with tests passing and a local commit)
0. **Document the plan.** Copy this plan into the repo at `.claude/plans/phonon-inflight-batching.md` and commit it locally.
1. **Harness and baseline.**
   - `phonon-tts --concurrency` / `--check-solo`.
   - Extend `benchmarks/.../grpc_bench.py` with `--concurrency`.
   - Record today's serialized numbers at c = 1, 2, 4, 8, 16: aggregate RTFx, TTFA p50/p95, ICL p95, min playback slack, GPU memory.
2. **`BatchedFlowStep`** behind a unit test that runs B random streams for K steps through both the batched step and the solo step, with bitwise equality. Also check that the G=1 speed matches today's `CudaFlowStep`.
3. **Mimi slot arena with B=1 calls**, bit-identical to the current decoder; then the **scheduler**, flow batching end to end.
4. **Cross-stream batched Mimi** and the codec scheduling policy.
5. **Config, servers, docs, memory reporting** in `--verbose` (buffer sizes per arena).
6. *(Later, optional)*:
   - Async prefill thread.
   - LRU voice-prefix cache.
   - CPU batched path.

## Critical files
- `src/tts/phonon/flow_step_cuda.{h,cu}`: batched kernels, slot arenas, graph buckets.
- `src/tts/phonon/flow_lm.cpp`, `model.h`: staging `FlowLm` export of KV rows; slot-arena ownership.
- `src/tts/phonon/mimi.cpp`, `model.h` (`MimiDecoder`): slot arena, (B, F) graphs, shared gallocr.
- `src/tts/phonon/scheduler.{h,cpp}` (new); `runtime.{h,cpp}`: routing, per-request PCM queue.
- `src/tts/synthesizer.cpp` (`phonon_config`); `src/tts/magpietts/config.cpp`; `app/serve.cpp`.
- `tools/phonon_tts.cpp`; `tests/cpp/tts/test_phonon_batch.cpp` (new, model-gated) plus its CMake entry.

## Verification
- **Bit-exactness (ctest, model-gated, GPU):**
  - Batched step == solo step for B ∈ {1,2,3,8,16} over 200 steps with random positions.
  - End to end: 16 concurrent requests with mixed texts, voices, seeds and lengths, including multi-chunk text, give per-stream latents bitwise equal to solo runs, identical sample counts, and PCM SNR ≥ 60 dB.
  - Also test:
    - streams joining mid-batch;
    - EOS with speculative leftovers;
    - chunk transitions;
    - cancellation mid-stream;
    - slot reuse after release;
    - a queued request when all slots are busy;
    - capacity overflow failing only one stream.
- **Regression at concurrency 1:**
  - The 10-utterance protocol gives RTFx within 3% of 211.4 / 167.3, TTFA within +0.2 ms, and WER unchanged.
  - The existing Phonon ctests pass.
  - The CPU path is unchanged (same numbers).
- **Scaling** (`bench tts -c 1,2,4,8,16`, `phonon-tts --concurrency`, gRPC `SynthesizeOnline` with `grpc_bench.py --concurrency`):
  - Report per concurrency: aggregate RTFx, per-stream RTFx, TTFA p50/p95, ICL p95, min slack, GPU memory.
  - Gates: aggregate RTFx at c=8 ≥ 4× c=1; no playback stalls (min slack > 0) at c=16; Whisper WER unchanged on the batched outputs.
- **Servers:** gRPC concurrent smoke test (16 parallel `SynthesizeOnline` streams), and HTTP with `-c 8` via `bench`, or curl in parallel.

---

## Status (2026-10-23)

Phases 0–5 are implemented. Phase 6 (async prefill, voice-prefix cache, CPU batching) is open.

**Correctness**
- The batched flow step is bit-identical to solo steps: 16 streams with staggered joins, shuffled slots and order, and pipelining.
- The scheduler matches the serial runtime bit for bit: 6 concurrent requests on 4 streams, multi-chunk text, mixed voices and seeds.
- Cancellation, capacity overflow and wait-queue rejection are covered by `test_phonon_batch`.
- Multi-stream Mimi is as accurate as single-stream Mimi against fp32 CPU, pooled 51 vs 49 dB. It is not bit-identical, because ggml picks other GPU kernels for other shapes.
- WER is unchanged (1.23%) at 16 concurrent streams.

**Scaling** (31M on RTX A4500, `bench tts`, 30 requests per level)
- Aggregate throughput: 208× (c=1), 386× (c=4), 467× (c=16).
- GRPC with 16 streams: 514×.
- 40M: 162× → 432× at c=16.

**Gates**
- Concurrency 1 stays within 3% of before (31M −1.7%, 40M −2.8%).
- No playback stalls at 16 streams.
- **Missed:** "aggregate RTFX at c=8 ≥ 4× c=1". Measured 2.05× (31M) and 2.29× (40M).

**Why the gate was missed:** the Mimi decoder limits throughput under load. With the decoder skipped, the flow step alone reaches about 880× at 16 streams. The decoder's time is spread over bandwidth-bound passes (GEMMs, elementwise adds, ELU, concats) on 24 kHz activations. Next step: fused CUDA kernels for the SEANet stages, as was done for the flow step.
