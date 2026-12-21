# Batching autoregressive decoders

`src/batching/` holds the model-agnostic part of batched autoregressive
decoding. Three engines use it:

- MagpieTTS in-flight batching ([`tts-batching.md`](tts-batching.md)).
- Canary (AED speech recognition and translation): static and in-flight
  batching, see the Canary section of [`../asr/models.md`](../asr/models.md).
- Phonon TTS in-flight batching on the GPU (`src/tts/phonon/batch_engine.*`):
  pipelined flow-LM steps and a batched Mimi codec stage.

A model plugs in two small interfaces and gets both an in-flight (continuous)
scheduler and a static batch runner. It also gets a per-slot K/V arena layout
that a fused cached-attention op can read without moving any K/V when requests
join or leave.

This is separate from the exact-shape neural microbatching in
[`asr-batching.md`](asr-batching.md). That batcher groups concurrent encoder
and RNNT stage calls that already have identical shapes. It does not schedule
token-by-token decoding.

## Pieces

| file | what |
|---|---|
| `interfaces.h` | `IRequest<Traits>` / `IBackend<Traits>`, `StepStatus` and `Stats`. |
| `request_driver.h` | The per-request segment state machine both runners share (begin a segment, prepare, apply, end), so a request sees the same calls under either. |
| `scheduler.h` | `Scheduler<Traits>`: the in-flight scheduler thread, and `SchedulerConfig`. |
| `static_runner.h` | `StaticBatchRunner<Traits>`: groups of up to `batch` requests, prefilled together and decoded in lockstep. Serial decoding is a runner of batch 1. |
| `finisher_pool.h` | `FinisherPool`: runs request completions (`finish` / `abort` and the done callback) off the scheduler thread; a completion never waits for a free worker, and workers are reused. |
| `async_worker.h` | `AsyncWorker<Job, Result>`: the thread behind an asynchronous prefill (`prefillsAsync`): jobs in order, results collected by `collectPrefills`. |
| `blocking.h` | `submit_and_wait`: a blocking call over the asynchronous submit, used by server threads. |
| `slot_pool.h` | `SlotPool`: slots `[0, max_slots)` plus a reserved dummy slot that pads a step to its bucket. `LaneLayout`: lanes per slot, planar by lane kind (MagpieTTS CFG uses 2, Canary 1). `bucket_for` / `normalize_buckets`: fixed graph shapes. |
| `slot_ring_cache.*` | `SlotRingCache`: per-lane circular self-attention caches, and the step inputs for `fused_attn_cached`. |
| `slot_memory.*` | `SlotMemory`: per-slot cross-attention memory (e.g. MagpieTTS's text), gathered per step with `ggml_get_rows`. |
| `stream_stage.*` | `StreamStage`: a batched streaming stage after the decoder steps (Phonon's Mimi codec): requests push the frames their steps produce, one thread decodes many streams per call through an `ICodecBackend` and hands each stream's output to its `StreamSink`. |

## The interfaces

A request is a sequence of **segments**: MagpieTTS text chunks, or Canary
long-audio segments. Each segment starts with a prefill on the request's slot
and then decodes step by step.

`IRequest<Traits>` is called on the scheduler thread, except `finish` and
`abort`. It has these methods:
- `start(slot)`
- `beginSegment()`
- `prepareStep(RowInput&)`, which returns `Continue`, `EndSegment`, `Failed` or (pipelined
  decode only) `Hold`: no step now, the request waits for its steps in flight
- `applyStep(const RowOutput&)`, which returns `Continue`, `EndSegment` or `Failed`
- `endSegment(bool& more)`
- `finish()`
- `abort()`

`IBackend<Traits>` has these methods:
- `prefill(slot, row, out)` seeds the segment. By default it also runs
  the first decoder step. A backend such as Canary can return false from
  `prefillSteps()` to defer the first step to the decoder. In that case the
  runner calls `prepareStep()` again, so preparation must leave the request
  at the same position.
- `prefillBatch(slots, rows, outs, ok)` with `batchesPrefill()`: a backend overrides
  one of `prefill` and `prefillBatch` (the default of each calls the other). By default,
  `batchesPrefill()` is false and the runners prepare and `prefill` one request
  at a time. A row may then point at shared state that the next request's
  `beginSegment` overwrites; MagpieTTS's text encoder output is one example.
  Canary overrides both to run one batched encoder pass over the admitted
  segments, so its rows own their inputs.
- `prefillsAsync()` and `collectPrefills(slots, outs, ok, wait)`: when
  `prefillsAsync()` is true (the runners then always batch, whatever `batchesPrefill()`
  says, and never call `prefill`), `prefillBatch` only starts the prefill (Canary: an
  encoder pass on its own thread and GPU stream). The runners keep decoding the
  other rows and complete each started row when `collectPrefills` reports it;
  its slot stays reserved until then.
- `decode(slots, rows, outs)`: one batched step.
- `pipelineDepth()`, `submitDecode(slots, rows)` and `collectDecode(outs)`: with a depth
  above 1 the in-flight scheduler keeps that many steps in flight instead of calling
  `decode`; see below.
- `release(slot)`.

Both runners call exactly these methods in the same order for a request. So a
model's static and in-flight paths share every line of model code, and a fake
backend tests the scheduling logic without a model (`tests/cpp/batching/`).

## In-flight scheduler

One thread owns the model. Each iteration:

1. Admits queued requests first-come first-served into free slots, and calls `start()`.
2. Prefills up to `max_prefills_per_iter` requests whose segment starts, as one
   `prefillBatch` call when the backend batches prefill. While other requests decode, this waits until
   `max_decode_steps_before_prefill` decode steps have run since the last
   prefill, or until `prefill_batch_min` requests wait (when set). Canary's prefill
   budget is the number of decode rows. Without encode-ahead, it gathers at least
   one quarter of the decode rows or waits up to eight steps. With encode-ahead,
   it gathers half the encode-ahead slots (at least one) and uses a 32-step limit
   for synchronous prefill. Asynchronous prefill uses the gather threshold or
   the need to fill an idle decode row.
3. Runs one `decode` step for every request in the decode phase, at most
   `max_decode_rows` of them: rows already decoding first, then the others in
   admission order. With fewer decode rows than slots, admitted requests are
   prefilled ahead and wait for a row, and prefill runs at once whenever a row
   would stay empty. Canary uses this (`encode_ahead_slots`, default: as many as
   the decode rows): a slot holds a segment's encoder memory, a decode seat its
   self-attention cache, so the encoder runs on large batches while every decode
   row stays busy.
4. Evicts the requests that ended. `finish()` or `abort()` runs on a `FinisherPool`
   worker, so draining output (MagpieTTS's codec) never blocks the batch.

With asynchronous prefill, step 2 starts a prefill only when none is running, and
then with up to `max_prefills_per_iter` waiting requests once
`prefill_batch_min` of them wait or a decode row would stay empty. Finished prefills are collected at the start of
each iteration; when nothing can decode, the scheduler waits for the running
one. A request cancelled during its prefill leaves once the prefill finished.

The static runner uses asynchronous prefill to pipeline groups. With slots for
two groups, it starts the next group's prefill on the other half of the slots
right after the current group's, so the next encoder pass runs while the
current group decodes.

**Pipelined decode** (Phonon). When `pipelineDepth()` is above 1 the scheduler queues a step
(`submitDecode`) for every request that can take one while fewer than that many are in flight,
and collects the oldest (`collectDecode`) once the pipeline is full or nothing more could be
queued. A request is prepared again before its previous step's output was applied, so its
`prepareStep` must not depend on it (Phonon only draws the step's noise) and returns `Hold`
once its step budget is queued. When an output ends its segment, the outputs of its later
steps are dropped; the request re-prefills, finishes or fails only once all of its steps were
collected (Phonon rewinds its RNG to the snapshot of the last kept step itself).
`hold_slot_until_finished` keeps a slot reserved until the request's `finish()` returned, for
per-slot state that outlives the decoder steps (Phonon's Mimi state shares the slot index).

Cancellation, queue-depth rejection and per-row failures affect only their own
request. `Stats` counts decode steps and rows (the mean batch is rows / steps),
prefills, and the time spent in each phase.

## Exact and fast batching (Canary)

By default Canary's batched results are token-identical to serial decoding:
F32 models compute in full FP32, quantized and F16 models encode one segment
per pass (their kernels depend on the batch shape), and every decoder step of a
model has the same lane count (8, 16 or 32, from its decode rows). Setting
`exact_batching` off allows TF32 tensor cores and batched encoding for every
weight type. It is much faster, and a few transcripts may then change by
rounding with the batch composition.

Canary's encoder also runs in its own Session on its own GPU stream and thread
(`encoder_stream`, on by default with batching): in-flight batching encodes the
next requests while the decoder steps run, and static batching encodes the next
group while the current one decodes. Results do not change; a few fast-mode
in-flight transcripts may, as the batches form differently.

An encoder pass holds at most `max_encode_batch` segments (default 64); a larger
prefill runs as several passes. The encoder's activations grow with the batch times
its longest segment, so this keeps a large engine (e.g. 1024 decode rows) within GPU
memory.

LibriSpeech test-clean / test-other, canary-1b-flash, batch 32, RTX A4500
(RTFx in-flight · static; measured before the encoder kernel work below, see
`BENCHMARK.md` for current numbers):

| Model, math | Same stream | Encoder stream | WER (%) |
|---|---|---|---|
| f32, exact | 300 / 302 · 298 / 301 | 318 / 318 · 306 / 310 | 1.50 / 2.89 |
| f32, fast | 540 / 548 · 545 / 548 | 604 / 614 · 586 / 593 | 1.50 / 2.89 |
| f16, exact | 390 / 376 · 386 / 372 | 411 / 396 · 412 / 397 | 1.48 / 2.89 |
| f16, fast | 619 / 629 · 619 / 626 | 687 / 699 · 668 / 677 | 1.48 / 2.89 |
| q8_0, exact | 344 / 336 · 341 / 333 | 361 / 352 · 362 / 352 | 1.49 / 2.88 |
| q8_0, fast | 500 / 504 · 496 / 501 | 541 / 546 · 522 / 529 | 1.50 / 2.88 |

Outside full FP32 the encoder's CUDA graph also changes shape (`EncoderConfig`):
`tensor_core_attention` runs relative-position attention as cuBLAS GEMMs plus one
shift/mask/softmax kernel; `f16_activations` feeds F16-weight projections F16
inputs, which lets ggml-cuda fuse each projection's GEMM with its bias and SiLU
or residual add (and the LayerNorm after a residual add); `fused_conv_module`
runs the convolution module from GLU to SiLU as one op (`conformer_conv_dw`);
`fused_subsampling` runs the subsampler's first stage (`conv_stem`) and its
1x1 convolutions (`conv_pointwise`) as single ops.

## K/V cache layout

```
SlotRingCache, per layer:  [row_dim * cache_len, lanes, 2]   (plane 0 = K, plane 1 = V)
SlotMemory:                [row_dim * capacity, layers, slots]   (one tensor for K, one for V)
```

- **Self-attention ring.** A lane's cache is a ring. Logical row `j` is at
  physical `(ring_head + j) % cache_len`, oldest first. A seeded prefill of `n`
  rows (`seedLane` + `setSeeded`) sits in the last `n` physical rows with
  `ring_head = 0`.
- **Rows written in place.** `setFilled(slot, n)` marks rows `[0, n)` of the slot's
  lanes as written by a graph: the next step attends all `n`, and the row an attention
  op appends lands at physical row `n`, past the attended ones. Canary keeps each
  segment's encoder memory this way (its encoder graph writes the cross K/V straight
  into a second `SlotRingCache`), so cross attention runs on the same cached-attention
  op as self attention.
- **Step inputs.** Each step passes `lane_slots` and `cache_meta` (ring heads, then
  valid lengths). `fused_attn_cached` attends the newest `valid` rows plus the
  new one, and appends the new K/V at `ring_head`. The caller then calls
  `advance(slot)`. Slot state is read-only outside these calls.
- **Cross-attention memory** (`SlotMemory`) is copied per slot (`copy` + `setLength`)
  and gathered per step row with `ggml_get_rows` on `cross_slots`. Rows past a slot's
  length are masked by the model.
- **Dummy slot.** The last slot of each pads a step to the bucket size, with one zero
  row; `bind` sets it up.

The CPU and CUDA forwards of `fused_attn_cached` are first-party kernels
(`kernels/`), registered through the custom-op hooks of the project's ggml
patches, so batched decoders need `NEMO_SPEECH_GGML_PATCHED`.

## Adding a model

1. Define `Traits` and the row types.
2. Write the batched step over a `SlotRingCache` (and a `SlotMemory` for
   cross attention).
   - Declare the tensors in `Module::define_tensors` with `defineTensors`, zero
     them in `set_data` with `clear`, and call `bind` after `Session::setup`.
   - Seed slots from the model's serial prefill (`seedLane` + `setSeeded`,
     `SlotMemory::copy` + `setLength`), write them in place (`setFilled`), or
     decode the prompt through the step itself.
   - An asynchronous prefill runs its jobs on an `AsyncWorker`.
3. Implement `IBackend` and an `IRequest` adapter that reuses the serial runtime's
   per-request logic. Batched and serial runs then share the same token logic.
4. Test the request and backend under `StaticBatchRunner` and `Scheduler`,
   against the serial path.
