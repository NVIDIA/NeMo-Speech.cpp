# Batching autoregressive decoders

`src/batching/` holds the model-agnostic part of batched autoregressive
decoding. Two engines use it:

- MagpieTTS in-flight batching ([`tts-batching.md`](tts-batching.md)).
- Canary (AED speech recognition and translation): static and in-flight
  batching, see the Canary section of [`../asr/models.md`](../asr/models.md).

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
| `slot_pool.h` | `SlotPool`: slots `[0, max_slots)` plus a reserved dummy slot that pads a step to its bucket. `LaneLayout`: lanes per slot, planar by lane kind (MagpieTTS CFG uses 2, Canary 1). `bucket_for` / `normalize_buckets`: fixed graph shapes. |
| `scheduler.h` | `Scheduler<Traits>`: the in-flight scheduler thread. Also defines the `IRequest<Traits>` / `IBackend<Traits>` interfaces, `SchedulerConfig` and `Stats`. |
| `static_runner.h` | `StaticBatchRunner<Traits>`: groups of up to `batch` requests, prefilled together and decoded in lockstep. Same interfaces as the scheduler. |
| `blocking.h` | `submit_and_wait`: a blocking call over the asynchronous submit, used by server threads. |
| `slot_kv_arena.*` | `SlotKvArena`: per-lane circular self-attention caches and per-slot cross-attention memory, plus the step inputs for `ggml_fused_attn_cached` and `ggml_get_rows`. |

`Traits` names a model's step rows:

```cpp
struct MyTraits {
    using RowInput = ...;    // what a request feeds into one step (prefill fields on a segment's first)
    using RowOutput = ...;   // what the step produced for it
    static const char* name();  // log / NVTX label
};
```

## The interfaces

A request is a sequence of **segments**: MagpieTTS text chunks, or Canary
long-audio segments. Each segment starts with a prefill on the request's slot
and then decodes step by step.

`IRequest<Traits>` is called on the scheduler thread, except `finish` and
`abort`. It has these methods:
- `start()`
- `beginSegment()`
- `prepareStep(RowInput&)`
- `applyStep(const RowOutput&)`, which returns `Continue`, `EndSegment` or `Failed`
- `endSegment(bool& more)`
- `finish()`
- `abort()`

`IBackend<Traits>` has these methods:
- `prefill(slot, row, out)`: runs a segment's prefill and its first step.
- `prefillBatch(slots, rows, outs, ok)` with `batchesPrefill()`: by default,
  `batchesPrefill()` is false and the runners prepare and `prefill` one request
  at a time. A row may then point at shared state that the next request's
  `beginSegment` overwrites; MagpieTTS's text encoder output is one example.
  Canary overrides both to run one batched encoder pass over the admitted
  segments, so its rows own their inputs.
- `decode(slots, rows, outs)`: one batched step.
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
   prefill, or until `prefill_batch_min` requests wait (when set). Canary sets a
   budget of every slot, 8 steps and a quarter of the slots, so freed slots
   gather into one encoder pass.
3. Runs one `decode` step for every request in the decode phase, at most
   `max_decode_rows` of them: rows already decoding first, then the others in
   admission order. With fewer decode rows than slots, admitted requests are
   prefilled ahead and wait for a row, and prefill runs at once whenever a row
   would stay empty. Canary uses this (`encode_ahead_slots`, default: as many as
   the decode rows): a slot holds a segment's encoder memory, a decode seat its
   self-attention cache, so the encoder runs on large batches while every decode
   row stays busy.
4. Evicts the requests that ended. `finish()` or `abort()` runs on a short-lived
   finishing thread, so draining output (MagpieTTS's codec) never blocks the batch.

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

LibriSpeech test-clean / test-other, canary-1b-flash, batch 32, RTX A4500:

| Model, mode | In-flight RTFx | Static RTFx | WER (%) |
|---|---:|---:|---|
| f32, exact | 301 / 300 | 297 / 301 | 1.50 / 2.89 |
| f32, fast | 550 / 549 | 544 / 548 | 1.50 / 2.89 |
| q8_0, exact | 342 / 336 | 341 / 332 | 1.49 / 2.88 |
| q8_0, fast | 498 / 503 | 496 / 499 | 1.50 / 2.87 |

## K/V arena layout

```
self-attention, per layer:  [row_dim * cache_len, lanes, 2]   (plane 0 = K, plane 1 = V)
cross-attention:            [cross_dim * cross_capacity, layers, slots]   (one tensor for K, one for V)
```

- **Self-attention cache.** A lane's cache is a ring. Logical row `j` is at
  physical `(ring_head + j) % cache_len`, oldest first. A seeded prefill of `n`
  rows sits in the last `n` physical rows with `ring_head = 0`.
- **Step inputs.** Each step passes `lane_slots` and `cache_meta` (ring heads,
  then valid lengths). `ggml_fused_attn_cached` attends the newest `valid` rows
  plus the new one, and appends the new K/V at `ring_head`. The caller then calls
  `advance(slot)`.
- **Cross-attention memory** is gathered per step row with `ggml_get_rows` on
  `cross_slots`. Rows past a slot's `cross_len` are masked by the model.
- **Dummy slot.** It pads a step to the bucket size, with one zero row of each.

The CPU and CUDA forwards of `ggml_fused_attn_cached` come from the project's
ggml patches, so batched decoders need `NEMO_SPEECH_GGML_PATCHED`.

## Adding a model

1. Define `Traits` and the row types.
2. Write the batched step over a `SlotKvArena`.
   - Declare the tensors in `Module::define_tensors` with `defineTensors`, zero
     them in `set_data` with `clear`, and call `bind` after `Session::setup`.
   - Seed slots from the model's serial prefill (`seedLane` + `setSeeded`,
     `copyCross` + `setCrossLen`), or decode the prompt through the step itself.
3. Implement `IBackend` and an `IRequest` adapter that reuses the serial runtime's
   per-request logic. Batched and serial runs then share the same token logic.
4. Test the request and backend under `StaticBatchRunner` and `Scheduler`,
   against the serial path.
