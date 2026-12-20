# Phonon TTS engine

A ggml port of Gradium's Phonon text-to-speech models (`gradium/phonon-31m-en`,
`gradium/phonon-40m-*`). The port follows the reference Rust runtime
[xn-ptts](https://github.com/gradium-ai/xn-ptts) (`ptts`). Phonon GGUFs plug into the
regular `nemo-speech` TTS paths (`synthesize`, `bench tts`, the HTTP/gRPC servers) through
`src/tts/synthesizer.cpp`. A Phonon GGUF carries its own codec, tokenizer, and text
normalization, so it needs no `--codec-model` or `--tokenizer-dir`. With
`tts.phonon-normalizer=nemo` and a TN grammar (`--tn-model-dir`), the Synthesizer runs NeMo's
Sparrowhawk TN on the text before `plan_chunks`; the default, `phonon`, uses only the port's
normalizer (see `docs/tts/phonon.md`, "Text normalization"). For the Riva gRPC server,
`riva_server --tts.model phonon.gguf` is enough; `SynthesizeOnline` streams one message
per codec decode (the first is a single 80 ms frame), and `voice_name` picks the voice.

## Architecture

| Stage | What it does | Files |
| --- | --- | --- |
| Text | Normalizes the text (`en`/`fr`/`de`/`es`/`pt`, or `none`), splits it into sentence-aligned chunks of at most 50 tokens, and cuts any chunk longer than 200 tokens. `prepare_text_prompt` then capitalizes the chunk and adds the final full stop. | `normalize.*`, `text.*` |
| Tokenizer | Unigram with Prepend + Metaspace pre-tokenization and byte fallback, the same pipeline as the checkpoint's `tokenizer.json` | `tokenizer.*` |
| Flow LM | A causal transformer (d=512, 6 layers for 31m and 9 for 40m), primed with the voice's speaker latents and then the text tokens. Each 80 ms frame produces one EOS logit and one 32-d latent from a one-step flow-matching MLP head (LSD, 6 adaLN res-blocks). The noise is `Normal(0, sqrt(T))` from `StdRng(seed)`. | `flow_lm.cpp`, `rng.*` |
| Mimi decoder | A 1x1 projection, then a depthwise ConvTranspose upsample (x16), then a 2-layer windowed transformer (250-frame context), then SEANet (ratios 6/5/4). Each latent becomes 1920 PCM samples at 24 kHz. | `mimi.cpp` |
| Runtime | Plans the request, primes the voice, steps the flow LM until EOS plus the tail frames (or the frame budget), and streams PCM through a callback | `runtime.*` |

One RNG serves a whole request and is shared across its chunks. Each chunk restarts from the
voice-primed KV prefix with a fresh Mimi state, as `ptts::synth` does. A short chunk (four
words or fewer) generates 3 frames after EOS, and a longer one generates 1. The frame budget
is `ceil((tokens / 3 + 2) * frame_rate)`.

## Converting a checkpoint

```bash
# Hugging Face checkout of gradium/phonon-31m-en plus the gradium phonon-voices catalog
python convert_model.py /path/to/phonon-31m-en -o phonon-31m-en.q8_0.gguf \
    --outtype q8_0 --voices-dir /path/to/phonon-voices
```

- `--outtype` takes `q8_0` (the default), `f16`, or `f32`. It sets the type of the flow-LM
  linear layers. `--mimi-outtype` sets the Mimi weights (default `f32`, or `f16` for an f16
  conversion). `--head-outtype` sets the flow head (default: the same as `--outtype`).
- `--voices-dir` embeds every `voices.jsonl` entry whose language the model supports, named
  `<locale>_<name>` (for example `en_us_Easton`). The checkpoint's `default-voice.safetensors`
  becomes the voice `default`. The 31m English checkpoint with the full catalog gives 38
  voices and 184 tensors.
- Detection is automatic: a directory whose `config.json` has both `flow_lm` and `mimi` is
  converted as `--architecture phonon`.

The GGUF stores the hyperparameters under `phonon.*` (`phonon.flow_lm.*`, `phonon.mimi.*`,
`phonon.eos_threshold`, `phonon.languages`, `phonon.voice_names`). It also holds the full
Unigram vocabulary (`phonon.tokenizer.pieces/scores/unk_id/byte_fallback`) and the source
`config.json`.

## Running

```bash
# One-shot synthesis (writes speech.wav by default; --device cpu forces the CPU backend)
nemo-speech synthesize --model phonon-31m-en.q8_0.gguf --voice Easton "Hello from Phonon." -o hello.wav

# Throughput and latency
nemo-speech bench tts --model phonon-31m-en.q8_0.gguf --voice Easton --text "Hello from Phonon."

# Developer tool: WAV output, per-stage timings, frame dumps, and noise replay for parity runs
phonon-tts --model phonon-31m-en.q8_0.gguf --text "Hello from Phonon." -o hello.wav \
    [--voice NAME] [--lang en|fr|de|es|pt|none] [--seed N] [--temperature T] [--cpu] \
    [--dump-frames FILE] [--replay-noise FILE] [--json FILE]

# Concurrent requests (in-flight batching on the GPU); --check-solo then re-runs every line alone
# and compares the latents bit for bit (and requires the PCM within 40 dB SNR of the solo run)
phonon-tts --model phonon-31m-en.q8_0.gguf --input lines.txt --voice Easton --concurrency 16 \
    [--max-streams N] [--max-queue N] [--requests N] --check-solo

# Riva gRPC server (SynthesizeOnline streams; concurrent RPCs are batched)
riva_server --tts.model phonon-31m-en.q8_0.gguf [--tts.max-streams 16]
```

A voice can be given by its full name (`en_us_Easton`) or, when the name is unambiguous, by
its bare name (`Easton`). Lookup ignores case. An unknown voice is an error, and the error
lists the voices the model has. The language code picks the normalizer, and a locale such as
`en-US` is reduced to `en`. The default temperature is 0.3. Temperature 0 adds no noise, so
the output does not depend on the seed.

## Design notes

- **Channel-major activations.** A `[C, T]` ggml tensor holds T frames of C channels. Linear
  layers and the per-tap convolution GEMMs therefore read contiguous frames. The converter
  re-lays out the conv weights to match: a causal conv becomes `[K, Cout, Cin]`, one GEMM per
  tap. A transposed conv becomes `[K*Cout, Cin]`, so one GEMM yields every tap, and the
  overlap of the two kernel halves is added to the previous frame's tail.
- **Persistent state tensors.** Every piece of streaming state lives in backend buffers that
  the graphs read and write in place. That covers the KV caches, conv histories, transposed
  conv overlap tails, and the previous latent. Each call moves only small index/mask inputs and
  the latents or PCM across the host boundary. Fixed-shape graphs are built and allocated once,
  then recomputed.
- **Mimi KV ring.** Mimi transformer keys are stored after RoPE in a ring buffer. Attention
  does not depend on the order of the keys, so the 250-frame window is a mask over ring slots,
  and nothing is shifted or copied.
- **Pipelined codec.** The flow LM and Mimi run on separate backends: two CPU thread pools,
  or two CUDA streams. A codec worker thread decodes every latent already queued, in
  power-of-two batches of up to 16 frames, while the flow LM keeps stepping. After the first
  audio it waits for a few frames (`codec_min_batch`; default 2 on CPU and 4 on GPU) so each
  decode amortizes its fixed cost.
- **One synthesis thread on CPU.** ggml-cpu's OpenMP teams belong to the calling thread, so on
  CPU every request runs on one runtime-owned thread. Servers otherwise call in from whichever
  handler thread is free; through `riva_server` that cost about 30% of CPU RTFx.
- **CUDA flow step** (`flow_step_cuda.cu`). The ggml step graph is about 180 small kernels
  per frame. On CUDA it is replaced by one kernel per phase, about 8 per transformer layer plus
  the flow head, captured into CUDA graphs. The GEMVs read q8_0, f16 or f32 weights straight
  from the ggml buffers. Each GEMV has a fused prologue (layer norm, adaLN modulate, or the
  merge of the split attention partials) and a fused epilogue (bias, residual, GELU, SiLU, or
  gate). Attention is split over keys; each block applies RoPE and appends this frame's K/V to
  the f16 cache that the ggml prefill fills. Three graph slots let steps queue ahead of their
  EOS readback, since the previous latent stays on the device. When generation stops early,
  the speculative frames are dropped and the RNG is rewound, so the output is identical to
  stepping one frame at a time. Set `PHONON_GGML_STEP=1` to use the ggml step graph instead
  (for A/B checks). A persistent megakernel with a software grid barrier between phases was
  slower on an RTX A4500: a barrier plus the per-block input prologue costs about as much as a
  kernel boundary inside a graph.
- **CPU codec.** Two ggml-cpu patches in `patches/` made Mimi decoding about 2x faster. The
  first vectorizes ELU, which had been one `expm1f` per element and cost more than all the
  GEMMs. The second parallelizes f32 concat over rows; the 2-D conv-history concats had run
  single-threaded. The single-channel output conv uses frames as GEMM rows, so it splits over
  time. Mimi weights default to f32 in q8_0 GGUFs, which is the faster GEMM path on CPU and the
  reference precision. On CPU the flow LM gets `hardware_concurrency/4` threads (up to 6) and
  Mimi `hardware_concurrency/2` (up to 12).
- **Folded constants.** The converter folds the summed conditioners into the bias of
  `flow_lm.input_linear` (`num_speakers="1"`, `duration_delta=0`). It also folds the averaged
  time embedding of the single LSD step into `cond_embed`, and Mimi's latent de-normalization
  into its 1x1 output projection. It concatenates the seven adaLN projections of the flow head,
  which all read `silu(y)`, into one matrix.

## In-flight batching (GPU)

On a GPU, concurrent requests share every flow-LM step and every Mimi
decode (`batch_engine.*`, on the shared batching runtime in `src/batching`, see
`docs/development/batching.md`: a `batching::Scheduler` with pipelined decode steps and a
`batching::StreamStage` for Mimi). Requests run as streams, each holding one of `max_streams` slots
(default 16, at most 2048; `--tts.max-streams`, `PhononRuntimeConfig::max_streams`). Streams join
and leave at frame boundaries. Requests beyond the slot count wait in FIFO order;
`--tts.max-queue N` caps that wait queue and rejects requests past it. `max_streams 1` keeps the
one-request-at-a-time runtime, and the CPU backend always uses it.

- **Scheduler thread.** A request is admitted into a free slot. Its voice's prefix KV rows are
  copied into the slot from the voice-prefix cache (every voice prefilled once at startup,
  `FlowBackend::buildVoiceCache` in `batch_engine.cpp`; `PHONON_VOICE_CACHE=0` falls back to re-prefilling the staging
  sequence on a voice switch), and the text of newly admitted streams is prefilled together,
  straight into their slots (`FlowBatch::prefill`; with `PHONON_FUSED_PREFILL=0`, each chunk is
  prefilled on the single-stream staging `FlowLm` and its KV rows copied into the slot). Each
  step then runs every active stream through
  `FlowBatch`, keeping up to three steps in flight. Every stream draws its own noise, keeps its
  own EOS countdown and frame budget, and rewinds its own RNG when it stops, exactly as a solo
  run does.
- **Batched step.** By default the step is a ggml graph (`PHONON_FLOW_GGML=0` selects the fused
  CUDA step, `flow_step_cuda.cu`). Its matrix products are batch-invariant: the tensor-core GEMM
  form of the patched `MUL_MAT` (F16 inputs, F32 accumulation, a K split fixed by the weight
  shape) with the LayerNorm/adaLN prologues and bias/activation/gate/residual epilogues fused
  in. A stream's arithmetic never involves the other streams, so its latents and EOS logits are
  **bit-identical** to running it alone at any batch size, which `test_phonon_batch` and
  `phonon-tts --check-solo` check. (The fused CUDA step gets the same guarantee from explicitly
  rounded GEMVs with a fixed lane split.)
- **Codec thread.** One thread (`batching::StreamStage`) decodes many streams per Mimi call. `MimiDecoder` slots gather
  each stream's conv/convtr state and KV ring plane, and scatter them back after the call.
  Streams still waiting for their first audio are decoded first (`PHONON_CODEC_FIRST` frames
  each, default 1), then streams due their second decode (`PHONON_CODEC_RAMP` frames, default 2:
  the second audio must arrive before the first 80 ms finishes playing, and waiting for a full
  batch there was what limited headroom at high stream counts). After that, up to 4 frames per
  stream per call. See [Phonon](../../../docs/tts/phonon.md#concurrency-and-capacity-gpu) for
  sizing `max_streams` and trading time to first audio for concurrency. This audio is not bit-identical to single-stream decoding,
  because ggml picks other GPU kernels for other shapes. Both are about 50 dB from an fp32 CPU
  decode.
- **Delivery.** PCM goes to each request's own thread, which runs its callback, so a slow
  client cannot stall the shared threads. `ttfa_ms` includes the wait for a slot (`queue_ms`).

**Memory at 16 streams:**

| Part | 31m | 40m |
|---|---|---|
| Flow KV slots | 240 MiB | 360 MiB |
| Mimi slot state | 69 MiB | 69 MiB |
| Shared Mimi compute buffer | 265 MiB | 265 MiB |
| Peak GPU memory (whole process) | 0.93 GiB | 1.05 GiB |

For comparison, peak GPU memory with `max_streams 1` is 0.48 GiB.

Under load, throughput is limited by the Mimi decoder. Its kernels (GEMMs, and elementwise
adds/ELU/concats over 24 kHz activations) take about as much GPU time as the batched flow
step: with the decoder skipped, 16 streams of 31m reach about 880x RTF.

## Parity with the reference

- **Normalizer** (`normalize.*`): an exact port of `ptts::preprocess`, with Unicode property
  tables generated from Rust's standard library (Unicode 17). It matched the Rust
  `normalize_text` byte for byte on the assertions from the Rust unit tests and on fuzzed,
  adversarial, and invalid-UTF-8 corpora.
- **RNG** (`rng.*`): bit-exact with `rand` 0.9.4 `StdRng` (ChaCha12, `seed_from_u64`) and
  `rand_distr` 0.5.1 `Normal<f32>`, including how much of the stream each draw consumes at
  temperature 0.
- **Model** (CPU, f32 GGUF, same seed as the reference): the latents differ from the Rust
  reference by a mean absolute error of about 1e-5. Frame counts are identical, and the audio
  SNR against the reference is 67 to 77 dB.
- For a fixed seed, the flow-LM latents are bit-identical from run to run. With f16 or q8_0
  Mimi weights the PCM is bit-identical too. With f32 Mimi weights on the CPU, the PCM can
  differ at the 1e-7 level between runs: the codec batch partition depends on timing, and
  ggml's f32 GEMM rounds differently for different batch widths.

## Limitations

- No voice cloning from audio. Voices are the precomputed speaker latents embedded at
  conversion time.
- No classifier-free guidance, and only one LSD decode step (`lsd_decode_steps == 1`).
- Conditioners are fixed at conversion time to `num_speakers=1` and `duration_delta=0`.
- Checkpoints with `prefix_sinks`, baked-in voices, a tanh GELU, or a non-summed conditioner
  fuser are rejected by the converter.
- The `UnigramTokenizer` ByteFallback decoder replaces only the invalid bytes of a broken UTF-8
  run, where HF replaces the whole run. The published checkpoints cannot reach this case: their
  vocabularies contain all 256 byte pieces, and decoding only re-joins whole sentences.

## Tests

| ctest | What it checks |
| --- | --- |
| `phonon_rng_kat` | NormalRng and StdRng known answers from the Rust reference (3 seeds x T in {0.3, 1.0, 0}), stream consumption, and copy/rewind |
| `phonon_normalize_kat` | 868 `normalize_text` known answers (`tests/cpp/tts/data/phonon/normalize_kat.tsv`): every language, the `default`/`all`/`none` rule sets, and invalid UTF-8 |
| `phonon_text` | `prepare_text_prompt` and `frame_budget` (mirroring the xn-ptts unit tests), and `UnigramTokenizer` on a tiny vocabulary (results verified with HF `tokenizers`) |
| `phonon_runtime` | Runs only when `NEMO_SPEECH_TEST_PHONON_GGUF` is set (exit 77 skips it otherwise). Checks voice lookup, tokenizer ids against HF, planning, and seeded CPU synthesis: repeatable, finite, non-silent, whole frames, and seed-independent at T=0 |
| `phonon_tn` | Needs the GGUF variable, `NEMO_SPEECH_TEST_TN_MODEL_DIR` (a TN grammar dir) and a `NEMO_SPEECH_WITH_NORM=ON` build (exit 77 skips it otherwise). Checks `tts.phonon-normalizer`: by default Phonon's own normalizer runs alone even with a grammar configured; `nemo` hands Phonon fully verbalized text (money, counts, dates; no digits left); plain words tokenize the same either way; `nemo` without a grammar and unknown values are rejected |
| `phonon_batch` | Needs the GGUF variable and a CUDA GPU (exit 77 skips it otherwise). Checks that 16 batched flow streams (staggered joins, shuffled slots and order, pipelined) are bit-identical to solo steps; that multi-stream Mimi is as accurate as single-stream Mimi against fp32 CPU; and that the scheduler matches the serial runtime bit for bit (6 concurrent requests on 4 streams, multi-chunk text, mixed voices and seeds). Also covers cancellation, KV-capacity failures that stay isolated, and wait-queue rejection |

`tests/conversion/phonon_converter_test.py` covers the converter contract: detection, outtypes,
config validation, conv layouts, `sin_embedding`, and the voice catalog. When
`NEMO_SPEECH_TEST_PHONON_DIR` is set, it also runs a real f32 conversion.
`test_phonon_rng` and `test_phonon_normalize` are built but not registered. They are
stdin/argument drivers whose output matches the Rust dumpers, for diffing at scale.
