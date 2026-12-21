# Phonon TTS engine

A ggml port of Gradium's Phonon text-to-speech models (`gradium/phonon-31m-en`,
`gradium/phonon-40m-*`, `gradium/phonon-13.3m-en`, `gradium/phonon-6.8m-en`,
`gradium/phonon-4.5m-en-9voices`). The port follows the reference Rust runtime
[xn-ptts](https://github.com/gradium-ai/xn-ptts) (`ptts`); the small checkpoints' features (flow
head types, `decoder_dimension`, voice tables) follow its main branch as of 18b05be. Phonon
GGUFs plug into the regular `nemo-speech` TTS paths (`synthesize`, `bench tts`, the HTTP/gRPC
servers) through `src/tts/synthesizer.cpp`. A Phonon GGUF carries its own codec, tokenizer, and text
normalization, so it needs no `--codec-model` or `--tokenizer-dir`. With
`tts.phonon-normalizer=nemo` and a TN grammar (`--tn-model-dir`), the Synthesizer runs NeMo's
Sparrowhawk TN on the text before `plan_chunks`; the default, `phonon`, uses only the port's
normalizer (see `docs/tts/models.md`, "Phonon text normalization"). For the Riva gRPC server,
`riva_server --tts.model phonon.gguf` is enough; `SynthesizeOnline` streams one message
per codec decode (the first is a single 80 ms frame), and `voice_name` picks the voice.

## Architecture

| Stage | What it does | Files |
| --- | --- | --- |
| Text | Normalizes the text (`en`/`fr`/`de`/`es`/`pt`, or `none`), splits it into sentence-aligned chunks of at most 50 tokens, and cuts any chunk longer than 200 tokens. `prepare_text_prompt` then capitalizes the chunk and adds the final full stop. | `normalize.*`, `text.*` |
| Tokenizer | Unigram with Prepend + Metaspace pre-tokenization and byte fallback, the same pipeline as the checkpoint's `tokenizer.json` | `tokenizer.*` |
| Flow LM | A causal transformer (see the table below), primed with the voice's speaker latents (none for a voice-table checkpoint) and then the text tokens. Each 80 ms frame produces one EOS logit and one 32-d latent from a one-evaluation flow-matching MLP head (adaLN res-blocks). The noise is `Normal(0, sqrt(T))` from `StdRng(seed)`. | `flow_lm.cpp`, `rng.*` |
| Mimi decoder | A 1x1 projection, then a depthwise ConvTranspose upsample (x16), then a windowed transformer (250-frame context; with input/output projections when it is narrower than the codec), then SEANet (ratios 6/5/4). Each latent becomes 1920 PCM samples at 24 kHz. | `mimi.cpp` |
| Runtime | Plans the request, primes the voice, steps the flow LM until EOS plus the tail frames (or the frame budget), and streams PCM through a callback | `runtime.*` |

| Checkpoint | Flow LM (d, layers, heads, FF) | Flow head (type, width x depth) | Mimi transformer (d, layers, heads) | SEANet (filters, kernel, input) | Voices |
|---|---|---|---|---|---|
| 40m-* | 512, 9, 8, 2048 | LSD, 512 x 6 | 512, 2, 8 | 64, 7, 512 | prompt |
| 31m-en | 512, 6, 8, 2048 | LSD, 512 x 6 | 512, 2, 8 | 64, 7, 512 | prompt |
| 13.3m-en | 384, 6, 6, 1536 | drifting, 192 x 4 | 128, 12, 2 (512 -> 128 projection) | 32, 3, 128 | prompt |
| 6.8m-en | 256, 6, 4, 1024 | drifting, 192 x 4 | as 13.3m | as 13.3m | prompt |
| 4.5m-en-9voices | 256, 6, 4, 480 (64-d text table) | LSD, 192 x 4 | as 13.3m | as 13.3m | 9-entry table |

The flow head's sampler (`flow_lm.flow_type`, ptts `FlowType`): **LSD** (the default) conditions
the head on the solver step's two times, and the latent is the noise plus the head's output;
**drifting** has no time conditioning and the head's output *is* the latent; **pointwise** has no
time conditioning and adds the output to the noise. The 13.3m config also carries
`flow_lm.flow_decode: "direct"`, which the reference does not read; the converter ignores it, as
it ignores `fuser.trim_prepend` (4.5m).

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
- **Voice-table checkpoints** (`phonon-4.5m-en-9voices`): a checkpoint whose fuser prepends no
  `speaker_wavs` and that sums a `voice_name` lookup-table conditioner takes no voice prompt. Its
  voices are the table's values, the default (`default_value`) first, as in ptts
  `TTSConfig::table_voices`. Each voice becomes one row of `lm.voice_cond` (its summed
  conditioners, the input bias of every step); `lm.input.b` holds the default voice's. A voice is
  named `<locale>_<name>` when the `--voices-dir` catalog lists its voice id, else by the id, and
  `phonon.voice_ids` keeps the table values for lookup. These GGUFs have `phonon.voice_prompt =
  false`, no `voice.N` tensors and no `lm.spk_proj.w`.
- Keys only some checkpoints need are written only when they differ from the default, so older
  conversions stay byte-identical: `phonon.flow_lm.flow_type` (`drifting` or `pointwise`),
  `phonon.mimi.tf_d_model` and `phonon.mimi.decoder_dimension` (with the tensors `mm.tf.in.w` and
  `mm.tf.out.w` for the transformer's projections).

The GGUF stores the hyperparameters under `phonon.*` (`phonon.flow_lm.*`, `phonon.mimi.*`,
`phonon.eos_threshold`, `phonon.languages`, `phonon.voice_names`). It also holds the full
Unigram vocabulary (`phonon.tokenizer.pieces/scores/unk_id/byte_fallback`) and the source
`config.json`.

## Running

For the CLI, the HTTP and gRPC servers and their settings, see
[Phonon serving](../../../docs/tts/configuration.md#phonon). The developer tool `phonon-tts`
(`-DNEMO_SPEECH_BUILD_TOOLS=ON`) writes WAVs and reports per-request timings:

```bash
phonon-tts --model phonon-31m-en.q8_0.gguf --text "Hello from Phonon." -o hello.wav \
    [--voice NAME] [--lang en|fr|de|es|pt|none] [--seed N] [--temperature T] [--cpu] [--json FILE]

# Concurrent requests (in-flight batching on the GPU); --check-solo then re-runs every line alone
# and compares the latents bit for bit (and requires the PCM within 40 dB SNR of the solo run)
phonon-tts --model phonon-31m-en.q8_0.gguf --input lines.txt --voice Easton --concurrency 16 \
    [--max-streams N] [--max-queue N] [--requests N] --check-solo
```

A voice can be given by its full name (`en_us_Easton`) or, when the name is unambiguous, by
its bare name (`Easton`); a voice-table voice also by its voice id or table value. Lookup
ignores case. An unknown voice is an error, and the error lists the voices the model has. The
language code picks the normalizer, and a locale such as `en-US` is reduced to `en`. The default
temperature is 0.3. Temperature 0 adds no noise, so the output does not depend on the seed.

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
- **CUDA flow step.** On CUDA with the patched ggml (`NEMO_SPEECH_GGML_PATCHED`, the default),
  the per-frame step is a ggml graph built from batch-invariant ops (see "Batched step" below),
  one graph per batch bucket, captured into CUDA graphs. Three steps queue ahead of their EOS
  readback, since the previous latent stays on the device. When generation stops early, the
  speculative frames are dropped and the RNG is rewound, so the output is identical to stepping
  one frame at a time. Without the patches the plain ggml step graph runs, one request at a time.
- **CPU codec.** A ggml-cpu patch in `patches/` vectorizes ELU, which had been one `expm1f` per
  element and cost more than all of Mimi's GEMMs (with llama.cpp's row-parallel f32 concat,
  Mimi decoding on the CPU is about 2x faster than before both). The single-channel output conv uses frames as GEMM rows, so it splits over
  time. Mimi weights default to f32 in q8_0 GGUFs, which is the faster GEMM path on CPU and the
  reference precision. On CPU the flow LM gets `hardware_concurrency/4` threads (up to 6) and
  Mimi `hardware_concurrency/2` (up to 12).
- **Folded constants.** The converter folds the summed conditioners into the bias of
  `flow_lm.input_linear` (`num_speakers="1"`, `duration_delta=0`). It also folds the averaged
  time embedding of the single LSD step into `cond_embed` (drifting and pointwise heads have
  none), a low-rank text table's `output_proj` into the text embedding (4.5m: 64 -> 256), and
  Mimi's latent de-normalization into its 1x1 output projection. It concatenates the seven adaLN
  projections of the flow head, which all read `silu(y)`, into one matrix.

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
  copied into the slot from the voice-prefix cache (every voice prefilled once at startup on the
  single-stream staging `FlowLm`, `FlowBackend::buildVoiceCache` in `batch_engine.cpp`), and the
  text of newly admitted streams is prefilled together, straight into their slots
  (`FlowBatch::prefill`, batch-invariant like the step). Each step then runs every active stream
  through
  `FlowBatch`, keeping up to three steps in flight. Every stream draws its own noise, keeps its
  own EOS countdown and frame budget, and rewinds its own RNG when it stops, exactly as a solo
  run does.
- **Voice-table checkpoints.** A stream has no voice prefix (its text starts at KV row 0) and
  its voice is its input bias: the flow state keeps one bias row per slot (`FlowBatch` /
  `FlowLm` `cond_`), written by the slot start from `lm.voice_cond` and gathered by slot in the
  step, so streams of different voices share a step. The voice-prefix cache is skipped.
- **Batched step.** The step is a ggml graph (`flow_lm.cpp`, `GgmlFlowStep`) of CUDA custom ops
  from `kernels/cuda` (they need the patched ggml's custom-op hooks). Its matrix products are
  batch-invariant (`kernels::matmul_bi`, `batch_invariant_matmul.cu`): the tensor-core GEMM form
  for Q8_0 weights (F16 inputs, F32 accumulation, a K split fixed by the weight shape) with the
  LayerNorm/adaLN prologues and bias/activation/gate/residual epilogues inside the product. A stream's arithmetic never involves the other streams, so its latents and EOS logits are
  **bit-identical** to running it alone at any batch size, which `test_phonon_batch` and
  `phonon-tts --check-solo` check. Attention is the slot-cache attention op
  (`kernels::fused_attn_slot`, `phonon_attention.cu`), which reads only the stream's own KV slot.
  The Mimi transformer's windowed ring attention (`kernels::fused_attn_window`) and its streaming
  upsample (`kernels::conv_transpose1d_stream`) are custom ops of `kernels/cuda` too.
- **Codec thread.** One thread (`batching::StreamStage`) decodes many streams per Mimi call. `MimiDecoder` slots gather
  each stream's conv/convtr state and KV ring plane, and scatter them back after the call.
  Streams still waiting for their first audio are decoded first (`PHONON_CODEC_FIRST` frames
  each, default 1), then streams due their second decode (`PHONON_CODEC_RAMP` frames, default 2:
  the second audio must arrive before the first 80 ms finishes playing, and waiting for a full
  batch there was what limited headroom at high stream counts). After that, up to 4 frames per
  stream per call. See [Phonon serving](../../../docs/tts/configuration.md#phonon) for
  sizing `max_streams` and trading time to first audio for concurrency. This audio is not bit-identical to single-stream decoding,
  because ggml picks other GPU kernels for other shapes. Both are about 50 dB from an fp32 CPU
  decode.
- **Delivery.** PCM goes to each request's own thread, which runs its callback, so a slow
  client cannot stall the shared threads. `ttfa_ms` includes the wait for a slot (`queue_ms`).

**Memory at 16 streams:**

| Part | 31m | 40m | 13.3m | 6.8m, 4.5m |
|---|---|---|---|---|
| Flow KV slots | 240 MiB | 360 MiB | 191 MiB | 128 MiB |
| Mimi slot state | 69 MiB | 69 MiB | 33 MiB | 33 MiB |
| Shared Mimi compute buffer | 265 MiB | 265 MiB | 46 MiB | 46 MiB |
| Peak GPU memory (whole process) | 0.93 GiB | 1.05 GiB | not measured | not measured |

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
- **Small checkpoints** (CPU, f32 GGUF, against xn-ptts 18b05be built with `--features hf`, f32
  on the CPU, plus a local debug hook that dumps each frame's latent and EOS logit; seed 42,
  temperature 0.3, default voice, one 18-word English sentence): frame counts identical; latent
  MAE 6e-6 (13.3m), 3e-5 (6.8m), 1.4e-5 (4.5m), first frames within 1e-5; 16-bit PCM SNR 52.7,
  52.0 and 48.5 dB (31m in the same harness: latent MAE 9e-6, 49.4 dB). Other voices (Easton,
  Freya, and the 4.5m table voices Toby and `6MFfc37kq0sBjBjy`) at seed 7, temperature 0.5 also
  give identical frame counts; the 4.5m latents start within 1e-5 and drift to MAE 4e-4 to 8e-4
  over the utterance as sampling amplifies rounding differences (33 to 34 dB). The reference now
  fades in the first 20 ms of every chunk (`plan::FadeIn`), which the port does not do; the SNR
  figures apply that fade to the port's output first.
- For a fixed seed, the flow-LM latents are bit-identical from run to run. With f16 or q8_0
  Mimi weights the PCM is bit-identical too. With f32 Mimi weights on the CPU, the PCM can
  differ at the 1e-7 level between runs: the codec batch partition depends on timing, and
  ggml's f32 GEMM rounds differently for different batch widths.

## Limitations

- No voice cloning from audio. Voices are the precomputed speaker latents embedded at
  conversion time.
- No classifier-free guidance, and only one LSD decode step (`lsd_decode_steps == 1`).
- Conditioners are fixed at conversion time to `num_speakers=1` and `duration_delta=0` (and,
  for a voice-table checkpoint, one `voice_name` value per voice).
- Checkpoints with `prefix_sinks`, a config `voices` list (baked voices with prompts), a
  `voice_name` table together with a voice prompt, `z_dim` / `attn_dim` / `num_kv_heads`, a tanh
  GELU, or a non-summed conditioner fuser are rejected by the converter.
- No 20 ms chunk fade-in (the reference's `plan::FadeIn`).
- CUDA fast paths for the small decoders (13.3m, 6.8m, 4.5m): the fused SEANet last stage
  (`seanet_tail_kernel`, built for 64 stage channels) is skipped and the generic CUDA SEANet
  kernels run instead (at 16 streams the fused stage makes no measurable difference on 31m).
  The batched flow step and the batched prefill support every checkpoint.
- In-flight batching needs a CUDA build with the patched ggml (`NEMO_SPEECH_GGML_PATCHED=ON`,
  the default for the `cuda-*` presets); without it the GPU runs one request at a time.
- The `UnigramTokenizer` ByteFallback decoder replaces only the invalid bytes of a broken UTF-8
  run, where HF replaces the whole run. The published checkpoints cannot reach this case: their
  vocabularies contain all 256 byte pieces, and decoding only re-joins whole sentences.

## Tests

| ctest | What it checks |
| --- | --- |
| `phonon_runtime` | Runs only when `NEMO_SPEECH_TEST_PHONON_GGUF` is set (exit 77 skips it otherwise). End-to-end CPU synthesis: voice lookup, tokenizer ids against HF, planning, and seeded synthesis (repeatable, finite, non-silent, whole frames, and seed-independent at T=0). With a voice-table GGUF (4.5m) it also checks lookup by name, voice id and table value, and that a non-default voice changes the latents |
| `phonon_batch` | Needs the GGUF variable and a CUDA GPU (exit 77 skips it otherwise). End-to-end in-flight batching: 16 batched flow streams (staggered joins, shuffled slots and order, pipelined) bit-identical to solo steps; multi-stream Mimi as accurate as single-stream Mimi against fp32 CPU; 6 concurrent requests on 4 streams (multi-chunk text, mixed voices and seeds) bit-identical to the same requests run one at a time; cancellation, KV-capacity failures that stay isolated, and wait-queue rejection |
| `phonon_cuda_ops` | Patched CUDA ggml builds only (exit 77 without a CUDA device). The `kernels/cuda` ops Phonon relies on against host references: windowed ring attention (`fused_attn_window`), slot-cache attention (`fused_attn_slot`, including solo-vs-batched bit identity) and the batch-invariant `matmul_bi` (GEMV and tensor-core GEMM forms, plain and with each fused prologue/epilogue the step uses, bit-identical at every batch size) |

`http_tts_streaming` (`tests/integration/http_tts_streaming_test.py`, registered when
`NEMO_SPEECH_TEST_PHONON_GGUF` is set in an HTTP build) streams Phonon audio end to end through
`nemo-speech serve`.
