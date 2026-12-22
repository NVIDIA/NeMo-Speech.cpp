# TTS configuration

Configuration for MagpieTTS + NanoCodec. `nemo-speech serve` hosts HTTP; the
separate `riva_server` hosts Riva-compatible gRPC.
Either process can load ASR, TTS, and NMT together. For how keys are set (YAML,
environment, and CLI precedence), see
[Server configuration](../server.md#engine-and-listener-configuration). To
download the models and extract the tokenizer, see [TTS models](models.md).

## Serving

```bash
nemo-speech serve --config config/tts.example.yaml
```

or with flags for HTTP:

```bash
nemo-speech serve \
    --tts.magpie-model models/magpie-tts/magpie.gguf \
    --tts.codec-model models/nano-codec/nemo_nano_codec_22khz_1.89kbps_21.5fps.decoder.f16.gguf \
    --tts.tokenizer-model-dir models/magpie-tts/extracted \
    --host 127.0.0.1 --port 8080 \
    --tts.language-code en-US --tts.voice-name John
```

For Riva-compatible gRPC, use the same engine options with `riva_server` and
`--bind 0.0.0.0:50051`.

By default the TTS engine synthesizes one request at a time, and concurrent
requests wait for each other. Add `--tts.max-batch-size N` to decode up to `N`
concurrent requests together (in-flight batching; see
[TTS in-flight batching](../development/tts-batching.md)). Batch sizes above
1 require `NEMO_SPEECH_GGML_PATCHED=ON` and the decoder KV cache. Use 1 on
unpatched builds.

`--tts.tokenizer-model-dir` is the extracted MagpieTTS `.nemo` directory - see
[TTS models](models.md) for how to obtain it.

`--tts.tn-model-dir` optionally enables Sparrowhawk text normalization before
tokenization (written form to spoken form, for example `I have 2 apples` to
`I have two apples`). It requires a `-DNEMO_SPEECH_WITH_NORM=ON` build and a TN
grammar directory containing `tokenize_and_classify.far` and `verbalize.far`.
For multiple languages, pass a parent containing language-named children such
as `en/`, `fr/`, and `vi/`, each with those two FARs; `post_process.far` is used
when present. The older split layout (`classify/tokenize_and_classify.far`,
`verbalize/verbalize.far`) remains supported.

The optional `riva_server` supports `RivaSpeechSynthesis.Synthesize`,
`SynthesizeOnline`, and `GetRivaSynthesisConfig`. It takes plain text in
`SynthesizeSpeechRequest.text` and returns `LINEAR_PCM` s16le at the NanoCodec
sample rate. The loaded Magpie tokenizer/model determines the supported
languages. Both v2602 and v2607 support `en`, `es`, `de`, `fr`, `it`, `vi`,
`zh`, `hi`, and `ja`. Arabic (`ar-AE`, `ar-SA`, and `ar-MSA`), Korean (`ko`),
and Brazilian Portuguese (`pt-BR`) require a matching v2607 tokenizer and
model; v2602 does not support or advertise those codes. Japanese and Mandarin
also require the respective `NEMO_SPEECH_TTS_WITH_JA` and
`NEMO_SPEECH_TTS_WITH_ZH` build options, both of which default to `OFF`. Native
tokenizers are cached by language. Mandarin uses bundled Jieba and
pypinyin-compatible data together with the model's pinyin-to-phoneme
dictionary. Set `MAGPIE_MANDARIN_G2P_DIR` only to override the bundled Mandarin
data directory.

`GetRivaSynthesisConfig` advertises the TTS languages supported by the loaded
Magpie tokenizer/model in `language_code` and exposes the per-language dotted
voice names in `voices_by_language`. The legacy `voice_name`, `subvoices`, and
`voices` parameters remain available for clients that assemble voice names
themselves.

TTS auto-enables when `tts.magpie-model`, `tts.codec-model`, and
`tts.tokenizer-model-dir` are all set; force with `tts.enabled`.

## Voices

Voice names are case-insensitive. The runtime accepts a local speaker name, a
zero-based speaker index, or a model-qualified name such as
`magpietts.John`. `tts.voice-name` selects the default; otherwise
`tts.speaker` is used.

The HTTP model inventory lists the available local names. On
`/v1/audio/speech`, `default` and supported OpenAI voice aliases such as
`alloy` select that configured local default; they are not additional voices. See the
[HTTP API reference](../api.md#post-v1audiospeech).

## Text normalization

Install the shared Sparrowhawk/OpenFST normalizer and enable it in the build:

```bash
scripts/build_itn_deps.sh
scripts/configure.sh cpu-tts -DNEMO_SPEECH_WITH_NORM=ON
cmake --build --preset cpu-tts
```

Pass the grammar directory to the CLI or server:

```bash
nemo-speech synthesize "I have 2 apples." \
    --magpie-model models/magpie-tts/magpie.gguf \
    --codec-model models/nano-codec/nemo_nano_codec_22khz_1.89kbps_21.5fps.decoder.f16.gguf \
    --tokenizer-dir models/magpie-tts/extracted \
    --tn-model-dir models/tn_configs \
    --output normalized.wav
```

The equivalent YAML setting is:

```yaml
tts:
  magpie-model: /models/magpie-tts/magpie.gguf
  codec-model: /models/nano-codec/nemo_nano_codec_22khz_1.89kbps_21.5fps.decoder.f16.gguf
  tokenizer-model-dir: /models/magpie-tts/extracted
  tn-model-dir: /models/tn_configs
  language-code: en-US
```

The grammar directory may be a single-language Sparrowhawk TN directory or a
multilingual root such as `models/tn_configs`, with immediate language-named
children (`en/`, `fr/`, `vi/`, and so on). Each language directory must contain
`tokenize_and_classify.far` and `verbalize.far`; `post_process.far` is optional.

If a TN model directory is set in a build without
`NEMO_SPEECH_WITH_NORM=ON`, startup logs a warning and text passes through
unchanged.

## Local synthesis

Use the unified CLI for synthesis without a server:

```bash
nemo-speech synthesize "Hello from Magpie." \
    --magpie-model models/magpie-tts/magpie.gguf \
    --codec-model models/nano-codec/nemo_nano_codec_22khz_1.89kbps_21.5fps.decoder.f16.gguf \
    --tokenizer-dir models/magpie-tts/extracted \
    --speaker 0 --output magpie.wav
```

See the [CLI guide](../cli.md#synthesize-speech) for the common workflow. The
optional `synthesize_text` example additionally exposes the stable C ABI and
pre-tokenized input path when built with `NEMO_SPEECH_BUILD_EXAMPLES=ON`.

## Key reference

All keys nest under `tts.`. Defaults shown; CLI alias listed where one exists.

### Models and identity

| key | CLI alias | default | meaning |
|---|---|---|---|
| `tts.enabled` | - | `auto` | `true` / `false` / `auto` |
| `tts.magpie-model` | - | - | MagpieTTS GGUF token generator (required) |
| `tts.codec-model` | - | - | NanoCodec decoder GGUF (required) |
| `tts.tokenizer-model-dir` | - | - | extracted Magpie `.nemo` dir (required) |
| `tts.tokenizer.sentence-limit.<lang>` | - | per language (`en` 45 ... `ja` 40) | sentence-chunking threshold in words (characters for `zh`/`ja`); subkeys `en`, `es`, `fr`, `vi`, `it`, `de`, `zh`, `hi`, `ja`, `ar`, `ko`, `pt` |
| `tts.tn-model-dir` | - | - | enables Sparrowhawk TN with this grammar dir; requires `NEMO_SPEECH_WITH_NORM=ON` |
| `tts.language-code` | - | `en-US` | default text language code |
| `tts.voice-name` | - | - | default voice name or speaker index |
| `tts.speaker` | - | `0` | default baked speaker index |

### Sampling and decoding

| key | CLI alias | default | meaning |
|---|---|---|---|
| `tts.seed` | - | `-1` | RNG seed; `-1` = current time |
| `tts.steps` | - | `-1` | max decoder frames; `-1` = model default |
| `tts.top-k` | - | `-1` | top-k sampling; `-1` = model default |
| `tts.temperature` | - | model default | sampling temperature |
| `tts.cfg-scale` | - | model default | classifier-free guidance scale |
| `tts.use-cfg` / `tts.no-cfg` | - | on | enable / disable CFG |
| `tts.use-local-transformer` / `tts.no-local-transformer` | - | on | local transformer |
| `tts.use-kv-cache` / `tts.no-kv-cache` | - | on | decoder KV cache. Required when in-flight batching is enabled. |

### Codec streaming

| key | CLI alias | default | meaning |
|---|---|---|---|
| `tts.chunk-frames` | - | `4` | codec frames per streamed audio chunk |
| `tts.codec-queue-depth` | - | `4` | codec worker queue depth |
| `tts.codec-history-frames` | - | `-1` | rolling codec history frames |
| `tts.codec-future-frames` | - | `1` | rolling codec future frames |
| `tts.window-ms` | - | `0` | overlap-add window (ms) |
| `tts.flush-partial-chunk` | - | `true` | emit a final partial codec chunk |
| `tts.use-stateful-codec` / `tts.no-stateful-codec` | - | on | fast layer-state codec |
| `tts.codec-cpu` | - | `false` | force NanoCodec decoder onto CPU |

### Execution

| key | CLI alias | default | meaning |
|---|---|---|---|
| `tts.threads` | `--threads` | `8` | CPU threads for Magpie + codec, capped at the detected hardware thread count. `0` uses all detected hardware threads, with a minimum of one thread. Use the dotted key with HTTP, where `--threads` controls request workers. |
| `tts.max-batch-size` | - | `1` | concurrent requests that share batched decoder steps. Values above 1 require patched ggml and the decoder KV cache. Use 1 on unpatched builds (see [TTS in-flight batching](../development/tts-batching.md)) |
| `tts.codec-lanes` | - | `0` | in-flight batching: NanoCodec streams that requests' audio decodes on, round robin (requests on one lane decode in turn). `0` = auto: one per slot, 4 to 64 |
| `tts.codec-fence` / `tts.no-codec-fence` | - | on | in-flight batching on CUDA: before each decode step's GPU work, wait for codec chunks already queued, so they run as one burst first instead of queueing behind the decoder. Audio is unchanged |
| `tts.batch-kv-f16` / `tts.no-batch-kv-f16` | - | on | in-flight batching on the fused Q8_0 CUDA kernels: keep the decoder's self-attention K/V in F16, halving the attention reads (4-9% higher throughput on GB10). Batched audio then differs slightly from the serial runtime's (`tts.max-batch-size 1`) and from F32 arenas; on the MiniMax English set WER, UTMOS, DNSMOS and NISQA were unchanged. No effect off the fused kernels (F16 models, CPU) |
| `tts.first-chunk-frames` | - | `2` | codec frames of a request's first audio chunk (stateful codec); `0` = `tts.chunk-frames`. A short first chunk reaches the codec one or more decoder steps sooner: on GB10 median time to first audio fell 12-35% (batch 1-64). Later chunks use `tts.chunk-frames`; the audio differs from equal chunks only by codec rounding (about 59 dB SNR; WER, UTMOS, DNSMOS and NISQA unchanged) |
| `tts.batched-prefill` | - | on | in-flight batching on CUDA (CFG): requests admitted in the same iteration prefill in one batched pass (text encoder, cross K/V and baked-context prefill in one graph, then one first-frame sampling launch); the requests leave their text encoder to that pass. With a backlog of 8 or more waiting requests, 8 prefill per iteration (else `tts.batch-prefills-per-iter`). `tts.no-batched-prefill` prefills one request at a time |
| `tts.codec-priority-first-chunk` | - | off | in-flight batching: decode each request's first chunk on a dedicated highest-priority codec stream. Lowers median time to first audio about 15% at batch 16 on its own, but adds nothing on top of a short first chunk |
| `tts.codec-batch` | - | auto | in-flight batching on CUDA: decode the requests' audio chunks in batched NanoCodec calls (up to 8 chunks per call, `NEMO_SPEECH_TTS_CODEC_BATCH_MAX`) instead of one call per chunk. The convolutions then pack several short streams into each tile (bit-identical audio). On GB10 (Q8_0) +3% RTFx at 16 concurrent requests and +11% at 32-64, with lower inter-chunk and p99 first-audio latency; 8% slower at 4 |
| `tts.codec-batch-min-slots` | - | `16` | use batched codec calls automatically from this `tts.max-batch-size` up; `0` = only with `tts.codec-batch` |
| `tts.async-prefill` | - | off | in-flight batching on CUDA: prefill new requests (baked-context prefill and slot seeding) on a worker thread with its own CUDA stream while the others decode. Decode steps no longer stall for prefill (higher p99 inter-chunk headroom), but each prefill takes longer, so time to first audio rises (about 2x at p99 on GB10 at batch 8-16). Audio is unchanged |
| `tts.batch-prefills-per-iter` | - | `2` | in-flight batching: request prefills the scheduler runs between two decode steps |
| `tts.batch-decode-steps-per-prefill` | - | `1` | in-flight batching: decode steps that may run back to back while requests wait for prefill |
| `tts.codec-threads` | - | `0` | codec CPU threads; `0` = use `threads` |
| `tts.lt-backend` | - | `auto` | local-transformer backend: `auto`/`cpu`/`cuda` |
| `tts.lt-fp32` | `--tts.local-transformer-fp32` | `false` | run the local transformer in FP32 |
| `tts.sampling-backend` | - | `auto` | `auto` follows the local transformer's backend in serial and batching modes. `cpu` forces CPU sampling. A CPU local transformer always uses CPU sampling, even with `cuda`; a `cuda` request then prints a notice. |
| `tts.uma-mode` | - | `auto` | CUDA managed memory: `auto`/`off`/`on` |
| `tts.longform` | - | `auto` | sentence-chunk longform mode: `auto`/`off`/`on` |

### Diagnostics and warmup

| key | CLI alias | default | meaning |
|---|---|---|---|
| `tts.benchmark` | `--benchmark` | `false` | emit per-request metrics from `riva_server` |
| `tts.verbose` | `--verbose` | `false` | detailed Magpie/NanoCodec logs; use global `--verbose` with `nemo-speech` |
| `tts.warmup-enabled` / `tts.no-warmup` | - | on | startup tokenizer/runtime warmup |
| `tts.warmup-text` | - | (built-in) | text used for startup warmup |
| `tts.warmup-steps` | - | `8` | decoder frames used for startup warmup |
