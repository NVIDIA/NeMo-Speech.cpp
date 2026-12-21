# TTS configuration

Configuration for MagpieTTS + NanoCodec and for Phonon. `nemo-speech serve` hosts HTTP; the
separate `riva_server` hosts Riva-compatible gRPC. Phonon models need only the GGUF; see
[Phonon](#phonon).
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
tokenization (for Phonon models only with `--tts.phonon-normalizer nemo`) (written form to spoken form, for example `I have 2 apples` to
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

TTS auto-enables when `tts.model` (or `tts.magpie-model`), `tts.codec-model`, and
`tts.tokenizer-model-dir` are all set, or when `tts.model` is a Phonon GGUF; force with
`tts.enabled`.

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

Phonon models use their own normalizer by default and ignore the grammar. With
`tts.phonon-normalizer: nemo`, TN runs on the request text before Phonon's own normalizer, which
then only tidies the spoken form; see [Phonon text normalization](models.md#phonon-text-normalization).

## Phonon

A Phonon GGUF is all a Phonon server needs; the server recognizes it by its contents. Set it
with `tts.model` (`--tts-model` for `nemo-speech serve`, `--model` for `synthesize`):

```bash
nemo-speech synthesize --model phonon-31m-en.q8_0.gguf --voice Easton \
    "Hello from Phonon." -o hello.wav
nemo-speech serve --tts-model phonon-31m-en.q8_0.gguf --tts.voice-name Easton \
    --tts.max-streams 256 --port 8080
riva_server --tts.model phonon-31m-en.q8_0.gguf --tts.max-streams 256 --asr.enabled false \
    --bind 0.0.0.0:50051
```

```yaml
tts:
  model: /models/phonon-31m-en.q8_0.gguf
  voice-name: Easton
  max-streams: 256
```

The servers are optional parts of the build; see [Building](../build.md). A `riva_server`
build needs ASR enabled too, but can serve TTS only (`--asr.enabled false`).

On a CUDA GPU, up to `tts.max-streams` requests are generated together (in-flight batching);
the CPU runs one at a time. For Phonon on CUDA, `nemo-speech serve` raises its HTTP worker
count to at least `max-streams + 2`; an explicit `--threads` below `max-streams` is kept, with
a warning, and then limits how many streams run.

**Streaming.** `SynthesizeOnline`, and HTTP with `stream_format`, send one message per audio
decode: the first holds 1 frame (80 ms), the second 2, later ones 4 on GPU (2 on CPU). A client
should start playback at the first message. If audio gaps appear at high stream counts, lower
`tts.max-streams` or raise `PHONON_CODEC_FIRST`, which trades time to first audio for headroom.

| Variable | Default | Effect |
|---|---|---|
| `PHONON_CODEC_FIRST=N` | 1 | Frames in a stream's first audio message (1–4). |
| `PHONON_CODEC_RAMP=N` | 2 | Frames in the second message; `0` waits for a full batch. |
| `PHONON_CODEC_RESIDUE=off` | `pad` | Decode a text chunk's last frames in a separate later decode instead of with the current batch. |

**Errors.** `sequence exceeds the KV capacity`: one text chunk is too long for a stream; shorten
or split the text. Requests rejected under load: `tts.max-queue` is full.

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
| `tts.model` | - | - | TTS model GGUF: a MagpieTTS token generator, or a self-contained [Phonon](models.md#phonon) model (required) |
| `tts.magpie-model` | - | - | Same as `tts.model` (the original MagpieTTS name; still accepted) |
| `tts.codec-model` | - | - | NanoCodec decoder GGUF (required for MagpieTTS; not used by Phonon) |
| `tts.tokenizer-model-dir` | - | - | extracted Magpie `.nemo` dir (required for MagpieTTS; not used by Phonon) |
| `tts.tokenizer.sentence-limit.<lang>` | - | per language (`en` 45 ... `ja` 40) | sentence-chunking threshold in words (characters for `zh`/`ja`); subkeys `en`, `es`, `fr`, `vi`, `it`, `de`, `zh`, `hi`, `ja`, `ar`, `ko`, `pt` |
| `tts.tn-model-dir` | - | - | enables Sparrowhawk TN with this grammar dir; requires `NEMO_SPEECH_WITH_NORM=ON` (for Phonon, also `tts.phonon-normalizer=nemo`) |
| `tts.phonon-normalizer` | - | `phonon` | Phonon text normalization: `phonon` (its own) or `nemo` (Sparrowhawk TN from `tts.tn-model-dir` first); see [Phonon text normalization](models.md#phonon-text-normalization) |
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
| `tts.max-streams` | - | `16` | Phonon on CUDA: concurrent requests batched together (up to 2048); `1` runs one at a time |
| `tts.max-queue` | - | `0` | Phonon on CUDA: requests that may wait for a free stream; later ones fail. `0` = no limit |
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
