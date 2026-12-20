# Phonon TTS

[Phonon](https://huggingface.co/gradium/phonon-31m-en) is Gradium's small streaming
text-to-speech model family (`gradium/phonon-31m-en`, `gradium/phonon-40m-*`, and the smaller
English `gradium/phonon-13.3m-en`, `gradium/phonon-6.8m-en` and `gradium/phonon-4.5m-en-9voices`;
see [Checkpoints](#checkpoints)). It serves
through the same CLI, HTTP and Riva gRPC paths as MagpieTTS, but a Phonon GGUF is
self-contained: it carries its own audio decoder (Mimi), tokenizer, text normalizer and voices.
It needs no `--tts.codec-model` or `--tts.tokenizer-model-dir`. NeMo text normalization
(`--tts.tn-model-dir`) is optional and off by default; see
[Text normalization](#text-normalization).

| Property | Value |
|---|---|
| Output | 24 kHz mono, 16-bit PCM over the APIs |
| Frame | 80 ms of audio (12.5 frames/s); audio is generated and delivered in whole frames |
| Languages | those the checkpoint declares (`en` for `phonon-31m-en`); the text normalizer covers `en`, `fr`, `de`, `es`, `pt` |
| Voices | the precomputed voices embedded at conversion (38 for `phonon-31m-en`, `13.3m-en` and `6.8m-en` with the full `gradium/phonon-voices` catalog); `phonon-4.5m-en-9voices` has its 9 built-in voices |
| Sampling | temperature 0.3 by default, seeded; for a fixed seed, latents are bit-identical across runs and batch sizes |
| Backends | CUDA (with in-flight batching of concurrent requests), CPU |

Internals, conversion options, parity with the reference runtime and the test suite are covered
in the engine README, [`src/tts/phonon/README.md`](../../src/tts/phonon/README.md).

## Getting a model

There is no `nemo-speech pull` entry for Phonon yet. Convert a Hugging Face checkout, with the
voice catalog:

```bash
git clone https://huggingface.co/gradium/phonon-31m-en
git clone https://huggingface.co/gradium/phonon-voices
python3 convert_model.py phonon-31m-en -o phonon-31m-en.q8_0.gguf \
    --outtype q8_0 --voices-dir phonon-voices
```

`q8_0` is the default and is what the GPU benchmarks use. See
[Model conversion](../model-conversion.md) for the Python environment, and the engine README
for the other `--outtype` options.

### Checkpoints

| Checkpoint | Flow LM | Flow head | Mimi decoder | Voices |
|---|---|---|---|---|
| `phonon-40m-*` | d 512, 9 layers | LSD | 2-layer transformer at 512, SEANet 64 filters, kernel 7 | prompt (catalog) |
| `phonon-31m-en` | d 512, 6 layers | LSD | as 40m | prompt (catalog) |
| `phonon-13.3m-en` | d 384, 6 layers | drifting | 12-layer transformer at 128, SEANet 32 filters, kernel 3 | prompt (catalog) |
| `phonon-6.8m-en` | d 256, 6 layers | drifting | as 13.3m | prompt (catalog) |
| `phonon-4.5m-en-9voices` | d 256, 6 layers | LSD | as 13.3m | 9 built in |

All convert with the same command (`--voices-dir` is optional for `phonon-4.5m-en-9voices`).
`phonon-4.5m-en-9voices` takes no voice prompt: its voices are built into the model (a
`voice_name` table), so the voice catalog only names them. Four match catalog voices
(`en_us_Harper`, `en_us_Russell`, `en_gb_Freya`, `en_gb_Toby`); the others keep their voice id
(`4rdlkbxRv4m3UQTW`, the default, `6MFfc37kq0sBjBjy`, `Bla6SbVMczYnOhfK`, `CF0NgaMwHMMrHZn0`,
`D6COLz20Hw7uh3UK`). A voice is also found by its id or by the table value the reference
runtime uses (`4rdlkbxRv4m3UQTW.ba7a5a45@300`). Every checkpoint runs on the CPU and on CUDA
with in-flight batching; the small decoders use the generic CUDA SEANet kernels rather than the
fused last-stage kernel, and keep the Mimi transformer in ggml even with `PHONON_MIMI_TF_CUDA=1`
(see the engine README).

## Building the servers

The HTTP server (`nemo-speech serve`) and the Riva-compatible gRPC server (`riva_server`) are
optional parts of the build. These commands build them with CUDA for Phonon; for every build
option, platform, and preset, see [Building](../build.md).

### Dependencies and submodules (once)

Ubuntu/Debian:

```bash
sudo apt-get install -y build-essential cmake ninja-build git pkg-config libsentencepiece-dev \
    libgrpc++-dev libprotobuf-dev protobuf-compiler protobuf-compiler-grpc libabsl-dev
git submodule update --init llama.cpp third_party/cpp-httplib proto/riva-common
```

| Needed for | Packages / submodules |
|---|---|
| Everything | `llama.cpp` submodule, a CUDA toolkit, `build-essential cmake ninja-build git pkg-config` |
| HTTP server | `third_party/cpp-httplib` submodule |
| gRPC server | `proto/riva-common` submodule, `libgrpc++-dev libprotobuf-dev protobuf-compiler protobuf-compiler-grpc libabsl-dev` |
| gRPC server (ASR is always built with it) | `libsentencepiece-dev` |

The HTTP-only build needs neither the gRPC packages nor SentencePiece.

### Both servers (HTTP and gRPC)

```bash
cmake --preset cuda-tts -B build/cuda-tts-servers \
    -DNEMO_SPEECH_BUILD_HTTP=ON -DNEMO_SPEECH_BUILD_GRPC=ON -DNEMO_SPEECH_BUILD_ASR=ON \
    -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/cuda-tts-servers --target nemo-speech riva_server -j
```

This produces `build/cuda-tts-servers/bin/nemo-speech` (the HTTP server, `nemo-speech serve`,
and the CLI) and `build/cuda-tts-servers/bin/riva_server` (the gRPC server).

- **ASR is required for gRPC.** Configuring with `NEMO_SPEECH_BUILD_GRPC=ON` fails with
  "NEMO_SPEECH_BUILD_GRPC currently requires both ASR and TTS". ASR in turn needs SentencePiece.
  At run time the server can still serve TTS only (`--asr.enabled false`).
- **GPU architecture.** `native` builds for the GPU in the build machine, which is recommended
  on Hopper and newer. To build for another GPU, name its architecture instead, for example
  `-DCMAKE_CUDA_ARCHITECTURES=90` for H100.

### HTTP server only

```bash
git submodule update --init llama.cpp third_party/cpp-httplib
cmake --preset cuda-tts -B build/cuda-tts-http \
    -DNEMO_SPEECH_BUILD_HTTP=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/cuda-tts-http --target nemo-speech -j
```

### Why not the stock server presets

- `cuda-server` builds the HTTP server but turns gRPC off, and also builds ASR and NMT.
- `cuda-full` builds gRPC but also enables Flashlight decoding, text normalization, and the
  Japanese and Mandarin TTS frontends, which need more submodules and dependencies (Open JTalk,
  cppjieba, the WFST tools). Phonon uses none of them.

## Quick start

The server commands need a build with HTTP and/or gRPC enabled; see
[Building the servers](#building-the-servers).

```bash
# One file
nemo-speech synthesize --model phonon-31m-en.q8_0.gguf --voice Easton \
    "Hello from Phonon." -o hello.wav

# HTTP server (OpenAI-compatible /v1/audio/speech)
nemo-speech serve --tts-model phonon-31m-en.q8_0.gguf \
    --tts.voice-name Easton --tts.max-streams 256 --port 8080

# Riva gRPC server (Synthesize, SynthesizeOnline, GetRivaSynthesisConfig), TTS only
riva_server --tts.model phonon-31m-en.q8_0.gguf --tts.max-streams 256 --asr.enabled false \
    --bind 0.0.0.0:50051
```

Or in a config file (`--config phonon.yaml`, for either server):

```yaml
tts:
  model: /models/phonon-31m-en.q8_0.gguf   # env: NEMO_SPEECH_TTS_MODEL
  voice-name: Easton
  max-streams: 256
```

The model is given by `tts.model` (`--tts.model`, or `--tts-model` for `nemo-speech serve`,
or `--model` for `synthesize` and `bench tts`). The server recognizes a Phonon GGUF by its
contents. `tts.model` and the older MagpieTTS-named `tts.magpie-model` set the same field, so
existing configs keep working.

## Text normalization

Phonon's own normalizer (a port of Gradium's) runs on every request. In English it does little:
it spells out currency symbols and a few abbreviations, and leaves most numbers as digits for
the model to read (`7`, `1945`, `3:30 pm`, `15%`, `1st`, `12/31/2023`). The model reads plain
numbers, years, ordinals and times well, but not dates, fractions or decimal percentages
(`12/31/2023` → "twelve thirty one twenty twenty three", `1/2 cup` → "one hundred cup").

`tts.phonon-normalizer` selects the normalizer for Phonon models:

| Value | Effect |
|---|---|
| `phonon` (default) | Phonon's own normalizer only. A configured `tts.tn-model-dir` is not used for Phonon (startup says so). |
| `nemo` | NeMo's Sparrowhawk text normalization runs first, as for MagpieTTS, then Phonon's normalizer, which only tidies the spoken form. Needs `tts.tn-model-dir` and a `-DNEMO_SPEECH_WITH_NORM=ON` build; startup fails without them. |

```bash
nemo-speech serve --tts-model phonon-31m-en.q8_0.gguf \
    --tts.tn-model-dir models/tn_configs --tts.phonon-normalizer nemo
nemo-speech synthesize --model phonon-31m-en.q8_0.gguf --tn-model-dir models/tn_configs \
    --tts.phonon-normalizer nemo "I paid \$12.50 on 12/31/2023." -o tn.wav
```

The environment variable is `NEMO_SPEECH_TTS_PHONON_NORMALIZER`. The `language` of the request
picks the grammar (`en-US` → `en/`); see [TTS text normalization](configuration.md#text-normalization)
for the grammar layout. The setting applies to every language the server handles, so check the
language you serve: NeMo TN helps English and hurts German (below).

Measured with an ASR round trip (61 English sentences across 16 classes such as money, dates,
times, measures, fractions, phone numbers and abbreviations; 3 seeds each; `phonon-31m-en`
q8_0, Nemotron 3.5 streaming ASR, WER against hand-written spoken forms):

| Text given to Phonon | WER | Clips transcribed exactly |
|---|---|---|
| Phonon's normalizer only (default) | 5.2% | 144 / 183 |
| NeMo TN, then Phonon's normalizer | 3.6% | 152 / 183 |
| Hand-written spoken form (floor) | 3.4% | 160 / 183 |

TN fixes dates, fractions, decimal percentages, `£` amounts (Phonon's normalizer says "pounds
and 99 cents") and abbreviations such as `St.` (read "saints"). It is worse on number ranges
(`9-5` loses the "to") and on some telephone numbers (`911` becomes "nine hundred and eleven"),
which the model reads correctly from digits. Neither handles uncommon abbreviations (`Prof.`,
`MB`) or all-caps names such as `NVIDIA`. TN costs about 4.5 ms per sentence on one CPU core,
plus about 2 s to load the grammars at startup.

German is the opposite case. The same round trip with `phonon-40m-de` (43 sentences, 3 seeds,
German ASR, character error rate with spaces ignored, since compounds split inconsistently):

| Text given to Phonon | CER | Clips transcribed exactly |
|---|---|---|
| Phonon's normalizer only (default) | 7.7% | 69 / 129 |
| NeMo TN, then Phonon's normalizer | 21.8% | 60 / 129 |
| Hand-written spoken form (floor) | 6.1% | 91 / 129 |

The German model reads digits, dates, ordinals and times well by itself, while the German TN
grammar (release `tn_configs`) reads `.` thousands separators as "punkt" (`45.000` → "vier
fünf punkt null null null"), spells dates digit by digit and turns years into ordinals.

## APIs

### HTTP: `POST /v1/audio/speech`

| Field | Phonon behaviour |
|---|---|
| `input` | Text to speak (required). Long text is split into sentence-aligned chunks and spoken as one stream. |
| `voice` | A voice name: full (`en_us_Easton`) or bare (`Easton`), case-insensitive. Empty, `default`, or an OpenAI built-in name (`alloy`, `echo`, `nova`, ...) uses `tts.voice-name`, then the model's default voice. Any other unknown name is an error that lists the available voices. |
| `language` | Selects Phonon's normalizer for the language (`en-US` → `en`), and with `tts.phonon-normalizer=nemo` also the NeMo TN grammar for the locale. |
| `response_format` | `wav` (default) or `pcm` (s16le). |
| `sample_rate` | Optional, 8000–24000 Hz; downsampled from 24 kHz. |
| `speed` | Only `1.0`. |
| `stream_format` | `audio` (chunked audio body) or `sse` (`speech.audio.delta` events) streams the audio as it is generated, as OpenAI's API does. Omitted, the complete clip is returned at once. See [Streaming](../api.md#streaming). |

**Streaming over HTTP.** Each message of the stream is one codec decode (the same chunk sizes as
`SynthesizeOnline`, below). Measured on an H100 with `clients/tts/http_tts_client.py` (pcm,
`stream_format=audio`, 31m q8_0):

| Concurrent requests | Time to first audio p95 / p99, streamed | Whole clip (no `stream_format`) | ICL p95 / p99 | Throughput (RTFx) |
|---|---|---|---|---|
| 32 | 9.3 / 10.5 ms | 103 / 108 ms | 5.7 / 6.3 ms | 2155 (whole clip: 2127) |
| 256 | 42 / 45 ms | 341 / 359 ms | 16.5 / 26.4 ms | 5650 (5674) |
| 512 | 93 / 96 ms | 674 / 736 ms | 31.0 / 33.1 ms | 5850 (5952) |

Streaming costs no throughput, and `sse` performs the same as `audio` as long as the client can
decode the events fast enough (one Python process cannot for dozens of streams).
`GET /v1/models`, `/health`, `/ready` and `/version` work as for every model; see
[Server](../server.md).

### Riva gRPC (`nvidia.riva.tts.RivaSpeechSynthesis`)

- `Synthesize` returns the whole clip; `SynthesizeOnline` streams it.
- `GetRivaSynthesisConfig` lists the languages and the voices as `<model>.<voice>`.
- Requests use `text`, `language_code`, `voice_name` and `sample_rate_hz`. `encoding` must be
  `LINEAR_PCM` (or unset). `zero_shot_data` and `custom_dictionary` are rejected.
- `custom_configuration`: Phonon honours `seed` and `temperature` (temperature 0 adds no
  noise, so the output no longer depends on the seed). `speaker` selects a voice by index. The
  MagpieTTS-only keys (`steps`, `top_k`, `cfg_scale`) are accepted and ignored.

**Streaming chunk sizes** (`SynthesizeOnline`, one message per codec decode):

| Message | Audio | Setting |
|---|---|---|
| First | 80 ms (1 frame) | `PHONON_CODEC_FIRST` |
| Second | 160 ms (2 frames) | `PHONON_CODEC_RAMP` |
| Each later one | 320 ms (4 frames) on GPU, 160 ms on CPU | codec batch size |
| Last of a text chunk | the remaining 80–240 ms | |

A client should start playback when the first message arrives; with the defaults every later
message arrives before the audio before it has finished playing, up to the stream counts in the
next section.

### Not supported

- Word or phoneme timestamps. The model consumes a text chunk at once and does not produce an
  alignment. Sentence (text-chunk) boundaries are exact multiples of 80 ms; for word timings,
  force-align the output with an ASR model (the ASR server returns word time offsets).
- Speed control, SSML, custom pronunciation dictionaries, voice cloning from audio.
- New voices for `phonon-4.5m-en-9voices`: its voices are built into the model.

## Concurrency and capacity (GPU)

On a CUDA GPU, concurrent requests share every model step and every audio decode (in-flight
batching). Each request keeps its own seed and sampling, so its audio does not depend on what
else is running.

| Key | Default | Effect |
|---|---|---|
| `tts.max-streams` | 16 | Requests generated concurrently (up to 2048). `1` runs one request at a time; the CPU backend always does. |
| `tts.max-queue` | 0 (no limit) | Requests that may wait for a free stream; later ones fail. |
| `tts.phonon-normalizer` | `phonon` | `phonon` or `nemo`; see [Text normalization](#text-normalization). |

`nemo-speech serve` raises its HTTP worker count to at least `max-streams + 2` for Phonon on
CUDA, so every stream can be fed. An explicit `--threads` is kept as given; when it is below
`max-streams`, the server prints a warning, since the HTTP workers then limit how many streams
run at once.

**GPU memory** is about 23 MiB per stream plus about 1.1 GiB (31m, q8_0, H100): 1.8 GiB at 32
streams, 12.7 GiB at 512, 25 GiB at 1024.

**Mixed voices.** Every voice's prefix (its 125 speaker frames through the flow LM) is computed
once at startup and kept on the GPU, about 1.5 MiB per voice (55.7 MiB for the 38 voices of
`phonon-31m-en`). A new stream starts from its voice's cached prefix, so requests that switch
between voices perform the same as requests that all use one voice. Without the cache
(`PHONON_VOICE_CACHE=0`), only the last-used voice is kept and every switch re-computes the
prefix while all streams wait: on an H100, switching among 8 voices cost 23–35% of throughput,
raised TTFA p95 1.6–2.7×, and made headroom negative at 512 streams.

### Choosing `max-streams` (H100 80GB, 31m q8_0)

Aggregate throughput saturates at about 6,100× real time from roughly 384 streams. Beyond
that, the limit is not throughput but *headroom*: whether each stream's next audio arrives
before the previous audio finishes playing. The tightest moment is a stream's start. Measured
with every stream starting at the same instant (the worst case), all repetitions with at least
10 ms headroom:

| Setting | Max streams | TTFA p95 / p99 | Throughput per stream |
|---|---|---|---|
| defaults | 512 | 64 / 68 ms | 12× real time |
| `PHONON_CODEC_RAMP=1` | 640 | ~78 ms (p95) | 9.6× |
| `PHONON_CODEC_FIRST=2` | ~832–896 | ~122–130 ms | ~7× |
| `PHONON_CODEC_FIRST=3` | 1152 | 198 / 209 ms | 5.3× |

`PHONON_CODEC_FIRST=N` puts N frames into the first audio chunk. Each extra frame raises time
to first audio by about one generation step (5–30 ms, growing with load) and gives the client
80 ms more buffered audio. Above about 1150 streams no setting keeps the startup on time with
simultaneous starts; a client-side playout buffer still works (for example about 0.8 s at 2048
streams). Arrivals spread over time are much easier than simultaneous starts.

## Performance

H100 80GB HBM3, 31m q8_0, defaults (plus `PHONON_CODEC_RESIDUE=pad`, recommended below), 100
English sentences, Easton voice, 3 repetitions (medians):

| Streams | Aggregate RTFx | TTFA p95 / p99 (ms) | ICL p95 / p99 (ms) | Headroom (ms) | Peak GPU memory |
|---|---|---|---|---|---|
| 32 | 2155 | 5.9 / 6.3 | 5.4 / 6.1 | 75 | 1.8 GiB |
| 64 | 3045 | 9.4 / 9.9 | 7.2 / 8.3 | 73 | 2.5 GiB |
| 128 | 4729 | 15.1 / 16.7 | 10.1 / 13.5 | 66 | 3.9 GiB |
| 256 | 5934 | 30.2 / 32.8 | 16.2 / 25.1 | 52 | 6.8 GiB |
| 384 | 6052 | 43.3 / 49.1 | 23.5 / 37.3 | 41 | 9.8 GiB |
| 512 | 6151 | 63.5 / 67.5 | 31.2 / 40.4 | 22 | 12.7 GiB |

ICL is the gap between consecutive audio messages; headroom is the worst margin by which any
stream's audio arrived ahead of playback. Quality is the same at every stream count: WER 0.42%
(Whisper large-v3), UTMOS 4.42, DNSMOS OVRL 3.38, NISQA 5.02. One stream on the CPU (AMD EPYC
7413) runs at 45× real time with TTFA p95 12.5 ms.

The smaller checkpoints are not much faster on the GPU at low stream counts, where per-frame
kernel launches rather than arithmetic set the pace (H100, q8_0, 10 English sentences, single
runs): at 1 stream 31m 155×, 13.3m 163×, 6.8m 188×, 4.5m 175× real time; at 16 streams 31m
1351×, 13.3m 1328×, 6.8m 1564×, 4.5m 1444×. On the CPU (one stream, 48-core host) they run at
56× (13.3m), 58× (6.8m) and 60× (4.5m) against 41× for 31m. Earlier RTX A4500 and CPU comparisons with
the reference runtime are in [BENCHMARK.md](../../BENCHMARK.md#speech-synthesis-phonon).

## Runtime settings

These are environment variables read at startup; none is needed for normal use.

**Recommended for serving** (the benchmarks above use it; it is not yet the default):

| Variable | Default | Effect |
|---|---|---|
| `PHONON_CODEC_RESIDUE=pad` | `off` | Decodes the last frames of a text chunk together with the current batch (padded) instead of in a separate small decode. |

The codec always hands each request its audio under the request's own lock (what
`PHONON_SCHED_SPLIT_LOCK=1` used to enable).

**Latency and capacity:**

| Variable | Default | Effect |
|---|---|---|
| `PHONON_CODEC_FIRST=N` | 1 | Frames in a stream's first audio chunk (1–4); see [Choosing `max-streams`](#choosing-max-streams-h100-80gb-31m-q8_0). |
| `PHONON_CODEC_RAMP=N` | 2 | Frames in a stream's second chunk; `0` waits for a full batch (4 on GPU). `1` admits about 25% more streams at slightly higher ICL p99. |
| `PHONON_VOICE_CACHE=0` | on | Disable the per-voice prefix cache (see [Mixed voices](#concurrency-and-capacity-gpu)). Only the last-used voice's prefix is kept, and a voice switch re-computes it on the batching scheduler's thread. The cache needs the batched prefill (the GPU default); the audio is identical either way. |

**Engine paths** (for comparisons and troubleshooting):

| Variable | Default | Effect |
|---|---|---|
| `PHONON_FLOW_GGML=0` | ggml step | Use the fused CUDA flow step instead of the ggml step graph. The ggml step is 35–40% faster at 128+ streams. |
| `PHONON_MIMI_TF_CUDA=1` | ggml | Run the Mimi transformer in CUDA instead of as a ggml graph. |
| `PHONON_MIMI_FAST=0` | on | Run the whole Mimi decoder as a ggml graph instead of the CUDA SEANet decoder. |
| `PHONON_STEP_TC=0` | on | Use the GEMV form instead of the tensor-core form for the ggml step's matrix products. Changes the audio slightly (both are deterministic). |
| `PHONON_SEANET_FUSE=0\|1\|2` | 1 | SEANet's last stage: `0` separate kernels, `1` one fused kernel, `2` also folds the up-convolution in (slower on H100). All three give identical audio. |
| `PHONON_FUSED_PREFILL=0` | on | Prefill each request's text alone instead of batching the prefills of newly admitted requests. This also turns off the voice-prefix cache. |

**Diagnostics:**

| Variable | Effect |
|---|---|
| `PHONON_SEANET_CHECK=1` | Runs the fused and unfused SEANet kernels on every decode and reports the first difference (slow). |
| `RIVA_TTS_TIMING=FILE` | `riva_server` only: writes one CSV row per `SynthesizeOnline` request, keyed by the request's `id` (CSV-quoted when it contains a comma, quote or line break), with steady-clock microseconds for when the request was read, when its first audio chunk was ready, and when its first and last `Write` returned. On Linux these are `CLOCK_MONOTONIC` times, directly comparable with a client's monotonic clock on the same host, so client and server timings can be joined to split time to first audio into gRPC dispatch, synthesis and delivery. |

Lower-level evaluation switches (`PHONON_PF_*`, `PHONON_KV_COPY_KERNEL`, `PHONON_GGML_STEP`,
`PHONON_MIMI_*`) are documented at their definitions in `src/tts/phonon/`. The patched ggml
CUDA backend's own variables are listed in [Diagnostics](../development/diagnostics.md).

## Troubleshooting

- **`unknown voice_name`**: the error lists the voices the GGUF contains; voices are fixed at
  conversion (`--voices-dir`).
- **Requests fail under load**: `tts.max-queue` is set and full, or KV capacity was exceeded by
  very long text chunks. Raise `max-queue`, or `max-streams` if GPU memory allows.
- **Audio gaps at high stream counts**: measure headroom with `phonon-tts --concurrency N
  --max-streams N --input lines.txt --json out.json` (`min_slack_ms`), then lower `max-streams`
  or raise `PHONON_CODEC_FIRST`.
- **Different audio between GPU and CPU**: expected. The GPU step uses F16 tensor-core math;
  both are deterministic and score the same on quality metrics.
