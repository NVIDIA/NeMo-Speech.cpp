# ASR models

The runtime loads one **GGUF** per ASR model. Ready-to-run Q8 GGUFs are
published alongside the original checkpoints on Hugging Face and indexed by
the CLI:

```bash
nemo-speech model list
nemo-speech pull nemotron-3.5
```

`nemotron-3.5` is the default when `--model` is omitted. A short name, full
repository ID, or existing local GGUF path can be passed to `--model`.

## Nemotron 3.5 (0.6B, multilingual, prompt-conditioned RNNT)

A cache-aware FastConformer-RNNT with **language-ID prompt conditioning** across
40+ language-locales. Hugging Face:
[nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)

```bash
nemo-speech pull nemotron-3.5
```

Select a language such as `en-US` or `es-ES`, or use `auto` for model-based
detection. Structured results include the selected or detected language:

```bash
nemo-speech transcribe audio.wav \
  --model nemotron-3.5 \
  --language auto \
  --json
```

With `auto`, the model writes a language tag after each sentence's final
punctuation. Results label the words before a tag with its language: JSON
`words` get a `language` field, and `languages` lists every detected language.
Words with no tag after them, or with a tag the model did not write, have no
`language`. With `--stream --endpointing`, the tag can come after the endpoint;
it then labels the previous utterance. The realtime WebSocket reports it as
`previous_language` on the next event.

When ITN is configured with a parent grammar directory (`en/`, `es/`, ...),
the same explicit or auto-detected language code selects the grammar used for
the final transcript. Unsupported languages remain unchanged.

The CLI uses this model by default. It supports whole-file recognition,
recorded streaming with `--stream`, and live microphone transcription.

## Nemotron-Speech Streaming (0.6B, cache-aware RNNT)

English FastConformer-RNNT for whole-file or cache-aware streaming inference.
Hugging Face:
[nvidia/nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)

```bash
nemo-speech pull nemotron-en
```

## Parakeet TDT (0.6B v3, multilingual, offline transducer)

Token-and-Duration Transducer: the joint predicts each token together with its
frame span. 25 European languages, self-punctuating. Hugging Face:
[nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)

```bash
nemo-speech pull parakeet-tdt
```

The model does not support cache-aware streaming; inference is full-utterance
only. Streaming requests are rejected with an error; use offline recognition
(`nemo-speech transcribe`, `POST /v1/audio/transcriptions`, or gRPC
`Recognize`).

## Parakeet CTC (1.1B, offline / buffered streaming)

English FastConformer-CTC for whole-file recognition or overlapping buffered
streaming. Hugging Face:
[nvidia/parakeet-ctc-1.1b](https://huggingface.co/nvidia/parakeet-ctc-1.1b)

```bash
nemo-speech pull parakeet-ctc
```

## Canary (1B and 1B-flash, attention encoder-decoder, ASR + translation)

Canary requires a build with `NEMO_SPEECH_GGML_PATCHED=ON`. The unpatched
Metal and Vulkan presets do not include the operators used by its decoder.

A FastConformer encoder with a Transformer decoder that generates text token by
token from a task prompt: speech recognition in English, German, Spanish and
French with or without punctuation and capitalization, and speech translation
between English and each of the other three. canary-1b-flash also returns word
timestamps. Hugging Face:
[nvidia/canary-1b-flash](https://huggingface.co/nvidia/canary-1b-flash) (CC-BY-4.0),
[nvidia/canary-1b](https://huggingface.co/nvidia/canary-1b) (CC-BY-NC-4.0)

NVIDIA publishes Canary as NeMo checkpoints. Download the `.nemo` checkpoint
for the model you want, convert it to GGUF, and pass the local path to
`--model`.

```bash
python3 convert_model.py canary-1b-flash.nemo --outfile canary-1b-flash.q8_0.gguf --outtype q8_0
python3 convert_model.py canary-1b.nemo --outfile canary-1b.q8_0.gguf --outtype q8_0
nemo-speech transcribe audio.wav --model canary-1b-flash.q8_0.gguf --language de
nemo-speech transcribe audio.wav --model canary-1b-flash.q8_0.gguf --language en --translate-to de
```

`--outtype f32` keeps every weight in F32 and runs the encoder and decoder with
full FP32 math; it matches NeMo token for token. `q8_0` is about four times
smaller.

`--language` is required and selects the source language. `--translate-to`
translates natively instead of cascading through an NMT model; the HTTP
`/v1/audio/translations` endpoint and gRPC `custom_configuration` field
`target_language` do the same. For Canary, the gRPC keys `pnc` and
`timestamps` accept case-insensitive boolean values such as `true` and `False`
and override `enable_automatic_punctuation` and `enable_word_time_offsets`.

Inference is offline only. Audio longer than 40 s is split at quiet points and
the segments are decoded in turn; `--stream` buffers the whole input first.
With `asr.batching.enabled`, concurrent requests share batched decoder steps
through the in-flight batching engine, up to
`min(max_batch_size, state_arena_slots)` requests at a time (see
[batching](../development/batching.md)). Greedy decoding only; beam search is
not supported.

## Converting custom ASR checkpoints

Use the root [`convert_model.py`](../../convert_model.py) converter for a custom
checkpoint or alternate quantization. Follow the [model conversion
guide](../model-conversion.md) to set up its isolated Python environment and
choose a supported source. ASR head type (CTC, RNNT, TDT, or AED for Canary) is auto-detected;
use `--head-type` only when an override is needed.

## Quantization (`--outtype`)

```bash
python3 convert_model.py model.nemo --outfile model.gguf --outtype q8_0
```

Quantization applies to linear and pointwise-convolution weights. Other tensors
retain their supported floating-point formats.

| `--outtype` | format | bytes/elem | use case |
| --- | --- | --- | --- |
| `q8_0` (default) | Q8_0 | 1.062 | compact, high-quality default |
| `bf16` | BF16 | 2.000 | modern NVIDIA / ARM v9 |
| `fp16` | F16 | 2.000 | Apple Silicon, older GPUs |
| `q6_k` | Q6_K | 0.820 | smaller artifact, more quantization |
| `q5_k` | Q5_K | 0.688 | smaller artifact, more quantization |
| `q4_k` | Q4_K | 0.562 | compact K-quant |
| `nvfp4` | NVFP4 | 0.562 | FP4; native acceleration on supported Blackwell GPUs |
| `mxfp4` | MXFP4 | 0.531 | compact FP4; acceleration depends on the backend |

`q8_0` is the portable default; pass `--outtype` to choose a different
size/precision tradeoff. K-quants
(`q4_k`/`q5_k`/`q6_k`) require inner dim divisible by 256; any tensor that fails
alignment falls back to F16 and is reported by the converter. NVFP4 and MXFP4
require inner dim divisible by 64 and use the same fallback. Validate FP4
accuracy and performance on the target model and backend before deployment.

### CUDA batching: planar Q8 layout

The default Q8 layout is portable. For high-concurrency CUDA inference, the
converter can instead produce a planar Q8 layout:

```bash
python3 convert_model.py model.nemo --outfile model.planar.q8_0.gguf \
    --outtype q8_0 --q8-layout planar
```

Planar Q8 is CUDA-only. Keep a default-layout artifact for other backends.

## Companion models (optional)

These optional GGUFs are loaded alongside the ASR model and can be changed
without reconverting it. Enable them with their runtime options; see
[configuration](configuration.md).

### Silero VAD

Used for [VAD feature masking](configuration.md#vad-feature-masking) and
VAD-driven [endpointing](configuration.md#endpointing). Convert from the public
Silero VAD package:

```bash
pip install "silero-vad==6.2.0"
python3 convert_model.py silero --outfile models/silero-v6.2.0.gguf
# offline alternative, using an existing whisper.cpp Silero checkpoint:
#   python3 convert_model.py silero --outfile models/silero-v6.2.0.gguf \
#       --from-whisper-ggml /path/to/silero-v6.2.0-ggml.bin
```

Source: [snakers4/silero-vad](https://github.com/snakers4/silero-vad) (the pip
package), or whisper.cpp's bundled checkpoint for the offline path.

### Sortformer speaker diarization

Used for ASR speaker tags and standalone `nemo-speech diarize`. Both models
stream long recordings and run full attention over short ones.

| Model | Name in presets | Speakers | Output frame |
|---|---|---|---|
| [Streaming Sortformer 4-speaker v2](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2) | V2 | 4 | 80 ms |
| [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | V3 | 8 | 10 ms |

```bash
python3 convert_model.py nvidia/diar_streaming_sortformer_4spk-v2 \
    --outfile models/sortformer-v2-f32.gguf
python3 convert_model.py nvidia/Nemotron-3-Diarization \
    --outfile models/Nemotron-3-Diarization.q8_0.gguf --outtype q8_0
# --outtype f32 is the default; f16 and q8_0 produce smaller artifacts.
```

Enable with `--diar-model MODEL.gguf`. Default streaming geometry, in 80 ms
frames:

| Model | Chunk | Right context | FIFO | Speaker cache | Cache update period |
|---|---|---|---|---|---|
| V2 | 20 | 0 | 80 | 160 | 80 |
| V3 | 13 | 1 | 80 | 264 | 40 |

Override it with `--diar-preset` or the `asr.diar.*` keys (see
[configuration](configuration.md)). Segment postprocessing defaults follow the
checkpoint and may need tuning for your audio.

### PnC (punctuation + capitalization)

Used for [automatic punctuation](configuration.md#postprocessing-profanity-itn-pnc)
- restores casing and `. , ?` for models that emit lowercase unpunctuated text
(e.g. Parakeet CTC). Use a compatible PnC GGUF, or convert a local NeMo BERT
punctuation-and-capitalization `.nemo` checkpoint directly
with `convert_model.py`:

```bash
python3 convert_model.py pnc.nemo --outfile pnc-bert.q8_0.gguf --outtype q8_0
```
