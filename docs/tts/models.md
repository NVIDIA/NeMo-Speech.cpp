# TTS models

The TTS pipeline loads two GGUFs: a **MagpieTTS** token generator and a **NeMo
NanoCodec** decoder. Gradium's **Phonon** models are a single self-contained
GGUF instead; see [Phonon](#phonon). The CLI downloads the complete default stack, including
Magpie's tokenizer assets, with one command:

```bash
nemo-speech pull magpie
nemo-speech synthesize "Hello from Magpie Multilingual." --output output.wav
```

`synthesize` performs the same verified pull automatically when its model
options are omitted.

## MagpieTTS token generator

Hugging Face: [nvidia/magpie_tts_multilingual_357m](https://huggingface.co/nvidia/magpie_tts_multilingual_357m)

Use `nemo-speech pull magpie` to download the F16 GGUF and matching tokenizer
assets pinned by the model index. For manually managed checkpoints, download
the GGUF and `.nemo` archive from the same Hugging Face revision and pass their
local paths explicitly.

v2602 generates one codec frame per autoregressive step, while v2607 uses a
frame-stacking factor of 2. This is independent of `tts.chunk-frames`, which
groups generated frames for NanoCodec streaming. Both versions use the same
NanoCodec decoder.

The fused CUDA decode path, which the published TTS benchmarks use, needs a
Q8_0 GGUF; the pulled F16 GGUF runs the unfused path. Convert the `.nemo`
locally (Q8_0 is the converter default):

```bash
python3 convert_model.py magpie_tts_multilingual_357m.nemo \
    --outfile magpie_tts_multilingual_357m.v2607.q8_0.gguf
```

**Tokenizer.** MagpieTTS's tokenizer assets live *inside* the `.nemo` archive -
they are not part of the GGUF. The built-in pull extracts only the required,
pinned tokenizer members and verifies each one. For a custom Magpie checkpoint,
extract its `.nemo` archive and pass that directory as `--tokenizer-dir` or
`--tts.tokenizer-model-dir`.
The model-specific IPA/text tokenizer assets are loaded from this directory.
The GGUF and extracted directory must come from the same model revision. The
runtime recognizes the exact v2602 and v2607 tokenizer layouts from
`model_config.yaml` and rejects unknown layouts or a profile mismatch at
startup. Newly converted GGUFs record the profile explicitly; older v2602 and
v2607 GGUFs are identified from their text-vocabulary and frame-stacking
dimensions. In particular, v2602 uses the Hindi character tokenizer, while
v2607 uses the bundled Hindi IPA dictionary and also changes tokenizer order,
Japanese ASCII casing, Italian/Vietnamese tokenizer names, and the supported
language set.
Japanese tokenization requires a build with `NEMO_SPEECH_TTS_WITH_JA=ON`
(disabled by default), which builds Open JTalk, MeCab, and the NAIST dictionary.
Mandarin requires `NEMO_SPEECH_TTS_WITH_ZH=ON` (disabled by default) and
additionally uses cppjieba plus pypinyin-compatible tables bundled with the
native runtime. Those tables are stored in Git LFS, so run `git lfs install`
once and `git lfs pull` before configuring this feature. No Python environment
is needed when serving `zh` or `zh-CN`. Run `git lfs pull` in the checkout
before `docker build` as well, because the build context does not include
`.git`.

**Text normalization.** TTS can optionally run Sparrowhawk TN before MagpieTTS
tokenization, and before Phonon's with `tts.phonon-normalizer=nemo`. Build with `-DNEMO_SPEECH_WITH_NORM=ON`, install the WFST
dependencies with `scripts/build_itn_deps.sh`, and pass a TN grammar directory
such as `models/tn_configs` through `--tts.tn-model-dir`. The expected
multilingual layout matches ASR ITN: immediate language-named children such as
`en/`, `fr/`, and `vi/`, each containing `tokenize_and_classify.far`,
`verbalize.far`, and optionally `post_process.far`. A direct single-language
grammar directory and the older split `classify/` and `verbalize/` layout remain
supported. See [TTS text normalization](configuration.md#text-normalization) for
server, YAML, and offline runner examples.

## NanoCodec decoder

Hugging Face: [nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps](https://huggingface.co/nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps)
(no tokenizer is needed for the codec decoder).

Pull it independently with `nemo-speech pull nano-codec`. Pulling `magpie`
does this automatically because the two models must run together.

Run the default stack:

```bash
nemo-speech synthesize "Hello from Magpie Multilingual." --output output.wav
```

## Converting custom TTS checkpoints

The unified [`convert_model.py`](../../convert_model.py) entry point accepts
compatible local `.nemo` archives and extracted NeMo checkpoints. It defaults
to `--outtype q8_0` for MagpieTTS and `--outtype f16` for NanoCodec; pass
`--outtype f16` or `--outtype f32` to keep MagpieTTS unquantized. The `q8_0`
output stores the attention and feed-forward projections of the text encoder,
decoder and local transformer, the local-transformer output projections and the
final projection as Q8_0, keeps norms and biases f32, and everything else f16.
In an ASR round trip on the 10 LJSpeech sentences of
[`ljs_audio_text_test_filelist_small.txt`](../../test_files/tts/ljs_audio_text_test_filelist_small.txt)
(three seeds each, transcribed with Nemotron Speech Streaming 0.6B), MagpieTTS v2607 Q8_0 scores
5.6% WER and 2.2% CER against 4.7% and 2.1% for f16. On CUDA GPUs
with compute capability 8.0 or newer and at least 48 SMs it also enables the
fused decoder kernel and, when classifier-free guidance is on (the default;
`--tts.no-cfg` turns it off), the fused local-transformer kernel. Both are
selected automatically.
On Hopper and newer, build with native code for the GPU (for example
`-DCMAKE_CUDA_ARCHITECTURES=native`). The converter is a source-tree
Python tool and is not included
in native release archives; see [Model conversion](../model-conversion.md) for
environment setup.

```bash
python3 convert_model.py custom-magpie.nemo --outfile custom-magpie.q8_0.gguf
```

Voice names are read from the checkpoint's `speaker_map` (including its bundled
`speakers.json`) and stored in `magpietts.speaker_names` in numeric speaker ID
order. Conversion rejects missing maps or IDs that do not match the baked
speaker count. Extracted checkpoints must retain the referenced speaker file.
The mappings differ between releases:

| Speaker ID | v2602 | v2607 |
|---|---|---|
| 0 | John | Aria |
| 1 | Sofia | Jason |
| 2 | Aria | John |
| 3 | Jason | Leo |
| 4 | Leo | Sofia |

Older converters wrote the v2602 names into every GGUF, causing v2607 named
voices to select the wrong speaker. Reconvert the v2607 `.nemo` with the updated
converter and select the new GGUF, then restart the runtime:

```bash
python3 convert_model.py magpie_tts_multilingual_357m.nemo \
    --outtype f16 --outfile magpie_tts_multilingual_357m.v2607.fixed.f16.gguf
```

Updating the converter does not change existing GGUFs or published downloads.
Until the affected GGUF is replaced, requesting the numeric voice `"2"` selects
John on v2607. v2602's John remains at ID 0.

Conversion does not require `nemo_toolkit`. The optional
`scripts/tts/tokenize-magpietts.py` debugging helper does.

Once converted, point the server at them; see
[TTS configuration](configuration.md).

## Phonon

Hugging Face: [gradium/phonon-31m-en](https://huggingface.co/gradium/phonon-31m-en)

Phonon is Gradium's small streaming TTS model family. A Phonon GGUF is self-contained: it
carries its own audio decoder (Mimi), tokenizer, text normalizer and voices, so it needs no
`tts.codec-model` or `tts.tokenizer-model-dir`. It serves through the same CLI, HTTP and Riva
gRPC paths as MagpieTTS; see [Phonon serving](configuration.md#phonon).

| Property | Value |
|---|---|
| Checkpoints | `phonon-31m-en`, `phonon-40m-*`, `phonon-13.3m-en`, `phonon-6.8m-en`, `phonon-4.5m-en-9voices` |
| Output | 24 kHz mono; audio is generated in 80 ms frames |
| Languages | those the checkpoint declares (`en` for the `-en` models); the text normalizer covers `en`, `fr`, `de`, `es`, `pt` |
| Voices | precomputed voices embedded at conversion (from `gradium/phonon-voices`); `phonon-4.5m-en-9voices` has 9 built-in voices |
| Sampling | temperature 0.3 by default, seeded; for a fixed seed the model output does not depend on other concurrent requests |
| Backends | CUDA, with in-flight batching of concurrent requests; CPU, one request at a time |

### Converting Phonon

There is no `nemo-speech pull` entry for Phonon yet. Convert a Hugging Face checkout together
with the voice catalog:

```bash
git clone https://huggingface.co/gradium/phonon-31m-en
git clone https://huggingface.co/gradium/phonon-voices
python3 convert_model.py phonon-31m-en -o phonon-31m-en.q8_0.gguf \
    --outtype q8_0 --voices-dir phonon-voices
```

Every checkpoint converts with the same command; `q8_0` is the default. Voices are fixed at
conversion. `phonon-4.5m-en-9voices` takes no voice prompt (`--voices-dir` is optional): its
voices are built into the model, and are found by catalog name where one exists
(`en_us_Harper`, `en_us_Russell`, `en_gb_Freya`, `en_gb_Toby`) or else by voice id. The
converter's other options are described in the engine README,
[`src/tts/phonon/README.md`](../../src/tts/phonon/README.md).

### Phonon voices

A voice is named in full (`en_us_Easton`) or bare (`Easton`), case-insensitive. On HTTP, an
empty name, `default` or an OpenAI voice name (`alloy`, `nova`, ...) selects `tts.voice-name`,
then the model's default voice; an unknown name is an error that lists the available voices.
Riva `GetRivaSynthesisConfig` lists them as `<model>.<voice>`.

### Phonon text normalization

Phonon's own normalizer runs on every request. In English it spells out currency symbols and
some abbreviations and leaves most numbers as digits, which the model reads well, except
dates, fractions and decimal percentages. With `tts.phonon-normalizer: nemo`, NeMo's
Sparrowhawk TN (`tts.tn-model-dir`) runs first, as for MagpieTTS; see
[Text normalization](configuration.md#text-normalization). This helps English text with dates,
fractions and abbreviations, but makes German worse: the German grammar misreads number
separators and dates that the German model reads correctly from digits.

### Phonon API differences

- HTTP `speed` must be `1.0`. `sample_rate` may be 8000–24000 Hz.
- Riva `custom_configuration` honours `seed` and `temperature` (temperature 0 removes the
  sampling noise); `speaker` selects a voice by index. The MagpieTTS keys `steps`, `top_k` and
  `cfg_scale` are ignored. `zero_shot_data` and `custom_dictionary` are rejected.
- Not supported: word or phoneme timestamps, speed control, SSML, custom pronunciation
  dictionaries, voice cloning from audio, and new voices for `phonon-4.5m-en-9voices`.
