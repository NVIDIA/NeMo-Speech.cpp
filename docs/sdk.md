# Native SDK integration

Use the native SDK when inference must run inside an existing process. For
shell workflows use the [CLI](cli.md); for language-neutral or remote access
use the [HTTP or gRPC interfaces](clients.md).

The supported embedding contract is the C ABI under
[`include/nemo_speech/`](../include/nemo_speech/). The headers are valid in
C and C++, expose opaque handles rather than implementation types, and do not
allow exceptions or C++ standard-library types to cross the ABI.

## Link an installed SDK

Install a selected build into a prefix as described in
[Build from source](build.md#install-the-sdk), then request only the components
the application uses:

```cmake
cmake_minimum_required(VERSION 3.26)
project(my_speech_app LANGUAGES CXX)

find_package(NeMoSpeech REQUIRED COMPONENTS ASR)

add_executable(my_speech_app main.cpp)
target_link_libraries(my_speech_app PRIVATE NeMoSpeech::ASR)
```

Pass the install prefix through `CMAKE_PREFIX_PATH` when configuring the
application:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/nemo-speech
cmake --build build
```

| Component | CMake target | Header | Capability |
|---|---|---|---|
| `ASR` | `NeMoSpeech::ASR` | `nemo_speech/asr.h` | offline and streaming recognition |
| `Diarization` | `NeMoSpeech::Diarization` | `nemo_speech/diar.h` | standalone speaker diarization |
| `NMT` | `NeMoSpeech::NMT` | `nemo_speech/nmt.h` | batched text translation |
| `TTS` | `NeMoSpeech::TTS` | `nemo_speech/tts.h` | text or token synthesis to PCM16 |
| (S2S build) | `nemo_speech_s2s_c` | `nemo_speech/s2s.h` | full-duplex VoiceChat conversations (CUDA) |

Every component library also exports the process-wide queries in
`nemo_speech/runtime.h` (compute devices and build information), so any one of
them answers.

A component is available only when it was included in the installed build.
`find_package(... REQUIRED COMPONENTS ...)` reports a missing component during
application configuration.

## Runtime files and models

Keep the installed `bin` and `lib` directories together when packaging an
application; the installed libraries use a relative runtime search path for
their selected ggml backend and other runtime dependencies. On Windows, put the
SDK `bin` directory beside the application or on `PATH`.

Models and companion assets are not embedded in the SDK. The application owns
their storage and passes local paths when it creates an ASR recognizer,
diarization model, NMT translator, or TTS synthesizer. A GPU build also requires
the matching system driver and backend runtime on the target machine.

## ABI conventions

- Initialize every input struct to zero and set its `size` to `sizeof(struct)`.
  Use the provided initializers where available; they also set `size` and
  populate library defaults: `nemo_speech_asr_recognition_options_init(&options,
  sizeof(options))` and the `*_default()` functions.
- Model and startup configuration is copied by each `*_create` call. Opaque
  model handles must outlive streams or jobs created from them.
- A successful call that returns a result handle transfers that handle to the
  caller. Release it with the matching `*_result_destroy` or stream-close
  function.
- Strings returned by accessors are owned by the handle they were read from
  and become invalid when it is destroyed; an out-of-range index returns `""`.
  String lists are a `*_count` function plus an indexed accessor. PCM passed to
  a TTS callback is valid only for the duration of the callback.
- Failed calls return a status enum. The matching `*_last_error()` string is
  thread-local and remains valid until the next call in that API family on the
  same thread.
- The size-prefixed structs are append-only. Code built against an older header
  can pass a shorter struct and the runtime defaults fields added later.
  `nemo_speech_asr_recognition_options_init` replaces
  `nemo_speech_asr_recognition_options_default`, which returned the struct by value; the
  library still exports the old function for existing binaries, with the layout they
  were built against.

### Advanced configuration

The top-level `*_config` structs accept every key the CLI and servers accept,
beyond the typed fields:

```c
const char* overrides[] = {"tts.magpie-cpu=true", "longform=off"};
nemo_speech_tts_synthesizer_config config = {0};
config.size = sizeof(config);
config.model = &model;
config.config_file = "config/server.example.yaml";  /* only its tts: section is read */
config.overrides = overrides;                        /* "key=value"; prefix optional */
config.override_count = 2;
```

Settings apply in this order: library defaults, `config_file` (the CLI/server
YAML format, so one file can configure several engines), the typed subsystem
structs, then `overrides`. A typed string left `NULL` keeps the file's value.
An unknown key, a malformed entry or a bad value fails `*_create` with
`*_ERROR_INVALID_ARGUMENT` before any model loads. `nemo_speech_tts_config_help()`
and `nemo_speech_nmt_config_help()` list every key; see
[TTS configuration](tts/configuration.md) and
[NMT configuration](nmt/configuration.md).

### Devices and build information

`nemo_speech/runtime.h` needs no model or handle:

- `nemo_speech_device_count` and `nemo_speech_device_get_info` enumerate the
  compute devices. A device's `gpu_index` is the value to pass as `backend.gpu`
  to run ASR, diarization or NMT on it; it is `-1` for the CPU.
- `nemo_speech_build_info` returns a JSON object with the version, the compiled
  components and ggml backends, and optional features.

## Minimal offline ASR

The SDK consumes mono float32 samples. ASR and diarization accept input rates
from 8 through 96 kHz and resample internally.

```cpp
#include <cstdio>
#include "nemo_speech/asr.h"

int transcribe(const float* samples, size_t count, int sample_rate) {
    nemo_speech_asr_backend_config backend{};
    backend.size = sizeof(backend);
    backend.gpu = 0;  // -1 for CPU

    nemo_speech_asr_model_config model{};
    model.size = sizeof(model);
    model.path = "models/asr.q8_0.gguf";

    nemo_speech_asr_recognizer_config config{};
    config.size = sizeof(config);
    config.backend = &backend;
    config.model = &model;

    nemo_speech_asr_recognizer* recognizer = nullptr;
    if (nemo_speech_asr_create(&config, &recognizer) != NEMO_SPEECH_ASR_OK) {
        std::fprintf(stderr, "%s\n", nemo_speech_asr_last_error());
        return 1;
    }

    nemo_speech_asr_recognition_options options;
    nemo_speech_asr_recognition_options_init(&options, sizeof(options));
    options.enable_word_time_offsets = true;

    nemo_speech_asr_result* result = nullptr;
    const nemo_speech_asr_status status = nemo_speech_asr_recognize_f32(
        recognizer, &options, samples, count, sample_rate, &result);
    if (status != NEMO_SPEECH_ASR_OK) {
        std::fprintf(stderr, "%s\n", nemo_speech_asr_last_error());
        nemo_speech_asr_destroy(recognizer);
        return 1;
    }

    if (result && nemo_speech_asr_result_alternative_count(result) != 0)
        std::printf("%s\n", nemo_speech_asr_result_transcript(result, 0));

    nemo_speech_asr_result_destroy(result);
    nemo_speech_asr_destroy(recognizer);
    return 0;
}
```

For streaming ASR, create a stream with `nemo_speech_asr_streaming_recognize`, alternate
`nemo_speech_asr_stream_push_f32` with calls to `nemo_speech_asr_stream_next`, call
`nemo_speech_asr_stream_finish`, drain the remaining results with `next`, and release the
stream with `nemo_speech_asr_stream_close`.

One ASR recognizer can serve independent calls from multiple threads. Drive an
individual stream from one thread. Enabling `nemo_speech_asr_batching_config` on the
shared recognizer allows compatible work from concurrent utterances to form GPU
microbatches without creating additional model copies.

A `nemo_speech_asr_salm_config` with an `encoder_path` selects the speech-LLM (SALM)
backend; `nemo_speech_asr_model_config.path` then names the LLM GGUF (see
[SALM](salm/README.md)). SALM recognizes complete audio only: streaming calls return
`NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT`. `NEMO_SPEECH_ASR_ERROR_RESOURCE_EXHAUSTED`
(full request queue; retry later) and `NEMO_SPEECH_ASR_ERROR_UNAVAILABLE` (shutting
down) match HTTP 429 and 503.

## Other capability flows

- **Diarization:** create `nemo_speech_diar_model`, use `nemo_speech_diar_offline_f32` or a
  `nemo_speech_diar_stream`, query `nemo_speech_diar_segments` first for its count and then with
  a caller-owned buffer, close the job, and destroy the model. Independent
  streams may use different threads; each stream is single-threaded.
- **NMT:** create `nemo_speech_nmt_translator`, pass one or more strings to
  `nemo_speech_nmt_translate`, read the returned translations, destroy the result, and
  destroy the translator. Calls may be concurrent; `nemo_speech_nmt_pool_config.contexts`
  sets the number of decode contexts available in parallel.
  `nemo_speech_nmt_language_pair_count`/`_source`/`_target` list the supported
  pairs without a model; `nemo_speech_nmt_model_name` names the loaded model.
- **TTS:** create `nemo_speech_tts_synthesizer`, call `nemo_speech_tts_synthesize_text` or
  `nemo_speech_tts_synthesize_tokens`, consume each signed PCM16 chunk in the callback,
  and destroy the synthesizer. Returning `false` from the callback cancels the
  request. `nemo_speech_tts_warmup` initializes lazy runtime state before the
  first request. The model name, default language and speaker, speaker names,
  supported languages, and whether text normalization is active are available
  from the synthesizer.
- **TTS, prepared:** `nemo_speech_tts_prepare_text` normalizes and tokenizes a
  request without generating audio; its accessors return the processed text,
  resolved language, tokenizer, speaker, tokens and sentence-chunk count.
  `nemo_speech_tts_synthesize_prepared` renders it and may be called again on the
  same handle (the same seed yields the same audio). Release it with
  `nemo_speech_tts_prepared_destroy`.

## Complete examples

Build the examples with `NEMO_SPEECH_BUILD_EXAMPLES=ON`. Each example uses
only the stable C headers and component libraries:

| Example | Demonstrates |
|---|---|
| [`transcribe_file.cpp`](../examples/transcribe_file.cpp) | WAV loading, offline ASR, word timestamps, and optional speaker tags |
| [`transcribe_live.cpp`](../examples/transcribe_live.cpp) | microphone capture and streaming ASR |
| [`diarize_file.cpp`](../examples/diarize_file.cpp) | streaming or full-attention standalone diarization |
| [`translate_text.cpp`](../examples/translate_text.cpp) | batched NMT and result ownership |
| [`synthesize_text.cpp`](../examples/synthesize_text.cpp) | TTS callbacks, PCM collection, and WAV output |
| [`speech_translate_file.cpp`](../examples/speech_translate_file.cpp) | ASR → NMT → TTS composition through the three stable APIs |

The internal C++ engine classes are used by the CLI and servers but are not the
stable binary integration surface. Applications that need C++ ergonomics can
wrap the C handles in local RAII types without depending on runtime internals.

## VoiceChat (speech-to-speech)

A build with `NEMO_SPEECH_BUILD_S2S=ON` (CUDA) adds `nemo_speech/s2s.h` and the `nemo_speech_s2s_c`
library. `nemo_speech_s2s_create` loads a converted model directory (`model_dir`, `gpu`,
`max_streams`, and the `s2s.*` keys through `config_file` and `overrides`; the server's
`config/voicechat.yaml` loads unchanged); it refuses the CPU and GPUs of other backends than CUDA,
which the model's graphs do not support. Each
`nemo_speech_s2s_conversation` is one dialogue: open it with an optional system prompt, push user
audio at any 8-96 kHz rate with `nemo_speech_s2s_push_f32`, and call `nemo_speech_s2s_next` until it
returns no output. Each output covers `nemo_speech_s2s_samples_per_step` input samples (by default
2,560 at 16 kHz, 160 ms: two 80 ms model steps, set by `s2s.steps_per_call`) and holds the agent's
audio (`nemo_speech_s2s_output_sample_rate`), its text, the user's transcript and any tool call.
Answer a tool call with `nemo_speech_s2s_function_response`. `nemo_speech_s2s_finish` pads and
flushes the tail. Opening more conversations than `max_streams` returns
`NEMO_SPEECH_S2S_ERROR_RESOURCE_EXHAUSTED`.
