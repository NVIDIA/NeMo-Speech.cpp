# Python package

`nemo-speech-cpp` is NeMo-Speech.cpp for Python: on-device speech recognition, speaker
diarization, text translation and speech synthesis with NVIDIA NeMo models, running on CPU,
CUDA, Vulkan or Metal, with no PyTorch dependency. One `pip install` gives you:

- a Python API (`import nemo_speech_cpp`) over the stable [C ABI](sdk.md), through nanobind
  bindings that release the GIL for every native call and pass NumPy audio without copies;
- the `nemo-speech` command-line tool, exactly as described in the [CLI guide](cli.md), with
  model downloads through `huggingface_hub`.

## Install

```bash
pip install nemo-speech-cpp            # CPU: Linux, Windows, macOS (Metal on Apple silicon)
pip install nemo-speech-cpp-cu13       # NVIDIA GPU, driver 580 or newer: Linux x86_64/aarch64, Windows x64
pip install nemo-speech-cpp-cu12       # NVIDIA GPU, older drivers (CUDA 12): Linux x86_64, Windows x64
```

The three packages install the same `nemo_speech_cpp` module, so install one of them. The CUDA
packages also include VoiceChat, and they get the CUDA runtime and cuBLAS from NVIDIA's pip
packages (`nvidia-cuda-runtime` and `nvidia-cublas`, or their `-cu12` versions, shared with
PyTorch and others): the system needs only the NVIDIA driver, not a CUDA toolkit. They cover
the GPUs of the CUDA [release archives](install.md): Turing (compute capability 7.5) and newer
on x86_64, Jetson Thor and DGX Spark on aarch64.

Nightly builds of main are on a separate package index (the last 14 builds):

```bash
pip install --pre nemo-speech-cpp-cu13 --extra-index-url https://nvidia.github.io/NeMo-Speech.cpp/whl/nightly/
```

Build from source with another GPU backend, or for your GPU only, the same way as
llama-cpp-python: `CMAKE_ARGS` passes any option of the [build guide](build.md) to CMake.

```bash
CMAKE_ARGS="-DGGML_CUDA=ON" pip install nemo-speech-cpp --no-binary nemo-speech-cpp   # also builds VoiceChat
CMAKE_ARGS="-DGGML_VULKAN=ON" pip install git+https://github.com/NVIDIA/NeMo-Speech.cpp
```

A source build needs CMake 3.26+, a C++17 compiler and git (for the patched ggml); SentencePiece
is built from source when no static copy is installed. Python 3.11 or newer is required; one
wheel serves CPython 3.12 and later, and free-threaded CPython is supported. The package is
typed; the Windows CUDA packages lack the native extension's stubs (`_core.pyi`), which are made
by importing it, and that needs a driver the build machines lack (CMake option
`NEMO_SPEECH_PYTHON_STUBS`).

## Models

Every class takes a local GGUF path, a short name or repository of the [model index](cli.md#models-and-cache)
(`nemotron-3.5`, `nvidia/parakeet-tdt-0.6b-v3`, `magpie`), any Hugging Face GGUF as
`org/repo:pattern`, or nothing for the default model. Downloads go through `huggingface_hub`, so
`HF_TOKEN`, `HF_ENDPOINT` and `HF_HUB_OFFLINE` apply. Indexed models are pinned to a revision,
checked once against their SHA-256 and kept in the model cache of the `nemo-speech` CLI
(`hub.model_dir()`, `NEMO_SPEECH_MODEL_DIR`), so the package and the CLI share them;
`org/repo:pattern` files go to the Hugging Face cache (`HF_HOME`).

```python
from nemo_speech_cpp import hub

hub.list_models()                 # the indexed models, their roles and licenses
hub.pull("magpie")                # download a model and its companions ahead of time
hub.resolve("nemotron-3.5", "asr")  # -> local path
```

## Speech recognition

```python
from nemo_speech_cpp import Recognizer

asr = Recognizer("nemotron-3.5")                   # device="auto" | "cpu" | "cuda:1" | ...
transcript = asr.transcribe("meeting.wav")         # WAV, FLAC or MP3, any rate and channels
print(transcript.text)
for word in transcript.words:
    print(word.text, word.start, word.end)
open("meeting.srt", "w").write(transcript.to_srt())  # also to_vtt(), to_speaker_turns()
```

Audio can be a path, the bytes of a file, or a NumPy array with its sample rate (any integer or
float dtype, mono or `(frames, channels)`). Request options: `language`, `word_timestamps`,
`punctuation`, `verbatim`, `profanity_filter`, `max_alternatives`, `diarize`, `boost` (phrases to
favor, e.g. `["NeMo", "Sortformer"]` or `{"NeMo": 6.0}`) and `cancel` (a `CancelToken`).

Streaming takes audio as it arrives and returns interim and final results:

```python
with asr.stream(interim_results=True) as stream:
    for chunk, rate in microphone():               # e.g. sounddevice (pip install nemo-speech-cpp[mic])
        for result in stream.push(chunk, rate):
            print("final:" if result.is_final else "  ...", result.text)
    for result in stream.finish():
        print("final:", result.text)
```

`asr.stream_file(path)` replays a recording through the streaming recognizer and
`asr.transcribe_stream(chunks, rate)` consumes any iterable of chunks. One `Recognizer` is
thread-safe: share it across threads, and pass `batching=True` to combine concurrent requests
into GPU batches.

### Speakers

```python
asr = Recognizer("nemotron-3.5", diarization_model=True)   # True = the default diarizer
transcript = asr.transcribe("meeting.wav", diarize=True)
print(transcript.to_speaker_turns())                        # Speaker 1: ... Speaker 2: ...
```

While streaming, speaker labels of recent finals can still change; `stream.stable_speaker_time`
says until when they are final and `stream.refresh_speakers(result)` updates a result.

For "who spoke when" without transcription:

```python
from nemo_speech_cpp import Diarizer
from nemo_speech_cpp.diar import to_rttm

diarizer = Diarizer("nemotron-3-diarization")
segments = diarizer.diarize("meeting.wav")      # [Segment(start, end, speaker), ...]
print(to_rttm(segments, "meeting"))
probs = diarizer.job("meeting.wav").frame_probabilities()   # (frames, speakers)
```

### Speech-LLM models

Speech-LLM (SALM) recognizers such as Nemotron 3.5 Transcribe take instructions, translate
speech and stream their text. An indexed name (`nemotron-transcribe`, or
`nemotron-transcribe-nvfp4`; see `nemo-speech model list`) downloads the decoder and the encoder
file it loads from its own directory. A local decoder GGUF ([SALM models](salm/models.md)) needs
its encoder file next to it, or `speech_llm_encoder=`. From any Hugging Face repository of
converted files, `org/repo[@revision]:pattern` picks the decoder (e.g. `:iq4_nl`) and fetches the
encoder file it names from the same revision. `config={"salm.dflash_path":
"nemotron-transcribe-dflash2"}` drafts with the indexed DFlash2 model.

```python
with Recognizer("nemotron-transcribe", config={"salm.max_sequences": 4}) as asr:
    result = asr.recognize("talk.wav", task="translate", target_language="de",
                           on_text=lambda piece: print(piece, end="", flush=True))
details = json.loads(result.details_json)         # alignment, diarization turns, token usage
```

Speech-LLMs transcribe complete recordings; `stream()` raises for them.

## Speech synthesis

```python
from nemo_speech_cpp import Synthesizer

tts = Synthesizer("magpie")                       # codec and tokenizer come from the index
audio = tts.synthesize("Hello from NeMo.", voice="Sofia", language="en-US")
audio.save("hello.wav")                           # int16 samples at audio.sample_rate
for chunk in tts.stream("A long paragraph ..."):  # first audio after a fraction of the time
    play(chunk)
prepared = tts.prepare("Dr. Smith paid $5.")      # inspect normalization and tokens
print(prepared.processed_text, prepared.tokens)
```

In a notebook, an `Audio` value renders as a player.

## Speech-to-speech conversations

NemotronLabs VoiceChat listens and speaks at the same time: for every `vc.samples_per_step` input
samples (160 ms by default, two 80 ms model steps) it returns one output with the agent's speech
and text, the user's transcript and tool calls. It needs an NVIDIA GPU
and a CUDA package (`nemo-speech-cpp-cu13` or `-cu12`) or CUDA source build. The model is a
directory converted as described in [VoiceChat models](s2s/models.md), or an
`org/repo[@revision]` Hugging Face repository holding one.

```python
from nemo_speech_cpp import VoiceChat

with VoiceChat("models/NVIDIA-NemotronLabs-VoiceChat-11B-GGUF") as vc:   # converted: s2s/models.md
    with vc.conversation(system_prompt="You are a helpful assistant.") as conv:
        turn = conv.talk("question.wav", listen_seconds=6)   # say it, then listen
        print(turn.user_text, "->", turn.agent_text)
        turn.save("answer.wav")

        for output in conv.stream(microphone_chunks, 16000):  # live, full duplex
            play(output.audio)                                 # at vc.output_sample_rate
            if output.function_text:                           # a tool call
                conv.respond({"result": run_tool(output.function_text)})
```

`max_streams` reserves concurrent conversations on one model; `config` sets the sampling and
turn-taking keys of `VoiceChat.config_help()`. When a model step fails, the error's `outputs`
holds the outputs completed before it, so no agent audio is lost.

## Translation

```python
from nemo_speech_cpp import Translator

nmt = Translator("models/riva-translate-4b-instruct-v2.q8_0.gguf")
nmt.translate("Good morning", "en", "de")                 # 'Guten Morgen'
nmt.translate(["Thank you.", "See you."], "en", "fr")     # batches
Translator.language_pairs()
```

## Configuration

Keyword arguments cover the common settings; `config=` reaches every key of the
[ASR](asr/configuration.md), [TTS](tts/configuration.md) and [NMT](nmt/configuration.md)
configuration references, and `config_file=` reads the same YAML files as the CLI and server.
`config` applies over `config_file`. A model either names (`model.path` and `diar.model_path`
for ASR; `magpie-model`, `codec-model` and `tokenizer-model-dir` for TTS) takes any reference
the model arguments take and replaces the default model, which is then not downloaded; the
model arguments win over both, as `--model` does in the CLI.

```python
asr = Recognizer("nemotron-3.5", threads=8, vad_model="models/vad.gguf",
                 config={"vad.masker.onset": 0.4, "decoder.max_boost": 8})
print(Recognizer.config_help())
```

`nemo_speech_cpp.build_info()` reports the compiled components and GPU backends, and
`nemo_speech_cpp.devices()` lists the compute devices with the index to pass as `device`.

## Freeing memory

A model stays loaded, with its GPU memory, until no reference to its engine is left, and
references often outlive your code: an exception kept in a variable (its traceback holds the
frame that held the engine), a notebook's output history, or a reference cycle that waits for
the garbage collector. Loading the next model then runs out of memory. `close()` or the end of
a `with` block frees the model at once, whatever references remain:

```python
with Recognizer("nemotron-transcribe") as asr:       # about 20 GB of GPU memory
    print(asr.transcribe("talk.wav").text)
# freed here, also when the block raised and you keep the exception

tts = Synthesizer("magpie")
audio = tts.synthesize("Hello.")
tts.close()                                          # freed now; tts.closed is True
```

`Recognizer`, `Synthesizer`, `Translator`, `Diarizer` and `VoiceChat` all close this way, and
closing twice does nothing. `close()` waits for the calls running on other threads, then closes
the streams, diarization jobs and conversations the engine opened, then frees the model. From
then on every call on the engine, or on what it opened, raises `InvalidArgumentError` (`"recognizer
is closed"`), as calls on a closed stream do. Results (`Result`, `Transcript`, `Audio`,
`PreparedSynthesis`, segments, VoiceChat outputs) are plain data and stay usable. An `on_text`
callback cannot close its own recognizer, as the call it runs in waits for it: that raises
`NemoSpeechError`, so close the recognizer once the call has returned. Without `close()`, a
model is freed as before, when its engine is garbage-collected.

## Errors

Native failures raise `nemo_speech_cpp.NemoSpeechError` subclasses that also derive from the
matching builtin: `InvalidArgumentError` (a `ValueError`: bad option, model or audio, or a call
on a closed engine, stream, job or conversation), `OutOfMemoryError` (a `MemoryError`),
`CancelledError`, `ResourceExhaustedError` (retry later) and `UnavailableError`. Model
references that cannot be resolved raise `hub.ModelNotFoundError` (a `LookupError`).

## Command line

The package installs `nemo-speech` (also `python -m nemo_speech_cpp`). It is the native CLI, run
with your arguments unchanged, so every command of the [CLI guide](cli.md) works the same,
including live microphone transcription and `nemo-speech serve` (the OpenAI-compatible HTTP
server). It needs no `curl`: it downloads models through `huggingface_hub`, into the model cache
shared with the Python API, and model arguments also take `org/repo:pattern` references.

```bash
nemo-speech transcribe meeting.wav --diarize --format srt --output meeting.srt
nemo-speech serve --asr-model nemotron-3.5 --tts-model magpie
```
