# Building the TTS servers for Phonon

How to build the HTTP server (`nemo-speech serve`) and the Riva-compatible gRPC server
(`riva_server`) with CUDA for [Phonon](phonon.md). For every build option, platform, and preset,
see [Building](../build.md).

## 1. Dependencies and submodules (once)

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

## 2. Both servers (HTTP and gRPC)

```bash
cmake --preset cuda-tts -B build/cuda-tts-servers \
    -DNEMO_SPEECH_BUILD_HTTP=ON -DNEMO_SPEECH_BUILD_GRPC=ON -DNEMO_SPEECH_BUILD_ASR=ON \
    -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/cuda-tts-servers --target nemo-speech riva_server -j
```

This produces:

- `build/cuda-tts-servers/bin/nemo-speech`: the HTTP server (`nemo-speech serve`) and the CLI;
- `build/cuda-tts-servers/bin/riva_server`: the gRPC server.

Notes:

- **ASR is required for gRPC.** Configuring with `NEMO_SPEECH_BUILD_GRPC=ON` fails with
  "NEMO_SPEECH_BUILD_GRPC currently requires both ASR and TTS". ASR in turn needs SentencePiece.
  At run time the server can still serve TTS only (`--asr.enabled false`).
- **GPU architecture.** `native` builds for the GPU in the build machine, which is recommended
  on Hopper and newer. To build for another GPU, name its architecture instead, for example
  `-DCMAKE_CUDA_ARCHITECTURES=90` for H100.

## 3. HTTP server only

```bash
git submodule update --init llama.cpp third_party/cpp-httplib
cmake --preset cuda-tts -B build/cuda-tts-http \
    -DNEMO_SPEECH_BUILD_HTTP=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/cuda-tts-http --target nemo-speech -j
```

## Why not the stock server presets

- `cuda-server` builds the HTTP server but turns gRPC off, and also builds ASR and NMT.
- `cuda-full` builds gRPC but also enables Flashlight decoding, text normalization, and the
  Japanese and Mandarin TTS frontends, which need more submodules and dependencies (Open JTalk,
  cppjieba, the WFST tools). Phonon uses none of them.

## Running with Phonon

```bash
# HTTP (OpenAI-compatible /v1/audio/speech)
build/cuda-tts-servers/bin/nemo-speech serve --tts-model phonon-31m-en.q8_0.gguf \
    --tts.max-streams 256 --port 8080

# gRPC (Synthesize, SynthesizeOnline, GetRivaSynthesisConfig), TTS only
build/cuda-tts-servers/bin/riva_server --tts.model phonon-31m-en.q8_0.gguf \
    --tts.max-streams 256 --asr.enabled false --bind 0.0.0.0:50051
```

To get a Phonon GGUF, choose `max-streams`, and set the recommended runtime settings, see
[Phonon](phonon.md).
