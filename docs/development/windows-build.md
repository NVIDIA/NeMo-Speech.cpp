# Building on Windows

Native Windows build with **MSVC + Ninja**, covering the CUDA, Vulkan, and CPU
backends plus the optional Riva-compatible gRPC server. For other platforms,
see [Build from source](../build.md).

## Toolchain

Visual Studio 2022 Build Tools are required in every configuration (`cl.exe` is
`nvcc`'s supported CUDA host compiler on Windows).

| Host arch | C/C++ compiler | CUDA host compiler |
|---|---|---|
| x64 | `cl` (default; `clang-cl` selectable) | `cl` |
| ARM64 (e.g. Tegra) | `clang-cl` (required - ggml's ARM CPU backend rejects MSVC) | `cl` |

`build.ps1` selects the compiler with `-Compiler auto`; override it with
`-Compiler msvc|clang-cl`. `clang-cl` uses the MSVC ABI. MinGW is not supported
and cannot drive `nvcc`.

## Prerequisites

The example commands use [Chocolatey](https://chocolatey.org/) from an
**elevated** shell. You can install the same components manually instead.

| Component | Why | Install |
|---|---|---|
| VS 2022 Build Tools (VC++ workload) | MSVC `cl.exe` + Windows SDK; CUDA host compiler | `choco install -y visualstudio2022-workload-vctools` |
| LLVM (`clang-cl`) - *ARM64 only; optional on x64* | C/C++ compiler on ARM64 (see [Toolchain](#toolchain)) | `choco install -y llvm` (or the VS "C++ Clang tools" component) |
| CMake ≥ 3.26 | build system | `choco install -y cmake` |
| Ninja | generator | `choco install -y ninja` |
| CUDA Toolkit 12.x/13.x | CUDA backend (`nvcc`, cuBLAS) - install **after** VS | `choco install -y cuda` |
| Vulkan SDK | Vulkan backend (`glslc`, loader, headers) | `choco install -y vulkan-sdk` |
| Git | sources + submodules + patch apply | `choco install -y git` |
| A recent NVIDIA driver | runs both CUDA and Vulkan | - |

ARM64 builds also require the Visual Studio
`Microsoft.VisualStudio.Component.VC.Tools.ARM64` and
`Microsoft.VisualStudio.Component.VC.Llvm.Clang` individual components.

The build driver downloads required vcpkg dependencies under
`%LOCALAPPDATA%\NeMoSpeech`. Use `-VcpkgRoot` or `-VcpkgTriplet` to override the
defaults.

> **PATH note:** installers update the *machine* `PATH`, which an already-open
> shell won't see. Open a new terminal afterward (or let `build.ps1` refresh the
> environment from the registry, which it does automatically).

## Get the sources

```powershell
git submodule update --init llama.cpp                       # required (also provides ggml)
git submodule update --init proto/riva-common               # gRPC server
git submodule update --init third_party/flashlight-text third_party/kenlm # only for LM-fused CTC decoding
git submodule update --init third_party/open_jtalk          # optional TTS JA tokenizer (-TtsJa)
git submodule update --init --recursive third_party/cppjieba  # optional TTS ZH tokenizer (-TtsZh)
# or: git submodule update --init --recursive
```

The JA/ZH TTS tokenizers are disabled by default. Enable them with `-TtsJa` or
`-TtsZh`; the Mandarin dependency must be initialized recursively as shown
above.

## Build with `build.ps1` (recommended)

`scripts/windows/build.ps1` imports the MSVC environment, applies the ggml
patches for CUDA, and configures + builds. CUDA and Vulkan are **separate build
trees** (different ggml config), so each gets its own directory.

```powershell
# CUDA + gRPC server (RTX 40xx = Ada; -CudaArch native auto-detects the local GPU)
powershell -ExecutionPolicy Bypass -File scripts\windows\build.ps1 -Backend cuda -Grpc

# CUDA + gRPC + NMT translation (also checks out the llama.cpp submodule)
powershell -ExecutionPolicy Bypass -File scripts\windows\build.ps1 -Backend cuda -Grpc -Nmt

# Vulkan (cross-vendor GPU) + gRPC server
powershell -ExecutionPolicy Bypass -File scripts\windows\build.ps1 -Backend vulkan -Grpc

# CPU-only, no server
powershell -ExecutionPolicy Bypass -File scripts\windows\build.ps1 -Backend cpu

# CPU ASR + NMT + TTS + HTTP API, realtime WebSocket, and playground
powershell -ExecutionPolicy Bypass -File scripts\windows\build.ps1 -Backend cpu -Profile server

# Full runtime profile (add -HttpTls for TLS)
powershell -ExecutionPolicy Bypass -File scripts\windows\build.ps1 -Backend cpu -Profile full

# Full profile plus tests, examples, and diagnostic tools
powershell -ExecutionPolicy Bypass -File scripts\windows\build.ps1 -Backend cpu -Profile developer

# CPU + Flashlight decoder + dynamically linked KenLM
powershell -ExecutionPolicy Bypass -File scripts\windows\build.ps1 -Backend cpu -Flashlight

```

Key parameters: `-Backend cuda|vulkan|cpu`,
`-Profile core|asr|server|full|developer`,
`-Architecture auto|x64|arm64`,
`-Grpc`, `-Nmt`, `-AsrOnly`, `-Http`, `-HttpTls`, `-Flashlight`, `-TtsJa`,
`-TtsZh`,
`-Config Release|RelWithDebInfo|Debug`, `-CudaArch <native|75|86|89|120|…>`,
`-VcpkgRoot C:\vcpkg`, `-VcpkgTriplet <triplet>`, `-BuildDir <path>`, `-Jobs N`.
Binaries land in `build-<backend>[-<profile>][-<architecture>]\bin`; the default
`core` and `auto` suffixes are omitted.

### Cross-compiling CUDA for Windows on Arm

An x64 machine can build the ARM64 CUDA binaries for Windows on Arm (RTX
Spark); the build host needs no GPU. Requirements, besides the components above:

- CUDA Toolkit 13.4 or newer: the x64 toolkit ships the Windows ARM64 target
  libraries in `lib\arm64` and `bin\arm64`.
- The Visual Studio `VC.Tools.ARM64` and `VC.Llvm.Clang` components (`clang-cl`).
- An explicit `-CudaArch`; `native` would detect the build host's GPU.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\build.ps1 -Backend cuda -Profile server `
    -Architecture arm64 -CudaArch 121a-real `
    -CMakeArgs '-DGGML_NATIVE=OFF','-DGGML_CPU_ARM_ARCH=armv8.6-a+fp16'
powershell -ExecutionPolicy Bypass -File scripts\windows\package-release.ps1 `
    -BuildDir build-cuda-server-arm64 -Backend cuda -Architecture arm64
```

The driver imports the x64-hosted ARM64 environment (`vcvarsamd64_arm64.bat`),
compiles C/C++ with `clang-cl`, and runs `nvcc` with the ARM64-targeting `cl.exe`
and `--use-local-env`, so that `nvcc` does not set up its own x64 environment.
`GGML_NATIVE` is off when cross-compiling, so set the CPU baseline with
`GGML_CPU_ARM_ARCH`; `armv8.6-a+fp16` (dotprod, i8mm, bf16, fp16) matches RTX
Spark, and without it the CPU backend targets plain ARMv8.0. ARM64 CUDA binaries
cannot run on the x64 build host; test them on the target. CUDA
cross-compilation is supported only from x64 to ARM64.

### Building the ARM64 CPU binaries

The CPU backend needs no toolkit, so build it on the Arm64 machine and get a
native binary and a smoke test that runs on Arm64:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\build.ps1 -Backend cpu -Profile server `
    -Architecture arm64 -CMakeArgs '-DGGML_NATIVE=OFF'
powershell -ExecutionPolicy Bypass -File scripts\windows\package-release.ps1 `
    -BuildDir build-cpu-server-arm64 -Backend cpu -Architecture arm64
```

`auto` compiler selection picks clang-cl here (ggml's ARM CPU backend rejects
MSVC) and `vcvarsarm64.bat`. No `GGML_CPU_ARM_ARCH` is passed: ggml decides
dotprod, i8mm, and SVE at compile time from `-march`, so leaving it unset keeps
the ARMv8.0 baseline every Arm64 Windows device has. Set it only when the
archive may target one known CPU class, as the RTX Spark CUDA archive does.

## Build with raw CMake

If you prefer to drive CMake yourself, run from an **x64 Native Tools** prompt
(or after `vcvars64.bat`), with CMake/Ninja/CUDA/Vulkan on `PATH`:

```powershell
# CUDA: CMake applies patches/ itself (git must be on PATH).
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native `
    -DNEMO_SPEECH_BUILD_GRPC=ON `
    -DCMAKE_TOOLCHAIN_FILE=C:\vcpkg\scripts\buildsystems\vcpkg.cmake `
    -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build-cuda --parallel

# Vulkan: stock ggml (the patches are applied for CUDA and CPU builds). ggml-vulkan requires the
# SPIRV-Headers CMake package; the Vulkan SDK ships it under Lib\cmake.
cmake -S . -B build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DGGML_VULKAN=ON -DNEMO_SPEECH_GGML_PATCHED=OFF `
    -DSPIRV-Headers_DIR="$env:VULKAN_SDK\Lib\cmake\SPIRV-Headers" `
    -DNEMO_SPEECH_BUILD_GRPC=ON `
    -DCMAKE_TOOLCHAIN_FILE=C:\vcpkg\scripts\buildsystems\vcpkg.cmake `
    -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build-vulkan --parallel
```

### Windows-specific build behavior

- **The cuBLAS shim is optional.** Pass `-CublasShim` to the build driver for an
  app-local `cublas64_<major>.dll` that avoids shipping cuBLAS and cuBLASLt. Without
  it, `package-release.ps1` bundles the toolkit's cuBLAS and cuBLASLt for the target
  architecture (the release archives do).
- **CUDA and CPU builds apply the patches.** A Vulkan build uses stock ggml;
  pass `-DNEMO_SPEECH_GGML_PATCHED=OFF` (the build driver does this).
- Dependent DLLs must be next to the executable or on `PATH`. Ninja places them
  together in `build-<backend>\bin`.
- Flashlight builds install the replaceable `kenlm.dll` alongside the runtime
  libraries.

### Backend status

| Backend | ASR | TTS | NMT |
|---|---|---|---|
| **CPU** | ✅ Supported | ✅ Supported | ✅ Supported |
| **CUDA** | ✅ Supported | ✅ Supported | ✅ Supported |
| **Vulkan** | ✅ Supported | ✅ Supported | ✅ Supported |

Use the unified `nemo-speech` CLI for local ASR, NMT, and TTS commands; see
the [CLI guide](../cli.md). Stock Riva clients work against `riva_server` when
the build includes `-Grpc`. A CPU-only build selects the CPU automatically, or
you can pass `--device cpu` explicitly.

**Vulkan graph optimization.** The runtime disables ggml-vulkan graph
optimization because it is incompatible with the persistent caches used by
streaming ASR. An explicit user value for `GGML_VK_DISABLE_GRAPH_OPTIMIZE`
takes precedence; enabling the pass can produce incorrect streaming output.

### Optional features (flashlight, ITN)

| Feature (CMake flag) | Windows status |
|---|---|
| **Flashlight** (`-DNEMO_SPEECH_WITH_FLASHLIGHT=ON`) | ✅ Builds replaceable `kenlm.dll`; SentencePiece and compression libraries are provisioned automatically. |
| **ITN/TN** (`-DNEMO_SPEECH_WITH_NORM=ON`) | ❌ Not supported on Windows. Requires the OpenFST 1.8 / Sparrowhawk WFST stack, which `scripts/build_itn_deps.sh` builds via Linux autotools (neither is in vcpkg). |

## Next steps

Model conversion and runtime commands are platform-neutral. Continue with:

- [Model conversion](../model-conversion.md)
- [CLI workflows](../cli.md)
- [Server configuration](../server.md)
- [Client integration](../clients.md)

> **Run-time PATH:** CUDA build-tree binaries need the CUDA Toolkit `bin` on
> `PATH`. Installed packages place the project DLLs and Visual C++ runtime next
> to the executable.
