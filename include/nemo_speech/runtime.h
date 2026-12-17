// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// nemo-speech: stable C ABI for process-wide runtime queries.
//
// Stateless queries over the compute devices ggml registered in this process and
// over the options this build was compiled with. Every C ABI library (ASR and
// diarization, TTS, NMT) exports these functions, so linking or loading any one
// of them is enough; all of them answer identically.
//
// Compatibility (v1):
//   - Exported symbols: nemo_speech_device_* and nemo_speech_build_info.
//   - Structs are append-only and start with `size`; a function writes only the
//     fields the caller's `size` covers.
//   - Enum values are append-only.
#ifndef NEMO_SPEECH_RUNTIME_H
#define NEMO_SPEECH_RUNTIME_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Each C ABI library compiles these functions in and exports them, so on Windows
// every one of those DLLs defines NEMO_SPEECH_RUNTIME_BUILD and exports them; an
// application resolves them from whichever import library it links first.
#if defined(_WIN32)
#if defined(NEMO_SPEECH_RUNTIME_BUILD)
#define NEMO_SPEECH_RUNTIME_API __declspec(dllexport)
#else
#define NEMO_SPEECH_RUNTIME_API __declspec(dllimport)
#endif
#else
#define NEMO_SPEECH_RUNTIME_API __attribute__((visibility("default")))
#endif

typedef enum nemo_speech_device_type {
    NEMO_SPEECH_DEVICE_CPU = 0,
    NEMO_SPEECH_DEVICE_GPU = 1,    // discrete GPU (CUDA, Vulkan, Metal, ...)
    NEMO_SPEECH_DEVICE_IGPU = 2,   // integrated GPU sharing host memory
    NEMO_SPEECH_DEVICE_ACCEL = 3,  // CPU-side accelerator (e.g. BLAS); not selectable
} nemo_speech_device_type;

typedef struct nemo_speech_device_info {
    size_t size;
    // ggml device name and description (e.g. "CUDA0", "NVIDIA RTX 6000 Ada").
    // Static strings owned by the library; valid for the life of the process.
    const char* name;
    const char* description;
    nemo_speech_device_type type;
    // The value to pass as `backend.gpu` / `gpu` in the ASR, diarization and NMT
    // configs to run on this device: the ordinal of this device among the GPU
    // and IGPU devices, in enumeration order. -1 for CPU and ACCEL devices (pass
    // -1 for CPU). TTS has no device index: it uses the first GPU (or the CPU
    // with the tts.magpie-cpu / tts.codec-cpu keys).
    int32_t gpu_index;
    // Bytes, sampled when nemo_speech_device_get_info is called; both 0 when the device cannot
    // be queried (e.g. a GPU that another process holds in exclusive-process mode).
    uint64_t memory_free;
    uint64_t memory_total;
} nemo_speech_device_info;

// Device enumeration leaves the calling thread's current CUDA device as it was.

// Number of compute devices visible to this process (at least 1: the CPU).
NEMO_SPEECH_RUNTIME_API size_t nemo_speech_device_count(void);

// Describe device i (0 <= i < nemo_speech_device_count()). Set out->size to
// sizeof(*out) first. Returns false for an out-of-range index, a NULL `out`, or
// an `out->size` smaller than sizeof(size_t).
NEMO_SPEECH_RUNTIME_API bool nemo_speech_device_get_info(size_t i, nemo_speech_device_info* out);

// A JSON object describing this build, e.g.
//   {"version": "1.2.0",
//    "components": {"asr": true, "diarization": true, "tts": true, "nmt": false,
//                   "speechlm": false, "s2s": false},
//    "backends": {"cpu": true, "cuda": true, "vulkan": false, "metal": false,
//                 "blas": false},
//    "ggml_patched": true, "flashlight": false, "text_normalization": false,
//    "tts_ja": false, "tts_zh": false}
// Keys are append-only. Static storage; valid for the life of the process.
NEMO_SPEECH_RUNTIME_API const char* nemo_speech_build_info(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NEMO_SPEECH_RUNTIME_H
