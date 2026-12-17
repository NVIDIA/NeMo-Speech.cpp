// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// C ABI implementation of nemo_speech/runtime.h. Compiled into every C ABI
// library (nemo_speech_asr_c, nemo_speech_tts, nemo_speech_nmt_c); the answers
// come from ggml's process-global backend registry and from one generated build
// header, so every library reports the same devices and the same build.
#include <algorithm>
#include <cstring>

#include "ggml-backend.h"
#include "ggml/runtime.h"  // ggml_runtime::load_dynamic_backends, gpu_ordinal
#include "nemo_speech/runtime.h"
#include "nemo_speech_build_info.h"  // generated: NEMO_SPEECH_BUILD_INFO_JSON
#if defined(GGML_USE_CUDA)
#include <cuda_runtime_api.h>
#endif

namespace {

// Building ggml's backend registry (ggml_cuda_init makes each GPU current in turn when
// GGML_CUDA_P2P is set) and querying a CUDA device's memory switch the calling thread's CUDA
// device; put the caller's device back so enumerating devices leaves the thread where it was.
class CudaDeviceRestore {
   public:
    CudaDeviceRestore() {
#if defined(GGML_USE_CUDA)
        if (cudaGetDevice(&device_) != cudaSuccess) {
            device_ = -1;
            (void)cudaGetLastError();
        }
#endif
    }
    ~CudaDeviceRestore() {
#if defined(GGML_USE_CUDA)
        // Only when it changed: setting a device initializes its context.
        int current = -1;
        if (device_ < 0 || (cudaGetDevice(&current) == cudaSuccess && current == device_))
            return;
        if (cudaSetDevice(device_) != cudaSuccess)
            (void)cudaGetLastError();
#endif
    }
    CudaDeviceRestore(const CudaDeviceRestore&) = delete;
    CudaDeviceRestore& operator=(const CudaDeviceRestore&) = delete;

#if defined(GGML_USE_CUDA)
   private:
    int device_ = -1;
#endif
};

// The number of devices in ggml's backend registry. Every entry point reaches the registry
// through here first, so the registry is built with the caller's CUDA device kept.
size_t
registered_device_count() {
    CudaDeviceRestore restore_device;
    ggml_runtime::load_dynamic_backends();
    return ggml_backend_dev_count();
}

#if defined(GGML_USE_CUDA)
// Makes the CUDA device behind ggml's CUDA device `dev` current on the calling thread; false, with
// the error cleared, when it cannot be (a GPU that another process holds in exclusive-process
// mode, or out of memory for a context). ggml numbers its CUDA devices as the runtime does, except
// that GGML_CUDA_DEVICES (multi-GPU emulation) maps ggml device i to runtime device i % count.
bool
make_cuda_device_current(ggml_backend_reg_t reg, ggml_backend_dev_t dev) {
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
            if (ggml_backend_reg_dev_get(reg, i) == dev &&
                cudaSetDevice(static_cast<int>(i % static_cast<size_t>(count))) == cudaSuccess)
                return true;
        }
    }
    (void)cudaGetLastError();
    return false;
}
#endif

// Free and total memory of `dev`; 0 and 0 when it cannot be queried. ggml's CUDA query makes the
// device current with CUDA_CHECK(cudaSetDevice), which aborts the process when that fails, so a
// CUDA device is made current here first. The caller restores its CUDA device.
void
device_memory(ggml_backend_dev_t dev, size_t* free_bytes, size_t* total_bytes) {
    *free_bytes = 0;
    *total_bytes = 0;
#if defined(GGML_USE_CUDA)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg && std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 &&
        !make_cuda_device_current(reg, dev))
        return;
#endif
    ggml_backend_dev_memory(dev, free_bytes, total_bytes);
}

nemo_speech_device_type
to_device_type(enum ggml_backend_dev_type type) {
    switch (type) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:
            return NEMO_SPEECH_DEVICE_CPU;
        case GGML_BACKEND_DEVICE_TYPE_GPU:
            return NEMO_SPEECH_DEVICE_GPU;
        case GGML_BACKEND_DEVICE_TYPE_IGPU:
            return NEMO_SPEECH_DEVICE_IGPU;
        default:
            return NEMO_SPEECH_DEVICE_ACCEL;
    }
}

}  // namespace

extern "C" {

size_t
nemo_speech_device_count(void) {
    try {
        return registered_device_count();
    }
    catch (...) {
        return 0;
    }
}

bool
nemo_speech_device_get_info(size_t i, nemo_speech_device_info* out) {
    if (!out || out->size < sizeof(size_t))
        return false;
    try {
        if (i >= registered_device_count())
            return false;
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);

        // The ordinal BackendManager uses for gpu_device_idx; -1 for other devices.
        const int32_t gpu_index = ggml_runtime::gpu_ordinal(dev);

        size_t free_bytes = 0, total_bytes = 0;
        {
            CudaDeviceRestore restore_device;
            device_memory(dev, &free_bytes, &total_bytes);
        }

        nemo_speech_device_info info;
        std::memset(&info, 0, sizeof(info));
        info.size = sizeof(info);
        const char* name = ggml_backend_dev_name(dev);
        const char* description = ggml_backend_dev_description(dev);
        info.name = name ? name : "";
        info.description = description ? description : "";
        info.type = to_device_type(type);
        info.gpu_index = gpu_index;
        info.memory_free = free_bytes;
        info.memory_total = total_bytes;

        const size_t caller_size = out->size;
        std::memcpy(out, &info, std::min(caller_size, sizeof(info)));
        out->size = caller_size;
        return true;
    }
    catch (...) {
        return false;
    }
}

const char*
nemo_speech_build_info(void) {
    return NEMO_SPEECH_BUILD_INFO_JSON;
}

}  // extern "C"
