// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdexcept>
#include <string>

#include "ggml-backend.h"

namespace nemo_speech::common {

// Use the same GPU + iGPU ordinal order as BackendManager, skipping CPU and
// auxiliary backends. Explicit ordinals must never silently fall back to CPU.
inline ggml_backend_dev_t
gpu_device(int index) {
    int ordinal = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto* device = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(device);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU)
            continue;
        if (index == ordinal++)
            return device;
    }
    throw std::invalid_argument("GPU device index unavailable: " + std::to_string(index));
}

// The legacy automatic TTS policy prefers discrete GPUs, then integrated
// GPUs, then CPU. Only that policy permits fallback after GPU init failure.
inline ggml_backend_t
init_backend(bool force_cpu, int gpu_index) {
    if (!force_cpu) {
        if (gpu_index >= 0)
            return ggml_backend_dev_init(gpu_device(gpu_index), nullptr);
        if (auto* backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr))
            return backend;
        if (auto* backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr))
            return backend;
    }
    return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
}

}  // namespace nemo_speech::common
