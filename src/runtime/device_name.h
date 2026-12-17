// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Device names of the CLI and the Python package (auto, cpu, cuda[:N], metal, vulkan[:N],
// gpu[:N]) as the GPU index of the engine configs: -1 is the CPU.
#pragma once

#include <cerrno>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "nemo_speech_build_info.h"  // generated: the GPU backends of this build

namespace nemo_speech::runtime {

inline constexpr bool kHasGpuBackend =
    NEMO_SPEECH_BUILD_CUDA || NEMO_SPEECH_BUILD_METAL || NEMO_SPEECH_BUILD_VULKAN;

// "auto": the first GPU when the build has a GPU backend, else the CPU.
inline int
default_gpu_index() {
    return kHasGpuBackend ? 0 : -1;
}

// Throws std::invalid_argument naming `option` for an unknown name, an index outside 0-1024, or
// a backend this build lacks.
inline int
parse_device(const std::string& value, const std::string& option = "--device") {
    if (value == "auto")
        return default_gpu_index();
    if (value == "cpu")
        return -1;

    const auto parse_index = [&] {
        const auto colon = value.find(':');
        if (colon == std::string::npos)
            return 0;
        const std::string digits = value.substr(colon + 1);
        char* end = nullptr;
        errno = 0;
        const long parsed = std::strtol(digits.c_str(), &end, 10);
        if (errno != 0 || end == digits.c_str() || *end != '\0' || parsed < 0 || parsed > 1024)
            throw std::invalid_argument(option + " must be an integer from 0 to 1024");
        return static_cast<int>(parsed);
    };
    const auto require = [&](bool built, const char* backend) {
        if (!built)
            throw std::invalid_argument(
                option + " requested " + backend + ", but this build has no " + backend +
                " backend");
    };
    if (value == "cuda" || value.rfind("cuda:", 0) == 0) {
        require(NEMO_SPEECH_BUILD_CUDA, "CUDA");
        return parse_index();
    }
    if (value == "metal") {
        require(NEMO_SPEECH_BUILD_METAL, "Metal");
        return 0;
    }
    if (value == "vulkan" || value.rfind("vulkan:", 0) == 0) {
        require(NEMO_SPEECH_BUILD_VULKAN, "Vulkan");
        return parse_index();
    }
    if (value == "gpu" || value.rfind("gpu:", 0) == 0) {
        if (!kHasGpuBackend)
            throw std::invalid_argument(option + " requested a GPU, but this is a CPU-only build");
        return parse_index();
    }
    throw std::invalid_argument(
        option + " must be auto, cpu, cuda[:N], metal, vulkan[:N], or gpu[:N]");
}

}  // namespace nemo_speech::runtime
