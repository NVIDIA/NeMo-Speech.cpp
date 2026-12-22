// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Shared llama.cpp process-wide initialization for the S2S backbones.
//
// llama_backend_init() must run exactly once per process before any model
// load; both LLMBackbone and EarTTSBackbone call ensure_llama_backend() from
// their constructors. llama_backend_free() is registered with atexit.
#pragma once

#include <cstdlib>
#include <mutex>
#include <string>

#include "llama.h"
#include "model_logging.h"

namespace nemo_speech::s2s {

inline void
configure_llama_logging(bool verbose) {
    common::ensure_ggml_logging(verbose);
    llama_log_set(common::model_log_callback, nullptr);
}

inline void
ensure_llama_backend() {
    static std::once_flag flag;
    std::call_once(flag, [] {
        llama_backend_init();
        std::atexit(llama_backend_free);
    });
}

// Load a backbone GGUF onto `gpu` alone, the device the rest of the pipeline uses (nullptr = the
// CPU). By default llama.cpp splits the layers over every GPU of the host. nullptr on failure.
inline llama_model*
load_backbone_model(const std::string& gguf_path, ggml_backend_dev_t gpu) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devices[2] = {gpu, nullptr};  // null-terminated; llama.cpp copies it
    mp.n_gpu_layers = gpu ? 999 : 0;
    if (gpu) {
        mp.devices = devices;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.main_gpu = 0;
    }
    return llama_model_load_from_file(gguf_path.c_str(), mp);
}

}  // namespace nemo_speech::s2s
