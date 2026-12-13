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
#include <stdexcept>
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

// Use the exact device already selected by the perception backend. An explicit
// empty device list prevents automatic offload on GPU-capable CPU deployments.
inline llama_model*
load_backbone(const std::string& path, ggml_backend_dev_t device) {
    ensure_llama_backend();
    ggml_backend_dev_t devices[] = {device, nullptr};
    auto params = llama_model_default_params();
    params.devices = devices;
    params.split_mode = LLAMA_SPLIT_MODE_NONE;
    params.main_gpu = 0;
    params.n_gpu_layers = device ? 999 : 0;
    auto* model = llama_model_load_from_file(path.c_str(), params);
    if (model && (llama_model_n_embd_inp(model) != llama_model_n_embd(model) ||
                  llama_model_n_embd_out(model) != llama_model_n_embd(model))) {
        llama_model_free(model);
        throw std::invalid_argument("S2S backbone requires equal input and output widths");
    }
    return model;
}

}  // namespace nemo_speech::s2s
