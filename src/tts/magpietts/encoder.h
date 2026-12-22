// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <utility>

#include "model.h"

namespace nemo_speech::tts {

class MagpieEncoder {
   public:
    explicit MagpieEncoder(const magpietts_model& model) : model_(model) {}
    MagpieEncoder(magpietts_model&&) = delete;

    bool eval(const std::vector<int32_t>& tokens, int threads, std::vector<float>& out) const;
    // backend/keep_allocr: optional side backend (own stream) and reusable graph allocator for
    // background evaluation (longform chunk prefetch).
    bool evalDevice(
        const std::vector<int32_t>& tokens, int threads, magpietts_backend_tensor& out,
        ggml_backend_t backend = nullptr, ggml_gallocr_t* keep_allocr = nullptr) const;

    ~MagpieEncoder();

   private:
    // One prebuilt graph per (backend, padded length): its node addresses stay fixed, so the
    // CUDA backend replays the graph it captured instead of rebuilding and re-capturing it.
    struct CachedGraph;
    CachedGraph* cachedGraph(int n_graph, ggml_backend_t backend) const;

    const magpietts_model& model_;
    mutable std::mutex cache_mutex_;
    mutable std::map<std::pair<ggml_backend_t, int>, std::shared_ptr<CachedGraph>> cache_;
};

}  // namespace nemo_speech::tts
