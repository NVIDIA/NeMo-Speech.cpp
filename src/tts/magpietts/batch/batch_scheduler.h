// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// MagpieTTS rows of the shared in-flight batching scheduler (src/batching/scheduler.h, see
// docs/development/batching.md).
//
// The scheduler only sees IMagpieBatchRequest and IMagpieBatchBackend; the model-backed
// implementations live in batch_backend.* and in magpietts.cpp (the request adapter). A request's
// segments are its text chunks.
#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "batch_config.h"
#include "batching/scheduler.h"
#include "model.h"

namespace nemo_speech::tts {

// What a request feeds into one decoder step (or its text chunk's prefill).
struct MagpieBatchRowInput {
    // Decode steps: stacked codes of the previous frame.
    std::vector<int32_t> tokens;
    // Text rows of the current chunk, its attention prior (or nullptr) and whether the step
    // must return the cross-attention alignment.
    int text_len = 0;
    const std::vector<float>* prior = nullptr;
    bool collect_alignment = false;
    // Sampling.
    float temperature = 0.6f;
    float cfg_scale = 2.5f;
    int top_k = 80;
    bool forbid_eos = false;
    uint64_t seed = 0;
    int frame_index = 0;  // decoder frame index (counter-based samplers)
    std::mt19937* rng = nullptr;
    // Prefill (the first step of a text chunk): the encoded text and the speaker.
    const std::vector<float>* text_cond = nullptr;
    const magpietts_backend_tensor* text_cond_device = nullptr;
    // When the request deferred its text encoder to the prefill: the encoder's input tokens.
    const std::vector<int32_t>* text_tokens = nullptr;
    int speaker = 0;
};

// What a step produced for a request.
struct MagpieBatchRowOutput {
    std::vector<int32_t> codes;    // sampled stacked codes
    std::vector<int32_t> argmax;   // greedy stacked codes
    std::vector<float> alignment;  // when collected: mean cross-attention over the text rows
};

struct MagpieBatchTraits {
    using RowInput = MagpieBatchRowInput;
    using RowOutput = MagpieBatchRowOutput;
    static const char* name() { return "magpietts"; }
};

using IMagpieBatchRequest = batching::IRequest<MagpieBatchTraits>;
using IMagpieBatchBackend = batching::IBackend<MagpieBatchTraits>;
using MagpieBatchStats = batching::Stats;

class MagpieBatchScheduler : public batching::Scheduler<MagpieBatchTraits> {
   public:
    MagpieBatchScheduler(IMagpieBatchBackend& backend, const MagpieBatchConfig& config)
        : batching::Scheduler<MagpieBatchTraits>(backend, config.schedulerConfig()) {}
};

}  // namespace nemo_speech::tts
