// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// AsrRunner for Canary (AED). Canary decodes whole utterances, so the runner buffers the audio and
// produces one final result in finalize(); step() never emits interim results (streaming requests
// get their transcript when the stream ends). Decoding goes through AedModel::recognize: the
// in-flight batching engine when batching is enabled, serially otherwise.
#pragma once

#include <string>
#include <vector>

#include "aed_model.h"
#include "runner.h"

namespace nemo_speech::asr {

class AedRunner final : public AsrRunner {
   public:
    explicit AedRunner(AedModel* model) : model_(model) {}

    void feed_audio(const float* samples, size_t n_samples) override;
    StreamingUpdate step() override;
    StreamingUpdate finalize() override;
    void reset() override;
    std::vector<std::string> detected_languages() const override;
    void set_request_options(const AsrRequestOptions& opts) override { opts_ = opts; }

   private:
    AedModel* model_;
    AsrRequestOptions opts_;
    std::vector<float> audio_;
    std::string language_;
};

}  // namespace nemo_speech::asr
