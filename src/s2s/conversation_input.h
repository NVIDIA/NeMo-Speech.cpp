// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The model input of one VoiceChat conversation, shared by the realtime server and the C ABI.
// Client audio is resampled to the model rate, quantized to the PCM16 grid the realtime protocol
// carries, and buffered into model steps; the end of the input pads the last partial step with
// silence. Tool responses queue until the next step takes one. Transport framing and output
// ownership stay with the callers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <utility>
#include <vector>

#include "audio_resampler.h"
#include "voicechat.h"

namespace nemo_speech::s2s {

// `sample` as PCM16: scaled by 32768, clamped, truncated toward zero; 0 when not finite.
int16_t to_pcm16(float sample);

class ConversationInput {
   public:
    // `input_rate` is the client's audio rate (8000-96000 Hz). The VoiceChat must outlive this.
    ConversationInput(VoiceChat& voicechat, int input_rate);

    int input_rate() const { return resampler_.input_rate(); }
    // Change the client rate; only before the first push().
    void set_input_rate(int input_rate);
    // Audio was pushed.
    bool started() const { return started_; }

    // Buffer client audio (no inference); not after finish().
    void push(const float* samples, size_t count);
    // The input is complete: flush the resampler and pad the buffered tail to a whole step.
    void finish();
    bool finished() const { return finished_; }

    // A whole model step is buffered.
    bool step_ready() const { return buffered() >= step_samples_; }
    // Run the model on the next buffered step with the oldest queued tool response. Both are
    // consumed only when the step succeeds. Requires step_ready().
    S2SChunkResult step(S2SStream& stream);

    void add_function_response(std::string response) {
        function_responses_.push_back(std::move(response));
    }
    size_t pending_function_responses() const { return function_responses_.size(); }

   private:
    size_t buffered() const { return samples_.size() - head_; }
    void append(const std::vector<float>& samples);

    VoiceChat& voicechat_;
    size_t step_samples_;
    audio::AudioResampler resampler_;
    std::vector<float> converted_;  // resampler output, reused across pushes
    std::vector<float> samples_;    // model-rate samples; those from head_ on are not stepped yet
    size_t head_ = 0;
    std::deque<std::string> function_responses_;
    bool started_ = false;
    bool finished_ = false;
};

}  // namespace nemo_speech::s2s
