// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "conversation_input.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nemo_speech::s2s {

int16_t
to_pcm16(float sample) {
    if (!std::isfinite(sample))
        return 0;
    const double scaled = std::clamp(static_cast<double>(sample) * 32768.0, -32768.0, 32767.0);
    return static_cast<int16_t>(std::trunc(scaled));
}

ConversationInput::ConversationInput(VoiceChat& voicechat, int input_rate)
    : voicechat_(voicechat), step_samples_(static_cast<size_t>(voicechat.samples_per_step())),
      resampler_(input_rate, voicechat.input_sample_rate()) {}

void
ConversationInput::set_input_rate(int input_rate) {
    if (started_)
        throw std::logic_error("the input sample rate cannot change once audio was pushed");
    resampler_ = audio::AudioResampler(input_rate, voicechat_.input_sample_rate());
}

void
ConversationInput::append(const std::vector<float>& samples) {
    if (head_ != 0) {  // drop the stepped samples before the buffer grows
        samples_.erase(samples_.begin(), samples_.begin() + static_cast<std::ptrdiff_t>(head_));
        head_ = 0;
    }
    samples_.reserve(samples_.size() + samples.size());
    for (const float sample : samples)
        samples_.push_back(static_cast<float>(to_pcm16(sample)) / 32768.0f);
}

void
ConversationInput::push(const float* samples, size_t count) {
    if (finished_)
        throw std::logic_error("audio pushed after the conversation input finished");
    if (count == 0)
        return;
    started_ = true;
    converted_.clear();
    resampler_.process(samples, count, &converted_);
    append(converted_);
}

void
ConversationInput::finish() {
    if (finished_)
        return;
    converted_.clear();
    resampler_.finish(&converted_);
    append(converted_);
    if (const size_t partial = buffered() % step_samples_; partial != 0)
        samples_.resize(samples_.size() + step_samples_ - partial, 0.0f);
    finished_ = true;
}

S2SChunkResult
ConversationInput::step(S2SStream& stream) {
    if (!step_ready())
        throw std::logic_error("less than one model step of audio is buffered");
    static const std::string kNoResponse;
    const std::string& response =
        function_responses_.empty() ? kNoResponse : function_responses_.front();
    S2SChunkResult result = voicechat_.process_chunk(
        stream, samples_.data() + head_, static_cast<int>(step_samples_), response);
    head_ += step_samples_;
    if (!function_responses_.empty())
        function_responses_.pop_front();
    return result;
}

}  // namespace nemo_speech::s2s
