// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "aed_runner.h"

#include <cmath>
#include <stdexcept>

namespace nemo_speech::asr {

void
AedRunner::feed_audio(const float* samples, size_t n_samples) {
    audio_.insert(audio_.end(), samples, samples + n_samples);
}

StreamingUpdate
AedRunner::step() {
    StreamingUpdate u;
    u.audio_processed_sec = 0.0f;  // nothing is decoded before the end of the stream
    return u;
}

StreamingUpdate
AedRunner::finalize() {
    StreamingUpdate u;
    u.is_final = true;
    u.audio_processed_sec = static_cast<float>(audio_.size()) / model_->sample_rate();
    if (audio_.empty()) {
        return u;
    }
    AedTask task;
    const std::string requested = aed_base_language(opts_.language_code);
    task.source_lang = requested.empty() || requested == "auto" ? "en" : requested;
    task.target_lang = opts_.target_language.empty() ? task.source_lang : opts_.target_language;
    task.pnc = opts_.enable_automatic_punctuation;
    task.timestamps = opts_.needs_word_timings() && model_->supports_timestamps();
    language_ = aed_base_language(task.target_lang);
    const AedResult r = model_->recognize(audio_.data(), audio_.size(), task);
    if (!r.ok) {
        throw std::invalid_argument(r.error.empty() ? "Canary decoding failed" : r.error);
    }
    u.transcript_so_far = r.text;
    u.new_token_ids.assign(r.ids.begin(), r.ids.end());
    const double frame_ms = model_->ms_per_enc_frame();
    for (const AedWord& w : r.words) {
        WordTiming t;
        t.word = w.word;
        t.start_frame = static_cast<int64_t>(std::llround(w.start * 1000.0 / frame_ms));
        t.end_frame = static_cast<int64_t>(std::llround(w.end * 1000.0 / frame_ms));
        u.words.push_back(t);
    }
    return u;
}

void
AedRunner::reset() {
    audio_.clear();
    language_.clear();
}

std::vector<std::string>
AedRunner::detected_languages() const {
    if (language_.empty())
        return {};
    return {language_};
}

}  // namespace nemo_speech::asr
