// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "vad_endpointer.h"

namespace nemo_speech::asr {

bool
VadEndpointer::poll(double now_ms, double last_speech_ms) {
    // Speech advanced since the last poll -> (re)arm so the next silence run
    // can fire again. This is the latch that limits a long pause to one EOU.
    if (last_speech_ms > last_speech_ms_) {
        last_speech_ms_ = last_speech_ms;
        armed_ = true;
        speech_seen_ = true;
    }
    if (forced_) {
        forced_ = false;
        armed_ = false;
        return true;
    }
    // Effectiveness bookkeeping (diagnostic only; never changes a decision).
    // observed_gap_ms_ is the largest trailing-silence run the signal ever
    // produced, which is what tells "never came close to the threshold" apart
    // from "fired". The inert verdict itself is a pure query over these
    // counters (see ineffective()) so it can never contradict eou_fires_.
    polled_ms_ = std::max(polled_ms_, now_ms);
    if (cfg_.enable)
        observed_gap_ms_ = std::max(observed_gap_ms_, now_ms - last_speech_ms_);
    if (!cfg_.enable || !armed_)
        return false;
    if (now_ms - last_speech_ms_ >= stop_history_eou_ms()) {
        armed_ = false;  // latch until speech resumes
        ++eou_fires_;
        return true;
    }
    return false;
}

void
VadEndpointer::observe(double now_ms, double last_speech_ms) {
    if (last_speech_ms > last_speech_ms_) {
        last_speech_ms_ = last_speech_ms;
        speech_seen_ = true;
    }
    polled_ms_ = std::max(polled_ms_, now_ms);
    if (cfg_.enable)
        observed_gap_ms_ = std::max(observed_gap_ms_, now_ms - last_speech_ms_);
}

void
VadEndpointer::reset() {
    last_speech_ms_ = 0.0;
    armed_ = false;
    forced_ = false;
    eou_fires_ = 0;
    observed_gap_ms_ = 0.0;
    polled_ms_ = 0.0;
    speech_seen_ = false;
}

}  // namespace nemo_speech::asr
