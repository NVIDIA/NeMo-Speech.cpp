// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>

#include "json.h"
#include "types.h"

namespace nemo_speech::http {

void update_asr_session(
    const json::Value& update, bool has_diarizer, int& rate, asr::AsrRequestOptions& options);

// One recognition stream, reset when its input buffer is committed or cleared.
struct RealtimeTranscript {
    std::string partial;
    std::string last_text_final;

    json::Value event(const asr::Result& result, const std::string& id, bool word_timings);
};

}  // namespace nemo_speech::http
