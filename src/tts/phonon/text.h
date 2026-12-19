// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Phonon text planning, ported from xn-ptts (ptts/src/plan.rs and tts_model.rs; MIT OR
// Apache-2.0): normalize, split into sentence-aligned chunks of at most 50 tokens, cut chunks
// longer than 200 tokens, and derive each chunk's frame budget and post-EOS frame count.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "phonon/tokenizer.h"

namespace nemo_speech::tts::phonon {

constexpr int kMaxTokensPerChunk = 50;
constexpr int kMaxFitTokens = 200;

struct ChunkPlan {
    std::string text;
    std::vector<int32_t> tokens;
    int frames_after_eos = 1;
    int frame_budget = 0;
};

// Trim, collapse whitespace, capitalize the first letter, end with '.' after an alphanumeric.
// Returns the prepared text and frames_after_eos (3 for <= 4 words, else 1).
std::pair<std::string, int> prepare_text_prompt(const std::string& text);

int frame_budget(size_t num_tokens, double frame_rate);

// Post-EOS countdown, as the reference's EosPolicy: after the first EOS frame, `after` more frames.
struct EosPolicy {
    int after;
    int countdown = -1;
    bool should_stop(bool is_eos) {
        if (is_eos && countdown < 0)
            countdown = after;
        if (countdown < 0)
            return false;
        if (countdown == 0)
            return true;
        --countdown;
        return false;
    }
};

std::vector<std::string> split_into_best_sentences(
    const UnigramTokenizer& tok, const std::string& text, int max_tokens);

// `lang` is a language code ("en", ...) or "none" to skip normalization.
std::vector<ChunkPlan> plan_chunks(
    const UnigramTokenizer& tok, const std::string& text, const std::string& lang,
    double frame_rate, int max_tokens = kMaxTokensPerChunk, int fit_tokens = kMaxFitTokens);

}  // namespace nemo_speech::tts::phonon
