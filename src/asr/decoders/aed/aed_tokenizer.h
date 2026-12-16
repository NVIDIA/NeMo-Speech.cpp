// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Canary's aggregate tokenizer (NeMo CanaryTokenizer): one SentencePiece vocabulary per
// sub-tokenizer (special tokens first, then one per language) concatenated into one id space.
// Decoding only: the decoder emits ids; prompts are built from special tokens (aed_prompt.h).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nemo_speech::asr {

// A word with its time span (seconds), from Canary's timestamp tokens.
struct AedWord {
    std::string word;
    double start = 0.0;
    double end = 0.0;
};

class AedTokenizer {
   public:
    AedTokenizer() = default;
    // pieces: the concatenated vocabulary; langs/offsets: sub-tokenizer names and first ids
    // (langs[0] is the special-token tokenizer).
    AedTokenizer(
        std::vector<std::string> pieces, std::vector<std::string> langs,
        std::vector<int32_t> offsets);

    int size() const { return static_cast<int>(pieces_.size()); }
    const std::string& piece(int id) const { return pieces_.at(static_cast<size_t>(id)); }
    const std::vector<std::string>& langs() const { return langs_; }
    const std::vector<int32_t>& offsets() const { return offsets_; }
    // Id of a special-token piece such as "<|en|>" (-1 when absent).
    int special(const std::string& piece) const;

    // Decode text pieces with '▁' as a space, skipping control and timestamp tokens.
    std::string text(const std::vector<int32_t>& ids) const;
    // NeMo's AED timestamp post-processing: words between frame-offset tokens "<|s|>w<|e|>" get
    // [s, e] * frame_sec; the text becomes the words joined by spaces. Without timestamp tokens
    // the text is text(ids) and words stays empty.
    std::string text_with_timestamps(
        const std::vector<int32_t>& ids, double frame_sec, double offset_sec,
        std::vector<AedWord>& words) const;

   private:
    std::string raw(const std::vector<int32_t>& ids, bool keep_timestamps) const;

    std::vector<std::string> pieces_;
    std::vector<std::string> langs_;
    std::vector<int32_t> offsets_;
    std::unordered_map<std::string, int> special_;
};

}  // namespace nemo_speech::asr
