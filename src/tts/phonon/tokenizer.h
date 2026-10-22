// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Unigram tokenizer for Phonon checkpoints. Reproduces the Hugging Face `tokenizers` pipeline the
// reference runtime uses (tokenizer.json): Prepend("▁") normalizer, Metaspace pre-tokenizer
// (replace spaces with "▁", split before each "▁"), Unigram Viterbi with byte fallback; decoding
// is Metaspace + ByteFallback + Fuse.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nemo_speech::tts::phonon {

class UnigramTokenizer {
   public:
    UnigramTokenizer() = default;
    UnigramTokenizer(
        std::vector<std::string> pieces, std::vector<float> scores, int32_t unk_id,
        bool byte_fallback);

    bool empty() const { return pieces_.empty(); }
    size_t vocab_size() const { return pieces_.size(); }

    std::vector<int32_t> encode(const std::string& text) const;
    // Pieces are joined with "▁" read as a space; the first token's leading space is dropped.
    std::string decode(const std::vector<int32_t>& ids, size_t begin, size_t end) const;

   private:
    void encode_word(const std::string& word, std::vector<int32_t>& out) const;

    std::vector<std::string> pieces_;
    std::vector<float> scores_;
    std::unordered_map<std::string, int32_t> index_;
    int32_t byte_ids_[256] = {};
    int32_t unk_id_ = 0;
    bool byte_fallback_ = false;
    float unk_score_ = 0.0f;
    size_t max_piece_bytes_ = 0;
};

}  // namespace nemo_speech::tts::phonon
