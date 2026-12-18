// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>

namespace nemo_speech::text {

// Match the next timed word against the transcript without changing its formatting.
// Punctuation models may change ASCII casing, but the word must otherwise match.
inline bool
match_transcript_word(std::string_view text, std::string_view word, size_t& start) {
    while (start < text.size() && std::isspace(static_cast<unsigned char>(text[start]))) ++start;
    if (word.empty() || word.size() > text.size() - start)
        return false;
    auto lower = [](unsigned char ch) { return ch >= 'A' && ch <= 'Z' ? ch + ('a' - 'A') : ch; };
    return std::equal(
        word.begin(), word.end(), text.begin() + start,
        [&](unsigned char a, unsigned char b) { return lower(a) == lower(b); });
}

// Insert a suffix at a known word, leaving the transcript intact if its word
// boundaries cannot be matched safely.
template <typename Iterator, typename Spelling>
void
insert_transcript_suffix(
    std::string& text, Iterator first, Iterator target, Spelling spell, std::string_view suffix) {
    size_t cursor = 0;
    for (auto at = first;; ++at) {
        const std::string_view word = spell(*at);
        if (!match_transcript_word(text, word, cursor))
            return;
        cursor += word.size();
        if (at == target) {
            text.insert(cursor, suffix);
            return;
        }
    }
}

}  // namespace nemo_speech::text
