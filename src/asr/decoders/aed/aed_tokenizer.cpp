// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "aed_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <regex>
#include <stdexcept>

namespace nemo_speech::asr {

namespace {

constexpr const char* kWordBoundary = "\xE2\x96\x81";  // U+2581, SentencePiece's space

std::string
strip(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

bool
parse_frame(const std::ssub_match& tag, int& frame) {
    const char* first = &*tag.first;  // the timestamp regex guarantees at least one digit
    const char* last = first + tag.length();
    const auto result = std::from_chars(first, last, frame);
    return result.ec == std::errc{} && result.ptr == last;
}

}  // namespace

AedTokenizer::AedTokenizer(
    std::vector<std::string> pieces, std::vector<std::string> langs, std::vector<int32_t> offsets)
    : pieces_(std::move(pieces)), langs_(std::move(langs)), offsets_(std::move(offsets)) {
    if (langs_.empty() || langs_.size() != offsets_.size() || offsets_[0] != 0) {
        throw std::runtime_error("AED tokenizer: inconsistent sub-tokenizer offsets");
    }
    const int special_end = offsets_.size() > 1 ? offsets_[1] : static_cast<int>(pieces_.size());
    for (int i = 0; i < special_end && i < static_cast<int>(pieces_.size()); ++i) {
        special_.emplace(pieces_[static_cast<size_t>(i)], i);
    }
}

int
AedTokenizer::special(const std::string& piece) const {
    auto it = special_.find(piece);
    return it == special_.end() ? -1 : it->second;
}

std::string
AedTokenizer::raw(const std::vector<int32_t>& ids, bool keep_timestamps) const {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || id >= size()) {
            continue;
        }
        const std::string& p = pieces_[static_cast<size_t>(id)];
        // Prompt/control tags are never text. Keep numeric tags only for word alignment.
        if (p.size() > 4 && p.compare(0, 2, "<|") == 0 && p.compare(p.size() - 2, 2, "|>") == 0) {
            if (!keep_timestamps || !std::all_of(p.begin() + 2, p.end() - 2, [](char c) {
                    return c >= '0' && c <= '9';
                })) {
                continue;
            }
        }
        for (size_t i = 0; i < p.size();) {
            if (p.compare(i, 3, kWordBoundary) == 0) {
                out += ' ';
                i += 3;
            } else {
                out += p[i++];
            }
        }
    }
    return out;
}

std::string
AedTokenizer::text(const std::vector<int32_t>& ids) const {
    return strip(raw(ids, false));
}

std::string
AedTokenizer::text_with_timestamps(
    const std::vector<int32_t>& ids, double frame_sec, double offset_sec,
    std::vector<AedWord>& words) const {
    words.clear();
    const std::string decoded = strip(raw(ids, true));
    static const std::regex pair(R"(<\|(\d+)\|>(.*?)<\|(\d+)\|>)");
    auto it = std::sregex_iterator(decoded.begin(), decoded.end(), pair);
    const auto end = std::sregex_iterator();
    if (it == end) {
        return text(ids);
    }
    std::string joined;
    for (; it != end; ++it) {
        const std::string content = strip((*it)[2].str());
        if (content.empty()) {
            continue;
        }
        int start = 0, end_frame = 0;
        if (!parse_frame((*it)[1], start) || !parse_frame((*it)[3], end_frame)) {
            words.clear();
            return text(ids);
        }
        AedWord w;
        w.word = content;
        w.start = offset_sec + start * frame_sec;
        w.end = offset_sec + end_frame * frame_sec;
        words.push_back(w);
        if (!joined.empty())
            joined += ' ';
        joined += content;
    }
    return joined;
}

}  // namespace nemo_speech::asr
