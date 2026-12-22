// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "phonon/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace nemo_speech::tts::phonon {

namespace {

constexpr const char* kMeta = "\xE2\x96\x81";  // U+2581, "▁"
constexpr size_t kMetaLen = 3;
constexpr float kUnkPenalty = 10.0f;

size_t
utf8_len(unsigned char c) {
    if (c < 0x80)
        return 1;
    if ((c >> 5) == 0x6)
        return 2;
    if ((c >> 4) == 0xE)
        return 3;
    if ((c >> 3) == 0x1E)
        return 4;
    return 1;
}

int
hex_digit(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    return -1;
}

// "<0xAB>" -> 0xAB, else -1.
int
byte_piece_value(const std::string& piece) {
    if (piece.size() != 6 || piece.compare(0, 3, "<0x") != 0 || piece[5] != '>')
        return -1;
    const int hi = hex_digit(piece[3]), lo = hex_digit(piece[4]);
    return hi < 0 || lo < 0 ? -1 : hi * 16 + lo;
}

}  // namespace

UnigramTokenizer::UnigramTokenizer(
    std::vector<std::string> pieces, std::vector<float> scores, int32_t unk_id, bool byte_fallback)
    : pieces_(std::move(pieces)), scores_(std::move(scores)), unk_id_(unk_id),
      byte_fallback_(byte_fallback) {
    if (pieces_.size() != scores_.size() || pieces_.empty()) {
        throw std::runtime_error("phonon tokenizer: pieces and scores do not match");
    }
    if (unk_id_ < 0 || (size_t)unk_id_ >= pieces_.size()) {
        throw std::runtime_error("phonon tokenizer: unk id out of range");
    }
    std::fill(std::begin(byte_ids_), std::end(byte_ids_), -1);
    float min_score = std::numeric_limits<float>::max();
    index_.reserve(pieces_.size() * 2);
    for (size_t i = 0; i < pieces_.size(); ++i) {
        // First occurrence wins, like the reference's token_to_ids map built in vocab order.
        index_.emplace(pieces_[i], (int32_t)i);
        min_score = std::min(min_score, scores_[i]);
        max_piece_bytes_ = std::max(max_piece_bytes_, pieces_[i].size());
        const int b = byte_piece_value(pieces_[i]);
        if (b >= 0 && byte_ids_[b] < 0)
            byte_ids_[b] = (int32_t)i;
    }
    unk_score_ = min_score - kUnkPenalty;
}

void
UnigramTokenizer::encode_word(const std::string& word, std::vector<int32_t>& out) const {
    struct Node {
        float score = 0.0f;
        int32_t start = -1;
        int32_t id = -1;
    };
    const size_t n = word.size();
    std::vector<Node> best(n + 1);
    best[0].start = 0;
    size_t pos = 0;
    while (pos < n) {
        const float base = best[pos].score;
        const size_t mblen = std::min(utf8_len((unsigned char)word[pos]), n - pos);
        bool single = false;
        const size_t max_len = std::min(max_piece_bytes_, n - pos);
        for (size_t len = 1; len <= max_len; ++len) {
            auto it = index_.find(word.substr(pos, len));
            if (it == index_.end())
                continue;
            Node& node = best[pos + len];
            const float cand = scores_[it->second] + base;
            if (node.start < 0 || cand > node.score) {
                node.score = cand;
                node.start = (int32_t)pos;
                node.id = it->second;
            }
            if (len == mblen)
                single = true;
        }
        if (!single) {
            Node& node = best[pos + mblen];
            const float cand = unk_score_ + base;
            if (node.start < 0 || cand > node.score) {
                node.score = cand;
                node.start = (int32_t)pos;
                node.id = unk_id_;
            }
        }
        pos += mblen;
    }
    // Backtrack into (start, end, id) spans.
    std::vector<std::pair<size_t, size_t>> spans;
    std::vector<int32_t> ids;
    for (size_t end = n; end > 0;) {
        const Node& node = best[end];
        spans.emplace_back((size_t)node.start, end);
        ids.push_back(node.id);
        end = (size_t)node.start;
    }
    // Consecutive unknown spans are fused into one (as the reference's Unigram does) before byte
    // fallback, which then emits one byte piece per byte, or a single unknown piece if a byte has
    // no piece.
    for (size_t i = spans.size(); i-- > 0;) {
        if (ids[i] != unk_id_) {
            out.push_back(ids[i]);
            continue;
        }
        size_t s = spans[i].first, e = spans[i].second;
        while (i > 0 && ids[i - 1] == unk_id_) e = spans[--i].second;
        bool all = byte_fallback_;
        for (size_t j = s; all && j < e; ++j) all = byte_ids_[(unsigned char)word[j]] >= 0;
        if (!all) {
            out.push_back(unk_id_);
            continue;
        }
        for (size_t j = s; j < e; ++j) out.push_back(byte_ids_[(unsigned char)word[j]]);
    }
}

std::vector<int32_t>
UnigramTokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    if (text.empty())
        return out;
    // Prepend("▁") then Metaspace: spaces become "▁" (prepend_scheme=always is already met).
    std::string s = kMeta;
    s.reserve(text.size() + 16);
    for (char c : text) {
        if (c == ' ') {
            s += kMeta;
        } else {
            s += c;
        }
    }
    // Split before every "▁" (MergedWithNext).
    size_t start = 0;
    for (size_t i = kMetaLen; i <= s.size(); ++i) {
        if (i == s.size() || s.compare(i, kMetaLen, kMeta) == 0) {
            encode_word(s.substr(start, i - start), out);
            start = i;
        }
    }
    return out;
}

std::string
UnigramTokenizer::decode(const std::vector<int32_t>& ids, size_t begin, size_t end) const {
    std::string out;
    std::string bytes;
    bool first = true;
    auto flush = [&]() {
        // ByteFallback: valid UTF-8 byte runs pass through; invalid ones become U+FFFD per byte.
        size_t i = 0;
        while (i < bytes.size()) {
            const unsigned char c = (unsigned char)bytes[i];
            const size_t len = utf8_len(c);
            bool ok = c < 0x80 || (len > 1 && i + len <= bytes.size());
            for (size_t j = 1; ok && j < len; ++j)
                ok = ((unsigned char)bytes[i + j] & 0xC0) == 0x80;
            if (ok) {
                out.append(bytes, i, len);
                i += len;
            } else {
                out += "\xEF\xBF\xBD";
                ++i;
            }
        }
        bytes.clear();
    };
    for (size_t k = begin; k < end && k < ids.size(); ++k) {
        const int32_t id = ids[k];
        if (id < 0 || (size_t)id >= pieces_.size())
            continue;
        std::string piece = pieces_[id];
        // Metaspace decoder runs on each piece first: "▁" -> " ", and the very first token
        // drops one leading space.
        std::string text;
        for (size_t i = 0; i < piece.size();) {
            if (piece.compare(i, kMetaLen, kMeta) == 0) {
                text += ' ';
                i += kMetaLen;
            } else {
                text += piece[i++];
            }
        }
        if (first && !text.empty() && text[0] == ' ')
            text.erase(0, 1);
        first = false;
        const int b = byte_piece_value(text);
        if (b >= 0) {
            bytes += (char)b;
            continue;
        }
        flush();
        out += text;
    }
    flush();
    return out;
}

}  // namespace nemo_speech::tts::phonon
