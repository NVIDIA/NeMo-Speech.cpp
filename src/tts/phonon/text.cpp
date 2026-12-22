// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "phonon/text.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

#include "phonon/normalize.h"

namespace nemo_speech::tts::phonon {

namespace {

std::string
join(const std::vector<std::string>& words, size_t begin, size_t end) {
    std::string out;
    for (size_t i = begin; i < end; ++i) {
        if (i > begin)
            out += ' ';
        out += words[i];
    }
    return out;
}

ChunkPlan
make_chunk(const std::string& text, const UnigramTokenizer& tok, double frame_rate) {
    ChunkPlan c;
    c.text = text;
    auto [prepared, after] = prepare_text_prompt(text);
    c.tokens = tok.encode(prepared);
    c.frames_after_eos = after;
    c.frame_budget = frame_budget(c.tokens.size(), frame_rate);
    return c;
}

bool
ends_with_any(const std::string& word, const char* const* marks, size_t n_marks) {
    // A mark can sit inside closing quotes or brackets.
    static const char* const closers[] = {"\"",           "'",       ")", "]", "\xE2\x80\x9D",
                                          "\xE2\x80\x99", "\xC2\xBB"};
    std::string w = word;
    for (bool stripped = true; stripped;) {
        stripped = false;
        for (const char* c : closers) {
            const size_t n = std::char_traits<char>::length(c);
            if (w.size() >= n && w.compare(w.size() - n, n, c) == 0) {
                w.resize(w.size() - n);
                stripped = true;
            }
        }
    }
    for (size_t i = 0; i < n_marks; ++i) {
        const size_t n = std::char_traits<char>::length(marks[i]);
        if (w.size() >= n && w.compare(w.size() - n, n, marks[i]) == 0)
            return true;
    }
    return false;
}

// Where to cut `words` in two: after a sentence mark, then a clause mark, then anywhere, keeping
// at least `min_side` tokens per side and the halves as balanced as possible.
size_t
cut(const std::vector<std::string>& words, size_t min_side, const UnigramTokenizer& tok) {
    std::vector<size_t> ends;
    size_t total = 0;
    for (const std::string& w : words) {
        total += tok.encode(w).size();
        ends.push_back(total);
    }
    auto imbalance = [&](size_t end) {
        return end > total - end ? end - (total - end) : (total - end) - end;
    };
    auto best = [&](const char* const* marks, size_t n_marks, bool any) -> long {
        long found = -1;
        size_t found_imb = 0;
        for (size_t i = 0; i + 1 < words.size(); ++i) {
            const size_t end = ends[i];
            if (!any) {
                if (!ends_with_any(words[i], marks, n_marks))
                    continue;
                if (end < min_side || total - end < min_side)
                    continue;
            }
            const size_t imb = imbalance(end);
            if (found < 0 || imb < found_imb) {
                found = (long)i;
                found_imb = imb;
            }
        }
        return found;
    };
    static const char* const sentence[] = {".", "!", "?"};
    static const char* const clause[] = {",", ";", ":"};
    long i = best(sentence, 3, false);
    if (i < 0)
        i = best(clause, 3, false);
    if (i < 0)
        i = best(nullptr, 0, true);
    if (i < 0)
        throw std::invalid_argument("nothing to cut: fewer than two words");
    return (size_t)i + 1;
}

std::vector<ChunkPlan>
fit(std::vector<ChunkPlan> chunks, size_t max, const UnigramTokenizer& tok, double frame_rate) {
    std::vector<ChunkPlan> fitted;
    std::vector<ChunkPlan> todo(chunks.rbegin(), chunks.rend());
    while (!todo.empty()) {
        ChunkPlan chunk = std::move(todo.back());
        todo.pop_back();
        if (chunk.tokens.size() <= max) {
            fitted.push_back(std::move(chunk));
            continue;
        }
        const std::vector<std::string> words = split_whitespace(chunk.text);
        std::string halves[2];
        if (words.size() >= 2) {
            const size_t at = cut(words, (max + 3) / 4, tok);
            halves[0] = join(words, 0, at);
            halves[1] = join(words, at, words.size());
        } else {
            const std::u32string word = utf8_decode(trim(chunk.text));
            const size_t mid = word.size() / 2;
            if (mid == 0) {
                fitted.push_back(std::move(chunk));
                continue;
            }
            halves[0] = utf8_encode(word.substr(0, mid));
            halves[1] = utf8_encode(word.substr(mid));
        }
        todo.push_back(make_chunk(halves[1], tok, frame_rate));
        todo.push_back(make_chunk(halves[0], tok, frame_rate));
    }
    return fitted;
}

}  // namespace

std::pair<std::string, int>
prepare_text_prompt(const std::string& input) {
    const std::string trimmed = trim(input);
    if (trimmed.empty())
        return {"", 3};
    std::string flat = trimmed;
    for (char& c : flat) {
        if (c == '\n' || c == '\r')
            c = ' ';
    }
    const std::vector<std::string> words = split_whitespace(flat);
    std::string text = join(words, 0, words.size());
    const int frames_after_eos = words.size() <= 4 ? 3 : 1;
    std::u32string u = utf8_decode(text);
    if (!u.empty()) {
        text = to_uppercase(u[0]) + utf8_encode(u.substr(1));
        u = utf8_decode(text);
    }
    if (!u.empty() && is_alphanumeric(u.back()))
        text += '.';
    return {text, frames_after_eos};
}

int
frame_budget(size_t num_tokens, double frame_rate) {
    return (int)std::ceil(((double)num_tokens / 3.0 + 2.0) * frame_rate);
}

std::vector<std::string>
split_into_best_sentences(const UnigramTokenizer& tok, const std::string& text, int max_tokens) {
    const std::string prepared = trim(prepare_text_prompt(text).first);
    const std::vector<int32_t> tokens = tok.encode(prepared);
    std::vector<int32_t> marker = tok.encode(".!...?");
    std::vector<int32_t> eos_tokens =
        marker.size() > 1 ? std::vector<int32_t>(marker.begin() + 1, marker.end()) : marker;
    auto is_eos = [&](int32_t t) {
        return std::find(eos_tokens.begin(), eos_tokens.end(), t) != eos_tokens.end();
    };
    // A period between two digits ("1.2") is a decimal or grouping separator, not a sentence end.
    auto is_digit_period = [&](size_t i) {
        if (i == 0 || i + 1 >= tokens.size())
            return false;
        const size_t lead = tok.decode(tokens, i - 1, i).size();
        const std::string around = tok.decode(tokens, i - 1, i + 2);
        return lead > 0 && around.size() > lead + 1 && around[lead] == '.' &&
               std::isdigit((unsigned char)around[lead - 1]) &&
               std::isdigit((unsigned char)around[lead + 1]);
    };
    std::vector<size_t> bounds = {0};
    bool prev_eos = false;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (is_eos(tokens[i]) && !is_digit_period(i)) {
            prev_eos = true;
        } else {
            if (prev_eos)
                bounds.push_back(i);
            prev_eos = false;
        }
    }
    bounds.push_back(tokens.size());
    std::vector<std::string> chunks;
    std::string current;
    size_t count = 0;
    for (size_t i = 0; i + 1 < bounds.size(); ++i) {
        const size_t n = bounds[i + 1] - bounds[i];
        std::string sentence = tok.decode(tokens, bounds[i], bounds[i + 1]);
        if (current.empty()) {
            current = std::move(sentence);
            count = n;
            continue;
        }
        if (count + n > (size_t)max_tokens) {
            chunks.push_back(trim(current));
            current = std::move(sentence);
            count = n;
        } else {
            current += ' ';
            current += sentence;
            count += n;
        }
    }
    if (!current.empty())
        chunks.push_back(trim(current));
    return chunks;
}

std::vector<ChunkPlan>
plan_chunks(
    const UnigramTokenizer& tok, const std::string& text, const std::string& lang,
    double frame_rate, int max_tokens, int fit_tokens) {
    Normalize norm;
    std::string err;
    if (!parse_normalize(lang, &norm, &err))
        throw std::invalid_argument(err);
    const std::string normalized = norm.apply(text);
    std::vector<ChunkPlan> chunks;
    for (const std::string& s : split_into_best_sentences(tok, normalized, max_tokens)) {
        chunks.push_back(make_chunk(s, tok, frame_rate));
    }
    if (chunks.empty())
        throw std::invalid_argument("nothing to synthesize: the text is empty");
    chunks = fit(std::move(chunks), (size_t)fit_tokens, tok, frame_rate);
    for (const ChunkPlan& c : chunks) {
        if (c.tokens.size() > (size_t)fit_tokens) {
            throw std::invalid_argument(
                "a text chunk cannot fit the token limit; shorten or split it");
        }
    }
    return chunks;
}

}  // namespace nemo_speech::tts::phonon
