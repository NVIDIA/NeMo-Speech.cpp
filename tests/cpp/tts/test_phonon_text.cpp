// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Phonon text front end without a model:
//   * prepare_text_prompt and frame_budget, mirroring the xn-ptts unit tests
//     (ptts/src/tts_model.rs short_text_is_not_padded / prepare_text_prompt_edge_cases and
//     ptts/src/plan.rs frame_budget_*);
//   * UnigramTokenizer on a tiny hand-built vocabulary. The expected ids and decodes were taken
//     from Hugging Face `tokenizers` configured like a Phonon tokenizer.json (Prepend("▁")
//     normalizer, Metaspace(prepend_scheme=always, split=true) pre-tokenizer, Unigram with
//     byte_fallback, Metaspace + ByteFallback + Fuse decoder).

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tts/phonon/normalize.h"
#include "tts/phonon/text.h"
#include "tts/phonon/tokenizer.h"

namespace {

namespace phonon = nemo_speech::tts::phonon;

int failures = 0;
int checks = 0;

void
expect(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::string
ids_str(const std::vector<int32_t>& ids) {
    std::string s = "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        s += (i ? ", " : "") + std::to_string(ids[i]);
    }
    return s + "]";
}

void
test_prepare_text_prompt() {
    struct Case {
        const char* input;
        const char* text;
        int frames_after_eos;
    };
    const Case cases[] = {
        // short_text_is_not_padded
        {"not a thing", "Not a thing.", 3},
        {"one two three four five", "One two three four five.", 1},
        // prepare_text_prompt_edge_cases
        {"", "", 3},
        {"  \n ", "", 3},
        {"is it?", "Is it?", 3},
        {"hello world!", "Hello world!", 3},
        {"call me at 5", "Call me at 5.", 3},
        {"one\r\ntwo   three\nfour five", "One two three four five.", 1},
        {"\xC3\xA9"
         "clair au chocolat",
         "\xC3\x89"
         "clair au chocolat.",
         3},
        // Rust char::to_uppercase can expand one code point into several.
        {"\xC3\x9F"
         "e",
         "SSe.", 3},
        {"  42  ", "42.", 3},
        {"a b c d e f", "A b c d e f.", 1},
    };
    for (const Case& c : cases) {
        const auto [text, frames] = phonon::prepare_text_prompt(c.input);
        expect(
            text == c.text && frames == c.frames_after_eos,
            std::string("prepare_text_prompt(\"") + c.input + "\") = (\"" + text + "\", " +
                std::to_string(frames) + "), want (\"" + c.text + "\", " +
                std::to_string(c.frames_after_eos) + ")");
    }
}

// Not reachable from the reference (a Rust &str is valid UTF-8): truncated sequences must not
// make the trimming and splitting helpers step past the end of the input.
void
test_truncated_utf8() {
    const std::string inputs[] = {"\xE0\xA0", "a \xE0\xA0", "\xF0\x9F\x98", "x\xC3"};
    for (const std::string& in : inputs) {
        bool ok = true;
        try {
            phonon::prepare_text_prompt(in);
            phonon::trim(in);
            phonon::split_whitespace(in);
            phonon::Normalize norm;
            std::string err;
            phonon::parse_normalize(in, &norm, &err);
        }
        catch (const std::exception&) {
            ok = false;
        }
        expect(ok, "truncated UTF-8 input of " + std::to_string(in.size()) + " bytes threw");
    }
}

void
test_frame_budget() {
    // frame_budget_matches_the_frontends: ((n / 3 + 2) * 12.5).ceil()
    for (size_t n : {0, 1, 7, 12, 50, 137}) {
        const int want = (int)std::ceil(((double)n / 3.0 + 2.0) * 12.5);
        expect(phonon::frame_budget(n, 12.5) == want, "frame_budget(" + std::to_string(n) + ")");
    }
    expect(phonon::frame_budget(0, 12.5) == 25, "frame_budget(0) == 25");
    expect(phonon::frame_budget(50, 12.5) == 234, "frame_budget(50) == 234");
    // frame_budget_follows_the_frame_rate
    expect(
        phonon::frame_budget(30, 12.5) == phonon::frame_budget(30, 25.0) / 2,
        "frame_budget follows the frame rate");
}

phonon::UnigramTokenizer
tiny_tokenizer() {
    const std::vector<std::pair<std::string, float>> vocab = {
        {"<unk>", 0.0f},               // 0
        {"\xE2\x96\x81", -2.0f},       // 1  "▁"
        {"\xE2\x96\x81hello", -3.0f},  // 2
        {"\xE2\x96\x81he", -2.5f},     // 3
        {"llo", -2.5f},                // 4
        {"\xE2\x96\x81world", -3.0f},  // 5
        {".", -1.0f},                  // 6
        {"\xE2\x96\x81w", -4.0f},      // 7
        {"or", -4.0f},                 // 8
        {"ld", -4.0f},                 // 9
        {"h", -5.0f},                  // 10
        {"e", -5.0f},                  // 11
        {"l", -5.0f},                  // 12
        {"o", -5.0f},                  // 13
        {"w", -5.0f},                  // 14
        {"r", -5.0f},                  // 15
        {"d", -5.0f},                  // 16
        {"\xE2\x96\x81"
         "caf",
         -3.0f},            // 17
        {"<0xC3>", -6.0f},  // 18
        {"<0xA9>", -6.0f},  // 19
        {"<0xE6>", -6.0f},  // 20
        {"<0x97>", -6.0f},  // 21  (no <0xA5>: "日" cannot fall back to bytes)
        {"!", -1.5f},       // 22
        {"\xE2\x96\x81"
         "a",
         -3.0f},       // 23
        {"b", -5.0f},  // 24
    };
    std::vector<std::string> pieces;
    std::vector<float> scores;
    for (const auto& [p, s] : vocab) {
        pieces.push_back(p);
        scores.push_back(s);
    }
    return phonon::UnigramTokenizer(pieces, scores, /*unk_id=*/0, /*byte_fallback=*/true);
}

void
test_tokenizer() {
    const phonon::UnigramTokenizer tok = tiny_tokenizer();
    expect(!tok.empty() && tok.vocab_size() == 25, "tiny vocab size");

    struct EncodeCase {
        const char* text;
        std::vector<int32_t> ids;
    };
    const EncodeCase encodes[] = {
        {"", {}},
        {"hello", {2}},
        {"hello world.", {2, 5, 6}},
        // Viterbi picks "▁hello" (-3) over "▁he" + "llo" (-5); "world" without "▁" splits.
        {"helloworld!", {2, 14, 8, 9, 22}},
        // Prepend + Metaspace: every space is a "▁" and splits before itself.
        {"  hello", {1, 1, 2}},
        {"hello  world", {2, 1, 5}},
        {"a b", {23, 1, 24}},
        // Byte fallback for a character without a piece.
        {"caf\xC3\xA9", {17, 18, 19}},
        {"caf\xC3\xA9!", {17, 18, 19, 22}},
        {"a\xC3\xA9"
         "b",
         {23, 18, 19, 24}},
        {"\xC3\xA9", {1, 18, 19}},
        // A missing byte piece: the whole unknown character is <unk>.
        {"\xE6\x97\xA5", {1, 0}},
    };
    for (const EncodeCase& c : encodes) {
        const std::vector<int32_t> got = tok.encode(c.text);
        expect(
            got == c.ids, std::string("encode(\"") + c.text + "\") = " + ids_str(got) + ", want " +
                              ids_str(c.ids));
    }

    struct DecodeCase {
        std::vector<int32_t> ids;
        size_t begin, end;
        const char* text;
    };
    const DecodeCase decodes[] = {
        {{2, 5, 6}, 0, 3, "hello world."},
        // Only the first token of the range loses its leading space.
        {{2, 5, 6}, 1, 3, "world."},
        {{1, 2}, 0, 2, " hello"},
        {{3, 4, 1, 5}, 0, 4, "hello  world"},
        {{6, 2}, 0, 2, ". hello"},
        {{0, 2}, 0, 2, "<unk> hello"},
        // ByteFallback: complete UTF-8 byte runs are fused, broken ones become U+FFFD per byte.
        {{18, 19}, 0, 2, "\xC3\xA9"},
        {{17, 18, 19, 22}, 0, 4, "caf\xC3\xA9!"},
        {{18}, 0, 1, "\xEF\xBF\xBD"},
        {{20, 21, 2}, 0, 3, "\xEF\xBF\xBD\xEF\xBF\xBD hello"},
        // end is clamped to the id count; an empty range decodes to "".
        {{2, 5}, 0, 99, "hello world"},
        {{2, 5}, 1, 1, ""},
    };
    for (const DecodeCase& c : decodes) {
        const std::string got = tok.decode(c.ids, c.begin, c.end);
        expect(
            got == c.text, "decode(" + ids_str(c.ids) + ", " + std::to_string(c.begin) + ", " +
                               std::to_string(c.end) + ") = \"" + got + "\", want \"" + c.text +
                               "\"");
    }

    bool threw = false;
    try {
        phonon::UnigramTokenizer bad({"a", "b"}, {0.0f}, 0, false);
    }
    catch (const std::runtime_error&) {
        threw = true;
    }
    expect(threw, "pieces/scores size mismatch throws");
    threw = false;
    try {
        phonon::UnigramTokenizer bad({"a"}, {0.0f}, 5, false);
    }
    catch (const std::runtime_error&) {
        threw = true;
    }
    expect(threw, "unk id out of range throws");

    // Without byte fallback an unknown character stays <unk>.
    phonon::UnigramTokenizer plain(
        {"<unk>", "\xE2\x96\x81",
         "\xE2\x96\x81"
         "a"},
        {0.0f, -2.0f, -1.0f}, 0, false);
    const std::vector<int32_t> got = plain.encode("a \xC3\xA9");
    expect(
        got == std::vector<int32_t>({2, 1, 0}),
        "encode without byte fallback = " + ids_str(got) + ", want [2, 1, 0]");
    // Consecutive unknown characters fuse into one <unk> (HF Unigram fuse_unk).
    const std::vector<int32_t> fused = plain.encode("xyz");
    expect(
        fused == std::vector<int32_t>({1, 0}),
        "encode(\"xyz\") without byte fallback = " + ids_str(fused) + ", want [1, 0]");
}

// A period between digits is part of the number, not a sentence end (C40: "3.14" used to be
// split there and come back as "3. 14"). Real sentence ends still get one joining space.
void
test_sentence_split_keeps_decimals() {
    const char* M = "\xE2\x96\x81";  // "▁"
    const std::vector<std::string> pieces = {
        "<unk>",
        M,
        ".",
        "!",
        "?",
        std::string(M) + "Pi",
        std::string(M) + "is",
        std::string(M) + "ok",
        std::string(M) + "Next",
        std::string(M) + "one",
        "1",
        "3",
        "4",
    };
    const phonon::UnigramTokenizer tok(
        pieces, std::vector<float>(pieces.size(), -1.0f), /*unk_id=*/0, /*byte_fallback=*/false);
    auto split = [&](const char* text, int max_tokens) {
        std::string joined;
        for (const std::string& c : phonon::split_into_best_sentences(tok, text, max_tokens))
            joined += "[" + c + "]";
        return joined;
    };
    struct Case {
        const char* text;
        int max_tokens;
        const char* want;
    };
    const Case cases[] = {
        {"Pi is 3.14", 1000, "[Pi is 3.14.]"},
        {"Pi is 3.14 ok. Next one.", 1000, "[Pi is 3.14 ok. Next one.]"},
        // 8 + 3 tokens: the split falls at the real sentence end, never inside the number.
        {"Pi is 3.14 ok. Next one.", 8, "[Pi is 3.14 ok.][Next one.]"},
        {"Pi is 3.14 ok. Next one.", 4, "[Pi is 3.14 ok.][Next one.]"},
        {"Pi is 3. Next one.", 4, "[Pi is 3.][Next one.]"},
    };
    for (const Case& c : cases) {
        const std::string got = split(c.text, c.max_tokens);
        expect(
            got == c.want, std::string("split_into_best_sentences(\"") + c.text + "\", " +
                               std::to_string(c.max_tokens) + ") = " + got + ", want " + c.want);
    }
}

}  // namespace

int
main() {
    test_prepare_text_prompt();
    test_truncated_utf8();
    test_frame_budget();
    test_tokenizer();
    test_sentence_split_keeps_decimals();
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
