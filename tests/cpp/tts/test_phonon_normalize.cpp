// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Parity driver for the Phonon text normalizer, ported from xn-ptts ptts/src/preprocess.rs
// (MIT OR Apache-2.0, Copyright (c) Gradium). Its CLI and output match the Rust reference dumper
// (phonon-tools/normalize_dump), so the two can be diffed line by line.
//
// Usage: test_phonon_normalize --lang <code> [--rules <spec>] [--word] < input
//
// Reads stdin, splits it on '\n' (a trailing newline does not start another line; a '\r' stays
// part of its line), and prints one line per input line: normalize_text(line, lang, rules), or
// with --word, rewrite_word(line, lang, rules) and "<none>" when no rule claims the word. Output
// escapes '\\' as "\\\\" and '\n' as "\\n".

#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "tts/phonon/normalize.h"

namespace {

namespace phonon = nemo_speech::tts::phonon;

void
append_escaped(const std::string& s, std::string* out) {
    for (char c : s) {
        if (c == '\\') {
            *out += "\\\\";
        } else if (c == '\n') {
            *out += "\\n";
        } else {
            *out += c;
        }
    }
    *out += '\n';
}

int
usage(const std::string& message) {
    std::cerr << "usage: test_phonon_normalize --lang <code> [--rules <spec>] [--word]\n";
    if (!message.empty()) {
        std::cerr << message << "\n";
    }
    return 2;
}

}  // namespace

int
main(int argc, char** argv) {
    bool have_lang = false;
    phonon::Lang lang = phonon::Lang::En;
    phonon::Rules rules = phonon::Rules::Default();
    bool word_mode = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        std::string err;
        if (arg == "--lang" && i + 1 < argc) {
            if (!phonon::parse_lang(argv[++i], &lang, &err)) {
                std::cerr << "error: " << err << "\n";
                return 2;
            }
            have_lang = true;
        } else if (arg == "--rules" && i + 1 < argc) {
            if (!phonon::parse_rules(argv[++i], &rules, &err)) {
                std::cerr << "error: " << err << "\n";
                return 2;
            }
        } else if (arg == "--word") {
            word_mode = true;
        } else {
            return usage("unexpected argument: " + arg);
        }
    }
    if (!have_lang) {
        return usage("");
    }

    const std::string input(
        (std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    std::vector<std::string> lines;
    size_t start = 0;
    while (true) {
        const size_t pos = input.find('\n', start);
        if (pos == std::string::npos) {
            lines.push_back(input.substr(start));
            break;
        }
        lines.push_back(input.substr(start, pos - start));
        start = pos + 1;
    }
    if (input.empty() || input.back() == '\n') {
        lines.pop_back();
    }

    std::string out;
    out.reserve(input.size() * 2);
    for (const std::string& raw : lines) {
        // Decode lossily first, as the Rust dumper does with `String::from_utf8_lossy`.
        const std::string line = phonon::utf8_encode(phonon::utf8_decode(raw));
        if (word_mode) {
            const auto word = phonon::rewrite_word(line, lang, rules);
            if (word) {
                append_escaped(*word, &out);
            } else {
                out += "<none>\n";
            }
        } else {
            append_escaped(phonon::normalize_text(line, lang, rules), &out);
        }
    }
    std::fwrite(out.data(), 1, out.size(), stdout);
    return 0;
}
