// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Known-answer test for the Phonon text normalizer (port of xn-ptts ptts/src/preprocess.rs, MIT OR
// Apache-2.0, Copyright (c) Gradium). data/phonon/normalize_kat.tsv holds (lang, rules, input,
// expected) rows produced by the Rust reference (phonon-tools/normalize_dump) and the assertions
// of the Rust unit tests; every language and the default / all / none rule sets are covered. The
// test itself has no Rust dependency.
//
// Usage: test_phonon_normalize_kat <normalize_kat.tsv>

#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "tts/phonon/normalize.h"

namespace {

namespace phonon = nemo_speech::tts::phonon;

int
hex_value(char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

// Undoes the TSV escapes: \\ \n \t \r and \xHH (one raw byte).
bool
unescape(const std::string& s, std::string* out) {
    out->clear();
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '\\') {
            *out += s[i];
            continue;
        }
        if (++i >= s.size())
            return false;
        switch (s[i]) {
            case '\\':
                *out += '\\';
                break;
            case 'n':
                *out += '\n';
                break;
            case 't':
                *out += '\t';
                break;
            case 'r':
                *out += '\r';
                break;
            case 'x': {
                if (i + 2 >= s.size())
                    return false;
                const int hi = hex_value(s[i + 1]), lo = hex_value(s[i + 2]);
                if (hi < 0 || lo < 0)
                    return false;
                *out += static_cast<char>(hi * 16 + lo);
                i += 2;
                break;
            }
            default:
                return false;
        }
    }
    return true;
}

std::vector<std::string>
split_tabs(const std::string& line) {
    std::vector<std::string> fields;
    size_t start = 0;
    while (true) {
        const size_t tab = line.find('\t', start);
        fields.push_back(line.substr(start, tab == std::string::npos ? tab : tab - start));
        if (tab == std::string::npos)
            break;
        start = tab + 1;
    }
    return fields;
}

std::string
printable(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '\n') {
            out += "\\n";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", c);
            out += buf;
        } else {
            out += static_cast<char>(c);
        }
    }
    return out;
}

// Parsing and naming of languages and rule sets, as the Rust FromStr impls accept them.
int
check_parsers() {
    int failures = 0;
    auto expect = [&](bool ok, const std::string& what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", what.c_str());
            ++failures;
        }
    };
    phonon::Lang lang;
    expect(phonon::parse_lang(" FR ", &lang) && lang == phonon::Lang::Fr, "parse_lang(\" FR \")");
    std::string err;
    expect(!phonon::parse_lang("it", &lang, &err) && !err.empty(), "parse_lang(\"it\") fails");
    const char* codes[] = {"en", "fr", "de", "es", "pt"};
    for (const char* code : codes) {
        expect(
            phonon::parse_lang(code, &lang) && std::string(phonon::lang_as_str(lang)) == code,
            std::string("lang round trip ") + code);
    }

    phonon::Rules rules;
    expect(phonon::parse_rules("default", &rules) && rules == phonon::Rules::Default(), "default");
    expect(phonon::parse_rules(" ALL ", &rules) && rules == phonon::Rules::All(), "all");
    expect(phonon::parse_rules("none", &rules) && rules == phonon::Rules::None(), "none");
    expect(phonon::parse_rules("off", &rules) && rules == phonon::Rules::None(), "off");
    expect(
        phonon::parse_rules("numbers, emails", &rules) && rules.has("numbers") &&
            rules.has("emails") && !rules.has("urls"),
        "rule list");
    expect(!phonon::parse_rules("numbers,bogus", &rules, &err) && !err.empty(), "unknown rule");
    expect(
        phonon::rule_names().size() == 10 && phonon::rule_names().front() == "numbers" &&
            phonon::rule_names().back() == "dates",
        "rule_names order");

    phonon::Normalize norm;
    expect(phonon::parse_normalize("none", &norm) && !norm.lang, "normalize none");
    expect(norm.apply("Call 911!") == "Call 911!", "normalize off is the identity");
    expect(
        phonon::parse_normalize("de", &norm) && norm.lang == phonon::Lang::De &&
            norm.rules == phonon::Rules::Default(),
        "normalize de");
    expect(norm.language_warning({"en"}).has_value(), "warning for a foreign language");
    expect(!norm.language_warning({"en", "de"}).has_value(), "no warning for a listed language");
    expect(!norm.language_warning({}).has_value(), "no warning for an empty list");
    return failures;
}

}  // namespace

int
main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <normalize_kat.tsv>\n", argv[0]);
        return 2;
    }
    std::ifstream file(argv[1], std::ios::binary);
    if (!file) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }

    int failures = check_parsers();
    int cases = 0;
    std::map<std::string, int> per_group;
    std::string line;
    int lineno = 0;
    while (std::getline(file, line)) {
        ++lineno;
        if (!line.empty() && line.back() == '\r')  // CRLF fixture: drop the record terminator
            line.pop_back();
        if (line.empty() || line[0] == '#')
            continue;
        const std::vector<std::string> f = split_tabs(line);
        std::string input, expected;
        phonon::Lang lang;
        phonon::Rules rules;
        std::string err;
        if (f.size() != 4 || !unescape(f[2], &input) || !unescape(f[3], &expected)) {
            std::fprintf(stderr, "line %d: malformed record\n", lineno);
            return 2;
        }
        if (!phonon::parse_lang(f[0], &lang, &err) || !phonon::parse_rules(f[1], &rules, &err)) {
            std::fprintf(stderr, "line %d: %s\n", lineno, err.c_str());
            return 2;
        }
        // The Rust side takes &str; the dumper decodes its input with from_utf8_lossy first.
        const std::string text = phonon::utf8_encode(phonon::utf8_decode(input));
        const std::string got = phonon::normalize_text(text, lang, rules);
        ++cases;
        ++per_group[f[0] + "/" + f[1]];
        if (got != expected) {
            if (++failures <= 30) {
                std::fprintf(
                    stderr,
                    "FAIL line %d [%s/%s]\n  input:    %s\n  expected: %s\n  got:      %s\n",
                    lineno, f[0].c_str(), f[1].c_str(), printable(input).c_str(),
                    printable(expected).c_str(), printable(got).c_str());
            }
        }
    }
    if (cases == 0) {
        std::fprintf(stderr, "no cases in %s\n", argv[1]);
        return 1;
    }
    std::printf(
        "%d cases in %zu lang/rules groups, %d failures\n", cases, per_group.size(), failures);
    return failures == 0 ? 0 : 1;
}
