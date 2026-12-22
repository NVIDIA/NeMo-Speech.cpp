// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Ported from xn-ptts ptts/src/preprocess.rs (MIT OR Apache-2.0, Copyright (c) Gradium).
//
// Text normalization applied before Phonon tokenization: typographic quotes, bullets, arrows and
// emoji are dropped or folded to ASCII, symbols read aloud are spelled out in the target language,
// and word-level rewrite rules read numbers, amounts of money, emails, URLs, abbreviations, and
// optionally phone numbers, times and dates. Output is byte-for-byte identical to the Rust
// `ptts::preprocess::normalize_text`.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace nemo_speech::tts::phonon {

// ---------------------------------------------------------------------------------------------
// UTF-8 and Unicode helpers with Rust `char` / `str` semantics. The property tables are generated
// from the Rust standard library (Unicode 17.0.0), so they agree with Rust for every code point.
// ---------------------------------------------------------------------------------------------

// Decodes UTF-8 as Rust's `String::from_utf8_lossy` does: each maximal invalid subpart becomes
// one U+FFFD.
std::u32string utf8_decode(const std::string& utf8);
std::string utf8_encode(const std::u32string& text);
void utf8_append(std::string* out, char32_t c);

bool is_alphabetic(char32_t c);    // char::is_alphabetic (Alphabetic)
bool is_numeric(char32_t c);       // char::is_numeric (Nd, Nl, No)
bool is_alphanumeric(char32_t c);  // char::is_alphanumeric
bool is_whitespace(char32_t c);    // char::is_whitespace (White_Space)
bool is_control(char32_t c);       // char::is_control (Cc)
bool is_uppercase(char32_t c);     // char::is_uppercase (Uppercase)
bool is_lowercase(char32_t c);     // char::is_lowercase (Lowercase)
// char::to_uppercase / char::to_lowercase, as UTF-8 (one code point may map to several).
std::string to_uppercase(char32_t c);
std::string to_lowercase(char32_t c);
// str::to_uppercase.
std::string to_uppercase(const std::string& utf8);
// str::trim and str::split_whitespace.
std::string trim(const std::string& utf8);
std::vector<std::string> split_whitespace(const std::string& utf8);

// ---------------------------------------------------------------------------------------------
// Normalization.
// ---------------------------------------------------------------------------------------------

enum class Lang { En, Fr, De, Es, Pt };

// Accepts "en", "fr", "de", "es", "pt", trimmed and in any case. On failure returns false and,
// when `err` is given, sets the Rust error message.
bool parse_lang(const std::string& code, Lang* out, std::string* err = nullptr);
const char* lang_as_str(Lang lang);

// Which word-level rewrite rules run, as a bitmask over `rule_names()` in the order they are tried.
class Rules {
   public:
    constexpr Rules() = default;
    constexpr explicit Rules(uint32_t bits) : bits_(bits) {}

    // No rewrites: the character pass alone.
    static constexpr Rules None() { return Rules(0); }
    // Every rule but phones, times and dates.
    static constexpr Rules Default() { return Rules(0x7F); }
    // Every rule.
    static constexpr Rules All() { return Rules(0x3FF); }

    constexpr uint32_t bits() const { return bits_; }
    bool has(const std::string& name) const;
    constexpr bool operator==(Rules other) const { return bits_ == other.bits_; }
    constexpr bool operator!=(Rules other) const { return bits_ != other.bits_; }

   private:
    uint32_t bits_ = 0;
};

// The rule names, in the order they are tried: numbers, currency, dashed-digits, emails, urls,
// abbreviations, elongations, phones, times, dates.
const std::vector<std::string>& rule_names();

// Parses "default", "all", "none" / "off", or a comma-separated list of rule names, trimmed and in
// any case, as Rust's `Rules::from_str` does.
bool parse_rules(const std::string& spec, Rules* out, std::string* err = nullptr);

// Rewrites `input` into the character set the model was trained on, then runs `rules` over each
// word. Exact port of Rust `normalize_text`.
std::string normalize_text(const std::string& input, Lang lang, Rules rules);

// Rewrites one word under `rules`, or nullopt when no rule claims it (Rust `rewrite_word`).
std::optional<std::string> rewrite_word(const std::string& word, Lang lang, Rules rules);

// The letter `c` folds to when the tokenizer has no piece for it (Rust `unaccented`).
std::optional<char32_t> unaccented(char32_t c);

// Whether to normalize, in which language, and with which rules (Rust `Normalize`).
struct Normalize {
    std::optional<Lang> lang;
    Rules rules;

    static Normalize off() { return Normalize{}; }
    static Normalize for_lang(Lang l) { return Normalize{l, Rules::Default()}; }
    // A no-op on `off()`, which rewrites nothing.
    Normalize with_rules(Rules r) const { return lang ? Normalize{lang, r} : off(); }
    // The language code, or "none".
    const char* as_str() const { return lang ? lang_as_str(*lang) : "none"; }
    // `text` normalized, or unchanged when off.
    std::string apply(const std::string& text) const;
    // A warning when `lang` is not among the model's `languages` (an empty list is not checked).
    std::optional<std::string> language_warning(const std::vector<std::string>& languages) const;
    bool operator==(const Normalize& o) const { return lang == o.lang && rules == o.rules; }
};

// Parses a language code, or "none" / "off" for `Normalize::off()`.
bool parse_normalize(const std::string& spec, Normalize* out, std::string* err = nullptr);

}  // namespace nemo_speech::tts::phonon
