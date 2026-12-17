// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Generic, domain-agnostic configuration parser. Any pipeline (ASR, TTS, S2S,
// NMT) describes its config by giving each config struct a method
//
//   void Register(common::ParameterParser& p);
//
// that registers its scalar fields and its nested child configs - all with the
// SAME Register() call. The parser tracks the dotted-key prefix as it recurses,
// so leaves never repeat it and children never concatenate it; dotted keys
// (e.g. "asr.vad.masker.onset") fall out of the nesting automatically. The
// parser has no knowledge of any pipeline. One registered table is then driven
// by CLI flags, env vars, and a YAML file:
//
//   MyConfig cfg;                         // defaults
//   common::ParameterParser p;
//   p.Register("asr", cfg);               // whole tree under "asr."
//   p.ApplyYaml(path);                    // file overrides defaults
//   p.ApplyEnv();                         // env  overrides file
//   for (argv) p.ParseCliArg(arg, ...);   // CLI  overrides env
//
// Precedence is the caller's apply order (defaults < file < env < CLI above). The C ABI
// libraries apply a config_file with ApplyYaml and their "key=value" overrides with
// ApplyOverrides.
#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace nemo_speech::common {

// String -> value parsers (throw std::invalid_argument for invalid user input).
namespace detail {
int to_int(const std::string& key, const std::string& v);
// to_int, also refusing a value outside [min, max].
int to_int(const std::string& key, const std::string& v, int min, int max);
double to_double(const std::string& key, const std::string& v);
float to_float(const std::string& key, const std::string& v);
bool to_bool(const std::string& key, const std::string& v);
}  // namespace detail

class ParameterParser {
   public:
    // A scalar leaf field, by pointer. T in {bool, int, float, double,
    // std::string}. The key is <current prefix> + name; `aliases` are full
    // legacy flag strings (e.g. "--vad-onset"). bool fields get bare-flag CLI
    // semantics ("--flag" = true, "--flag=false" to negate).
    template <class T>
    void Register(
        const std::string& name, T* field, const std::string& doc,
        std::vector<std::string> aliases = {}) {
        const std::string key = prefix_ + name;
        Add(
            key, std::move(aliases), std::is_same_v<std::remove_cv_t<T>, bool>,
            [field, key](const std::string& v) { Assign(field, key, v); }, doc);
    }

    // A leaf with a custom setter (enum parsing, one flag driving several
    // fields, side effects). `is_bool` gives bare-flag CLI semantics.
    void Register(
        const std::string& name, std::function<void(const std::string&)> set,
        const std::string& doc, std::vector<std::string> aliases = {}, bool is_bool = false) {
        Add(prefix_ + name, std::move(aliases), is_bool, std::move(set), doc);
    }

    // The servers' engine switch (e.g. "asr.enabled"): "auto", or a bool. Stores -1 (auto), 1
    // or 0 in *field; a NULL field validates the value and ignores it.
    void RegisterEngineSwitch(const std::string& name, int* field, const std::string& doc);

    // A nested child config: anything exposing Register(ParameterParser&).
    // Recurses under "<name>." so the child's keys nest - same verb as a leaf.
    // (The trailing template arg SFINAE-restricts this to config structs, so a
    // field-pointer leaf can never accidentally match here.)
    template <
        class C, class = decltype(std::declval<C&>().Register(std::declval<ParameterParser&>()))>
    void Register(const std::string& name, C& child) {
        const std::size_t base = prefix_.size();
        prefix_ += name;
        prefix_ += '.';
        child.Register(*this);
        prefix_.resize(base);
    }

    // Apply a dotted key or registered alias. A boolean uses "--flag=value" or
    // "--flag" (true). Other fields accept an attached value or use `next`
    // (argv[i+1]), setting *consumed_next. When supplied, `warning` reports an
    // ambiguous boolean word after a bare flag. Returns false if no key or alias matches.
    bool ParseCliArg(
        const std::string& arg, const char* next, bool* consumed_next,
        std::string* warning = nullptr) const;

    // Apply <env_prefix>_<KEY> environment variables (dotted key uppercased,
    // '.' and '-' -> '_') for any registered field present in the environment.
    void ApplyEnv(const std::string& env_prefix = "NEMO_SPEECH") const;

    // Load a YAML file whose nested maps mirror the dotted keys; set each scalar
    // leaf. Throws on a parse error, an unknown key, or a bad value. A non-empty
    // `sections` reads only the keys under those top-level sections (e.g. {"asr"}),
    // so one file can configure several engines; the others are skipped unchecked.
    void ApplyYaml(const std::string& path, const std::vector<std::string>& sections = {}) const;

    // Set one registered dotted key (e.g. "asr.vad.masker.onset") from its string
    // form, as a YAML leaf or CLI value would. Throws std::invalid_argument for an
    // unknown key or a bad value.
    void Set(const std::string& key, const std::string& value) const;

    // Apply the C ABI's "key=value" overrides with Set(), the "<section>." key prefix optional.
    // Throws std::invalid_argument for a NULL list with a nonzero count, a NULL entry, an entry
    // without '=' or with an empty key, an unknown key, or a bad value.
    void ApplyOverrides(const std::string& section, const char* const* entries, size_t count) const;

    // Human-readable list of keys + aliases for --help.
    std::string Help() const;

   private:
    struct Entry {
        std::string key;
        std::vector<std::string> aliases;
        bool is_bool;  // bare-flag CLI semantics
        std::function<void(const std::string&)> set;
        std::string doc;
    };
    void Add(
        std::string key, std::vector<std::string> aliases, bool is_bool,
        std::function<void(const std::string&)> set, std::string doc);
    const Entry* ByKey(const std::string& k) const;
    const Entry* ByAlias(const std::string& a) const;

    // Typed assignment used by the leaf Register (kept thin so the parsers live
    // in the .cpp). Defined for the supported scalar types.
    template <class T>
    static void Assign(T* field, const std::string& key, const std::string& v) {
        if constexpr (std::is_same_v<std::remove_cv_t<T>, bool>)
            *field = detail::to_bool(key, v);
        else if constexpr (std::is_same_v<std::remove_cv_t<T>, int>)
            *field = detail::to_int(key, v);
        else if constexpr (std::is_same_v<std::remove_cv_t<T>, float>)
            *field = detail::to_float(key, v);
        else if constexpr (std::is_same_v<std::remove_cv_t<T>, double>)
            *field = detail::to_double(key, v);
        else
            *field = v;  // std::string
    }

    std::string prefix_;  // current dotted prefix during the recursive Register walk
    std::vector<Entry> entries_;
};

// Registers "<section>.enabled", the servers' engine switch, as a key that is validated and
// ignored, so the C ABI libraries read the servers' YAML files unchanged.
void RegisterIgnoredEngineSwitch(ParameterParser& parser, const std::string& section);

// A `key: value` leaf of a config file: its dotted key (e.g. "asr.model.path"), the value, and
// its line number.
struct ConfigFileEntry {
    std::string key;
    std::string value;
    int line = 0;
};

// The leaves of a config file in ParameterParser::ApplyYaml's format, in file order, without
// checking the keys; with a non-empty `sections`, only the keys under those top-level sections.
// Throws std::invalid_argument when the file cannot be opened or leaves the supported subset.
std::vector<ConfigFileEntry> ReadConfigFile(
    const std::string& path, const std::vector<std::string>& sections = {});

}  // namespace nemo_speech::common
