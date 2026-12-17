// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// ParameterParser as the C ABI libraries drive it: Set, ApplyYaml with a section filter,
// ApplyOverrides and the servers' engine switch. The per-engine C ABI tests only check their
// registered keys, struct sizes and the precedence of their typed fields.

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "parameter_parser.h"

namespace {

using nemo_speech::common::ParameterParser;

int failures = 0;

void
check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct Inner {
    float onset = 0.5f;
    std::string path;
    void Register(ParameterParser& p) {
        p.Register("onset", &onset, "onset");
        p.Register("path", &path, "path");
    }
};

struct Config {
    int gpu = 0;
    bool enable = false;
    Inner inner;
    void Register(ParameterParser& p) {
        p.Register("gpu", &gpu, "gpu");
        p.Register("enable", &enable, "enable");
        p.Register("inner", inner);
    }
    bool operator==(const Config& o) const {
        return gpu == o.gpu && enable == o.enable && inner.onset == o.inner.onset &&
               inner.path == o.inner.path;
    }
};

// A Config registered under "asr", as the ASR C ABI registers its config.
struct Parsed {
    Config cfg;
    ParameterParser parser;
    Parsed() { parser.Register("asr", cfg); }
};

// The std::invalid_argument message of `f`, or "" when it throws none.
std::string
rejection(const std::function<void()>& f) {
    try {
        f();
    }
    catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

std::string
write_temp(const std::string& name, const std::string& text) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path) << text;
    return path.string();
}

Config
with(const std::function<void(Config&)>& edit) {
    Config c;
    edit(c);
    return c;
}

void
test_set() {
    Parsed p;
    p.parser.Set("asr.gpu", "2");
    p.parser.Set("asr.enable", "true");
    p.parser.Set("asr.inner.onset", "0.25");
    p.parser.Set("asr.inner.path", "/models/vad.gguf");
    check(
        p.cfg == with([](Config& c) {
            c.gpu = 2;
            c.enable = true;
            c.inner.onset = 0.25f;
            c.inner.path = "/models/vad.gguf";
        }),
        "Set assigns int, bool, nested float and string fields");
    check(
        rejection([&] { p.parser.Set("asr.missing", "1"); }).find("unknown key 'asr.missing'") !=
            std::string::npos,
        "Set refuses an unknown key");
    check(
        rejection([&] { p.parser.Set("asr.gpu", "x"); }).find("asr.gpu") != std::string::npos,
        "Set refuses a bad value, naming the key");
}

void
test_overrides() {
    struct Valid {
        const char* what;
        std::vector<const char*> entries;
        Config expected;
    };
    const std::vector<Valid> valid = {
        {"no overrides", {}, Config{}},
        {"the section prefix is optional", {"gpu=2"}, with([](Config& c) { c.gpu = 2; })},
        {"a prefixed key", {"asr.gpu=3"}, with([](Config& c) { c.gpu = 3; })},
        {"a nested key", {"inner.onset=0.75"}, with([](Config& c) { c.inner.onset = 0.75f; })},
        {"the value keeps later '='", {"inner.path=a=b"}, with([](Config& c) {
             c.inner.path = "a=b";
         })},
        {"an empty value", {"inner.path=x", "inner.path="}, Config{}},
        {"later entries win",
         {"enable=true", "asr.enable=false", "gpu=1", "gpu=4"},
         with([](Config& c) { c.gpu = 4; })},
    };
    for (const auto& v : valid) {
        Parsed p;
        const std::string error =
            rejection([&] { p.parser.ApplyOverrides("asr", v.entries.data(), v.entries.size()); });
        check(error.empty() && p.cfg == v.expected, std::string("overrides: ") + v.what + error);
    }
    {
        Parsed p;
        check(
            rejection([&] { p.parser.ApplyOverrides("asr", nullptr, 0); }).empty() &&
                p.cfg == Config{},
            "overrides: a NULL list with count 0 is empty");
    }

    struct Invalid {
        const char* what;
        std::vector<const char*> entries;
        const char* error;
    };
    const std::vector<Invalid> invalid = {
        {"a NULL entry", {"gpu=1", nullptr}, "overrides[1] is NULL"},
        {"no '='", {"gpu"}, "'gpu' is not of the form key=value"},
        {"an empty key", {"=4"}, "'=4' is not of the form key=value"},
        {"an unknown key", {"gpu=1", "no.such=1"}, "unknown key 'asr.no.such'"},
        {"another section's key", {"tts.gpu=1"}, "unknown key 'asr.tts.gpu'"},
        {"a bad int", {"gpu=two"}, "asr.gpu: invalid int value 'two'"},
        {"a bad bool", {"enable=maybe"}, "asr.enable: invalid bool value 'maybe'"},
        {"a bad number", {"inner.onset=nan"}, "asr.inner.onset: invalid number value 'nan'"},
    };
    for (const auto& v : invalid) {
        Parsed p;
        const std::string error =
            rejection([&] { p.parser.ApplyOverrides("asr", v.entries.data(), v.entries.size()); });
        check(
            error.find(v.error) != std::string::npos,
            std::string("overrides: ") + v.what + " -> '" + error + "'");
    }
    {
        Parsed p;
        check(
            rejection([&] {
                p.parser.ApplyOverrides("asr", nullptr, 2);
            }).find("overrides is NULL but override_count is 2") != std::string::npos,
            "overrides: a NULL list with a count");
    }
}

void
test_yaml() {
    struct Case {
        const char* what;
        std::string text;
        std::vector<std::string> sections;
        Config expected;
        const char* error;  // nullptr = loads
    };
    const std::vector<Case> cases = {
        {"the asr: section is read, other sections are skipped unchecked",
         "# comment\nasr:\n  gpu: 3   # inline comment\n  inner:\n    onset: 0.75\n"
         "    path: \"/m/vad.gguf\"\ntts:\n  unknown_to_asr: 1\nlisteners:\n  http: 8000\n",
         {"asr"},
         with([](Config& c) {
             c.gpu = 3;
             c.inner.onset = 0.75f;
             c.inner.path = "/m/vad.gguf";
         }),
         nullptr},
        {"a commented-out section loads",
         "asr:\n  # gpu: 2\n  inner:\n",
         {"asr"},
         Config{},
         nullptr},
        {"without a section filter every key must be registered",
         "asr:\n  gpu: 3\ntts:\n  x: 1\n",
         {},
         Config{},
         "unknown key 'tts.x'"},
        {"an unknown key in the section",
         "asr:\n  bogus: 1\n",
         {"asr"},
         Config{},
         "line 2: unknown key 'asr.bogus'"},
        {"a bad value", "asr:\n  gpu: many\n", {"asr"}, Config{}, "asr.gpu: invalid int value"},
        {"a sequence", "asr:\n  - gpu\n", {"asr"}, Config{}, "sequences are not supported"},
    };
    for (const auto& c : cases) {
        const std::string path = write_temp("nemo_speech_test_parameter_parser.yaml", c.text);
        Parsed p;
        const std::string error = rejection([&] { p.parser.ApplyYaml(path, c.sections); });
        if (c.error)
            check(
                error.find(c.error) != std::string::npos,
                std::string("yaml: ") + c.what + " -> '" + error + "'");
        else
            check(error.empty() && p.cfg == c.expected, std::string("yaml: ") + c.what + error);
        std::remove(path.c_str());
    }
    Parsed missing;
    check(
        rejection([&] {
            missing.parser.ApplyYaml("/nonexistent/config.yaml", {"asr"});
        }).find("cannot open file '/nonexistent/config.yaml'") != std::string::npos,
        "yaml: a missing file");

    // The C ABI order: the file, then the caller's typed fields, then overrides.
    const std::string path = write_temp(
        "nemo_speech_test_parameter_parser_order.yaml",
        "asr:\n  gpu: 3\n  enable: true\n  inner:\n    path: /file/vad.gguf\n");
    Parsed p;
    p.parser.ApplyYaml(path, {"asr"});
    p.cfg.inner.path = "/typed/vad.gguf";
    const char* overrides[] = {"gpu=5"};
    p.parser.ApplyOverrides("asr", overrides, 1);
    check(
        p.cfg == with([](Config& c) {
            c.gpu = 5;
            c.enable = true;
            c.inner.path = "/typed/vad.gguf";
        }),
        "yaml: overrides apply over the file and the typed fields");
    std::remove(path.c_str());
}

// ReadConfigFile: what a file sets, without a registered config (the Python package reads the
// model paths a config file names before it resolves the default models).
void
test_read_config_file() {
    using nemo_speech::common::ReadConfigFile;
    const std::string path = write_temp(
        "nemo_speech_test_parameter_parser_read.yaml",
        "asr:\n  # model:\n  model:\n    path: \"/m/asr.gguf\"  # quoted\n  unknown: 1\n"
        "tts:\n  magpie-model: /m/tts.gguf\n");
    const auto entries = ReadConfigFile(path, {"asr"});
    check(
        entries.size() == 2 && entries[0].key == "asr.model.path" &&
            entries[0].value == "/m/asr.gguf" && entries[0].line == 4 &&
            entries[1].key == "asr.unknown" && entries[1].value == "1",
        "read: the asr: leaves, unchecked");
    const auto all = ReadConfigFile(path);
    check(
        all.size() == 3 && all[2].key == "tts.magpie-model" && all[2].value == "/m/tts.gguf",
        "read: every section without a filter");
    std::remove(path.c_str());
    const std::string bad =
        write_temp("nemo_speech_test_parameter_parser_read_bad.yaml", "asr:\n  - x\n");
    check(
        rejection([&] { ReadConfigFile(bad, {"asr"}); }).find("line 2: sequences") !=
            std::string::npos,
        "read: a parse error");
    std::remove(bad.c_str());
}

void
test_engine_switch() {
    const std::vector<std::pair<const char*, int>> values = {
        {"auto", -1}, {"AUTO", -1}, {"true", 1}, {"on", 1}, {"1", 1}, {"false", 0}, {"off", 0}};
    for (const auto& [text, expected] : values) {
        int enabled = 7;
        ParameterParser p;
        p.RegisterEngineSwitch("asr.enabled", &enabled, "switch");
        p.Set("asr.enabled", text);
        check(enabled == expected, std::string("engine switch value ") + text);
    }
    int enabled = 7;
    ParameterParser p;
    p.RegisterEngineSwitch("asr.enabled", &enabled, "switch");
    check(
        rejection([&] { p.Set("asr.enabled", "maybe"); }).find("asr.enabled") !=
                std::string::npos &&
            enabled == 7,
        "a bad engine switch value is refused");

    // The C ABI libraries' switch: validated, then ignored, so server files load unchanged.
    const std::string path =
        write_temp("nemo_speech_test_parameter_parser_switch.yaml", "asr:\n  enabled: auto\n");
    Parsed ignored;
    nemo_speech::common::RegisterIgnoredEngineSwitch(ignored.parser, "asr");
    check(
        rejection([&] { ignored.parser.ApplyYaml(path, {"asr"}); }).empty() &&
            ignored.cfg == Config{},
        "the ignored switch loads from a server file");
    std::remove(path.c_str());
    check(
        !rejection([&] { ignored.parser.Set("asr.enabled", "maybe"); }).empty(),
        "the ignored switch is still validated");
}

void
test_bounded_int() {
    using nemo_speech::common::detail::to_int;
    check(to_int("k", "-1", -1, 4) == -1 && to_int("k", "4", -1, 4) == 4, "bounds are inclusive");
    check(
        rejection([] { to_int("k", "5", -1, 4); }).find("k: 5 is outside [-1, 4]") !=
            std::string::npos,
        "above the range");
    check(!rejection([] { to_int("k", "-2", -1, 4); }).empty(), "below the range");
    check(!rejection([] { to_int("k", "x", -1, 4); }).empty(), "not an int");
}

}  // namespace

int
main() {
    test_set();
    test_overrides();
    test_yaml();
    test_read_config_file();
    test_engine_switch();
    test_bounded_int();
    if (failures) {
        std::cerr << "parameter_parser: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "parameter_parser: OK\n";
    return 0;
}
