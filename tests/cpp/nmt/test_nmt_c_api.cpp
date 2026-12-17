// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// NMT C ABI: language pairs and advanced configuration (config_file, overrides,
// config_help) with no model, then - when NEMO_SPEECH_TEST_NMT_MODEL is set -
// model name and a translation through overrides. NEMO_SPEECH_TEST_NMT_GPU
// selects the device (default -1, CPU).
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "nemo_speech/nmt.h"

namespace {

void
require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << " (last error: " << nemo_speech_nmt_last_error()
                  << ")\n";
        std::exit(1);
    }
}

bool
contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

std::string
write_file(const std::string& name, const std::string& text) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path) << text;
    return path.string();
}

nemo_speech_nmt_translator_config
base_config() {
    nemo_speech_nmt_translator_config cfg{};
    cfg.size = sizeof(cfg);
    return cfg;
}

nemo_speech_nmt_status
create_fails(const nemo_speech_nmt_translator_config& cfg) {
    nemo_speech_nmt_translator* tr = nullptr;
    const nemo_speech_nmt_status status = nemo_speech_nmt_create(&cfg, &tr);
    require(status != NEMO_SPEECH_NMT_OK && tr == nullptr, "create was expected to fail");
    return status;
}

void
test_language_pairs() {
    const size_t n = nemo_speech_nmt_language_pair_count();
    require(n > 0, "language pairs");
    bool en_de = false, de_en = false;
    for (size_t i = 0; i < n; ++i) {
        const std::string src = nemo_speech_nmt_language_pair_source(i);
        const std::string tgt = nemo_speech_nmt_language_pair_target(i);
        require(!src.empty() && !tgt.empty(), "pair codes are non-empty");
        require(src == "en" || tgt == "en", "every pair has English on one side");
        en_de = en_de || (src == "en" && tgt == "de");
        de_en = de_en || (src == "de" && tgt == "en");
    }
    require(en_de && de_en, "en-de and de-en are supported");
    require(std::string(nemo_speech_nmt_language_pair_source(n)).empty(), "source out of range");
    require(std::string(nemo_speech_nmt_language_pair_target(n)).empty(), "target out of range");
    std::printf("%zu language pairs\n", n);
}

// Counts below 1 are rejected whichever layer sets them, before the model is read: n_ctx 0 used
// to reach llama.cpp, which aborted the process on the empty prefill batch.
void
test_numeric_limits() {
    const auto rejected = [](const nemo_speech_nmt_translator_config& cfg, const char* key) {
        require(
            create_fails(cfg) == NEMO_SPEECH_NMT_ERROR_INVALID_ARGUMENT,
            std::string(key) + " below 1 is an invalid argument");
        require(
            contains(
                nemo_speech_nmt_last_error(), std::string("nmt.") + key + " must be at least 1"),
            std::string("the error names nmt.") + key);
    };
    for (const char* key : {"model.n_ctx", "generation.max_new_tokens", "pool.contexts"}) {
        for (const char* value : {"0", "-3"}) {
            const std::string setting = std::string(key) + "=" + value;
            const char* overrides[] = {
                "model.path=/nonexistent/limits.gguf", "backend.gpu=-1", setting.c_str()};
            auto cfg = base_config();
            cfg.overrides = overrides;
            cfg.override_count = 3;
            rejected(cfg, key);
        }
    }
    const std::string file = write_file(
        "nemo_speech_test_nmt_limits.yaml",
        "nmt:\n  model:\n    path: /nonexistent/limits.gguf\n    n_ctx: 0\n"
        "  backend:\n    gpu: -1\n");
    auto from_file = base_config();
    from_file.config_file = file.c_str();
    rejected(from_file, "model.n_ctx");
    std::filesystem::remove(file);

    // The typed structs: 0 keeps the default, a negative count is rejected.
    nemo_speech_nmt_backend_config backend{};
    backend.size = sizeof(backend);
    backend.gpu = -1;
    nemo_speech_nmt_model_config model{};
    model.size = sizeof(model);
    model.path = "/nonexistent/limits.gguf";
    nemo_speech_nmt_generation_config generation{};
    generation.size = sizeof(generation);
    nemo_speech_nmt_pool_config pool{};
    pool.size = sizeof(pool);
    auto typed = base_config();
    typed.backend = &backend;
    typed.model = &model;
    typed.generation = &generation;
    typed.pool = &pool;
    require(create_fails(typed) == NEMO_SPEECH_NMT_ERROR_RUNTIME, "typed 0 keeps the defaults");
    require(contains(nemo_speech_nmt_last_error(), "failed to load model"), "defaults load");
    model.n_ctx = -1;
    rejected(typed, "model.n_ctx");
    model.n_ctx = 0;
    generation.max_new_tokens = -1;
    rejected(typed, "generation.max_new_tokens");
    generation.max_new_tokens = 0;
    pool.contexts = -1;
    rejected(typed, "pool.contexts");
}

// backend.gpu names one device or the CPU (-1); a GPU this process does not have is an invalid
// argument before the model is read, not a model spread over the GPUs it has.
void
test_device_selection() {
    const auto rejected = [](const char* gpu, const char* message) {
        const std::string setting = std::string("backend.gpu=") + gpu;
        const char* overrides[] = {"model.path=/nonexistent/device.gguf", setting.c_str()};
        auto cfg = base_config();
        cfg.overrides = overrides;
        cfg.override_count = 2;
        require(
            create_fails(cfg) == NEMO_SPEECH_NMT_ERROR_INVALID_ARGUMENT,
            setting + " is an invalid argument");
        require(contains(nemo_speech_nmt_last_error(), message), setting + " names the problem");
    };
    rejected("-2", "must be -1 (CPU) or a GPU index");
    rejected("1024", "this process has no GPU 1024");
}

void
test_config_without_model() {
    const char* help = nemo_speech_nmt_config_help();
    require(help && help == nemo_speech_nmt_config_help(), "config help is static");
    for (const char* key :
         {"--nmt.model.path", "--nmt.backend.gpu", "--nmt.pool.contexts",
          "--nmt.generation.max_new_tokens", "--nmt.verbose"})
        require(contains(help, key), std::string("config help lists ") + key);

    // Parsing (malformed overrides, unknown keys, files, sections) is tested once, in
    // test_parameter_parser; this checks what the NMT library adds: its keys, its struct sizes
    // and where the typed fields fall between config_file and overrides. A model path that
    // gets through names itself when loading fails.
    {
        const char* overrides[] = {"model.n_ctx=512", "bogus.key=1"};
        auto cfg = base_config();
        cfg.overrides = overrides;
        cfg.override_count = 2;
        require(create_fails(cfg) == NEMO_SPEECH_NMT_ERROR_INVALID_ARGUMENT, "unknown key");
        require(
            contains(nemo_speech_nmt_last_error(), "unknown key 'nmt.bogus.key'"),
            "an override names its nmt. key");
    }
    // Pre-config_file struct size: tail fields ignored.
    {
        const char* overrides[] = {"nmt.bogus.key=1"};
        auto cfg = base_config();
        cfg.overrides = overrides;
        cfg.override_count = 1;
        cfg.size = offsetof(nemo_speech_nmt_translator_config, config_file);
        require(create_fails(cfg) == NEMO_SPEECH_NMT_ERROR_INVALID_ARGUMENT, "old size");
        require(
            contains(nemo_speech_nmt_last_error(), "model.path is required"),
            "old-size struct ignores overrides");
    }
    // Defaults, then config_file, then the typed structs, then overrides.
    const std::string file = write_file(
        "nemo_speech_test_nmt_c_api.yaml",
        "tts:\n  not-an-nmt-key: 1\nnmt:\n  model:\n    path: /nonexistent/file.gguf\n"
        "  backend:\n    gpu: -1\n");
    {
        nemo_speech_nmt_model_config model{};
        model.size = sizeof(model);
        auto cfg = base_config();
        cfg.model = &model;
        cfg.config_file = file.c_str();
        create_fails(cfg);
        require(
            contains(nemo_speech_nmt_last_error(), "/nonexistent/file.gguf"),
            "config_file supplies model.path; a NULL typed path keeps it");
        model.path = "/nonexistent/typed.gguf";
        create_fails(cfg);
        require(
            contains(nemo_speech_nmt_last_error(), "/nonexistent/typed.gguf"),
            "the typed path overrides config_file");
        const char* overrides[] = {"model.path=/nonexistent/override.gguf"};
        cfg.overrides = overrides;
        cfg.override_count = 1;
        create_fails(cfg);
        require(
            contains(nemo_speech_nmt_last_error(), "/nonexistent/override.gguf"),
            "overrides apply after the typed path");
    }
    std::filesystem::remove(file);
    // The shipped CLI/server examples load unchanged (nmt.enabled is accepted);
    // create then fails only on their model path.
    for (const char* name : {"nmt.example.yaml", "server.example.yaml"}) {
        const std::string path = std::string(NEMO_SPEECH_SOURCE_DIR) + "/config/" + name;
        const char* overrides[] = {"backend.gpu=-1"};
        auto cfg = base_config();
        cfg.config_file = path.c_str();
        cfg.overrides = overrides;
        cfg.override_count = 1;
        create_fails(cfg);
        const std::string err = nemo_speech_nmt_last_error();
        require(contains(err, "failed to load model"), std::string(name) + " loads: " + err);
    }
}

void
test_with_model(const char* path, const char* gpu) {
    const std::string path_override = std::string("model.path=") + path;
    const std::string gpu_override = std::string("backend.gpu=") + (gpu ? gpu : "-1");
    const char* overrides[] = {
        path_override.c_str(), gpu_override.c_str(), "generation.max_new_tokens=64"};
    auto cfg = base_config();
    cfg.overrides = overrides;
    cfg.override_count = 3;
    nemo_speech_nmt_translator* tr = nullptr;
    require(nemo_speech_nmt_create(&cfg, &tr) == NEMO_SPEECH_NMT_OK && tr, "create");
    const std::string name = nemo_speech_nmt_model_name(tr);
    require(!name.empty() && contains(path, name), "model name is the GGUF stem: " + name);

    const char* texts[] = {"Good morning, how are you today?"};
    nemo_speech_nmt_result* result = nullptr;
    require(
        nemo_speech_nmt_translate(tr, texts, 1, "en", "de", &result) == NEMO_SPEECH_NMT_OK,
        "translate");
    require(nemo_speech_nmt_result_count(result) == 1, "one translation");
    const std::string out = nemo_speech_nmt_result_text(result, 0);
    std::printf("model=%s en->de: %s\n", name.c_str(), out.c_str());
    require(contains(out, "Morgen"), "translation mentions Morgen");
    nemo_speech_nmt_result_destroy(result);
    nemo_speech_nmt_destroy(tr);
}

}  // namespace

int
main() {
    require(std::string(nemo_speech_nmt_model_name(nullptr)).empty(), "NULL model name");
    test_language_pairs();
    test_config_without_model();
    test_numeric_limits();
    test_device_selection();
    std::printf("config tests OK\n");

    const char* path = std::getenv("NEMO_SPEECH_TEST_NMT_MODEL");
    if (!path || !*path) {
        std::printf("[SKIP] model tests: set NEMO_SPEECH_TEST_NMT_MODEL\n");
        return 0;
    }
    test_with_model(path, std::getenv("NEMO_SPEECH_TEST_NMT_GPU"));
    std::printf("[NMT C ABI OK]\n");
    return 0;
}
