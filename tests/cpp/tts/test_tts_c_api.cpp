// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// TTS C ABI: advanced configuration (config_file, overrides, config_help) with no
// model, then - when NEMO_SPEECH_TEST_TTS_MODEL, NEMO_SPEECH_TEST_CODEC_MODEL and
// NEMO_SPEECH_TEST_TOKENIZER_DIR are set - introspection, warmup and the
// prepare/synthesize split against real models.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "nemo_speech/tts.h"

namespace {

void
require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << " (last error: " << nemo_speech_tts_last_error()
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

nemo_speech_tts_synthesizer_config
base_config() {
    nemo_speech_tts_synthesizer_config cfg{};
    cfg.size = sizeof(cfg);
    return cfg;
}

// Create, expecting failure; returns the status and leaves last_error set.
nemo_speech_tts_status
create_fails(const nemo_speech_tts_synthesizer_config& cfg) {
    nemo_speech_tts_synthesizer* synth = nullptr;
    const nemo_speech_tts_status status = nemo_speech_tts_create(&cfg, &synth);
    require(status != NEMO_SPEECH_TTS_OK && synth == nullptr, "create was expected to fail");
    return status;
}

void
test_config_help() {
    const char* help = nemo_speech_tts_config_help();
    require(help && help == nemo_speech_tts_config_help(), "config help is static");
    for (const char* key :
         {"--tts.magpie-model", "--tts.codec-model", "--tts.tokenizer-model-dir",
          "--tts.magpie-cpu", "--tts.sampling-backend", "--tts.warmup-text"})
        require(contains(help, key), std::string("config help lists ") + key);
}

// Parsing (malformed overrides, unknown keys, files, sections) is tested once, in
// test_parameter_parser; this checks what the TTS library adds: its keys, its struct sizes and
// where the typed fields fall between config_file and overrides.
void
test_config_without_model() {
    // Overrides reach the tts: keys before any model is loaded.
    {
        const char* overrides[] = {"steps=12", "bogus-key=1"};
        auto cfg = base_config();
        cfg.overrides = overrides;
        cfg.override_count = 2;
        require(create_fails(cfg) == NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT, "unknown key status");
        require(
            contains(nemo_speech_tts_last_error(), "unknown key 'tts.bogus-key'"),
            "an override names its tts. key");
    }
    // A caller built against the pre-config_file header: tail fields ignored,
    // even when they hold garbage.
    {
        const char* overrides[] = {"tts.bogus-key=1"};
        auto cfg = base_config();
        cfg.overrides = overrides;
        cfg.override_count = 1;
        cfg.size = offsetof(nemo_speech_tts_synthesizer_config, config_file);
        require(create_fails(cfg) == NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT, "old size");
        require(
            contains(nemo_speech_tts_last_error(), "magpie_model is required"),
            "old-size struct ignores overrides");
    }

    // Defaults, then config_file, then the typed structs, then overrides. Model paths that load
    // get as far as reading the (missing) files.
    const std::string loads = "failed to load MagpieTTS/NanoCodec GGUFs";
    const std::string file = write_file(
        "nemo_speech_test_tts_c_api.yaml",
        "asr:\n  not-a-tts-key: 1\n"
        "tts:\n  magpie-model: /nonexistent/magpie.gguf\n"
        "  codec-model: /nonexistent/codec.gguf\n  steps: 20\n");
    nemo_speech_tts_model_config model{};
    model.size = sizeof(model);
    auto cfg = base_config();
    cfg.model = &model;
    cfg.config_file = file.c_str();
    create_fails(cfg);
    require(
        contains(nemo_speech_tts_last_error(), loads),
        "config_file supplies the model paths; NULL typed strings keep them");
    model.magpie_model = "";
    create_fails(cfg);
    require(
        contains(nemo_speech_tts_last_error(), "magpie_model is required"),
        "a non-NULL typed string overrides config_file");
    model.magpie_model = nullptr;
    const char* overrides[] = {"magpie-model="};
    cfg.overrides = overrides;
    cfg.override_count = 1;
    create_fails(cfg);
    require(
        contains(nemo_speech_tts_last_error(), "magpie_model is required"),
        "overrides apply after config_file");
    std::filesystem::remove(file);

    // The shipped CLI/server examples load unchanged (server-only keys such as
    // tts.enabled are accepted); create then fails only on their model paths.
    for (const char* name : {"tts.example.yaml", "server.example.yaml"}) {
        const std::string path = std::string(NEMO_SPEECH_SOURCE_DIR) + "/config/" + name;
        auto example = base_config();
        example.config_file = path.c_str();
        create_fails(example);
        const std::string err = nemo_speech_tts_last_error();
        require(contains(err, loads), std::string(name) + " loads: " + err);
    }
}

struct PcmCollector {
    std::vector<uint8_t> bytes;
};

bool
collect(const uint8_t* pcm, size_t n, void* user_data) {
    auto* sink = static_cast<PcmCollector*>(user_data);
    sink->bytes.insert(sink->bytes.end(), pcm, pcm + n);
    return true;
}

// Token IDs outside the text vocabulary are rejected before synthesis starts (on the CPU
// backend the embedding lookup would abort the process).
void
test_out_of_vocabulary_tokens(nemo_speech_tts_synthesizer* synth) {
    const nemo_speech_tts_synthesis_options opt = nemo_speech_tts_synthesis_options_default();
    const std::vector<std::vector<int32_t>> bad = {{-1}, {10, 20, INT32_MAX}, {1 << 20, 10}};
    PcmCollector sink;
    for (const auto& tokens : bad) {
        require(
            nemo_speech_tts_synthesize_tokens(
                synth, &opt, tokens.data(), tokens.size(), collect, &sink, nullptr) ==
                NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT,
            "out-of-vocabulary token is rejected");
        require(
            contains(nemo_speech_tts_last_error(), "text vocabulary"), "out-of-vocabulary message");
    }
    require(sink.bytes.empty(), "no audio for rejected tokens");
}

bool
cancel_at_first_chunk(const uint8_t*, size_t, void* user_data) {
    ++*static_cast<int*>(user_data);
    return false;
}

// `synthesize(int* calls)` runs one request with cancel_at_first_chunk.
template <class F>
void
require_cancelled(const std::string& what, F&& synthesize) {
    int calls = 0;
    const nemo_speech_tts_status status = synthesize(&calls);
    require(status == NEMO_SPEECH_TTS_ERROR_CANCELLED, what + ": the callback cancels");
    require(calls == 1, what + ": no audio after the cancelling callback");
}

void
test_with_model(const char* magpie, const char* codec, const char* tokenizer) {
    nemo_speech_tts_model_config model{};
    model.size = sizeof(model);
    model.magpie_model = magpie;
    model.codec_model = codec;
    model.tokenizer_model_dir = tokenizer;
    // Force CPU and a short warmup through overrides (no typed field for magpie-cpu).
    const char* overrides[] = {
        "magpie-cpu=true", "codec-cpu=true", "lt-backend=cpu", "sampling-backend=cpu",
        "warmup-steps=4"};
    auto cfg = base_config();
    cfg.model = &model;
    cfg.overrides = overrides;
    cfg.override_count = sizeof(overrides) / sizeof(overrides[0]);

    nemo_speech_tts_synthesizer* synth = nullptr;
    require(nemo_speech_tts_create(&cfg, &synth) == NEMO_SPEECH_TTS_OK && synth, "create");

    // Introspection.
    const std::string name = nemo_speech_tts_model_name(synth);
    require(!name.empty(), "model name");
    require(
        std::string(nemo_speech_tts_default_language_code(synth)) == "en-US", "default language");
    const int32_t speaker = nemo_speech_tts_default_speaker(synth);
    require(speaker >= 0 && speaker < nemo_speech_tts_speaker_count(synth), "default speaker");
    const size_t n_lang = nemo_speech_tts_language_count(synth);
    require(n_lang > 0, "tokenizer languages");
    bool has_en = false;
    for (size_t i = 0; i < n_lang; ++i)
        has_en = has_en || std::string(nemo_speech_tts_language(synth, i)).rfind("en", 0) == 0;
    require(has_en, "English is supported");
    require(std::string(nemo_speech_tts_language(synth, n_lang)).empty(), "language out of range");
    require(!nemo_speech_tts_text_normalization_enabled(synth), "no TN without a TN dir");
    std::printf(
        "model=%s speakers=%d languages=%zu default_speaker=%d\n", name.c_str(),
        nemo_speech_tts_speaker_count(synth), n_lang, speaker);

    require(nemo_speech_tts_warmup(synth, nullptr) == NEMO_SPEECH_TTS_OK, "warmup (default)");
    // Rejected requests leave the synthesizer usable for the checks below.
    test_out_of_vocabulary_tokens(synth);

    // Prepare, inspect, synthesize twice: same audio with a fixed seed.
    nemo_speech_tts_synthesis_options opt = nemo_speech_tts_synthesis_options_default();
    opt.seed = 1234;
    opt.speaker = 1;
    const char* text = "Hello there, this is a test.";
    nemo_speech_tts_prepared* prepared = nullptr;
    require(
        nemo_speech_tts_prepare_text(synth, &opt, text, &prepared) == NEMO_SPEECH_TTS_OK &&
            prepared,
        "prepare");
    require(std::string(nemo_speech_tts_prepared_text(prepared)) == text, "prepared text");
    require(
        !std::string(nemo_speech_tts_prepared_processed_text(prepared)).empty(), "processed text");
    require(
        std::string(nemo_speech_tts_prepared_language_code(prepared)).rfind("en", 0) == 0,
        "prepared language");
    require(
        !std::string(nemo_speech_tts_prepared_tokenizer_name(prepared)).empty(), "tokenizer name");
    require(nemo_speech_tts_prepared_speaker(prepared) == 1, "prepared speaker");
    const size_t n_tokens = nemo_speech_tts_prepared_token_count(prepared);
    require(n_tokens > 0 && nemo_speech_tts_prepared_tokens(prepared) != nullptr, "tokens");
    require(nemo_speech_tts_prepared_chunk_count(prepared) >= 1, "chunks");
    std::printf(
        "prepared: '%s' -> '%s' lang=%s tokenizer=%s tokens=%zu chunks=%zu\n",
        nemo_speech_tts_prepared_text(prepared), nemo_speech_tts_prepared_processed_text(prepared),
        nemo_speech_tts_prepared_language_code(prepared),
        nemo_speech_tts_prepared_tokenizer_name(prepared), n_tokens,
        nemo_speech_tts_prepared_chunk_count(prepared));

    PcmCollector first, second, direct;
    nemo_speech_tts_synthesis_stats stats = nemo_speech_tts_synthesis_stats_default();
    require(
        nemo_speech_tts_synthesize_prepared(synth, prepared, collect, &first, &stats) ==
            NEMO_SPEECH_TTS_OK,
        "synthesize prepared");
    require(!first.bytes.empty() && stats.samples_written * 2 == first.bytes.size(), "audio");
    require(
        nemo_speech_tts_synthesize_prepared(synth, prepared, collect, &second, nullptr) ==
            NEMO_SPEECH_TTS_OK,
        "synthesize prepared again");
    require(first.bytes == second.bytes, "a reused prepared request reproduces its audio");
    require(
        nemo_speech_tts_synthesize_text(synth, &opt, text, collect, &direct, nullptr) ==
            NEMO_SPEECH_TTS_OK,
        "synthesize text");
    require(first.bytes == direct.bytes, "prepare + synthesize matches synthesize_text");
    std::printf("synthesized %zu bytes twice, identical\n", first.bytes.size());

    // The tokens round-trip through synthesize_tokens for a single-chunk input.
    if (nemo_speech_tts_prepared_chunk_count(prepared) == 1) {
        PcmCollector tokens_audio;
        require(
            nemo_speech_tts_synthesize_tokens(
                synth, &opt, nemo_speech_tts_prepared_tokens(prepared), n_tokens, collect,
                &tokens_audio, nullptr) == NEMO_SPEECH_TTS_OK,
            "synthesize tokens");
        require(tokens_audio.bytes == first.bytes, "prepared tokens synthesize the same audio");

        // voice_name picks the speaker as for text: speaker 1 by name, not the default.
        require(nemo_speech_tts_default_speaker(synth) != 1, "speaker 1 is not the default");
        nemo_speech_tts_synthesis_options by_name = opt;
        by_name.speaker = -1;
        by_name.voice_name = nemo_speech_tts_speaker_name(synth, 1);
        PcmCollector named;
        require(
            nemo_speech_tts_synthesize_tokens(
                synth, &by_name, nemo_speech_tts_prepared_tokens(prepared), n_tokens, collect,
                &named, nullptr) == NEMO_SPEECH_TTS_OK,
            "synthesize tokens by voice name");
        require(named.bytes == first.bytes, "voice_name selects the speaker of token synthesis");
        by_name.voice_name = "no-such-voice";
        require(
            nemo_speech_tts_synthesize_tokens(
                synth, &by_name, nemo_speech_tts_prepared_tokens(prepared), n_tokens, collect,
                &named, nullptr) == NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT,
            "unknown voice_name is rejected for tokens");
    }

    // Returning false from the callback cancels every entry point with CANCELLED (not a
    // runtime error), and the next request is unaffected.
    require_cancelled("text", [&](int* calls) {
        return nemo_speech_tts_synthesize_text(
            synth, &opt, text, cancel_at_first_chunk, calls, nullptr);
    });
    require_cancelled("prepared", [&](int* calls) {
        return nemo_speech_tts_synthesize_prepared(
            synth, prepared, cancel_at_first_chunk, calls, nullptr);
    });
    require_cancelled("tokens", [&](int* calls) {
        return nemo_speech_tts_synthesize_tokens(
            synth, &opt, nemo_speech_tts_prepared_tokens(prepared), n_tokens, cancel_at_first_chunk,
            calls, nullptr);
    });
    PcmCollector after_cancel;
    require(
        nemo_speech_tts_synthesize_prepared(synth, prepared, collect, &after_cancel, nullptr) ==
            NEMO_SPEECH_TTS_OK,
        "synthesize after cancellation");
    require(after_cancel.bytes == first.bytes, "a cancelled request leaves no state behind");
    nemo_speech_tts_prepared_destroy(prepared);

    // Errors: empty text, NULL out.
    require(
        nemo_speech_tts_prepare_text(synth, &opt, "", &prepared) ==
            NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT,
        "empty text");
    require(
        nemo_speech_tts_prepare_text(synth, &opt, text, nullptr) ==
            NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT,
        "NULL out");

    // A prepared handle outlives its synthesizer, but no later synthesizer accepts it, even
    // one allocated at the freed handle's address.
    require(
        nemo_speech_tts_prepare_text(synth, &opt, text, &prepared) == NEMO_SPEECH_TTS_OK,
        "prepare before destroy");
    const auto old_address = reinterpret_cast<uintptr_t>(synth);
    nemo_speech_tts_destroy(synth);
    require(std::string(nemo_speech_tts_prepared_text(prepared)) == text, "prepared outlives");
    require(nemo_speech_tts_create(&cfg, &synth) == NEMO_SPEECH_TTS_OK && synth, "create again");
    PcmCollector stale;
    require(
        nemo_speech_tts_synthesize_prepared(synth, prepared, collect, &stale, nullptr) ==
            NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT,
        "a prepared handle of a destroyed synthesizer is rejected");
    require(contains(nemo_speech_tts_last_error(), "different synthesizer"), "stale message");
    require(stale.bytes.empty(), "no audio for a stale prepared handle");
    std::printf(
        "stale prepared handle rejected (synthesizer address %s)\n",
        reinterpret_cast<uintptr_t>(synth) == old_address ? "reused" : "not reused");
    nemo_speech_tts_prepared_destroy(prepared);
    nemo_speech_tts_destroy(synth);
}

}  // namespace

int
main() {
    // NULL-handle accessors never crash and return "" / 0.
    require(std::string(nemo_speech_tts_model_name(nullptr)).empty(), "NULL model name");
    require(nemo_speech_tts_language_count(nullptr) == 0, "NULL language count");
    require(std::string(nemo_speech_tts_prepared_text(nullptr)).empty(), "NULL prepared text");
    require(nemo_speech_tts_prepared_tokens(nullptr) == nullptr, "NULL prepared tokens");
    require(
        nemo_speech_tts_warmup(nullptr, nullptr) == NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT,
        "NULL warmup");

    test_config_help();
    test_config_without_model();
    std::printf("config tests OK\n");

    const char* magpie = std::getenv("NEMO_SPEECH_TEST_TTS_MODEL");
    const char* codec = std::getenv("NEMO_SPEECH_TEST_CODEC_MODEL");
    const char* tokenizer = std::getenv("NEMO_SPEECH_TEST_TOKENIZER_DIR");
    if (!magpie || !*magpie || !codec || !*codec || !tokenizer || !*tokenizer) {
        std::printf(
            "[SKIP] model tests: set NEMO_SPEECH_TEST_TTS_MODEL, NEMO_SPEECH_TEST_CODEC_MODEL "
            "and NEMO_SPEECH_TEST_TOKENIZER_DIR\n");
        return 0;
    }
    test_with_model(magpie, codec, tokenizer);
    std::printf("[TTS C ABI OK]\n");
    return 0;
}
