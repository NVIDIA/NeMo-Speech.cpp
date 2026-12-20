// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// tts.phonon-normalizer: by default Phonon uses only its own normalizer, even with a TN grammar
// configured, and digits reach the model. With "nemo", the Synthesizer runs NeMo (Sparrowhawk)
// TN on the request text before Phonon's planner, as it does for MagpieTTS. "nemo" without a
// usable grammar, or an unknown value, fails at construction.
//
// Needs NEMO_SPEECH_TEST_PHONON_GGUF (a Phonon GGUF) and NEMO_SPEECH_TEST_TN_MODEL_DIR (or
// TN_MODEL_DIR: a TN grammar root such as tn_configs/, or its en/ directory), and a build with
// NEMO_SPEECH_WITH_NORM=ON. Exits 77 (skipped) otherwise.

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#include "tts/synthesizer.h"

namespace {

namespace tts = nemo_speech::tts;

int failures = 0;

void
expect(bool ok, const std::string& what) {
    std::fprintf(stderr, "%s: %s\n", ok ? "ok" : "FAIL", what.c_str());
    failures += ok ? 0 : 1;
}

bool
contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

const char*
env(const char* name) {
    const char* value = std::getenv(name);
    return value && *value ? value : nullptr;
}

std::unique_ptr<tts::Synthesizer>
make_synthesizer(
    const std::string& gguf, const std::string& tn_dir, const std::string& normalizer) {
    tts::SynthesizerConfig config;
    config.runtime.magpie_model = gguf;
    config.runtime.magpie_cpu = true;  // only prepare() runs; no GPU needed
    config.runtime.threads = 1;
    config.runtime.max_streams = 1;
    config.runtime.phonon_normalizer = normalizer;
    config.text_normalizer_model_dir = tn_dir;
    return std::make_unique<tts::Synthesizer>(std::move(config));
}

tts::PreparedSynthesis
prepare(const tts::Synthesizer& synth, const std::string& text) {
    tts::SynthesisRequest request;
    request.text = text;
    request.language_code = "en-US";
    return synth.prepare(request);
}

}  // namespace

int
main() {
    const char* gguf = env("NEMO_SPEECH_TEST_PHONON_GGUF");
    const char* tn_dir = env("NEMO_SPEECH_TEST_TN_MODEL_DIR");
    if (!tn_dir)
        tn_dir = env("TN_MODEL_DIR");
    if (!gguf || !tn_dir) {
        std::fprintf(
            stderr, "skip: set NEMO_SPEECH_TEST_PHONON_GGUF and NEMO_SPEECH_TEST_TN_MODEL_DIR\n");
        return 77;
    }
    const std::string text = "I paid $12.50 for 2 tickets on 12/31/2023.";
    try {
        // Default: a configured grammar is loaded but Phonon keeps its own normalizer.
        const auto native_ptr = make_synthesizer(gguf, tn_dir, "phonon");
        const tts::Synthesizer& native = *native_ptr;
        if (!native.text_normalization_enabled()) {
            std::fprintf(stderr, "skip: built without NEMO_SPEECH_WITH_NORM\n");
            return 77;
        }
        const tts::PreparedSynthesis plain = prepare(native, text);
        std::fprintf(stderr, "phonon: %s\n", plain.metadata.processed_text.c_str());
        expect(
            contains(plain.metadata.processed_text, "12 dollars and 50 cents"),
            "by default Phonon's own normalizer runs alone and keeps the digits");
        expect(plain.normalizer_ms == 0.0, "no TN time by default");

        const auto nemo_ptr = make_synthesizer(gguf, tn_dir, "nemo");
        const tts::Synthesizer& nemo = *nemo_ptr;
        const tts::PreparedSynthesis tn = prepare(nemo, text);
        const std::string& spoken = tn.metadata.processed_text;
        std::fprintf(stderr, "nemo: %s\n", spoken.c_str());
        expect(contains(spoken, "twelve dollars fifty cents"), "TN verbalizes the amount");
        expect(contains(spoken, "two tickets"), "TN verbalizes the count");
        expect(contains(spoken, "thirty first"), "TN verbalizes the date");
        expect(
            spoken.find_first_of("0123456789$/") == std::string::npos,
            "no digits, currency or slashes reach Phonon");
        size_t chunk_tokens = 0;
        for (const auto& c : tn.token_chunks) chunk_tokens += c.size();
        expect(
            !tn.tokens.empty() && tn.tokens.size() == chunk_tokens,
            "the chunks carry all the tokens");
        expect(tn.normalizer_ms > 0.0, "the TN time is reported");

        // Text TN has nothing to do with passes through unchanged.
        const std::string words = "Hello there, how are you?";
        expect(
            prepare(nemo, words).tokens == prepare(native, words).tokens,
            "plain words tokenize the same either way");

        auto rejects = [&](const std::string& dir, const std::string& normalizer) {
            try {
                make_synthesizer(gguf, dir, normalizer);
            }
            catch (const std::invalid_argument& e) {
                std::fprintf(stderr, "  rejected: %s\n", e.what());
                return true;
            }
            return false;
        };
        expect(rejects("", "nemo"), "nemo without a TN grammar is rejected");
        expect(rejects(tn_dir, "wfst"), "an unknown normalizer is rejected");
        expect(!rejects("", "phonon"), "phonon needs no TN grammar");
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
