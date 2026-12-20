// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// NeMo (Sparrowhawk) text normalization in front of Phonon. With a TN grammar configured, the
// Synthesizer verbalizes the request text before Phonon's own planner, as it does for MagpieTTS;
// without one, Phonon's normalizer alone runs and digits reach the model unchanged.
//
// Needs NEMO_SPEECH_TEST_PHONON_GGUF (a Phonon GGUF) and NEMO_SPEECH_TEST_TN_MODEL_DIR (or
// TN_MODEL_DIR: a TN grammar root such as tn_configs/, or its en/ directory), and a build with
// NEMO_SPEECH_WITH_NORM=ON. Exits 77 (skipped) otherwise.

#include <cstdio>
#include <cstdlib>
#include <memory>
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
make_synthesizer(const std::string& gguf, const std::string& tn_dir) {
    tts::SynthesizerConfig config;
    config.runtime.magpie_model = gguf;
    config.runtime.magpie_cpu = true;  // only prepare() runs; no GPU needed
    config.runtime.threads = 1;
    config.runtime.max_streams = 1;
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
        const auto with_tn_ptr = make_synthesizer(gguf, tn_dir);
        const tts::Synthesizer& with_tn = *with_tn_ptr;
        if (!with_tn.text_normalization_enabled()) {
            std::fprintf(stderr, "skip: built without NEMO_SPEECH_WITH_NORM\n");
            return 77;
        }
        const tts::PreparedSynthesis tn = prepare(with_tn, text);
        const std::string& spoken = tn.metadata.processed_text;
        std::fprintf(stderr, "with TN: %s\n", spoken.c_str());
        expect(contains(spoken, "twelve dollars fifty cents"), "TN verbalizes the amount");
        expect(contains(spoken, "two tickets"), "TN verbalizes the count");
        expect(contains(spoken, "thirty first"), "TN verbalizes the date");
        expect(
            spoken.find_first_of("0123456789$/") == std::string::npos,
            "no digits, currency or slashes reach Phonon");
        expect(
            !tn.tokens.empty() && tn.tokens.size() ==
                                      [&] {
                                          size_t n = 0;
                                          for (const auto& c : tn.token_chunks) n += c.size();
                                          return n;
                                      }(),
            "the chunks carry all the tokens");
        expect(tn.normalizer_ms > 0.0, "the TN time is reported");

        // Without a grammar the Phonon path is unchanged: its own normalizer keeps the digits.
        const auto without_tn_ptr = make_synthesizer(gguf, "");
        const tts::Synthesizer& without_tn = *without_tn_ptr;
        expect(!without_tn.text_normalization_enabled(), "no grammar, no TN");
        const tts::PreparedSynthesis plain = prepare(without_tn, text);
        std::fprintf(stderr, "without TN: %s\n", plain.metadata.processed_text.c_str());
        expect(
            contains(plain.metadata.processed_text, "12 dollars and 50 cents"),
            "Phonon's normalizer alone keeps the digits");
        expect(plain.normalizer_ms == 0.0, "no TN time without a grammar");

        // Text TN has nothing to do with passes through unchanged.
        const tts::PreparedSynthesis words = prepare(with_tn, "Hello there, how are you?");
        const tts::PreparedSynthesis words_plain = prepare(without_tn, "Hello there, how are you?");
        expect(words.tokens == words_plain.tokens, "plain words tokenize the same with TN");
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
