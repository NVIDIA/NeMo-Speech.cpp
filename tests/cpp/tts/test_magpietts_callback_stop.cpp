// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A PCM callback that returns false stops synthesis: synthesize() returns without throwing, its
// stats cover the audio produced so far, and the runtime synthesizes again afterwards. Runs one
// request at a time and with in-flight batching.
//
// Needs NEMO_SPEECH_TEST_TTS_MODEL, NEMO_SPEECH_TEST_CODEC_MODEL and
// NEMO_SPEECH_TEST_TOKENIZER_DIR; skipped without them.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "tts/magpietts/runtime.h"
#include "tts/tokenizer/tokenizer.h"

namespace tts = nemo_speech::tts;

namespace {

int failures = 0;

void
check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

std::string
env(const char* name) {
    const char* value = std::getenv(name);
    return value ? value : "";
}

void
run(const tts::MagpieRuntimeConfig& config, const std::vector<std::vector<int32_t>>& chunks) {
    const std::string mode = "max_batch_size " + std::to_string(config.max_batch_size) + ": ";
    try {
        tts::MagpieTtsRuntime runtime(config);

        int stopped_chunks = 0;
        const tts::MagpieSynthesisStats stopped =
            runtime.synthesize(chunks, tts::MagpieSynthesisOptions{}, [&](const std::string&) {
                ++stopped_chunks;
                return false;
            });
        check(stopped_chunks == 1, mode + "no audio after the callback stopped synthesis");
        check(stopped.generated_frames > 0, mode + "a stopped request reports its frames");
        check(stopped.elapsed_s > 0.0, mode + "a stopped request reports its elapsed time");

        size_t bytes = 0;
        const tts::MagpieSynthesisStats full =
            runtime.synthesize(chunks, tts::MagpieSynthesisOptions{}, [&](const std::string& pcm) {
                bytes += pcm.size();
                return true;
            });
        check(bytes > 0, mode + "the runtime synthesizes after a stopped request");
        check(
            full.generated_frames > stopped.generated_frames,
            mode + "the stopped request ended early");
    }
    catch (const std::exception& e) {
        check(false, mode + e.what());
    }
}

}  // namespace

int
main() {
    tts::MagpieRuntimeConfig config;
    config.magpie_model = env("NEMO_SPEECH_TEST_TTS_MODEL");
    config.codec_model = env("NEMO_SPEECH_TEST_CODEC_MODEL");
    const std::string tokenizer_dir = env("NEMO_SPEECH_TEST_TOKENIZER_DIR");
    if (config.magpie_model.empty() || config.codec_model.empty() || tokenizer_dir.empty()) {
        std::printf("SKIP: set NEMO_SPEECH_TEST_TTS_MODEL, _CODEC_MODEL and _TOKENIZER_DIR\n");
        return 77;
    }
    config.seed = 1234;

    tts::MagpieNativeTokenizer tokenizer(tokenizer_dir);
    std::vector<std::vector<int32_t>> chunks;
    for (const auto& chunk :
         tokenizer
             .tokenize(
                 "A considerably longer sentence keeps decoding well after the first audio chunk, "
                 "so the callback stops it in the middle.",
                 "en-US")
             .chunks) {
        chunks.push_back(chunk.tokens);
    }

    for (const int max_batch_size : {1, 2}) {
        config.max_batch_size = max_batch_size;
        run(config, chunks);
    }
    if (failures == 0) {
        std::printf("magpietts callback stop: ok\n");
    }
    return failures == 0 ? 0 : 1;
}
