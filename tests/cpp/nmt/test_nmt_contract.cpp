// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstring>
#include <thread>

#include "generation.h"
#include "nemo_speech/nmt.h"

#define CHECK(expr)                                                                 \
    do {                                                                            \
        if (!(expr)) {                                                              \
            std::fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #expr); \
            return 1;                                                               \
        }                                                                           \
    } while (0)

int
main() {
    using nemo_speech::nmt::generation_limit;
    CHECK(generation_limit(1023, 1024, 256) == 1);
    CHECK(generation_limit(768, 1024, 256) == 256);
    CHECK(generation_limit(100, 1024, 256) == 256);
    for (int length : {1024, 1025}) {
        try {
            generation_limit(length, 1024, 256);
            return 1;
        }
        catch (const std::invalid_argument&) {
        }
    }

    CHECK(nemo_speech_nmt_create(nullptr, nullptr) == NEMO_SPEECH_NMT_ERROR_INVALID_ARGUMENT);
    CHECK(std::strstr(nemo_speech_nmt_last_error(), "output"));
    bool other = false;
    std::thread worker([&] {
        nemo_speech_nmt_translator* translator = nullptr;
        other = nemo_speech_nmt_create(nullptr, &translator) ==
                    NEMO_SPEECH_NMT_ERROR_INVALID_ARGUMENT &&
                std::strstr(nemo_speech_nmt_last_error(), "model.path");
    });
    worker.join();
    CHECK(other && std::strstr(nemo_speech_nmt_last_error(), "output"));

    // Reject a nonexistent ordinal before touching any weights, including CPU-only builds.
    nemo_speech_nmt_backend_config backend{sizeof(backend), INT32_MAX};
    nemo_speech_nmt_model_config model{sizeof(model), "missing.gguf", 1024};
    nemo_speech_nmt_translator_config config{};
    config.size = sizeof(config);
    config.backend = &backend;
    config.model = &model;
    nemo_speech_nmt_translator* translator = nullptr;
    CHECK(nemo_speech_nmt_create(&config, &translator) == NEMO_SPEECH_NMT_ERROR_INVALID_ARGUMENT);
    CHECK(!translator && std::strstr(nemo_speech_nmt_last_error(), "GPU device index"));

    int sentinel = 0;
    auto* result = reinterpret_cast<nemo_speech_nmt_result*>(&sentinel);
    CHECK(
        nemo_speech_nmt_translate(nullptr, nullptr, 0, nullptr, nullptr, &result) ==
        NEMO_SPEECH_NMT_ERROR_INVALID_ARGUMENT);
    CHECK(!result);
    CHECK(std::strcmp(nemo_speech_nmt_last_error(), "translator is required") == 0);
    return 0;
}
