// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Optional model checks: tts_c_contract MAGPIE.gguf CODEC.gguf [TOKENIZER_DIR]
#include <stdio.h>
#include <string.h>

#include "nemo_speech/tts.h"

#define CHECK(expr)                                                                          \
    do {                                                                                     \
        if (!(expr)) {                                                                       \
            fprintf(stderr, "%d: %s (%s)\n", __LINE__, #expr, nemo_speech_tts_last_error()); \
            return 1;                                                                        \
        }                                                                                    \
    } while (0)

static const int32_t tokens[] = {10, 11, 12, 13, 14};

struct sink {
    nemo_speech_tts_synthesizer* synth;
    size_t calls;
    size_t stop;
    nemo_speech_tts_status nested;
};

static bool
receive_pcm(const uint8_t* pcm, size_t size, void* data) {
    struct sink* sink = (struct sink*)data;
    if (!pcm || !size)
        return false;
    if (++sink->calls != sink->stop)
        return true;
    // Must fail before waiting on the outer call's runtime lock.
    sink->nested =
        nemo_speech_tts_synthesize_tokens(sink->synth, NULL, tokens, 5, NULL, NULL, NULL);
    return false;
}

static int
exercise(nemo_speech_tts_synthesizer* synth, bool text) {
    nemo_speech_tts_synthesis_options opt = nemo_speech_tts_synthesis_options_default();
    opt.steps = 10;
    opt.seed = 1;
    opt.output_sample_rate = 16000;
    nemo_speech_tts_synthesis_stats stats;
    memset(&stats, 0xA5, sizeof(stats));
    const size_t prefix = offsetof(nemo_speech_tts_synthesis_stats, tokenizer_ms);
    stats.size = prefix + 1;  // Deliberately split the first double.
    const unsigned char* bytes = (const unsigned char*)&stats;
    size_t chunks = 0;
    // Establish the callback count, cancel at the first, middle and last
    // callbacks, then reuse the same handle and stats object successfully.
    for (int i = 0; i < 5; ++i) {
        struct sink sink = {synth, 0, 0, NEMO_SPEECH_TTS_OK};
        if (i == 1)
            sink.stop = 1;
        if (i == 2)
            sink.stop = (chunks + 1) / 2;
        if (i == 3)
            sink.stop = chunks;
        const nemo_speech_tts_status status =
            text ? nemo_speech_tts_synthesize_text(
                       synth, &opt, "Good morning.", receive_pcm, &sink, &stats)
                 : nemo_speech_tts_synthesize_tokens(
                       synth, &opt, tokens, 5, receive_pcm, &sink, &stats);
        if (sink.stop) {
            CHECK(status == NEMO_SPEECH_TTS_ERROR_CANCELLED);
            CHECK(sink.calls == sink.stop);
            CHECK(sink.nested == NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT);
        } else {
            CHECK(status == NEMO_SPEECH_TTS_OK);
            CHECK(sink.calls >= 3);
            chunks = sink.calls;
            CHECK(stats.sample_rate == opt.output_sample_rate && stats.samples_written > 0);
        }
        CHECK(stats.size == prefix + 1);
        for (size_t j = prefix; j < sizeof(stats); ++j) CHECK(bytes[j] == 0xA5);
    }
    return 0;
}

int
main(int argc, char** argv) {
    nemo_speech_tts_synthesizer* synth = NULL;
    nemo_speech_tts_runtime_config runtime = nemo_speech_tts_runtime_config_default();
    nemo_speech_tts_synthesis_options options = nemo_speech_tts_synthesis_options_default();
    nemo_speech_tts_synthesis_stats stats = nemo_speech_tts_synthesis_stats_default();
    CHECK(runtime.size == sizeof(runtime) && options.size == sizeof(options));
    CHECK(stats.size == sizeof(stats));
    CHECK(nemo_speech_tts_create(NULL, NULL) == NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT);
    CHECK(strstr(nemo_speech_tts_last_error(), "output"));
    CHECK(
        nemo_speech_tts_synthesize_text(NULL, NULL, NULL, NULL, NULL, NULL) ==
        NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT);
    CHECK(strcmp(nemo_speech_tts_last_error(), "synthesizer is required") == 0);
    nemo_speech_tts_synthesizer_config config = {0};
    nemo_speech_tts_backend_config backend = {sizeof(backend), -3};
    config.size = sizeof(config);
    config.backend = &backend;
    CHECK(nemo_speech_tts_create(&config, &synth) == NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT);
    CHECK(strstr(nemo_speech_tts_last_error(), "GPU index"));
    // A v1 client predating the backend pointer must never be read past its prefix.
    config.size = offsetof(nemo_speech_tts_synthesizer_config, backend);
    CHECK(nemo_speech_tts_create(&config, &synth) == NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT);
    CHECK(strstr(nemo_speech_tts_last_error(), "magpie_model"));
    if (argc == 1)
        return 0;

    CHECK(argc == 3 || argc == 4);
    nemo_speech_tts_model_config model = {0};
    model.size = sizeof(model);
    model.magpie_model = argv[1];
    model.codec_model = argv[2];
    model.tokenizer_model_dir = argc == 4 ? argv[3] : NULL;
    backend.gpu = -1;
    runtime.threads = 2;
    runtime.codec_threads = 1;
    config.size = sizeof(config);
    config.model = &model;
    config.runtime = &runtime;
    CHECK(nemo_speech_tts_create(&config, &synth) == NEMO_SPEECH_TTS_OK);
    const int32_t invalid[] = {-1, INT32_MAX};
    for (int i = 0; i < 2; ++i) {
        CHECK(
            nemo_speech_tts_synthesize_tokens(synth, NULL, &invalid[i], 1, NULL, NULL, NULL) ==
            NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT);
    }
    CHECK(exercise(synth, false) == 0);
    if (model.tokenizer_model_dir)
        CHECK(exercise(synth, true) == 0);
    nemo_speech_tts_destroy(synth);
    return 0;
}
