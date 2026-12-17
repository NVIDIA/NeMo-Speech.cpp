// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/* VoiceChat C ABI test, compiled as C to prove include/nemo_speech/s2s.h is valid C.
 *
 *   s2s_c_smoke             -> argument and configuration checks (no model, no GPU)
 *   s2s_c_smoke MODEL_DIR   -> also a conversation on GPU 0 (two seconds of silence)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nemo_speech/s2s.h"

static int failures = 0;
#define CHECK(cond, msg)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(                                                      \
                stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, \
                nemo_speech_s2s_last_error());                            \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

int
main(int argc, char** argv) {
    const char* help = nemo_speech_s2s_config_help();
    CHECK(
        help && strstr(help, "--s2s.temperature") && strstr(help, "--s2s.model_dir") &&
            strstr(help, "--s2s.max_streams"),
        "config help lists the s2s keys");

    nemo_speech_s2s_voicechat* vc = (nemo_speech_s2s_voicechat*)1;
    nemo_speech_s2s_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.size = sizeof(cfg);
    CHECK(
        nemo_speech_s2s_create(&cfg, &vc) == NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT && !vc,
        "model_dir is required");
    cfg.model_dir = "/nonexistent";
    cfg.gpu = -1;
    CHECK(
        nemo_speech_s2s_create(&cfg, &vc) == NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT,
        "CPU is refused");
    CHECK(strstr(nemo_speech_s2s_last_error(), "NVIDIA GPU") != NULL, "the error says why");
    const char* bad[] = {"no.such.key=1"};
    cfg.gpu = 0;
    cfg.overrides = bad;
    cfg.override_count = 1;
    CHECK(
        nemo_speech_s2s_create(&cfg, &vc) == NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT,
        "unknown tuning key");
    /* The step geometry must fit the longest perception window (70 x 1280 samples); checked
     * before anything is loaded. */
    const char* window[] = {"max_chunks_for_inference=72"};
    cfg.overrides = window;
    CHECK(
        nemo_speech_s2s_create(&cfg, &vc) == NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT &&
            strstr(nemo_speech_s2s_last_error(), "max_chunks_for_inference") != NULL,
        "a window longer than the perception buckets");
    const char* no_steps[] = {"steps_per_call=0"};
    cfg.overrides = no_steps;
    CHECK(
        nemo_speech_s2s_create(&cfg, &vc) == NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT &&
            strstr(nemo_speech_s2s_last_error(), "steps_per_call") != NULL,
        "zero steps per output");
    /* More conversations than the backbones' llama.cpp contexts hold (127), from the typed field
     * and from the key: refused before anything is loaded. */
    const char* streams[] = {"max_streams=1000"};
    cfg.overrides = streams;
    CHECK(
        nemo_speech_s2s_create(&cfg, &vc) == NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT &&
            strstr(nemo_speech_s2s_last_error(), "max_streams") != NULL,
        "too many streams (s2s.max_streams)");
    cfg.overrides = NULL;
    cfg.override_count = 0;
    cfg.max_streams = 1000;
    CHECK(
        nemo_speech_s2s_create(&cfg, &vc) == NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT &&
            strstr(nemo_speech_s2s_last_error(), "max_streams") != NULL,
        "too many streams (max_streams field)");
    cfg.max_streams = 0;
    /* GPUs are counted as the runtime counts them; a missing one is refused up front. */
    cfg.gpu = 99;
    CHECK(
        nemo_speech_s2s_create(&cfg, &vc) == NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT &&
            strstr(nemo_speech_s2s_last_error(), "no GPU 99") != NULL,
        "a missing GPU");
    cfg.gpu = 0;

    /* The server's config/voicechat.yaml loads unchanged (s2s.enabled, model_dir, max_streams,
     * verbose): with its model_dir, create gets as far as the device check. */
    nemo_speech_s2s_config file_cfg;
    memset(&file_cfg, 0, sizeof(file_cfg));
    file_cfg.size = sizeof(file_cfg);
    file_cfg.config_file = NEMO_SPEECH_SOURCE_DIR "/config/voicechat.yaml";
    file_cfg.gpu = 99;
    CHECK(
        nemo_speech_s2s_create(&file_cfg, &vc) == NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT &&
            strstr(nemo_speech_s2s_last_error(), "no GPU 99") != NULL,
        "config/voicechat.yaml loads");

    if (argc > 1) {
        /* The model directory and stream count come from a config file in the server format. */
        const char* path = "s2s_c_smoke.yaml";
        FILE* yaml = fopen(path, "w");
        CHECK(yaml != NULL, "write the config file");
        if (yaml) {
            fprintf(
                yaml,
                "s2s:\n  enabled: true\n  model_dir: \"%s\"\n  max_streams: 1\n"
                "  max_session_seconds: 60\n",
                argv[1]);
            fclose(yaml);
        }
        /* 40 steps: the conversation below takes 26, the warmup conversation would take 80. */
        const char* ok[] = {"temperature=0", "s2s.top_p=1.0", "max_steps=40"};
        cfg.model_dir = NULL;
        cfg.max_streams = 0;
        cfg.config_file = path;
        cfg.overrides = ok;
        cfg.override_count = 3;
        CHECK(nemo_speech_s2s_create(&cfg, &vc) == NEMO_SPEECH_S2S_OK, "create");
        remove(path);
        if (vc && vc != (nemo_speech_s2s_voicechat*)1) {
            CHECK(nemo_speech_s2s_warmup(vc) == NEMO_SPEECH_S2S_OK, "warmup within max_steps");
            CHECK(nemo_speech_s2s_input_sample_rate(vc) == 16000, "input rate");
            CHECK(nemo_speech_s2s_output_sample_rate(vc) > 0, "output rate");
            const int step = nemo_speech_s2s_samples_per_step(vc);
            CHECK(step > 0, "step size");
            /* A prompt longer than the LLM context fails in the prefill; the failed open must
             * release its conversation slot (max_streams is 1). */
            static const char word[] = "word ";
            const size_t words = 6000;
            char* long_prompt = (char*)malloc(words * (sizeof(word) - 1) + 1);
            for (size_t i = 0; i < words; ++i)
                memcpy(long_prompt + i * (sizeof(word) - 1), word, sizeof(word) - 1);
            long_prompt[words * (sizeof(word) - 1)] = '\0';
            nemo_speech_s2s_conversation* c = (nemo_speech_s2s_conversation*)1;
            CHECK(
                nemo_speech_s2s_conversation_open(vc, long_prompt, &c) ==
                        NEMO_SPEECH_S2S_ERROR_RUNTIME &&
                    !c,
                "a prompt longer than the context is refused");
            free(long_prompt);
            CHECK(
                nemo_speech_s2s_conversation_open(vc, "You are a helpful assistant.", &c) ==
                    NEMO_SPEECH_S2S_OK,
                "open (the failed open released its slot)");
            nemo_speech_s2s_conversation* extra = NULL;
            CHECK(
                nemo_speech_s2s_conversation_open(vc, NULL, &extra) ==
                    NEMO_SPEECH_S2S_ERROR_RESOURCE_EXHAUSTED,
                "max_streams is enforced");
            /* 2 s of 48 kHz silence, pushed in odd-sized pieces: resampled and stepped. */
            float* silence = (float*)calloc(96000, sizeof(float));
            int outputs = 0;
            for (int off = 0; off < 96000; off += 1000) {
                CHECK(
                    nemo_speech_s2s_push_f32(c, silence + off, 1000, 48000) == NEMO_SPEECH_S2S_OK,
                    "push");
                nemo_speech_s2s_output* o = NULL;
                while (nemo_speech_s2s_next(c, &o) == NEMO_SPEECH_S2S_OK && o) {
                    ++outputs;
                    nemo_speech_s2s_output_destroy(o);
                }
            }
            CHECK(outputs == 32000 / step, "one output per full model step");
            CHECK(
                nemo_speech_s2s_push_f32(c, silence, 10, 16000) ==
                    NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT,
                "the rate cannot change");
            CHECK(nemo_speech_s2s_finish(c) == NEMO_SPEECH_S2S_OK, "finish");
            int tail = 0;
            nemo_speech_s2s_output* o = NULL;
            while (nemo_speech_s2s_next(c, &o) == NEMO_SPEECH_S2S_OK && o) {
                ++tail;
                nemo_speech_s2s_output_destroy(o);
            }
            CHECK(tail >= 1, "finish flushes");
            nemo_speech_s2s_conversation_close(c);
            free(silence);
            nemo_speech_s2s_destroy(vc);
        }
    }
    if (failures) {
        fprintf(stderr, "s2s_c_smoke: %d failure(s)\n", failures);
        return 1;
    }
    printf("s2s_c_smoke: OK%s\n", argc > 1 ? "" : " (no model)");
    return 0;
}
