// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/* C ABI smoke test - compiled as C (not C++) to prove include/nemo_speech/asr.h
 * is valid C and the nemo_speech_asr_c library links and runs end to end.
 *
 *   asr_c_smoke                 -> link/symbol/header and SALM config checks (no model)
 *   asr_c_smoke MODEL.gguf WAV  -> offline + streaming recognition via the C ABI
 *   asr_c_smoke LLM.gguf WAV GPU PEE.gguf
 *                               -> SALM: offline recognition; streaming is rejected
 *   asr_c_smoke MODEL.gguf WAV GPU TARGET   (TARGET: a language code, not a .gguf)
 *                               -> also an offline speech translation into TARGET (models that
 *                                  translate natively, e.g. Canary); must differ from the
 *                                  transcript
 *
 * WAV must be 16 kHz mono 16-bit PCM (the test reads it as such).
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nemo_speech/asr.h"

/* Read a 16-bit mono PCM WAV (skip the 44-byte header) into float32 [-1,1]. */
static float*
read_wav_f32(const char* path, size_t* n_out) {
    FILE* f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 44) {
        fclose(f);
        return NULL;
    }
    unsigned char* buf = (unsigned char*)malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        free(buf);
        return NULL;
    }
    fclose(f);
    size_t off = 44; /* assume canonical header; smoke test only */
    size_t n = ((size_t)sz - off) / 2;
    float* out = (float*)malloc(n * sizeof(float));
    const int16_t* s = (const int16_t*)(buf + off);
    for (size_t i = 0; i < n; i++) out[i] = (float)s[i] / 32768.0f;
    free(buf);
    *n_out = n;
    return out;
}

/* SALM selection through the append-only recognizer config; needs no model. */
static int
check_salm_config(void) {
    nemo_speech_asr_salm_config salm = nemo_speech_asr_salm_config_default();
    if (salm.size != sizeof(salm) || salm.encoder_path || salm.max_sequences != 0 ||
        salm.mtp_draft >= 0 || salm.n_cpu_moe != 0 || salm.batched >= 0) {
        fprintf(stderr, "nemo_speech_asr_salm_config_default does not keep the defaults\n");
        return 1;
    }
    salm.encoder_path = "/nonexistent/pee.gguf";
    nemo_speech_asr_recognizer_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.size = sizeof(cfg);
    cfg.salm = &salm;
    nemo_speech_asr_recognizer* rec = NULL;
    /* No LLM path: SALM's own error, or the build error without speechlm. */
    if (nemo_speech_asr_create(&cfg, &rec) != NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT || rec ||
        (!strstr(nemo_speech_asr_last_error(), "LLM GGUF") &&
         !strstr(nemo_speech_asr_last_error(), "NEMO_SPEECH_BUILD_SPEECHLM"))) {
        fprintf(stderr, "SALM selection: %s\n", nemo_speech_asr_last_error());
        return 1;
    }
    /* A caller built against the header before `salm` sends a smaller size: no SALM. */
    cfg.size = offsetof(nemo_speech_asr_recognizer_config, salm);
    if (nemo_speech_asr_create(&cfg, &rec) != NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT || rec ||
        !strstr(nemo_speech_asr_last_error(), "model.path is required")) {
        fprintf(stderr, "older config size: %s\n", nemo_speech_asr_last_error());
        return 1;
    }
    return 0;
}

int
main(int argc, char** argv) {
    printf("nemo_speech_asr_version: %s\n", nemo_speech_asr_version());
    /* Checked at run time: MSVC's default C mode has no _Static_assert. */
    if (NEMO_SPEECH_ASR_ERROR_RESOURCE_EXHAUSTED != 5 || NEMO_SPEECH_ASR_ERROR_UNAVAILABLE != 6) {
        fprintf(stderr, "status values are append-only\n");
        return 1;
    }
    if (check_salm_config() != 0)
        return 1;
    if (argc < 3) {
        printf("[link/header/SALM config OK] pass MODEL WAV to run recognition\n");
        return 0;
    }
    /* The 4th argument is a SALM encoder (*.gguf) or a speech-translation target language. */
    const char* arg4 = argc > 4 ? argv[4] : NULL;
    const size_t arg4_len = arg4 ? strlen(arg4) : 0;
    const int arg4_is_gguf = arg4_len > 5 && strcmp(arg4 + arg4_len - 5, ".gguf") == 0;
    const char* salm_encoder = arg4_is_gguf ? arg4 : NULL;
    const char* translate_to = arg4 && !arg4_is_gguf ? arg4 : NULL;
    const char* model = argv[1];
    const char* wav = argv[2];

    nemo_speech_asr_backend_config backend;
    memset(&backend, 0, sizeof(backend));
    backend.size = sizeof(backend);
    backend.gpu = (argc > 3) ? atoi(argv[3]) : 0;

    nemo_speech_asr_model_config mc;
    memset(&mc, 0, sizeof(mc));
    mc.size = sizeof(mc);
    mc.path = model;

    nemo_speech_asr_batching_config batching;
    memset(&batching, 0, sizeof(batching));
    batching.size = sizeof(batching);
    batching.enable = true;
    batching.max_batch_size = 4;
    batching.max_queue_depth = 16;
    batching.state_arena_slots = 4;

    nemo_speech_asr_salm_config salm = nemo_speech_asr_salm_config_default();
    salm.encoder_path = salm_encoder;
    salm.max_sequences = 16;

    nemo_speech_asr_recognizer_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.size = sizeof(cfg);
    cfg.backend = &backend;
    cfg.model = &mc;
    cfg.batching = &batching;
    cfg.salm = salm_encoder ? &salm : NULL;

    nemo_speech_asr_recognizer* rec = NULL;
    if (nemo_speech_asr_create(&cfg, &rec) != NEMO_SPEECH_ASR_OK) {
        fprintf(stderr, "create failed: %s\n", nemo_speech_asr_last_error());
        return 1;
    }

    size_t n = 0;
    float* audio = read_wav_f32(wav, &n);
    if (!audio) {
        fprintf(stderr, "cannot read wav %s\n", wav);
        nemo_speech_asr_destroy(rec);
        return 1;
    }

    nemo_speech_asr_recognition_options opt;
    nemo_speech_asr_recognition_options_init(&opt, sizeof(opt));
    opt.enable_word_time_offsets = salm_encoder == NULL; /* SALM timestamps need a CTC adapter */
    if (translate_to) {
        /* The Canary smoke fixture is English. Missing source language must fail. */
        nemo_speech_asr_result* missing = NULL;
        const nemo_speech_asr_status status =
            nemo_speech_asr_recognize_f32(rec, &opt, audio, n, 16000, &missing);
        if (status != NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT || missing) {
            fprintf(stderr, "Canary accepted a request without a source language\n");
            if (missing)
                nemo_speech_asr_result_destroy(missing);
            free(audio);
            nemo_speech_asr_destroy(rec);
            return 1;
        }
        opt.language_code = "en";
        /* Include a 48 kHz clip that rounds up to 160 ms after resampling. */
        const struct {
            size_t count;
            int rate;
        } clips[] = {{160, 16000},  {1280, 16000}, {2559, 16000},
                     {7679, 48000}, {2560, 16000}, {7680, 48000}};
        for (size_t i = 0; i < sizeof(clips) / sizeof(clips[0]); ++i) {
            if (clips[i].count > n)
                continue;
            nemo_speech_asr_result* short_result = NULL;
            if (nemo_speech_asr_recognize_f32(
                    rec, &opt, audio, clips[i].count, clips[i].rate, &short_result) !=
                    NEMO_SPEECH_ASR_OK ||
                !short_result) {
                fprintf(stderr, "Canary short clip failed: %s\n", nemo_speech_asr_last_error());
                free(audio);
                nemo_speech_asr_destroy(rec);
                return 1;
            }
            const bool skipped = nemo_speech_asr_result_language_count(short_result, 0) == 0;
            const bool should_skip = clips[i].count * 1000 < (size_t)clips[i].rate * 160;
            const bool empty = nemo_speech_asr_result_is_final(short_result) &&
                               nemo_speech_asr_result_alternative_count(short_result) == 1 &&
                               nemo_speech_asr_result_transcript(short_result, 0)[0] == '\0' &&
                               nemo_speech_asr_result_word_count(short_result, 0) == 0;
            nemo_speech_asr_result_destroy(short_result);
            if (skipped != should_skip || (should_skip && !empty)) {
                fprintf(
                    stderr, "Canary short-utterance cutoff failed for %zu samples at %d Hz\n",
                    clips[i].count, clips[i].rate);
                free(audio);
                nemo_speech_asr_destroy(rec);
                return 1;
            }
        }
    }

    /* ---- offline ---- */
    nemo_speech_asr_result* r = NULL;
    if (nemo_speech_asr_recognize_f32(rec, &opt, audio, n, 16000, &r) != NEMO_SPEECH_ASR_OK) {
        fprintf(stderr, "recognize failed: %s\n", nemo_speech_asr_last_error());
        free(audio);
        nemo_speech_asr_destroy(rec);
        return 1;
    }
    printf("offline: %s\n", nemo_speech_asr_result_transcript(r, 0));
    printf("offline words: %zu\n", nemo_speech_asr_result_word_count(r, 0));
    char transcript[8192];
    strncpy(transcript, nemo_speech_asr_result_transcript(r, 0), sizeof(transcript) - 1);
    transcript[sizeof(transcript) - 1] = '\0';
    nemo_speech_asr_result_destroy(r);

    if (salm_encoder) {
        /* SALM recognizes complete audio only. */
        nemo_speech_asr_stream* rejected = NULL;
        const nemo_speech_asr_status status =
            nemo_speech_asr_streaming_recognize(rec, &opt, &rejected);
        free(audio);
        nemo_speech_asr_destroy(rec);
        if (status != NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT || rejected) {
            fprintf(stderr, "SALM streaming was not rejected\n");
            return 1;
        }
        printf("streaming: rejected (%s)\n[C ABI SALM smoke OK]\n", nemo_speech_asr_last_error());
        return 0;
    }

    /* ---- offline speech translation (optional) ---- */
    if (translate_to) {
        nemo_speech_asr_recognition_options ast = opt;
        ast.target_language = translate_to;
        nemo_speech_asr_result* t = NULL;
        if (nemo_speech_asr_recognize_f32(rec, &ast, audio, n, 16000, &t) != NEMO_SPEECH_ASR_OK) {
            fprintf(stderr, "translation failed: %s\n", nemo_speech_asr_last_error());
            free(audio);
            nemo_speech_asr_destroy(rec);
            return 1;
        }
        const char* translated = nemo_speech_asr_result_transcript(t, 0);
        printf("translation (%s): %s\n", translate_to, translated);
        const int ok = translated[0] != '\0' && strcmp(translated, transcript) != 0;
        nemo_speech_asr_result_destroy(t);
        if (!ok) {
            fprintf(stderr, "translation is empty or equals the transcript\n");
            free(audio);
            nemo_speech_asr_destroy(rec);
            return 1;
        }
    }

    /* ---- streaming (160 ms chunks) ---- */
    nemo_speech_asr_stream* st = NULL;
    if (nemo_speech_asr_streaming_recognize(rec, &opt, &st) != NEMO_SPEECH_ASR_OK) {
        fprintf(stderr, "stream_open failed: %s\n", nemo_speech_asr_last_error());
        free(audio);
        nemo_speech_asr_destroy(rec);
        return 1;
    }
    if (nemo_speech_asr_stream_push_f32(st, NULL, 1, 16000) !=
        NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT) {
        fprintf(stderr, "stream push accepted a null non-empty audio buffer\n");
        nemo_speech_asr_stream_close(st);
        free(audio);
        nemo_speech_asr_destroy(rec);
        return 1;
    }
    if (nemo_speech_asr_stream_push_f32(st, NULL, 0, 16000) != NEMO_SPEECH_ASR_OK) {
        fprintf(stderr, "stream push rejected an empty audio buffer\n");
        nemo_speech_asr_stream_close(st);
        free(audio);
        nemo_speech_asr_destroy(rec);
        return 1;
    }
    const size_t chunk = 16000 * 160 / 1000; /* 160 ms */
    char streamed[8192];
    streamed[0] = '\0';
    for (size_t pos = 0; pos < n; pos += chunk) {
        size_t cn = (pos + chunk <= n) ? chunk : (n - pos);
        nemo_speech_asr_stream_push_f32(st, audio + pos, cn, 16000);
        nemo_speech_asr_result* sr = NULL;
        while (nemo_speech_asr_stream_next(st, &sr) == NEMO_SPEECH_ASR_OK && sr) {
            if (nemo_speech_asr_result_is_final(sr)) {
                strncat(
                    streamed, nemo_speech_asr_result_transcript(sr, 0),
                    sizeof(streamed) - strlen(streamed) - 1);
            }
            nemo_speech_asr_result_destroy(sr);
            sr = NULL;
        }
    }
    nemo_speech_asr_stream_finish(st);
    nemo_speech_asr_result* sr = NULL;
    while (nemo_speech_asr_stream_next(st, &sr) == NEMO_SPEECH_ASR_OK && sr) {
        if (nemo_speech_asr_result_is_final(sr)) {
            strncat(
                streamed, nemo_speech_asr_result_transcript(sr, 0),
                sizeof(streamed) - strlen(streamed) - 1);
        }
        nemo_speech_asr_result_destroy(sr);
        sr = NULL;
    }
    nemo_speech_asr_stream_close(st);
    printf("streaming: %s\n", streamed);

    free(audio);
    nemo_speech_asr_destroy(rec);
    printf("[C ABI smoke OK]\n");
    return 0;
}
