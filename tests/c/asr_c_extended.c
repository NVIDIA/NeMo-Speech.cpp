// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/* C ABI test for audio decoding, rendering, advanced configuration, cancellation,
 * introspection, bulk word reads, interim control and live diarization. Compiled as C to
 * prove asr.h, audio.h and diar.h are valid C.
 *
 *   asr_c_extended                         -> checks that need no model
 *   asr_c_extended ASR.gguf WAV [DIAR.gguf] -> also recognition checks (CPU)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nemo_speech/asr.h"
#include "nemo_speech/audio.h"
#include "nemo_speech/diar.h"

static int failures = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            fprintf(                                                                  \
                stderr, "FAIL %s:%d: %s (last error: %s)\n", __FILE__, __LINE__, msg, \
                nemo_speech_asr_last_error());                                        \
            ++failures;                                                               \
        }                                                                             \
    } while (0)

/* sizeof(nemo_speech_asr_recognition_options) in headers that ended the struct at
 * max_speaker_count: where cancel_token starts (interim_words sits in that struct's padding). */
#define OLD_OPTIONS_SIZE offsetof(nemo_speech_asr_recognition_options, cancel_token)

/* sizeof(nemo_speech_asr_backend_config) in the released headers ({size, gpu}). */
struct released_backend {
    size_t size;
    int32_t gpu;
};
#define RELEASED_BACKEND_SIZE sizeof(struct released_backend)

static nemo_speech_asr_recognition_options
default_options(void) {
    nemo_speech_asr_recognition_options o;
    CHECK(nemo_speech_asr_recognition_options_init(&o, sizeof(o)) == NEMO_SPEECH_ASR_OK, "init");
    return o;
}

static void
put_u16(unsigned char* p, uint16_t v) {
    p[0] = (unsigned char)v;
    p[1] = (unsigned char)(v >> 8);
}
static void
put_u32(unsigned char* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = (unsigned char)(v >> (8 * i));
}

/* 1 s stereo 48 kHz PCM16 WAV of a 440 Hz tone. */
static unsigned char*
make_wav(size_t* size) {
    const uint32_t rate = 48000, frames = 48000;
    const uint16_t channels = 2;
    const uint32_t data = frames * channels * 2;
    unsigned char* w = (unsigned char*)calloc(44 + data, 1);
    memcpy(w, "RIFF", 4);
    put_u32(w + 4, 36 + data);
    memcpy(w + 8, "WAVEfmt ", 8);
    put_u32(w + 16, 16);
    put_u16(w + 20, 1);
    put_u16(w + 22, channels);
    put_u32(w + 24, rate);
    put_u32(w + 28, rate * channels * 2);
    put_u16(w + 32, (uint16_t)(channels * 2));
    put_u16(w + 34, 16);
    memcpy(w + 36, "data", 4);
    put_u32(w + 40, data);
    for (uint32_t i = 0; i < frames; ++i) {
        const int16_t s = (int16_t)(8000.0 * sin(2.0 * 3.14159265358979 * 440.0 * i / rate));
        for (uint16_t c = 0; c < channels; ++c)
            put_u16(w + 44 + (i * channels + c) * 2, (uint16_t)s);
    }
    *size = 44 + data;
    return w;
}

static void
test_audio(const char* wav_path) {
    size_t size = 0;
    unsigned char* wav = make_wav(&size);
    nemo_speech_audio* audio = NULL;
    CHECK(
        nemo_speech_audio_decode_memory(wav, size, NULL, &audio) == NEMO_SPEECH_ASR_OK,
        "decode_memory");
    if (audio) {
        CHECK(nemo_speech_audio_sample_rate(audio) == 16000, "16 kHz output");
        CHECK(
            llabs((long long)nemo_speech_audio_sample_count(audio) - 16000) <= 1, "1 s at 16 kHz");
        nemo_speech_audio_destroy(audio);
    }

    nemo_speech_audio_decode_options limit = {0};
    limit.size = sizeof(limit);
    limit.max_duration_seconds = 0.5;
    audio = NULL;
    CHECK(
        nemo_speech_audio_decode_memory(wav, size, &limit, &audio) ==
            NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT,
        "duration limit rejects longer audio");
    CHECK(audio == NULL, "no handle on failure");

    unsigned char junk[64] = {0};
    CHECK(
        nemo_speech_audio_decode_memory(junk, sizeof(junk), NULL, &audio) ==
            NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT,
        "undecodable input is INVALID_ARGUMENT");

    /* 0.5 s of 8 kHz mu-law silence (0xFF) -> 8000 samples at 16 kHz. */
    unsigned char mulaw[4000];
    memset(mulaw, 0xFF, sizeof(mulaw));
    CHECK(
        nemo_speech_audio_decode_raw(
            mulaw, sizeof(mulaw), NEMO_SPEECH_AUDIO_RAW_MULAW, 8000, 1, NULL, &audio) ==
            NEMO_SPEECH_ASR_OK,
        "decode_raw mulaw");
    if (audio) {
        CHECK(
            llabs((long long)nemo_speech_audio_sample_count(audio) - 8000) <= 1,
            "raw resampled to 16 kHz");
        nemo_speech_audio_destroy(audio);
    }
    free(wav);

    if (wav_path) {
        audio = NULL;
        CHECK(
            nemo_speech_audio_decode_file(wav_path, NULL, &audio) == NEMO_SPEECH_ASR_OK,
            "decode_file");
        if (audio)
            nemo_speech_audio_destroy(audio);
    }
    CHECK(
        nemo_speech_audio_decode_file("/nonexistent.wav", NULL, &audio) != NEMO_SPEECH_ASR_OK,
        "missing file fails");
}

static void
test_render(void) {
    nemo_speech_asr_word words[4];
    memset(words, 0, sizeof(words));
    const char* text[4] = {"Hello", "there.", "General", "Kenobi."};
    const int32_t speaker[4] = {1, 1, 2, 2};
    for (int i = 0; i < 4; ++i) {
        words[i].text = text[i];
        words[i].display = text[i];
        words[i].language_code = "";
        words[i].start_time = i * 600;
        words[i].end_time = i * 600 + 500;
        words[i].confidence = 1.0f;
        words[i].speaker_tag = speaker[i];
    }
    size_t length = 0;
    CHECK(
        nemo_speech_asr_render(
            words, 4, sizeof(words[0]), NEMO_SPEECH_ASR_RENDER_SRT, "", 3000, NULL, 0, &length) ==
                NEMO_SPEECH_ASR_OK &&
            length > 0,
        "render size query");
    char* srt = (char*)malloc(length + 1);
    size_t length2 = 0;
    CHECK(
        nemo_speech_asr_render(
            words, 4, sizeof(words[0]), NEMO_SPEECH_ASR_RENDER_SRT, "", 3000, srt, length + 1,
            &length2) == NEMO_SPEECH_ASR_OK &&
            length2 == length && strlen(srt) == length,
        "render SRT");
    CHECK(
        strstr(srt, "Speaker 1: Hello there.") && strstr(srt, "Speaker 2: General Kenobi.") &&
            strstr(srt, "00:00:00,000 -->"),
        "SRT cues carry speaker labels and timing");
    free(srt);

    char vtt[1024];
    CHECK(
        nemo_speech_asr_render(
            words, 4, sizeof(words[0]), NEMO_SPEECH_ASR_RENDER_VTT, "", 3000, vtt, sizeof(vtt),
            &length) == NEMO_SPEECH_ASR_OK &&
            strncmp(vtt, "WEBVTT", 6) == 0 && strstr(vtt, "<v Speaker 2>"),
        "render VTT");
    char turns[256];
    CHECK(
        nemo_speech_asr_render(
            words, 4, sizeof(words[0]), NEMO_SPEECH_ASR_RENDER_SPEAKER_TURNS, "", 3000, turns,
            sizeof(turns), &length) == NEMO_SPEECH_ASR_OK &&
            strcmp(turns, "Speaker 1: Hello there.\n\nSpeaker 2: General Kenobi.\n") == 0,
        "render speaker turns");
    char fallback[256];
    CHECK(
        nemo_speech_asr_render(
            NULL, 0, sizeof(words[0]), NEMO_SPEECH_ASR_RENDER_SRT, "No words.", 2000, fallback,
            sizeof(fallback), &length) == NEMO_SPEECH_ASR_OK &&
            strstr(fallback, "No words."),
        "fallback text cue");
    CHECK(
        nemo_speech_asr_render(
            words, 4, sizeof(words[0]), (nemo_speech_asr_render_format)99, "", 0, NULL, 0,
            &length) == NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT,
        "unknown format");
}

static void
test_config_without_model(void) {
    const char* help = nemo_speech_asr_config_help();
    CHECK(
        help && strstr(help, "--asr.salm.max_new_tokens") && strstr(help, "--asr.backend.threads"),
        "config help lists keys");

    nemo_speech_asr_model_config model = {0};
    model.size = sizeof(model);
    model.path = "/nonexistent/model.gguf";
    nemo_speech_asr_recognizer_config cfg = {0};
    cfg.size = sizeof(cfg);
    cfg.model = &model;
    /* Parsing (malformed overrides, unknown keys, files, sections) is tested once, in
     * test_parameter_parser; this checks that overrides reach the asr. keys before loading. */
    const char* bad_key[] = {"no.such.key=1"};
    cfg.overrides = bad_key;
    cfg.override_count = 1;
    nemo_speech_asr_recognizer* r = (nemo_speech_asr_recognizer*)1;
    CHECK(
        nemo_speech_asr_create(&cfg, &r) == NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT && r == NULL,
        "unknown override key fails before loading");
    CHECK(
        strstr(nemo_speech_asr_last_error(), "unknown key 'asr.no.such.key'") != NULL,
        "error names the asr. key");
    cfg.overrides = NULL;
    cfg.override_count = 0;

    /* Fields added to nemo_speech_asr_backend_config start past its released size. */
    CHECK(
        offsetof(nemo_speech_asr_backend_config, threads) >= RELEASED_BACKEND_SIZE,
        "threads starts past the released backend struct");

    nemo_speech_asr_cancel_token* token = NULL;
    CHECK(nemo_speech_asr_cancel_token_create(&token) == NEMO_SPEECH_ASR_OK && token, "token");
    CHECK(!nemo_speech_asr_cancel_token_is_cancelled(token), "token starts clear");
    nemo_speech_asr_cancel_token_cancel(token);
    CHECK(nemo_speech_asr_cancel_token_is_cancelled(token), "token cancels");
    nemo_speech_asr_cancel_token_destroy(token);

    nemo_speech_asr_recognition_options o = default_options();
    CHECK(
        o.size == sizeof(o) && o.interim_results && o.max_alternatives == 1 && !o.interim_words &&
            o.cancel_token == NULL && o.task == NEMO_SPEECH_ASR_TASK_TRANSCRIBE && !o.has_seed &&
            o.on_text == NULL,
        "recognition option defaults");
    CHECK(
        nemo_speech_asr_recognition_options_init(NULL, sizeof(o)) ==
                NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT &&
            nemo_speech_asr_recognition_options_init(&o, sizeof(size_t) - 1) ==
                NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT,
        "init rejects NULL and a size below sizeof(size_t)");
    /* An older caller passes its smaller size; init writes nothing past it. */
    const size_t old_size = OLD_OPTIONS_SIZE;
    unsigned char buffer[sizeof(nemo_speech_asr_recognition_options) + 16];
    memset(buffer, 0xA5, sizeof(buffer));
    CHECK(
        nemo_speech_asr_recognition_options_init(
            (nemo_speech_asr_recognition_options*)buffer, old_size) == NEMO_SPEECH_ASR_OK,
        "init with an older size");
    nemo_speech_asr_recognition_options prefix;
    memcpy(&prefix, buffer, sizeof(prefix));
    CHECK(prefix.size == old_size && prefix.max_alternatives == 1, "older size gets its defaults");
    int untouched = 1;
    for (size_t i = old_size; i < sizeof(buffer); ++i) untouched &= buffer[i] == 0xA5;
    CHECK(untouched, "init writes nothing past the caller's size");

    /* The shipped CLI/server examples load unchanged (asr.enabled is accepted): create then fails
     * only on the model path, which the typed struct sets over the file's. */
    const char* files[] = {"asr.example.yaml", "server.example.yaml"};
    for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); ++i) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/config/%s", NEMO_SPEECH_SOURCE_DIR, files[i]);
        cfg.config_file = path;
        CHECK(nemo_speech_asr_create(&cfg, &r) != NEMO_SPEECH_ASR_OK, "example config create");
        const char* error = nemo_speech_asr_last_error();
        if (!strstr(error, "/nonexistent/model.gguf") || strstr(error, "config")) {
            fprintf(stderr, "%s: %s\n", files[i], error);
            CHECK(0, "example config loads");
        }
    }
    cfg.config_file = NULL;
}

/* Drain a stream: counts interims/finals and returns the joined final transcript. */
static void
drain(nemo_speech_asr_stream* s, int* interims, int* finals, char* text, size_t cap) {
    nemo_speech_asr_result* res = NULL;
    while (nemo_speech_asr_stream_next(s, &res) == NEMO_SPEECH_ASR_OK && res) {
        if (nemo_speech_asr_result_is_final(res)) {
            ++*finals;
            const char* t = nemo_speech_asr_result_transcript(res, 0);
            if (*t && strlen(text) + strlen(t) + 2 < cap) {
                if (*text)
                    strcat(text, " ");
                strcat(text, t);
            }
        } else {
            ++*interims;
        }
        nemo_speech_asr_result_destroy(res);
        res = NULL;
    }
}

/* old_layout: as a caller built against a header whose struct ended at max_speaker_count. */
static void
stream_file(
    nemo_speech_asr_recognizer* r, const float* samples, size_t n, int interim, int old_layout,
    int* interims, int* finals, char* text, size_t cap) {
    nemo_speech_asr_recognition_options o = default_options();
    o.interim_results = interim;
    if (old_layout)
        o.size = OLD_OPTIONS_SIZE;
    nemo_speech_asr_stream* s = NULL;
    CHECK(nemo_speech_asr_streaming_recognize(r, &o, &s) == NEMO_SPEECH_ASR_OK, "stream");
    if (!s)
        return;
    for (size_t off = 0; off < n; off += 2560) {
        const size_t len = n - off < 2560 ? n - off : 2560;
        nemo_speech_asr_stream_push_f32(s, samples + off, len, 16000);
        drain(s, interims, finals, text, cap);
    }
    nemo_speech_asr_stream_finish(s);
    drain(s, interims, finals, text, cap);
    nemo_speech_asr_stream_close(s);
}

static void
test_with_model(const char* model_path, const char* wav_path, const char* diar_path) {
    nemo_speech_audio* audio = NULL;
    CHECK(nemo_speech_audio_decode_file(wav_path, NULL, &audio) == NEMO_SPEECH_ASR_OK, "wav");
    if (!audio)
        return;
    const float* samples = nemo_speech_audio_samples(audio);
    const size_t n = nemo_speech_audio_sample_count(audio);

    nemo_speech_asr_backend_config backend = {0};
    backend.size = sizeof(backend);
    backend.gpu = -1;
    backend.threads = 4;
    nemo_speech_asr_model_config model = {0};
    model.size = sizeof(model);
    model.path = model_path;
    nemo_speech_asr_diar_config diar = {0};
    diar.size = sizeof(diar);
    diar.model_path = diar_path;
    diar.left_context_frames = -1;
    nemo_speech_asr_recognizer_config cfg = {0};
    cfg.size = sizeof(cfg);
    cfg.backend = &backend;
    cfg.model = &model;
    if (diar_path)
        cfg.diar = &diar;
    const char* overrides[] = {"model.name=extended-test", "asr.backend.threads=2"};
    cfg.overrides = overrides;
    cfg.override_count = 2;
    nemo_speech_asr_recognizer* r = NULL;
    CHECK(nemo_speech_asr_create(&cfg, &r) == NEMO_SPEECH_ASR_OK, "create");
    if (!r) {
        nemo_speech_audio_destroy(audio);
        return;
    }
    CHECK(strcmp(nemo_speech_asr_model_name(r), "extended-test") == 0, "override applied");

    nemo_speech_asr_recognizer_info info;
    memset(&info, 0, sizeof(info));
    info.size = sizeof(info);
    CHECK(
        nemo_speech_asr_get_info(r, &info) == NEMO_SPEECH_ASR_OK && info.size == sizeof(info) &&
            info.sample_rate == 16000 && info.supports_word_timestamps,
        "get_info");
    CHECK(info.supports_speaker_diarization == (diar_path != NULL), "diarization capability");
    CHECK(nemo_speech_asr_language_count(r) >= 1 && *nemo_speech_asr_language(r, 0), "languages");
    CHECK(*nemo_speech_asr_language(r, 1000) == '\0', "language out of range is empty");
    CHECK(nemo_speech_asr_warmup(r) == NEMO_SPEECH_ASR_OK, "warmup");

    /* Offline with words: bulk read matches the per-word accessors. */
    nemo_speech_asr_recognition_options o = default_options();
    o.enable_word_time_offsets = true;
    o.enable_speaker_diarization = diar_path != NULL;
    nemo_speech_asr_result* res = NULL;
    CHECK(
        nemo_speech_asr_recognize_f32(r, &o, samples, n, 16000, &res) == NEMO_SPEECH_ASR_OK,
        "recognize");
    if (res) {
        size_t count = 0;
        CHECK(
            nemo_speech_asr_result_words(res, 0, NULL, 0, sizeof(nemo_speech_asr_word), &count) ==
                    NEMO_SPEECH_ASR_OK &&
                count == nemo_speech_asr_result_word_count(res, 0) && count > 0,
            "bulk word count");
        nemo_speech_asr_word* words =
            (nemo_speech_asr_word*)calloc(count, sizeof(nemo_speech_asr_word));
        CHECK(
            nemo_speech_asr_result_words(res, 0, words, count, sizeof(*words), &count) ==
                NEMO_SPEECH_ASR_OK,
            "bulk words");
        for (size_t i = 0; i < count; ++i) {
            CHECK(
                strcmp(words[i].text, nemo_speech_asr_result_word_text(res, 0, i)) == 0 &&
                    words[i].start_time == nemo_speech_asr_result_word_start_time(res, 0, i) &&
                    words[i].end_time == nemo_speech_asr_result_word_end_time(res, 0, i) &&
                    words[i].speaker_tag == nemo_speech_asr_result_word_speaker_tag(res, 0, i) &&
                    words[i].display && words[i].language_code,
                "bulk word matches accessors");
            if (diar_path)
                CHECK(words[i].speaker_tag >= 1, "diarized words are tagged");
        }
        CHECK(
            nemo_speech_asr_result_words(res, 0, words, count - 1, sizeof(*words), &count) ==
                NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT,
            "small buffer rejected");
        size_t length = 0;
        CHECK(
            nemo_speech_asr_render(
                words, count, sizeof(*words), NEMO_SPEECH_ASR_RENDER_SRT,
                nemo_speech_asr_result_transcript(res, 0), 0, NULL, 0,
                &length) == NEMO_SPEECH_ASR_OK &&
                length > 0,
            "render recognized words");
        CHECK(*nemo_speech_asr_result_details_json(res) == '\0', "no SALM details");
        free(words);
        nemo_speech_asr_result_destroy(res);
    }

    /* A caller built against the released header: its backend struct ends at gpu, and the
     * bytes after it are not read as threads (as threads, 0x7f7f7f7f would sink the CPU
     * backend). */
    {
        nemo_speech_asr_backend_config released[2];
        memset(released, 0x7f, sizeof(released));
        released[0].size = RELEASED_BACKEND_SIZE;
        released[0].gpu = -1;
        nemo_speech_asr_recognizer_config old_cfg = {0};
        old_cfg.size = sizeof(old_cfg);
        old_cfg.backend = released;
        old_cfg.model = &model;
        nemo_speech_asr_recognizer* old_r = NULL;
        CHECK(
            nemo_speech_asr_create(&old_cfg, &old_r) == NEMO_SPEECH_ASR_OK,
            "create with a released-size backend struct");
        if (old_r) {
            nemo_speech_asr_recognition_options plain = default_options();
            res = NULL;
            CHECK(
                nemo_speech_asr_recognize_f32(old_r, &plain, samples, n, 16000, &res) ==
                        NEMO_SPEECH_ASR_OK &&
                    res && *nemo_speech_asr_result_transcript(res, 0),
                "recognize with a released-size backend struct");
            if (res)
                nemo_speech_asr_result_destroy(res);
            nemo_speech_asr_destroy(old_r);
        }
    }

    /* Interim control. */
    if (info.supports_streaming) {
        int interims = 0, finals = 0;
        char with[4096] = "", without[4096] = "";
        stream_file(r, samples, n, 1, 0, &interims, &finals, with, sizeof(with));
        CHECK(interims > 0 && finals > 0, "interim_results=true streams interims");
        int interims2 = 0, finals2 = 0;
        stream_file(r, samples, n, 0, 0, &interims2, &finals2, without, sizeof(without));
        CHECK(interims2 == 0 && finals2 > 0, "interim_results=false streams finals only");
        CHECK(strcmp(with, without) == 0, "same finals either way");
        /* Releases with the shorter struct ignored interim_results; their callers still get
         * interims. */
        int interims3 = 0, finals3 = 0;
        char old_layout[4096] = "";
        stream_file(r, samples, n, 0, 1, &interims3, &finals3, old_layout, sizeof(old_layout));
        CHECK(
            interims3 > 0 && strcmp(with, old_layout) == 0,
            "an older struct streams interims whatever interim_results says");

        /* Cancellation reaches the stream's next call. */
        nemo_speech_asr_cancel_token* token = NULL;
        nemo_speech_asr_cancel_token_create(&token);
        nemo_speech_asr_recognition_options co = default_options();
        co.cancel_token = token;
        nemo_speech_asr_stream* s = NULL;
        CHECK(nemo_speech_asr_streaming_recognize(r, &co, &s) == NEMO_SPEECH_ASR_OK, "stream");
        nemo_speech_asr_cancel_token_destroy(token); /* the stream keeps its reference */
        CHECK(
            nemo_speech_asr_stream_push_f32(s, samples, 2560, 16000) == NEMO_SPEECH_ASR_OK,
            "push before cancel");
        nemo_speech_asr_stream_close(s);

        nemo_speech_asr_cancel_token_create(&token);
        co.cancel_token = token;
        CHECK(nemo_speech_asr_streaming_recognize(r, &co, &s) == NEMO_SPEECH_ASR_OK, "stream");
        nemo_speech_asr_cancel_token_cancel(token);
        CHECK(
            nemo_speech_asr_stream_push_f32(s, samples, 2560, 16000) ==
                NEMO_SPEECH_ASR_ERROR_CANCELLED,
            "cancelled stream reports CANCELLED");
        nemo_speech_asr_stream_close(s);
        res = NULL;
        CHECK(
            nemo_speech_asr_recognize_f32(r, &co, samples, n, 16000, &res) ==
                    NEMO_SPEECH_ASR_ERROR_CANCELLED &&
                res == NULL,
            "cancelled offline request");
        nemo_speech_asr_cancel_token_destroy(token);

        /* Live diarization primitives. */
        if (diar_path) {
            nemo_speech_asr_recognition_options d = default_options();
            d.enable_word_time_offsets = true;
            d.enable_speaker_diarization = true;
            d.interim_results = false;
            CHECK(
                nemo_speech_asr_streaming_recognize(r, &d, &s) == NEMO_SPEECH_ASR_OK,
                "diar stream");
            nemo_speech_asr_stream_push_f32(s, samples, n, 16000);
            double stable = -1.0;
            CHECK(
                nemo_speech_asr_stream_stable_speaker_time(s, &stable) == NEMO_SPEECH_ASR_OK &&
                    stable >= 0.0,
                "stable speaker time");
            nemo_speech_asr_stream_finish(s);
            while (nemo_speech_asr_stream_next(s, &res) == NEMO_SPEECH_ASR_OK && res) {
                CHECK(
                    nemo_speech_asr_stream_refresh_speakers(s, res) == NEMO_SPEECH_ASR_OK,
                    "refresh speakers");
                nemo_speech_asr_result_destroy(res);
                res = NULL;
            }
            nemo_speech_asr_stream_close(s);
        }
    }
    nemo_speech_asr_destroy(r);
    nemo_speech_audio_destroy(audio);
}

int
main(int argc, char** argv) {
    test_audio(argc > 2 ? argv[2] : NULL);
    test_render();
    test_config_without_model();
    if (argc > 2)
        test_with_model(argv[1], argv[2], argc > 3 ? argv[3] : NULL);
    if (failures) {
        fprintf(stderr, "asr_c_extended: %d failure(s)\n", failures);
        return 1;
    }
    printf("asr_c_extended: OK%s\n", argc > 2 ? "" : " (no model)");
    return 0;
}
