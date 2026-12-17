// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// nemo-speech: stable C ABI for TTS.
//
// This is the installed binary contract: opaque handles, POD structs, explicit
// ownership, no exceptions, no STL, no C++ name mangling. The C++ MagpieTTS
// runtime sits behind these handles.
//
// Compatibility (v1):
//   - Stable exported symbols: nemo_speech_tts_*; C++ exports are internal and unstable.
//   - Config/stats structs are append-only and start with `size`; functions
//     tolerate smaller input structs by defaulting missing tail fields.
//   - Status enum values are append-only.
//   - Breaking changes require a new SONAME / v2 symbols.
//   - Strings returned by accessors are owned by the handle they were read from
//     and stay valid until that handle is destroyed; an out-of-range index
//     returns "" (never NULL).
//
// Device enumeration and build information live in nemo_speech/runtime.h; this
// library exports those functions too.
#ifndef NEMO_SPEECH_TTS_H
#define NEMO_SPEECH_TTS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(NEMO_SPEECH_TTS_BUILD)
#define NEMO_SPEECH_TTS_API __declspec(dllexport)
#else
#define NEMO_SPEECH_TTS_API __declspec(dllimport)
#endif
#else
#define NEMO_SPEECH_TTS_API __attribute__((visibility("default")))
#endif

typedef struct nemo_speech_tts_synthesizer nemo_speech_tts_synthesizer;
typedef struct nemo_speech_tts_prepared nemo_speech_tts_prepared;

typedef enum nemo_speech_tts_status {
    NEMO_SPEECH_TTS_OK = 0,
    NEMO_SPEECH_TTS_ERROR_INVALID_ARGUMENT = 1,
    NEMO_SPEECH_TTS_ERROR_OUT_OF_MEMORY = 2,
    NEMO_SPEECH_TTS_ERROR_RUNTIME = 3,
    NEMO_SPEECH_TTS_ERROR_CANCELLED = 4,
} nemo_speech_tts_status;

typedef enum nemo_speech_tts_backend_preference {
    NEMO_SPEECH_TTS_BACKEND_AUTO = 0,
    NEMO_SPEECH_TTS_BACKEND_CPU = 1,
    NEMO_SPEECH_TTS_BACKEND_CUDA = 2,
} nemo_speech_tts_backend_preference;

typedef enum nemo_speech_tts_uma_mode {
    NEMO_SPEECH_TTS_UMA_AUTO = 0,
    NEMO_SPEECH_TTS_UMA_OFF = 1,
    NEMO_SPEECH_TTS_UMA_ON = 2,
} nemo_speech_tts_uma_mode;

typedef enum nemo_speech_tts_longform_mode {
    NEMO_SPEECH_TTS_LONGFORM_AUTO = 0,
    NEMO_SPEECH_TTS_LONGFORM_OFF = 1,
    NEMO_SPEECH_TTS_LONGFORM_ON = 2,
} nemo_speech_tts_longform_mode;

// ---- Startup config (subsystem structs, referenced by optional pointer) ----

typedef struct nemo_speech_tts_model_config {
    size_t size;
    const char* magpie_model;
    const char* codec_model;
    // Optional for nemo_speech_tts_synthesize_tokens; required for nemo_speech_tts_synthesize_text.
    const char* tokenizer_model_dir;
    // Optional written-to-spoken TN grammar root. Empty keeps text unchanged.
    const char* text_normalizer_model_dir;
} nemo_speech_tts_model_config;

typedef struct nemo_speech_tts_runtime_config {
    size_t size;
    int32_t speaker;
    int32_t threads;        // CPU thread limit (default 8, 0 = all detected hardware threads)
    int32_t codec_threads;  // 0 = threads
    int32_t seed;
    int32_t steps;
    int32_t top_k;
    int32_t chunk_frames;
    int32_t codec_queue_depth;
    int32_t codec_history_frames;
    int32_t codec_future_frames;
    int32_t window_ms;
    float temperature;
    bool override_temperature;
    float cfg_scale;
    bool override_cfg_scale;
    bool use_cfg;
    bool use_local_transformer;
    bool use_kv_cache;
    bool use_stateful_codec;
    bool codec_cpu;
    bool flush_partial_chunk;
    bool verbose;
    nemo_speech_tts_backend_preference lt_backend;
    nemo_speech_tts_backend_preference sampling_backend;
    nemo_speech_tts_uma_mode uma_mode;
    nemo_speech_tts_longform_mode longform_mode;
    bool lt_fp32;
} nemo_speech_tts_runtime_config;

// String fields below (and in nemo_speech_tts_model_config) are applied only when
// non-NULL, so a NULL keeps the value from config_file. A non-NULL `runtime`
// struct sets every field it covers; pass NULL to keep config_file values.
typedef struct nemo_speech_tts_synthesizer_config {
    size_t size;
    const nemo_speech_tts_model_config* model;
    const nemo_speech_tts_runtime_config* runtime;
    const char* default_language_code;  // NULL = config_file or en-US; "" = en-US
    const char* default_voice_name;     // speaker name, model.name, or numeric index
    // Concurrent requests sharing decoder steps. 0 or 1 synthesizes one request at a time.
    int32_t max_batch_size;
    // Advanced configuration, applied in this order: library defaults, config_file, the
    // subsystem structs above, overrides.
    const char* config_file;       // YAML in the CLI/server format; only its tts: section is read
                                   // (NULL = none)
    const char* const* overrides;  // "key=value" strings; keys as in docs/tts/configuration.md,
                                   // the "tts." prefix optional
    size_t override_count;
} nemo_speech_tts_synthesizer_config;

// ---- Per-request options ----

typedef struct nemo_speech_tts_synthesis_options {
    size_t size;
    const char* request_id;     // echoed by transports; not used for state
    const char* language_code;  // text tokenization; NULL/"" = en-US
    int32_t speaker;            // < 0 = synthesizer default
    int32_t seed;               // < 0 = synthesizer default
    int32_t steps;              // <= 0 = synthesizer default
    int32_t top_k;              // <= 0 = synthesizer default
    float temperature;
    bool override_temperature;
    float cfg_scale;
    bool override_cfg_scale;
    const char* voice_name;      // ignored when speaker >= 0
    int32_t output_sample_rate;  // 0 = model rate; otherwise 8000..model rate
} nemo_speech_tts_synthesis_options;

// Raw PCM callback. `pcm` is little-endian signed 16-bit mono at the requested
// output sample rate (or nemo_speech_tts_sample_rate() when no override was supplied).
// Return false to cancel synthesis.
typedef bool (*nemo_speech_tts_pcm_callback)(const uint8_t* pcm, size_t n_bytes, void* user_data);

typedef struct nemo_speech_tts_synthesis_stats {
    size_t size;
    int32_t sample_rate;
    int32_t generated_frames;
    int32_t chunks;
    int32_t e2e_chunks;
    uint64_t samples_written;
    double tokenizer_ms;
    double encoder_ms;
    double audio_s;
    double elapsed_s;
    double rtf;
    double rtfx;
    double ttfa_ms;
    double icl_avg_ms;
    double icl_min_ms;
    double icl_max_ms;
    double decoder_audio_s;
    double decoder_elapsed_s;
    double decoder_rtfx;
    double decoder_ttft_ms;
    double decoder_itl_avg_ms;
    double decoder_itl_min_ms;
    double decoder_itl_max_ms;
    double decoder_itl_p95_ms;
    double decoder_itl_p99_ms;
    double codec_audio_s;
    double codec_elapsed_s;
    double codec_rtfx;
    double codec_ttfa_ms;
    double codec_icl_avg_ms;
    double codec_icl_min_ms;
    double codec_icl_max_ms;
    double codec_icl_p95_ms;
    double codec_icl_p99_ms;
    double e2e_ttfa_ms;
    double e2e_icl_avg_ms;
    double e2e_icl_min_ms;
    double e2e_icl_max_ms;
    double e2e_icl_p95_ms;
    double e2e_icl_p99_ms;
    double e2e_rtfx;
} nemo_speech_tts_synthesis_stats;

// Struct defaults with `size` set to the current sizeof.
NEMO_SPEECH_TTS_API nemo_speech_tts_runtime_config nemo_speech_tts_runtime_config_default(void);
NEMO_SPEECH_TTS_API nemo_speech_tts_synthesis_options
nemo_speech_tts_synthesis_options_default(void);
NEMO_SPEECH_TTS_API nemo_speech_tts_synthesis_stats nemo_speech_tts_synthesis_stats_default(void);

// ---- Synthesizer ----

NEMO_SPEECH_TTS_API nemo_speech_tts_status nemo_speech_tts_create(
    const nemo_speech_tts_synthesizer_config* cfg, nemo_speech_tts_synthesizer** out);

NEMO_SPEECH_TTS_API void nemo_speech_tts_destroy(nemo_speech_tts_synthesizer* synthesizer);

NEMO_SPEECH_TTS_API int32_t
nemo_speech_tts_sample_rate(const nemo_speech_tts_synthesizer* synthesizer);
NEMO_SPEECH_TTS_API int32_t
nemo_speech_tts_speaker_count(const nemo_speech_tts_synthesizer* synthesizer);
NEMO_SPEECH_TTS_API const char* nemo_speech_tts_speaker_name(
    const nemo_speech_tts_synthesizer* synthesizer, size_t i);

// Model introspection. Strings are owned by the synthesizer.
NEMO_SPEECH_TTS_API const char* nemo_speech_tts_model_name(
    const nemo_speech_tts_synthesizer* synthesizer);
// Language used when a request leaves language_code empty.
NEMO_SPEECH_TTS_API const char* nemo_speech_tts_default_language_code(
    const nemo_speech_tts_synthesizer* synthesizer);
// Speaker used when a request sets neither speaker nor voice_name.
NEMO_SPEECH_TTS_API int32_t
nemo_speech_tts_default_speaker(const nemo_speech_tts_synthesizer* synthesizer);
// Language codes the tokenizer accepts (0 when created without tokenizer_model_dir).
NEMO_SPEECH_TTS_API size_t
nemo_speech_tts_language_count(const nemo_speech_tts_synthesizer* synthesizer);
NEMO_SPEECH_TTS_API const char* nemo_speech_tts_language(
    const nemo_speech_tts_synthesizer* synthesizer, size_t i);
// True when a text normalizer (model.text_normalizer_model_dir) is active.
NEMO_SPEECH_TTS_API bool nemo_speech_tts_text_normalization_enabled(
    const nemo_speech_tts_synthesizer* synthesizer);

// Initialize lazy runtime state (CUDA graphs, codec workers) by synthesizing a
// short text and discarding the audio. NULL text uses the configured warmup text
// (tts.warmup-text, default "Hello from Magpie T T S."), capped at tts.warmup-steps
// decoder frames. Requires model.tokenizer_model_dir.
NEMO_SPEECH_TTS_API nemo_speech_tts_status
nemo_speech_tts_warmup(nemo_speech_tts_synthesizer* synthesizer, const char* text);

// Synthesize raw text through the native Magpie tokenizer. The synthesizer must
// have been created with model.tokenizer_model_dir.
NEMO_SPEECH_TTS_API nemo_speech_tts_status nemo_speech_tts_synthesize_text(
    nemo_speech_tts_synthesizer* synthesizer, const nemo_speech_tts_synthesis_options* options,
    const char* text, nemo_speech_tts_pcm_callback callback, void* user_data,
    nemo_speech_tts_synthesis_stats* stats_out);

// Synthesize pre-tokenized Magpie text tokens as a single chunk. The speaker comes from
// options->speaker or options->voice_name as for text; language_code is not used.
NEMO_SPEECH_TTS_API nemo_speech_tts_status nemo_speech_tts_synthesize_tokens(
    nemo_speech_tts_synthesizer* synthesizer, const nemo_speech_tts_synthesis_options* options,
    const int32_t* tokens, size_t token_count, nemo_speech_tts_pcm_callback callback,
    void* user_data, nemo_speech_tts_synthesis_stats* stats_out);

// ---- Prepare / synthesize split ----
//
// nemo_speech_tts_prepare_text runs text normalization and tokenization and
// resolves the request options (language, speaker, sampling overrides, output
// sample rate) without generating audio, so callers can inspect what will be
// spoken. The prepared handle is immutable and reusable: synthesizing it twice
// with a fixed seed yields the same audio. It may only be synthesized by the
// synthesizer that prepared it, and is released with nemo_speech_tts_prepared_destroy
// (independently of the synthesizer). Requires model.tokenizer_model_dir.

NEMO_SPEECH_TTS_API nemo_speech_tts_status nemo_speech_tts_prepare_text(
    nemo_speech_tts_synthesizer* synthesizer, const nemo_speech_tts_synthesis_options* options,
    const char* text, nemo_speech_tts_prepared** out);

NEMO_SPEECH_TTS_API nemo_speech_tts_status nemo_speech_tts_synthesize_prepared(
    nemo_speech_tts_synthesizer* synthesizer, const nemo_speech_tts_prepared* prepared,
    nemo_speech_tts_pcm_callback callback, void* user_data,
    nemo_speech_tts_synthesis_stats* stats_out);

NEMO_SPEECH_TTS_API void nemo_speech_tts_prepared_destroy(nemo_speech_tts_prepared* prepared);

// Prepared accessors (memory owned by the prepared handle; valid until destroy).
// Original input text.
NEMO_SPEECH_TTS_API const char* nemo_speech_tts_prepared_text(
    const nemo_speech_tts_prepared* prepared);
// Text after normalization and sentence chunking (chunks joined by a space).
NEMO_SPEECH_TTS_API const char* nemo_speech_tts_prepared_processed_text(
    const nemo_speech_tts_prepared* prepared);
// Resolved language code and the tokenizer that handled it.
NEMO_SPEECH_TTS_API const char* nemo_speech_tts_prepared_language_code(
    const nemo_speech_tts_prepared* prepared);
NEMO_SPEECH_TTS_API const char* nemo_speech_tts_prepared_tokenizer_name(
    const nemo_speech_tts_prepared* prepared);
// Resolved speaker index.
NEMO_SPEECH_TTS_API int32_t
nemo_speech_tts_prepared_speaker(const nemo_speech_tts_prepared* prepared);
// Magpie text tokens for the whole input (all chunks, concatenated).
NEMO_SPEECH_TTS_API size_t
nemo_speech_tts_prepared_token_count(const nemo_speech_tts_prepared* prepared);
NEMO_SPEECH_TTS_API const int32_t* nemo_speech_tts_prepared_tokens(
    const nemo_speech_tts_prepared* prepared);
// Number of sentence chunks synthesized in sequence (longform).
NEMO_SPEECH_TTS_API size_t
nemo_speech_tts_prepared_chunk_count(const nemo_speech_tts_prepared* prepared);

// ---- Misc ----

// Thread-local last error message for the most recent failed call on this
// thread. Valid until the next nemo_speech_tts_* call on the same thread.
NEMO_SPEECH_TTS_API const char* nemo_speech_tts_last_error(void);
NEMO_SPEECH_TTS_API const char* nemo_speech_tts_version(void);

// Every key accepted by config_file and overrides, with a one-line description,
// in the CLI --help format. Static storage; valid for the life of the process.
NEMO_SPEECH_TTS_API const char* nemo_speech_tts_config_help(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NEMO_SPEECH_TTS_H
