// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// nemo-speech: stable C ABI for ASR.
//
// This is the installed binary contract: opaque handles, POD structs, explicit
// ownership, no exceptions, no STL, no C++ name mangling. The C++ library
// (Recognizer/RecognitionStream) sits behind these handles. Names and behavior
// mirror Riva ASR (Recognize / StreamingRecognize / word time offsets / finals
// / force_eou).
//
// Compatibility (v1):
//   - Exported symbols: only nemo_speech_asr_*.
//   - Config structs are append-only and start with `size`; a function tolerates
//     a smaller `size` by defaulting the missing tail fields. A new field starts at
//     or past the previous release's sizeof (a reserved member fills its tail
//     padding), so `size` tells the layouts apart. Subsystem configs
//     are referenced by optional pointer (NULL = defaults). A struct that grows is
//     filled through a size-aware function (nemo_speech_asr_recognition_options_init),
//     not returned by value, which would write past a caller's older, smaller struct.
//   - Status enum values and result accessors are append-only.
//   - Breaking changes require a new SONAME / v2 symbols.
#ifndef NEMO_SPEECH_ASR_H
#define NEMO_SPEECH_ASR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(NEMO_SPEECH_ASR_BUILD)
#define NEMO_SPEECH_ASR_API __declspec(dllexport)
#else
#define NEMO_SPEECH_ASR_API __declspec(dllimport)
#endif
#else
#define NEMO_SPEECH_ASR_API __attribute__((visibility("default")))
#endif

typedef struct nemo_speech_asr_recognizer nemo_speech_asr_recognizer;
typedef struct nemo_speech_asr_stream nemo_speech_asr_stream;
typedef struct nemo_speech_asr_result nemo_speech_asr_result;

typedef enum nemo_speech_asr_status {
    NEMO_SPEECH_ASR_OK = 0,
    NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT = 1,
    NEMO_SPEECH_ASR_ERROR_OUT_OF_MEMORY = 2,
    NEMO_SPEECH_ASR_ERROR_RUNTIME = 3,
    NEMO_SPEECH_ASR_ERROR_CANCELLED = 4,
    // Capacity is exhausted right now (e.g. the speech-LLM request queue is full); retry later.
    // Transports map it to HTTP 429 / gRPC RESOURCE_EXHAUSTED.
    NEMO_SPEECH_ASR_ERROR_RESOURCE_EXHAUSTED = 5,
    // The recognizer cannot take requests (shutting down). HTTP 503 / gRPC UNAVAILABLE.
    NEMO_SPEECH_ASR_ERROR_UNAVAILABLE = 6,
} nemo_speech_asr_status;

typedef enum nemo_speech_asr_decoder_kind {
    NEMO_SPEECH_ASR_DECODER_GREEDY = 0,
    NEMO_SPEECH_ASR_DECODER_FLASHLIGHT = 1,
} nemo_speech_asr_decoder_kind;

// ---- Startup config (subsystem structs, referenced by optional pointer) ----

typedef struct nemo_speech_asr_backend_config {
    size_t size;
    int32_t gpu;       // -1 = CPU
    int32_t reserved;  // unused; keeps the fields below past the first release's sizeof
    int32_t threads;   // CPU backend threads; <= 0 = default (min(8, hardware threads))
} nemo_speech_asr_backend_config;

typedef struct nemo_speech_asr_model_config {
    size_t size;
    const char* path;
    const char* name;  // optional; NULL/"" = derived from model
} nemo_speech_asr_model_config;

// Streaming execution policy (latency/throughput), not model identity.
typedef struct nemo_speech_asr_streaming_config {
    size_t size;
    float chunk_size;            // s (CTC buffered window)
    float ctc_left_padding;      // s
    float ctc_right_padding;     // s
    int32_t rnnt_right_context;  // encoder frames; -1 = model default
} nemo_speech_asr_streaming_config;

typedef struct nemo_speech_asr_decoder_config {
    size_t size;
    nemo_speech_asr_decoder_kind kind;
    const char* flashlight_lm;
    const char* flashlight_lexicon;
    const char* flashlight_tokenizer;
    int32_t beam_size;
    int32_t beam_size_token;
    double beam_threshold;
    double lm_weight;
    double word_insertion_score;
    // Max magnitude of a per-word speech-context boost. The boost is added to a
    // word's score on every emission, so an unbounded value makes the word
    // repeat spuriously; this caps it. 0 keeps the default (10.0).
    double max_boost;
} nemo_speech_asr_decoder_config;

typedef struct nemo_speech_asr_vad_config {
    size_t size;
    const char* model_path;  // empty/NULL = no VAD
    bool enable_masking;
    float onset;
    float offset;
} nemo_speech_asr_vad_config;

typedef struct nemo_speech_asr_endpointing_config {
    size_t size;
    bool enable;
    bool vad_based;
    int32_t stop_history_eou_ms;
} nemo_speech_asr_endpointing_config;

typedef struct nemo_speech_asr_postproc_config {
    size_t size;
    const char* profanity_list_path;
    // Direct grammar dir, or a root with per-language children (en/, es/, ...).
    const char* itn_model_dir;
    const char* pnc_model_path;
} nemo_speech_asr_postproc_config;

// Speaker diarization sidecar (Sortformer). Geometry uses streaming defaults
// unless overridden; left_context_frames uses a negative sentinel because zero is valid.
typedef struct nemo_speech_asr_diar_config {
    size_t size;
    const char* model_path;  // empty/NULL = diarization not available
    int32_t chunk_frames;
    int32_t right_context_frames;
    int32_t left_context_frames;  // 0 is a valid value; < 0 = default
    int32_t fifo_frames;
    int32_t spkcache_frames;
    int32_t update_period_frames;
    // Geometry preset, as nemo_speech_diar_model_config.preset; NULL/"" = the model's
    // low-latency default. The frame fields above override it.
    const char* preset;
} nemo_speech_asr_diar_config;

// Transparent dynamic batching across concurrent recognition calls. A single
// recognizer owns one model; callers submit independent utterances from
// multiple threads and compatible neural work is combined into GPU batches.
// This does not create additional recognizers or model copies.
typedef struct nemo_speech_asr_batching_config {
    size_t size;
    bool enable;
    int32_t max_batch_size;
    int32_t max_queue_delay_us;
    int32_t max_queue_depth;
    int32_t ingress_cohort_delay_us;
    int32_t state_arena_slots;
} nemo_speech_asr_batching_config;

// Speech-LLM (SALM) transcription: nemo_speech_asr_model_config.path names the
// decoder GGUF, which names its encoder file (in the same directory) or takes
// one from encoder_path; word timestamps and speakers need the CTC timestamp
// head the encoder file carries. SALM recognizes
// complete audio only (nemo_speech_asr_streaming_recognize returns
// INVALID_ARGUMENT), batches concurrent nemo_speech_asr_recognize_f32 calls
// continuously (of the batching config only max_queue_depth applies), and keeps
// the model's own punctuation and casing. Requires a library built with
// NEMO_SPEECH_BUILD_SPEECHLM; otherwise creation returns INVALID_ARGUMENT. A
// zeroed struct sets mtp_draft = 0 (MTP off) and batched = 0 (the upstream llama.cpp path);
// start from nemo_speech_asr_salm_config_default() to keep every library default.
typedef struct nemo_speech_asr_salm_config {
    size_t size;
    const char* encoder_path;  // encoder GGUF; NULL/"" = the encoder file the decoder names
    int32_t max_sequences;     // concurrent decode slots; <= 0 = default
    int32_t mtp_draft;         // speculative draft tokens; 0 disables MTP; < 0 = default
    // Decoder blocks whose MoE expert weights stay in system RAM (llama.cpp's --n-cpu-moe), for
    // GPUs smaller than the decoder; decoding is slower and without MTP. <= 0 = all on the GPU.
    int32_t n_cpu_moe;
    // 1: the batched CUDA path where available; 0: the upstream llama.cpp path (less GPU memory,
    // no MTP); < 0 = default (1).
    int32_t batched;
} nemo_speech_asr_salm_config;

typedef struct nemo_speech_asr_recognizer_config {
    size_t size;
    const nemo_speech_asr_backend_config* backend;
    const nemo_speech_asr_model_config* model;
    const nemo_speech_asr_streaming_config* streaming;
    const nemo_speech_asr_decoder_config* decoder;
    const nemo_speech_asr_vad_config* vad;
    const nemo_speech_asr_endpointing_config* endpointing;
    const nemo_speech_asr_postproc_config* postproc;
    const nemo_speech_asr_diar_config* diar;
    const nemo_speech_asr_batching_config* batching;
    const nemo_speech_asr_salm_config* salm;  // NULL = not SALM
    // Advanced configuration, applied in this order: library defaults, config_file, the
    // subsystem structs above (a non-NULL struct overrides the file for the fields it
    // carries), overrides. Keys are those of docs/asr/configuration.md.
    const char* config_file;       // YAML in the CLI/server format; only its asr: section is read
    const char* const* overrides;  // "key=value" strings; the "asr." key prefix is optional
    size_t override_count;
} nemo_speech_asr_recognizer_config;

// ---- Per-request options ----

// Cancels requests that reference it. Thread-safe. nemo_speech_asr_recognize_f32 and
// nemo_speech_asr_streaming_recognize read the token from their options once, when they start, and
// keep their own reference to its state: the token must stay valid until that call returns, and
// may be destroyed after that while a stream created with it is still in use (cancelling it first
// still reaches the stream). Speech-LLM requests stop while queued or decoding; streams report
// NEMO_SPEECH_ASR_ERROR_CANCELLED from their next call.
typedef struct nemo_speech_asr_cancel_token nemo_speech_asr_cancel_token;

typedef enum nemo_speech_asr_task {
    NEMO_SPEECH_ASR_TASK_TRANSCRIBE = 0,
    NEMO_SPEECH_ASR_TASK_TRANSLATE = 1,  // speech translation (speech-LLM recognizers)
} nemo_speech_asr_task;

// Speech-LLM response text as it is generated: the pieces add up to the transcript. Called
// from a decoder thread; it must return quickly.
typedef void (*nemo_speech_asr_text_callback)(const char* text, size_t length, void* user_data);

typedef struct nemo_speech_asr_speech_context {
    size_t size;
    const char* const* phrases;
    size_t phrase_count;
    float boost;
} nemo_speech_asr_speech_context;

typedef struct nemo_speech_asr_recognition_options {
    size_t size;
    const char* request_id;     // echoed by transports; not used for state
    const char* language_code;  // prompt selection; Canary requires an explicit language
    // Streaming: also return interim results. A struct from a header without interim_words
    // (below) always gets interims, as those releases did.
    bool interim_results;
    bool enable_word_time_offsets;      // SALM: requires the CTC timestamp head (encoder file)
    bool enable_automatic_punctuation;  // SALM keeps the model's own punctuation either way
    bool verbatim_transcripts;
    bool profanity_filter;
    int32_t stop_history_eou_ms;  // <= 0 = server default
    const nemo_speech_asr_speech_context* speech_contexts;
    size_t speech_context_count;
    // Number of ranked hypotheses (N-best) to return; <= 1 = 1-best (default).
    // >1 only takes effect with a beam decoder that implements N-best - greedy
    // heads always return 1. Use nemo_speech_asr_result_alternative_count() to read back
    // how many a result actually carries.
    int32_t max_alternatives;
    // Tag each word of the top alternative with a 1-based speaker id
    // (nemo_speech_asr_result_word_speaker_tag). Requires the recognizer to have been
    // created with a diar model (nemo_speech_asr_diar_config.model_path) or, for SALM,
    // an encoder file with the CTC timestamp head, else the request fails with INVALID_ARGUMENT.
    // max_speaker_count is accepted for compatibility but is ignored; capacity is determined by the
    // loaded Sortformer model (four speakers for V2, eight for supported V3).
    bool enable_speaker_diarization;
    int32_t max_speaker_count;
    // Speech translation target ("de", "fr", ...). Models that translate natively (Canary):
    // NULL/"" or the source language = transcription. Speech-LLM (SALM): the target of task
    // TRANSLATE; NULL/"" = English. Other models reject a different target.
    const char* target_language;
    // Interim results also carry word timings (when requested) and speaker tags.
    bool interim_words;
    const nemo_speech_asr_cancel_token* cancel_token;  // NULL = never cancelled
    // Speech-LLM (SALM) requests; other backends ignore these fields.
    nemo_speech_asr_task task;
    // Replaces the served instruction text (" <|audio|>" is appended when absent; no language
    // hint is added). NULL/"" = the served prompt.
    const char* instructions;
    float temperature;  // 0 = greedy; up to 1 (other values: INVALID_ARGUMENT)
    bool has_seed;      // seed applies only when set
    uint64_t seed;
    nemo_speech_asr_text_callback on_text;  // NULL = none
    void* on_text_user_data;
} nemo_speech_asr_recognition_options;

// Fills the first `size` bytes of `options` with the library defaults and sets
// options->size = size; pass sizeof(*options). The defaults are zero except
// interim_results = true (as Riva's library and clients) and max_alternatives = 1; a
// zeroed struct asks for finals only. INVALID_ARGUMENT for a NULL `options` or a `size`
// below sizeof(size_t).
//
// Replaces nemo_speech_asr_recognition_options_default(), which returned the struct by
// value: the library still exports it for binaries built against earlier headers, and it
// returns their layout (the fields through max_speaker_count).
NEMO_SPEECH_ASR_API nemo_speech_asr_status
nemo_speech_asr_recognition_options_init(nemo_speech_asr_recognition_options* options, size_t size);

// A zero-initialized struct with `size` set to the current sizeof, holding the library's
// defaults.
NEMO_SPEECH_ASR_API nemo_speech_asr_salm_config nemo_speech_asr_salm_config_default(void);

// ---- Recognizer ----

NEMO_SPEECH_ASR_API nemo_speech_asr_status nemo_speech_asr_create(
    const nemo_speech_asr_recognizer_config* cfg, nemo_speech_asr_recognizer** out);

NEMO_SPEECH_ASR_API void nemo_speech_asr_destroy(nemo_speech_asr_recognizer* recognizer);

// Offline (proto: Recognize): decode a whole utterance. `samples` is mono
// float32. Rates from 8-96 kHz are resampled to the model rate; 0 means the
// samples are already at the model rate.
NEMO_SPEECH_ASR_API nemo_speech_asr_status nemo_speech_asr_recognize_f32(
    nemo_speech_asr_recognizer* recognizer, const nemo_speech_asr_recognition_options* options,
    const float* samples, size_t n_samples, int32_t sample_rate, nemo_speech_asr_result** out);

// ---- Streaming (proto: StreamingRecognize) ----

// Start a streaming recognition; *out is a stream handle driven by the
// nemo_speech_asr_stream_* calls below and released with nemo_speech_asr_stream_close.
NEMO_SPEECH_ASR_API nemo_speech_asr_status nemo_speech_asr_streaming_recognize(
    nemo_speech_asr_recognizer* recognizer, const nemo_speech_asr_recognition_options* options,
    nemo_speech_asr_stream** out);

// Buffer mono float32 audio (no decode). Rates from 8-96 kHz are resampled to
// the model rate; 0 means model rate. The rate cannot change within a stream.
// next() drives decoding.
NEMO_SPEECH_ASR_API nemo_speech_asr_status nemo_speech_asr_stream_push_f32(
    nemo_speech_asr_stream* stream, const float* samples, size_t n_samples, int32_t sample_rate);

// Latch an immediate end-of-utterance, honored on the next nemo_speech_asr_stream_next.
NEMO_SPEECH_ASR_API nemo_speech_asr_status
nemo_speech_asr_stream_force_endpoint(nemo_speech_asr_stream* stream);

// No more audio: flush the tail. The end-of-stream final is then returned by
// nemo_speech_asr_stream_next.
NEMO_SPEECH_ASR_API nemo_speech_asr_status
nemo_speech_asr_stream_finish(nemo_speech_asr_stream* stream);

// Pull one result. On NEMO_SPEECH_ASR_OK, *out is a result handle the caller must
// destroy, or NULL when nothing is currently available (need more audio).
NEMO_SPEECH_ASR_API nemo_speech_asr_status
nemo_speech_asr_stream_next(nemo_speech_asr_stream* stream, nemo_speech_asr_result** out);

NEMO_SPEECH_ASR_API void nemo_speech_asr_stream_close(nemo_speech_asr_stream* stream);

// ---- Result accessors (memory owned by the result; valid until destroy) ----
//
// A result carries one or more ranked alternatives (N-best), best first. The
// per-alternative accessors take an `alt` index in [0, alternative_count);
// `alt = 0` is the top hypothesis. Today alternative_count is always 1 (greedy
// heads emit one hypothesis; beam N-best is wired but not yet implemented), so
// passing 0 is the common case. is_final / audio_processed / channel_tag are
// per-result.

NEMO_SPEECH_ASR_API bool nemo_speech_asr_result_is_final(const nemo_speech_asr_result* result);
// Seconds of audio decoded so far, excluding audio buffered as lookahead; the
// whole input duration on the end-of-stream result.
NEMO_SPEECH_ASR_API float nemo_speech_asr_result_audio_processed(
    const nemo_speech_asr_result* result);
// 1-based input channel this result belongs to (proto channel_tag). Mono input
// is always 1; multi-channel recognition is not implemented, so this is 1 today.
NEMO_SPEECH_ASR_API int32_t
nemo_speech_asr_result_channel_tag(const nemo_speech_asr_result* result);

NEMO_SPEECH_ASR_API size_t
nemo_speech_asr_result_alternative_count(const nemo_speech_asr_result* result);
NEMO_SPEECH_ASR_API const char* nemo_speech_asr_result_transcript(
    const nemo_speech_asr_result* result, size_t alt);
NEMO_SPEECH_ASR_API float nemo_speech_asr_result_confidence(
    const nemo_speech_asr_result* result, size_t alt);

NEMO_SPEECH_ASR_API size_t
nemo_speech_asr_result_word_count(const nemo_speech_asr_result* result, size_t alt);
NEMO_SPEECH_ASR_API const char* nemo_speech_asr_result_word_text(
    const nemo_speech_asr_result* result, size_t alt, size_t i);
NEMO_SPEECH_ASR_API int32_t
nemo_speech_asr_result_word_start_time(const nemo_speech_asr_result* result, size_t alt, size_t i);
NEMO_SPEECH_ASR_API int32_t
nemo_speech_asr_result_word_end_time(const nemo_speech_asr_result* result, size_t alt, size_t i);
NEMO_SPEECH_ASR_API float nemo_speech_asr_result_word_confidence(
    const nemo_speech_asr_result* result, size_t alt, size_t i);
// 1-based speaker id when diarization was requested; 0 = untagged.
NEMO_SPEECH_ASR_API int32_t
nemo_speech_asr_result_word_speaker_tag(const nemo_speech_asr_result* result, size_t alt, size_t i);

NEMO_SPEECH_ASR_API size_t
nemo_speech_asr_result_language_count(const nemo_speech_asr_result* result, size_t alt);
NEMO_SPEECH_ASR_API const char* nemo_speech_asr_result_language_code(
    const nemo_speech_asr_result* result, size_t alt, size_t i);

NEMO_SPEECH_ASR_API void nemo_speech_asr_result_destroy(nemo_speech_asr_result* result);

// ---- Introspection ----

typedef struct nemo_speech_asr_recognizer_info {
    size_t size;
    int32_t sample_rate;  // model input rate (audio of any 8-96 kHz rate is resampled)
    bool supports_streaming;
    bool supports_word_timestamps;
    bool supports_speaker_diarization;
    bool supports_translation;   // NEMO_SPEECH_ASR_TASK_TRANSLATE
    bool supports_instructions;  // instructions / temperature / seed
} nemo_speech_asr_recognizer_info;

// Fills the fields `info->size` covers.
NEMO_SPEECH_ASR_API nemo_speech_asr_status nemo_speech_asr_get_info(
    const nemo_speech_asr_recognizer* recognizer, nemo_speech_asr_recognizer_info* info);
NEMO_SPEECH_ASR_API const char* nemo_speech_asr_model_name(
    const nemo_speech_asr_recognizer* recognizer);
// Language codes the model takes as language_code.
NEMO_SPEECH_ASR_API size_t
nemo_speech_asr_language_count(const nemo_speech_asr_recognizer* recognizer);
NEMO_SPEECH_ASR_API const char* nemo_speech_asr_language(
    const nemo_speech_asr_recognizer* recognizer, size_t i);
// Target languages of NEMO_SPEECH_ASR_TASK_TRANSLATE.
NEMO_SPEECH_ASR_API size_t
nemo_speech_asr_translation_language_count(const nemo_speech_asr_recognizer* recognizer);
NEMO_SPEECH_ASR_API const char* nemo_speech_asr_translation_language(
    const nemo_speech_asr_recognizer* recognizer, size_t i);
// Build lazy graph shapes and streaming state so the first request is not slow.
NEMO_SPEECH_ASR_API nemo_speech_asr_status
nemo_speech_asr_warmup(nemo_speech_asr_recognizer* recognizer);
// Keys, aliases and descriptions of every advanced configuration key (static storage).
NEMO_SPEECH_ASR_API const char* nemo_speech_asr_config_help(void);

// ---- Cancellation ----

NEMO_SPEECH_ASR_API nemo_speech_asr_status
nemo_speech_asr_cancel_token_create(nemo_speech_asr_cancel_token** out);
NEMO_SPEECH_ASR_API void nemo_speech_asr_cancel_token_cancel(nemo_speech_asr_cancel_token* token);
NEMO_SPEECH_ASR_API bool nemo_speech_asr_cancel_token_is_cancelled(
    const nemo_speech_asr_cancel_token* token);
NEMO_SPEECH_ASR_API void nemo_speech_asr_cancel_token_destroy(nemo_speech_asr_cancel_token* token);

// ---- More result accessors ----

// Interim stability estimate (proto stability); 0 for finals.
NEMO_SPEECH_ASR_API float nemo_speech_asr_result_stability(const nemo_speech_asr_result* result);
// Streaming: sentence punctuation emitted after the previous final's endpoint. Append it to
// that final; it is not part of this result's transcript.
NEMO_SPEECH_ASR_API const char* nemo_speech_asr_result_late_punctuation(
    const nemo_speech_asr_result* result);

// One word, for bulk reads and rendering. Strings filled by nemo_speech_asr_result_words
// are owned by the result.
typedef struct nemo_speech_asr_word {
    const char* text;
    // The word as running text and subtitles show it (a Chinese, Japanese or Thai character
    // keeps the punctuation around it); never NULL, equals text when there is no separate form.
    const char* display;
    const char* language_code;  // "" unless language detection tagged the word
    int32_t start_time;         // ms
    int32_t end_time;           // ms
    float confidence;
    int32_t speaker_tag;  // 1-based; 0 = untagged
    bool joins_previous;  // the word follows the previous one without a space
} nemo_speech_asr_word;

// All words of alternative `alt` in one call. Two-call pattern: out = NULL returns the
// count; then pass a buffer of at least *count elements. `word_size` is
// sizeof(nemo_speech_asr_word) as the caller compiled it (the array stride); fields
// beyond it are not written, so the struct can grow.
NEMO_SPEECH_ASR_API nemo_speech_asr_status nemo_speech_asr_result_words(
    const nemo_speech_asr_result* result, size_t alt, nemo_speech_asr_word* out, size_t capacity,
    size_t word_size, size_t* count);

// Speech-LLM details as a JSON object (schema_version, task, language, duration, text,
// words, word_timestamp_alignment, diarization_timestamps, speaker_word_timestamps,
// unaligned_words, warnings, usage), with the field names of the HTTP API's transcription
// object. "" for other backends.
NEMO_SPEECH_ASR_API const char* nemo_speech_asr_result_details_json(
    const nemo_speech_asr_result* result);

// ---- Live diarization ----
// A streaming final carries the speaker tags known when it is returned; the diarizer can
// still revise words before stable_speaker_time. Keep recent finals and refresh them until
// their words end before that time.

// Audio time (s) before which speaker labels no longer change; 0 without diarization.
NEMO_SPEECH_ASR_API nemo_speech_asr_status
nemo_speech_asr_stream_stable_speaker_time(const nemo_speech_asr_stream* stream, double* seconds);
// Retag the top alternative's words of a result from this stream with the current labels.
NEMO_SPEECH_ASR_API nemo_speech_asr_status nemo_speech_asr_stream_refresh_speakers(
    const nemo_speech_asr_stream* stream, nemo_speech_asr_result* result);

// ---- Rendering ----

typedef enum nemo_speech_asr_render_format {
    // Plain text, one paragraph per speaker turn with "Speaker N: " before tagged turns.
    NEMO_SPEECH_ASR_RENDER_SPEAKER_TURNS = 0,
    NEMO_SPEECH_ASR_RENDER_SRT = 1,
    NEMO_SPEECH_ASR_RENDER_VTT = 2,
} nemo_speech_asr_render_format;

// Render words (e.g. the words of every final of a stream, in order) the way the CLI and
// the HTTP transcription API do: subtitle cues of up to two lines that prefer sentence,
// clause and pause boundaries and never span a speaker change. `fallback_text` is shown as
// one cue spanning `audio_ms` when there are no words. Two-call pattern: *length receives
// the byte length (excluding the terminator); `out` is written, NUL-terminated, when
// capacity > *length.
NEMO_SPEECH_ASR_API nemo_speech_asr_status nemo_speech_asr_render(
    const nemo_speech_asr_word* words, size_t word_count, size_t word_size,
    nemo_speech_asr_render_format format, const char* fallback_text, int32_t audio_ms, char* out,
    size_t capacity, size_t* length);

// ---- Misc ----

// Thread-local last error message for the most recent failed call on this
// thread. Valid until the next nemo_speech_asr_* call on the same thread.
NEMO_SPEECH_ASR_API const char* nemo_speech_asr_last_error(void);
NEMO_SPEECH_ASR_API const char* nemo_speech_asr_version(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NEMO_SPEECH_ASR_H
