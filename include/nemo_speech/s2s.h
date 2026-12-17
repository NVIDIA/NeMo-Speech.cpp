// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// nemo-speech: stable C ABI for VoiceChat, full-duplex speech-to-speech.
//
// A VoiceChat model listens and speaks at the same time. It runs in 80 ms model steps; each
// output covers nemo_speech_s2s_samples_per_step() input samples (two steps, 160 ms, by
// default) and returns the agent's speech, its text, the user's transcript (RNN-T) and tool
// calls. One nemo_speech_s2s_voicechat holds the model and serves concurrent conversations;
// each nemo_speech_s2s_conversation is one dialogue, driven from one thread at a time
// (push audio, pull outputs, as an ASR stream).
//
// Follows the asr.h contract: opaque handles, append-only size-prefixed structs, status codes
// and a thread-local last error, no exceptions across the ABI.
#ifndef NEMO_SPEECH_S2S_H
#define NEMO_SPEECH_S2S_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(NEMO_SPEECH_S2S_BUILD)
#define NEMO_SPEECH_S2S_API __declspec(dllexport)
#else
#define NEMO_SPEECH_S2S_API __declspec(dllimport)
#endif
#else
#define NEMO_SPEECH_S2S_API __attribute__((visibility("default")))
#endif

typedef struct nemo_speech_s2s_voicechat nemo_speech_s2s_voicechat;
typedef struct nemo_speech_s2s_conversation nemo_speech_s2s_conversation;
typedef struct nemo_speech_s2s_output nemo_speech_s2s_output;

typedef enum nemo_speech_s2s_status {
    NEMO_SPEECH_S2S_OK = 0,
    NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT = 1,
    NEMO_SPEECH_S2S_ERROR_OUT_OF_MEMORY = 2,
    NEMO_SPEECH_S2S_ERROR_RUNTIME = 3,
    // 4 is reserved (CANCELLED in the other families).
    NEMO_SPEECH_S2S_ERROR_RESOURCE_EXHAUSTED = 5,  // every conversation slot is in use
} nemo_speech_s2s_status;

typedef struct nemo_speech_s2s_config {
    size_t size;
    // Converted VoiceChat directory (perception.gguf, nano-v2-vllm/, eartts_vllm/, codec.gguf,
    // llm_aux.gguf, rnnt_tokenizer/). Required, here or as config_file's s2s.model_dir;
    // NULL/"" keeps the config_file value.
    const char* model_dir;
    // A CUDA GPU, numbered as nemo_speech_device_info.gpu_index (discrete and integrated GPUs);
    // the CPU (-1) and GPUs of other backends are refused. Overrides config_file's s2s.gpu.
    int32_t gpu;
    int32_t max_streams;  // concurrent conversations to reserve (<= 127); <= 0 = config_file or 32
    // Advanced configuration (s2s.model_dir, s2s.max_streams, s2s.verbose and the tuning keys
    // s2s.temperature, s2s.top_p, s2s.force_turn_taking_threshold, ...; see
    // nemo_speech_s2s_config_help), applied in this order: library defaults, config_file (its
    // s2s: section, as nemo-speech serve reads it), the fields above, overrides ("key=value",
    // the "s2s." prefix optional).
    const char* config_file;
    const char* const* overrides;
    size_t override_count;
} nemo_speech_s2s_config;

// ---- Model ----

NEMO_SPEECH_S2S_API nemo_speech_s2s_status
nemo_speech_s2s_create(const nemo_speech_s2s_config* cfg, nemo_speech_s2s_voicechat** out);
NEMO_SPEECH_S2S_API void nemo_speech_s2s_destroy(nemo_speech_s2s_voicechat* voicechat);
// Build graphs and caches so the first conversation does not pay for it.
NEMO_SPEECH_S2S_API nemo_speech_s2s_status
nemo_speech_s2s_warmup(nemo_speech_s2s_voicechat* voicechat);
// Rate of the agent's audio (output accessors), and the model input rate (16000; pushes of
// other rates are resampled).
NEMO_SPEECH_S2S_API int32_t
nemo_speech_s2s_output_sample_rate(const nemo_speech_s2s_voicechat* voicechat);
NEMO_SPEECH_S2S_API int32_t
nemo_speech_s2s_input_sample_rate(const nemo_speech_s2s_voicechat* voicechat);
// Model-rate input samples one output covers: s2s.steps_per_call model steps of 1280 samples
// (80 ms; 2 x 1280 = 2560, 160 ms, by default).
NEMO_SPEECH_S2S_API int32_t
nemo_speech_s2s_samples_per_step(const nemo_speech_s2s_voicechat* voicechat);
// Keys and descriptions of every tuning key (static storage).
NEMO_SPEECH_S2S_API const char* nemo_speech_s2s_config_help(void);

// ---- Conversation ----
// The voicechat must outlive its conversations.

// Start a dialogue. `system_prompt` (NULL/"" = none) is prefilled before the first step.
NEMO_SPEECH_S2S_API nemo_speech_s2s_status nemo_speech_s2s_conversation_open(
    nemo_speech_s2s_voicechat* voicechat, const char* system_prompt,
    nemo_speech_s2s_conversation** out);
// Buffer mono float32 user audio (no inference). Rates from 8-96 kHz are resampled to the model
// rate; 0 means the model rate. The rate cannot change within a conversation.
NEMO_SPEECH_S2S_API nemo_speech_s2s_status nemo_speech_s2s_push_f32(
    nemo_speech_s2s_conversation* conversation, const float* samples, size_t n_samples,
    int32_t sample_rate);
// Answer the tool call the agent emitted (an output's function_text), as JSON text; it reaches
// the model with the next step. Responses queue in order.
NEMO_SPEECH_S2S_API nemo_speech_s2s_status nemo_speech_s2s_function_response(
    nemo_speech_s2s_conversation* conversation, const char* response_json);
// Run the model on the next nemo_speech_s2s_samples_per_step() buffered samples, once that much
// audio is buffered. On OK, *out is an output the caller must destroy, or NULL when more audio
// is needed. Call until NULL after each push; for live audio, push in real time (the model
// expects a continuous signal, silence included).
NEMO_SPEECH_S2S_API nemo_speech_s2s_status
nemo_speech_s2s_next(nemo_speech_s2s_conversation* conversation, nemo_speech_s2s_output** out);
// No more user audio: pad and run the buffered tail, then flush. Outputs of the tail and the
// final flush are then returned by nemo_speech_s2s_next; the conversation accepts no more audio.
NEMO_SPEECH_S2S_API nemo_speech_s2s_status
nemo_speech_s2s_finish(nemo_speech_s2s_conversation* conversation);
// Release the dialogue's model state and the handle.
NEMO_SPEECH_S2S_API void nemo_speech_s2s_conversation_close(
    nemo_speech_s2s_conversation* conversation);

// ---- Outputs (memory owned by the output; valid until destroy) ----

// True for a step that produced nothing yet (start-up, or too little audio).
NEMO_SPEECH_S2S_API bool nemo_speech_s2s_output_skipped(const nemo_speech_s2s_output* output);
// The agent's text for this step (a delta; special tokens rendered literally), in whole UTF-8
// characters: one whose bytes span steps arrives with the step that completes it.
NEMO_SPEECH_S2S_API const char* nemo_speech_s2s_output_text(const nemo_speech_s2s_output* output);
// The user's transcript for this step (a delta).
NEMO_SPEECH_S2S_API const char* nemo_speech_s2s_output_asr_text(
    const nemo_speech_s2s_output* output);
// A completed tool call as JSON, emitted once; "" otherwise.
NEMO_SPEECH_S2S_API const char* nemo_speech_s2s_output_function_text(
    const nemo_speech_s2s_output* output);
// The agent's speech, mono float32 at nemo_speech_s2s_output_sample_rate().
NEMO_SPEECH_S2S_API const float* nemo_speech_s2s_output_audio(const nemo_speech_s2s_output* output);
NEMO_SPEECH_S2S_API size_t nemo_speech_s2s_output_audio_count(const nemo_speech_s2s_output* output);
NEMO_SPEECH_S2S_API void nemo_speech_s2s_output_destroy(nemo_speech_s2s_output* output);

// ---- Misc ----

// The library version is in nemo_speech_build_info() (nemo_speech/runtime.h).
NEMO_SPEECH_S2S_API const char* nemo_speech_s2s_last_error(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NEMO_SPEECH_S2S_H
