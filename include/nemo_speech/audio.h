// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// nemo-speech: stable C ABI for audio decoding.
//
// Decodes audio files and buffers into the 16 kHz mono float samples that the ASR and
// diarization models take, exactly as the CLI and the HTTP/gRPC servers do: WAV (RIFF, RIFX,
// RF64/BW64; PCM 8/16/24/32-bit, IEEE float 32/64, A-law, mu-law, WAVE_FORMAT_EXTENSIBLE),
// FLAC and MP3, any channel count (downmixed) and any rate from 8 to 96 kHz (resampled). The
// format is detected from the content. Other containers (Ogg, MP4/M4A, WebM, AIFF, ...) fail
// with NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT.
//
// Follows the asr.h contract (opaque handles, append-only size-prefixed structs, no
// exceptions across the ABI) and lives in the same library: status codes and
// nemo_speech_asr_last_error() are shared.
#ifndef NEMO_SPEECH_AUDIO_H
#define NEMO_SPEECH_AUDIO_H

#include "nemo_speech/asr.h"  // NEMO_SPEECH_ASR_API, nemo_speech_asr_status, last_error

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nemo_speech_audio nemo_speech_audio;

typedef struct nemo_speech_audio_decode_options {
    size_t size;
    // Reject audio longer than this many seconds; decoding stops at the limit, so a small
    // compressed input cannot expand past it. 0 = no limit.
    double max_duration_seconds;
} nemo_speech_audio_decode_options;

typedef enum nemo_speech_audio_raw_encoding {
    NEMO_SPEECH_AUDIO_RAW_PCM16 = 0,  // little-endian signed 16-bit
    NEMO_SPEECH_AUDIO_RAW_MULAW = 1,  // 8-bit G.711 mu-law
    NEMO_SPEECH_AUDIO_RAW_ALAW = 2,   // 8-bit G.711 A-law
} nemo_speech_audio_raw_encoding;

// `options` may be NULL (no length limit). On success *out holds the decoded audio; release
// it with nemo_speech_audio_destroy.
NEMO_SPEECH_ASR_API nemo_speech_asr_status nemo_speech_audio_decode_file(
    const char* path, const nemo_speech_audio_decode_options* options, nemo_speech_audio** out);
NEMO_SPEECH_ASR_API nemo_speech_asr_status nemo_speech_audio_decode_memory(
    const void* data, size_t size, const nemo_speech_audio_decode_options* options,
    nemo_speech_audio** out);
// Headerless interleaved samples at `sample_rate` with `channels` channels (Riva LINEAR_PCM,
// MULAW and ALAW requests), decoded exactly as the same samples in a WAV file.
NEMO_SPEECH_ASR_API nemo_speech_asr_status nemo_speech_audio_decode_raw(
    const void* data, size_t size, nemo_speech_audio_raw_encoding encoding, int32_t sample_rate,
    int32_t channels, const nemo_speech_audio_decode_options* options, nemo_speech_audio** out);

// Decoded audio: mono float32 at nemo_speech_audio_sample_rate() (16000), on the PCM16 grid.
// The sample pointer is owned by the handle and valid until it is destroyed.
NEMO_SPEECH_ASR_API const float* nemo_speech_audio_samples(const nemo_speech_audio* audio);
NEMO_SPEECH_ASR_API size_t nemo_speech_audio_sample_count(const nemo_speech_audio* audio);
NEMO_SPEECH_ASR_API int32_t nemo_speech_audio_sample_rate(const nemo_speech_audio* audio);
NEMO_SPEECH_ASR_API void nemo_speech_audio_destroy(nemo_speech_audio* audio);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // NEMO_SPEECH_AUDIO_H
