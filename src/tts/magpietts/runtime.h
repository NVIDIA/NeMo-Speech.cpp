// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace nemo_speech::tts {

enum class MagpieBackendPreference {
    Auto,
    Cpu,
    Cuda,
};

enum class MagpieUmaMode {
    Auto,
    Off,
    On,
};

enum class MagpieLongformMode {
    Auto,
    Off,
    On,
};

struct MagpieRuntimeConfig {
    std::string magpie_model;
    std::string codec_model;
    int speaker = 0;
    int threads = 8;        // 0 = all detected hardware threads, positive = upper limit
    int codec_threads = 0;  // 0 = threads
    int seed = -1;
    int steps = -1;
    int top_k = -1;
    int chunk_frames = 4;
    // Frames of a request's first audio chunk (stateful codec); 0 = chunk_frames. Two frames (one
    // decoder step of a stacked model) reach the first codec decode sooner: on GB10 median time to
    // first audio fell 12-35%, with the audio differing only by codec rounding (~59 dB SNR).
    int first_chunk_frames = 2;
    // In-flight batching: decode each request's first chunk on a dedicated highest-priority codec
    // stream instead of its lane.
    bool codec_priority_first_chunk = false;
    int codec_queue_depth = 4;
    int codec_history_frames = -1;
    int codec_future_frames = 1;
    int window_ms = 0;
    // In-flight batching: up to this many concurrent synthesize() calls share batched decoder
    // steps (each still streams its own audio). 1 = one request at a time. Needs the local
    // transformer; every request uses this config's use_cfg.
    int max_batch_size = 1;
    // In-flight batching scheduler: prefills run between two decode steps, and decode steps that
    // may run back to back while requests wait for prefill.
    int batch_prefills_per_iter = 2;
    int batch_decode_steps_per_prefill = 1;
    // In-flight batching on CUDA: let queued codec chunks run before each decode step's GPU work
    // (audio unchanged).
    bool codec_fence = true;
    // In-flight batching: NanoCodec lanes (CUDA streams) for the requests' audio; 0 = auto (one
    // per slot, 4 to 64).
    int codec_lanes = 0;
    // In-flight batching on CUDA: prefill new requests on a worker thread and stream while the
    // others decode.
    bool async_prefill = false;
    // In-flight batching on CUDA: decode the requests' audio chunks together in batched codec
    // calls.
    bool codec_batch = false;
    // codec_batch is also used when max_batch_size is at least this (0: only when codec_batch is
    // set). On GB10 batched codec calls were 3-11% faster from 16 concurrent requests up and 8%
    // slower at 4.
    int codec_batch_min_slots = 16;
    // In-flight batching on the fused CUDA kernels: F16 self-attention K/V arenas (on by default:
    // 4-9% faster on GB10, WER/UTMOS/DNSMOS/NISQA unchanged; batched audio then differs slightly
    // from the serial runtime's). Ignored where the fused kernels do not run.
    bool batch_kv_f16 = true;
    // In-flight batching on CUDA: prefill the requests admitted together in one batched pass
    // (text encoder, cross K/V and baked-context prefill in one graph, then one first-frame
    // sampling launch) instead of one request at a time.
    bool batched_prefill = true;
    float temperature = 0.0f;
    float cfg_scale = 0.0f;
    bool override_temperature = false;
    bool override_cfg_scale = false;
    bool use_cfg = true;
    bool use_local_transformer = true;
    bool lt_fp32 = false;
    bool use_kv_cache = true;
    bool use_stateful_codec = true;
    bool magpie_cpu = false;
    bool codec_cpu = false;
    bool flush_partial_chunk = true;
    bool verbose = false;
    MagpieBackendPreference lt_backend = MagpieBackendPreference::Auto;
    MagpieBackendPreference sampling_backend = MagpieBackendPreference::Auto;
    MagpieUmaMode uma_mode = MagpieUmaMode::Auto;
    MagpieLongformMode longform_mode = MagpieLongformMode::Auto;
};

struct MagpieSynthesisOptions {
    int speaker = -1;
    int seed = -1;
    int steps = -1;
    int top_k = -1;
    float temperature = 0.0f;
    float cfg_scale = 0.0f;
    bool override_temperature = false;
    bool override_cfg_scale = false;
};

struct MagpieSynthesisStats {
    int sample_rate = 0;
    int generated_frames = 0;
    int chunks = 0;
    int e2e_chunks = 0;
    uint64_t samples_written = 0;
    double tokenizer_ms = 0.0;
    double encoder_ms = 0.0;
    double audio_s = 0.0;
    double elapsed_s = 0.0;
    double rtf = 0.0;
    double rtfx = 0.0;
    double ttfa_ms = 0.0;
    double icl_avg_ms = 0.0;
    double icl_min_ms = 0.0;
    double icl_max_ms = 0.0;
    double decoder_audio_s = 0.0;
    double decoder_elapsed_s = 0.0;
    double decoder_rtfx = 0.0;
    double decoder_ttft_ms = 0.0;
    double decoder_itl_avg_ms = 0.0;
    double decoder_itl_min_ms = 0.0;
    double decoder_itl_max_ms = 0.0;
    double decoder_itl_p95_ms = 0.0;
    double decoder_itl_p99_ms = 0.0;
    double codec_audio_s = 0.0;
    double codec_elapsed_s = 0.0;
    double codec_rtfx = 0.0;
    double codec_ttfa_ms = 0.0;
    double codec_icl_avg_ms = 0.0;
    double codec_icl_min_ms = 0.0;
    double codec_icl_max_ms = 0.0;
    double codec_icl_p95_ms = 0.0;
    double codec_icl_p99_ms = 0.0;
    double e2e_ttfa_ms = 0.0;
    double e2e_icl_avg_ms = 0.0;
    double e2e_icl_min_ms = 0.0;
    double e2e_icl_max_ms = 0.0;
    double e2e_icl_p95_ms = 0.0;
    double e2e_icl_p99_ms = 0.0;
    double e2e_rtfx = 0.0;
};

class MagpieTtsRuntime {
   public:
    using PcmCallback = std::function<bool(const std::string&)>;

    explicit MagpieTtsRuntime(MagpieRuntimeConfig config);
    ~MagpieTtsRuntime();

    MagpieTtsRuntime(const MagpieTtsRuntime&) = delete;
    MagpieTtsRuntime& operator=(const MagpieTtsRuntime&) = delete;

    int sample_rate() const;
    int speaker_count() const;
    const std::vector<std::string>& speaker_names() const;
    const std::string& model_name() const;
    const std::string& tokenizer_profile() const;
    int text_vocab_size() const;

    MagpieSynthesisStats synthesize(
        const std::vector<int32_t>& tokens, const MagpieSynthesisOptions& options,
        const PcmCallback& pcm_callback);
    MagpieSynthesisStats synthesize(
        const std::vector<std::vector<int32_t>>& token_chunks,
        const MagpieSynthesisOptions& options, const PcmCallback& pcm_callback);

   private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nemo_speech::tts
