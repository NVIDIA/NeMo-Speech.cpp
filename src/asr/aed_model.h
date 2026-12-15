// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Canary (attention encoder-decoder: FastConformer encoder + Transformer decoder) speech
// recognition and translation. Offline only: audio longer than max_segment_seconds is split at
// quiet points into segments decoded in turn.
//
// Serial decoding, static batches and the in-flight batching engine all run the same request and
// backend (decoders/aed/aed_batch.h) over one network, so they return the same tokens.
#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "aed_batch.h"
#include "aed_network.h"
#include "aed_prompt.h"
#include "aed_tokenizer.h"
#include "batching/scheduler.h"
#include "model.h"

namespace nemo_speech::asr {

class AedModel final : public AsrModel {
   public:
    // Rows of every decoder step graph (see aed_network.h): the decode rows rounded up to 8, 16
    // or 32 (more rows run 32 per graph). One width per model keeps serial, static and in-flight
    // decoding token-identical; wider steps read the decoder weights once for more rows.
    static int step_lanes_for(int decode_rows) {
        return decode_rows <= 8 ? 8 : decode_rows <= 16 ? 16 : 32;
    }
    // Canary was trained on utterances of up to 40 s.
    static constexpr double kMaxSegmentSeconds = 40.0;

    AedModel(ggml_runtime::BackendManager& bm, Common&& c, const BatchingConfig& batching);
    ~AedModel() override;

    HeadKind head_kind() const override { return HeadKind::Aed; }
    std::vector<DiagSession> diagnostic_sessions() const override;

    const AedConfig& aed_config() const { return cfg_; }
    const AedTokenizer& tokenizer() const { return tokenizer_; }
    BatchMetrics offline_frontend_batch_metrics() const { return offline_fe_->batch_metrics(); }
    bool supports_timestamps() const { return cfg_.prompt_format == "canary2"; }
    // Prompt languages double as the supported source and target languages.
    bool has_prompt() const override { return true; }
    std::vector<std::string> prompt_languages() const override { return cfg_.languages; }
    bool supports_language(const std::string& code) const;
    bool decodes_whole_requests() const override { return true; }
    std::unique_ptr<AsrRunner> make_request_runner() override;
    bool translates(const std::string& source, const std::string& target) const override;
    bool decode_batch_stats(
        uint64_t& steps, uint64_t& rows, int& max_batch, uint64_t* singletons = nullptr,
        bool reset_decode_peak = false) const override;
    // Decoding slots: requests a static batch or the engine may hold at once.
    int slots() const { return net_->slots(); }

    // Prompt ids for a task (throws std::invalid_argument when unsupported).
    std::vector<int32_t> prompt_ids(const AedTask& task) const;
    // Near-equal segments of at most kMaxSegmentSeconds, each cut at the quietest 50 ms within 5 s
    // of its ideal boundary.
    std::vector<AedSegment> segment(const float* audio, size_t n_samples) const;

    // A request for `audio` (which must outlive it); nullptr with the reason in error.
    std::shared_ptr<AedRequest> make_request(
        const float* audio, size_t n_samples, const AedTask& task, std::string* error) const;

    // Serial decoding (a static batch of one). Not while the engine runs.
    AedResult transcribe(const float* audio, size_t n_samples, const AedTask& task);
    // Static batching: requests in groups of `batch` (<= slots()). decode_seconds (optional)
    // receives the wall time of the batched run. Not while the engine runs.
    std::vector<AedResult> transcribe_static(
        const std::vector<std::shared_ptr<AedRequest>>& requests, int batch,
        double* decode_seconds = nullptr);
    // Rebuild the network with encoder memory for segments of up to `seconds` (at least
    // kMaxSegmentSeconds; segmenting is unchanged). Diagnostics: teacher forcing a whole long clip.
    // Not while the engine runs.
    void set_memory_seconds(double seconds);
    // Teacher forcing: log-probs of each target token after `prompt` (diagnostics).
    AedResult teacher_forced(
        const float* audio, size_t n_samples, const std::vector<int32_t>& prompt,
        const std::vector<int32_t>& targets);

    // The in-flight batching engine (created and started on first use). Once it exists every
    // request must go through it.
    AedScheduler& engine();
    bool engine_running() const;
    void set_engine_config(const batching::SchedulerConfig& config);
    batching::SchedulerConfig engine_config() const;
    batching::Stats engine_stats() const;
    // Through the engine when batching is enabled, serially otherwise.
    AedResult recognize(
        const float* audio, size_t n_samples, const AedTask& task,
        const std::function<bool()>& cancelled = {});

    // Diagnostics: mel features [n_frames][n_mels] (frame-major) and the encoder output
    // [T][d_model] of the whole audio (no segmenting), and a padded batch through the encoder.
    void mel(const float* audio, size_t n_samples, std::vector<float>& features, int& n_frames);
    void encode(const float* audio, size_t n_samples, std::vector<float>& enc, int& n_enc);
    void encode_batch(
        const std::vector<std::vector<float>>& audios, std::vector<std::vector<float>>& enc);

   private:
    void ensure_no_engine(const char* what) const;
    void build_network(int slots, int decode_seats, double memory_seconds);

    AedConfig cfg_;
    AedTokenizer tokenizer_;
    AedDecodeLimits limits_;
    BatchingConfig batching_;
    std::unique_ptr<MelSpectrogramExtractor> offline_fe_;
    std::unique_ptr<AedNetwork> net_;
    std::unique_ptr<AedBatchBackend> backend_;
    std::mutex run_mu_;  // serial / static / diagnostic runs
    mutable std::mutex engine_mu_;
    batching::SchedulerConfig engine_cfg_;
    std::unique_ptr<AedScheduler> engine_;
};

}  // namespace nemo_speech::asr
