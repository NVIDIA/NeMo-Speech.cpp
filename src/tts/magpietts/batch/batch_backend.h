// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Model side of the MagpieTTS in-flight batching engine: per-slot prefill (eager baked-context
// prefill into shared scratch caches, handed over to the slot) and batched decode steps (the
// batched decoder graph followed by the batched local transformer).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "batch_config.h"
#include "batch_decoder.h"
#include "batch_lt.h"
#include "batch_scheduler.h"
#include "decoder.h"
#include "encoder.h"
#include "model.h"

namespace nemo_speech::tts {

class MagpieBatchModelBackend final : public IMagpieBatchBackend {
   public:
    MagpieBatchModelBackend(const magpietts_model& model, const MagpieBatchConfig& config);
    ~MagpieBatchModelBackend() override;

    bool init(std::string* error);

    int textCapacity() const { return decoder_.textCapacity(); }
    int maxDecoderPositions() const { return decoder_.maxDecoderPositions(); }
    const MagpieBatchConfig& config() const { return config_; }
    ggml_backend_t localTransformerBackend() const { return lt_->backend(); }
    bool usesCudaSampling() const {
        return config_.sampling_backend != MAGPIETTS_BACKEND_CPU &&
               magpietts_backend_is_cuda(localTransformerBackend());
    }

    bool prefill(int slot, const MagpieBatchRowInput& row, MagpieBatchRowOutput& out) override;
    // Asynchronous prefill (MagpieBatchConfig::async_prefill, CUDA): the baked-context prefill
    // and the slot seeding run on a worker thread with their own CUDA stream while decode steps
    // go on; collectPrefills then samples each prefilled slot's first frame on the scheduler
    // thread.
    bool prefillsAsync() const override { return async_ != nullptr; }
    // Batched prefill (MagpieBatchConfig::batched_prefill): rows admitted together prefill in one
    // pass, so every row owns its inputs (the requests' deferred encoder tokens).
    bool batchesPrefill() const override { return batched_prefill_; }
    // Whether requests may defer their text encoder to the prefill (it then runs in the batch).
    bool defersEncoder() const { return batched_prefill_; }
    void prefillBatch(
        const std::vector<int>& slots, const std::vector<const MagpieBatchRowInput*>& rows,
        std::vector<MagpieBatchRowOutput>& out, std::vector<char>& ok) override;
    void collectPrefills(
        std::vector<int>& slots, std::vector<MagpieBatchRowOutput>& out, std::vector<char>& ok,
        bool wait) override;
    bool decode(
        const std::vector<int>& slots, const std::vector<const MagpieBatchRowInput*>& rows,
        std::vector<MagpieBatchRowOutput>& out) override;
    void release(int slot) override;

    // Whether decode steps run the fused CUDA kernels (Q8_0 model on sm_80+).
    bool fused() const { return fused_ != nullptr; }
    // -DBF_TIMING builds of the fused kernels: print and reset their per-phase timing.
    void kernelTimingReport() const;

   private:
    struct Fused;
    struct AsyncPrefill;
    bool initFused(std::string* reason);
    bool initAsyncPrefill(std::string* reason);
    // Baked-context prefill of `row` into `slot` (cache and cross memory seeded); its first-frame
    // hidden states are left in hidden_cond_ / hidden_uncond_.
    bool prefillSlot(int slot, const MagpieBatchRowInput& row, MagpieBatchRowOutput& out);
    // The first frame of a prefilled request from its hidden states (cond, uncond: [n_embd]).
    bool firstFrame(
        const MagpieBatchRowInput& row, ggml_tensor* cond, ggml_tensor* uncond,
        MagpieBatchRowOutput& out);
    bool canSampleFused(int top_k) const;
    // Asynchronous prefill: one batched pass on the worker thread (false: row by row).
    bool asyncBatchedPass(
        AsyncPrefill& a, const std::vector<int>& slots,
        const std::vector<const MagpieBatchRowInput*>& rows,
        std::vector<MagpieBatchRowOutput>& outs, std::vector<char>& oks);
    // One batched pass for rows that deferred their encoder; false leaves them to prefillSlot.
    bool prefillRowsBatched(
        const std::vector<int>& slots, const std::vector<const MagpieBatchRowInput*>& rows,
        std::vector<MagpieBatchRowOutput>& out, std::vector<char>& ok);
    bool decodeGraphs(
        const std::vector<int>& slots, const std::vector<const MagpieBatchRowInput*>& rows,
        std::vector<MagpieBatchRowOutput>& out);
    bool decodeFused(
        const std::vector<int>& slots, const std::vector<const MagpieBatchRowInput*>& rows,
        std::vector<MagpieBatchRowOutput>& out);
    // Local-transformer frame for `rows` rows. With prefill_cond (and prefill_uncond under CFG),
    // one row whose round-0 input is those hidden states (device, [n_embd]) instead of the
    // decoder step's.
    bool sampleFused(
        int rows, const std::vector<const MagpieBatchRowInput*>& in,
        std::vector<MagpieBatchRowOutput>& out, const void* prefill_cond = nullptr,
        const void* prefill_uncond = nullptr);

    const magpietts_model& model_;
    MagpieBatchConfig config_;
    MagpieBatchDecoder decoder_;
    magpietts_model lt_mirror_;
    std::unique_ptr<MagpieBatchLocalTransformer> lt_;
    std::unique_ptr<MagpieDecoder> prefill_decoder_;
    // prefill scratch, reused by every prefill (the scheduler, or the async prefill worker, runs
    // them one at a time)
    DecoderKvCache cond_kv_;
    DecoderKvCache uncond_kv_;
    DecoderCrossKvCache cross_;
    magpietts_backend_tensor hidden_cond_;
    magpietts_backend_tensor hidden_uncond_;
    MagpiePinnedHostScratch staging_;
    ggml_gallocr_t prefill_allocr_ = nullptr;  // kept across prefills
    ggml_gallocr_t cross_allocr_ = nullptr;
    std::unique_ptr<Fused> fused_;
    std::unique_ptr<AsyncPrefill> async_;
    bool batched_prefill_ = false;
    // Serial prefill on its own highest-priority CUDA stream (ahead of the codec lanes'
    // queued chunks): the prefill decoder, encoder and slot seeding run on a view of the model.
    ggml_backend_t prefill_backend_ = nullptr;
    std::unique_ptr<magpietts_model> prefill_model_;
    // encoder for rows that deferred it but prefill one at a time (fallback)
    std::unique_ptr<MagpieEncoder> prefill_encoder_;
    magpietts_backend_tensor prefill_text_;
    MagpieBatchedPrefillOutput batched_out_;
};

}  // namespace nemo_speech::tts
