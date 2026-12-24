// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

#include "model.h"

namespace nemo_speech::tts {

class DecoderKvCache {
   public:
    DecoderKvCache() = default;
    ~DecoderKvCache();

    DecoderKvCache(const DecoderKvCache&) = delete;
    DecoderKvCache& operator=(const DecoderKvCache&) = delete;
    DecoderKvCache(DecoderKvCache&& other) noexcept;
    DecoderKvCache& operator=(DecoderKvCache&& other) noexcept;

    void reset();
    void clear();
    bool init(const magpietts_model& model);
    bool init(
        ggml_backend_t backend, int n_layers, int context_length, int embedding_dim,
        const char* label);
    bool initialized() const { return ctx != nullptr; }

    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor* memory_k = nullptr;
    ggml_tensor* memory_v = nullptr;
    int n_ctx = 0;
    int n_layers = 0;
    int n_embd = 0;
    int n_tokens = 0;
};

class DecoderCrossKvCache {
   public:
    DecoderCrossKvCache() = default;
    ~DecoderCrossKvCache();

    DecoderCrossKvCache(const DecoderCrossKvCache&) = delete;
    DecoderCrossKvCache& operator=(const DecoderCrossKvCache&) = delete;
    DecoderCrossKvCache(DecoderCrossKvCache&& other) noexcept;
    DecoderCrossKvCache& operator=(DecoderCrossKvCache&& other) noexcept;

    void reset();
    void clear();
    bool init(const magpietts_model& model, int text_len);
    bool initialized() const { return ctx != nullptr; }
    bool validFor(const magpietts_model& model, int text_len) const;

    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor* memory_k = nullptr;
    ggml_tensor* memory_v = nullptr;
    int text_len = 0;
    int capacity = 0;  // allocated text rows per layer (>= text_len); the layer stride
    int n_layers = 0;
    int n_cross_dim = 0;
    bool valid = false;
};

// Unconditional-lane prefill of the baked context (zero context embedding + BOS frame, no text):
// identical for every text chunk of a decoder, so it is computed once and copied afterwards.
struct magpietts_uncond_prefill_cache {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor* k = nullptr;       // [n_layers * n_tokens * n_embd] f32
    ggml_tensor* v = nullptr;       // [n_layers * n_tokens * n_embd] f32
    ggml_tensor* hidden = nullptr;  // [n_embd] hidden state of the last prefilled row
    int n_tokens = 0;
    int n_layers = 0;
    int n_embd = 0;
    std::vector<int32_t> codes;  // stacked audio codes the prefill was built from
    std::atomic<bool> ready{false};
    std::mutex fill_mutex;  // the main thread and the chunk-prefetch thread may both try to fill

    magpietts_uncond_prefill_cache() = default;
    ~magpietts_uncond_prefill_cache();
    magpietts_uncond_prefill_cache(const magpietts_uncond_prefill_cache&) = delete;
    magpietts_uncond_prefill_cache& operator=(const magpietts_uncond_prefill_cache&) = delete;
    void reset();
};

struct decoder_result {
    bool logits_required = true;
    std::vector<float> logits_last;
    std::vector<float> hidden_last;
    std::vector<float> cross_attn_last;
};

struct magpietts_cuda_sample_request {
#if defined(MAGPIETTS_CUDA_SAMPLING)
    magpietts_cuda_sampler* sampler = nullptr;
#else
    void* sampler = nullptr;
#endif
    bool use_cfg = false;
    float cfg_scale = 1.0f;
    float temperature = 0.0f;
    int top_k = 1;
    bool forbid_audio_eos = false;
    uint64_t seed = 0;
    int frame_index = 0;
    std::vector<int32_t> codes;
    std::vector<int32_t> argmax_codes;
};

// One request of a batched prefill (prefillBatched).
struct MagpieBatchedPrefillRow {
    const std::vector<int32_t>* tokens = nullptr;  // text tokens (the encoder runs in the batch)
    int speaker = 0;
    const std::vector<float>* prior = nullptr;  // attention prior over the text, or nullptr
    std::vector<float>* alignment = nullptr;    // when set: the mean cross-attention of the step
};

// Results of a batched prefill: per request a view of its conditional self-attention and cross
// K/V (valid until the next batched prefill), and the conditional hidden states [n_embd, rows].
struct MagpieBatchedPrefillOutput {
    std::vector<DecoderKvCache> cond_kv;
    std::vector<DecoderCrossKvCache> cross;
    ggml_tensor* hidden = nullptr;
};

class MagpieDecoder {
   public:
    explicit MagpieDecoder(const magpietts_model& model);
    ~MagpieDecoder();

    MagpieDecoder(const MagpieDecoder&) = delete;
    MagpieDecoder& operator=(const MagpieDecoder&) = delete;

    bool eval(
        const std::vector<float>& text_cond, int text_len,
        const std::vector<std::vector<int32_t>>& audio_codes, int speaker, bool conditional,
        int threads, decoder_result& result, magpietts_cuda_sample_request* cuda_sample = nullptr,
        const magpietts_backend_tensor* text_cond_device = nullptr,
        magpietts_backend_tensor* hidden_out = nullptr,
        const magpietts_decoder_attention* attention = nullptr) const;
    bool evalPair(
        const std::vector<float>& text_cond, int text_len,
        const std::vector<std::vector<int32_t>>& audio_codes, int speaker, int threads,
        decoder_result& cond_result, decoder_result& uncond_result,
        magpietts_cuda_sample_request* cuda_sample = nullptr,
        const magpietts_backend_tensor* text_cond_device = nullptr,
        magpietts_backend_tensor* cond_hidden_out = nullptr,
        magpietts_backend_tensor* uncond_hidden_out = nullptr,
        const magpietts_decoder_attention* attention = nullptr) const;
    bool evalCached(
        const std::vector<float>& text_cond, int text_len,
        const std::vector<std::vector<int32_t>>& audio_codes, int speaker, bool conditional,
        int threads, DecoderKvCache& kv_state, decoder_result& result,
        magpietts_cuda_sample_request* cuda_sample = nullptr,
        const magpietts_backend_tensor* text_cond_device = nullptr,
        magpietts_backend_tensor* hidden_out = nullptr, DecoderCrossKvCache* cross_kv = nullptr,
        const magpietts_decoder_attention* attention = nullptr) const;
    bool evalCachedPair(
        const std::vector<float>& text_cond, int text_len,
        const std::vector<std::vector<int32_t>>& audio_codes, int speaker, int threads,
        DecoderKvCache& cond_kv, DecoderKvCache& uncond_kv, decoder_result& cond_result,
        decoder_result& uncond_result, int stacked_position_budget,
        magpietts_cuda_sample_request* cuda_sample = nullptr,
        const magpietts_backend_tensor* text_cond_device = nullptr,
        magpietts_backend_tensor* cond_hidden_out = nullptr,
        magpietts_backend_tensor* uncond_hidden_out = nullptr,
        DecoderCrossKvCache* cond_cross_kv = nullptr,
        const magpietts_decoder_attention* attention = nullptr) const;

    // Longform chunk prefetch. prefillPair runs the eager baked-context prefill of a future text
    // chunk (audio = BOS only) into caller-owned caches on `backend` (a side stream) without
    // touching the persistent runtime; it may run on another thread while this decoder keeps
    // generating. adoptPrefill then makes a prefetched prefill the current chunk's state: the
    // persistent runtime is seeded straight from the prefetched caches (or the rows are copied
    // into the live caches) and the live cross cache takes the prefetched K/V.
    bool prefillPair(
        const std::vector<float>& text_cond, int text_len,
        const std::vector<std::vector<int32_t>>& audio_codes, int speaker, int threads,
        DecoderKvCache& cond_kv, DecoderKvCache& uncond_kv,
        const magpietts_backend_tensor* text_cond_device, magpietts_backend_tensor* cond_hidden_out,
        magpietts_backend_tensor* uncond_hidden_out, DecoderCrossKvCache* cond_cross_kv,
        const magpietts_decoder_attention* attention, MagpiePinnedHostScratch& staging,
        ggml_backend_t backend, ggml_gallocr_t* keep_allocr,
        ggml_gallocr_t* cross_allocr = nullptr) const;
    // Bucketed baked-context prefill (CFG pair, BOS audio, device text): the text is padded to
    // a fixed bucket length and masked in the cross-attention, and the cross K/V build and the
    // prefill run as graphs prebuilt per bucket, so the CUDA backend replays their captured CUDA
    // graphs. Returns 1 on success, 0 on failure and -1 when not applicable (the caller then
    // runs prefillPair): alignment collection, the unconditional cache not yet filled, or no
    // device text.
    int prefillPairBucketed(
        int text_len, const std::vector<std::vector<int32_t>>& audio_codes, int speaker,
        int threads, DecoderKvCache& cond_kv, DecoderKvCache& uncond_kv,
        const magpietts_backend_tensor* text_cond_device, magpietts_backend_tensor* cond_hidden_out,
        magpietts_backend_tensor* uncond_hidden_out, DecoderCrossKvCache* cond_cross_kv,
        const magpietts_decoder_attention* attention, ggml_backend_t backend) const;
    // True batched prefill: the text encoder, the cross K/V build and the baked-context prefill of
    // several requests in one graph (batch dimension; every request attends only to its own text
    // and context). Texts are padded to a common bucket length and masked; the request count is
    // padded to a power of two so the prebuilt graphs are replayed. The unconditional lane comes
    // from the decoder's cache into uncond_kv / uncond_hidden_out. Returns 1, 0 on failure, -1
    // when not applicable (the unconditional cache is not filled yet).
    int prefillBatched(
        const std::vector<MagpieBatchedPrefillRow>& rows,
        const std::vector<std::vector<int32_t>>& audio_codes, int threads,
        DecoderKvCache& uncond_kv, magpietts_backend_tensor* uncond_hidden_out,
        MagpieBatchedPrefillOutput& out) const;
    // Finish a deferred alignment readback (see magpietts_decoder_attention::defer_alignment);
    // a no-op when nothing is pending.
    bool completeAlignment(const magpietts_decoder_attention* attention) const;
    // Whether decoder steps run a fused CUDA kernel that leaves no room on the GPU for other
    // kernels (such as the codec) while it runs.
    bool fusedStepExclusive() const;
    bool adoptPrefill(
        const DecoderKvCache& prefetched_cond_kv, const DecoderKvCache& prefetched_uncond_kv,
        const DecoderCrossKvCache& prefetched_cross_kv, DecoderKvCache& cond_kv,
        DecoderKvCache& uncond_kv, DecoderCrossKvCache& cond_cross_kv, int text_len,
        int stacked_position_budget) const;

   private:
    class PersistentDecoderRuntime;
    struct BucketedGraph;

    const magpietts_model& model_;
    mutable MagpiePinnedHostScratch output_staging_;
    mutable magpietts_uncond_prefill_cache uncond_prefill_cache_;
    mutable std::unique_ptr<PersistentDecoderRuntime> persistent_runtime_;
    mutable bool persistent_owns_kv_ = false;  // KV contents live in the persistent arena
    // prefillPairBucketed: graphs per (backend, kind, bucket), and the padded text they read
    mutable std::mutex bucketed_mutex_;
    mutable std::map<std::tuple<ggml_backend_t, int, int>, std::shared_ptr<BucketedGraph>>
        bucketed_graphs_;
    mutable magpietts_backend_tensor bucketed_text_;
    // prefillBatched: graphs per (padded rows, text bucket) and the K/V arenas they write
    struct BatchedGraph;
    mutable std::map<std::pair<int, int>, std::shared_ptr<BatchedGraph>> batched_graphs_;
    mutable magpietts_backend_tensor batched_k_, batched_v_, batched_cross_k_, batched_cross_v_;
};

class MagpieCodebookSampler {
   public:
    static bool runCuda(
        ggml_backend_t backend, const magpietts_hparams& h, magpietts_cuda_sample_request* request,
        const ggml_tensor* logits_cond, const ggml_tensor* logits_uncond, size_t logits_off_floats,
        int codebooks, int codebook_offset);
    static int sampleFromLogits(
        std::vector<float> logits, const magpietts_hparams& h, float temperature, int top_k,
        std::mt19937& rng, bool forbid_audio_eos);
    static int argmaxFromLogits(
        std::vector<float> logits, const magpietts_hparams& h, bool forbid_audio_eos);
    static std::vector<int32_t> sampleParallel(
        const std::vector<float>& cond_logits, const std::vector<float>& uncond_logits,
        const magpietts_hparams& h, bool use_cfg, float cfg_scale, float temperature, int top_k,
        bool forbid_audio_eos, std::mt19937& rng, std::vector<int32_t>* argmax_codes);
    static bool hasEos(const std::vector<int32_t>& a, const std::vector<int32_t>& b, int eos_id);
};

}  // namespace nemo_speech::tts
