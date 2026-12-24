// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "batch_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "batching/async_worker.h"
#include "ggml-alloc.h"
#include "lt.h"
#include "nvtx_utils.h"
#if defined(MAGPIETTS_CUDA_SAMPLING)
#include <cuda_runtime.h>

#include "ggml-cuda.h"
#include "magpietts_batch_fused.h"

namespace nemo_speech::tts::nanocodec {
// tts/nanocodec/model.h (not included: its name collides with magpietts/model.h)
bool codec_fence_enabled();
void codec_fence_wait(void* cuda_stream);
}  // namespace nemo_speech::tts::nanocodec
#endif

namespace nemo_speech::tts::nanocodec {
// tts/nanocodec/model.h: the codec hold (see codec_hold_scope there)
void codec_hold_begin();
void codec_hold_end();
struct codec_hold_scope {
    codec_hold_scope() { codec_hold_begin(); }
    ~codec_hold_scope() { codec_hold_end(); }
    codec_hold_scope(const codec_hold_scope&) = delete;
    codec_hold_scope& operator=(const codec_hold_scope&) = delete;
};
}  // namespace nemo_speech::tts::nanocodec

namespace nemo_speech::tts {

namespace {

bool
layer_selected(const std::vector<int32_t>& layers, int layer) {
    return layers.empty() ||
           std::find(layers.begin(), layers.end(), static_cast<int32_t>(layer)) != layers.end();
}

MagpieBatchSampling
sampling_for(const MagpieBatchRowInput& row) {
    return {row.temperature, row.cfg_scale, row.top_k,      row.forbid_eos,
            row.rng,         row.seed,      row.frame_index};
}

}  // namespace

#if defined(MAGPIETTS_CUDA_SAMPLING)
// Fused CUDA step: the batched persistent decoder and local-transformer kernels, with the step's
// per-row inputs uploaded in one copy and the codes read back in one.
struct MagpieBatchModelBackend::Fused {
    magpietts_batch_decoder_fused* decoder = nullptr;
    magpietts_batch_lt_fused* lt = nullptr;
    cudaStream_t stream = nullptr;
    int max_rows = 0, max_lanes = 0, n_cb = 0, text_capacity = 0, E = 0;
    // device / pinned host mirrors of the step inputs, one block
    char* d_in = nullptr;
    char* h_in = nullptr;
    size_t in_bytes = 0;
    size_t off_tokens = 0, off_positions = 0, off_arena_lane = 0, off_ring = 0, off_valid = 0,
           off_cross_slot = 0, off_text_len = 0, off_prior = 0, off_mask = 0, off_configs = 0;
    // device / pinned host outputs: codes, argmax, then alignment
    char* d_out = nullptr;
    char* h_out = nullptr;
    size_t out_bytes = 0, off_argmax = 0, off_align = 0;
    float* hidden = nullptr;  // [lanes][E]

    ~Fused() {
        if (decoder)
            magpietts_batch_decoder_fused_free(decoder);
        if (lt)
            magpietts_batch_lt_fused_free(lt);
        cudaFree(d_in);
        cudaFreeHost(h_in);
        cudaFree(d_out);
        cudaFreeHost(h_out);
        cudaFree(hidden);
    }
    template <class T>
    T* in(size_t off) {
        return reinterpret_cast<T*>(h_in + off);
    }
    template <class T>
    T* dev(size_t off) const {
        return reinterpret_cast<T*>(d_in + off);
    }
};
#else
struct MagpieBatchModelBackend::Fused {};
#endif

// Asynchronous prefill: a second backend (its own CUDA stream) on the model's device, a view of
// the model that runs there, per-slot first-frame hidden states, and the worker thread.
struct MagpieBatchModelBackend::AsyncPrefill {
    struct Job {
        std::vector<int> slots;
        std::vector<const MagpieBatchRowInput*> rows;
    };
    struct Result {
        int slot = -1;
        const MagpieBatchRowInput* row = nullptr;
        bool ok = false;
        MagpieBatchRowOutput out;  // the prefill's alignment; codes come from firstFrame
    };
    ggml_backend_t backend = nullptr;
    std::unique_ptr<magpietts_model> model;  // view of the backend's model on `backend`
    magpietts_backend_tensor slot_hidden;    // [n_embd, 2 * slots]: cond, uncond per slot
    ggml_context* view_ctx = nullptr;        // views of slot_hidden, two per slot
    std::vector<ggml_tensor*> cond_views, uncond_views;
#if defined(MAGPIETTS_CUDA_SAMPLING)
    // Recorded on the decoder's stream at each submission (after the requests' text encoder
    // work); the prefill stream waits for it before reading their text.
    cudaEvent_t inputs_ready = nullptr;
#endif
    std::unique_ptr<batching::AsyncWorker<Job, Result>> worker;  // last: stops first

    ~AsyncPrefill() {
        worker.reset();
#if defined(MAGPIETTS_CUDA_SAMPLING)
        if (inputs_ready)
            cudaEventDestroy(inputs_ready);
#endif
        if (view_ctx)
            ggml_free(view_ctx);
        model.reset();
        if (backend)
            ggml_backend_free(backend);
    }
};

MagpieBatchModelBackend::MagpieBatchModelBackend(
    const magpietts_model& model, const MagpieBatchConfig& config)
    : model_(model), config_(config), decoder_(model, config),
      prefill_decoder_(std::make_unique<MagpieDecoder>(model)) {}

MagpieBatchModelBackend::~MagpieBatchModelBackend() {
    if (async_) {
        async_->worker.reset();  // no prefill runs past this point
    }
    if (prefill_allocr_)
        ggml_gallocr_free(prefill_allocr_);
    if (cross_allocr_)
        ggml_gallocr_free(cross_allocr_);
    prefill_decoder_.reset();  // before the model view it may run on
    prefill_encoder_.reset();
    async_.reset();
    prefill_model_.reset();
    if (prefill_backend_)
        ggml_backend_free(prefill_backend_);
}

bool
MagpieBatchModelBackend::init(std::string* error) {
    auto fail = [&](const char* message) {
        if (error)
            *error = message;
        return false;
    };
    const bool cuda_model = magpietts_backend_is_cuda(model_.backend);
    if (config_.lt_backend == MAGPIETTS_BACKEND_CUDA && !cuda_model) {
        return fail("--tts.lt-backend=cuda requires a CUDA Magpie model backend");
    }
    const bool cuda_lt = cuda_model && config_.lt_backend != MAGPIETTS_BACKEND_CPU;

    const magpietts_model* lt_model = &model_;
    if (config_.lt_fp32) {
        if (!magpietts_model_init_local_transformer_fp32(model_, lt_mirror_, cuda_lt)) {
            return fail("failed to initialize the batched FP32 local transformer");
        }
        lt_model = &lt_mirror_;
    } else if (
        config_.lt_backend == MAGPIETTS_BACKEND_CPU && !ggml_backend_is_cpu(model_.backend)) {
        if (!magpietts_model_init_local_transformer_cpu(model_, lt_mirror_)) {
            return fail("failed to initialize the batched CPU local transformer");
        }
        lt_model = &lt_mirror_;
    }
    if (config_.sampling_backend == MAGPIETTS_BACKEND_CUDA &&
        !magpietts_backend_is_cuda(lt_model->backend) && !ggml_backend_is_cpu(lt_model->backend)) {
        return fail("--tts.sampling-backend=cuda requires a CUDA or CPU local transformer");
    }
    lt_ =
        std::make_unique<MagpieBatchLocalTransformer>(*lt_model, config_.use_cfg, config_.threads);
    const bool cuda_sampling = usesCudaSampling();
    if (!decoder_.init(error) || !lt_->init(cuda_sampling, error)) {
        return false;
    }
    const int E = model_.hparams.n_embd;
    if (!hidden_cond_.alloc2d(model_, GGML_TYPE_F32, E, 1, "magpietts_batch_prefill_hidden_cond") ||
        !hidden_uncond_.alloc2d(
            model_, GGML_TYPE_F32, E, 1, "magpietts_batch_prefill_hidden_uncond")) {
        if (error)
            *error = "prefill hidden-state allocation failed";
        return false;
    }
    if (config_.use_fused_kernels && cuda_sampling && lt_model == &model_) {
        std::string reason;
        if (initFused(&reason)) {
#if defined(MAGPIETTS_CUDA_SAMPLING)
            fprintf(
                stderr,
                "MagpieTTS batch: fused CUDA decoder + local-transformer kernels (%d slots, up to "
                "%d per launch)\n",
                config_.max_slots, fused_->max_rows);
#endif
        } else {
            fprintf(stderr, "MagpieTTS batch: using the ggml graphs (%s)\n", reason.c_str());
        }
    }
    if (config_.kv_f16 && !fused_) {
        // the ggml graphs read F32 arenas: the engine retries with F32 (batch_engine.cpp)
        if (error)
            *error = "kv_f16 needs the fused CUDA kernels";
        return false;
    }
    if (config_.kv_f16) {
        fprintf(stderr, "MagpieTTS batch: F16 self-attention K/V arenas\n");
    }
    if (!fused_) {
        fprintf(
            stderr, "MagpieTTS batch: ggml local transformer on %s (%s), %s sampling\n",
            ggml_backend_name(lt_->backend()), config_.lt_fp32 ? "FP32" : "native",
            cuda_sampling ? "CUDA" : "CPU");
    }
    if (config_.async_prefill && cuda_model) {
        std::string reason;
        if (initAsyncPrefill(&reason)) {
            fprintf(stderr, "MagpieTTS batch: asynchronous prefill on its own CUDA stream\n");
        } else {
            async_.reset();
            fprintf(stderr, "MagpieTTS batch: synchronous prefill (%s)\n", reason.c_str());
        }
    }
#if defined(MAGPIETTS_CUDA_SAMPLING)
    static const bool prefill_priority = [] {
        // off by default: a top-priority prefill stream measured no change on GB10 (priority
        // only orders pending blocks; the codec's running blocks still hold the SMs)
        const char* v = std::getenv("NEMO_SPEECH_TTS_PREFILL_PRIORITY");
        return v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0;
    }();
    if (prefill_priority && !async_ && cuda_model) {
        ggml_backend_dev_t dev = ggml_backend_get_device(model_.backend);
        prefill_backend_ = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
        if (prefill_backend_ && magpietts_backend_is_cuda(prefill_backend_)) {
            int least = 0, greatest = 0;
            (void)cudaDeviceGetStreamPriorityRange(&least, &greatest);
            ggml_backend_cuda_set_stream_priority(prefill_backend_, greatest);
            prefill_model_ = magpietts_model::view(model_, prefill_backend_);
            prefill_decoder_ = std::make_unique<MagpieDecoder>(*prefill_model_);
            decoder_.setCopyBackend(prefill_backend_);
            fprintf(
                stderr, "MagpieTTS batch: prefill on its own CUDA stream (priority %d)\n",
                greatest);
        } else if (prefill_backend_) {
            ggml_backend_free(prefill_backend_);
            prefill_backend_ = nullptr;
        }
    }
#endif
    batched_prefill_ = config_.batched_prefill && cuda_model && config_.use_cfg &&
                       model_.hparams.dec_kernel == 1 && model_.decoder.has_cross;
    if (batched_prefill_) {
        fprintf(
            stderr,
            "MagpieTTS batch: batched prefill (%d requests per pass, %d when %d or more wait)\n",
            config_.max_prefills_per_iter,
            std::max(config_.max_prefills_per_iter, config_.burst_prefills_per_iter),
            config_.burst_prefills_per_iter);
    }
    if (config_.use_cfg && (config_.prefill_buckets || config_.batched_prefill)) {
        // The bucketed and batched prefills reuse the unconditional half, which only the regular
        // prefill computes. Fill it here with a throwaway one-token text, so the first request
        // does not pay for it: otherwise prefillSlot runs that request twice, regular then
        // bucketed, to keep every request on the same path.
        const magpietts_hparams& h = model_.hparams;
        const std::vector<float> text(static_cast<size_t>(h.n_embd), 0.0f);
        std::vector<std::vector<int32_t>> bos(static_cast<size_t>(h.audio_codebooks));
        for (auto& codes : bos)
            codes.assign(static_cast<size_t>(h.frame_stacking_factor), h.audio_bos_id);
        cross_.clear();
        if (!prefill_decoder_->prefillPair(
                text, 1, bos, 0, config_.threads, cond_kv_, uncond_kv_, nullptr, &hidden_cond_,
                &hidden_uncond_, &cross_, nullptr, staging_, nullptr, &prefill_allocr_,
                &cross_allocr_)) {
            fprintf(stderr, "MagpieTTS batch: prefill warm-up failed (first request unbucketed)\n");
        }
        cross_.clear();
        cond_kv_.clear();
        uncond_kv_.clear();
    }
    return true;
}

bool
MagpieBatchModelBackend::initAsyncPrefill(std::string* reason) {
    auto a = std::make_unique<AsyncPrefill>();
    ggml_backend_dev_t dev = ggml_backend_get_device(model_.backend);
    a->backend = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
    if (!a->backend || !magpietts_backend_is_cuda(a->backend)) {
        *reason = "no second CUDA backend";
        return false;
    }
#if defined(MAGPIETTS_CUDA_SAMPLING)
    // Above the decoder (0), below the codec lanes (-2): queued prefill kernels run as soon as
    // the GPU frees up, ahead of the next decode step's.
    ggml_backend_cuda_set_stream_priority(a->backend, -1);
    if (cudaEventCreateWithFlags(&a->inputs_ready, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        *reason = "event creation failed";
        return false;
    }
#endif
    a->model = magpietts_model::view(model_, a->backend);
    const int E = model_.hparams.n_embd;
    const int slots = decoder_.dummySlot();
    if (!a->slot_hidden.alloc2d(
            model_, GGML_TYPE_F32, E, 2 * slots, "magpietts_batch_prefill_slot_hidden")) {
        *reason = "slot hidden-state allocation failed";
        return false;
    }
    ggml_init_params params = {ggml_tensor_overhead() * (size_t)(2 * slots + 1), nullptr, true};
    a->view_ctx = ggml_init(params);
    ggml_tensor* t = a->slot_hidden.tensor;
    for (int s = 0; s < slots; ++s) {
        for (int lane = 0; lane < 2; ++lane) {
            ggml_tensor* v = ggml_view_1d(a->view_ctx, t, E, (size_t)(2 * s + lane) * t->nb[1]);
            ggml_backend_view_init(v);
            (lane == 0 ? a->cond_views : a->uncond_views).push_back(v);
        }
    }
    // the prefill decoder and the slot seeding move to the new stream
    prefill_decoder_ = std::make_unique<MagpieDecoder>(*a->model);
    decoder_.setCopyBackend(a->backend);
    AsyncPrefill* raw = a.get();
    a->worker = std::make_unique<batching::AsyncWorker<AsyncPrefill::Job, AsyncPrefill::Result>>(
        [this, raw](AsyncPrefill::Job& job) {
            std::vector<AsyncPrefill::Result> results(job.slots.size());
#if defined(MAGPIETTS_CUDA_SAMPLING)
            // the rows' encoded text was written on the decoder's stream
            (void)cudaStreamWaitEvent(
                static_cast<cudaStream_t>(ggml_backend_cuda_get_stream(raw->backend)),
                raw->inputs_ready, 0);
#endif
            {
                std::vector<MagpieBatchRowOutput> outs(job.slots.size());
                std::vector<char> oks;
                if (batched_prefill_ && asyncBatchedPass(*raw, job.slots, job.rows, outs, oks)) {
                    for (size_t i = 0; i < job.slots.size(); ++i) {
                        results[i].slot = job.slots[i];
                        results[i].row = job.rows[i];
                        results[i].ok = oks[i] != 0;
                        results[i].out = std::move(outs[i]);
                    }
                    return results;
                }
            }
            for (size_t i = 0; i < job.slots.size(); ++i) {
                AsyncPrefill::Result& r = results[i];
                r.slot = job.slots[i];
                r.row = job.rows[i];
                r.ok = prefillSlot(r.slot, *r.row, r.out);
                if (r.ok) {
                    ggml_backend_tensor_copy_async(
                        raw->backend, raw->backend, hidden_cond_.tensor,
                        raw->cond_views[static_cast<size_t>(r.slot)]);
                    if (config_.use_cfg) {
                        ggml_backend_tensor_copy_async(
                            raw->backend, raw->backend, hidden_uncond_.tensor,
                            raw->uncond_views[static_cast<size_t>(r.slot)]);
                    }
                }
                // Finish the row before the next one reuses the prefill scratch: its last
                // copies (the alignment read back among them) read host staging that the next
                // prefill overwrites. On the scheduler thread the first-frame sampling used to
                // end each prefill with this wait; here it only holds the worker.
                ggml_backend_synchronize(raw->backend);
            }
            // the slots' caches, cross memory and hidden states are complete before the
            // scheduler takes these results
            ggml_backend_synchronize(raw->backend);
            return results;
        });
    async_ = std::move(a);
    return true;
}

void
MagpieBatchModelBackend::prefillBatch(
    const std::vector<int>& slots, const std::vector<const MagpieBatchRowInput*>& rows,
    std::vector<MagpieBatchRowOutput>& out, std::vector<char>& ok) {
    out.assign(rows.size(), MagpieBatchRowOutput{});
    ok.assign(rows.size(), 0);
    if (!async_ && batched_prefill_ && prefillRowsBatched(slots, rows, out, ok)) {
        return;
    }
    if (!async_) {
        for (size_t i = 0; i < rows.size(); ++i) {
            ok[i] = prefill(slots[i], *rows[i], out[i]) ? 1 : 0;
        }
        return;
    }
#if defined(MAGPIETTS_CUDA_SAMPLING)
    if (cudaEventRecord(
            async_->inputs_ready, static_cast<cudaStream_t>(ggml_backend_cuda_get_stream(
                                      model_.backend))) != cudaSuccess) {
        (void)cudaGetLastError();
        return;  // ok stays 0: nothing started
    }
#endif
    async_->worker->submit(AsyncPrefill::Job{slots, rows});
    ok.assign(rows.size(), 1);  // started
}

void
MagpieBatchModelBackend::collectPrefills(
    std::vector<int>& slots, std::vector<MagpieBatchRowOutput>& out, std::vector<char>& ok,
    bool wait) {
    slots.clear();
    out.clear();
    ok.clear();
    if (!async_) {
        return;
    }
    std::vector<AsyncPrefill::Result> done = async_->worker->collect(wait);
    for (AsyncPrefill::Result& r : done) {
        bool good = r.ok;
        if (good) {
            const size_t s = static_cast<size_t>(r.slot);
            good = firstFrame(
                *r.row, async_->cond_views[s], config_.use_cfg ? async_->uncond_views[s] : nullptr,
                r.out);
        }
        slots.push_back(r.slot);
        out.push_back(std::move(r.out));
        ok.push_back(good ? 1 : 0);
    }
}

bool
MagpieBatchModelBackend::initFused(std::string* reason) {
#if defined(MAGPIETTS_CUDA_SAMPLING)
    auto fail = [&](const std::string& why) {
        *reason = why;
        fused_.reset();
        return false;
    };
    const magpietts_hparams& h = model_.hparams;
    const magpietts_transformer& tr = model_.decoder;
    const int lanes_per = config_.use_cfg ? 2 : 1;
    // One launch decodes up to MAX_LANES lanes; a step with more rows runs several launches over
    // the same arenas (decodeFused), each row with the same arithmetic.
    int rows_per_launch = std::min(config_.max_slots, MAGPIETTS_BATCH_FUSED_MAX_LANES / lanes_per);
    if (const char* v = std::getenv("NEMO_SPEECH_TTS_FUSED_ROWS_PER_LAUNCH")) {
        rows_per_launch = std::max(1, std::min(rows_per_launch, std::atoi(v)));  // A/B and tests
    }
    if (rows_per_launch < 1) {
        return fail("too many lanes per request for the fused kernels");
    }
    if (tr.n_cross_head != 1) {
        return fail("the fused decoder needs one cross-attention head");
    }
    if (h.top_k > MAGPIETTS_BATCH_FUSED_MAX_TOPK) {
        return fail("top-k above the in-kernel sampler limit");
    }
    std::vector<magpietts_decoder_fused_layer_weights> layers(tr.layers.size());
    for (size_t i = 0; i < tr.layers.size(); ++i) {
        const magpietts_layer& L = tr.layers[i];
        magpietts_decoder_fused_layer_weights& d = layers[i];
        if (!L.self_qkv || !L.self_o || !L.norm_self || !L.norm_ff || L.ff_proj.size() != 1 ||
            L.ff_out.size() != 1 || !L.has_cross || !L.cross_q || !L.cross_o ||
            !L.norm_xattn_query) {
            return fail("unsupported decoder layout");
        }
        d.qkv = L.self_qkv->data;
        d.qkv_type = (int)L.self_qkv->type;
        d.o = L.self_o->data;
        d.o_type = (int)L.self_o->type;
        d.cross_q = L.cross_q->data;
        d.cross_q_type = (int)L.cross_q->type;
        d.cross_o = L.cross_o->data;
        d.cross_o_type = (int)L.cross_o->type;
        d.ff1 = L.ff_proj[0]->data;
        d.ff1_type = (int)L.ff_proj[0]->type;
        d.ff2 = L.ff_out[0]->data;
        d.ff2_type = (int)L.ff_out[0]->type;
        d.norm_self = (const float*)L.norm_self->data;
        d.norm_xq = (const float*)L.norm_xattn_query->data;
        d.norm_ff = (const float*)L.norm_ff->data;
        d.has_cross = true;
        d.collect_alignment = layer_selected(tr.estimate_alignment_from_layers, (int)i);
        d.apply_prior =
            tr.apply_attention_prior && layer_selected(tr.apply_prior_to_layers, (int)i);
    }
    std::vector<const void*> emb(static_cast<size_t>(h.stacked_audio_codebooks()));
    for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
        if (model_.audio_embeddings[c]->type != model_.audio_embeddings[0]->type)
            return fail("mixed audio embedding types");
        emb[c] = model_.audio_embeddings[c]->data;
    }
    magpietts_decoder_fused_weights w{};
    w.n_embd = tr.n_embd;
    w.n_head = tr.n_head;
    w.n_ff = h.n_ffn;
    w.cross_dim = tr.n_cross_head * tr.n_cross_dhead;
    w.n_layers = (int)tr.layers.size();
    w.n_codebooks = h.stacked_audio_codebooks();
    w.ln_eps = MAGPIETTS_LN_EPS;
    w.audio_emb = emb.data();
    w.emb_type = (int)model_.audio_embeddings[0]->type;
    w.pos_emb = tr.pos_emb->data;
    w.pos_type = (int)tr.pos_emb->type;
    w.norm_out = tr.norm_out ? (const float*)tr.norm_out->data : nullptr;
    w.layers = layers.data();
    std::vector<float*> arena(tr.layers.size());
    for (size_t i = 0; i < tr.layers.size(); ++i) arena[i] = decoder_.selfArena((int)i);
    magpietts_batch_decoder_fused_cache cache{};
    cache.cache_len = decoder_.cacheLen();
    cache.arena_lanes = decoder_.layout().arenaLanes();
    cache.kv_arena = arena.data();
    cache.text_capacity = decoder_.textCapacity();
    cache.arena_slots = decoder_.layout().arena_slots;
    cache.cross_k = decoder_.crossK();
    cache.cross_v = decoder_.crossV();
    cache.kv_half = config_.kv_f16 ? 1 : 0;
    auto f = std::make_unique<Fused>();
    char error[256] = {};
    f->decoder = magpietts_batch_decoder_fused_create(w, cache, error, sizeof(error));
    if (!f->decoder) {
        return fail(error);
    }

    // local transformer
    const magpietts_transformer& lt = model_.local;
    if (model_.lt_in_w || lt.kernel != 1 || lt.norm_out || lt.layers.empty() ||
        lt.n_embd != h.n_embd || !lt.pos_emb) {
        return fail("unsupported local-transformer layout");
    }
    const int rounds = h.stacked_audio_codebooks();
    std::vector<magpietts_lt_fused_layer_weights> lt_layers(lt.layers.size());
    for (size_t il = 0; il < lt.layers.size(); ++il) {
        const magpietts_layer& L = lt.layers[il];
        if (!L.self_qkv || !L.self_o || L.ff_proj.size() != 1 || L.ff_out.size() != 1 ||
            !L.norm_self || !L.norm_ff) {
            return fail("unsupported local-transformer layer");
        }
        lt_layers[il].qkv = L.self_qkv->data;
        lt_layers[il].qkv_type = (int)L.self_qkv->type;
        lt_layers[il].o = L.self_o->data;
        lt_layers[il].o_type = (int)L.self_o->type;
        lt_layers[il].ff1 = L.ff_proj[0]->data;
        lt_layers[il].ff1_type = (int)L.ff_proj[0]->type;
        lt_layers[il].ff2 = L.ff_out[0]->data;
        lt_layers[il].ff2_type = (int)L.ff_out[0]->type;
        lt_layers[il].norm_self = (const float*)L.norm_self->data;
        lt_layers[il].norm_ff = (const float*)L.norm_ff->data;
    }
    std::vector<const void*> lt_emb(rounds), out_w(rounds);
    std::vector<const float*> out_b(rounds);
    for (int r = 0; r < rounds; ++r) {
        lt_emb[r] = model_.audio_embeddings[r]->data;
        out_w[r] = model_.lt_out_w[r]->data;
        out_b[r] = r < (int)model_.lt_out_b.size() && model_.lt_out_b[r]
                       ? (const float*)model_.lt_out_b[r]->data
                       : nullptr;
    }
    magpietts_lt_fused_weights lw{};
    lw.n_embd = lt.n_embd;
    lw.n_head = lt.n_head;
    lw.n_ff = (int)lt.layers[0].ff_proj[0]->ne[1];
    lw.n_layers = (int)lt.layers.size();
    lw.vocab = h.audio_vocab_size;
    lw.n_rounds = rounds;
    lw.pos_rows = (int)lt.pos_emb->ne[1];
    lw.ln_eps = MAGPIETTS_LN_EPS;
    lw.layers = lt_layers.data();
    lw.pos_emb = lt.pos_emb->data;
    lw.pos_type = (int)lt.pos_emb->type;
    lw.audio_emb = lt_emb.data();
    lw.audio_emb_type = (int)model_.audio_embeddings[0]->type;
    lw.out_w = out_w.data();
    lw.out_type = (int)model_.lt_out_w[0]->type;
    lw.out_b = out_b.data();
    f->lt = magpietts_batch_lt_fused_create(lw, error, sizeof(error));
    if (!f->lt) {
        return fail(error);
    }

    f->stream = (cudaStream_t)ggml_backend_cuda_get_stream(model_.backend);
    f->max_rows = rows_per_launch;
    f->max_lanes = rows_per_launch * lanes_per;
    f->n_cb = rounds;
    f->text_capacity = decoder_.textCapacity();
    f->E = h.n_embd;
    const size_t R = (size_t)f->max_rows, L = (size_t)f->max_lanes, TC = (size_t)f->text_capacity;
    size_t off = 0;
    auto take = [&](size_t bytes) {
        const size_t at = off;
        off += (bytes + 255) & ~(size_t)255;
        return at;
    };
    f->off_tokens = take(R * rounds * sizeof(int32_t));
    f->off_positions = take(R * sizeof(int32_t));
    f->off_arena_lane = take(L * sizeof(int32_t));
    f->off_ring = take(L * sizeof(int32_t));
    f->off_valid = take(L * sizeof(int32_t));
    f->off_cross_slot = take(R * sizeof(int32_t));
    f->off_text_len = take(R * sizeof(int32_t));
    f->off_prior = take(R * TC * sizeof(float));
    f->off_mask = take(R * TC * sizeof(float));
    f->off_configs = take(R * magpietts_batch_fused_config_size());
    f->in_bytes = off;
    off = 0;
    take(R * rounds * sizeof(int32_t));
    f->off_argmax = take(R * rounds * sizeof(int32_t));
    f->off_align = take(R * TC * sizeof(float));
    f->out_bytes = off;
    if (cudaMalloc(&f->d_in, f->in_bytes) != cudaSuccess ||
        cudaMallocHost(&f->h_in, f->in_bytes) != cudaSuccess ||
        cudaMalloc(&f->d_out, f->out_bytes) != cudaSuccess ||
        cudaMallocHost(&f->h_out, f->out_bytes) != cudaSuccess ||
        cudaMalloc(&f->hidden, (L + 1) * h.n_embd * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        return fail("fused step buffer allocation failed");
    }
    fused_ = std::move(f);
    return true;
#else
    *reason = "CUDA sampling was not compiled in";
    return false;
#endif
}

bool
MagpieBatchModelBackend::prefill(
    int slot, const MagpieBatchRowInput& row, MagpieBatchRowOutput& out) {
    return prefillSlot(slot, row, out) &&
           firstFrame(row, hidden_cond_.tensor, hidden_uncond_.tensor, out);
}

bool
MagpieBatchModelBackend::prefillSlot(
    int slot, const MagpieBatchRowInput& row, MagpieBatchRowOutput& out) {
    const ggml_nvtx::range nvtx_range("magpietts_batch_backend_prefill");
    const nanocodec::codec_hold_scope codec_hold;
    const magpietts_hparams& h = model_.hparams;
    if (!row.text_cond_device && row.text_tokens && !row.text_tokens->empty()) {
        // the request deferred its text encoder to the prefill
        if (!prefill_encoder_)
            prefill_encoder_ = std::make_unique<MagpieEncoder>(
                async_ ? *async_->model : (prefill_model_ ? *prefill_model_ : model_));
        if (!prefill_encoder_->evalDevice(*row.text_tokens, config_.threads, prefill_text_)) {
            return false;
        }
        MagpieBatchRowInput encoded = row;
        encoded.text_cond_device = &prefill_text_;
        encoded.text_tokens = nullptr;
        return prefillSlot(slot, encoded, out);
    }
    if (row.text_len <= 0 || row.text_len > decoder_.textCapacity() ||
        (!row.text_cond_device && (!row.text_cond || row.text_cond->empty()))) {
        fprintf(stderr, "MagpieTTS batch: invalid prefill input (text_len %d)\n", row.text_len);
        return false;
    }
    static const std::vector<float> no_text;
    const std::vector<float>& text_cond = row.text_cond ? *row.text_cond : no_text;
    const magpietts_backend_tensor* text_device =
        row.text_cond_device && row.text_cond_device->tensor ? row.text_cond_device : nullptr;
    std::vector<std::vector<int32_t>> bos(static_cast<size_t>(h.audio_codebooks));
    for (auto& codes : bos)
        codes.assign(static_cast<size_t>(h.frame_stacking_factor), h.audio_bos_id);
    out.alignment.clear();
    magpietts_decoder_attention attention;
    attention.prior = row.prior;
    attention.alignment_scores = row.collect_alignment ? &out.alignment : nullptr;
    const magpietts_decoder_attention* attention_arg =
        (attention.prior || attention.alignment_scores) ? &attention : nullptr;
    cross_.clear();
    bool ok = false;
    if (config_.use_cfg) {
        // config_.prefill_buckets: text padded to a bucket length and prebuilt graphs (replayed
        // CUDA graphs); -1 when not applicable, then the regular prefill.
        auto bucketed_prefill = [&]() {
            return config_.prefill_buckets ? prefill_decoder_->prefillPairBucketed(
                                                 row.text_len, bos, row.speaker, config_.threads,
                                                 cond_kv_, uncond_kv_, text_device, &hidden_cond_,
                                                 &hidden_uncond_, &cross_, attention_arg, nullptr)
                                           : -1;
        };
        const int bucketed = bucketed_prefill();
        ok = bucketed == 1;
        if (bucketed == -1) {
            cross_.clear();
            ok = prefill_decoder_->prefillPair(
                text_cond, row.text_len, bos, row.speaker, config_.threads, cond_kv_, uncond_kv_,
                text_device, &hidden_cond_, &hidden_uncond_, &cross_, attention_arg, staging_,
                nullptr, &prefill_allocr_, &cross_allocr_);
            // The first prefill fills the unconditional cache the bucketed path needs: redo
            // this request on it, so every request of the process takes the same path.
            if (ok && config_.prefill_buckets) {
                const int again = bucketed_prefill();
                ok = again != 0;
            }
        }
    } else {
        cond_kv_.clear();
        decoder_result result;
        result.logits_required = false;
        ok = prefill_decoder_->evalCached(
            text_cond, row.text_len, bos, row.speaker, true, config_.threads, cond_kv_, result,
            nullptr, text_device, &hidden_cond_, &cross_, attention_arg);
    }
    if (!ok || !decoder_.seedSlot(slot, cond_kv_, config_.use_cfg ? &uncond_kv_ : nullptr) ||
        !decoder_.setSlotCross(slot, cross_, row.text_len)) {
        fprintf(stderr, "MagpieTTS batch: prefill failed for slot %d\n", slot);
        return false;
    }
    if (prefill_backend_) {
        ggml_backend_synchronize(prefill_backend_);  // seeded before the next decode step
    }
    return true;
}

bool
MagpieBatchModelBackend::asyncBatchedPass(
    AsyncPrefill& a, const std::vector<int>& slots,
    const std::vector<const MagpieBatchRowInput*>& rows, std::vector<MagpieBatchRowOutput>& outs,
    std::vector<char>& oks) {
    // Background thread: the rows' encoder, cross K/V and baked-context prefill in one batched
    // pass on the prefill stream; the first frames are sampled on the scheduler thread
    // (collectPrefills) from the per-slot hidden states.
    const ggml_nvtx::range nvtx_range("magpietts_batch_async_prefill_batched");
    const nanocodec::codec_hold_scope codec_hold;
    const magpietts_hparams& h = model_.hparams;
    const int R = static_cast<int>(rows.size());
    oks.assign(static_cast<size_t>(R), 0);
    std::vector<MagpieBatchedPrefillRow> prow(static_cast<size_t>(R));
    for (int i = 0; i < R; ++i) {
        const MagpieBatchRowInput& r = *rows[static_cast<size_t>(i)];
        if (!r.text_tokens || (int)r.text_tokens->size() != r.text_len || r.text_len <= 0 ||
            r.text_len > decoder_.textCapacity()) {
            return false;
        }
        prow[static_cast<size_t>(i)].tokens = r.text_tokens;
        prow[static_cast<size_t>(i)].speaker = r.speaker;
        prow[static_cast<size_t>(i)].prior = r.prior;
        prow[static_cast<size_t>(i)].alignment =
            r.collect_alignment ? &outs[static_cast<size_t>(i)].alignment : nullptr;
    }
    std::vector<std::vector<int32_t>> bos(static_cast<size_t>(h.audio_codebooks));
    for (auto& codes : bos)
        codes.assign(static_cast<size_t>(h.frame_stacking_factor), h.audio_bos_id);
    if (prefill_decoder_->prefillBatched(
            prow, bos, config_.threads, uncond_kv_, &hidden_uncond_, batched_out_) != 1) {
        for (auto& o : outs) o.alignment.clear();
        return false;
    }
    ggml_init_params params = {ggml_tensor_overhead() * (size_t)R, nullptr, true};
    ggml_context* vctx = ggml_init(params);
    for (int i = 0; i < R; ++i) {
        const int slot = slots[static_cast<size_t>(i)];
        const bool good =
            decoder_.seedSlot(slot, batched_out_.cond_kv[static_cast<size_t>(i)], &uncond_kv_) &&
            decoder_.setSlotCross(
                slot, batched_out_.cross[static_cast<size_t>(i)],
                rows[static_cast<size_t>(i)]->text_len);
        oks[static_cast<size_t>(i)] = good ? 1 : 0;
        if (good) {
            ggml_tensor* c = ggml_view_1d(
                vctx, batched_out_.hidden, h.n_embd, (size_t)i * batched_out_.hidden->nb[1]);
            ggml_backend_view_init(c);
            ggml_backend_tensor_copy_async(
                a.backend, a.backend, c, a.cond_views[static_cast<size_t>(slot)]);
            ggml_backend_tensor_copy_async(
                a.backend, a.backend, hidden_uncond_.tensor,
                a.uncond_views[static_cast<size_t>(slot)]);
        }
    }
    ggml_backend_synchronize(a.backend);
    ggml_free(vctx);
    return true;
}

bool
MagpieBatchModelBackend::prefillRowsBatched(
    const std::vector<int>& slots, const std::vector<const MagpieBatchRowInput*>& rows,
    std::vector<MagpieBatchRowOutput>& out, std::vector<char>& ok) {
    const ggml_nvtx::range nvtx_range("magpietts_batch_backend_prefill_batched");
    const nanocodec::codec_hold_scope codec_hold;  // the pass gets the GPU's SMs
    const magpietts_hparams& h = model_.hparams;
    const int R = static_cast<int>(rows.size());
    if (R <= 0) {
        return false;
    }
    std::vector<MagpieBatchedPrefillRow> prow(static_cast<size_t>(R));
    for (int i = 0; i < R; ++i) {
        const MagpieBatchRowInput& r = *rows[static_cast<size_t>(i)];
        if (!r.text_tokens || (int)r.text_tokens->size() != r.text_len || r.text_len <= 0 ||
            r.text_len > decoder_.textCapacity() || (fused_ && !canSampleFused(r.top_k))) {
            return false;  // one at a time (prefillSlot encodes deferred text)
        }
        prow[static_cast<size_t>(i)].tokens = r.text_tokens;
        prow[static_cast<size_t>(i)].speaker = r.speaker;
        prow[static_cast<size_t>(i)].prior = r.prior;
        prow[static_cast<size_t>(i)].alignment =
            r.collect_alignment ? &out[static_cast<size_t>(i)].alignment : nullptr;
    }
    std::vector<std::vector<int32_t>> bos(static_cast<size_t>(h.audio_codebooks));
    for (auto& codes : bos)
        codes.assign(static_cast<size_t>(h.frame_stacking_factor), h.audio_bos_id);
    const int status = prefill_decoder_->prefillBatched(
        prow, bos, config_.threads, uncond_kv_, &hidden_uncond_, batched_out_);
    if (status != 1) {
        if (status == 0)
            fprintf(stderr, "MagpieTTS batch: batched prefill failed\n");
        for (auto& o : out) o.alignment.clear();
        return false;  // -1: not yet applicable (the first prefill fills the uncond cache)
    }
    for (int i = 0; i < R; ++i) {
        const int slot = slots[static_cast<size_t>(i)];
        if (!decoder_.seedSlot(slot, batched_out_.cond_kv[static_cast<size_t>(i)], &uncond_kv_) ||
            !decoder_.setSlotCross(
                slot, batched_out_.cross[static_cast<size_t>(i)],
                rows[static_cast<size_t>(i)]->text_len)) {
            fprintf(stderr, "MagpieTTS batch: prefill failed for slot %d\n", slot);
            return true;  // ok stays 0 for every row
        }
    }
    if (prefill_backend_) {
        ggml_backend_synchronize(prefill_backend_);  // seeded before the next decode step
    }
    // first frames, all rows in one local-transformer launch
    const size_t E = static_cast<size_t>(h.n_embd);
    std::vector<MagpieBatchRowOutput> frames;
    bool sampled = false;
#if defined(MAGPIETTS_CUDA_SAMPLING)
    if (fused_) {
        const char* cond = static_cast<const char*>(batched_out_.hidden->data);
        const void* uncond = hidden_uncond_.tensor->data;
        // in launches of at most max_rows rows (the fused local transformer's limit)
        Fused& f = *fused_;
        sampled = true;
        for (int base = 0; base < R && sampled; base += f.max_rows) {
            const int k = std::min(f.max_rows, R - base);
            for (int j = 0; j < k && sampled; ++j) {
                const int i = base + j;
                sampled =
                    cudaMemcpyAsync(
                        f.hidden + (size_t)(2 * j) * f.E, cond + (size_t)i * E * sizeof(float),
                        E * sizeof(float), cudaMemcpyDeviceToDevice, f.stream) == cudaSuccess &&
                    cudaMemcpyAsync(
                        f.hidden + (size_t)(2 * j + 1) * f.E, uncond, E * sizeof(float),
                        cudaMemcpyDeviceToDevice, f.stream) == cudaSuccess;
            }
            const std::vector<const MagpieBatchRowInput*> sub(
                rows.begin() + base, rows.begin() + base + k);
            std::vector<MagpieBatchRowOutput> part;
            sampled = sampled && sampleFused(k, sub, part);
            for (auto& p : part) frames.push_back(std::move(p));
        }
    }
#endif
    if (!fused_) {
        // ggml local transformer: one first frame per row
        ggml_init_params params = {ggml_tensor_overhead() * (size_t)R, nullptr, true};
        ggml_context* vctx = ggml_init(params);
        frames.resize(static_cast<size_t>(R));
        sampled = true;
        for (int i = 0; i < R && sampled; ++i) {
            ggml_tensor* c = ggml_view_2d(
                vctx, batched_out_.hidden, (int64_t)E, 1, batched_out_.hidden->nb[1],
                (size_t)i * batched_out_.hidden->nb[1]);
            ggml_backend_view_init(c);
            sampled = firstFrame(
                *rows[static_cast<size_t>(i)], c, hidden_uncond_.tensor,
                frames[static_cast<size_t>(i)]);
        }
        ggml_free(vctx);
    }
    if (!sampled || static_cast<int>(frames.size()) < R) {
        fprintf(stderr, "MagpieTTS batch: batched first-frame sampling failed\n");
        return true;
    }
    for (int i = 0; i < R; ++i) {
        out[static_cast<size_t>(i)].codes = std::move(frames[static_cast<size_t>(i)].codes);
        out[static_cast<size_t>(i)].argmax = std::move(frames[static_cast<size_t>(i)].argmax);
        ok[static_cast<size_t>(i)] = 1;
    }
    return true;
}

bool
MagpieBatchModelBackend::firstFrame(
    const MagpieBatchRowInput& row, ggml_tensor* cond, ggml_tensor* uncond,
    MagpieBatchRowOutput& out) {
    if (canSampleFused(row.top_k)) {
        std::vector<const MagpieBatchRowInput*> rows = {&row};
        std::vector<MagpieBatchRowOutput> outs;
        if (!sampleFused(1, rows, outs, cond->data, uncond ? uncond->data : nullptr)) {
            return false;
        }
        out.codes = std::move(outs[0].codes);
        out.argmax = std::move(outs[0].argmax);
        return true;
    }
    const std::vector<MagpieBatchSampling> sampling = {sampling_for(row)};
    std::vector<std::vector<int32_t>> codes, argmax;
    const bool cfg = config_.use_cfg;
    const bool sampled = lt_->sample(
        1, sampling,
        [&](ggml_tensor* input) {
            ggml_init_params params = {ggml_tensor_overhead() * 2, nullptr, true};
            ggml_context* ctx = ggml_init(params);
            const size_t col = input->nb[1];
            for (int lane = 0; lane < (cfg ? 2 : 1); ++lane) {
                ggml_tensor* dst = ggml_view_1d(ctx, input, model_.hparams.n_embd, lane * col);
                ggml_backend_view_init(dst);
                ggml_backend_tensor_copy_async(
                    model_.backend, lt_->backend(), lane == 0 ? cond : uncond, dst);
            }
            ggml_free(ctx);
            return true;
        },
        codes, argmax);
    if (!sampled) {
        return false;
    }
    out.codes = std::move(codes[0]);
    out.argmax = std::move(argmax[0]);
    return true;
}

bool
MagpieBatchModelBackend::canSampleFused(int top_k) const {
#if defined(MAGPIETTS_CUDA_SAMPLING)
    return fused_ &&
           std::min(top_k, model_.hparams.audio_vocab_size) <= MAGPIETTS_BATCH_FUSED_MAX_TOPK;
#else
    (void)top_k;
    return false;
#endif
}

bool
MagpieBatchModelBackend::decode(
    const std::vector<int>& slots, const std::vector<const MagpieBatchRowInput*>& rows,
    std::vector<MagpieBatchRowOutput>& out) {
    if (!fused_) {
        return decodeGraphs(slots, rows, out);
    }
    if (rows.empty() || slots.size() != rows.size()) {
        return false;
    }
    const auto fused_row = [&](const MagpieBatchRowInput* row) {
        return canSampleFused(row->top_k);
    };
    const size_t fused_count =
        static_cast<size_t>(std::count_if(rows.begin(), rows.end(), fused_row));
    if (fused_count == rows.size()) {
        return decodeFused(slots, rows, out);
    }
    if (fused_count == 0) {
        return decodeGraphs(slots, rows, out);
    }

    // Large top-k requests use the graph sampler. Keep other requests on the fused path
    // so their results are independent of the sampling settings of neighboring requests.
    out.resize(rows.size());
    for (bool use_fused : {true, false}) {
        std::vector<size_t> indices;
        std::vector<int> group_slots;
        std::vector<const MagpieBatchRowInput*> group_rows;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (fused_row(rows[i]) == use_fused) {
                indices.push_back(i);
                group_slots.push_back(slots[i]);
                group_rows.push_back(rows[i]);
            }
        }
        std::vector<MagpieBatchRowOutput> group_out;
        if (!(use_fused ? decodeFused(group_slots, group_rows, group_out)
                        : decodeGraphs(group_slots, group_rows, group_out))) {
            return false;
        }
        for (size_t i = 0; i < indices.size(); ++i) {
            out[indices[i]] = std::move(group_out[i]);
        }
    }
    return true;
}

bool
MagpieBatchModelBackend::decodeGraphs(
    const std::vector<int>& slots, const std::vector<const MagpieBatchRowInput*>& rows,
    std::vector<MagpieBatchRowOutput>& out) {
    const int n = static_cast<int>(rows.size());
    const int bucket = batching::bucket_for(decoder_.buckets(), n);
    if (n < 1 || static_cast<int>(slots.size()) != n || bucket < 0) {
        return false;
    }
    std::vector<MagpieBatchDecoderRow> decoder_rows(static_cast<size_t>(n));
    std::vector<MagpieBatchSampling> sampling(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const MagpieBatchRowInput& in = *rows[static_cast<size_t>(i)];
        if (static_cast<int>(in.tokens.size()) != model_.hparams.stacked_audio_codebooks()) {
            fprintf(stderr, "MagpieTTS batch: row %d has %zu codes\n", i, in.tokens.size());
            return false;
        }
        MagpieBatchDecoderRow& r = decoder_rows[static_cast<size_t>(i)];
        r.slot = slots[static_cast<size_t>(i)];
        r.tokens = in.tokens.data();
        r.text_len = in.text_len;
        r.prior = in.prior;
        r.collect_alignment = in.collect_alignment;
        sampling[static_cast<size_t>(i)] = sampling_for(in);
    }
    ggml_runtime::DeviceTensor hidden;
    std::vector<std::vector<float>> alignment;
#if defined(MAGPIETTS_CUDA_SAMPLING)
    // As on the fused path: codec chunks already queued run before this step's graphs.
    if (ggml_backend_is_cuda(model_.backend)) {
        nanocodec::codec_fence_wait(ggml_backend_cuda_get_stream(model_.backend));
    }
#endif
    if (!decoder_.step(decoder_rows, bucket, hidden, alignment)) {
        return false;
    }
    std::vector<std::vector<int32_t>> codes, argmax;
    if (!lt_->sample(
            bucket, sampling,
            [&](ggml_tensor* input) {
                if (ggml_nbytes(input) != ggml_nbytes(hidden.tensor)) {
                    fprintf(stderr, "MagpieTTS batch: decoder/LT lane mismatch\n");
                    return false;
                }
                ggml_backend_tensor_copy_async(
                    model_.backend, lt_->backend(), hidden.tensor, input);
                return true;
            },
            codes, argmax)) {
        return false;
    }
    out.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        out[static_cast<size_t>(i)].codes = std::move(codes[static_cast<size_t>(i)]);
        out[static_cast<size_t>(i)].argmax = std::move(argmax[static_cast<size_t>(i)]);
        out[static_cast<size_t>(i)].alignment = std::move(alignment[static_cast<size_t>(i)]);
    }
    return true;
}

bool
MagpieBatchModelBackend::sampleFused(
    int rows, const std::vector<const MagpieBatchRowInput*>& in,
    std::vector<MagpieBatchRowOutput>& out, const void* prefill_cond, const void* prefill_uncond) {
#if defined(MAGPIETTS_CUDA_SAMPLING)
    Fused& f = *fused_;
    const int n_cb = f.n_cb;
    if (prefill_cond) {
        // prefill: the first frame's hidden states come from the prefill
        const size_t bytes = (size_t)f.E * sizeof(float);
        if (cudaMemcpyAsync(f.hidden, prefill_cond, bytes, cudaMemcpyDeviceToDevice, f.stream) !=
                cudaSuccess ||
            (config_.use_cfg &&
             (!prefill_uncond || cudaMemcpyAsync(
                                     f.hidden + f.E, prefill_uncond, bytes,
                                     cudaMemcpyDeviceToDevice, f.stream) != cudaSuccess))) {
            return false;
        }
    }
    for (int b = 0; b < rows; ++b) {
        const MagpieBatchRowInput& r = *in[static_cast<size_t>(b)];
        magpietts_batch_fused_write_config(
            f.h_in + f.off_configs, b, config_.use_cfg, r.cfg_scale, r.temperature, r.top_k,
            r.forbid_eos, r.seed, r.frame_index);
    }
    const size_t cfg_bytes = (size_t)rows * magpietts_batch_fused_config_size();
    if (cudaMemcpyAsync(
            f.d_in + f.off_configs, f.h_in + f.off_configs, cfg_bytes, cudaMemcpyHostToDevice,
            f.stream) != cudaSuccess) {
        return false;
    }
    magpietts_batch_lt_fused_args la{};
    la.rows = rows;
    la.lanes = rows * (config_.use_cfg ? 2 : 1);
    la.hidden = f.hidden;
    la.configs = f.d_in + f.off_configs;
    la.codes = reinterpret_cast<int32_t*>(f.d_out);
    la.argmax = reinterpret_cast<int32_t*>(f.d_out + f.off_argmax);
    la.audio_codebook_size = model_.hparams.audio_codebook_size;
    la.audio_eos_id = model_.hparams.audio_eos_id;
    nanocodec::codec_fence_wait(f.stream);
    char error[256] = {};
    if (!magpietts_batch_lt_fused_run(f.lt, f.stream, la, error, sizeof(error))) {
        fprintf(stderr, "MagpieTTS batch: %s\n", error);
        return false;
    }
    const size_t code_bytes = (size_t)rows * n_cb * sizeof(int32_t);
    if (cudaMemcpyAsync(f.h_out, f.d_out, code_bytes, cudaMemcpyDeviceToHost, f.stream) !=
            cudaSuccess ||
        cudaMemcpyAsync(
            f.h_out + f.off_argmax, f.d_out + f.off_argmax, code_bytes, cudaMemcpyDeviceToHost,
            f.stream) != cudaSuccess ||
        cudaStreamSynchronize(f.stream) != cudaSuccess) {
        return false;
    }
    out.resize(static_cast<size_t>(rows));
    const int32_t* codes = reinterpret_cast<const int32_t*>(f.h_out);
    const int32_t* argmax = reinterpret_cast<const int32_t*>(f.h_out + f.off_argmax);
    for (int b = 0; b < rows; ++b) {
        out[b].codes.assign(codes + (size_t)b * n_cb, codes + (size_t)(b + 1) * n_cb);
        out[b].argmax.assign(argmax + (size_t)b * n_cb, argmax + (size_t)(b + 1) * n_cb);
    }
    return true;
#else
    (void)rows;
    (void)in;
    (void)out;
    (void)prefill_cond;
    (void)prefill_uncond;
    return false;
#endif
}

bool
MagpieBatchModelBackend::decodeFused(
    const std::vector<int>& slots, const std::vector<const MagpieBatchRowInput*>& rows,
    std::vector<MagpieBatchRowOutput>& out) {
#if defined(MAGPIETTS_CUDA_SAMPLING)
    const ggml_nvtx::range nvtx_range("magpietts_batch_fused_step");
    Fused& f = *fused_;
    if (static_cast<int>(rows.size()) > f.max_rows) {
        // more rows than one launch holds: consecutive launches of up to max_rows rows
        out.clear();
        out.reserve(rows.size());
        for (size_t begin = 0; begin < rows.size(); begin += static_cast<size_t>(f.max_rows)) {
            const size_t end = std::min(rows.size(), begin + static_cast<size_t>(f.max_rows));
            const std::vector<int> sub_slots(slots.begin() + begin, slots.begin() + end);
            const std::vector<const MagpieBatchRowInput*> sub_rows(
                rows.begin() + begin, rows.begin() + end);
            std::vector<MagpieBatchRowOutput> sub_out;
            if (!decodeFused(sub_slots, sub_rows, sub_out)) {
                return false;
            }
            for (auto& o : sub_out) out.push_back(std::move(o));
        }
        return true;
    }
    const int B = static_cast<int>(rows.size());
    const int lanes_per = config_.use_cfg ? 2 : 1;
    const int L = B * lanes_per;
    const int TC = f.text_capacity;
    if (B < 1 || B > f.max_rows || static_cast<int>(slots.size()) != B) {
        return false;
    }
    const batching::LaneLayout& layout = decoder_.layout();
    int32_t* tokens = f.in<int32_t>(f.off_tokens);
    int32_t* positions = f.in<int32_t>(f.off_positions);
    int32_t* arena_lane = f.in<int32_t>(f.off_arena_lane);
    int32_t* ring = f.in<int32_t>(f.off_ring);
    int32_t* valid = f.in<int32_t>(f.off_valid);
    int32_t* cross_slot = f.in<int32_t>(f.off_cross_slot);
    int32_t* text_len = f.in<int32_t>(f.off_text_len);
    float* prior = f.in<float>(f.off_prior);
    float* mask = f.in<float>(f.off_mask);
    bool any_alignment = false;
    for (int b = 0; b < B; ++b) {
        const MagpieBatchRowInput& r = *rows[static_cast<size_t>(b)];
        const int slot = slots[static_cast<size_t>(b)];
        if (static_cast<int>(r.tokens.size()) != f.n_cb || r.text_len <= 0 || r.text_len > TC ||
            decoder_.slotTokens(slot) <= 0) {
            fprintf(stderr, "MagpieTTS batch: row %d (slot %d) is not ready\n", b, slot);
            return false;
        }
        std::memcpy(tokens + (size_t)b * f.n_cb, r.tokens.data(), (size_t)f.n_cb * sizeof(int32_t));
        positions[b] = decoder_.slotTokens(slot);
        cross_slot[b] = slot;
        text_len[b] = r.text_len;
        for (int lane = 0; lane < lanes_per; ++lane) {
            const int l = lane * B + b;
            arena_lane[l] = layout.lane(slot, lane);
            ring[l] = decoder_.slotRingHead(slot);
            valid[l] = decoder_.slotValid(slot);
        }
        float* prior_row = prior + (size_t)b * TC;
        float* mask_row = mask + (size_t)b * TC;
        for (int j = 0; j < TC; ++j) {
            const bool real = j < r.text_len;
            mask_row[j] = real ? 0.0f : -1.0e30f;
            prior_row[j] = !real ? -1.0e30f
                           : r.prior && j < static_cast<int>(r.prior->size())
                               ? std::log(std::max((*r.prior)[static_cast<size_t>(j)], 1.0e-20f))
                               : 0.0f;
        }
        any_alignment = any_alignment || r.collect_alignment;
        magpietts_batch_fused_write_config(
            f.h_in + f.off_configs, b, config_.use_cfg, r.cfg_scale, r.temperature, r.top_k,
            r.forbid_eos, r.seed, r.frame_index);
    }
    if (cudaMemcpyAsync(f.d_in, f.h_in, f.in_bytes, cudaMemcpyHostToDevice, f.stream) !=
        cudaSuccess) {
        return false;
    }
    magpietts_batch_decoder_fused_step_args st{};
    st.rows = B;
    st.lanes = L;
    st.tokens = f.dev<int32_t>(f.off_tokens);
    st.positions = f.dev<int32_t>(f.off_positions);
    st.arena_lane = f.dev<int32_t>(f.off_arena_lane);
    st.ring_head = f.dev<int32_t>(f.off_ring);
    st.valid_len = f.dev<int32_t>(f.off_valid);
    st.cross_slot = f.dev<int32_t>(f.off_cross_slot);
    st.text_len = f.dev<int32_t>(f.off_text_len);
    st.prior = f.dev<float>(f.off_prior);
    st.mask = f.dev<float>(f.off_mask);
    st.hidden = f.hidden;
    st.alignment = any_alignment ? reinterpret_cast<float*>(f.d_out + f.off_align) : nullptr;
    // Let codec chunks already queued run before the persistent kernel takes every SM.
    nanocodec::codec_fence_wait(f.stream);
    char error[256] = {};
    if (!magpietts_batch_decoder_fused_step(f.decoder, f.stream, st, error, sizeof(error))) {
        fprintf(stderr, "MagpieTTS batch: %s\n", error);
        return false;
    }
    if (any_alignment &&
        cudaMemcpyAsync(
            f.h_out + f.off_align, f.d_out + f.off_align, (size_t)B * TC * sizeof(float),
            cudaMemcpyDeviceToHost, f.stream) != cudaSuccess) {
        return false;
    }
    // sampleFused uploads the configs again (already current) and reads the codes back
    if (!sampleFused(B, rows, out)) {
        return false;
    }
    const float* align = reinterpret_cast<const float*>(f.h_out + f.off_align);
    for (int b = 0; b < B; ++b) {
        const MagpieBatchRowInput& r = *rows[static_cast<size_t>(b)];
        if (r.collect_alignment) {
            out[b].alignment.assign(align + (size_t)b * TC, align + (size_t)b * TC + r.text_len);
        }
        decoder_.advanceSlot(slots[static_cast<size_t>(b)]);
    }
    return true;
#else
    (void)slots;
    (void)rows;
    (void)out;
    return false;
#endif
}

void
MagpieBatchModelBackend::kernelTimingReport() const {
#if defined(MAGPIETTS_CUDA_SAMPLING)
    magpietts_batch_fused_timing_report();
#endif
}

void
MagpieBatchModelBackend::release(int slot) {
    decoder_.releaseSlot(slot);
}

}  // namespace nemo_speech::tts
