// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Flow LM: KV-cache prefill (voice prompt, text tokens) and the per-frame sampling step
// (backbone + EOS logit + one-step flow-matching head).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <stdexcept>

#include "ggml-backend.h"
#include "phonon/model.h"
#include "phonon/ops.h"
#if defined(NEMO_SPEECH_GGML_PATCHED)
#include "custom_ops.h"
#endif
#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif

namespace nemo_speech::tts::phonon {

namespace {

constexpr int kKvAlign = 256;  // CUDA flash attention wants KV lengths in multiples of 256
constexpr int kMaxNodes = 4096;

struct AttnInputs {
    ggml_tensor* pos = nullptr;   // I32 [T] rope positions
    ggml_tensor* rows = nullptr;  // I64 [T] KV rows to write
    ggml_tensor* mask = nullptr;  // F16 [n_kv, T]
};

// Transformer over x [d, T]; writes each layer's K/V rows and attends over the first n_kv rows.
// With `last_ffn` false the final layer stops after writing its K/V (prefill needs no output).
ggml_tensor*
backbone(
    ggml_context* ctx, ggml_cgraph* gf, const Model& m, ggml_tensor* x, const AttnInputs& in,
    const std::vector<ggml_tensor*>& kc, const std::vector<ggml_tensor*>& vc, int n_kv,
    bool last_ffn) {
    const Hparams& h = m.hparams();
    const int d = h.d_model, H = h.n_heads, hd = h.head_dim();
    const int64_t T = x->ne[1];
    const size_t es = ggml_element_size(x);
    for (int l = 0; l < h.n_layers; ++l) {
        const TfLayer& L = m.weights().lm[l];
        ggml_tensor* y = ops::layer_norm(ctx, x, L.ln1_w, L.ln1_b, 1e-5f);
        ggml_tensor* qkv = ggml_mul_mat(ctx, L.qkv, y);  // [3d, T]
        ggml_tensor* q = ggml_view_3d(ctx, qkv, hd, H, T, hd * es, qkv->nb[1], 0);
        ggml_tensor* k = ggml_view_3d(ctx, qkv, hd, H, T, hd * es, qkv->nb[1], (size_t)d * es);
        ggml_tensor* v = ggml_view_3d(ctx, qkv, hd, H, T, hd * es, qkv->nb[1], (size_t)2 * d * es);
        q = ops::rope(ctx, q, in.pos, hd, h.max_period);
        k = ops::rope(ctx, k, in.pos, hd, h.max_period);
        ggml_tensor* kw = ggml_set_rows(ctx, kc[l], ggml_permute(ctx, k, 0, 2, 1, 3), in.rows);
        ggml_tensor* vw = ggml_set_rows(ctx, vc[l], ggml_permute(ctx, v, 0, 2, 1, 3), in.rows);
        if (l == h.n_layers - 1 && !last_ffn) {
            ggml_build_forward_expand(gf, kw);
            ggml_build_forward_expand(gf, vw);
            return nullptr;
        }
        ggml_tensor* K = ggml_view_3d(ctx, kw, hd, n_kv, H, kc[l]->nb[1], kc[l]->nb[2], 0);
        ggml_tensor* V = ggml_view_3d(ctx, vw, hd, n_kv, H, vc[l]->nb[1], vc[l]->nb[2], 0);
        ggml_tensor* a = ggml_flash_attn_ext(
            ctx, ggml_permute(ctx, q, 0, 2, 1, 3), K, V, in.mask, 1.0f / std::sqrt((float)hd), 0.0f,
            0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        a = ggml_reshape_2d(ctx, a, d, T);
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, L.out, a));
        y = ops::layer_norm(ctx, x, L.ln2_w, L.ln2_b, 1e-5f);
        y = ggml_mul_mat(ctx, L.ff2, ggml_gelu_erf(ctx, ggml_mul_mat(ctx, L.ff1, y)));
        x = ggml_add(ctx, x, y);
    }
    return x;
}

// One-evaluation flow head: latent = noise + flow_net(h, noise) (LSD with its one step's time
// embedding folded into fn.cond.b, or pointwise), or flow_net(h, noise) alone (drifting).
ggml_tensor*
flow_head(ggml_context* ctx, const Model& m, ggml_tensor* h, ggml_tensor* noise) {
    const Weights& w = m.weights();
    const int C = m.hparams().flow_dim;
    const size_t es = sizeof(float);
    ggml_tensor* y = ops::linear(ctx, w.fn_cond_w, h, w.fn_cond_b);  // time embedding folded in
    ggml_tensor* ada = ops::linear(ctx, w.fn_ada_w, ggml_silu(ctx, y), w.fn_ada_b);
    ggml_tensor* x = ops::linear(ctx, w.fn_in_w, noise, w.fn_in_b);
    size_t off = 0;
    auto chunk = [&](size_t i) { return ggml_view_1d(ctx, ada, C, off + i * C * es); };
    for (const ResBlockW& r : w.fn_res) {
        ggml_tensor* shift = chunk(0);
        ggml_tensor* scale = chunk(1);
        ggml_tensor* gate = chunk(2);
        off += 3 * C * es;
        ggml_tensor* hh =
            ops::modulate(ctx, ops::layer_norm(ctx, x, r.ln_w, r.ln_b, 1e-6f), shift, scale);
        hh = ggml_silu(ctx, ops::linear(ctx, r.mlp0_w, hh, r.mlp0_b));
        hh = ops::linear(ctx, r.mlp2_w, hh, r.mlp2_b);
        x = ggml_add(ctx, x, ggml_mul(ctx, hh, gate));
    }
    ggml_tensor* hh = ops::modulate(ctx, ggml_norm(ctx, x, 1e-6f), chunk(0), chunk(1));
    ggml_tensor* out = ops::linear(ctx, w.fn_final_w, hh, w.fn_final_b);
    return m.hparams().latent_adds_noise() ? ggml_add(ctx, noise, out) : out;
}

void
fill_causal_mask(std::vector<uint16_t>& mask, int n_kv, int T, int pos) {
    const uint16_t zero = ops::f16(0.0f), ninf = ops::f16(-INFINITY);
    mask.assign((size_t)n_kv * T, ninf);
    for (int t = 0; t < T; ++t) {
        const int last = std::min(n_kv - 1, pos + t);
        for (int j = 0; j <= last; ++j) mask[(size_t)t * n_kv + j] = zero;
    }
}

}  // namespace

// Cached text-prefill graph for a padded token count and KV bucket. Padding rows write KV rows
// past the text that the sampling steps overwrite before any query can see them.
struct FlowLm::PrefillGraph {
    Graph g;
    AttnInputs in;
    ggml_tensor* ids = nullptr;
    std::vector<int32_t> ids_host, pos_host;
    std::vector<int64_t> rows_host;
    std::vector<uint16_t> mask;
};

struct FlowLm::StepGraph {
    int n_kv = 0;
    Graph g;
    AttnInputs in;
    ggml_tensor* noise = nullptr;
    ggml_tensor* latent = nullptr;
    ggml_tensor* eos = nullptr;
    std::vector<uint16_t> mask;
    std::vector<float> noise_host;
    int32_t p32 = 0;
    int64_t p64 = 0;
};

#if defined(PHONON_CUDA_STEP) && defined(NEMO_SPEECH_GGML_PATCHED)
#define PHONON_GGML_STEP 1


// The flow-LM step and slot starts of many streams as ggml graphs:
// batch-invariant matmuls (kernels::matmul_bi) and the slot-cache attention
// (kernels::fused_attn_slot), so a stream's latents do not depend on the batch. FlowBatch holds the
// batched one; FlowLm a single-slot one.
//
// Also serves the single-stream FlowLm (one slot), so solo and batched steps run the same code.
// One graph per batch bucket, all built and run once at construction. Steps queue on the flow
// backend's stream: inputs go up from pinned host slots, the graph runs, the outputs come back to
// pinned host slots and an event marks the step; collect() waits for the oldest event. Up to
// kDepth steps are in flight. Rows past the batch are padding on the extra slot n_slots
// (pad_slot, position 0, zero noise); their results are discarded.
class GgmlFlowStep {
   public:
    static constexpr int kDepth = 3;

    GgmlFlowStep(
        const Model& m, ggml_tensor* prev, ggml_tensor* cond, const std::vector<ggml_tensor*>& k,
        const std::vector<ggml_tensor*>& v, int capacity, int n_slots, int pad_slot,
        bool own_streams)
        : m_(m), prev_(prev), cond_(cond), k_(k), v_(v), cap_(capacity), n_slots_(n_slots),
          pad_slot_(pad_slot) {
        // The destructor does not run when the constructor throws: release what was created.
        try {
            init(own_streams);
        }
        catch (...) {
            release();
            throw;
        }
    }

    ~GgmlFlowStep() { release(); }

   private:
    void init(bool own_streams) {
        slot_pf_.assign((size_t)n_slots_ + 1, 0);  // + the pad slot
        const Model& m = m_;
        const Hparams& h = m.hparams();
        ggml_backend_dev_t dev = ggml_backend_get_device(m.flow_backend());
        // With own streams (the batched step), steps and slot starts each get a backend instance
        // (a CUDA stream) of their own: the staging prefill on the flow backend does not wait
        // behind queued steps, and a slot start does not wait behind them either. A step waits
        // for the last start on the GPU (event).
        if (own_streams) {
            owns_backends_ = true;  // set first: release() frees whichever were created
            be_ = ggml_backend_dev_init(dev, nullptr);
            copy_be_ = ggml_backend_dev_init(dev, nullptr);
            // The batched text prefill: a stream of its own at the default (lowest) priority, so
            // it fills the SMs the steps leave idle.
            pf_be_ = ggml_backend_dev_init(dev, nullptr);
            if (!be_ || !copy_be_ || !pf_be_)
                throw std::runtime_error("phonon: cannot create the ggml flow step streams");
#if defined(GGML_USE_CUDA)
            if (ggml_backend_is_cuda(be_)) {
                ggml_backend_cuda_set_stream_priority(be_, -100);
                ggml_backend_cuda_set_stream_priority(copy_be_, -100);
            }
#endif
            copied_ = ggml_backend_event_new(dev);
            if (!copied_)
                throw std::runtime_error("phonon: cannot create the ggml flow step events");
        } else {
            be_ = copy_be_ = m.flow_backend();
        }
        const Weights& w = m.weights();
        consts_.init(2);
        inv_freq_ = ggml_new_tensor_1d(consts_.ctx, GGML_TYPE_F32, h.head_dim() / 2);
        ada_b_ = ggml_new_tensor_1d(consts_.ctx, GGML_TYPE_F32, ggml_nelements(w.fn_ada_b));
        consts_.allocate(be_);
        // Constants count as weights (the matmul fusions recognize a bias by its buffer).
        ggml_backend_buffer_set_usage(consts_.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<float> inv(h.head_dim() / 2);
        for (int i = 0; i < h.head_dim() / 2; ++i)
            inv[i] = std::pow(h.max_period, -2.0f * i / (float)h.head_dim());
        ggml_backend_tensor_set(inv_freq_, inv.data(), 0, inv.size() * sizeof(float));
        // adaLN projection bias with 1 added to every scale chunk, so the modulation
        // x * (1 + scale) + shift is x * scale' + shift. Chunks: [shift, scale, gate] per
        // res-block, then [shift, scale] for the final layer.
        std::vector<float> ab(ggml_nelements(w.fn_ada_b));
        ggml_backend_tensor_get(w.fn_ada_b, ab.data(), 0, ab.size() * sizeof(float));
        const int C = h.flow_dim, nres = (int)w.fn_res.size();
        for (int r = 0; r <= nres; ++r)
            for (int c = 0; c < C; ++c) ab[(size_t)(3 * r + 1) * C + c] += 1.0f;
        ggml_backend_tensor_set(ada_b_, ab.data(), 0, ab.size() * sizeof(float));
        // Pinned host slots: inputs (slots, positions, noise) and outputs (latents, EOS logits).
        const int B = bucket(n_slots_);
        io_floats_ = (size_t)B * (2 + h.ldim) + (size_t)B * (h.ldim + 1);
        ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(dev);
        if (!hbt)
            throw std::runtime_error("phonon: no pinned host buffer type for the ggml flow step");
        host_ = ggml_backend_buft_alloc_buffer(hbt, kDepth * io_floats_ * sizeof(float));
        if (!host_)
            throw std::runtime_error("phonon: cannot allocate the ggml flow step host slots");
        for (int i = 0; i < kDepth; ++i) {
            ev_[i] = ggml_backend_event_new(dev);
            if (!ev_[i])
                throw std::runtime_error("phonon: cannot create the ggml flow step events");
        }
        // Build and run every bucket's graph once (graph build, allocation and CUDA graph capture
        // stay out of the serving path).
        for (int b = 1; b <= B; b = bucket(b) + 1) {
            const int bb = bucket(b);
            for (int rep = 0; rep < 2; ++rep) {
                submit(0, nullptr, nullptr, nullptr, bb);
                collect(nullptr, nullptr);
            }
        }
        if (pf_be_) {
            init_prefill();
        }
    }

    // Frees everything this object holds; also safe on a partly constructed one (every handle
    // starts null). The model's backend (without own streams) is borrowed, not freed.
    void release() noexcept {
        for (ggml_backend_t b : {be_, copy_be_, pf_be_})
            if (b)
                ggml_backend_synchronize(b);
        for (ggml_backend_event_t& e : ev_) {
            if (e)
                ggml_backend_event_free(e);
            e = nullptr;
        }
        for (ggml_backend_event_t& e : pf_ev_) {
            if (e)
                ggml_backend_event_free(e);
            e = nullptr;
        }
        for (ggml_backend_event_t& e : start_ev_) {
            if (e)
                ggml_backend_event_free(e);
            e = nullptr;
        }
        if (start_host_)
            ggml_backend_buffer_free(start_host_);
        start_host_ = nullptr;
        if (pf_host_)
            ggml_backend_buffer_free(pf_host_);
        pf_host_ = nullptr;
        pfs_.clear();
        if (copied_)
            ggml_backend_event_free(copied_);
        copied_ = nullptr;
        if (host_)
            ggml_backend_buffer_free(host_);
        host_ = nullptr;
        steps_.clear();
        starts_.clear();
        if (owns_backends_) {
            for (ggml_backend_t b : {be_, copy_be_, pf_be_})
                if (b)
                    ggml_backend_free(b);
        }
        be_ = copy_be_ = pf_be_ = nullptr;
    }

   public:
    // Steps that may be queued ahead of collection, and streams per step.
    int slots() const { return kDepth; }
    int max_batch() const { return n_slots_; }
    int pending() const { return pending_; }

    // Queue one step for n streams: stream b samples KV row pos[b] of cache slot slot[b] (the
    // slot holds rows [0, pos[b])) with the already scaled noise[b * ldim ...], conditioned on the
    // slot's previous latent, which stays on the device. Slots must be distinct within a step.
    void submit(int n, const int* slot, const int* pos, const float* noise) {
        submit(n, slot, pos, noise, 0);
    }

    // Single-stream forms (slot 0), the contract of FlowLm::step / submit / collect.
    float step(int pos, const float* noise, float* latent) {
        submit(pos, noise);
        return collect(latent);
    }
    void submit(int pos, const float* noise) {
        const int slot = 0;
        submit(1, &slot, &pos, noise);
    }
    float collect(float* latent) {
        float eos = 0.0f;
        collect(latent, &eos);
        return eos;
    }

    // Results of the oldest queued step, in its stream order: latents [n * ldim] and raw EOS
    // logits [n]. Returns n.
    int collect(float* latents, float* eos) {
        if (pending_ == 0)
            throw FlowDeviceError("phonon: collect without a queued step");
        const int i = (head_ + kDepth - pending_) % kDepth;
        ggml_backend_event_synchronize(ev_[i]);
        const int ldim = m_.hparams().ldim, n = n_[i];
        const float* lat = out_lat(i);
        const float* e = out_eos(i);
        if (latents)
            std::memcpy(latents, lat, (size_t)n * ldim * sizeof(float));
        if (eos)
            std::memcpy(eos, e, (size_t)n * sizeof(float));
        --pending_;
        return n;
    }

    // Start `slot` on a new sequence: KV rows [0, rows) of every layer come from a single-sequence
    // cache (k/v [head_dim, cap, heads] on the same device) and its next step is conditioned on
    // the BOS latent. No queued step may still use `slot`. The copies run right away on a side
    // stream; steps submitted later are ordered after them. rows may be 0 (a checkpoint without a
    // voice prompt). With a per-slot condition tensor (voice-table checkpoints), the slot's input
    // bias becomes voice `voice`'s.
    void start_slot(
        int slot, const std::vector<ggml_tensor*>& k, const std::vector<ggml_tensor*>& v, int rows,
        int voice) {
        if (slot < 0 || slot >= n_slots_ || rows < 0 || rows > cap_ || k.size() != k_.size() ||
            (cond_ && (voice < 0 || voice >= (int)m_.voice_names().size())))
            throw std::runtime_error("phonon: bad KV prefix copy");
        // Rows copied in multiples of 64 (the rows past `rows` are overwritten by the stream's
        // steps before any query reads them). No rows: only BOS (and the voice's bias) is set.
        const int src_cap = (int)k[0]->ne[1];
        const int padded = rows == 0 ? 0 : std::min({(rows + 63) / 64 * 64, cap_, src_cap});
        auto& g = starts_[{k[0], padded}];
        if (!g)
            g = build_start(k, v, padded);
        const int H = m_.hparams().n_heads;
        // Indices from a ring of pinned host blocks, uploaded on the copy stream (ordered with the
        // earlier starts, which share the graph's index tensors); a block is reused once the start
        // that last used it is done.
        if (!start_host_) {
            // All or nothing: published once every piece exists, so a failure is retried.
            ggml_backend_dev_t dev = ggml_backend_get_device(copy_be_);
            const size_t block = (size_t)H * cap_ + 2;
            ggml_backend_event_t ev[kStartRing] = {};
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(
                ggml_backend_dev_host_buffer_type(dev), kStartRing * block * sizeof(int32_t));
            bool ok = buf != nullptr;
            for (ggml_backend_event_t& e : ev) {
                e = ok ? ggml_backend_event_new(dev) : nullptr;
                ok = ok && e;
            }
            if (!ok) {
                for (ggml_backend_event_t e : ev)
                    if (e)
                        ggml_backend_event_free(e);
                if (buf)
                    ggml_backend_buffer_free(buf);
                throw std::runtime_error("phonon: cannot allocate the slot start ring");
            }
            std::copy(std::begin(ev), std::end(ev), std::begin(start_ev_));
            start_block_ = block;
            start_host_ = buf;
        }
        const uint64_t ri = start_n_ % kStartRing;
        if (start_n_ >= kStartRing)
            ggml_backend_event_synchronize(start_ev_[ri]);
        int32_t* idx = (int32_t*)ggml_backend_buffer_get_base(start_host_) + ri * start_block_;
        for (int hh = 0; hh < H; ++hh)
            for (int j = 0; j < padded; ++j)
                idx[hh * padded + j] = (int32_t)((int64_t)cap_ * (H * slot + hh) + j);
        idx[H * padded] = slot;
        idx[H * padded + 1] = voice;
        if (padded > 0)
            ggml_backend_tensor_set_async(
                copy_be_, g->idx, idx, 0, (size_t)H * padded * sizeof(int32_t));
        ggml_backend_tensor_set_async(
            copy_be_, g->pidx, idx + (size_t)H * padded, 0, sizeof(int32_t));
        if (g->vidx)
            ggml_backend_tensor_set_async(
                copy_be_, g->vidx, idx + (size_t)H * padded + 1, 0, sizeof(int32_t));
        // The slot's last text prefill can still be writing its rows when its request was
        // cancelled before its first step: the copy must not overlap it. (A launch kPfRing
        // tickets back is done: acquire_meta() waited for it.)
        const uint64_t pt = slot_pf_[(size_t)slot];
        if (pt > 0 && pt + kPfRing > pf_ticket_)
            ggml_backend_event_wait(copy_be_, pf_ev_[(pt - 1) % kPfRing]);
        if (ggml_backend_graph_compute_async(copy_be_, g->g.gf) != GGML_STATUS_SUCCESS)
            throw FlowDeviceError("phonon: slot start failed");
        ggml_backend_event_record(start_ev_[ri], copy_be_);
        ++start_n_;
        if (copied_) {
            ggml_backend_event_record(copied_, copy_be_);
            start_pending_ = true;
        }
    }

    // Batched text prefill (the batched step only): the rows of many sequences go through the
    // backbone as one ggml graph, each row writing its K/V into its stream's slot at its position
    // (kernels::fused_attn_slot) and attending to the slot's rows [0, pos]. The products use the
    // batch-invariant GEMM form, so a sequence's KV does not depend on the others. Overlaps queued
    // steps on its own stream at low load; steps submitted after the call wait for it on the GPU.
    // Returns a ticket for prefill_wait.
    uint64_t prefill(
        int n_seq, const int* slot, const int* pos0, const int* n_tok,
        const int32_t* const* tokens) {
        if (!pf_be_)
            throw std::runtime_error("phonon: no batched prefill on this flow step");
        // Overlap (own stream, ordered by an event) while the steps are small, else the step
        // stream: at high load the overlap competes with the steps and the codec.
        const bool same = last_batch_ >= kPfSameStreamAt;
        ggml_backend_t pb = same ? be_ : pf_be_;
        if (start_pending_) {
            ggml_backend_event_wait(pb, copied_);  // the voice prefixes the rows attend to
            if (same)
                start_pending_ = false;
        }
        int s0 = 0;
        while (s0 < n_seq) {
            // Whole sequences per launch, up to kPfMaxRows rows.
            int s1 = s0, R = 0;
            while (s1 < n_seq && R + n_tok[s1] <= kPfMaxRows) R += n_tok[s1++];
            if (s1 == s0)
                throw std::runtime_error("phonon: prefill sequence too long");
            for (int s = s0; s < s1; ++s) {
                if (slot[s] < 0 || slot[s] >= n_slots_ || pos0[s] < 0 || pos0[s] + n_tok[s] > cap_)
                    throw std::runtime_error("phonon: prefill slot or rows out of range");
            }
            if (R > 0) {
                const int Rb = pf_bucket(R);
                int32_t* tok = acquire_meta();
                int32_t* sl = tok + kPfMaxRows;
                int32_t* ps = sl + kPfMaxRows;
                int r = 0;
                for (int s = s0; s < s1; ++s) {
                    for (int t = 0; t < n_tok[s]; ++t, ++r) {
                        tok[r] = tokens[s][t];
                        sl[r] = slot[s];
                        ps[r] = pos0[s] + t;
                    }
                }
                launch_prefill(pb, Rb, R);
                for (int s = s0; s < s1; ++s) slot_pf_[(size_t)slot[s]] = pf_ticket_;
            }
            s0 = s1;
        }
        // Steps queued from now on wait for the prefill (steps already queued do not).
        if (!same && pf_ticket_ > 0)
            ggml_backend_event_wait(be_, pf_ev_[(pf_ticket_ - 1) % kPfRing]);
        return pf_ticket_;
    }

    void prefill_wait(uint64_t ticket) {
        if (ticket == 0 || ticket + kPfRing <= pf_ticket_)
            return;
        ggml_backend_event_synchronize(pf_ev_[(ticket - 1) % kPfRing]);
    }
    // Without own streams, copies and steps share the flow backend's stream, which orders them.
    // Wait for the last start_slot copies (before overwriting their source).
    void wait_copies() {
        if (copied_)
            ggml_backend_event_synchronize(copied_);
    }
    void synchronize() {
        ggml_backend_synchronize(be_);
        if (copy_be_ != be_)
            ggml_backend_synchronize(copy_be_);
        if (pf_be_)
            ggml_backend_synchronize(pf_be_);
    }

   private:
    struct StepG {
        Graph g;
        int B = 0;
        ggml_tensor *slots = nullptr, *pos = nullptr, *noise = nullptr;
        ggml_tensor *latent = nullptr, *eos = nullptr;
    };
    struct StartG {
        Graph g;
        ggml_tensor *idx = nullptr, *pidx = nullptr, *vidx = nullptr;
    };
    struct PrefillG {
        Graph g;
        ggml_tensor *tok = nullptr, *slots = nullptr, *pos = nullptr;
    };
    static constexpr int kPfMaxRows = 2048;
    static constexpr uint64_t kPfRing = 4;     // launches in flight (pinned metadata, events)
    static constexpr int kPfSameStreamAt = 8;  // step batch from which prefills join its stream

    // Prefill row buckets: about 1.5x apart, from 16 to kPfMaxRows.
    static const std::vector<int>& pf_buckets() {
        static const std::vector<int> b = {16,  32,  48,  64,  96,   128,  192,
                                           256, 384, 512, 768, 1024, 1536, 2048};
        return b;
    }
    static int pf_bucket(int R) {
        for (int b : pf_buckets())
            if (R <= b)
                return b;
        throw std::runtime_error("phonon: prefill rows out of range");
    }
    int32_t* pf_meta(uint64_t ticket) {
        return (int32_t*)ggml_backend_buffer_get_base(pf_host_) +
               (ticket % kPfRing) * 3 * kPfMaxRows;
    }
    // The next launch's pinned metadata, once the launch that last used it is done.
    int32_t* acquire_meta() {
        if (pf_ticket_ >= kPfRing)
            ggml_backend_event_synchronize(pf_ev_[pf_ticket_ % kPfRing]);
        return pf_meta(pf_ticket_);
    }

    void init_prefill() {
        ggml_backend_dev_t dev = ggml_backend_get_device(be_);
        pf_host_ = ggml_backend_buft_alloc_buffer(
            ggml_backend_dev_host_buffer_type(dev), kPfRing * 3 * kPfMaxRows * sizeof(int32_t));
        if (!pf_host_)
            throw std::runtime_error("phonon: cannot allocate the ggml prefill host slots");
        for (ggml_backend_event_t& e : pf_ev_) {
            e = ggml_backend_event_new(dev);
            if (!e)
                throw std::runtime_error("phonon: cannot create the ggml prefill events");
        }
        // Build every bucket's graph and run it twice on both streams (padding rows only): graph
        // allocation and CUDA graph capture stay out of the serving path.
        for (int Rb : pf_buckets()) {
            for (ggml_backend_t b : {pf_be_, be_}) {
                for (int rep = 0; rep < 2; ++rep) {
                    acquire_meta();
                    launch_prefill(b, Rb, 0);
                }
            }
        }
        synchronize();
    }

    std::unique_ptr<PrefillG> build_prefill(int R) {
        const Hparams& h = m_.hparams();
        const Weights& w = m_.weights();
        const int d = h.d_model, H = h.n_heads, hd = h.head_dim();
        const size_t es = sizeof(float);
        auto p = std::make_unique<PrefillG>();
        p->g.init(kMaxNodes);
        ggml_context* ctx = p->g.ctx;
        p->tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, R);
        p->slots = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, R);
        p->pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, R);
        for (ggml_tensor* t : {p->tok, p->slots, p->pos}) ggml_set_input(t);
        ggml_tensor* x = ggml_get_rows(ctx, w.text_embd, p->tok);  // F32 [d, R]
        for (int l = 0; l < h.n_layers; ++l) {
            const TfLayer& L = w.lm[l];
            ggml_tensor* qkv = lin(ctx, L.qkv, x, ln(L.ln1_w, L.ln1_b, 1e-5f));  // [3d, R]
            auto part = [&](int i) {
                return ggml_view_3d(ctx, qkv, hd, H, R, hd * es, qkv->nb[1], (size_t)i * d * es);
            };
            ggml_tensor* a = kernels::fused_attn_slot(
                ctx, part(0), part(1), part(2), k_[l], v_[l], p->slots, p->pos, inv_freq_,
                1.0f / std::sqrt((float)hd));
            if (l == h.n_layers - 1) {
                ggml_build_forward_expand(p->g.gf, a);  // the last layer only needs its K/V
                break;
            }
            x = lin(ctx, L.out, a, residual(x));
            kernels::MatMulBiFusion f1 = ln(L.ln2_w, L.ln2_b, 1e-5f);
            f1.act = GGML_UNARY_OP_GELU_ERF;
            x = lin(ctx, L.ff2, lin(ctx, L.ff1, x, f1), residual(x));
        }
        if (!p->g.allocate(be_))
            throw std::runtime_error("phonon: ggml prefill alloc failed");
        return p;
    }

    // One launch of the bucket-Rb graph on backend b: the first R rows of this ticket's metadata
    // (acquire_meta()), the rest padding (the pad slot, row 0).
    void launch_prefill(ggml_backend_t b, int Rb, int R) {
        auto& pg = pfs_[Rb];
        if (!pg)
            pg = build_prefill(Rb);
        if (pf_ticket_ > 0)  // launches share graphs across both streams: keep them in order
            ggml_backend_event_wait(b, pf_ev_[(pf_ticket_ - 1) % kPfRing]);
        int32_t* tok = pf_meta(pf_ticket_);
        int32_t* sl = tok + kPfMaxRows;
        int32_t* ps = sl + kPfMaxRows;
        for (int r = R; r < Rb; ++r) {
            tok[r] = 0;
            sl[r] = pad_slot_;
            ps[r] = 0;
        }
        ggml_backend_tensor_set_async(b, pg->tok, tok, 0, (size_t)Rb * sizeof(int32_t));
        ggml_backend_tensor_set_async(b, pg->slots, sl, 0, (size_t)Rb * sizeof(int32_t));
        ggml_backend_tensor_set_async(b, pg->pos, ps, 0, (size_t)Rb * sizeof(int32_t));
        if (ggml_backend_graph_compute_async(b, pg->g.gf) != GGML_STATUS_SUCCESS)
            throw FlowDeviceError("phonon: ggml prefill failed");
        ggml_backend_event_record(pf_ev_[pf_ticket_ % kPfRing], b);
        ++pf_ticket_;
    }

    // Batch buckets: powers of two up to 16, then multiples of 16.
    static int bucket(int n) {
        n = std::max(n, 1);
        if (n <= 16) {
            int b = 1;
            while (b < n) b *= 2;
            return b;
        }
        return (n + 15) / 16 * 16;
    }

    float* in_ptr(int i) {
        return (float*)ggml_backend_buffer_get_base(host_) + (size_t)i * io_floats_;
    }
    float* out_lat(int i) {
        const int B = bucket(n_slots_);
        return in_ptr(i) + (size_t)B * (2 + m_.hparams().ldim);
    }
    float* out_eos(int i) { return out_lat(i) + (size_t)bucket(n_slots_) * m_.hparams().ldim; }

    // Every product of the step and the prefill is batch-invariant (kernels::matmul_bi): the
    // tensor-core GEMM form for Q8_0 weights (it rounds activations to F16); F32 weights take the
    // GEMV form. The LayerNorm/adaLN prologues and the bias/activation/gate/residual epilogues run
    // inside the product.
    static ggml_tensor* lin(
        ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, kernels::MatMulBiFusion f = {}) {
        f.gemm = true;
        return kernels::matmul_bi(ctx, w, x, f);
    }
    static kernels::MatMulBiFusion bias(ggml_tensor* b, int act = -1) {
        kernels::MatMulBiFusion f;
        f.bias = b;
        f.act = act;
        return f;
    }
    static kernels::MatMulBiFusion residual(ggml_tensor* res) {
        kernels::MatMulBiFusion f;
        f.res = res;
        return f;
    }
    // LayerNorm prologue (weights optional)
    static kernels::MatMulBiFusion ln(ggml_tensor* w, ggml_tensor* b, float eps) {
        kernels::MatMulBiFusion f;
        f.layer_norm = true;
        f.ln_w = w;
        f.ln_b = b;
        f.eps = eps;
        return f;
    }

    std::unique_ptr<StepG> build_step(int B) {
        const Hparams& h = m_.hparams();
        const Weights& w = m_.weights();
        const int d = h.d_model, H = h.n_heads, hd = h.head_dim(), C = h.flow_dim;
        const size_t es = sizeof(float);
        auto s = std::make_unique<StepG>();
        s->B = B;
        s->g.init(kMaxNodes);
        ggml_context* ctx = s->g.ctx;
        s->slots = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
        s->pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
        s->noise = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h.ldim, B);
        for (ggml_tensor* t : {s->slots, s->pos, s->noise}) ggml_set_input(t);
        // Voice-table checkpoints: each slot's own input bias (its voice), gathered by slot.
        ggml_tensor* x =
            cond_ ? ggml_add(
                        ctx, lin(ctx, w.input_w, ggml_get_rows(ctx, prev_, s->slots)),
                        ggml_get_rows(ctx, cond_, s->slots))
                  : lin(ctx, w.input_w, ggml_get_rows(ctx, prev_, s->slots), bias(w.input_b));
        for (int l = 0; l < h.n_layers; ++l) {
            const TfLayer& L = w.lm[l];
            ggml_tensor* qkv = lin(ctx, L.qkv, x, ln(L.ln1_w, L.ln1_b, 1e-5f));  // [3d, B]
            auto part = [&](int i) {
                return ggml_view_3d(ctx, qkv, hd, H, B, hd * es, qkv->nb[1], (size_t)i * d * es);
            };
            ggml_tensor* a = kernels::fused_attn_slot(
                ctx, part(0), part(1), part(2), k_[l], v_[l], s->slots, s->pos, inv_freq_,
                1.0f / std::sqrt((float)hd));
            x = lin(ctx, L.out, a, residual(x));
            kernels::MatMulBiFusion f1 = ln(L.ln2_w, L.ln2_b, 1e-5f);
            f1.act = GGML_UNARY_OP_GELU_ERF;
            x = lin(ctx, L.ff2, lin(ctx, L.ff1, x, f1), residual(x));
        }
        // The final LayerNorm feeds two products, so it runs on its own.
        ggml_tensor* hid = ops::layer_norm(ctx, x, w.out_norm_w, w.out_norm_b, 1e-5f);
        s->eos = lin(ctx, w.eos_w, hid, bias(w.eos_b));
        // One-step LSD flow head (as flow_head(), with [C, B] modulation views).
        ggml_tensor* yc = lin(ctx, w.fn_cond_w, hid, bias(w.fn_cond_b, GGML_UNARY_OP_SILU));
        // SiLU(yc) -> adaLN projection; the bias has the modulation's 1 folded in (ada_b_).
        ggml_tensor* ada = lin(ctx, w.fn_ada_w, yc, bias(ada_b_));
        ggml_tensor* xf = lin(ctx, w.fn_in_w, s->noise, bias(w.fn_in_b));
        auto chunk = [&](size_t i) { return ggml_view_2d(ctx, ada, C, B, ada->nb[1], i * C * es); };
        size_t ci = 0;
        for (const ResBlockW& r : w.fn_res) {
            // LayerNorm, x * scale' + shift, the first projection with its bias and SiLU
            kernels::MatMulBiFusion f0 = ln(r.ln_w, r.ln_b, 1e-6f);
            f0.mod_shift = chunk(ci);
            f0.mod_scale = chunk(ci + 1);
            f0.bias = r.mlp0_b;
            f0.act = GGML_UNARY_OP_SILU;
            ggml_tensor* hh = lin(ctx, r.mlp0_w, xf, f0);
            // xf + gate * (mlp2 hh + bias)
            kernels::MatMulBiFusion f2 = bias(r.mlp2_b);
            f2.gate = chunk(ci + 2);
            f2.res = xf;
            xf = lin(ctx, r.mlp2_w, hh, f2);
            ci += 3;
        }
        kernels::MatMulBiFusion ff = ln(nullptr, nullptr, 1e-6f);
        ff.mod_shift = chunk(ci);
        ff.mod_scale = chunk(ci + 1);
        ff.bias = w.fn_final_b;
        if (h.latent_adds_noise())
            ff.res = s->noise;
        s->latent = lin(ctx, w.fn_final_w, xf, ff);
        ggml_set_output(s->latent);
        ggml_set_output(s->eos);
        ggml_build_forward_expand(s->g.gf, s->eos);
        ggml_build_forward_expand(s->g.gf, s->latent);
        ggml_build_forward_expand(s->g.gf, ggml_set_rows(ctx, prev_, s->latent, s->slots));
        if (!s->g.allocate(be_))
            throw std::runtime_error("phonon: ggml flow step alloc failed");
        return s;
    }

    std::unique_ptr<StartG> build_start(
        const std::vector<ggml_tensor*>& k, const std::vector<ggml_tensor*>& v, int rows) {
        const Hparams& h = m_.hparams();
        const int H = h.n_heads, hd = h.head_dim();
        auto s = std::make_unique<StartG>();
        // Per layer, K and V each add a reshape, a view, a cont, a reshape and a set_rows (10),
        // plus idx, pidx, vidx, the bos reshape and its set_rows, and the voice bias gather and
        // set_rows. (8 per layer only fit 6 layers.)
        s->g.init(10 * k.size() + 20);
        ggml_context* ctx = s->g.ctx;
        s->pidx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(s->pidx);
        if (rows > 0) {
            s->idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t)rows * H);
            ggml_set_input(s->idx);
        }
        // The slot caches [hd, cap, H, n_slots + 1] as one list of rows: row j of head h of slot s
        // is row cap * (H * s + h) + j. The source rows [hd, rows, H] are packed head-major and
        // scattered to those rows (the index list).
        for (size_t l = 0; l < k.size() && rows > 0; ++l) {
            for (int kv = 0; kv < 2; ++kv) {
                ggml_tensor* dst = kv ? v_[l] : k_[l];
                const ggml_tensor* src = kv ? v[l] : k[l];
                ggml_tensor* d2 = ggml_reshape_2d(ctx, dst, hd, ggml_nelements(dst) / hd);
                ggml_tensor* s3 = ggml_view_3d(
                    ctx, const_cast<ggml_tensor*>(src), hd, rows, H, src->nb[1], src->nb[2], 0);
                ggml_tensor* s2 = ggml_reshape_2d(ctx, ggml_cont(ctx, s3), hd, (int64_t)rows * H);
                ggml_build_forward_expand(s->g.gf, ggml_set_rows(ctx, d2, s2, s->idx));
            }
        }
        ggml_tensor* bos = ggml_reshape_2d(ctx, m_.weights().bos, h.ldim, 1);
        ggml_build_forward_expand(s->g.gf, ggml_set_rows(ctx, prev_, bos, s->pidx));
        if (cond_) {  // the slot's input bias: its voice's row of voice_cond
            s->vidx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            ggml_set_input(s->vidx);
            ggml_tensor* c = ggml_get_rows(ctx, m_.weights().voice_cond, s->vidx);
            ggml_build_forward_expand(s->g.gf, ggml_set_rows(ctx, cond_, c, s->pidx));
        }
        if (!s->g.allocate(copy_be_))
            throw std::runtime_error("phonon: ggml slot start alloc failed");
        return s;
    }

    // force_bucket > 0: warm-up of that bucket with padding rows only.
    void submit(int n, const int* slot, const int* pos, const float* noise, int force_bucket) {
        if (pending_ >= kDepth)
            throw std::runtime_error("phonon: too many queued steps");
        if (n < 0 || n > n_slots_)
            throw std::runtime_error("phonon: bad step batch");
        const Hparams& h = m_.hparams();
        const int B = force_bucket > 0 ? force_bucket : bucket(n);
        auto& sg = steps_[B];
        if (!sg)
            sg = build_step(B);
        const int i = head_;
        float* in = in_ptr(i);
        int32_t* hs = (int32_t*)in;
        int32_t* hp = hs + B;
        float* hn = in + 2 * (size_t)B;
        for (int b = 0; b < B; ++b) {
            const bool real = b < n;
            hs[b] = real ? slot[b] : pad_slot_;
            hp[b] = real ? pos[b] : 0;
            if (real)
                std::memcpy(
                    hn + (size_t)b * h.ldim, noise + (size_t)b * h.ldim, h.ldim * sizeof(float));
            else
                std::memset(hn + (size_t)b * h.ldim, 0, h.ldim * sizeof(float));
        }
        if (start_pending_) {
            ggml_backend_event_wait(be_, copied_);  // the step reads slots the starts wrote
            start_pending_ = false;
        }
        ggml_backend_tensor_set_async(be_, sg->slots, hs, 0, (size_t)B * sizeof(int32_t));
        ggml_backend_tensor_set_async(be_, sg->pos, hp, 0, (size_t)B * sizeof(int32_t));
        ggml_backend_tensor_set_async(be_, sg->noise, hn, 0, (size_t)B * h.ldim * sizeof(float));
        if (ggml_backend_graph_compute_async(be_, sg->g.gf) != GGML_STATUS_SUCCESS)
            throw FlowDeviceError("phonon: ggml flow step failed");
        ggml_backend_tensor_get_async(
            be_, sg->latent, out_lat(i), 0, (size_t)B * h.ldim * sizeof(float));
        ggml_backend_tensor_get_async(be_, sg->eos, out_eos(i), 0, (size_t)B * sizeof(float));
        ggml_backend_event_record(ev_[i], be_);
        n_[i] = n;
        last_batch_ = n;
        head_ = (head_ + 1) % kDepth;
        ++pending_;
    }

    const Model& m_;
    ggml_tensor* prev_;
    ggml_tensor* cond_;  // [d, slots] per-slot input bias, or null (the model's)
    std::vector<ggml_tensor*> k_, v_;
    int cap_, n_slots_, pad_slot_;
    ggml_backend_t be_ = nullptr;       // steps
    ggml_backend_t copy_be_ = nullptr;  // slot starts
    ggml_backend_t pf_be_ = nullptr;    // batched prefill (batched step only)
    bool owns_backends_ = false;
    int last_batch_ = 0;
    ggml_backend_buffer_t pf_host_ = nullptr;
    ggml_backend_event_t pf_ev_[kPfRing] = {};
    uint64_t pf_ticket_ = 0;         // launches so far; launch t uses pf_ev_[t % kPfRing]
    std::vector<uint64_t> slot_pf_;  // per slot: the ticket of the last prefill that wrote it
    std::map<int, std::unique_ptr<PrefillG>> pfs_;
    ggml_backend_event_t copied_ = nullptr;
    bool start_pending_ = false;
    StateBuffer consts_;
    ggml_tensor* inv_freq_ = nullptr;
    ggml_tensor* ada_b_ = nullptr;
    ggml_backend_buffer_t host_ = nullptr;
    size_t io_floats_ = 0;
    ggml_backend_event_t ev_[kDepth] = {};
    int n_[kDepth] = {};
    int head_ = 0, pending_ = 0;
    std::map<int, std::unique_ptr<StepG>> steps_;
    std::map<std::pair<const ggml_tensor*, int>, std::unique_ptr<StartG>> starts_;
    static constexpr uint64_t kStartRing = 8;
    ggml_backend_buffer_t start_host_ = nullptr;
    size_t start_block_ = 0;  // int32 per ring block
    ggml_backend_event_t start_ev_[kStartRing] = {};
    uint64_t start_n_ = 0;
};

namespace {
// The ggml step graph's slot-cache attention and batch-invariant matmuls are CUDA custom ops:
// CUDA flow backend only.
bool
use_ggml_flow_step(const Model& model, int capacity) {
#if defined(GGML_USE_CUDA)
    if (!model.is_gpu() || !ggml_backend_is_cuda(model.flow_backend()))
        return false;
    // The step's custom ops have no other implementation: check that the backend runs each of
    // its products and the attention at this KV capacity, else use the plain graph.
    const Hparams& h = model.hparams();
    const Weights& w = model.weights();
    const int H = h.n_heads, hd = h.head_dim();
    // per product its input and node, then the attention's ten (with room to spare)
    const size_t n_lin = 4 * w.lm.size() + 6 + 2 * w.fn_res.size();
    ggml_init_params gp = {ggml_tensor_overhead() * (4 * n_lin + 32), nullptr, true};
    ggml_context* ctx = ggml_init(gp);
    if (ctx == nullptr)
        return false;
    ggml_backend_t be = model.flow_backend();
    bool ok = true;
    auto check_lin = [&](ggml_tensor* wt) {
        if (ok && wt) {
            ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, wt->ne[0], 1);
            ok = ggml_backend_supports_op(be, kernels::matmul_bi(ctx, wt, x));
        }
    };
    for (const TfLayer& L : w.lm)
        for (ggml_tensor* wt : {L.qkv, L.out, L.ff1, L.ff2}) check_lin(wt);
    for (ggml_tensor* wt : {w.input_w, w.eos_w, w.fn_cond_w, w.fn_ada_w, w.fn_in_w, w.fn_final_w})
        check_lin(wt);
    for (const ResBlockW& r : w.fn_res)
        for (ggml_tensor* wt : {r.mlp0_w, r.mlp2_w}) check_lin(wt);
    if (ok) {
        auto qkv = [&] { return ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, H, 1); };
        ggml_tensor* kc = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hd, capacity, H);
        ggml_tensor* vc = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, hd, capacity, H);
        ggml_tensor* slots = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ok = ggml_backend_supports_op(
            be,
            kernels::fused_attn_slot(ctx, qkv(), qkv(), qkv(), kc, vc, slots, pos, nullptr, 1.0f));
    }
    ggml_free(ctx);
    if (!ok)
        std::fprintf(
            stderr,
            "phonon: the batched flow step does not support this model or KV "
            "capacity on this GPU; using the plain graph\n");
    return ok;
#else
    (void)model;
    (void)capacity;
    return false;
#endif
}

std::unique_ptr<GgmlFlowStep>
make_ggml_flow_step(
    const Model& m, ggml_tensor* prev, ggml_tensor* cond, const std::vector<ggml_tensor*>& k,
    const std::vector<ggml_tensor*>& v, int capacity, int n_slots, int pad_slot) {
    // The batched step (more than one slot) gets streams of its own.
    return std::make_unique<GgmlFlowStep>(
        m, prev, cond, k, v, capacity, n_slots, pad_slot, n_slots > 1);
}
}  // namespace
#else
// Never created (FlowBatch::create returns null): the ggml step needs patched CUDA ggml.
class GgmlFlowStep {
   public:
    [[noreturn]] static void unavailable() {
        throw std::logic_error("phonon: the ggml flow step needs patched CUDA ggml");
    }
    int slots() const { unavailable(); }
    int pending() const { unavailable(); }
    uint64_t prefill(int, const int*, const int*, const int*, const int32_t* const*) {
        unavailable();
    }
    void prefill_wait(uint64_t) { unavailable(); }
    void start_slot(
        int, const std::vector<ggml_tensor*>&, const std::vector<ggml_tensor*>&, int, int) {
        unavailable();
    }
    void wait_copies() { unavailable(); }
    void submit(int, const int*, const int*, const float*) { unavailable(); }
    int collect(float*, float*) { unavailable(); }
};
#endif

FlowLm::FlowLm(const Model& model, int capacity) : model_(model) {
    const Hparams& h = model.hparams();
    capacity_ = (capacity + kKvAlign - 1) / kKvAlign * kKvAlign;
    state_.init(2 * h.n_layers + 2);
    for (int l = 0; l < h.n_layers; ++l) {
        k_.push_back(
            ggml_new_tensor_3d(state_.ctx, model.kv_type(), h.head_dim(), capacity_, h.n_heads));
        v_.push_back(
            ggml_new_tensor_3d(state_.ctx, model.kv_type(), h.head_dim(), capacity_, h.n_heads));
    }
    prev_ = ggml_new_tensor_1d(state_.ctx, GGML_TYPE_F32, h.ldim);
    if (!model.voice_prompt())
        cond_ = ggml_new_tensor_2d(state_.ctx, GGML_TYPE_F32, h.d_model, 1);
    state_.allocate(model.flow_backend());
    if (cond_)
        set_voice(0);
    bos_.resize(h.ldim);
    ggml_backend_tensor_get(model.weights().bos, bos_.data(), 0, bos_.size() * sizeof(float));
    steps_.resize(capacity_ / kKvAlign);
#if defined(PHONON_GGML_STEP)
    // One stream; padding (warm-up only) runs on its own slot 0, which every sequence start
    // rewrites (prefill, reset_latent).
    if (use_ggml_flow_step(model, capacity_))
        fast_ = make_ggml_flow_step(model, prev_, cond_, k_, v_, capacity_, 1, 0);
#endif
}

FlowLm::~FlowLm() = default;

int
FlowLm::pipeline_depth() const {
#if defined(PHONON_GGML_STEP)
    if (fast_)
        return fast_->slots();
#endif
    return 1;
}

void
FlowLm::submit(int pos, int n_kv, const float* noise) {
#if defined(PHONON_GGML_STEP)
    if (fast_)
        return fast_->submit(pos, noise);
#endif
    sync_noise_.assign(noise, noise + model_.hparams().ldim);
    sync_pos_ = pos;
    sync_n_kv_ = n_kv;
}

float
FlowLm::collect(float* latent) {
#if defined(PHONON_GGML_STEP)
    if (fast_)
        return fast_->collect(latent);
#endif
    return step(sync_pos_, sync_n_kv_, sync_noise_.data(), latent);
}

int
FlowLm::bucket(int needed) const {
    const int n = (std::max(needed, 1) + kKvAlign - 1) / kKvAlign * kKvAlign;
    if (n > capacity_)
        throw std::runtime_error("phonon: sequence exceeds the KV capacity");
    return n;
}

void
FlowLm::reset_latent() {
    ggml_backend_tensor_set(prev_, bos_.data(), 0, bos_.size() * sizeof(float));
}

void
FlowLm::set_voice(int voice) {
    if (!cond_ || voice == cond_voice_)
        return;
    const std::vector<float>& c = model_.voice_condition(voice);
    ggml_backend_tensor_set(cond_, c.data(), 0, ggml_nbytes(cond_));
    cond_voice_ = voice;
}

void
FlowLm::run_prefill(const float* x, const std::vector<int32_t>* tokens, int rows, int pos) {
    if (rows <= 0)
        return;
    const Hparams& h = model_.hparams();
    const int n_kv = bucket(pos + rows);
    Graph g;
    g.init(kMaxNodes);
    ggml_context* ctx = g.ctx;
    AttnInputs in;
    in.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    in.rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, rows);
    in.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, rows);
    ggml_set_input(in.pos);
    ggml_set_input(in.rows);
    ggml_set_input(in.mask);
    ggml_tensor* emb = nullptr;
    ggml_tensor* ids = nullptr;
    if (tokens) {
        ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
        ggml_set_input(ids);
        emb = ggml_get_rows(ctx, model_.weights().text_embd, ids);
    } else {
        emb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h.d_model, rows);
        ggml_set_input(emb);
    }
    backbone(ctx, g.gf, model_, emb, in, k_, v_, n_kv, false);
    if (!g.allocate(model_.flow_backend()))
        throw std::runtime_error("phonon: prefill alloc failed");

    std::vector<int32_t> pos_v(rows);
    std::vector<int64_t> row_v(rows);
    for (int i = 0; i < rows; ++i) {
        pos_v[i] = pos + i;
        row_v[i] = pos + i;
    }
    std::vector<uint16_t> mask;
    fill_causal_mask(mask, n_kv, rows, pos);
    ggml_backend_tensor_set(in.pos, pos_v.data(), 0, ggml_nbytes(in.pos));
    ggml_backend_tensor_set(in.rows, row_v.data(), 0, ggml_nbytes(in.rows));
    ggml_backend_tensor_set(in.mask, mask.data(), 0, ggml_nbytes(in.mask));
    if (tokens) {
        ggml_backend_tensor_set(ids, tokens->data(), 0, ggml_nbytes(ids));
    } else {
        ggml_backend_tensor_set(emb, x, 0, ggml_nbytes(emb));
    }
    if (ggml_backend_graph_compute(model_.flow_backend(), g.gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("phonon: prefill failed");
    }
}

void
FlowLm::prefill_embeddings(const float* x, int rows, int pos) {
    run_prefill(x, nullptr, rows, pos);
}

void
FlowLm::prefill_tokens(const std::vector<int32_t>& tokens, int pos) {
    const int n = (int)tokens.size();
    if (n <= 0)
        return;
    constexpr int kPad = 16;
    const int rows = (n + kPad - 1) / kPad * kPad;
    const int n_kv = bucket(pos + rows);
    auto& slot = prefill_[{rows, n_kv}];
    if (!slot) {
        // Cached only once allocated: after a failure the next call builds it again.
        auto built = std::make_unique<PrefillGraph>();
        PrefillGraph& p = *built;
        p.g.init(kMaxNodes);
        ggml_context* ctx = p.g.ctx;
        p.in.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
        p.in.rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, rows);
        p.in.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, rows);
        p.ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
        for (ggml_tensor* t : {p.in.pos, p.in.rows, p.in.mask, p.ids}) ggml_set_input(t);
        ggml_tensor* emb = ggml_get_rows(ctx, model_.weights().text_embd, p.ids);
        backbone(ctx, p.g.gf, model_, emb, p.in, k_, v_, n_kv, false);
        if (!p.g.allocate(model_.flow_backend()))
            throw std::runtime_error("phonon: prefill alloc failed");
        p.ids_host.resize(rows);
        p.pos_host.resize(rows);
        p.rows_host.resize(rows);
        slot = std::move(built);
    }
    PrefillGraph& p = *slot;
    for (int i = 0; i < rows; ++i) {
        p.ids_host[i] = i < n ? tokens[i] : tokens[n - 1];
        p.pos_host[i] = pos + i;
        p.rows_host[i] = pos + i;
    }
    fill_causal_mask(p.mask, n_kv, rows, pos);
    ggml_backend_t be = model_.flow_backend();
    ggml_backend_tensor_set_async(be, p.ids, p.ids_host.data(), 0, ggml_nbytes(p.ids));
    ggml_backend_tensor_set_async(be, p.in.pos, p.pos_host.data(), 0, ggml_nbytes(p.in.pos));
    ggml_backend_tensor_set_async(be, p.in.rows, p.rows_host.data(), 0, ggml_nbytes(p.in.rows));
    ggml_backend_tensor_set_async(be, p.in.mask, p.mask.data(), 0, ggml_nbytes(p.in.mask));
    if (ggml_backend_graph_compute(be, p.g.gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("phonon: prefill failed");
    }
}

float
FlowLm::step(int pos, int n_kv, const float* noise, float* latent) {
#if defined(PHONON_GGML_STEP)
    if (fast_)
        return fast_->step(pos, noise, latent);
#endif
    const Hparams& h = model_.hparams();
    auto& slot = steps_.at(n_kv / kKvAlign - 1);
    if (!slot) {
        auto built = std::make_unique<StepGraph>();  // cached only once allocated
        StepGraph& s = *built;
        s.n_kv = n_kv;
        s.g.init(kMaxNodes);
        ggml_context* ctx = s.g.ctx;
        s.in.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        s.in.rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        s.in.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, 1);
        s.noise = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, h.ldim);
        s.noise_host.resize(h.ldim);
        for (ggml_tensor* t : {s.in.pos, s.in.rows, s.in.mask, s.noise}) ggml_set_input(t);
        const Weights& w = model_.weights();
        ggml_tensor* x = ops::linear(
            ctx, w.input_w, ggml_reshape_2d(ctx, prev_, h.ldim, 1), cond_ ? cond_ : w.input_b);
        x = backbone(ctx, s.g.gf, model_, x, s.in, k_, v_, n_kv, true);
        ggml_tensor* hid = ops::layer_norm(ctx, x, w.out_norm_w, w.out_norm_b, 1e-5f);
        s.eos = ops::linear(ctx, w.eos_w, hid, w.eos_b);
        s.latent = flow_head(ctx, model_, hid, ggml_reshape_2d(ctx, s.noise, h.ldim, 1));
        ggml_set_output(s.eos);
        ggml_set_output(s.latent);
        ggml_build_forward_expand(s.g.gf, s.eos);
        ggml_build_forward_expand(s.g.gf, ggml_cpy(ctx, s.latent, prev_));
        if (!s.g.allocate(model_.flow_backend()))
            throw std::runtime_error("phonon: step alloc failed");
        slot = std::move(built);
    }
    StepGraph& s = *slot;
    ggml_backend_t be = model_.flow_backend();
    // All inputs go up and the outputs come back asynchronously on the backend's stream, so a
    // step costs one host synchronization.
    s.p32 = pos;
    s.p64 = pos;
    fill_causal_mask(s.mask, n_kv, 1, pos);
    std::memcpy(s.noise_host.data(), noise, s.noise_host.size() * sizeof(float));
    ggml_backend_tensor_set_async(be, s.in.pos, &s.p32, 0, sizeof(s.p32));
    ggml_backend_tensor_set_async(be, s.in.rows, &s.p64, 0, sizeof(s.p64));
    ggml_backend_tensor_set_async(be, s.in.mask, s.mask.data(), 0, ggml_nbytes(s.in.mask));
    ggml_backend_tensor_set_async(be, s.noise, s.noise_host.data(), 0, ggml_nbytes(s.noise));
    if (ggml_backend_graph_compute_async(be, s.g.gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("phonon: step failed");
    }
    float eos = 0.0f;
    ggml_backend_tensor_get_async(be, s.latent, latent, 0, (size_t)h.ldim * sizeof(float));
    ggml_backend_tensor_get_async(be, s.eos, &eos, 0, sizeof(float));
    ggml_backend_synchronize(be);
    return eos;
}


FlowBatch::FlowBatch(const Model& model) : model_(model) {}

std::unique_ptr<FlowBatch>
FlowBatch::create(const Model& model, int capacity, int n_slots) {
#if defined(PHONON_CUDA_STEP) && defined(NEMO_SPEECH_GGML_PATCHED)
    if (!model.is_gpu() || n_slots < 1 ||
        !use_ggml_flow_step(model, (capacity + kKvAlign - 1) / kKvAlign * kKvAlign))
        return nullptr;
    const Hparams& h = model.hparams();
    std::unique_ptr<FlowBatch> fb(new FlowBatch(model));
    fb->capacity_ = (capacity + kKvAlign - 1) / kKvAlign * kKvAlign;
    fb->n_slots_ = n_slots;
    // The step pads its batch on one extra slot.
    const int alloc_slots = n_slots + 1;
    fb->state_.init(2 * h.n_layers + 2);
    for (int l = 0; l < h.n_layers; ++l) {
        fb->k_.push_back(ggml_new_tensor_4d(
            fb->state_.ctx, model.kv_type(), h.head_dim(), fb->capacity_, h.n_heads, alloc_slots));
        fb->v_.push_back(ggml_new_tensor_4d(
            fb->state_.ctx, model.kv_type(), h.head_dim(), fb->capacity_, h.n_heads, alloc_slots));
    }
    fb->prev_ = ggml_new_tensor_2d(fb->state_.ctx, GGML_TYPE_F32, h.ldim, alloc_slots);
    if (!model.voice_prompt())
        fb->cond_ = ggml_new_tensor_2d(fb->state_.ctx, GGML_TYPE_F32, h.d_model, alloc_slots);
    fb->state_.allocate(model.flow_backend());
    fb->state_.clear();
    fb->step_ = make_ggml_flow_step(
        model, fb->prev_, fb->cond_, fb->k_, fb->v_, fb->capacity_, n_slots, n_slots);
    return fb;
#else
    // In-flight batching needs the CUDA custom ops of kernels/cuda (batch-invariant matmul, slot
    // attention), which need the patched ggml.
    (void)model;
    (void)capacity;
    (void)n_slots;
    return nullptr;
#endif
}

FlowBatch::~FlowBatch() = default;

int
FlowBatch::pipeline_depth() const {
    return step_->slots();
}

int
FlowBatch::pending() const {
    return step_->pending();
}

uint64_t
FlowBatch::prefill(
    int n_seq, const int* slot, const int* pos0, const int* n_tok, const int32_t* const* tokens) {
    return step_->prefill(n_seq, slot, pos0, n_tok, tokens);
}

void
FlowBatch::prefill_wait(uint64_t ticket) {
    step_->prefill_wait(ticket);
}

void
FlowBatch::start(int slot, const FlowLm& staging, int rows, int voice) {
    step_->start_slot(slot, staging.k_cache(), staging.v_cache(), rows, voice);
}

void
FlowBatch::start(
    int slot, const std::vector<ggml_tensor*>& k, const std::vector<ggml_tensor*>& v, int rows,
    int voice) {
    step_->start_slot(slot, k, v, rows, voice);
}

void
FlowBatch::wait_staging() {
    step_->wait_copies();
}

void
FlowBatch::submit(int n, const int* slot, const int* pos, const float* noise) {
    step_->submit(n, slot, pos, noise);
}

int
FlowBatch::collect(float* latents, float* eos) {
    return step_->collect(latents, eos);
}

size_t
FlowBatch::state_bytes() const {
    return state_.buffer ? ggml_backend_buffer_get_size(state_.buffer) : 0;
}

}  // namespace nemo_speech::tts::phonon
