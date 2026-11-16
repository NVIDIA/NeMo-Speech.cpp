// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Flow LM: KV-cache prefill (voice prompt, text tokens) and the per-frame sampling step
// (backbone + EOS logit + one-step flow-matching head).
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "phonon/model.h"
#include "phonon/ops.h"
#if defined(PHONON_CUDA_STEP)
#include "phonon/flow_step_cuda.h"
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

// One-step LSD flow head: latent = noise + flow_net(h, s=0, t=1, noise).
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
    return ggml_add(ctx, noise, out);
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

FlowLm::FlowLm(const Model& model, int capacity) : model_(model) {
    const Hparams& h = model.hparams();
    capacity_ = (capacity + kKvAlign - 1) / kKvAlign * kKvAlign;
    state_.init(2 * h.n_layers + 1);
    for (int l = 0; l < h.n_layers; ++l) {
        k_.push_back(
            ggml_new_tensor_3d(state_.ctx, model.kv_type(), h.head_dim(), capacity_, h.n_heads));
        v_.push_back(
            ggml_new_tensor_3d(state_.ctx, model.kv_type(), h.head_dim(), capacity_, h.n_heads));
    }
    prev_ = ggml_new_tensor_1d(state_.ctx, GGML_TYPE_F32, h.ldim);
    state_.allocate(model.flow_backend());
    bos_.resize(h.ldim);
    ggml_backend_tensor_get(model.weights().bos, bos_.data(), 0, bos_.size() * sizeof(float));
    steps_.resize(capacity_ / kKvAlign);
#if defined(PHONON_CUDA_STEP)
    fast_ = make_cuda_flow_step(model, prev_, k_, v_, capacity_);
#endif
}

FlowLm::~FlowLm() = default;

int
FlowLm::pipeline_depth() const {
#if defined(PHONON_CUDA_STEP)
    if (fast_)
        return fast_->slots();
#endif
    return 1;
}

void
FlowLm::submit(int pos, int n_kv, const float* noise) {
#if defined(PHONON_CUDA_STEP)
    if (fast_)
        return fast_->submit(pos, noise);
#endif
    sync_noise_.assign(noise, noise + model_.hparams().ldim);
    sync_pos_ = pos;
    sync_n_kv_ = n_kv;
}

float
FlowLm::collect(float* latent) {
#if defined(PHONON_CUDA_STEP)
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
        slot = std::make_unique<PrefillGraph>();
        PrefillGraph& p = *slot;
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
#if defined(PHONON_CUDA_STEP)
    if (fast_)
        return fast_->step(pos, noise, latent);
#endif
    const Hparams& h = model_.hparams();
    auto& slot = steps_.at(n_kv / kKvAlign - 1);
    if (!slot) {
        slot = std::make_unique<StepGraph>();
        StepGraph& s = *slot;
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
        ggml_tensor* x =
            ops::linear(ctx, w.input_w, ggml_reshape_2d(ctx, prev_, h.ldim, 1), w.input_b);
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
#if defined(PHONON_CUDA_STEP)
    if (!model.is_gpu() || n_slots < 1)
        return nullptr;
    const Hparams& h = model.hparams();
    std::unique_ptr<FlowBatch> fb(new FlowBatch(model));
    fb->capacity_ = (capacity + kKvAlign - 1) / kKvAlign * kKvAlign;
    fb->n_slots_ = n_slots;
    fb->state_.init(2 * h.n_layers + 1);
    for (int l = 0; l < h.n_layers; ++l) {
        fb->k_.push_back(ggml_new_tensor_4d(
            fb->state_.ctx, model.kv_type(), h.head_dim(), fb->capacity_, h.n_heads, n_slots));
        fb->v_.push_back(ggml_new_tensor_4d(
            fb->state_.ctx, model.kv_type(), h.head_dim(), fb->capacity_, h.n_heads, n_slots));
    }
    fb->prev_ = ggml_new_tensor_2d(fb->state_.ctx, GGML_TYPE_F32, h.ldim, n_slots);
    fb->state_.allocate(model.flow_backend());
    fb->step_ =
        make_cuda_flow_step(model, fb->prev_, fb->k_, fb->v_, fb->capacity_, n_slots, n_slots);
    if (!fb->step_)
        return nullptr;
    return fb;
#else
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

bool
FlowBatch::can_prefill() const {
    return step_->can_prefill();
}

uint64_t
FlowBatch::prefill(
    int n_seq, const int* slot, const int* pos0, const int* n_tok, const int32_t* const* tokens) {
    return step_->prefill(n_seq, slot, pos0, n_tok, tokens);
}

bool
FlowBatch::prefill_skip_mode() const {
    return step_->prefill_skip_mode();
}

bool
FlowBatch::prefill_done(uint64_t ticket) {
    return step_->prefill_done(ticket);
}

void
FlowBatch::prefill_wait(uint64_t ticket) {
    step_->prefill_wait(ticket);
}

void
FlowBatch::start(int slot, const FlowLm& staging, int rows) {
    step_->start_slot(slot, staging.k_cache(), staging.v_cache(), rows);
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
