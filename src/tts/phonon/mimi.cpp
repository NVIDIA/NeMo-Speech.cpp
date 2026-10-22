// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Streaming Mimi decoder: latent -> 1x1 projection -> depthwise ConvTranspose upsample ->
// windowed transformer -> SEANet (ELU, transposed convs, residual causal convs) -> PCM.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "phonon/model.h"
#include "phonon/ops.h"

namespace nemo_speech::tts::phonon {

namespace {
constexpr int kKvAlign = 256;
constexpr int kMaxNodes = 4096;
}  // namespace

struct MimiDecoder::DecodeGraph {
    int frames = 0;
    int steps = 0;  // transformer steps = frames * upsample stride
    Graph g;
    ggml_tensor* latents = nullptr;  // F32 [ldim, frames]
    ggml_tensor* pos = nullptr;      // I32 [steps]
    ggml_tensor* rows = nullptr;     // I64 [steps] ring slots this call writes
    ggml_tensor* mask = nullptr;     // F16 [ring, steps]
    ggml_tensor* pcm = nullptr;      // F32 [frames * frame_samples]
    std::vector<uint16_t> mask_host;
    std::vector<int32_t> pos_host;
    std::vector<int64_t> rows_host;
};

MimiDecoder::MimiDecoder(const Model& model) : model_(model) {
    const Hparams& h = model.hparams();
    const Weights& w = model.weights();
    const int C = h.mimi_dim, hd = C / h.tf_heads;
    // Keys are stored post-RoPE in a ring; attention order does not matter, so the window is a
    // mask over ring slots and nothing is ever shifted or copied.
    ring_ = (h.tf_context + kMaxBatch * h.upsample_stride + kKvAlign - 1) / kKvAlign * kKvAlign;
    ring_step_.assign(ring_, -1);
    state_.init(64);
    for (int l = 0; l < h.tf_layers; ++l) {
        cache_k_.push_back(ggml_new_tensor_3d(state_.ctx, GGML_TYPE_F32, hd, ring_, h.tf_heads));
        cache_v_.push_back(ggml_new_tensor_3d(state_.ctx, GGML_TYPE_F32, hd, ring_, h.tf_heads));
    }
    up_partial_ = ggml_new_tensor_1d(state_.ctx, GGML_TYPE_F32, (int64_t)h.upsample_stride * C);
    init_prev_ = ggml_new_tensor_2d(state_.ctx, GGML_TYPE_F32, w.dec_init.cin, w.dec_init.k - 1);
    for (const SeanetStage& st : w.dec_stages) {
        stage_partial_.push_back(
            ggml_new_tensor_1d(state_.ctx, GGML_TYPE_F32, (int64_t)st.up.stride * st.up.cout));
        stage_prev_.push_back(ggml_new_tensor_2d(state_.ctx, GGML_TYPE_F32, st.r1.cin, st.r1.k - 1));
    }
    final_prev_ = ggml_new_tensor_2d(state_.ctx, GGML_TYPE_F32, w.dec_final.cin, w.dec_final.k - 1);
    state_.allocate(model.codec_backend());
    graphs_.resize(kMaxBatch + 1);
}

MimiDecoder::~MimiDecoder() = default;

void
MimiDecoder::reset() {
    state_.clear();
    steps_done_ = 0;
    ring_head_ = 0;
    std::fill(ring_step_.begin(), ring_step_.end(), -1);
}

MimiDecoder::DecodeGraph&
MimiDecoder::graph_for(int frames) {
    auto& slot = graphs_.at(frames);
    if (slot) return *slot;
    slot = std::make_unique<DecodeGraph>();
    DecodeGraph& dg = *slot;
    const Hparams& h = model_.hparams();
    const Weights& w = model_.weights();
    const int C = h.mimi_dim, H = h.tf_heads, hd = C / H;
    const int S = h.upsample_stride;
    dg.frames = frames;
    dg.steps = frames * S;
    const int T = dg.steps;
    dg.g.init(kMaxNodes);
    ggml_context* ctx = dg.g.ctx;
    ggml_cgraph* gf = dg.g.gf;
    dg.latents = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h.ldim, frames);
    dg.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    dg.rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, T);
    dg.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ring_, T);
    for (ggml_tensor* t : {dg.latents, dg.pos, dg.rows, dg.mask}) ggml_set_input(t);
    std::vector<ggml_tensor*> writes;

    // Latent (de-normalization folded) -> [C, frames] -> depthwise ConvTranspose (k=2S, stride S).
    ggml_tensor* x = ops::linear(ctx, w.mm_qproj_w, dg.latents, w.mm_qproj_b);
    ggml_tensor* x3 = ggml_reshape_3d(ctx, x, C, 1, frames);
    ggml_tensor* rep = ggml_repeat(ctx, x3, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 2 * S, frames));
    ggml_tensor* z = ggml_reshape_2d(ctx, ggml_mul(ctx, rep, ggml_reshape_3d(ctx, w.mm_up_w, C, 2 * S, 1)), 2 * S * C, frames);
    ggml_tensor* new_partial = nullptr;
    x = ops::conv_transpose(ctx, z, nullptr, S, C, up_partial_, &new_partial);  // [C, T]
    writes.push_back(ggml_cpy(ctx, new_partial, up_partial_));

    // Windowed transformer over the KV ring (the window is in the mask).
    const size_t es = sizeof(float);
    for (int l = 0; l < h.tf_layers; ++l) {
        const TfLayer& L = w.mm_tf[l];
        ggml_tensor* y = ops::layer_norm(ctx, x, L.ln1_w, L.ln1_b, 1e-5f);
        ggml_tensor* qkv = ggml_mul_mat(ctx, L.qkv, y);  // [3C, T]
        ggml_tensor* q = ggml_view_3d(ctx, qkv, hd, H, T, hd * es, qkv->nb[1], 0);
        ggml_tensor* k = ggml_view_3d(ctx, qkv, hd, H, T, hd * es, qkv->nb[1], (size_t)C * es);
        ggml_tensor* v = ggml_view_3d(ctx, qkv, hd, H, T, hd * es, qkv->nb[1], (size_t)2 * C * es);
        q = ops::rope(ctx, q, dg.pos, hd, h.tf_max_period);
        k = ops::rope(ctx, k, dg.pos, hd, h.tf_max_period);
        ggml_tensor* kw = ggml_set_rows(ctx, cache_k_[l], ggml_permute(ctx, k, 0, 2, 1, 3), dg.rows);
        ggml_tensor* vw = ggml_set_rows(ctx, cache_v_[l], ggml_permute(ctx, v, 0, 2, 1, 3), dg.rows);
        ggml_tensor* K = ggml_view_3d(ctx, kw, hd, ring_, H, cache_k_[l]->nb[1], cache_k_[l]->nb[2], 0);
        ggml_tensor* V = ggml_view_3d(ctx, vw, hd, ring_, H, cache_v_[l]->nb[1], cache_v_[l]->nb[2], 0);
        ggml_tensor* a = ggml_flash_attn_ext(
            ctx, ggml_permute(ctx, q, 0, 2, 1, 3), K, V, dg.mask, 1.0f / std::sqrt((float)hd), 0.0f,
            0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        a = ggml_reshape_2d(ctx, a, C, T);
        x = ggml_add(ctx, x, ggml_mul(ctx, ggml_mul_mat(ctx, L.out, a), L.ls1));
        y = ops::layer_norm(ctx, x, L.ln2_w, L.ln2_b, 1e-5f);
        y = ggml_mul_mat(ctx, L.ff2, ggml_gelu_erf(ctx, ggml_mul_mat(ctx, L.ff1, y)));
        x = ggml_add(ctx, x, ggml_mul(ctx, y, L.ls2));
    }

    // SEANet decoder.
    ggml_tensor* prev = nullptr;
    x = ops::causal_conv(ctx, w.dec_init, x, init_prev_, &prev);
    writes.push_back(ggml_cpy(ctx, prev, init_prev_));
    for (size_t s = 0; s < w.dec_stages.size(); ++s) {
        const SeanetStage& st = w.dec_stages[s];
        ggml_tensor* zz = ggml_mul_mat(ctx, st.up.w, ggml_elu(ctx, x));  // [2*s*Cout, Tin]
        x = ops::conv_transpose(ctx, zz, st.up.b, st.up.stride, st.up.cout, stage_partial_[s], &new_partial);
        writes.push_back(ggml_cpy(ctx, new_partial, stage_partial_[s]));
        ggml_tensor* r = ops::causal_conv(ctx, st.r1, ggml_elu(ctx, x), stage_prev_[s], &prev);
        writes.push_back(ggml_cpy(ctx, prev, stage_prev_[s]));
        r = ops::causal_conv(ctx, st.r2, ggml_elu(ctx, r), nullptr, nullptr);
        x = ggml_add(ctx, x, r);
    }
    x = ops::causal_conv_mono(ctx, w.dec_final, ggml_elu(ctx, x), final_prev_, &prev);
    writes.push_back(ggml_cpy(ctx, prev, final_prev_));
    dg.pcm = ggml_reshape_1d(ctx, x, ggml_nelements(x));
    ggml_set_output(dg.pcm);
    ggml_build_forward_expand(gf, dg.pcm);
    for (ggml_tensor* t : writes) ggml_build_forward_expand(gf, t);
    if (!dg.g.allocate(model_.codec_backend())) throw std::runtime_error("phonon: Mimi alloc failed");
    dg.mask_host.resize((size_t)ring_ * T);
    dg.pos_host.resize(T);
    dg.rows_host.resize(T);
    return dg;
}

void
MimiDecoder::decode(const float* latents, int frames, float* pcm) {
    if (frames <= 0 || frames > kMaxBatch) throw std::runtime_error("phonon: bad Mimi batch");
    const Hparams& h = model_.hparams();
    DecodeGraph& dg = graph_for(frames);
    const int T = dg.steps, ctxlen = h.tf_context;
    for (int t = 0; t < T; ++t) {
        const int slot = (ring_head_ + t) % ring_;
        dg.rows_host[t] = slot;
        dg.pos_host[t] = (int32_t)(steps_done_ + t);
        ring_step_[slot] = steps_done_ + t;
    }
    ring_head_ = (ring_head_ + T) % ring_;
    // Query step q sees the steps in [q - ctxlen, q] (the reference trims its cache to ctxlen
    // after attention, so ctxlen + 1 keys are visible).
    const uint16_t zero = ops::f16(0.0f), ninf = ops::f16(-INFINITY);
    for (int t = 0; t < T; ++t) {
        uint16_t* row = dg.mask_host.data() + (size_t)t * ring_;
        const int64_t q = steps_done_ + t;
        for (int j = 0; j < ring_; ++j) {
            const int64_t s = ring_step_[j];
            row[j] = (s >= 0 && s <= q && s >= q - ctxlen) ? zero : ninf;
        }
    }
    ggml_backend_tensor_set(dg.latents, latents, 0, ggml_nbytes(dg.latents));
    ggml_backend_tensor_set(dg.pos, dg.pos_host.data(), 0, ggml_nbytes(dg.pos));
    ggml_backend_tensor_set(dg.rows, dg.rows_host.data(), 0, ggml_nbytes(dg.rows));
    ggml_backend_tensor_set(dg.mask, dg.mask_host.data(), 0, ggml_nbytes(dg.mask));
    if (ggml_backend_graph_compute(model_.codec_backend(), dg.g.gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("phonon: Mimi decode failed");
    }
    ggml_backend_tensor_get(dg.pcm, pcm, 0, ggml_nbytes(dg.pcm));
    steps_done_ += T;
}

}  // namespace nemo_speech::tts::phonon
