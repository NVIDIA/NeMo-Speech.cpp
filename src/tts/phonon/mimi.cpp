// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Streaming Mimi decoder: latent -> 1x1 projection -> depthwise ConvTranspose upsample ->
// windowed transformer (with input/output projections when its width differs from the codec's
// and the SEANet's) -> SEANet (ELU, transposed convs, residual causal convs) -> PCM.
//
// Batched decoding (n_slots > 1) runs the same network over [C, T, B] activations of B streams.
// Each stream's conv/convtr state is gathered from its slot of an [elements, slots] arena with
// get_rows and scattered back with set_rows; transformer keys/values are written to the stream's
// plane of a [hd, ring, H, slots] arena and the B planes are gathered for attention, with a
// per-stream window mask.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <stdexcept>

#include "phonon/model.h"
// The MimiSeanetCuda interface is plain C++; CPU builds never create one.
#include "phonon/mimi_cuda.h"
#include "phonon/ops.h"
#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif

namespace nemo_speech::tts::phonon {

namespace {
constexpr int kKvAlign = 256;
constexpr int kMaxNodes = 4096;

// The raw CUDA decoder and the CUDA-only graph shortcuts need a CUDA codec backend: is_gpu() is
// also true for another GPU backend (Vulkan, in a build with both).
bool
codec_on_cuda(const Model& model) {
#if defined(GGML_USE_CUDA)
    return model.is_gpu() && ggml_backend_is_cuda(model.codec_backend());
#else
    (void)model;
    return false;
#endif
}

int
pow2_at_least(int n) {
    int p = 1;
    while (p < n) p *= 2;
    return p;
}

// Adds two contiguous tensors of the same shape as flat vectors (ggml's broadcast kernel is slow on
// the short channel rows of the late SEANet stages).
ggml_tensor*
add_flat(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b) {
    ggml_tensor* y = ggml_add(
        ctx, ggml_reshape_1d(ctx, a, ggml_nelements(a)),
        ggml_reshape_1d(ctx, b, ggml_nelements(b)));
    return ggml_reshape_3d(ctx, y, a->ne[0], a->ne[1], a->ne[2]);
}

// Batched causal conv (stride 1) over x [Cin, T, B] with the K-1 frame history of each stream in
// `prev` [Cin, K-1, B]. Returns y [Cout, T, B] and, in new_prev, the history to write back
// (contiguous [Cin * (K-1), B]).
//
// Each tap k is one GEMM over all padded frames of all streams, Y_k [Cout, Tp * B] (Tp = T + K-1);
// y[:, t, b] = sum_k Y_k[:, b * Tp + t + k], so the taps are summed as flat shifted views and the
// T valid frames of each stream are picked out once, together with the bias. A single output
// channel (the last conv) takes all taps in one matrix-vector pass over x and skips the padded
// copy: the history's contribution comes from a small separate product.
ggml_tensor*
causal_conv_b(
    ggml_context* ctx, const ConvW& c, ggml_tensor* x, ggml_tensor* prev, ggml_tensor** new_prev) {
    const int64_t T = x->ne[1], B = x->ne[2];
    const size_t es = sizeof(float);
    if (c.k == 1) {
        ggml_tensor* w = ggml_view_2d(ctx, c.w, c.cin, c.cout, c.w->nb[1], 0);
        ggml_tensor* y =
            ggml_add(ctx, ggml_mul_mat(ctx, w, ggml_reshape_2d(ctx, x, c.cin, T * B)), c.b);
        return ggml_reshape_3d(ctx, y, c.cout, T, B);
    }
    const int64_t K = c.k, Tp = T + K - 1;
    if (c.cout == 1) {
        ggml_tensor* w = c.w->type == GGML_TYPE_F32 ? c.w : ggml_cast(ctx, c.w, GGML_TYPE_F32);
        ggml_tensor* taps = ggml_view_2d(ctx, w, c.cin, K, w->nb[2], 0);  // [Cin, K]
        // Z [Tp, B, K]: tap k's response at every padded frame.
        ggml_tensor* zx =
            ggml_mul_mat(ctx, ggml_reshape_2d(ctx, x, c.cin, T * B), taps);  // [T*B, K]
        ggml_tensor* zp = ggml_mul_mat(
            ctx, ggml_reshape_2d(ctx, prev, c.cin, (K - 1) * B), taps);  // [(K-1)*B, K]
        ggml_tensor* z = ggml_concat(
            ctx, ggml_reshape_3d(ctx, zp, K - 1, B, K), ggml_reshape_3d(ctx, zx, T, B, K), 0);
        ggml_tensor* acc = nullptr;
        for (int k = 0; k < K; ++k) {
            ggml_tensor* v =
                ggml_view_1d(ctx, z, Tp * B - (K - 1), (size_t)k * z->nb[2] + (size_t)k * es);
            acc = acc ? ggml_add(ctx, acc, v) : v;
        }
        ggml_tensor* y =
            ggml_add(ctx, ggml_view_2d(ctx, acc, T, B, (size_t)Tp * es, 0), c.b);  // [T, B]
        ggml_tensor* np = ggml_view_3d(
            ctx, x, c.cin, K - 1, B, x->nb[1], x->nb[2], (size_t)(T - K + 1) * x->nb[1]);
        *new_prev = ggml_reshape_2d(ctx, ggml_cont(ctx, np), (int64_t)c.cin * (K - 1), B);
        return ggml_reshape_3d(ctx, y, 1, T, B);
    }
    ggml_tensor* xp = ggml_concat(ctx, prev, x, 1);  // [Cin, Tp, B]
    ggml_tensor* np =
        ggml_view_3d(ctx, xp, c.cin, K - 1, B, xp->nb[1], xp->nb[2], (size_t)T * xp->nb[1]);
    *new_prev = ggml_reshape_2d(ctx, ggml_cont(ctx, np), (int64_t)c.cin * (K - 1), B);
    ggml_tensor* x2 = ggml_reshape_2d(ctx, xp, c.cin, Tp * B);
    const int64_t n = (int64_t)c.cout * (Tp * B - (K - 1));
    ggml_tensor* acc = nullptr;
    for (int k = 0; k < K; ++k) {
        ggml_tensor* wk = ggml_view_2d(ctx, c.w, c.cin, c.cout, c.w->nb[1], (size_t)k * c.w->nb[2]);
        ggml_tensor* yk = ggml_mul_mat(ctx, wk, x2);  // [Cout, Tp*B]
        ggml_tensor* v = ggml_view_1d(ctx, yk, n, (size_t)k * c.cout * es);
        acc = acc ? ggml_add(ctx, acc, v) : v;
    }
    ggml_tensor* y =
        ggml_view_3d(ctx, acc, c.cout, T, B, (size_t)c.cout * es, (size_t)c.cout * Tp * es, 0);
    return ggml_add(ctx, y, c.b);
}

// Batched transposed conv (kernel 2*stride): z [2*s*Cout, T, B], carry [s*Cout, 1, B]. Returns
// y [Cout, s*T, B] and the new carry (contiguous [s*Cout, B]). The bias is added before the
// [s*Cout, T] -> [Cout, s*T] reshape, as s repeats over the wider rows.
ggml_tensor*
conv_transpose_b(
    ggml_context* ctx, ggml_tensor* z, ggml_tensor* b, int stride, int cout, ggml_tensor* carry,
    ggml_tensor** new_carry) {
    const int64_t T = z->ne[1], B = z->ne[2];
    const int64_t half = (int64_t)stride * cout;
    const size_t es = ggml_element_size(z);
    ggml_tensor* first = ggml_view_3d(ctx, z, half, T, B, z->nb[1], z->nb[2], 0);
    ggml_tensor* shifted = carry;
    if (T > 1) {
        ggml_tensor* head =
            ggml_view_3d(ctx, z, half, T - 1, B, z->nb[1], z->nb[2], (size_t)half * es);
        shifted = ggml_concat(ctx, carry, head, 1);
    }
    ggml_tensor* y = ggml_add(ctx, first, shifted);  // [s*Cout, T, B], contiguous
    if (b) {
        ggml_tensor* rep = ggml_repeat(
            ctx, ggml_reshape_2d(ctx, b, cout, 1),
            ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cout, stride));
        y = ggml_add(ctx, y, ggml_reshape_1d(ctx, rep, half));
    }
    ggml_tensor* nc = ggml_view_3d(
        ctx, z, half, 1, B, z->nb[1], z->nb[2], (size_t)(T - 1) * z->nb[1] + (size_t)half * es);
    *new_carry = ggml_reshape_2d(ctx, ggml_cont(ctx, nc), half, B);
    return ggml_reshape_3d(ctx, y, cout, (int64_t)stride * T, B);
}

// Gathers the state of the batch's slots from an [elements, slots] arena as [d0, d1, B].
ggml_tensor*
gather(ggml_context* ctx, ggml_tensor* arena, ggml_tensor* slots, int64_t d0, int64_t d1) {
    ggml_tensor* g = ggml_get_rows(ctx, arena, slots);  // [elements, B]
    return ggml_reshape_3d(ctx, g, d0, d1, slots->ne[0]);
}

// ggml_get_rows always declares an F32 result. The CUDA kernel dispatches on the destination
// type and gathers F16 rows as F16, so retype the node before it is allocated: an F16 KV arena is
// then gathered without a conversion, and flash-attention takes it as is. CUDA backend only.
ggml_tensor*
get_rows_f16(ggml_context* ctx, ggml_tensor* a, ggml_tensor* rows) {
    ggml_tensor* r = ggml_get_rows(ctx, a, rows);
    r->type = GGML_TYPE_F16;
    r->nb[0] = ggml_type_size(GGML_TYPE_F16);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) r->nb[i] = r->nb[i - 1] * r->ne[i - 1];
    return r;
}
// F16 [K * Cin, Cout] tensor for a conv weight w [Cin, Cout, K] (element k * Cin + ci of row co),
// the layout ggml_conv1d_stream reads.
ggml_tensor*
packed_conv_tensor(ggml_context* ctx, int cin, int cout, int k) {
    return ggml_new_tensor_2d(ctx, GGML_TYPE_F16, (int64_t)k * cin, cout);
}

// True when the codec backend runs the streaming conv ops (patched CUDA ggml) for every SEANet
// conv of this model, with B streams of T steps. PHONON_MIMI_SEANET_FUSED=0 turns them off.
bool
seanet_fused_supported(const Model& model, int T, int B, int n_arena) {
#if defined(NEMO_SPEECH_GGML_PATCHED)
    const char* e = std::getenv("PHONON_MIMI_SEANET_FUSED");
    if ((e && std::atoi(e) == 0) || !model.is_gpu())
        return false;
    const Weights& w = model.weights();
    auto f32_or_f16 = [](const ggml_tensor* t) {
        return t && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) && ggml_is_contiguous(t);
    };
    ggml_init_params ip = {ggml_tensor_overhead() * 256, nullptr, true};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* sl = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    bool ok = true;
    auto conv = [&](const ConvW& c, int steps, ggml_type xt, int act, int act_out, ggml_type ot,
                    bool res) {
        ok = ok && f32_or_f16(c.w) && (!c.b || c.b->type == GGML_TYPE_F32);
        if (!ok)
            return;
        ggml_tensor* x = ggml_new_tensor_3d(ctx, xt, c.cin, steps, B);
        ggml_tensor* hist =
            c.k > 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, (int64_t)(c.k - 1) * c.cin, n_arena)
                    : nullptr;
        ggml_tensor* r = res ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, c.cout, steps, B) : nullptr;
        ggml_tensor* y = ggml_conv1d_stream(
            ctx, x, packed_conv_tensor(ctx, c.cin, c.cout, c.k), hist, sl, c.b, r, c.k, act,
            act_out, ot);
        ok = ok && ggml_backend_supports_op(model.codec_backend(), y);
    };
    const int elu = GGML_CONV1D_STREAM_ACT_ELU, none = GGML_CONV1D_STREAM_ACT_NONE;
    conv(w.dec_init, T, GGML_TYPE_F16, none, elu, GGML_TYPE_F16, false);
    int steps = T;
    for (const SeanetStage& st : w.dec_stages) {
        ConvW up;
        up.w = st.up.w;
        up.cin = st.up.cin;
        up.cout = 2 * st.up.stride * st.up.cout;
        up.k = 1;
        conv(up, steps, GGML_TYPE_F16, none, none, GGML_TYPE_F16, false);
        ok = ok && (!st.up.b || st.up.b->type == GGML_TYPE_F32);
        if (ok) {
            ggml_tensor* z = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, up.cout, steps, B);
            ggml_tensor* carry =
                ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t)st.up.stride * st.up.cout, n_arena);
            ggml_tensor* y = ggml_conv_transpose1d_stream(
                ctx, z, nullptr, carry, sl, st.up.b, st.up.stride, st.up.cout, elu, GGML_TYPE_F16);
            ok = ok && ggml_backend_supports_op(model.codec_backend(), y);
        }
        steps *= st.up.stride;
        conv(st.r1, steps, GGML_TYPE_F16, elu, elu, GGML_TYPE_F16, false);
        conv(st.r2, steps, GGML_TYPE_F16, none, elu, GGML_TYPE_F16, true);
        ok = ok && st.r2.cout == st.up.cout && st.r1.cin == st.up.cout;
    }
    conv(w.dec_final, steps, GGML_TYPE_F16, none, none, GGML_TYPE_F32, false);
    ggml_free(ctx);
    return ok;
#else
    (void)model;
    (void)T;
    (void)B;
    (void)n_arena;
    return false;
#endif
}

// True when the codec backend runs the front-end upsample as a depthwise
// ggml_conv_transpose1d_stream (patched CUDA ggml).
bool
fused_up_supported(const Model& model, int frames, int B, int n_arena) {
#if defined(NEMO_SPEECH_GGML_PATCHED)
    const char* e = std::getenv("PHONON_MIMI_SEANET_FUSED");
    if ((e && std::atoi(e) == 0) || !model.is_gpu())
        return false;
    const Hparams& h = model.hparams();
    const Weights& w = model.weights();
    if (!w.mm_up_w || w.mm_up_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w.mm_up_w) ||
        ggml_nelements(w.mm_up_w) != 2 * (int64_t)h.upsample_stride * h.mimi_dim)
        return false;
    ggml_init_params ip = {ggml_tensor_overhead() * 8, nullptr, true};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, h.mimi_dim, frames, B);
    ggml_tensor* carry =
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t)h.upsample_stride * h.mimi_dim, n_arena);
    ggml_tensor* sl = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    ggml_tensor* y = ggml_conv_transpose1d_stream(
        ctx, x, w.mm_up_w, carry, sl, nullptr, h.upsample_stride, h.mimi_dim,
        GGML_CONV1D_STREAM_ACT_NONE, GGML_TYPE_F32);
    const bool ok = ggml_backend_supports_op(model.codec_backend(), y);
    ggml_free(ctx);
    return ok;
#else
    (void)model;
    (void)frames;
    (void)B;
    (void)n_arena;
    return false;
#endif
}

// True when the codec backend runs ggml_fused_attn_window (patched CUDA ggml) for this model's
// shapes. PHONON_MIMI_WINDOW_ATTN=0 turns it off (mask + flash-attention over gathered rings).
bool
window_attn_supported(const Model& model, int hd, int H, int T, int ring, int n_arena) {
#if defined(NEMO_SPEECH_GGML_PATCHED)
    const char* e = std::getenv("PHONON_MIMI_WINDOW_ATTN");
    if ((e && std::atoi(e) == 0) || !model.is_gpu())
        return false;
    const Hparams& h = model.hparams();
    ggml_init_params ip = {ggml_tensor_overhead() * 8, nullptr, true};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hd, H, T, 1);
    ggml_tensor* kv = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hd, ring, H, 2 * (int64_t)n_arena);
    ggml_tensor* sl = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor* dn = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor* a =
        ggml_fused_attn_window(ctx, q, q, q, kv, sl, dn, h.tf_context, 1.0f, h.tf_max_period);
    const bool ok = ggml_backend_supports_op(model.codec_backend(), a);
    ggml_free(ctx);
    return ok;
#else
    (void)model, (void)hd, (void)H, (void)T, (void)ring, (void)n_arena;
    return false;
#endif
}
}  // namespace

struct MimiDecoder::DecodeGraph {
    int frames = 0;  // per stream
    int streams = 1;
    int steps = 0;  // transformer steps per stream = frames * upsample stride
    Graph g;
    ggml_tensor* latents = nullptr;  // F32 [ldim, frames * streams]
    ggml_tensor* pos = nullptr;      // I32 [steps * streams]
    ggml_tensor* rows = nullptr;     // I64: [steps] ring slots, or batched [H * steps * streams]
    ggml_tensor* mask = nullptr;     // F16 [ring, steps(, 1, streams)]
    ggml_tensor* slots32 = nullptr;  // batched: I32 [streams] state slots (gather)
    ggml_tensor* done32 = nullptr;   // windowed attention: I32 [streams] steps decoded
    ggml_tensor* slots64 = nullptr;  // batched: I64 [streams] state slots (scatter)
    ggml_tensor* pcm = nullptr;      // F32 [streams * frames * frame_samples]
    ggml_tensor* xout = nullptr;  // CUDA SEANet path: transformer output F32 [C, steps * streams]
    std::vector<uint16_t> mask_host;
    std::vector<int32_t> pos_host;
    std::vector<int64_t> rows_host;
    std::vector<int32_t> slots32_host;
    std::vector<int32_t> done32_host;
    std::vector<int64_t> slots64_host;
    std::vector<float> latents_host;
};

MimiDecoder::MimiDecoder(const Model& model, int n_slots)
    : model_(model), n_slots_(std::max(1, n_slots)) {
    const Hparams& h = model.hparams();
    const Weights& w = model.weights();
    const int C = h.mimi_dim, hd = h.tf_head_dim();
    // Keys are stored post-RoPE in a ring; attention order does not matter, so the window is a
    // mask over ring slots and nothing is ever shifted or copied.
    ring_ = (h.tf_context + kMaxBatch * h.upsample_stride + kKvAlign - 1) / kKvAlign * kKvAlign;
    steps_done_.assign(n_slots_, 0);
    ring_head_.assign(n_slots_ + 1, 0);
    ring_step_.assign(n_slots_ + 1, std::vector<int64_t>(ring_, -1));
#ifdef PHONON_CUDA_STEP
    // Batched GPU decoders run the SEANet decoder in CUDA (MimiSeanetCuda) unless
    // PHONON_MIMI_FAST=0. The transformer runs as a ggml graph by default (the ggml path);
    // PHONON_MIMI_TF_CUDA=1 runs it in CUDA too.
    if (n_slots_ > 1 && codec_on_cuda(model)) {
        auto flag = [](const char* name, bool dflt) {
            const char* e = std::getenv(name);
            return e ? std::atoi(e) != 0 : dflt;
        };
        if (flag("PHONON_MIMI_FAST", true)) {
            // The CUDA transformer has no input/output projections (transformer width = codec
            // width = SEANet width, as in 31m/40m): for the small decoders it stays in ggml.
            const bool tf_cuda = flag("PHONON_MIMI_TF_CUDA", false) && !w.mm_tf_in && !w.mm_tf_out;
            seanet_ = MimiSeanetCuda::create(
                model, n_slots_, kMaxStreamFrames * h.upsample_stride, tf_cuda);
        }
    }
#endif
    const bool cuda_tf = seanet_ && seanet_->has_transformer();
    state_.init(64);
    if (n_slots_ == 1) {
        for (int l = 0; l < h.tf_layers; ++l) {
            cache_k_.push_back(
                ggml_new_tensor_3d(state_.ctx, GGML_TYPE_F32, hd, ring_, h.tf_heads));
            cache_v_.push_back(
                ggml_new_tensor_3d(state_.ctx, GGML_TYPE_F32, hd, ring_, h.tf_heads));
        }
        up_partial_ = ggml_new_tensor_1d(state_.ctx, GGML_TYPE_F32, (int64_t)h.upsample_stride * C);
        init_prev_ =
            ggml_new_tensor_2d(state_.ctx, GGML_TYPE_F32, w.dec_init.cin, w.dec_init.k - 1);
        for (const SeanetStage& st : w.dec_stages) {
            stage_partial_.push_back(
                ggml_new_tensor_1d(state_.ctx, GGML_TYPE_F32, (int64_t)st.up.stride * st.up.cout));
            stage_prev_.push_back(
                ggml_new_tensor_2d(state_.ctx, GGML_TYPE_F32, st.r1.cin, st.r1.k - 1));
        }
        final_prev_ =
            ggml_new_tensor_2d(state_.ctx, GGML_TYPE_F32, w.dec_final.cin, w.dec_final.k - 1);
    } else {
        const int S = n_slots_ + 1;
        // F16 KV on a CUDA GPU: flash-attention converts K/V to F16 anyway, so storing them as F16
        // drops that conversion and halves the KV write and gather traffic. Its gather
        // (get_rows_f16) relies on ggml-cuda's get_rows writing F16.
        const char* kv = std::getenv("PHONON_MIMI_KV_F16");
        kv_f16_ = codec_on_cuda(model) && !(kv && std::atoi(kv) == 0);
        const ggml_type kt = kv_f16_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
        win_ring_ = (h.tf_context + kMaxStreamFrames * h.upsample_stride + 15) / 16 * 16;
        window_attn_ = !cuda_tf && window_attn_supported(
                                       model, hd, h.tf_heads, kMaxStreamFrames * h.upsample_stride,
                                       win_ring_, S);
        // The CUDA transformer keeps its own KV ring.
        for (int l = 0; l < h.tf_layers && !cuda_tf; ++l) {
            if (window_attn_) {
                win_kv_.push_back(ggml_new_tensor_4d(
                    state_.ctx, GGML_TYPE_F16, hd, win_ring_, h.tf_heads, 2 * (int64_t)S));
                continue;
            }
            cache_k_.push_back(ggml_new_tensor_4d(state_.ctx, kt, hd, ring_, h.tf_heads, S));
            cache_v_.push_back(ggml_new_tensor_4d(state_.ctx, kt, hd, ring_, h.tf_heads, S));
        }
        const int max_steps = kMaxStreamFrames * h.upsample_stride;
        const int max_b = (n_slots_ + 7) / 8 * 8;
        fused_up_ = !cuda_tf && fused_up_supported(model, kMaxStreamFrames, max_b, S);
        fused_seanet_ = !seanet_ && seanet_fused_supported(model, max_steps, max_b, S);
        // The streaming convs keep F16 histories (as the CUDA SEANet does).
        const ggml_type ht = fused_seanet_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
        up_partial_ =
            ggml_new_tensor_2d(state_.ctx, GGML_TYPE_F32, (int64_t)h.upsample_stride * C, S);
        init_prev_ =
            ggml_new_tensor_2d(state_.ctx, ht, (int64_t)w.dec_init.cin * (w.dec_init.k - 1), S);
        for (const SeanetStage& st : w.dec_stages) {
            stage_partial_.push_back(ggml_new_tensor_2d(
                state_.ctx, GGML_TYPE_F32, (int64_t)st.up.stride * st.up.cout, S));
            stage_prev_.push_back(
                ggml_new_tensor_2d(state_.ctx, ht, (int64_t)st.r1.cin * (st.r1.k - 1), S));
        }
        final_prev_ =
            ggml_new_tensor_2d(state_.ctx, ht, (int64_t)w.dec_final.cin * (w.dec_final.k - 1), S);
        shared_alloc_ =
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.codec_backend()));
    }
    state_.allocate(model.codec_backend());
    if (fused_seanet_)
        pack_seanet_weights();
    if (n_slots_ > 1 && !cuda_tf)
        fold_layer_scales();
    graphs_.resize(kMaxBatch + 1);
    // Size the shared compute buffer for the largest batched graph first, so smaller ones fit.
    if (n_slots_ > 1 && !cuda_tf)
        batch_graph_for(batch_bucket(n_slots_), kMaxStreamFrames);
    const char* wu = std::getenv("PHONON_MIMI_WARMUP");
    if (n_slots_ > 1 && !cuda_tf && model.is_gpu() && !(wu && std::atoi(wu) == 0))
        warm_up();
}

int
MimiDecoder::batch_bucket(int n) const {
    // Pad the batch with streams on the spare slot (their output is dropped): to a power of two,
    // or, with the CUDA SEANet (which runs only the n real streams), to a multiple of 8 past 8.
    return (seanet_ || fused_seanet_) && n > 8 ? (n + 7) / 8 * 8 : pow2_at_least(n);
}

const char*
MimiDecoder::decoder_path() const {
    if (n_slots_ == 1)
        return "ggml";  // the single-stream graph
    if (seanet_)
        return seanet_->has_transformer() ? "cuda" : "ggml-tf";
    return "ggml";
}

void
MimiDecoder::warm_up() {
    // Build and run every batched graph (each batch bucket x frame count) once, largest first:
    // graph construction, CUDA graph capture and cuBLAS's per-shape kernel loading then happen
    // here instead of stalling the device in the middle of serving.
    const Hparams& h = model_.hparams();
    std::vector<int> buckets;
    for (int n = n_slots_; n >= 1; --n) {
        if (buckets.empty() || batch_bucket(n) != buckets.back())
            buckets.push_back(batch_bucket(n));
    }
    std::vector<int> slots(n_slots_);
    for (int i = 0; i < n_slots_; ++i) slots[i] = i;
    std::vector<float> lat((size_t)n_slots_ * kMaxStreamFrames * h.ldim, 0.0f);
    std::vector<float> pcm((size_t)n_slots_ * kMaxStreamFrames * h.frame_samples());
    for (int B : buckets) {
        const int n = std::min(B, n_slots_);
        for (int f = kMaxStreamFrames; f >= 1; --f)
            decode(n, slots.data(), lat.data(), f, pcm.data());
    }
    reset();
}

void
MimiDecoder::pack_seanet_weights() {
    const Weights& w = model_.weights();
    seanet_w_.init(4 * w.dec_stages.size() + 4);
    ggml_context* ctx = seanet_w_.ctx;
    struct Job {
        const ggml_tensor* src;
        int cin, cout, k;
        ggml_tensor* dst;
    };
    std::vector<Job> jobs;
    auto add = [&](const ggml_tensor* src, int cin, int cout, int k) {
        ggml_tensor* t = packed_conv_tensor(ctx, cin, cout, k);
        jobs.push_back({src, cin, cout, k, t});
        return t;
    };
    sw_init_ = add(w.dec_init.w, w.dec_init.cin, w.dec_init.cout, w.dec_init.k);
    for (const SeanetStage& st : w.dec_stages) {
        sw_up_.push_back(add(st.up.w, st.up.cin, 2 * st.up.stride * st.up.cout, 1));
        sw_r1_.push_back(add(st.r1.w, st.r1.cin, st.r1.cout, st.r1.k));
        sw_r2_.push_back(add(st.r2.w, st.r2.cin, st.r2.cout, st.r2.k));
    }
    sw_final_ = add(w.dec_final.w, w.dec_final.cin, w.dec_final.cout, w.dec_final.k);
    seanet_w_.allocate(model_.codec_backend());
    ggml_backend_buffer_set_usage(seanet_w_.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const Job& j : jobs) {
        // Source [Cin, Cout, K]: element ci + Cin * (co + Cout * k).
        const size_t n = (size_t)j.cin * j.cout * j.k;
        std::vector<float> src(n);
        if (j.src->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(j.src, src.data(), 0, n * sizeof(float));
        } else {
            std::vector<ggml_fp16_t> h(n);
            ggml_backend_tensor_get(j.src, h.data(), 0, n * sizeof(ggml_fp16_t));
            ggml_fp16_to_fp32_row(h.data(), src.data(), (int64_t)n);
        }
        std::vector<ggml_fp16_t> dst(n);
        for (int co = 0; co < j.cout; ++co)
            for (int k = 0; k < j.k; ++k)
                for (int ci = 0; ci < j.cin; ++ci)
                    dst[((size_t)co * j.k + k) * j.cin + ci] =
                        ggml_fp32_to_fp16(src[ci + (size_t)j.cin * (co + (size_t)j.cout * k)]);
        ggml_backend_tensor_set(j.dst, dst.data(), 0, n * sizeof(ggml_fp16_t));
    }
}

void
MimiDecoder::fold_layer_scales() {
    const Weights& w = model_.weights();
    bool ok = !w.mm_tf.empty();
    for (const TfLayer& L : w.mm_tf) {
        for (const ggml_tensor* t : {L.out, L.ff2, L.ls1, L.ls2})
            ok = ok && t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
        ok = ok && L.ls1->ne[0] == L.out->ne[1] && L.ls2->ne[0] == L.ff2->ne[1];
    }
    if (!ok)
        return;
    folded_.init(2 * w.mm_tf.size());
    for (const TfLayer& L : w.mm_tf) {
        tf_out_ls_.push_back(ggml_dup_tensor(folded_.ctx, L.out));
        tf_ff2_ls_.push_back(ggml_dup_tensor(folded_.ctx, L.ff2));
    }
    folded_.allocate(model_.codec_backend());
    // ls * (W x) = (diag(ls) W) x: scale output row j (ne0 contiguous inputs) by ls[j].
    auto fold = [](const ggml_tensor* W, const ggml_tensor* ls, ggml_tensor* dst) {
        const int64_t in = W->ne[0], out = W->ne[1];
        std::vector<float> wh((size_t)in * out), sh(out);
        ggml_backend_tensor_get(W, wh.data(), 0, ggml_nbytes(W));
        ggml_backend_tensor_get(ls, sh.data(), 0, ggml_nbytes(ls));
        for (int64_t j = 0; j < out; ++j)
            for (int64_t i = 0; i < in; ++i) wh[(size_t)j * in + i] *= sh[j];
        ggml_backend_tensor_set(dst, wh.data(), 0, ggml_nbytes(dst));
    };
    for (size_t l = 0; l < w.mm_tf.size(); ++l) {
        fold(w.mm_tf[l].out, w.mm_tf[l].ls1, tf_out_ls_[l]);
        fold(w.mm_tf[l].ff2, w.mm_tf[l].ls2, tf_ff2_ls_[l]);
    }
}

MimiDecoder::~MimiDecoder() {
    seanet_.reset();
    graphs_.clear();
    batch_graphs_.clear();
    if (shared_alloc_)
        ggml_gallocr_free(shared_alloc_);
}

size_t
MimiDecoder::state_bytes() const {
    return state_.buffer ? ggml_backend_buffer_get_size(state_.buffer) : 0;
}

size_t
MimiDecoder::compute_bytes() const {
    size_t n = shared_alloc_ ? ggml_gallocr_get_buffer_size(shared_alloc_, 0) : 0;
    for (const auto& g : graphs_) {
        if (g)
            n += g->g.buffer_bytes();
    }
    if (seanet_)
        n += seanet_->device_bytes();
    return n;
}

void
MimiDecoder::reset() {
    state_.clear();
    std::fill(steps_done_.begin(), steps_done_.end(), 0);
    std::fill(ring_head_.begin(), ring_head_.end(), 0);
    for (auto& r : ring_step_) std::fill(r.begin(), r.end(), -1);
    if (seanet_)
        seanet_->reset_all();
}

void
MimiDecoder::reset(int slot) {
    if (slot < 0 || slot >= n_slots_)
        throw std::runtime_error("phonon: Mimi slot out of range");
    if (n_slots_ == 1)
        return reset();
    // Stale keys/values stay in the ring but the window mask never shows a slot without a step;
    // the conv/convtr state is zeroed.
    steps_done_[slot] = 0;
    ring_head_[slot] = 0;
    std::fill(ring_step_[slot].begin(), ring_step_[slot].end(), -1);
    std::vector<ggml_tensor*> arenas = {up_partial_, init_prev_, final_prev_};
    arenas.insert(arenas.end(), stage_partial_.begin(), stage_partial_.end());
    arenas.insert(arenas.end(), stage_prev_.begin(), stage_prev_.end());
    for (ggml_tensor* t : arenas) {
        const size_t row = t->nb[1];
        ggml_backend_tensor_memset(t, 0, (size_t)slot * row, row);
    }
    if (seanet_)
        seanet_->reset(slot);
}

MimiDecoder::DecodeGraph&
MimiDecoder::graph_for(int frames) {
    auto& slot = graphs_.at(frames);
    if (slot)
        return *slot;
    // Cached only once set up: after a failure the next call builds it again.
    auto built = std::make_unique<DecodeGraph>();
    DecodeGraph& dg = *built;
    const Hparams& h = model_.hparams();
    const Weights& w = model_.weights();
    const int C = h.mimi_dim, D = h.tf_dim, H = h.tf_heads, hd = D / H;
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
    ggml_tensor* rep =
        ggml_repeat(ctx, x3, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 2 * S, frames));
    ggml_tensor* z = ggml_reshape_2d(
        ctx, ggml_mul(ctx, rep, ggml_reshape_3d(ctx, w.mm_up_w, C, 2 * S, 1)), 2 * S * C, frames);
    ggml_tensor* new_partial = nullptr;
    x = ops::conv_transpose(ctx, z, nullptr, S, C, up_partial_, &new_partial);  // [C, T]
    writes.push_back(ggml_cpy(ctx, new_partial, up_partial_));
    if (w.mm_tf_in)
        x = ggml_mul_mat(ctx, w.mm_tf_in, x);  // [D, T]

    // Windowed transformer over the KV ring (the window is in the mask).
    const size_t es = sizeof(float);
    for (int l = 0; l < h.tf_layers; ++l) {
        const TfLayer& L = w.mm_tf[l];
        ggml_tensor* y = ops::layer_norm(ctx, x, L.ln1_w, L.ln1_b, 1e-5f);
        ggml_tensor* qkv = ggml_mul_mat(ctx, L.qkv, y);  // [3D, T]
        ggml_tensor* q = ggml_view_3d(ctx, qkv, hd, H, T, hd * es, qkv->nb[1], 0);
        ggml_tensor* k = ggml_view_3d(ctx, qkv, hd, H, T, hd * es, qkv->nb[1], (size_t)D * es);
        ggml_tensor* v = ggml_view_3d(ctx, qkv, hd, H, T, hd * es, qkv->nb[1], (size_t)2 * D * es);
        q = ops::rope(ctx, q, dg.pos, hd, h.tf_max_period);
        k = ops::rope(ctx, k, dg.pos, hd, h.tf_max_period);
        ggml_tensor* kw =
            ggml_set_rows(ctx, cache_k_[l], ggml_permute(ctx, k, 0, 2, 1, 3), dg.rows);
        ggml_tensor* vw =
            ggml_set_rows(ctx, cache_v_[l], ggml_permute(ctx, v, 0, 2, 1, 3), dg.rows);
        ggml_tensor* K =
            ggml_view_3d(ctx, kw, hd, ring_, H, cache_k_[l]->nb[1], cache_k_[l]->nb[2], 0);
        ggml_tensor* V =
            ggml_view_3d(ctx, vw, hd, ring_, H, cache_v_[l]->nb[1], cache_v_[l]->nb[2], 0);
        ggml_tensor* a = ggml_flash_attn_ext(
            ctx, ggml_permute(ctx, q, 0, 2, 1, 3), K, V, dg.mask, 1.0f / std::sqrt((float)hd), 0.0f,
            0.0f);
        ggml_prec_set_acc(a, GGML_PREC_F32);
        a = ggml_reshape_2d(ctx, a, D, T);
        x = ggml_add(ctx, x, ggml_mul(ctx, ggml_mul_mat(ctx, L.out, a), L.ls1));
        y = ops::layer_norm(ctx, x, L.ln2_w, L.ln2_b, 1e-5f);
        y = ggml_mul_mat(ctx, L.ff2, ggml_gelu_erf(ctx, ggml_mul_mat(ctx, L.ff1, y)));
        x = ggml_add(ctx, x, ggml_mul(ctx, y, L.ls2));
    }
    if (w.mm_tf_out)
        x = ggml_mul_mat(ctx, w.mm_tf_out, x);  // [dec_dim, T]

    // SEANet decoder.
    ggml_tensor* prev = nullptr;
    x = ops::causal_conv(ctx, w.dec_init, x, init_prev_, &prev);
    writes.push_back(ggml_cpy(ctx, prev, init_prev_));
    for (size_t s = 0; s < w.dec_stages.size(); ++s) {
        const SeanetStage& st = w.dec_stages[s];
        ggml_tensor* zz = ggml_mul_mat(ctx, st.up.w, ggml_elu(ctx, x));  // [2*s*Cout, Tin]
        x = ops::conv_transpose(
            ctx, zz, st.up.b, st.up.stride, st.up.cout, stage_partial_[s], &new_partial);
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
    if (!dg.g.allocate(model_.codec_backend()))
        throw std::runtime_error("phonon: Mimi alloc failed");
    dg.mask_host.resize((size_t)ring_ * T);
    dg.pos_host.resize(T);
    dg.rows_host.resize(T);
    slot = std::move(built);
    return dg;
}

MimiDecoder::DecodeGraph&
MimiDecoder::batch_graph_for(int streams, int frames) {
    const std::pair<int, int> key{streams, frames};
    if (auto it = batch_graphs_.find(key); it != batch_graphs_.end() && it->second)
        return *it->second;
    // Cached only once set up: after a failure the next call builds it again.
    auto built = std::make_unique<DecodeGraph>();
    DecodeGraph& dg = *built;
    const Hparams& h = model_.hparams();
    const Weights& w = model_.weights();
    const int C = h.mimi_dim, D = h.tf_dim, H = h.tf_heads, hd = D / H;
    const int S = h.upsample_stride;
    const int B = streams;
    const int n_arena = n_slots_ + 1;
    dg.frames = frames;
    dg.streams = B;
    dg.steps = frames * S;
    const int T = dg.steps;
    dg.g.init(kMaxNodes);
    ggml_context* ctx = dg.g.ctx;
    ggml_cgraph* gf = dg.g.gf;
    dg.latents = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h.ldim, (int64_t)frames * B);
    dg.slots32 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    dg.slots64 = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, B);
    for (ggml_tensor* t : {dg.latents, dg.slots32, dg.slots64}) ggml_set_input(t);
    if (window_attn_) {
        // The attention op rotates q/k and finds the window from each stream's step count.
        dg.done32 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
        ggml_set_input(dg.done32);
    } else {
        dg.pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t)T * B);
        ggml_set_input(dg.pos);
        dg.rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, (int64_t)H * T * B);
        dg.mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, ring_, T, 1, B);
        ggml_set_input(dg.rows);
        ggml_set_input(dg.mask);
    }
    std::vector<ggml_tensor*> writes;
    auto scatter = [&](ggml_tensor* arena, ggml_tensor* value) {
        writes.push_back(ggml_set_rows(ctx, arena, value, dg.slots64));
    };

    // Latent -> [C, frames, B] -> depthwise ConvTranspose (k=2S, stride S) -> [C, T, B].
    ggml_tensor* x = ops::linear(ctx, w.mm_qproj_w, dg.latents, w.mm_qproj_b);
    ggml_tensor* new_carry = nullptr;
#if defined(NEMO_SPEECH_GGML_PATCHED)
    if (fused_up_) {
        // Depthwise products formed on the fly, overlap-added with the slot's carry in place.
        x = ggml_conv_transpose1d_stream(
            ctx, ggml_reshape_3d(ctx, x, C, frames, B), w.mm_up_w, up_partial_, dg.slots32, nullptr,
            S, C, GGML_CONV1D_STREAM_ACT_NONE, GGML_TYPE_F32);  // [C, T, B]
    } else
#endif
    {
        ggml_tensor* x3 = ggml_reshape_3d(ctx, x, C, 1, (int64_t)frames * B);
        ggml_tensor* rep = ggml_repeat(
            ctx, x3, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, 2 * S, (int64_t)frames * B));
        ggml_tensor* z = ggml_reshape_3d(
            ctx, ggml_mul(ctx, rep, ggml_reshape_3d(ctx, w.mm_up_w, C, 2 * S, 1)), 2 * S * C,
            frames, B);
        ggml_tensor* carry = gather(ctx, up_partial_, dg.slots32, (int64_t)S * C, 1);
        x = conv_transpose_b(ctx, z, nullptr, S, C, carry, &new_carry);  // [C, T, B]
        scatter(up_partial_, new_carry);
    }
    x = ggml_reshape_2d(ctx, x, C, (int64_t)T * B);
    if (w.mm_tf_in)
        x = ggml_mul_mat(ctx, w.mm_tf_in, x);  // [D, T*B]

    // Windowed transformer: each stream's keys/values go to its plane of the KV arena, and the
    // batch's planes are gathered for attention.
    const size_t es = sizeof(float);
    const int64_t plane = (int64_t)hd * ring_ * H;
    for (int l = 0; l < h.tf_layers; ++l) {
        const TfLayer& L = w.mm_tf[l];
        ggml_tensor* y = ops::layer_norm(ctx, x, L.ln1_w, L.ln1_b, 1e-5f);
        ggml_tensor* qkv = ggml_mul_mat(ctx, L.qkv, y);  // [3D, T*B]
        ggml_tensor* q = ggml_view_3d(ctx, qkv, hd, H, (int64_t)T * B, hd * es, qkv->nb[1], 0);
        ggml_tensor* k =
            ggml_view_3d(ctx, qkv, hd, H, (int64_t)T * B, hd * es, qkv->nb[1], (size_t)D * es);
        ggml_tensor* v =
            ggml_view_3d(ctx, qkv, hd, H, (int64_t)T * B, hd * es, qkv->nb[1], (size_t)2 * D * es);
        ggml_tensor* a = nullptr;
#if defined(NEMO_SPEECH_GGML_PATCHED)
        if (window_attn_) {
            // Rotates q/k, writes this call's K/V into the stream's ring and attends its window
            // in place, straight from the QKV projection.
            auto part = [&](int i) {
                return ggml_view_4d(
                    ctx, qkv, hd, H, T, B, hd * es, qkv->nb[1], qkv->nb[1] * T, (size_t)i * D * es);
            };
            a = ggml_fused_attn_window(
                ctx, part(0), part(1), part(2), win_kv_[l], dg.slots32, dg.done32, h.tf_context,
                1.0f / std::sqrt((float)hd), h.tf_max_period);
        }
#endif
        if (!a) {
            q = ops::rope(ctx, q, dg.pos, hd, h.tf_max_period);  // [hd, H, T*B], contiguous
            k = ops::rope(ctx, k, dg.pos, hd, h.tf_max_period);
            ggml_tensor* k2 = ggml_reshape_2d(ctx, k, hd, (int64_t)H * T * B);
            ggml_tensor* v2 = ggml_reshape_2d(ctx, ggml_cont(ctx, v), hd, (int64_t)H * T * B);
            ggml_tensor* ka = ggml_reshape_2d(ctx, cache_k_[l], hd, (int64_t)ring_ * H * n_arena);
            ggml_tensor* va = ggml_reshape_2d(ctx, cache_v_[l], hd, (int64_t)ring_ * H * n_arena);
            ggml_tensor* kw = ggml_set_rows(ctx, ka, k2, dg.rows);
            ggml_tensor* vw = ggml_set_rows(ctx, va, v2, dg.rows);
            auto gather_kv = kv_f16_ ? get_rows_f16 : ggml_get_rows;
            ggml_tensor* K = gather_kv(ctx, ggml_reshape_2d(ctx, kw, plane, n_arena), dg.slots32);
            ggml_tensor* V = gather_kv(ctx, ggml_reshape_2d(ctx, vw, plane, n_arena), dg.slots32);
            K = ggml_reshape_4d(ctx, K, hd, ring_, H, B);
            V = ggml_reshape_4d(ctx, V, hd, ring_, H, B);
            ggml_tensor* q4 = ggml_permute(
                ctx, ggml_reshape_4d(ctx, q, hd, H, T, B), 0, 2, 1, 3);  // [hd, T, H, B]
            a = ggml_flash_attn_ext(
                ctx, q4, K, V, dg.mask, 1.0f / std::sqrt((float)hd), 0.0f, 0.0f);
            ggml_prec_set_acc(a, GGML_PREC_F32);
        }
        a = ggml_reshape_2d(ctx, a, D, (int64_t)T * B);
        if (!tf_out_ls_.empty()) {
            // Layer scales folded into the weights; x is the residual stream's own buffer from
            // here on, so the adds can be in place.
            x = ggml_add_inplace(ctx, x, ggml_mul_mat(ctx, tf_out_ls_[l], a));
            y = ops::layer_norm(ctx, x, L.ln2_w, L.ln2_b, 1e-5f);
            y = ggml_gelu_erf(ctx, ggml_mul_mat(ctx, L.ff1, y));
            x = ggml_add_inplace(ctx, x, ggml_mul_mat(ctx, tf_ff2_ls_[l], y));
        } else {
            x = ggml_add(ctx, x, ggml_mul(ctx, ggml_mul_mat(ctx, L.out, a), L.ls1));
            y = ops::layer_norm(ctx, x, L.ln2_w, L.ln2_b, 1e-5f);
            y = ggml_mul_mat(ctx, L.ff2, ggml_gelu_erf(ctx, ggml_mul_mat(ctx, L.ff1, y)));
            x = ggml_add(ctx, x, ggml_mul(ctx, y, L.ls2));
        }
    }
    if (w.mm_tf_out)
        x = ggml_mul_mat(ctx, w.mm_tf_out, x);  // [dec_dim, T*B]

    if (seanet_) {
        // The SEANet decoder runs as CUDA kernels on this output (MimiSeanetCuda).
        dg.xout = x;
        ggml_set_output(dg.xout);
        ggml_build_forward_expand(gf, dg.xout);
        for (ggml_tensor* t : writes) ggml_build_forward_expand(gf, t);
        allocate_batch_graph(dg);
        dg.pos_host.resize(window_attn_ ? 0 : (size_t)T * B);
        dg.rows_host.resize(window_attn_ ? 0 : (size_t)H * T * B);
        dg.done32_host.resize(window_attn_ ? B : 0);
        dg.slots32_host.resize(B);
        dg.slots64_host.resize(B);
        dg.latents_host.resize((size_t)h.ldim * frames * B);
        return *(batch_graphs_[key] = std::move(built));
    }

    // SEANet decoder over [dec_dim, T, B].
    x = ggml_reshape_3d(ctx, x, h.dec_dim, T, B);
#if defined(NEMO_SPEECH_GGML_PATCHED)
    if (fused_seanet_) {
        // Each conv reads its stream's [history | input] window in place and updates the history
        // arena. Every ELU is applied once, by the producer: act_out of a conv, or the second
        // (ELU) plane of the overlap-add, whose first plane the residual takes raw. The histories
        // hold the conv inputs (after their ELU).
        const int none = GGML_CONV1D_STREAM_ACT_NONE, elu = GGML_CONV1D_STREAM_ACT_ELU;
        const ConvW& di = w.dec_init;
        ggml_tensor* e = ggml_conv1d_stream(
            ctx, ggml_cast(ctx, x, GGML_TYPE_F16), sw_init_, init_prev_, dg.slots32, di.b, nullptr,
            di.k, none, elu, GGML_TYPE_F16);  // ELU(dec_init(x))
        for (size_t s = 0; s < w.dec_stages.size(); ++s) {
            const SeanetStage& st = w.dec_stages[s];
            ggml_tensor* zz = ggml_conv1d_stream(
                ctx, e, sw_up_[s], nullptr, dg.slots32, nullptr, nullptr, 1, none, none,
                GGML_TYPE_F16);
            ggml_tensor* xd = ggml_conv_transpose1d_stream(
                ctx, zz, nullptr, stage_partial_[s], dg.slots32, st.up.b, st.up.stride, st.up.cout,
                elu, GGML_TYPE_F16);  // [Cout, sT, B, 2]: x, ELU(x)
            auto plane = [&](int i) {
                return ggml_view_3d(
                    ctx, xd, xd->ne[0], xd->ne[1], xd->ne[2], xd->nb[1], xd->nb[2],
                    (size_t)i * xd->nb[3]);
            };
            ggml_tensor* xs = plane(0);
            ggml_tensor* r = ggml_conv1d_stream(
                ctx, plane(1), sw_r1_[s], stage_prev_[s], dg.slots32, st.r1.b, nullptr, st.r1.k,
                none, elu, GGML_TYPE_F16);  // ELU(r1(ELU(xs)))
            e = ggml_conv1d_stream(
                ctx, r, sw_r2_[s], nullptr, dg.slots32, st.r2.b, xs, 1, none, elu,
                GGML_TYPE_F16);  // ELU(xs + r2(.))
        }
        const ConvW& df = w.dec_final;
        x = ggml_conv1d_stream(
            ctx, e, sw_final_, final_prev_, dg.slots32, df.b, nullptr, df.k, none, none,
            GGML_TYPE_F32);
    } else
#endif
    {
        ggml_tensor* new_prev = nullptr;
        const ConvW& di = w.dec_init;
        x = causal_conv_b(
            ctx, di, x, gather(ctx, init_prev_, dg.slots32, di.cin, di.k - 1), &new_prev);
        scatter(init_prev_, new_prev);
        for (size_t s = 0; s < w.dec_stages.size(); ++s) {
            const SeanetStage& st = w.dec_stages[s];
            ggml_tensor* zz = ggml_mul_mat(ctx, st.up.w, ggml_elu(ctx, x));  // [2*s*Cout, Tin, B]
            ggml_tensor* sc =
                gather(ctx, stage_partial_[s], dg.slots32, (int64_t)st.up.stride * st.up.cout, 1);
            x = conv_transpose_b(ctx, zz, st.up.b, st.up.stride, st.up.cout, sc, &new_carry);
            scatter(stage_partial_[s], new_carry);
            ggml_tensor* sp = gather(ctx, stage_prev_[s], dg.slots32, st.r1.cin, st.r1.k - 1);
            ggml_tensor* r = causal_conv_b(ctx, st.r1, ggml_elu(ctx, x), sp, &new_prev);
            scatter(stage_prev_[s], new_prev);
            r = causal_conv_b(ctx, st.r2, ggml_elu(ctx, r), nullptr, nullptr);
            x = add_flat(ctx, x, r);
        }
        const ConvW& df = w.dec_final;
        x = causal_conv_b(
            ctx, df, ggml_elu(ctx, x), gather(ctx, final_prev_, dg.slots32, df.cin, df.k - 1),
            &new_prev);
        scatter(final_prev_, new_prev);
    }
    dg.pcm = ggml_reshape_1d(ctx, x, ggml_nelements(x));  // [1, T_pcm, B] -> stream-major
    ggml_set_output(dg.pcm);
    ggml_build_forward_expand(gf, dg.pcm);
    for (ggml_tensor* t : writes) ggml_build_forward_expand(gf, t);
    // Graphs share one compute buffer and keep their tensor addresses in it. If this graph made
    // the buffer grow, the cached graphs' addresses are stale: drop them (they are rebuilt on use).
    allocate_batch_graph(dg);
    dg.mask_host.resize(window_attn_ ? 0 : (size_t)ring_ * T * B);
    dg.pos_host.resize(window_attn_ ? 0 : (size_t)T * B);
    dg.rows_host.resize(window_attn_ ? 0 : (size_t)H * T * B);
    dg.done32_host.resize(window_attn_ ? B : 0);
    dg.slots32_host.resize(B);
    dg.slots64_host.resize(B);
    dg.latents_host.resize((size_t)h.ldim * frames * B);
    return *(batch_graphs_[key] = std::move(built));
}

void
MimiDecoder::allocate_batch_graph(DecodeGraph& dg) {
    // Graphs share one compute buffer and keep their tensor addresses in it. If this graph made
    // the buffer grow (even in a failed allocation), the cached graphs' addresses are stale: drop
    // them (they are rebuilt on use).
    const bool ok = dg.g.allocate_shared(shared_alloc_);
    const size_t size = ggml_gallocr_get_buffer_size(shared_alloc_, 0);
    if (size != shared_bytes_) {
        batch_graphs_.clear();
        shared_bytes_ = size;
    }
    if (!ok)
        throw std::runtime_error("phonon: Mimi alloc failed");
}

void
MimiDecoder::decode(const float* latents, int frames, float* pcm) {
    if (n_slots_ != 1) {
        const int slot = 0;
        return decode(1, &slot, latents, frames, pcm);
    }
    if (frames <= 0 || frames > kMaxBatch)
        throw std::runtime_error("phonon: bad Mimi batch");
    const Hparams& h = model_.hparams();
    DecodeGraph& dg = graph_for(frames);
    const int T = dg.steps, ctxlen = h.tf_context;
    std::vector<int64_t>& ring_step = ring_step_[0];
    for (int t = 0; t < T; ++t) {
        const int slot = (ring_head_[0] + t) % ring_;
        dg.rows_host[t] = slot;
        dg.pos_host[t] = (int32_t)(steps_done_[0] + t);
        ring_step[slot] = steps_done_[0] + t;
    }
    ring_head_[0] = (ring_head_[0] + T) % ring_;
    // Query step q sees the steps in [q - ctxlen, q] (the reference trims its cache to ctxlen
    // after attention, so ctxlen + 1 keys are visible).
    const uint16_t zero = ops::f16(0.0f), ninf = ops::f16(-INFINITY);
    for (int t = 0; t < T; ++t) {
        uint16_t* row = dg.mask_host.data() + (size_t)t * ring_;
        const int64_t q = steps_done_[0] + t;
        for (int j = 0; j < ring_; ++j) {
            const int64_t s = ring_step[j];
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
    steps_done_[0] += T;
}

void
MimiDecoder::decode(int n, const int* slots, const float* latents, int frames, float* pcm) {
    if (n_slots_ == 1) {
        if (n != 1 || slots[0] != 0)
            throw std::runtime_error("phonon: Mimi slot out of range");
        return decode(latents, frames, pcm);
    }
    if (n <= 0 || n > n_slots_ || frames <= 0 || frames > kMaxStreamFrames) {
        throw std::runtime_error("phonon: bad Mimi batch");
    }
    // Every slot is checked before any stream's state moves.
    for (int b = 0; b < n; ++b) {
        if (slots[b] < 0 || slots[b] >= n_slots_)
            throw std::runtime_error("phonon: Mimi slot out of range");
    }
    const Hparams& h = model_.hparams();
    if (seanet_ && seanet_->has_transformer()) {
        // Whole decoder in CUDA; it derives each stream's attention window from its step count.
        const int T = frames * h.upsample_stride;
        std::vector<int64_t> done(n);
        for (int b = 0; b < n; ++b) done[b] = steps_done_[slots[b]];
        seanet_->decode(n, slots, latents, frames, done.data(), pcm);
        for (int b = 0; b < n; ++b) steps_done_[slots[b]] += T;
        return;
    }
    const int H = h.tf_heads, ctxlen = h.tf_context, ldim = h.ldim;
    const int B = batch_bucket(n);
    std::vector<int64_t> done_all(seanet_ ? B : 0);
    DecodeGraph& dg = batch_graph_for(B, frames);
    const int T = dg.steps;
    const int spare = n_slots_;
    const uint16_t zero = ops::f16(0.0f), ninf = ops::f16(-INFINITY);
    std::fill(dg.latents_host.begin(), dg.latents_host.end(), 0.0f);
    std::copy(latents, latents + (size_t)n * frames * ldim, dg.latents_host.begin());
    for (int b = 0; b < B; ++b) {
        const int s = b < n ? slots[b] : spare;
        if (b >= n) {
            // Padding streams restart the spare slot every call.
            ring_head_[s] = 0;
            std::fill(ring_step_[s].begin(), ring_step_[s].end(), -1);
        }
        const int64_t done = b < n ? steps_done_[s] : 0;
        dg.slots32_host[b] = s;
        dg.slots64_host[b] = s;
        if (window_attn_) {
            // The attention op derives RoPE positions and the window from the step count.
            dg.done32_host[b] = (int32_t)done;
            if (b < n)
                steps_done_[s] += T;
            continue;
        }
        std::vector<int64_t>& ring_step = ring_step_[s];
        if (seanet_)
            done_all[b] = done;
        for (int t = 0; t < T; ++t) {
            const int r = (ring_head_[s] + t) % ring_;
            if (!seanet_)
                ring_step[r] = done + t;
            dg.pos_host[(size_t)b * T + t] = (int32_t)(done + t);
            for (int hh = 0; hh < H; ++hh) {
                dg.rows_host[(size_t)hh + (size_t)H * ((size_t)b * T + t)] =
                    ((int64_t)s * H + hh) * ring_ + r;
            }
        }
        ring_head_[s] = (ring_head_[s] + T) % ring_;
        for (int t = 0; t < T && !seanet_; ++t) {
            uint16_t* row = dg.mask_host.data() + ((size_t)b * T + t) * ring_;
            const int64_t q = done + t;
            for (int j = 0; j < ring_; ++j) {
                const int64_t st = ring_step[j];
                row[j] = (st >= 0 && st <= q && st >= q - ctxlen) ? zero : ninf;
            }
        }
        if (b < n)
            steps_done_[s] += T;
    }
    ggml_backend_tensor_set(dg.latents, dg.latents_host.data(), 0, ggml_nbytes(dg.latents));
    if (window_attn_) {
        ggml_backend_tensor_set(dg.done32, dg.done32_host.data(), 0, ggml_nbytes(dg.done32));
    } else {
        ggml_backend_tensor_set(dg.pos, dg.pos_host.data(), 0, ggml_nbytes(dg.pos));
        ggml_backend_tensor_set(dg.rows, dg.rows_host.data(), 0, ggml_nbytes(dg.rows));
        if (seanet_) {
            seanet_->fill_mask(dg.mask->data, ring_, T, B, done_all.data(), ctxlen);
        } else {
            ggml_backend_tensor_set(dg.mask, dg.mask_host.data(), 0, ggml_nbytes(dg.mask));
        }
    }
    ggml_backend_tensor_set(dg.slots32, dg.slots32_host.data(), 0, ggml_nbytes(dg.slots32));
    if (dg.slots64->buffer)  // only the unfused arena scatters use it
        ggml_backend_tensor_set(dg.slots64, dg.slots64_host.data(), 0, ggml_nbytes(dg.slots64));
    if (ggml_backend_graph_compute(model_.codec_backend(), dg.g.gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("phonon: Mimi decode failed");
    }
    if (seanet_) {
        seanet_->run(n, slots, (const float*)dg.xout->data, T, pcm);
        return;
    }
    const size_t per_stream = (size_t)frames * h.frame_samples();
    ggml_backend_tensor_get(dg.pcm, pcm, 0, (size_t)n * per_stream * sizeof(float));
}

}  // namespace nemo_speech::tts::phonon
