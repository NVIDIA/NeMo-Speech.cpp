// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "custom_ops.h"

#include <atomic>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <new>

namespace nemo_speech::kernels {

#if defined(NEMO_SPEECH_CUDA_KERNELS_ENABLED)
bool register_cuda_ops_impl();
void unregister_cuda_ops_impl();
#endif
#if defined(NEMO_SPEECH_GGML_PATCHED)
bool register_cpu_ops_impl();
void unregister_cpu_ops_impl();
#endif

#if defined(NEMO_SPEECH_GGML_PATCHED)
namespace {

// These kernels are linked statically, so each library that uses them registers its own copy with
// ggml-cuda. Remove the copy when its library is unloaded: ggml-cuda can stay loaded for another
// library, and must not call into code that is gone.
struct Registration {
    std::once_flag once;
    std::atomic<bool> done{false};

    ~Registration() {
        if (done.load()) {
#if defined(NEMO_SPEECH_CUDA_KERNELS_ENABLED)
            unregister_cuda_ops_impl();
#endif
            unregister_cpu_ops_impl();
        }
    }
};

Registration g_registration;

}  // namespace
#endif

void
register_cuda_ops() {
#if defined(NEMO_SPEECH_GGML_PATCHED)
    // All or nothing. A failed attempt removes what it added, which needs no memory, and throws:
    // call_once then lets the next call try again.
    std::call_once(g_registration.once, []() {
        bool ok = true;
#if defined(NEMO_SPEECH_CUDA_KERNELS_ENABLED)
        ok = register_cuda_ops_impl();
#endif
        ok = ok && register_cpu_ops_impl();
        if (!ok) {
#if defined(NEMO_SPEECH_CUDA_KERNELS_ENABLED)
            unregister_cuda_ops_impl();
#endif
            unregister_cpu_ops_impl();
            throw std::bad_alloc();
        }
        g_registration.done.store(true);
    });
#endif
}

#if defined(NEMO_SPEECH_GGML_PATCHED)

namespace {

struct ggml_tensor*
fused_attention_impl(
    struct ggml_context* ctx, struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v,
    struct ggml_tensor* p, struct ggml_tensor* bias_u, struct ggml_tensor* bias_v,
    struct ggml_tensor* mask, struct ggml_tensor* kv_cache, struct ggml_tensor* slot_ids,
    struct ggml_tensor* cache_state, int64_t cache_len, float scale, bool merge_heads) {
    register_cuda_ops();

    GGML_ASSERT(q->nb[0] == ggml_type_size(q->type));
    GGML_ASSERT(k->nb[0] == ggml_type_size(k->type));
    GGML_ASSERT(v->nb[0] == ggml_type_size(v->type));
    GGML_ASSERT(k->type == v->type);
    const bool relative = p != nullptr;
    GGML_ASSERT(relative == (bias_u != nullptr));
    GGML_ASSERT(relative == (bias_v != nullptr));
    if (relative) {
        GGML_ASSERT(p->type == k->type);
        GGML_ASSERT(p->nb[0] == ggml_type_size(p->type));
        GGML_ASSERT(ggml_is_contiguous(bias_u));
        GGML_ASSERT(ggml_is_contiguous(bias_v));
    }

    const int64_t d_k = q->ne[0];
    const int64_t chunk_len = k->ne[1];
    const int64_t kv_len = cache_len + chunk_len;
    const int64_t q_len = q->ne[1];
    const int64_t n_head = q->ne[2];

    GGML_ASSERT(k->ne[0] == d_k && v->ne[0] == d_k);
    if (relative) {
        GGML_ASSERT(p->ne[0] == d_k);
        GGML_ASSERT(bias_u->ne[0] == d_k && bias_v->ne[0] == d_k);
        GGML_ASSERT(p->ne[1] >= kv_len + q_len - 1);
    }
    GGML_ASSERT(v->ne[1] == chunk_len);
    GGML_ASSERT(cache_len >= 0);
    GGML_ASSERT((kv_cache == nullptr) == (slot_ids == nullptr));
    GGML_ASSERT((kv_cache == nullptr) == (cache_state == nullptr));
    if (kv_cache) {
        GGML_ASSERT(cache_len > 0);
        GGML_ASSERT(kv_cache->type == GGML_TYPE_F32 && ggml_is_contiguous(kv_cache));
        GGML_ASSERT(kv_cache->ne[0] == d_k * n_head * cache_len);
        GGML_ASSERT(kv_cache->ne[2] == 2 && kv_cache->ne[3] == 1);
        GGML_ASSERT(slot_ids->type == GGML_TYPE_I32 && ggml_is_contiguous(slot_ids));
        GGML_ASSERT(slot_ids->ne[0] == q->ne[3]);
        GGML_ASSERT(cache_state->type == GGML_TYPE_I32 && ggml_is_contiguous(cache_state));
        GGML_ASSERT(cache_state->ne[0] == q->ne[3]);
        GGML_ASSERT(cache_state->ne[1] == 1 || cache_state->ne[1] == 2);
    } else {
        GGML_ASSERT(cache_len == 0);
    }
    if (mask) {
        GGML_ASSERT(ggml_is_contiguous(mask));
        GGML_ASSERT(mask->ne[0] == kv_len);
        if (kv_cache) {
            GGML_ASSERT(mask->ne[1] == 1 || mask->ne[1] == q->ne[3]);
            GGML_ASSERT(mask->ne[2] == 1 && mask->ne[3] == 1);
        } else {
            GGML_ASSERT(mask->ne[1] == 1 || mask->ne[1] == q_len);
            GGML_ASSERT(mask->ne[2] == 1 && (mask->ne[3] == 1 || mask->ne[3] == q->ne[3]));
        }
    }

    struct ggml_tensor* args[10] = {
        q, k, v, p, bias_u, bias_v, mask, kv_cache, slot_ids, cache_state,
    };
    FusedAttnParams params{};
    params.scale = scale;
    params.cache_len = static_cast<int32_t>(cache_len);

    struct ggml_tensor* result = ggml_custom_op_ext(
        ctx, GGML_TYPE_F32, q->ne[0], q->ne[1], q->ne[2], q->ne[3], args, 10, kOpFusedAttn, &params,
        sizeof(params));

    if (merge_heads) {
        const size_t ts = ggml_type_size(result->type);
        result->nb[0] = ts;
        result->nb[2] = static_cast<size_t>(d_k) * ts;
        result->nb[1] = static_cast<size_t>(d_k) * static_cast<size_t>(n_head) * ts;
        result->nb[3] = static_cast<size_t>(d_k) * static_cast<size_t>(n_head) *
                        static_cast<size_t>(q_len) * ts;
    }

    return result;
}

}  // namespace

struct ggml_tensor*
fused_relpos_attn(
    struct ggml_context* ctx, struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v,
    struct ggml_tensor* p, struct ggml_tensor* bias_u, struct ggml_tensor* bias_v,
    struct ggml_tensor* mask, float scale, bool merge_heads) {
    return fused_attention_impl(
        ctx, q, k, v, p, bias_u, bias_v, mask, nullptr, nullptr, nullptr, 0, scale, merge_heads);
}

void
fused_attn_set_tensor_cores(struct ggml_tensor* a, bool enable) {
    GGML_ASSERT(ggml_custom_op_ext_id(a) == kOpFusedAttn);
    // the payload lives in the node's op_params
    auto* params = static_cast<FusedAttnParams*>(const_cast<void*>(ggml_custom_op_ext_params(a)));
    params->tensor_cores = enable ? 1 : 0;
}

struct ggml_tensor*
fused_relpos_attn_cached(
    struct ggml_context* ctx, struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v,
    struct ggml_tensor* p, struct ggml_tensor* bias_u, struct ggml_tensor* bias_v,
    struct ggml_tensor* mask, struct ggml_tensor* kv_cache, struct ggml_tensor* slot_ids,
    struct ggml_tensor* cache_state, int64_t cache_len, float scale, bool merge_heads) {
    return fused_attention_impl(
        ctx, q, k, v, p, bias_u, bias_v, mask, kv_cache, slot_ids, cache_state, cache_len, scale,
        merge_heads);
}

struct ggml_tensor*
fused_attn_cached(
    struct ggml_context* ctx, struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v,
    struct ggml_tensor* mask, struct ggml_tensor* kv_cache, struct ggml_tensor* slot_ids,
    struct ggml_tensor* cache_state, int64_t cache_len, float scale, bool merge_heads) {
    return fused_attention_impl(
        ctx, q, k, v, nullptr, nullptr, nullptr, mask, kv_cache, slot_ids, cache_state, cache_len,
        scale, merge_heads);
}

struct ggml_tensor*
conv1d_fused(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* cache,
    struct ggml_tensor* w_packed, struct ggml_tensor* bias, struct ggml_tensor* alpha,
    struct ggml_tensor* alpha_inv, int kernel, int dilation, int cout, int snake_channels,
    float slope) {
    register_cuda_ops();

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(w_packed->type == GGML_TYPE_F16);
    GGML_ASSERT(w_packed->ne[2] == kernel);
    GGML_ASSERT(w_packed->ne[0] >= x->ne[1] && (w_packed->ne[0] % 16) == 0);
    GGML_ASSERT(w_packed->ne[1] >= cout && (w_packed->ne[1] % 16) == 0);
    GGML_ASSERT(bias == nullptr || ggml_nelements(bias) == cout);
    const int64_t pad = static_cast<int64_t>(kernel - 1) * dilation;
    GGML_ASSERT(
        cache == nullptr ||
        (cache->type == GGML_TYPE_F32 && cache->ne[0] == pad && cache->ne[1] == x->ne[1]));
    GGML_ASSERT(cache != nullptr || pad == 0);
    GGML_ASSERT((alpha == nullptr) == (alpha_inv == nullptr));
    const int64_t cache_len = cache ? cache->ne[0] : 0;
    const int64_t t_out = cache_len + x->ne[0] - pad;
    GGML_ASSERT(t_out > 0);

    struct ggml_tensor* args[6] = {x, w_packed, bias, cache, alpha, alpha_inv};
    Conv1dFusedParams params{};
    params.slope = slope;
    params.snake_channels = snake_channels;
    params.cout = cout;
    params.max_pad = static_cast<int32_t>(pad);
    params.kernels[0] = static_cast<uint16_t>(kernel);
    params.dilations[0] = static_cast<uint16_t>(dilation);
    params.groups = 1;
    params.has_alpha = alpha != nullptr ? 1 : 0;
    params.shared_input = 0;
    params.residual_shared = 0;

    return ggml_custom_op_ext(
        ctx, GGML_TYPE_F32, t_out, cout, 1, 1, args, 6, kOpConv1dFused, &params, sizeof(params));
}

struct ggml_tensor*
conv1d_fused_grouped(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* cache,
    struct ggml_tensor* w_packed, struct ggml_tensor* bias, struct ggml_tensor* alpha,
    struct ggml_tensor* alpha_inv, struct ggml_tensor* residual, int groups, const int* kernels,
    const int* dilations, int cout, int snake_channels, float slope, bool shared_input,
    bool residual_shared) {
    register_cuda_ops();

    GGML_ASSERT(groups >= 1 && groups <= 3);
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(w_packed->type == GGML_TYPE_F16);
    const int64_t cin = shared_input ? x->ne[1] : x->ne[1] / groups;
    GGML_ASSERT(shared_input || x->ne[1] == cin * groups);
    int max_pad = 0;
    for (int g = 0; g < groups; ++g) {
        GGML_ASSERT(kernels[g] >= 1 && dilations[g] >= 1);
        const int pad = (kernels[g] - 1) * dilations[g];
        max_pad = pad > max_pad ? pad : max_pad;
    }
    GGML_ASSERT(
        cache == nullptr ||
        (cache->type == GGML_TYPE_F32 && cache->ne[0] == max_pad && cache->ne[1] == x->ne[1]));
    GGML_ASSERT(cache != nullptr || max_pad == 0);
    GGML_ASSERT(bias == nullptr || ggml_nelements(bias) == static_cast<int64_t>(cout) * groups);
    GGML_ASSERT((alpha == nullptr) == (alpha_inv == nullptr));
    GGML_ASSERT(
        residual == nullptr ||
        (residual->type == GGML_TYPE_F32 && residual->ne[0] == x->ne[0] &&
         residual->ne[1] == (residual_shared ? cout : static_cast<int64_t>(cout) * groups)));
    const int64_t t_out = x->ne[0];

    struct ggml_tensor* args[7] = {x, w_packed, bias, cache, alpha, alpha_inv, residual};
    Conv1dFusedParams params{};
    params.slope = slope;
    params.snake_channels = snake_channels;
    params.cout = cout;
    params.max_pad = max_pad;
    params.kernels[0] = static_cast<uint16_t>(kernels[0]);
    params.kernels[1] = static_cast<uint16_t>(kernels[1 % groups]);
    params.kernels[2] = static_cast<uint16_t>(kernels[2 % groups]);
    params.dilations[0] = static_cast<uint16_t>(dilations[0]);
    params.dilations[1] = static_cast<uint16_t>(dilations[1 % groups]);
    params.dilations[2] = static_cast<uint16_t>(dilations[2 % groups]);
    params.groups = static_cast<uint8_t>(groups);
    params.has_alpha = alpha != nullptr ? 1 : 0;
    params.shared_input = shared_input ? 1 : 0;
    params.residual_shared = residual_shared ? 1 : 0;

    return ggml_custom_op_ext(
        ctx, GGML_TYPE_F32, t_out, static_cast<int64_t>(cout) * groups, 1, 1, args, 7,
        kOpConv1dFused, &params, sizeof(params));
}

struct ggml_tensor*
conformer_conv_dw(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* valid,
    struct ggml_tensor* w, struct ggml_tensor* dw_bias, struct ggml_tensor* mean,
    struct ggml_tensor* var, struct ggml_tensor* gamma, struct ggml_tensor* beta,
    struct ggml_tensor* eps, enum ggml_type type) {
    register_cuda_ops();

    const int64_t C = x->ne[0] / 2;
    const int64_t K = w->ne[0];
    GGML_ASSERT(
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == 2 * C && x->ne[3] == 1);
    GGML_ASSERT(w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16);
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_nelements(w) == K * C && K % 2 == 1);
    GGML_ASSERT(
        valid == nullptr || (valid->type == GGML_TYPE_F32 && ggml_is_contiguous(valid) &&
                             ggml_nelements(valid) == x->ne[1] * x->ne[2]));
    struct ggml_tensor* per_channel[] = {dw_bias, mean, var, gamma, beta};
    for (int i = 0; i < 5; ++i) {
        GGML_ASSERT(
            per_channel[i] == nullptr
                ? i == 0
                : per_channel[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(per_channel[i]) &&
                      ggml_nelements(per_channel[i]) == C);
    }
    GGML_ASSERT(eps->type == GGML_TYPE_F32 && ggml_nelements(eps) == 1);
    GGML_ASSERT(type == GGML_TYPE_F32 || type == GGML_TYPE_F16);

    struct ggml_tensor* args[9] = {x, valid, w, dw_bias, mean, var, gamma, beta, eps};
    return ggml_custom_op_ext(
        ctx, type, C, x->ne[1], x->ne[2], 1, args, 9, kOpConformerConvDw, nullptr, 0);
}

struct ggml_tensor*
conv_stem(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* w,
    struct ggml_tensor* bias, struct ggml_tensor* mask) {
    register_cuda_ops();

    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[2] == 1);
    GGML_ASSERT((w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16) && ggml_is_contiguous(w));
    GGML_ASSERT(w->ne[0] == 3 && w->ne[1] == 3 && w->ne[2] == 1);
    const int64_t C = w->ne[3];
    const int64_t OW = (x->ne[0] - 1) / 2 + 1;
    const int64_t OH = (x->ne[1] - 1) / 2 + 1;
    GGML_ASSERT(
        bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) && ggml_nelements(bias) == C);
    GGML_ASSERT(
        mask == nullptr || (mask->type == GGML_TYPE_F32 && ggml_is_contiguous(mask) &&
                            ggml_nelements(mask) == OH * x->ne[3]));

    struct ggml_tensor* args[4] = {x, w, bias, mask};
    return ggml_custom_op_ext(
        ctx, GGML_TYPE_F32, OW, OH, C, x->ne[3], args, 4, kOpConvStem, nullptr, 0);
}

struct ggml_tensor*
conv_pointwise(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* w,
    struct ggml_tensor* bias, struct ggml_tensor* mask) {
    register_cuda_ops();

    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    GGML_ASSERT((w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16) && ggml_is_contiguous(w));
    const int64_t C = x->ne[2];
    const int64_t O = ggml_nelements(w) / C;
    GGML_ASSERT(ggml_nelements(w) == C * O);
    GGML_ASSERT(
        bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) && ggml_nelements(bias) == O);
    GGML_ASSERT(
        mask == nullptr || (mask->type == GGML_TYPE_F32 && ggml_is_contiguous(mask) &&
                            ggml_nelements(mask) == x->ne[1] * x->ne[3]));

    struct ggml_tensor* args[4] = {x, w, bias, mask};
    return ggml_custom_op_ext(
        ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], O, x->ne[3], args, 4, kOpConvPointwise, nullptr, 0);
}

struct ggml_tensor*
stft_power(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* window, int hop, int p0,
    StftAlgo algo) {
    register_cuda_ops();

    const int64_t n_fft = ggml_nelements(window);
    GGML_ASSERT(
        x->type == GGML_TYPE_F32 && window->type == GGML_TYPE_F32 && ggml_is_contiguous(window));
    GGML_ASSERT(x->nb[0] == sizeof(float) && x->ne[1] == 1 && x->ne[3] == 1);
    GGML_ASSERT(n_fft >= 2 && hop > 0 && p0 >= 0);
    const bool pow2 = (n_fft & (n_fft - 1)) == 0;
    if (algo == kStftAlgoAuto) {
        algo = pow2 ? kStftAlgoRadix2 : kStftAlgoBluestein;
    }
    // radix-2 up to 4096 points; Bluestein (a 2^k >= 2N - 1 transform in shared memory) up to 2048
    GGML_ASSERT(
        algo == kStftAlgoRadix2 ? pow2 && n_fft <= 4096
                                : algo == kStftAlgoBluestein && n_fft <= 2048);
    const int64_t n_frames = (x->ne[0] + 2 * p0 - n_fft) / hop + 1;
    GGML_ASSERT(n_frames > 0);

    struct ggml_tensor* args[2] = {x, window};
    const StftPowerParams params{hop, p0, static_cast<int32_t>(algo)};
    return ggml_custom_op_ext(
        ctx, GGML_TYPE_F32, n_fft / 2 + 1, n_frames, x->ne[2], 1, args, 2, kOpStftPower, &params,
        sizeof(params));
}

struct ggml_tensor*
fused_attn_window(
    struct ggml_context* ctx, struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v,
    struct ggml_tensor* kv, struct ggml_tensor* slot_ids, struct ggml_tensor* done, int ctx_len,
    float scale, float rope_base) {
    register_cuda_ops();

    const int64_t d_k = q->ne[0], n_head = q->ne[1], T = q->ne[2], B = q->ne[3];
    GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32);
    GGML_ASSERT(d_k == 64 && ggml_are_same_shape(q, k) && ggml_are_same_shape(q, v));
    GGML_ASSERT(
        q->nb[0] == sizeof(float) && k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float));
    GGML_ASSERT(T % 16 == 0);
    GGML_ASSERT(kv->type == GGML_TYPE_F16 && ggml_is_contiguous(kv));
    GGML_ASSERT(kv->ne[0] == d_k && kv->ne[2] == n_head && kv->ne[3] % 2 == 0);
    GGML_ASSERT(ctx_len >= 0 && kv->ne[1] >= ctx_len + T);
    GGML_ASSERT(rope_base >= 0.0f);
    GGML_ASSERT(
        slot_ids->type == GGML_TYPE_I32 && ggml_is_contiguous(slot_ids) && slot_ids->ne[0] == B);
    GGML_ASSERT(done->type == GGML_TYPE_I32 && ggml_is_contiguous(done) && done->ne[0] == B);

    // The kernels read the sources at these indices.
    struct ggml_tensor* args[10] = {q,       k,       v,  nullptr,  nullptr,
                                    nullptr, nullptr, kv, slot_ids, done};
    const WindowAttnParams params{scale, ctx_len, rope_base};
    return ggml_custom_op_ext(
        ctx, GGML_TYPE_F32, d_k * n_head, T, B, 1, args, 10, kOpFusedAttnWindow, &params,
        sizeof(params));
}

struct ggml_tensor*
fused_attn_slot(
    struct ggml_context* ctx, struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v,
    struct ggml_tensor* k_cache, struct ggml_tensor* v_cache, struct ggml_tensor* slot_ids,
    struct ggml_tensor* pos, struct ggml_tensor* inv_freq, float scale) {
    register_cuda_ops();

    const int64_t d_k = q->ne[0], n_head = q->ne[1], R = q->ne[2];
    GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32);
    GGML_ASSERT(d_k <= 64 && d_k % 8 == 0 && q->ne[3] == 1);
    GGML_ASSERT(ggml_are_same_shape(q, k) && ggml_are_same_shape(q, v));
    GGML_ASSERT(
        q->nb[0] == sizeof(float) && k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float));
    GGML_ASSERT(k_cache->type == GGML_TYPE_F16 && ggml_is_contiguous(k_cache));
    GGML_ASSERT(v_cache->type == GGML_TYPE_F16 && ggml_is_contiguous(v_cache));
    GGML_ASSERT(ggml_are_same_shape(k_cache, v_cache));
    GGML_ASSERT(k_cache->ne[0] == d_k && k_cache->ne[2] == n_head);
    GGML_ASSERT(
        slot_ids->type == GGML_TYPE_I32 && ggml_is_contiguous(slot_ids) && slot_ids->ne[0] == R);
    GGML_ASSERT(pos->type == GGML_TYPE_I32 && ggml_is_contiguous(pos) && pos->ne[0] == R);
    GGML_ASSERT(
        inv_freq == nullptr || (inv_freq->type == GGML_TYPE_F32 && ggml_is_contiguous(inv_freq) &&
                                inv_freq->ne[0] == d_k / 2));

    // The kernels read the sources at these indices.
    struct ggml_tensor* args[10] = {q,       k,       v,       v_cache,  inv_freq,
                                    nullptr, nullptr, k_cache, slot_ids, pos};
    const SlotAttnParams params{scale};
    return ggml_custom_op_ext(
        ctx, GGML_TYPE_F32, d_k * n_head, R, 1, 1, args, 10, kOpFusedAttnSlot, &params,
        sizeof(params));
}

struct ggml_tensor*
conv_transpose1d_stream(
    struct ggml_context* ctx, struct ggml_tensor* z, struct ggml_tensor* dw,
    struct ggml_tensor* carry, struct ggml_tensor* slots, struct ggml_tensor* bias, int stride,
    int cout, ConvStreamAct act_copy, enum ggml_type out_type) {
    register_cuda_ops();

    const int64_t h = (int64_t)stride * cout, T = z->ne[1], n = z->ne[2];
    GGML_ASSERT(z->type == GGML_TYPE_F32 || z->type == GGML_TYPE_F16);
    GGML_ASSERT(z->ne[0] == (dw ? cout : 2 * h) && z->ne[3] == 1);
    GGML_ASSERT(dw == nullptr || (dw->type == GGML_TYPE_F32 && ggml_nelements(dw) == 2 * h));
    GGML_ASSERT(
        (carry->type == GGML_TYPE_F32 || carry->type == GGML_TYPE_F16) && carry->ne[0] == h);
    GGML_ASSERT(slots->type == GGML_TYPE_I32 && ggml_nelements(slots) == n);
    GGML_ASSERT(bias == nullptr || (bias->type == GGML_TYPE_F32 && ggml_nelements(bias) == cout));
    GGML_ASSERT(out_type == GGML_TYPE_F32 || out_type == GGML_TYPE_F16);

    struct ggml_tensor* args[5] = {z, dw, carry, slots, bias};
    const ConvTransposeStreamParams params{stride, act_copy};
    return ggml_custom_op_ext(
        ctx, out_type, cout, stride * T, n, act_copy != kConvStreamActNone ? 2 : 1, args, 5,
        kOpConvTranspose1dStream, &params, sizeof(params));
}

struct ggml_tensor*
matmul_bi(
    struct ggml_context* ctx, struct ggml_tensor* w, struct ggml_tensor* x,
    const MatMulBiFusion& f) {
    register_cuda_ops();

    GGML_ASSERT(x->type == GGML_TYPE_F32 && w->ne[0] == x->ne[0]);
    GGML_ASSERT(f.layer_norm || (!f.ln_w && !f.ln_b && !f.mod_scale));
    GGML_ASSERT((f.mod_scale == nullptr) == (f.mod_shift == nullptr));
    GGML_ASSERT(!f.gate || (f.bias && f.res && f.act < 0));
    GGML_ASSERT(f.act < 0 || !f.res);
    const int64_t m = w->ne[1];
    for (const ggml_tensor* t : {f.ln_w, f.ln_b}) {
        GGML_ASSERT(!t || (t->type == GGML_TYPE_F32 && ggml_nelements(t) == x->ne[0]));
    }
    for (const ggml_tensor* t : {f.mod_scale, f.mod_shift}) {
        GGML_ASSERT(!t || (t->type == GGML_TYPE_F32 && ggml_are_same_shape(t, x)));
    }
    GGML_ASSERT(!f.bias || (f.bias->type == GGML_TYPE_F32 && ggml_nelements(f.bias) == m));

    struct ggml_tensor* args[9] = {w,           x,      f.ln_w, f.ln_b, f.mod_scale,
                                   f.mod_shift, f.bias, f.gate, f.res};
    MatMulBiParams params{};
    params.eps = f.eps;
    params.flags = (f.layer_norm ? kMatMulBiLayerNorm : 0) | (f.gemm ? kMatMulBiGemm : 0);
    params.act = f.act;
    struct ggml_tensor* result = ggml_custom_op_ext(
        ctx, GGML_TYPE_F32, m, x->ne[1], x->ne[2], x->ne[3], args, 9, kOpMatMulBi, &params,
        sizeof(params));
    for (const ggml_tensor* t : {f.gate, f.res}) {
        GGML_ASSERT(!t || (t->type == GGML_TYPE_F32 && ggml_are_same_shape(t, result)));
    }
    return result;
}

#endif  // defined(NEMO_SPEECH_GGML_PATCHED)

}  // namespace nemo_speech::kernels
