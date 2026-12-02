// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "custom_ops.h"

#include <atomic>
#include <cstring>
#include <mutex>

namespace nemo_speech::kernels {

#if defined(NEMO_SPEECH_CUDA_KERNELS_ENABLED)
void register_cuda_ops_impl();
void unregister_cuda_ops_impl();

namespace {

// These kernels are linked statically, so each library that uses them registers its own copy with
// ggml-cuda. Remove the copy when its library is unloaded: ggml-cuda can stay loaded for another
// library, and must not call into code that is gone.
struct Registration {
    std::once_flag once;
    std::atomic<bool> done{false};

    ~Registration() {
        if (done.load()) {
            unregister_cuda_ops_impl();
        }
    }
};

Registration g_registration;

}  // namespace
#endif

void
register_cuda_ops() {
#if defined(NEMO_SPEECH_CUDA_KERNELS_ENABLED)
    std::call_once(g_registration.once, []() {
        register_cuda_ops_impl();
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
    const bool relative = p != nullptr;
    GGML_ASSERT(relative == (bias_u != nullptr));
    GGML_ASSERT(relative == (bias_v != nullptr));
    if (relative) {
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

#endif  // defined(NEMO_SPEECH_GGML_PATCHED)

}  // namespace nemo_speech::kernels
