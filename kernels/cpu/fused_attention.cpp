// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Reference CPU forward of the fused attention op (kOpFusedAttn), with the CUDA kernel's
// semantics. Q is [d_k, q_len, n_head, batch] F32; K/V (and the relative-position table P) are
// F32 or F16. Cached form: keys are the cache_len rows of the slot's circular cache (logical row
// j at physical (ring_head + j) % cache_len, the oldest first) followed by the chunk_len new
// rows; with a [batch, 2] cache_state only the newest valid_len cached rows are attended. After
// every thread has read the cache, the chunk is appended at ring_head (the caller advances it).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "custom_ops.h"
#include "ggml-cpu.h"

namespace nemo_speech::kernels {

namespace {

// IEEE half to float. The conversion is exact, so it matches every other implementation.
inline float
half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exponent = (h >> 10) & 0x1Fu;
    uint32_t mantissa = h & 0x3FFu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            // subnormal: shift the leading one into the implicit position
            int shift = 0;
            while ((mantissa & 0x400u) == 0) {
                mantissa <<= 1;
                ++shift;
            }
            mantissa &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(127 - 15 - shift + 1) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1Fu) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float
load(const char* base, ggml_type type, size_t idx) {
    return type == GGML_TYPE_F16 ? half_to_float(reinterpret_cast<const uint16_t*>(base)[idx])
                                 : reinterpret_cast<const float*>(base)[idx];
}

}  // namespace

bool
fused_attention_cpu_supports(const struct ggml_tensor* op) {
    const ggml_tensor* k = op->src[1];
    const ggml_tensor* v = op->src[2];
    const ggml_tensor* p = op->src[3];
    return op->src[0] != nullptr && k != nullptr && v != nullptr &&
           (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16) && v->type == k->type &&
           (p == nullptr || p->type == k->type);
}

void
fused_attention_cpu_compute(const struct ggml_cpu_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    const ggml_tensor* q = dst->src[0];
    const ggml_tensor* k = dst->src[1];
    const ggml_tensor* v = dst->src[2];
    const ggml_tensor* p = dst->src[3];
    const ggml_tensor* bias_u = dst->src[4];
    const ggml_tensor* bias_v = dst->src[5];
    const ggml_tensor* mask = dst->src[6];
    ggml_tensor* kv_cache = dst->src[7];
    const ggml_tensor* slot_ids = dst->src[8];
    const ggml_tensor* cache_state = dst->src[9];
    const bool cached = kv_cache != nullptr;
    const bool relative = p != nullptr;

    GGML_ASSERT(q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(k->type == v->type && (!relative || p->type == k->type));

    FusedAttnParams params{};
    std::memcpy(&params, ggml_custom_op_ext_params(dst), sizeof(params));

    const int64_t d_k = q->ne[0];
    const int64_t q_len = q->ne[1];
    const int64_t n_head = q->ne[2];
    const int64_t batch = q->ne[3];
    const int64_t chunk_len = k->ne[1];
    const int64_t cache_len = cached ? params.cache_len : 0;
    const int64_t kv_len = cache_len + chunk_len;
    const float scale = params.scale;

    const int64_t n_feat = d_k * n_head;
    const int64_t cache_ss = cached ? static_cast<int64_t>(kv_cache->nb[1] / sizeof(float)) : 0;
    const int64_t cache_sp = cached ? static_cast<int64_t>(kv_cache->nb[2] / sizeof(float)) : 0;
    const int32_t* slots = cached ? static_cast<const int32_t*>(slot_ids->data) : nullptr;
    const int32_t* ring_heads = cached ? static_cast<const int32_t*>(cache_state->data) : nullptr;
    const int32_t* active_lens =
        cached && cache_state->ne[1] == 2 ? ring_heads + cache_state->ne[0] : nullptr;

    // Mask strides (in floats) between queries and between batch items, as in the CUDA kernel.
    const int64_t m_sq = (mask && !cached && mask->ne[1] == q_len && q_len > 1)
                             ? static_cast<int64_t>(mask->nb[1] / sizeof(float))
                             : 0;
    const int64_t m_sb =
        (mask && batch > 1 &&
         ((cached && mask->ne[1] == batch) || (!cached && mask->ne[3] == batch)))
            ? static_cast<int64_t>((cached ? mask->nb[1] : mask->nb[3]) / sizeof(float))
            : 0;

    const int ith = ctx->ith;
    const int nth = ctx->nth;
    // Per thread: scores over every key, plus the biased queries.
    thread_local std::vector<float> scratch;
    scratch.resize(static_cast<size_t>(kv_len + 2 * d_k));
    float* sc = scratch.data();
    float* qu = sc + kv_len;
    float* qv = qu + d_k;

    // key j of batch item b, head h (logical order: cached rows, then the chunk)
    auto key_ptr = [&](const ggml_tensor* src, int plane, int64_t b, int64_t h, int64_t j,
                       int64_t& idx) -> const char* {
        if (cached && j < cache_len) {
            int64_t phys = ring_heads[b] + j;
            if (phys >= cache_len) {
                phys -= cache_len;
            }
            const float* base =
                static_cast<const float*>(kv_cache->data) + plane * cache_sp + slots[b] * cache_ss;
            idx = phys * n_feat + h * d_k;
            return reinterpret_cast<const char*>(base);
        }
        const int64_t jj = j - cache_len;
        idx = 0;
        return static_cast<const char*>(src->data) + b * src->nb[3] + h * src->nb[2] +
               jj * src->nb[1];
    };

    const int64_t n_rows = batch * n_head * q_len;
    for (int64_t row = ith; row < n_rows; row += nth) {
        const int64_t i = row % q_len;
        const int64_t h = (row / q_len) % n_head;
        const int64_t b = row / (q_len * n_head);
        const float* qrow = reinterpret_cast<const float*>(
            static_cast<const char*>(q->data) + b * q->nb[3] + h * q->nb[2] + i * q->nb[1]);
        for (int64_t d = 0; d < d_k; ++d) {
            qu[d] =
                qrow[d] + (relative ? static_cast<const float*>(bias_u->data)[h * d_k + d] : 0.0f);
            qv[d] =
                qrow[d] + (relative ? static_cast<const float*>(bias_v->data)[h * d_k + d] : 0.0f);
        }
        const float* mrow =
            mask ? static_cast<const float*>(mask->data) + b * m_sb + i * m_sq : nullptr;
        const int64_t key_begin = active_lens ? cache_len - active_lens[b] : 0;

        float mx = -INFINITY;
        for (int64_t j = key_begin; j < kv_len; ++j) {
            int64_t idx = 0;
            const char* kb = key_ptr(k, 0, b, h, j, idx);
            const ggml_type kt = (cached && j < cache_len) ? GGML_TYPE_F32 : k->type;
            float s = 0.0f;
            for (int64_t d = 0; d < d_k; ++d) {
                s += load(kb, kt, idx + d) * qu[d];
            }
            if (relative) {
                const int64_t r = (q_len - 1) + j - i;  // rel-shift index
                const char* pr = static_cast<const char*>(p->data) + h * p->nb[2] + r * p->nb[1];
                float bd = 0.0f;
                for (int64_t d = 0; d < d_k; ++d) {
                    bd += load(pr, p->type, d) * qv[d];
                }
                s += bd;
            }
            s = s * scale + (mrow ? mrow[j] : 0.0f);
            sc[j] = s;
            mx = std::max(mx, s);
        }
        float sum = 0.0f;
        for (int64_t j = key_begin; j < kv_len; ++j) {
            const float e = mx > -INFINITY ? std::exp(sc[j] - mx) : 0.0f;
            sc[j] = e;
            sum += e;
        }
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        float* out = reinterpret_cast<float*>(
            static_cast<char*>(dst->data) + b * dst->nb[3] + h * dst->nb[2] + i * dst->nb[1]);
        for (int64_t d = 0; d < d_k; ++d) {
            out[d] = 0.0f;
        }
        for (int64_t j = key_begin; j < kv_len; ++j) {
            int64_t idx = 0;
            const char* vb = key_ptr(v, 1, b, h, j, idx);
            const ggml_type vt = (cached && j < cache_len) ? GGML_TYPE_F32 : v->type;
            const float w = sc[j];
            for (int64_t d = 0; d < d_k; ++d) {
                out[d] += w * load(vb, vt, idx + d);
            }
        }
        for (int64_t d = 0; d < d_k; ++d) {
            out[d] *= inv;
        }
    }

    if (!cached) {
        return;
    }
    // Append the chunk's last min(cache_len, chunk_len) rows at ring_head once every thread has
    // finished reading the cache.
    ggml_cpu_custom_op_barrier(ctx);
    const int64_t append = std::min(cache_len, chunk_len);
    const int64_t n_jobs = batch * 2 * n_head;
    for (int64_t job = ith; job < n_jobs; job += nth) {
        const int64_t h = job % n_head;
        const int plane = static_cast<int>((job / n_head) % 2);
        const int64_t b = job / (2 * n_head);
        // One worker per physical slot, head and plane. Padded batches can contain the same slot
        // multiple times.
        int64_t first = 0;
        while (slots[first] != slots[b]) {
            ++first;
        }
        if (first != b) {
            continue;
        }
        for (int64_t lane = b; lane < batch; ++lane) {
            if (slots[lane] != slots[b]) {
                continue;
            }
            const ggml_tensor* src = plane == 0 ? k : v;
            float* base =
                static_cast<float*>(kv_cache->data) + plane * cache_sp + slots[b] * cache_ss;
            for (int64_t j = 0; j < append; ++j) {
                const int64_t src_j = chunk_len - append + j;
                int64_t phys = ring_heads[lane] + j;
                if (phys >= cache_len) {
                    phys -= cache_len;
                }
                const char* row = static_cast<const char*>(src->data) + lane * src->nb[3] +
                                  h * src->nb[2] + src_j * src->nb[1];
                float* dst_row = base + phys * n_feat + h * d_k;
                for (int64_t d = 0; d < d_k; ++d) {
                    dst_row[d] = load(row, src->type, d);
                }
            }
        }
    }
}

void
register_cpu_ops_impl() {
    ggml_cpu_register_custom_op(
        kOpFusedAttn, fused_attention_cpu_supports, fused_attention_cpu_compute);
}

void
unregister_cpu_ops_impl() {
    ggml_cpu_unregister_custom_op(kOpFusedAttn, fused_attention_cpu_compute);
}

}  // namespace nemo_speech::kernels
