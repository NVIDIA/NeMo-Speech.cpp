// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cublas_v2.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "cuda_common.cuh"
#include "custom_ops.h"

// Fused multi-head attention with optional relative-position terms and a
// persistent circular K/V cache.
//
// The generic path uses one block per (head, query, batch). Scores, optional
// relative-position terms, softmax, and the attn*V context are computed in one
// kernel, so intermediate score matrices are not written to global memory.
//
// Operand addressing is fully stride-driven (strides read from each tensor's
// nb[] by the host wrapper, in elements): Q/K/V may be non-contiguous views —
// e.g. the Q slice of a fused-QKV projection, or a feat-major [n_feat, kv]
// K/V window — as long as d_k stays innermost-contiguous (asserted by the op
// constructor; the vectorized loads rely on it). P is [d_k, pos_len, n_head]
// with pos_len = kv + q - 1 rows addressable; bu/bv are [d_k, n_head];
// mask is [kv] (shared), [kv, q] (offline per-query), or [kv, batch]
// (streaming per-stream) additive (0 / -inf), or NULL.
// Output ctx is [d_k, q, n_head, batch] logical; with the merge_heads op flag
// its memory layout is head-merged ([d_k+h*d_k] innermost, i.e. a plain
// (n_feat, q, batch) matrix), so the output projection consumes it without a
// permute copy.
//
// Requires d_k to be a power of two (the softmax reduction halves blockDim.x).

// K/V/P are templated: F16 operands halve the dominant re-read traffic when
// the caller stages them; F32 operands skip the staging casts entirely. All
// math stays in F32 either way.

static constexpr int RELPOS_ATTN_DK_128 = 128;
static constexpr int RELPOS_ATTN_WARPS_128 = RELPOS_ATTN_DK_128 / 32;
static constexpr int RELPOS_ATTN_CC_SM100 = 1000;

static __device__ __forceinline__ float
attention_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

// Unlike attention_warp_sum(), return the complete sum to every lane. The
// register-resident Q=2 kernel needs each lane to retain the softmax weight
// for the four V features it accumulates.
static __device__ __forceinline__ float
attention_warp_all_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffff, value, offset);
    }
    return value;
}

static __device__ __forceinline__ float4
attention_load4(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

static __device__ __forceinline__ float4
attention_load4(const half* ptr) {
    const int2 packed = *reinterpret_cast<const int2*>(ptr);
    const half2* values = reinterpret_cast<const half2*>(&packed);
    return make_float4(
        __low2float(values[0]), __high2float(values[0]), __low2float(values[1]),
        __high2float(values[1]));
}

template <typename T, bool Cached>
static __device__ __forceinline__ float4
attention_load_kv4(
    const T* chunk_head, const float* cache_head, int j, int cache_len, int ring_head,
    long chunk_sj, long cache_sj, int d4) {
    if constexpr (Cached) {
        if (j < cache_len) {
            int physical_j = ring_head + j;
            if (physical_j >= cache_len) {
                physical_j -= cache_len;
            }
            return attention_load4(cache_head + (size_t)physical_j * cache_sj + d4);
        }
        return attention_load4(chunk_head + (size_t)(j - cache_len) * chunk_sj + d4);
    }
    return attention_load4(chunk_head + (size_t)j * chunk_sj + d4);
}

template <typename T, bool Cached>
static __device__ __forceinline__ float
attention_load_kv(
    const T* chunk_head, const float* cache_head, int j, int cache_len, int ring_head,
    long chunk_sj, long cache_sj, int d) {
    if constexpr (Cached) {
        if (j < cache_len) {
            int physical_j = ring_head + j;
            if (physical_j >= cache_len) {
                physical_j -= cache_len;
            }
            return cache_head[(size_t)physical_j * cache_sj + d];
        }
        return (float)chunk_head[(size_t)(j - cache_len) * chunk_sj + d];
    }
    return (float)chunk_head[(size_t)j * chunk_sj + d];
}

// Each thread owns one feature and appends only the current chunk to its
// circular cache. ring_heads[b] is the oldest physical row before this step,
// so those rows are exactly the ones the new chunk replaces. K and V use
// separate planes of the same persistent arena.
template <typename T>
static __global__ void
fused_attention_update_cache_kernel(
    float* __restrict__ arena, const T* __restrict__ K, const T* __restrict__ V,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ ring_heads, int cache_len,
    int chunk_len, int n_feat, int d_k, long cache_ss, long cache_sp, long k_sj, long k_sh,
    long k_sb, long v_sj, long v_sh, long v_sb) {
    const int feature = (int)blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    const int plane = blockIdx.z;
    if (feature >= n_feat) {
        return;
    }

    const int slot = slot_ids[b];
    const int ring_head = ring_heads[b];
    float* dst = arena + (size_t)plane * cache_sp + (size_t)slot * cache_ss + feature;
    const int h = feature / d_k;
    const int d = feature - h * d_k;
    const T* src = (plane == 0 ? K : V) + (size_t)b * (plane == 0 ? k_sb : v_sb) +
                   (size_t)h * (plane == 0 ? k_sh : v_sh) + d;
    const long src_sj = plane == 0 ? k_sj : v_sj;
    const int append = min(cache_len, chunk_len);
    for (int j = 0; j < append; ++j) {
        const int src_j = chunk_len - append + j;
        int physical_j = ring_head + j;
        if (physical_j >= cache_len) {
            physical_j -= cache_len;
        }
        dst[(size_t)physical_j * n_feat] = (float)src[(size_t)src_j * src_sj];
    }
}

// Split-KV variant of the q=1, d_k=64 cached kernel (flash-decoding style).
// grid = (n_head, splits, batch). Each block scores a contiguous key range with
// four keys per warp-iteration (8 lanes x 8 features per key), accumulates a
// partial (max, sum, context[64]) and the last block to finish for a
// (batch, head) pair combines the partials. splits == 1 writes the result
// directly. Partials layout: [batch][head][split][66] floats.
template <typename T, bool Cached>
static __global__ void
__launch_bounds__(256) fused_cached_attention_q1_d64_split_kernel(
    const float* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
    const float* __restrict__ mask, float* __restrict__ ctx, const float* __restrict__ Kcache,
    const float* __restrict__ Vcache, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ ring_heads, const int32_t* __restrict__ active_lengths, int kv,
    int cache_len, float scale, long q_sh, long q_sb, long k_sj, long k_sh, long k_sb, long v_sj,
    long v_sh, long v_sb, long cache_sj, long cache_ss, long o_sh, long o_sb, long m_sb,
    float* __restrict__ partials, int* __restrict__ counters, int splits) {
    constexpr int d_k = 64;
    constexpr int warps = 8;
    constexpr int value_parts = 4;
    constexpr int partial_stride = d_k + 2;
    extern __shared__ float sh[];
    float* query = sh;                                   // 64
    float* reduce = query + d_k;                         // warps
    float* value_partials = reduce + warps;              // value_parts * 64
    float* scores = value_partials + value_parts * d_k;  // range length
    __shared__ int s_last;

    const int h = blockIdx.x;
    const int split = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* Qh = Q + (size_t)b * q_sb + (size_t)h * q_sh;
    const T* Kh = K + (size_t)b * k_sb + (size_t)h * k_sh;
    const T* Vh = V + (size_t)b * v_sb + (size_t)h * v_sh;
    const int slot = Cached ? slot_ids[b] : 0;
    const int ring_head = Cached ? ring_heads[b] : 0;
    const int key_begin = active_lengths ? cache_len - active_lengths[b] : 0;
    const float* Kch = Cached ? Kcache + (size_t)slot * cache_ss + (size_t)h * d_k : nullptr;
    const float* Vch = Cached ? Vcache + (size_t)slot * cache_ss + (size_t)h * d_k : nullptr;
    const float* Mb = mask ? mask + (size_t)b * m_sb : nullptr;

    const int n_keys = kv - key_begin;
    const int per_split = (n_keys + splits - 1) / splits;
    const int j0 = key_begin + split * per_split;
    const int j1 = min(kv, j0 + per_split);
    const int range = max(0, j1 - j0);

    if (tid < d_k) {
        query[tid] = Qh[tid];
    }
    __syncthreads();

    // ---- scores: 4 keys per warp iteration, 8 lanes x 8 features per key ----
    const int group = lane >> 3;  // key within the warp's 4-key group
    const int sub = lane & 7;     // feature block: sub*8 .. sub*8+7
    const int d8 = sub * 8;
    const float4 qa = *reinterpret_cast<const float4*>(query + d8);
    const float4 qb = *reinterpret_cast<const float4*>(query + d8 + 4);
    float local_max = -INFINITY;
    for (int base = j0 + warp * 4; base < j1; base += warps * 4) {
        const int j = base + group;
        float score = 0.0f;
        if (j < j1) {
            const float4 ka =
                attention_load_kv4<T, Cached>(Kh, Kch, j, cache_len, ring_head, k_sj, cache_sj, d8);
            const float4 kb = attention_load_kv4<T, Cached>(
                Kh, Kch, j, cache_len, ring_head, k_sj, cache_sj, d8 + 4);
            score = ka.x * qa.x + ka.y * qa.y + ka.z * qa.z + ka.w * qa.w + kb.x * qb.x +
                    kb.y * qb.y + kb.z * qb.z + kb.w * qb.w;
        }
        // reduce across the 8 lanes of this key group
        score += __shfl_xor_sync(0xffffffff, score, 1);
        score += __shfl_xor_sync(0xffffffff, score, 2);
        score += __shfl_xor_sync(0xffffffff, score, 4);
        if (sub == 0 && j < j1) {
            score = score * scale + (Mb ? Mb[j] : 0.0f);
            scores[j - j0] = score;
            local_max = fmaxf(local_max, score);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, offset));
    }
    if (lane == 0) {
        reduce[warp] = local_max;
    }
    __syncthreads();
    float maximum = reduce[0];
#pragma unroll
    for (int w = 1; w < warps; ++w) {
        maximum = fmaxf(maximum, reduce[w]);
    }
    __syncthreads();

    // A fully masked split has maximum == -inf: give it zero weight instead of NaN.
    const bool empty_split = maximum == -INFINITY;
    float local_sum = 0.0f;
    for (int i = tid; i < range; i += 256) {
        const float weight = empty_split ? 0.0f : __expf(scores[i] - maximum);
        scores[i] = weight;
        local_sum += weight;
    }
    local_sum = attention_warp_sum(local_sum);
    if (lane == 0) {
        reduce[warp] = local_sum;
    }
    __syncthreads();
    float sum = reduce[0];
#pragma unroll
    for (int w = 1; w < warps; ++w) {
        sum += reduce[w];
    }

    // ---- context partial: 4 key-parts x 64 features, 4-way unrolled ----
    const int d = tid & (d_k - 1);
    const int part = tid / d_k;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    int i = part;
    for (; i + 3 * value_parts < range; i += 4 * value_parts) {
        c0 += scores[i] * attention_load_kv<T, Cached>(
                              Vh, Vch, j0 + i, cache_len, ring_head, v_sj, cache_sj, d);
        c1 += scores[i + value_parts] *
              attention_load_kv<T, Cached>(
                  Vh, Vch, j0 + i + value_parts, cache_len, ring_head, v_sj, cache_sj, d);
        c2 += scores[i + 2 * value_parts] *
              attention_load_kv<T, Cached>(
                  Vh, Vch, j0 + i + 2 * value_parts, cache_len, ring_head, v_sj, cache_sj, d);
        c3 += scores[i + 3 * value_parts] *
              attention_load_kv<T, Cached>(
                  Vh, Vch, j0 + i + 3 * value_parts, cache_len, ring_head, v_sj, cache_sj, d);
    }
    for (; i < range; i += value_parts) {
        c0 += scores[i] * attention_load_kv<T, Cached>(
                              Vh, Vch, j0 + i, cache_len, ring_head, v_sj, cache_sj, d);
    }
    value_partials[part * d_k + d] = (c0 + c1) + (c2 + c3);
    __syncthreads();

    float* out = ctx + (size_t)b * o_sb + (size_t)h * o_sh;
    if (splits == 1) {
        if (tid < d_k) {
            float context = value_partials[tid];
#pragma unroll
            for (int p = 1; p < value_parts; ++p) {
                context += value_partials[p * d_k + tid];
            }
            out[tid] = context / sum;
        }
        return;
    }

    float* my_partial = partials + (((size_t)b * gridDim.x + h) * splits + split) * partial_stride;
    if (tid < d_k) {
        float context = value_partials[tid];
#pragma unroll
        for (int p = 1; p < value_parts; ++p) {
            context += value_partials[p * d_k + tid];
        }
        my_partial[tid] = context;
    }
    if (tid == 0) {
        my_partial[d_k] = maximum;
        my_partial[d_k + 1] = sum;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int done = atomicAdd(counters + (size_t)b * gridDim.x + h, 1);
        s_last = (done == splits - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    __threadfence();
    const float* all = partials + (((size_t)b * gridDim.x + h) * splits) * partial_stride;
    if (tid < d_k) {
        float gmax = -INFINITY;
        for (int s = 0; s < splits; ++s) {
            gmax = fmaxf(gmax, all[s * partial_stride + d_k]);
        }
        float gsum = 0.0f;
        float gctx = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const float m = all[s * partial_stride + d_k];
            if (m == -INFINITY) {
                continue;  // fully masked split
            }
            const float w = __expf(m - gmax);
            gsum += w * all[s * partial_stride + d_k + 1];
            gctx += w * all[s * partial_stride + tid];
        }
        out[tid] = gctx / gsum;
    }
    if (tid == 0) {
        counters[(size_t)b * gridDim.x + h] = 0;
    }
}

// One-block-per-query specialization for d_k=128 and q=2. Score-producing
// warps retain reduction state to reduce synchronization and scratch use.
template <typename T, bool Cached>
static __global__ void
fused_relpos_attn_warp_128_kernel(
    const float* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
    const T* __restrict__ Ppos, const float* __restrict__ bu, const float* __restrict__ bv,
    const float* __restrict__ mask, float* __restrict__ ctx, const float* __restrict__ Kcache,
    const float* __restrict__ Vcache, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ ring_heads, int kv, int cache_len, float scale, long q_sq,
    long q_sh, long q_sb, long k_sj, long k_sh, long k_sb, long v_sj, long v_sh, long v_sb,
    long cache_sj, long cache_ss, long p_sr, long p_sh, long o_si, long o_sh, long o_sb,
    long m_sb) {
    extern __shared__ float sh[];
    float* Qu = sh;
    float* Qv = Qu + RELPOS_ATTN_DK_128;
    float* sc = Qv + RELPOS_ATTN_DK_128;
    float* red = sc + kv;

    const int h = blockIdx.x;
    const int i = blockIdx.y;
    const int b = blockIdx.z;
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

    const float* Qhi = Q + (size_t)b * q_sb + (size_t)h * q_sh + (size_t)i * q_sq;
    const T* Kh = K + (size_t)b * k_sb + (size_t)h * k_sh;
    const T* Vh = V + (size_t)b * v_sb + (size_t)h * v_sh;
    const int slot = Cached ? slot_ids[b] : 0;
    const int ring_head = Cached ? ring_heads[b] : 0;
    const float* Kch =
        Cached ? Kcache + (size_t)slot * cache_ss + (size_t)h * RELPOS_ATTN_DK_128 : nullptr;
    const float* Vch =
        Cached ? Vcache + (size_t)slot * cache_ss + (size_t)h * RELPOS_ATTN_DK_128 : nullptr;
    const T* Ph = Ppos + (size_t)h * p_sh;
    const float* Mb = mask ? mask + (size_t)b * m_sb : nullptr;

    Qu[d] = Qhi[d] + bu[h * RELPOS_ATTN_DK_128 + d];
    Qv[d] = Qhi[d] + bv[h * RELPOS_ATTN_DK_128 + d];
    __syncthreads();

    const int d4 = lane * 4;
    const float4 qu4 = *reinterpret_cast<const float4*>(Qu + d4);
    const float4 qv4 = *reinterpret_cast<const float4*>(Qv + d4);
    float produced_max = -INFINITY;
    for (int j = warp; j < kv; j += RELPOS_ATTN_WARPS_128) {
        const float4 k4 =
            attention_load_kv4<T, Cached>(Kh, Kch, j, cache_len, ring_head, k_sj, cache_sj, d4);
        const int row = 1 + j - i;
        const float4 p4 = attention_load4(Ph + (size_t)row * p_sr + d4);
        float score = k4.x * qu4.x + p4.x * qv4.x + k4.y * qu4.y + p4.y * qv4.y + k4.z * qu4.z +
                      p4.z * qv4.z + k4.w * qu4.w + p4.w * qv4.w;
        score = attention_warp_sum(score);
        if (lane == 0) {
            sc[j] = score * scale + (Mb ? Mb[j] : 0.0f);
            produced_max = fmaxf(produced_max, sc[j]);
        }
    }
    if (lane == 0) {
        red[warp] = produced_max;
    }
    __syncthreads();

    if (d == 0) {
        float maximum = red[0];
#pragma unroll
        for (int w = 1; w < RELPOS_ATTN_WARPS_128; ++w) {
            maximum = fmaxf(maximum, red[w]);
        }
        red[0] = maximum;
    }
    __syncthreads();
    const float maximum = red[0];

    // red[] is reused below. Ensure every warp has captured red[0] first;
    // otherwise warp 0 can overwrite the maximum while another warp loads it.
    __syncthreads();
    float local_sum = 0.0f;
    for (int j = d; j < kv; j += RELPOS_ATTN_DK_128) {
        const float weight = __expf(sc[j] - maximum);
        sc[j] = weight;
        local_sum += weight;
    }
    local_sum = attention_warp_sum(local_sum);
    if (lane == 0) {
        red[warp] = local_sum;
    }
    __syncthreads();
    if (d == 0) {
        float sum = red[0];
#pragma unroll
        for (int w = 1; w < RELPOS_ATTN_WARPS_128; ++w) {
            sum += red[w];
        }
        red[0] = sum;
    }
    __syncthreads();

    float context = 0.0f;
    for (int j = 0; j < kv; ++j) {
        context += sc[j] * attention_load_kv<T, Cached>(
                               Vh, Vch, j, cache_len, ring_head, v_sj, cache_sj, d);
    }
    ctx[(size_t)b * o_sb + (size_t)i * o_si + (size_t)h * o_sh + d] = context / red[0];
}

// Once the one-block-per-query grid spills into another occupancy wave, one
// block computes both query rows. K and V are then loaded once and reused;
// only the two relative-position rows differ. The reduction order matches the
// one-query specialization so changing batch size does not change numerics.
template <typename T, bool Cached>
static __global__ void
fused_relpos_attn_q2_warp_128_kernel(
    const float* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
    const T* __restrict__ Ppos, const float* __restrict__ bu, const float* __restrict__ bv,
    const float* __restrict__ mask, float* __restrict__ ctx, const float* __restrict__ Kcache,
    const float* __restrict__ Vcache, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ ring_heads, int kv, int cache_len, float scale, long q_sq,
    long q_sh, long q_sb, long k_sj, long k_sh, long k_sb, long v_sj, long v_sh, long v_sb,
    long cache_sj, long cache_ss, long p_sr, long p_sh, long o_si, long o_sh, long o_sb,
    long m_sb) {
    extern __shared__ float sh[];
    float* Qu0 = sh;
    float* Qv0 = Qu0 + RELPOS_ATTN_DK_128;
    float* Qu1 = Qv0 + RELPOS_ATTN_DK_128;
    float* Qv1 = Qu1 + RELPOS_ATTN_DK_128;
    float* sc0 = Qv1 + RELPOS_ATTN_DK_128;
    float* sc1 = sc0 + kv;
    float* red0 = sc1 + kv;
    float* red1 = red0 + RELPOS_ATTN_WARPS_128;

    const int h = blockIdx.x;
    const int b = blockIdx.z;
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

    const float* Qh0 = Q + (size_t)b * q_sb + (size_t)h * q_sh;
    const float* Qh1 = Qh0 + q_sq;
    const T* Kh = K + (size_t)b * k_sb + (size_t)h * k_sh;
    const T* Vh = V + (size_t)b * v_sb + (size_t)h * v_sh;
    const int slot = Cached ? slot_ids[b] : 0;
    const int ring_head = Cached ? ring_heads[b] : 0;
    const float* Kch =
        Cached ? Kcache + (size_t)slot * cache_ss + (size_t)h * RELPOS_ATTN_DK_128 : nullptr;
    const float* Vch =
        Cached ? Vcache + (size_t)slot * cache_ss + (size_t)h * RELPOS_ATTN_DK_128 : nullptr;
    const T* Ph = Ppos + (size_t)h * p_sh;
    const float* Mb = mask ? mask + (size_t)b * m_sb : nullptr;

    const float bias_u = bu[h * RELPOS_ATTN_DK_128 + d];
    const float bias_v = bv[h * RELPOS_ATTN_DK_128 + d];
    Qu0[d] = Qh0[d] + bias_u;
    Qv0[d] = Qh0[d] + bias_v;
    Qu1[d] = Qh1[d] + bias_u;
    Qv1[d] = Qh1[d] + bias_v;
    __syncthreads();

    const int d4 = lane * 4;
    const float4 qu04 = *reinterpret_cast<const float4*>(Qu0 + d4);
    const float4 qv04 = *reinterpret_cast<const float4*>(Qv0 + d4);
    const float4 qu14 = *reinterpret_cast<const float4*>(Qu1 + d4);
    const float4 qv14 = *reinterpret_cast<const float4*>(Qv1 + d4);
    float produced_max0 = -INFINITY;
    float produced_max1 = -INFINITY;
    for (int j = warp; j < kv; j += RELPOS_ATTN_WARPS_128) {
        const float4 k4 =
            attention_load_kv4<T, Cached>(Kh, Kch, j, cache_len, ring_head, k_sj, cache_sj, d4);
        const float4 p04 = attention_load4(Ph + (size_t)(j + 1) * p_sr + d4);
        const float4 p14 = attention_load4(Ph + (size_t)j * p_sr + d4);
        float score0 = k4.x * qu04.x + p04.x * qv04.x + k4.y * qu04.y + p04.y * qv04.y +
                       k4.z * qu04.z + p04.z * qv04.z + k4.w * qu04.w + p04.w * qv04.w;
        float score1 = k4.x * qu14.x + p14.x * qv14.x + k4.y * qu14.y + p14.y * qv14.y +
                       k4.z * qu14.z + p14.z * qv14.z + k4.w * qu14.w + p14.w * qv14.w;
        score0 = attention_warp_sum(score0);
        score1 = attention_warp_sum(score1);
        if (lane == 0) {
            const float additive_mask = Mb ? Mb[j] : 0.0f;
            sc0[j] = score0 * scale + additive_mask;
            sc1[j] = score1 * scale + additive_mask;
            produced_max0 = fmaxf(produced_max0, sc0[j]);
            produced_max1 = fmaxf(produced_max1, sc1[j]);
        }
    }
    if (lane == 0) {
        red0[warp] = produced_max0;
        red1[warp] = produced_max1;
    }
    __syncthreads();

    if (d == 0) {
        float maximum0 = red0[0];
        float maximum1 = red1[0];
#pragma unroll
        for (int w = 1; w < RELPOS_ATTN_WARPS_128; ++w) {
            maximum0 = fmaxf(maximum0, red0[w]);
            maximum1 = fmaxf(maximum1, red1[w]);
        }
        red0[0] = maximum0;
        red1[0] = maximum1;
    }
    __syncthreads();
    const float maximum0 = red0[0];
    const float maximum1 = red1[0];
    __syncthreads();

    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    for (int j = d; j < kv; j += RELPOS_ATTN_DK_128) {
        const float weight0 = __expf(sc0[j] - maximum0);
        const float weight1 = __expf(sc1[j] - maximum1);
        sc0[j] = weight0;
        sc1[j] = weight1;
        local_sum0 += weight0;
        local_sum1 += weight1;
    }
    local_sum0 = attention_warp_sum(local_sum0);
    local_sum1 = attention_warp_sum(local_sum1);
    if (lane == 0) {
        red0[warp] = local_sum0;
        red1[warp] = local_sum1;
    }
    __syncthreads();
    if (d == 0) {
        float sum0 = red0[0];
        float sum1 = red1[0];
#pragma unroll
        for (int w = 1; w < RELPOS_ATTN_WARPS_128; ++w) {
            sum0 += red0[w];
            sum1 += red1[w];
        }
        red0[0] = sum0;
        red1[0] = sum1;
    }
    __syncthreads();

    float context0 = 0.0f;
    float context1 = 0.0f;
    for (int j = 0; j < kv; ++j) {
        const float value =
            attention_load_kv<T, Cached>(Vh, Vch, j, cache_len, ring_head, v_sj, cache_sj, d);
        context0 += sc0[j] * value;
        context1 += sc1[j] * value;
    }
    const size_t out = (size_t)b * o_sb + (size_t)h * o_sh + d;
    ctx[out] = context0 / red0[0];
    ctx[out + o_si] = context1 / red1[0];
}

// Register-resident Q=2, KV=72 specialization. Each warp owns consecutive
// cache positions and reuses K/V across both query rows.
template <typename T>
__global__
__launch_bounds__(256, 4) void fused_relpos_attn_q2_register_kernel(
    const float* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
    const T* __restrict__ Ppos, const float* __restrict__ bu, const float* __restrict__ bv,
    const float* __restrict__ mask, float* __restrict__ ctx, const float* __restrict__ Kcache,
    const float* __restrict__ Vcache, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ ring_heads, float scale, long q_sq, long q_sh, long q_sb, long k_sj,
    long k_sh, long k_sb, long v_sj, long v_sh, long v_sb, long cache_sj, long cache_ss, long p_sr,
    long p_sh, long o_si, long o_sh, long o_sb, long m_sb) {
    constexpr int warps = 8;
    constexpr int keys_per_warp = 9;
    constexpr int cache_len = 70;

    extern __shared__ float sh[];
    float* den = sh;                // [warp, query]
    float* part = den + warps * 2;  // [warp, query, d]

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d4 = lane * 4;
    const int j0 = warp * keys_per_warp;

    const float* Qh0 = Q + (size_t)b * q_sb + (size_t)h * q_sh;
    const float* Qh1 = Qh0 + q_sq;
    const T* Kh = K + (size_t)b * k_sb + (size_t)h * k_sh;
    const T* Vh = V + (size_t)b * v_sb + (size_t)h * v_sh;
    const int slot = slot_ids[b];
    const int ring_head = ring_heads[b];
    const float* Kch = Kcache + (size_t)slot * cache_ss + (size_t)h * RELPOS_ATTN_DK_128;
    const float* Vch = Vcache + (size_t)slot * cache_ss + (size_t)h * RELPOS_ATTN_DK_128;
    const T* Ph = Ppos + (size_t)h * p_sh;
    const float* Mb = mask ? mask + (size_t)b * m_sb : nullptr;

    const float4 q04 = attention_load4(Qh0 + d4);
    const float4 q14 = attention_load4(Qh1 + d4);
    const float4 bu4 = attention_load4(bu + (size_t)h * RELPOS_ATTN_DK_128 + d4);
    const float4 bv4 = attention_load4(bv + (size_t)h * RELPOS_ATTN_DK_128 + d4);
    const float4 qc0 = make_float4(q04.x + bu4.x, q04.y + bu4.y, q04.z + bu4.z, q04.w + bu4.w);
    const float4 qc1 = make_float4(q14.x + bu4.x, q14.y + bu4.y, q14.z + bu4.z, q14.w + bu4.w);
    const float4 qp0 = make_float4(q04.x + bv4.x, q04.y + bv4.y, q04.z + bv4.z, q04.w + bv4.w);
    const float4 qp1 = make_float4(q14.x + bv4.x, q14.y + bv4.y, q14.z + bv4.z, q14.w + bv4.w);

    float scores0[keys_per_warp];
    float scores1[keys_per_warp];
    float local_max0 = -INFINITY;
    float local_max1 = -INFINITY;
    float4 p14 = attention_load4(Ph + (size_t)j0 * p_sr + d4);
#pragma unroll
    for (int c = 0; c < keys_per_warp; ++c) {
        const int j = j0 + c;
        const float4 p04 = attention_load4(Ph + (size_t)(j + 1) * p_sr + d4);
        float4 k4;
        if (c < 7 || j < cache_len) {
            int physical_j = ring_head + j;
            if (physical_j >= cache_len) {
                physical_j -= cache_len;
            }
            k4 = attention_load4(Kch + (size_t)physical_j * cache_sj + d4);
        } else {
            k4 = attention_load4(Kh + (size_t)(j - cache_len) * k_sj + d4);
        }
        float score0 = k4.x * qc0.x + p04.x * qp0.x + k4.y * qc0.y + p04.y * qp0.y + k4.z * qc0.z +
                       p04.z * qp0.z + k4.w * qc0.w + p04.w * qp0.w;
        float score1 = k4.x * qc1.x + p14.x * qp1.x + k4.y * qc1.y + p14.y * qp1.y + k4.z * qc1.z +
                       p14.z * qp1.z + k4.w * qc1.w + p14.w * qp1.w;
        score0 = attention_warp_all_sum(score0);
        score1 = attention_warp_all_sum(score1);
        const float additive_mask = Mb ? Mb[j] : 0.0f;
        score0 = score0 * scale + additive_mask;
        score1 = score1 * scale + additive_mask;
        scores0[c] = score0;
        scores1[c] = score1;
        local_max0 = fmaxf(local_max0, score0);
        local_max1 = fmaxf(local_max1, score1);
        p14 = p04;
    }
    if (lane == 0) {
        den[warp * 2] = local_max0;
        den[warp * 2 + 1] = local_max1;
    }
    __syncthreads();

    float maximum0 = den[0];
    float maximum1 = den[1];
#pragma unroll
    for (int w = 1; w < warps; ++w) {
        maximum0 = fmaxf(maximum0, den[w * 2]);
        maximum1 = fmaxf(maximum1, den[w * 2 + 1]);
    }
    // Every warp must finish reading the maxima before lane zero reuses den.
    __syncthreads();
    float local_den0 = 0.0f;
    float local_den1 = 0.0f;
#pragma unroll
    for (int c = 0; c < keys_per_warp; ++c) {
        const float weight0 = __expf(scores0[c] - maximum0);
        const float weight1 = __expf(scores1[c] - maximum1);
        scores0[c] = weight0;
        scores1[c] = weight1;
        local_den0 += weight0;
        local_den1 += weight1;
    }
    if (lane == 0) {
        den[warp * 2] = local_den0;
        den[warp * 2 + 1] = local_den1;
    }

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int c = 0; c < keys_per_warp; ++c) {
        const int j = j0 + c;
        float4 v4;
        if (c < 7 || j < cache_len) {
            int physical_j = ring_head + j;
            if (physical_j >= cache_len) {
                physical_j -= cache_len;
            }
            v4 = attention_load4(Vch + (size_t)physical_j * cache_sj + d4);
        } else {
            v4 = attention_load4(Vh + (size_t)(j - cache_len) * v_sj + d4);
        }
        acc0.x = fmaf(scores0[c], v4.x, acc0.x);
        acc0.y = fmaf(scores0[c], v4.y, acc0.y);
        acc0.z = fmaf(scores0[c], v4.z, acc0.z);
        acc0.w = fmaf(scores0[c], v4.w, acc0.w);
        acc1.x = fmaf(scores1[c], v4.x, acc1.x);
        acc1.y = fmaf(scores1[c], v4.y, acc1.y);
        acc1.z = fmaf(scores1[c], v4.z, acc1.z);
        acc1.w = fmaf(scores1[c], v4.w, acc1.w);
    }
    *reinterpret_cast<float4*>(part + ((warp * 2) * RELPOS_ATTN_DK_128) + d4) = acc0;
    *reinterpret_cast<float4*>(part + ((warp * 2 + 1) * RELPOS_ATTN_DK_128) + d4) = acc1;
    __syncthreads();

    float total_den0 = den[0];
    float total_den1 = den[1];
#pragma unroll
    for (int w = 1; w < warps; ++w) {
        total_den0 += den[w * 2];
        total_den1 += den[w * 2 + 1];
    }
    const int i = tid / RELPOS_ATTN_DK_128;
    const int d = tid % RELPOS_ATTN_DK_128;
    float context = part[i * RELPOS_ATTN_DK_128 + d];
#pragma unroll
    for (int w = 1; w < warps; ++w) {
        context += part[((w * 2 + i) * RELPOS_ATTN_DK_128) + d];
    }
    const float denominator = i == 0 ? total_den0 : total_den1;
    ctx[(size_t)b * o_sb + (size_t)i * o_si + (size_t)h * o_sh + d] = context / denominator;
}

// Register-resident Q=4, cache=56, KV=60 specialization. Each warp reuses K/V
// across all query rows.
template <typename T>
__global__
__launch_bounds__(192, 3) void fused_relpos_attn_q4_register_kernel(
    const float* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
    const T* __restrict__ Ppos, const float* __restrict__ bu, const float* __restrict__ bv,
    const float* __restrict__ mask, float* __restrict__ ctx, const float* __restrict__ Kcache,
    const float* __restrict__ Vcache, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ ring_heads, float scale, long q_sq, long q_sh, long q_sb, long k_sj,
    long k_sh, long k_sb, long v_sj, long v_sh, long v_sb, long cache_sj, long cache_ss, long p_sr,
    long p_sh, long o_si, long o_sh, long o_sb, long m_sb) {
    constexpr int warps = 6;
    constexpr int queries = 4;
    constexpr int keys_per_warp = 10;
    constexpr int cache_len = 56;

    extern __shared__ float sh[];
    float* den = sh;                      // [warp, query]
    float* part = den + warps * queries;  // [warp, query, d]

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d4 = lane * 4;
    const int j0 = warp * keys_per_warp;

    const float* Qh0 = Q + (size_t)b * q_sb + (size_t)h * q_sh;
    const float* Qh1 = Qh0 + q_sq;
    const float* Qh2 = Qh1 + q_sq;
    const float* Qh3 = Qh2 + q_sq;
    const T* Kh = K + (size_t)b * k_sb + (size_t)h * k_sh;
    const T* Vh = V + (size_t)b * v_sb + (size_t)h * v_sh;
    const int slot = slot_ids[b];
    const int ring_head = ring_heads[b];
    const float* Kch = Kcache + (size_t)slot * cache_ss + (size_t)h * RELPOS_ATTN_DK_128;
    const float* Vch = Vcache + (size_t)slot * cache_ss + (size_t)h * RELPOS_ATTN_DK_128;
    const T* Ph = Ppos + (size_t)h * p_sh;
    const float* Mb = mask ? mask + (size_t)b * m_sb : nullptr;

    const float4 q04 = attention_load4(Qh0 + d4);
    const float4 q14 = attention_load4(Qh1 + d4);
    const float4 q24 = attention_load4(Qh2 + d4);
    const float4 q34 = attention_load4(Qh3 + d4);
    const float4 bu4 = attention_load4(bu + (size_t)h * RELPOS_ATTN_DK_128 + d4);
    const float4 bv4 = attention_load4(bv + (size_t)h * RELPOS_ATTN_DK_128 + d4);
#define RELPOS_ADD_BIAS(q, bias) \
    make_float4((q).x + (bias).x, (q).y + (bias).y, (q).z + (bias).z, (q).w + (bias).w)
    const float4 qc0 = RELPOS_ADD_BIAS(q04, bu4);
    const float4 qc1 = RELPOS_ADD_BIAS(q14, bu4);
    const float4 qc2 = RELPOS_ADD_BIAS(q24, bu4);
    const float4 qc3 = RELPOS_ADD_BIAS(q34, bu4);
    const float4 qp0 = RELPOS_ADD_BIAS(q04, bv4);
    const float4 qp1 = RELPOS_ADD_BIAS(q14, bv4);
    const float4 qp2 = RELPOS_ADD_BIAS(q24, bv4);
    const float4 qp3 = RELPOS_ADD_BIAS(q34, bv4);
#undef RELPOS_ADD_BIAS

    float scores0[keys_per_warp];
    float scores1[keys_per_warp];
    float scores2[keys_per_warp];
    float scores3[keys_per_warp];
    float local_max0 = -INFINITY;
    float local_max1 = -INFINITY;
    float local_max2 = -INFINITY;
    float local_max3 = -INFINITY;
#pragma unroll
    for (int c = 0; c < keys_per_warp; ++c) {
        const int j = j0 + c;
        const float4 k4 =
            attention_load_kv4<T, true>(Kh, Kch, j, cache_len, ring_head, k_sj, cache_sj, d4);
        const float4 p04 = attention_load4(Ph + (size_t)(j + 3) * p_sr + d4);
        const float4 p14 = attention_load4(Ph + (size_t)(j + 2) * p_sr + d4);
        const float4 p24 = attention_load4(Ph + (size_t)(j + 1) * p_sr + d4);
        const float4 p34 = attention_load4(Ph + (size_t)j * p_sr + d4);
#define RELPOS_SCORE(k, qc, p, qp)                                                        \
    ((k).x * (qc).x + (p).x * (qp).x + (k).y * (qc).y + (p).y * (qp).y + (k).z * (qc).z + \
     (p).z * (qp).z + (k).w * (qc).w + (p).w * (qp).w)
        float score0 = attention_warp_all_sum(RELPOS_SCORE(k4, qc0, p04, qp0));
        float score1 = attention_warp_all_sum(RELPOS_SCORE(k4, qc1, p14, qp1));
        float score2 = attention_warp_all_sum(RELPOS_SCORE(k4, qc2, p24, qp2));
        float score3 = attention_warp_all_sum(RELPOS_SCORE(k4, qc3, p34, qp3));
#undef RELPOS_SCORE
        const float additive_mask = Mb ? Mb[j] : 0.0f;
        score0 = score0 * scale + additive_mask;
        score1 = score1 * scale + additive_mask;
        score2 = score2 * scale + additive_mask;
        score3 = score3 * scale + additive_mask;
        scores0[c] = score0;
        scores1[c] = score1;
        scores2[c] = score2;
        scores3[c] = score3;
        local_max0 = fmaxf(local_max0, score0);
        local_max1 = fmaxf(local_max1, score1);
        local_max2 = fmaxf(local_max2, score2);
        local_max3 = fmaxf(local_max3, score3);
    }
    if (lane == 0) {
        den[warp * queries + 0] = local_max0;
        den[warp * queries + 1] = local_max1;
        den[warp * queries + 2] = local_max2;
        den[warp * queries + 3] = local_max3;
    }
    __syncthreads();

    float maximum0 = den[0];
    float maximum1 = den[1];
    float maximum2 = den[2];
    float maximum3 = den[3];
#pragma unroll
    for (int w = 1; w < warps; ++w) {
        maximum0 = fmaxf(maximum0, den[w * queries + 0]);
        maximum1 = fmaxf(maximum1, den[w * queries + 1]);
        maximum2 = fmaxf(maximum2, den[w * queries + 2]);
        maximum3 = fmaxf(maximum3, den[w * queries + 3]);
    }
    __syncthreads();

    float local_den0 = 0.0f;
    float local_den1 = 0.0f;
    float local_den2 = 0.0f;
    float local_den3 = 0.0f;
#pragma unroll
    for (int c = 0; c < keys_per_warp; ++c) {
        scores0[c] = __expf(scores0[c] - maximum0);
        scores1[c] = __expf(scores1[c] - maximum1);
        scores2[c] = __expf(scores2[c] - maximum2);
        scores3[c] = __expf(scores3[c] - maximum3);
        local_den0 += scores0[c];
        local_den1 += scores1[c];
        local_den2 += scores2[c];
        local_den3 += scores3[c];
    }
    if (lane == 0) {
        den[warp * queries + 0] = local_den0;
        den[warp * queries + 1] = local_den1;
        den[warp * queries + 2] = local_den2;
        den[warp * queries + 3] = local_den3;
    }

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int c = 0; c < keys_per_warp; ++c) {
        const int j = j0 + c;
        const float4 v4 =
            attention_load_kv4<T, true>(Vh, Vch, j, cache_len, ring_head, v_sj, cache_sj, d4);
#define RELPOS_ACCUM(acc, weight, value)              \
    do {                                              \
        (acc).x = fmaf((weight), (value).x, (acc).x); \
        (acc).y = fmaf((weight), (value).y, (acc).y); \
        (acc).z = fmaf((weight), (value).z, (acc).z); \
        (acc).w = fmaf((weight), (value).w, (acc).w); \
    } while (0)
        RELPOS_ACCUM(acc0, scores0[c], v4);
        RELPOS_ACCUM(acc1, scores1[c], v4);
        RELPOS_ACCUM(acc2, scores2[c], v4);
        RELPOS_ACCUM(acc3, scores3[c], v4);
#undef RELPOS_ACCUM
    }
    *reinterpret_cast<float4*>(part + ((warp * queries + 0) * RELPOS_ATTN_DK_128) + d4) = acc0;
    *reinterpret_cast<float4*>(part + ((warp * queries + 1) * RELPOS_ATTN_DK_128) + d4) = acc1;
    *reinterpret_cast<float4*>(part + ((warp * queries + 2) * RELPOS_ATTN_DK_128) + d4) = acc2;
    *reinterpret_cast<float4*>(part + ((warp * queries + 3) * RELPOS_ATTN_DK_128) + d4) = acc3;
    __syncthreads();

    for (int index = tid; index < queries * RELPOS_ATTN_DK_128; index += blockDim.x) {
        const int query = index / RELPOS_ATTN_DK_128;
        const int d = index % RELPOS_ATTN_DK_128;
        float denominator = den[query];
        float context = part[query * RELPOS_ATTN_DK_128 + d];
#pragma unroll
        for (int w = 1; w < warps; ++w) {
            denominator += den[w * queries + query];
            context += part[(w * queries + query) * RELPOS_ATTN_DK_128 + d];
        }
        ctx[(size_t)b * o_sb + (size_t)query * o_si + (size_t)h * o_sh + d] = context / denominator;
    }
}

// Paired-query path for common cache-aware geometries. Pairing reduces the
// block count and reuses K/V across query rows.
template <typename T>
__global__
__launch_bounds__(256, 4) void fused_relpos_attn_common_q2_register_kernel(
    const float* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
    const T* __restrict__ Ppos, const float* __restrict__ bu, const float* __restrict__ bv,
    const float* __restrict__ mask, float* __restrict__ ctx, const float* __restrict__ Kcache,
    const float* __restrict__ Vcache, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ ring_heads, int q_len, int kv_len, int cache_len, float scale,
    long q_sq, long q_sh, long q_sb, long k_sj, long k_sh, long k_sb, long v_sj, long v_sh,
    long v_sb, long cache_sj, long cache_ss, long p_sr, long p_sh, long o_si, long o_sh, long o_sb,
    long m_sb) {
    constexpr int warps = 8;
    constexpr int queries = 2;
    constexpr int keys_per_warp = 11;

    extern __shared__ float sh[];
    float* den = sh;
    float* part = den + warps * queries;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int query0 = blockIdx.z * queries;
    const bool has_query1 = query0 + 1 < q_len;
    const int d4 = lane * 4;
    const int j0 = warp * keys_per_warp;

    const float* Qh0 = Q + (size_t)b * q_sb + (size_t)query0 * q_sq + (size_t)h * q_sh;
    const float* Qh1 = has_query1 ? Qh0 + q_sq : Qh0;
    const T* Kh = K + (size_t)b * k_sb + (size_t)h * k_sh;
    const T* Vh = V + (size_t)b * v_sb + (size_t)h * v_sh;
    const int slot = slot_ids[b];
    const int ring_head = ring_heads[b];
    const float* Kch = Kcache + (size_t)slot * cache_ss + (size_t)h * RELPOS_ATTN_DK_128;
    const float* Vch = Vcache + (size_t)slot * cache_ss + (size_t)h * RELPOS_ATTN_DK_128;
    const T* Ph = Ppos + (size_t)h * p_sh;
    const float* Mb = mask ? mask + (size_t)b * m_sb : nullptr;

    const float4 q04 = attention_load4(Qh0 + d4);
    const float4 q14 = attention_load4(Qh1 + d4);
    const float4 bu4 = attention_load4(bu + (size_t)h * RELPOS_ATTN_DK_128 + d4);
    const float4 bv4 = attention_load4(bv + (size_t)h * RELPOS_ATTN_DK_128 + d4);
#define RELPOS_ADD_BIAS(q, bias) \
    make_float4((q).x + (bias).x, (q).y + (bias).y, (q).z + (bias).z, (q).w + (bias).w)
    const float4 qc0 = RELPOS_ADD_BIAS(q04, bu4);
    const float4 qc1 = RELPOS_ADD_BIAS(q14, bu4);
    const float4 qp0 = RELPOS_ADD_BIAS(q04, bv4);
    const float4 qp1 = RELPOS_ADD_BIAS(q14, bv4);
#undef RELPOS_ADD_BIAS

    float scores0[keys_per_warp];
    float scores1[keys_per_warp];
    float local_max0 = -INFINITY;
    float local_max1 = -INFINITY;
#pragma unroll
    for (int c = 0; c < keys_per_warp; ++c) {
        const int j = j0 + c;
        float score0 = -INFINITY;
        float score1 = -INFINITY;
        if (j < kv_len) {
            const float4 k4 =
                attention_load_kv4<T, true>(Kh, Kch, j, cache_len, ring_head, k_sj, cache_sj, d4);
            const int pos0 = j + q_len - 1 - query0;
            const float4 p04 = attention_load4(Ph + (size_t)pos0 * p_sr + d4);
#define RELPOS_SCORE(k, qc, p, qp)                                                        \
    ((k).x * (qc).x + (p).x * (qp).x + (k).y * (qc).y + (p).y * (qp).y + (k).z * (qc).z + \
     (p).z * (qp).z + (k).w * (qc).w + (p).w * (qp).w)
            score0 = attention_warp_all_sum(RELPOS_SCORE(k4, qc0, p04, qp0));
            if (has_query1) {
                const float4 p14 = attention_load4(Ph + (size_t)(pos0 - 1) * p_sr + d4);
                score1 = attention_warp_all_sum(RELPOS_SCORE(k4, qc1, p14, qp1));
            }
#undef RELPOS_SCORE
            const float additive_mask = Mb ? Mb[j] : 0.0f;
            score0 = score0 * scale + additive_mask;
            if (has_query1)
                score1 = score1 * scale + additive_mask;
        }
        scores0[c] = score0;
        scores1[c] = score1;
        local_max0 = fmaxf(local_max0, score0);
        local_max1 = fmaxf(local_max1, score1);
    }
    if (lane == 0) {
        den[warp * queries] = local_max0;
        den[warp * queries + 1] = local_max1;
    }
    __syncthreads();

    float maximum0 = den[0];
    float maximum1 = den[1];
#pragma unroll
    for (int w = 1; w < warps; ++w) {
        maximum0 = fmaxf(maximum0, den[w * queries]);
        maximum1 = fmaxf(maximum1, den[w * queries + 1]);
    }
    __syncthreads();

    float local_den0 = 0.0f;
    float local_den1 = 0.0f;
#pragma unroll
    for (int c = 0; c < keys_per_warp; ++c) {
        const int j = j0 + c;
        if (j < kv_len) {
            scores0[c] = __expf(scores0[c] - maximum0);
            scores1[c] = has_query1 ? __expf(scores1[c] - maximum1) : 0.0f;
            local_den0 += scores0[c];
            local_den1 += scores1[c];
        } else {
            scores0[c] = 0.0f;
            scores1[c] = 0.0f;
        }
    }
    if (lane == 0) {
        den[warp * queries] = local_den0;
        den[warp * queries + 1] = local_den1;
    }

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int c = 0; c < keys_per_warp; ++c) {
        const int j = j0 + c;
        if (j >= kv_len)
            continue;
        const float4 v4 =
            attention_load_kv4<T, true>(Vh, Vch, j, cache_len, ring_head, v_sj, cache_sj, d4);
#define RELPOS_ACCUM(acc, weight, value)              \
    do {                                              \
        (acc).x = fmaf((weight), (value).x, (acc).x); \
        (acc).y = fmaf((weight), (value).y, (acc).y); \
        (acc).z = fmaf((weight), (value).z, (acc).z); \
        (acc).w = fmaf((weight), (value).w, (acc).w); \
    } while (0)
        RELPOS_ACCUM(acc0, scores0[c], v4);
        RELPOS_ACCUM(acc1, scores1[c], v4);
#undef RELPOS_ACCUM
    }
    *reinterpret_cast<float4*>(part + ((warp * queries) * RELPOS_ATTN_DK_128) + d4) = acc0;
    *reinterpret_cast<float4*>(part + ((warp * queries + 1) * RELPOS_ATTN_DK_128) + d4) = acc1;
    __syncthreads();

    const int query = tid / RELPOS_ATTN_DK_128;
    if (query == 0 || has_query1) {
        const int d = tid % RELPOS_ATTN_DK_128;
        float denominator = den[query];
        float context = part[query * RELPOS_ATTN_DK_128 + d];
#pragma unroll
        for (int w = 1; w < warps; ++w) {
            denominator += den[w * queries + query];
            context += part[(w * queries + query) * RELPOS_ATTN_DK_128 + d];
        }
        ctx[(size_t)b * o_sb + (size_t)(query0 + query) * o_si + (size_t)h * o_sh + d] =
            context / denominator;
    }
}

template <typename T, bool Cached>
static int
relpos_attn_warp_128_max_blocks_per_sm(int device, size_t shmem) {
    // Dynamic shared memory is fixed for a given kernel shape, so cache the
    // occupancy query per device.
    static std::atomic<int> cached[GGML_CUDA_MAX_DEVICES] = {};
    int blocks = cached[device].load(std::memory_order_relaxed);
    if (blocks == 0) {
        NEMO_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, fused_relpos_attn_warp_128_kernel<T, Cached>, RELPOS_ATTN_DK_128, shmem));
        GGML_ASSERT(blocks > 0);
        cached[device].store(blocks, std::memory_order_relaxed);
    }
    return blocks;
}

template <typename T, bool Cached>
static __global__ void
fused_attention_kernel(
    const float* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V,
    const T* __restrict__ Ppos, const float* __restrict__ bu, const float* __restrict__ bv,
    const float* __restrict__ mask, float* __restrict__ ctx, const float* __restrict__ Kcache,
    const float* __restrict__ Vcache, const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ ring_heads, const int32_t* __restrict__ active_lengths, int q,
    int kv, int n_head, int cache_len, float scale, bool relative,
    // K, V and P may be read four values at a time
    bool vec_aligned,
    // element strides: x_sq = between queries/keys, x_sh = between heads,
    // x_sb = between batch items
    long q_sq, long q_sh, long q_sb, long k_sj, long k_sh, long k_sb, long v_sj, long v_sh,
    long v_sb, long cache_sj, long cache_ss, long p_sr, long p_sh, long o_si, long o_sh, long o_sb,
    long m_sq, long m_sb) {
    extern __shared__ float sh[];
    const int dk = blockDim.x;
    float* Qu = sh;                 // [dk]
    float* Qv = sh + dk;            // [dk]
    float* sc = sh + 2 * dk;        // [kv]
    float* red = sh + 2 * dk + kv;  // [dk] reduction scratch

    const int h = blockIdx.x;   // head
    const int i = blockIdx.y;   // query
    const int b = blockIdx.z;   // batch
    const int d = threadIdx.x;  // head dim 0..dk-1

    const float* Qhi = Q + (size_t)b * q_sb + (size_t)h * q_sh + (size_t)i * q_sq;
    const T* Kh = K + (size_t)b * k_sb + (size_t)h * k_sh;
    const T* Vh = V + (size_t)b * v_sb + (size_t)h * v_sh;
    const int slot = Cached ? slot_ids[b] : 0;
    const int ring_head = Cached ? ring_heads[b] : 0;
    const int key_begin = active_lengths ? cache_len - active_lengths[b] : 0;
    const float* Kch = Cached ? Kcache + (size_t)slot * cache_ss + (size_t)h * dk : nullptr;
    const float* Vch = Cached ? Vcache + (size_t)slot * cache_ss + (size_t)h * dk : nullptr;
    const T* Ph = relative ? Ppos + (size_t)h * p_sh : nullptr;
    const float* Mb = mask ? mask + (size_t)b * m_sb + (size_t)i * m_sq : nullptr;

    Qu[d] = Qhi[d] + (relative ? bu[h * dk + d] : 0.0f);
    Qv[d] = Qhi[d] + (relative ? bv[h * dk + d] : 0.0f);
    __syncthreads();

    // scores. Two layouts:
    //  * dk == 128 (the FastConformer case): WARP-COOPERATIVE — each warp owns
    //    a key j and the 32 lanes split the 128 dims 4-a-piece with one
    //    vectorized row load + shuffle reduction. The original
    //    thread-per-key loop left dk-kv threads idle (kv ~= 50 < 128) and
    //    issued dk scalar loads per row, which made the kernel
    //    load-issue-bound (F16 operands alone changed nothing).
    //  * otherwise, and for views that are not aligned for four-value loads:
    //    legacy thread-per-key scalar loop.
    if (dk == 128 && vec_aligned) {
        const int warp = d >> 5, lane = d & 31, nw = dk >> 5;
        for (int j = key_begin + warp; j < kv; j += nw) {
            const int row = (q - 1) + j - i;  // rel-shift index
            const float4 k4 = attention_load_kv4<T, Cached>(
                Kh, Kch, j, cache_len, ring_head, k_sj, cache_sj, lane * 4);
            float s = k4.x * Qu[lane * 4 + 0] + k4.y * Qu[lane * 4 + 1] + k4.z * Qu[lane * 4 + 2] +
                      k4.w * Qu[lane * 4 + 3];
            if (relative) {
                const T* Pr = Ph + (size_t)row * p_sr + lane * 4;
                const float4 p4 = attention_load4(Pr);
                s += p4.x * Qv[lane * 4 + 0] + p4.y * Qv[lane * 4 + 1] + p4.z * Qv[lane * 4 + 2] +
                     p4.w * Qv[lane * 4 + 3];
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xffffffff, s, off);
            }
            if (lane == 0) {
                sc[j] = s * scale + (Mb ? Mb[j] : 0.0f);
            }
        }
    } else if (dk == 64 && vec_aligned) {
        // Preserve one thread per key (important for Magpie's long cache) while reducing each
        // dot product from 64 scalar loads/instructions to 16 aligned float4 operations.
        for (int j = key_begin + d; j < kv; j += dk) {
            const int row = (q - 1) + j - i;
            float ac = 0.0f;
            float bd = 0.0f;
#pragma unroll
            for (int dd = 0; dd < 64; dd += 4) {
                const float4 k4 = attention_load_kv4<T, Cached>(
                    Kh, Kch, j, cache_len, ring_head, k_sj, cache_sj, dd);
                const float4 qu4 = attention_load4(Qu + dd);
                ac += k4.x * qu4.x + k4.y * qu4.y + k4.z * qu4.z + k4.w * qu4.w;
                if (relative) {
                    const float4 p4 = attention_load4(Ph + (size_t)row * p_sr + dd);
                    const float4 qv4 = attention_load4(Qv + dd);
                    bd += p4.x * qv4.x + p4.y * qv4.y + p4.z * qv4.z + p4.w * qv4.w;
                }
            }
            sc[j] = (ac + bd) * scale + (Mb ? Mb[j] : 0.0f);
        }
    } else {
        for (int j = key_begin + d; j < kv; j += dk) {
            const int row = (q - 1) + j - i;  // rel-shift index
            float ac = 0.0f, bd = 0.0f;
            for (int dd = 0; dd < dk; dd++) {
                ac += attention_load_kv<T, Cached>(
                          Kh, Kch, j, cache_len, ring_head, k_sj, cache_sj, dd) *
                      Qu[dd];
                if (relative) {
                    const T* Pr = Ph + (size_t)row * p_sr;
                    bd += (float)Pr[dd] * Qv[dd];
                }
            }
            sc[j] = (ac + bd) * scale + (Mb ? Mb[j] : 0.0f);
        }
    }
    __syncthreads();

    // block max over sc[0..kv)
    float lm = -INFINITY;
    for (int j = key_begin + d; j < kv; j += dk) lm = fmaxf(lm, sc[j]);
    red[d] = lm;
    __syncthreads();
    for (int s = dk / 2; s > 0; s >>= 1) {
        if (d < s)
            red[d] = fmaxf(red[d], red[d + s]);
        __syncthreads();
    }
    const float m = red[0];
    __syncthreads();

    // exp + block sum
    float ls = 0.0f;
    for (int j = key_begin + d; j < kv; j += dk) {
        const float e = __expf(sc[j] - m);
        sc[j] = e;
        ls += e;
    }
    red[d] = ls;
    __syncthreads();
    for (int s = dk / 2; s > 0; s >>= 1) {
        if (d < s)
            red[d] += red[d + s];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    __syncthreads();

    // ctx[d] = inv * sum_j softmax(sc[j]) * V[j,d]   (thread d owns output dim d)
    float c = 0.0f;
    for (int j = key_begin; j < kv; j++) {
        c += sc[j] *
             attention_load_kv<T, Cached>(Vh, Vch, j, cache_len, ring_head, v_sj, cache_sj, d);
    }
    ctx[(size_t)b * o_sb + (size_t)i * o_si + (size_t)h * o_sh + d] = c * inv;
}

// Offline relative-position attention on tensor cores (opt-in through
// fused_attn_set_tensor_cores). The scalar kernels above re-read every K/V/P
// row once per query, which dominates full-context encoders at hundreds of frames.
// Here the three products run as cuBLAS GEMMs (F16 operands, F32 accumulation):
//   AC[b,h] = (q+u) K^T            [q, kv] per (b, h)
//   BD[h]   = (q+v) P^T            [B*q, kv+q-1] per head (P is shared by the batch)
//   ctx     = softmax(scale*(AC + relshift(BD)) + mask) V
// and one kernel applies the relative shift, scale, mask and softmax.

// Qu [b][h][i][d] and Qv [h][b][i][d] in F16, so both GEMMs run as strided batches. With F32
// K/V (strided views of a fused QKV projection), row i of K and V is gathered into contiguous
// F16 [b][h][j][d] in the same pass.
static __global__ void
relpos_tc_prep_q(
    const float* __restrict__ Q, const float* __restrict__ bu, const float* __restrict__ bv,
    half* __restrict__ Qu, half* __restrict__ Qv, const float* __restrict__ K,
    const float* __restrict__ V, half* __restrict__ K16, half* __restrict__ V16, int dk, int q_len,
    int n_head, int batch, long q_sq, long q_sh, long q_sb, long k_sj, long k_sh, long k_sb,
    long v_sj, long v_sh, long v_sb) {
    const int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const float* Qr = Q + (size_t)b * q_sb + (size_t)h * q_sh + (size_t)i * q_sq;
    const size_t row = ((size_t)b * n_head + h) * q_len + i;
    for (int d = threadIdx.x; d < dk; d += blockDim.x) {
        const float x = Qr[d];
        Qu[row * dk + d] = __float2half(x + bu[h * dk + d]);
        Qv[(((size_t)h * batch + b) * q_len + i) * dk + d] = __float2half(x + bv[h * dk + d]);
        if (K16) {
            K16[row * dk + d] =
                __float2half(K[(size_t)b * k_sb + (size_t)h * k_sh + (size_t)i * k_sj + d]);
            V16[row * dk + d] =
                __float2half(V[(size_t)b * v_sb + (size_t)h * v_sh + (size_t)i * v_sj + d]);
        }
    }
}

static __device__ __forceinline__ float
relpos_tc_block_reduce(float x, float* red, bool is_max) {
    for (int off = 16; off > 0; off >>= 1) {
        const float y = __shfl_xor_sync(0xffffffff, x, off);
        x = is_max ? fmaxf(x, y) : x + y;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) {
        red[warp] = x;
    }
    __syncthreads();
    x = lane < nw ? red[lane] : (is_max ? -INFINITY : 0.0f);
    for (int off = 16; off > 0; off >>= 1) {
        const float y = __shfl_xor_sync(0xffffffff, x, off);
        x = is_max ? fmaxf(x, y) : x + y;
    }
    return x;
}

// One block per (query, b*n_head + h) row: scores = scale*(AC + BD[(q-1)+j-i]) + mask,
// written back as F16 softmax probabilities for the PV GEMM.
static __global__ void
relpos_tc_softmax(
    const float* __restrict__ AC, const float* __restrict__ BD, const float* __restrict__ mask,
    half* __restrict__ probs, int q_len, int kv, int n_pos, int n_head, int batch, float scale,
    long m_sq, long m_sb) {
    __shared__ float red[32];
    const int i = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / n_head, h = bh % n_head;
    const float* ac = AC + ((size_t)bh * q_len + i) * kv;
    const float* bd = BD + (((size_t)h * batch + b) * q_len + i) * n_pos + (q_len - 1 - i);
    const float* mb = mask ? mask + (size_t)b * m_sb + (size_t)i * m_sq : nullptr;
    half* out = probs + ((size_t)bh * q_len + i) * kv;

    float m = -INFINITY;
    for (int j = threadIdx.x; j < kv; j += blockDim.x) {
        m = fmaxf(m, (ac[j] + bd[j]) * scale + (mb ? mb[j] : 0.0f));
    }
    m = relpos_tc_block_reduce(m, red, true);
    float s = 0.0f;
    for (int j = threadIdx.x; j < kv; j += blockDim.x) {
        s += __expf((ac[j] + bd[j]) * scale + (mb ? mb[j] : 0.0f) - m);
    }
    const float inv = 1.0f / relpos_tc_block_reduce(s, red, false);
    for (int j = threadIdx.x; j < kv; j += blockDim.x) {
        out[j] = __float2half(__expf((ac[j] + bd[j]) * scale + (mb ? mb[j] : 0.0f) - m) * inv);
    }
}

// Returns false, with nothing written, when the temporaries do not fit on the device: the caller
// then runs the per-query kernels.
static bool
relpos_attention_tensor_cores(
    const struct ggml_cuda_custom_op_ctx* ctx, const float* Q, const void* K_in, const void* V_in,
    bool kv_f32, const half* P, const float* bu, const float* bv, const float* mask, float* dst,
    int dk, int q_len, int kv, int n_head, int batch, float scale, long q_sq, long q_sh, long q_sb,
    long k_sj, long k_sh, long k_sb, long v_sj, long v_sh, long v_sb, long p_sr, long p_sh,
    long o_si, long o_sh, long o_sb, long m_sq, long m_sb) {
    using nemo_speech::kernels::PoolAlloc;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    const int n_pos = kv + q_len - 1;
    const size_t rows = (size_t)batch * n_head * q_len;

    PoolAlloc<half> qu(ctx), qv(ctx);
    PoolAlloc<float> ac(ctx), bd(ctx);
    PoolAlloc<half> probs(ctx), k16(ctx), v16(ctx);
    if (!qu.try_alloc(rows * dk) || !qv.try_alloc(rows * dk) || !ac.try_alloc(rows * kv) ||
        !bd.try_alloc(rows * n_pos) || !probs.try_alloc(rows * kv) ||
        (kv_f32 && (!k16.try_alloc(rows * dk) || !v16.try_alloc(rows * dk)))) {
        return false;
    }
    cublasHandle_t handle = static_cast<cublasHandle_t>(ctx->cublas_handle(ctx->backend));
    const half* K = (const half*)K_in;
    const half* V = (const half*)V_in;

    relpos_tc_prep_q<<<dim3(q_len, n_head, batch), 128, 0, stream>>>(
        Q, bu, bv, qu.get(), qv.get(), kv_f32 ? (const float*)K_in : nullptr,
        kv_f32 ? (const float*)V_in : nullptr, kv_f32 ? k16.get() : nullptr,
        kv_f32 ? v16.get() : nullptr, dk, q_len, n_head, batch, q_sq, q_sh, q_sb, k_sj, k_sh, k_sb,
        v_sj, v_sh, v_sb);
    NEMO_CUDA_CHECK(cudaGetLastError());
    if (kv_f32) {
        K = k16.get();
        V = v16.get();
        k_sj = v_sj = dk;
        k_sh = v_sh = (long)kv * dk;
    }

    const float one = 1.0f, zero = 0.0f;
    // AC: column-major [kv, q] = K^T(kv x dk) * Qu(dk x q), one batch entry per (b, h).
    NEMO_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, kv, q_len, dk, &one, K, CUDA_R_16F, (int)k_sj, k_sh,
        qu.get(), CUDA_R_16F, dk, (long long)q_len * dk, &zero, ac.get(), CUDA_R_32F, kv,
        (long long)q_len * kv, batch * n_head, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    // BD: column-major [n_pos, batch*q] = P^T * Qv per head.
    NEMO_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, n_pos, batch * q_len, dk, &one, P, CUDA_R_16F, (int)p_sr,
        p_sh, qv.get(), CUDA_R_16F, dk, (long long)batch * q_len * dk, &zero, bd.get(), CUDA_R_32F,
        n_pos, (long long)batch * q_len * n_pos, n_head, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    relpos_tc_softmax<<<dim3(q_len, batch * n_head), 128, 0, stream>>>(
        ac.get(), bd.get(), mask, probs.get(), q_len, kv, n_pos, n_head, batch, scale, m_sq, m_sb);
    NEMO_CUDA_CHECK(cudaGetLastError());

    // ctx: column-major [dk, q] = V(dk x kv) * probs(kv x q), written in place at the output
    // strides.
    for (int b = 0; b < batch; ++b) {
        NEMO_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, dk, q_len, kv, &one, V + (size_t)b * n_head * v_sh,
            CUDA_R_16F, (int)v_sj, v_sh, probs.get() + (size_t)b * n_head * q_len * kv, CUDA_R_16F,
            kv, (long long)q_len * kv, &zero, dst + (size_t)b * o_sb, CUDA_R_32F, (int)o_si, o_sh,
            n_head, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    return true;
}

namespace nemo_speech::kernels {

// The layouts the kernels compute. The support check and compute share it, so a graph that passes
// the check cannot reach a kernel that would read it wrongly.
static bool
fused_attention_layout_ok(const struct ggml_tensor* op) {
    const ggml_tensor* q = op->src[0];
    const ggml_tensor* k = op->src[1];
    const ggml_tensor* v = op->src[2];
    const ggml_tensor* p = op->src[3];
    const ggml_tensor* bias_u = op->src[4];
    const ggml_tensor* bias_v = op->src[5];
    const ggml_tensor* mask = op->src[6];
    const ggml_tensor* kv_cache = op->src[7];
    const ggml_tensor* slot_ids = op->src[8];
    const ggml_tensor* cache_state = op->src[9];
    if (q == nullptr || k == nullptr || v == nullptr) {
        return false;
    }
    // An F32 query and result, K/V/P together in F32 or F16.
    if (q->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16) || v->type != k->type) {
        return false;
    }
    FusedAttnParams params{};
    std::memcpy(&params, ggml_custom_op_ext_params(op), sizeof(params));
    const int64_t d_k = q->ne[0], q_len = q->ne[1], n_head = q->ne[2], batch = q->ne[3];
    // d_k is a power of two, and the generic kernel runs one thread per element of a row.
    if ((d_k & (d_k - 1)) != 0 || d_k > 1024) {
        return false;
    }
    if (k->ne[0] != d_k || v->ne[0] != d_k || v->ne[1] != k->ne[1] || k->ne[2] != n_head ||
        v->ne[2] != n_head || k->ne[3] != batch || v->ne[3] != batch) {
        return false;
    }
    if (p != nullptr) {
        if (p->type != k->type || p->ne[0] != d_k || p->ne[2] != n_head || bias_u == nullptr ||
            bias_v == nullptr || bias_u->type != GGML_TYPE_F32 || bias_v->type != GGML_TYPE_F32 ||
            bias_u->ne[0] != d_k || bias_v->ne[0] != d_k || bias_u->ne[1] != n_head ||
            bias_v->ne[1] != n_head) {
            return false;
        }
    }
    const bool cached = kv_cache != nullptr;
    const int64_t cache_len = cached ? params.cache_len : 0;
    if (cached) {
        if (slot_ids == nullptr || cache_state == nullptr || kv_cache->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(kv_cache) || kv_cache->ne[0] != d_k * n_head * cache_len ||
            kv_cache->ne[2] != 2 || kv_cache->ne[3] != 1 || slot_ids->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(slot_ids) || slot_ids->ne[0] != batch ||
            cache_state->type != GGML_TYPE_I32 || !ggml_is_contiguous(cache_state) ||
            cache_state->ne[0] != batch || (cache_state->ne[1] != 1 && cache_state->ne[1] != 2)) {
            return false;
        }
    } else if (slot_ids != nullptr || cache_state != nullptr) {
        return false;
    }
    if (mask != nullptr) {
        if (mask->type != GGML_TYPE_F32 || !ggml_is_contiguous(mask) ||
            mask->ne[0] != cache_len + k->ne[1]) {
            return false;
        }
        // Streaming: shared across the batch or one key-mask column per stream. Offline: a shared
        // or per-batch key vector, or one column per query.
        if (cached ? ((mask->ne[1] != 1 && mask->ne[1] != batch) || mask->ne[2] != 1 ||
                      mask->ne[3] != 1)
                   : ((mask->ne[1] != 1 && mask->ne[1] != q_len) || mask->ne[2] != 1 ||
                      (mask->ne[3] != 1 && mask->ne[3] != batch))) {
            return false;
        }
    }
    return true;
}

// Shared memory of the generic kernel: Qu, Qv, a reduction row and one score per key. The
// other kernels need less.
static size_t
fused_attention_shmem(int64_t d_k, int64_t kv_len) {
    return ((size_t)3 * d_k + (size_t)kv_len) * sizeof(float);
}

// The default per-block shared memory of a device, which is what ctx->smpb holds.
static size_t
fused_attention_device_shmem(int device) {
    constexpr int kDefault = 48 * 1024;
    static std::atomic<int> cached[GGML_CUDA_MAX_DEVICES] = {};
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return kDefault;
    }
    int value = cached[device].load(std::memory_order_relaxed);
    if (value == 0) {
        if (cudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerBlock, device) !=
                cudaSuccess ||
            value <= 0) {
            (void)cudaGetLastError();
            value = kDefault;
        }
        cached[device].store(value, std::memory_order_relaxed);
    }
    return (size_t)value;
}

bool
fused_attention_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    (void)cc;
    (void)highest_compiled_arch;
    if (!fused_attention_layout_ok(op)) {
        return false;
    }
    // A key window too long for shared memory is left to another backend.
    FusedAttnParams params{};
    std::memcpy(&params, ggml_custom_op_ext_params(op), sizeof(params));
    const int64_t cache_len = op->src[7] != nullptr ? params.cache_len : 0;
    const int64_t kv_len = cache_len + op->src[1]->ne[1];
    return fused_attention_shmem(op->src[0]->ne[0], kv_len) <= fused_attention_device_shmem(device);
}

void
fused_attention_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    const ggml_tensor* q = dst->src[0];
    const ggml_tensor* k = dst->src[1];
    const ggml_tensor* v = dst->src[2];
    const ggml_tensor* p = dst->src[3];
    const ggml_tensor* bias_u = dst->src[4];
    const ggml_tensor* bias_v = dst->src[5];
    const ggml_tensor* mask = dst->src[6];  // may be null
    const ggml_tensor* kv_cache = dst->src[7];
    const ggml_tensor* slot_ids = dst->src[8];
    const ggml_tensor* cache_state = dst->src[9];
    const bool cached = kv_cache != nullptr;
    const bool relative = p != nullptr;

    GGML_ASSERT(fused_attention_layout_ok(dst) && "fused_attention: unsupported layout");

    FusedAttnParams params{};
    std::memcpy(&params, ggml_custom_op_ext_params(dst), sizeof(params));

    const int d_k = q->ne[0];
    const int q_len = q->ne[1];
    const int n_head = q->ne[2];
    const int batch = q->ne[3];
    const int chunk_len = k->ne[1];
    const int cache_len = cached ? params.cache_len : 0;
    const int kv_len = cache_len + chunk_len;

    const long m_sq = (mask != nullptr && !cached && mask->ne[1] == q_len && q_len > 1)
                          ? (long)(mask->nb[1] / sizeof(float))
                          : 0;
    const long m_sb = (mask != nullptr && batch > 1 &&
                       ((cached && mask->ne[1] == batch) || (!cached && mask->ne[3] == batch)))
                          ? (long)((cached ? mask->nb[1] : mask->nb[3]) / sizeof(float))
                          : 0;

    const float scale = params.scale;

    // Element strides from tensor byte strides. d_k rows must be contiguous
    // (constructor invariant), everything else is free-form.
    const size_t qe = ggml_type_size(q->type);
    const size_t ke = ggml_type_size(k->type);
    const long q_sq = (long)(q->nb[1] / qe), q_sh = (long)(q->nb[2] / qe),
               q_sb = (long)(q->nb[3] / qe);
    const long k_sj = (long)(k->nb[1] / ke), k_sh = (long)(k->nb[2] / ke),
               k_sb = (long)(k->nb[3] / ke);
    const long v_sj = (long)(v->nb[1] / ke), v_sh = (long)(v->nb[2] / ke),
               v_sb = (long)(v->nb[3] / ke);
    const long cache_sj = (long)d_k * n_head;
    const long cache_ss = cached ? (long)(kv_cache->nb[1] / sizeof(float)) : 0;
    const long cache_sp = cached ? (long)(kv_cache->nb[2] / sizeof(float)) : 0;
    const size_t pe = relative ? ggml_type_size(p->type) : ke;
    const long p_sr = relative ? (long)(p->nb[1] / pe) : 0;
    const long p_sh = relative ? (long)(p->nb[2] / pe) : 0;
    const size_t oe = ggml_type_size(dst->type);
    const long o_si = (long)(dst->nb[1] / oe), o_sh = (long)(dst->nb[2] / oe),
               o_sb = (long)(dst->nb[3] / oe);

    const int device = ctx->device;
    const size_t shmem = fused_attention_shmem(d_k, kv_len);
    const size_t max_shmem = ctx->smpb;
    GGML_ASSERT(shmem <= max_shmem && "fused_attention: kv window too large for shared memory");

    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    const float* cache_k = cached ? (const float*)kv_cache->data : nullptr;
    const float* cache_v = cached ? cache_k + cache_sp : nullptr;
    const int32_t* active_slots = cached ? (const int32_t*)slot_ids->data : nullptr;
    const int32_t* active_ring_heads = cached ? (const int32_t*)cache_state->data : nullptr;
    const int32_t* active_lengths =
        cached && cache_state->ne[1] == 2 ? active_ring_heads + cache_state->ne[0] : nullptr;

    // Four-value loads need an aligned base and strides. Other views run the generic kernel's
    // scalar loop.
    const auto aligned = [](const void* ptr, size_t element_size) {
        return reinterpret_cast<uintptr_t>(ptr) % (4 * element_size) == 0;
    };
    const auto strides4 = [](long a, long b, long c) {
        return a % 4 == 0 && b % 4 == 0 && c % 4 == 0;
    };
    const bool vec_aligned =
        aligned(q->data, qe) && strides4(q_sq, q_sh, q_sb) && aligned(k->data, ke) &&
        strides4(k_sj, k_sh, k_sb) && aligned(v->data, ke) && strides4(v_sj, v_sh, v_sb) &&
        (!relative ||
         (aligned(p->data, pe) && strides4(p_sr, p_sh, 0) && aligned(bias_u->data, sizeof(float)) &&
          aligned(bias_v->data, sizeof(float)))) &&
        (!cached || (aligned(kv_cache->data, sizeof(float)) && strides4(cache_ss, cache_sp, 0)));
    // The fixed-shape relative-position kernels attend to every cached row.
    const bool all_cached_rows = active_lengths == nullptr;

    auto update_cache = [&]() {
        if (!cached) {
            return;
        }
        const dim3 update_grid((d_k * n_head + 255) / 256, batch, 2);
        if (k->type == GGML_TYPE_F16) {
            fused_attention_update_cache_kernel<half><<<update_grid, 256, 0, stream>>>(
                (float*)kv_cache->data, (const half*)k->data, (const half*)v->data, active_slots,
                active_ring_heads, cache_len, chunk_len, d_k * n_head, d_k, cache_ss, cache_sp,
                k_sj, k_sh, k_sb, v_sj, v_sh, v_sb);
        } else {
            fused_attention_update_cache_kernel<float><<<update_grid, 256, 0, stream>>>(
                (float*)kv_cache->data, (const float*)k->data, (const float*)v->data, active_slots,
                active_ring_heads, cache_len, chunk_len, d_k * n_head, d_k, cache_ss, cache_sp,
                k_sj, k_sh, k_sb, v_sj, v_sh, v_sb);
        }
    };

    // Offline relative attention over contiguous F16 K/V on tensor cores (opt-in).
    const bool kv_f32 = k->type == GGML_TYPE_F32;
    const bool use_tensor_cores =
        params.tensor_cores != 0 && relative && !cached && p->type == GGML_TYPE_F16 && q_len > 1 &&
        kv_len == q_len &&
        (kv_f32 || (k_sj == d_k && k_sb == k_sh * n_head && v_sj == d_k && v_sb == v_sh * n_head));
    if (use_tensor_cores &&
        relpos_attention_tensor_cores(
            ctx, (const float*)q->data, k->data, v->data, kv_f32, (const half*)p->data,
            (const float*)bias_u->data, (const float*)bias_v->data,
            mask ? (const float*)mask->data : nullptr, (float*)dst->data, d_k, q_len, kv_len,
            n_head, batch, scale, q_sq, q_sh, q_sb, k_sj, k_sh, k_sb, v_sj, v_sh, v_sb, p_sr, p_sh,
            o_si, o_sh, o_sb, m_sq, m_sb)) {
        return;
    }

    const bool use_cached_q1_warp64 = !relative && cached && NEMO_CUDA_CC_IS_NVIDIA(ctx->cc) &&
                                      ctx->warp_size == 32 && d_k == 64 && q_len == 1 &&
                                      vec_aligned;
    // Several blocks per (head, batch) combine through a workspace. When it cannot be allocated
    // the generic kernel below runs instead.
    PoolAlloc<float> partials(ctx);
    PoolAlloc<int> counters(ctx);
    int q1_splits = (kv_len + 95) / 96;
    q1_splits = q1_splits < 1 ? 1 : (q1_splits > 8 ? 8 : q1_splits);
    const bool q1_workspace =
        !use_cached_q1_warp64 || q1_splits == 1 ||
        (partials.try_alloc((size_t)batch * n_head * q1_splits * 66) != nullptr &&
         counters.try_alloc((size_t)batch * n_head) != nullptr);
    if (use_cached_q1_warp64 && q1_workspace) {
        constexpr int threads = 256;
        constexpr int warps = threads / 32;
        constexpr int value_partials = 4 * 64;
        // Split the key range across blocks (~96 keys per block) so a
        // (head, batch) pair uses several SMs when the cache is long.
        const int splits = q1_splits;
        const int per_split = (kv_len + splits - 1) / splits;
        const size_t split_shmem =
            ((size_t)64 + warps + value_partials + per_split) * sizeof(float);
        GGML_ASSERT(split_shmem <= max_shmem);
        const dim3 split_grid(n_head, splits, batch);
        if (splits > 1) {
            NEMO_CUDA_CHECK(
                cudaMemsetAsync(counters.get(), 0, (size_t)batch * n_head * sizeof(int), stream));
        }
        if (k->type == GGML_TYPE_F16) {
            fused_cached_attention_q1_d64_split_kernel<half, true>
                <<<split_grid, threads, split_shmem, stream>>>(
                    (const float*)q->data, (const half*)k->data, (const half*)v->data,
                    mask ? (const float*)mask->data : nullptr, (float*)dst->data, cache_k, cache_v,
                    active_slots, active_ring_heads, active_lengths, kv_len, cache_len, scale, q_sh,
                    q_sb, k_sj, k_sh, k_sb, v_sj, v_sh, v_sb, cache_sj, cache_ss, o_sh, o_sb, m_sb,
                    partials.get(), counters.get(), splits);
        } else {
            fused_cached_attention_q1_d64_split_kernel<float, true>
                <<<split_grid, threads, split_shmem, stream>>>(
                    (const float*)q->data, (const float*)k->data, (const float*)v->data,
                    mask ? (const float*)mask->data : nullptr, (float*)dst->data, cache_k, cache_v,
                    active_slots, active_ring_heads, active_lengths, kv_len, cache_len, scale, q_sh,
                    q_sb, k_sj, k_sh, k_sb, v_sj, v_sh, v_sb, cache_sj, cache_ss, o_sh, o_sb, m_sb,
                    partials.get(), counters.get(), splits);
        }
        update_cache();
        return;
    }

    // Select fixed-shape relative-position kernels when their geometry and
    // device requirements are met. For Q=2, KV=72, occupancy determines
    // whether one block processes one or two query rows.
    const bool use_sm100_q2 = relative && ctx->cc == RELPOS_ATTN_CC_SM100 && ctx->warp_size == 32 &&
                              d_k == RELPOS_ATTN_DK_128 && q_len == 2 && kv_len == 72 &&
                              m_sq == 0 && vec_aligned && all_cached_rows;
    const bool use_register_q2 =
        relative && NEMO_CUDA_CC_IS_NVIDIA(ctx->cc) && ctx->cc >= NEMO_CUDA_CC_AMPERE &&
        ctx->warp_size == 32 && d_k == RELPOS_ATTN_DK_128 && q_len == 2 && kv_len == 72 && cached &&
        cache_len == 70 && chunk_len == 2 && n_head == 8 && vec_aligned && all_cached_rows;
    const bool use_register_q4 =
        relative && NEMO_CUDA_CC_IS_NVIDIA(ctx->cc) && ctx->cc >= NEMO_CUDA_CC_AMPERE &&
        ctx->warp_size == 32 && d_k == RELPOS_ATTN_DK_128 && q_len == 4 && kv_len == 60 && cached &&
        cache_len == 56 && chunk_len == 4 && n_head == 8 && vec_aligned && all_cached_rows;
    const bool common_q = q_len == 1 || q_len == 2 || q_len == 4 || q_len == 7 || q_len == 14;
    const bool use_register_common =
        relative && NEMO_CUDA_CC_IS_NVIDIA(ctx->cc) && ctx->cc >= NEMO_CUDA_CC_AMPERE &&
        ctx->warp_size == 32 && d_k == RELPOS_ATTN_DK_128 && common_q &&
        (cache_len == 56 || cache_len == 70) && cached && chunk_len == q_len && n_head == 8 &&
        vec_aligned && all_cached_rows;
    if (use_register_q4) {
        constexpr int register_warps = 6;
        constexpr int register_queries = 4;
        const size_t register_shmem =
            ((size_t)register_warps * register_queries +
             (size_t)register_warps * register_queries * RELPOS_ATTN_DK_128) *
            sizeof(float);
        GGML_ASSERT(register_shmem <= max_shmem);
        const dim3 register_grid(n_head, batch, 1);
        if (k->type == GGML_TYPE_F16) {
            fused_relpos_attn_q4_register_kernel<half>
                <<<register_grid, 192, register_shmem, stream>>>(
                    (const float*)q->data, (const half*)k->data, (const half*)v->data,
                    (const half*)p->data, (const float*)bias_u->data, (const float*)bias_v->data,
                    mask ? (const float*)mask->data : nullptr, (float*)dst->data, cache_k, cache_v,
                    active_slots, active_ring_heads, scale, q_sq, q_sh, q_sb, k_sj, k_sh, k_sb,
                    v_sj, v_sh, v_sb, cache_sj, cache_ss, p_sr, p_sh, o_si, o_sh, o_sb, m_sb);
        } else {
            fused_relpos_attn_q4_register_kernel<float>
                <<<register_grid, 192, register_shmem, stream>>>(
                    (const float*)q->data, (const float*)k->data, (const float*)v->data,
                    (const float*)p->data, (const float*)bias_u->data, (const float*)bias_v->data,
                    mask ? (const float*)mask->data : nullptr, (float*)dst->data, cache_k, cache_v,
                    active_slots, active_ring_heads, scale, q_sq, q_sh, q_sb, k_sj, k_sh, k_sb,
                    v_sj, v_sh, v_sb, cache_sj, cache_ss, p_sr, p_sh, o_si, o_sh, o_sb, m_sb);
        }
        update_cache();
        return;
    }
    if (use_register_q2) {
        constexpr int register_warps = 8;
        const size_t register_shmem =
            ((size_t)register_warps * 2 + (size_t)register_warps * 2 * RELPOS_ATTN_DK_128) *
            sizeof(float);
        GGML_ASSERT(register_shmem <= max_shmem);
        const dim3 register_grid(n_head, batch, 1);
        if (k->type == GGML_TYPE_F16) {
            fused_relpos_attn_q2_register_kernel<half>
                <<<register_grid, 256, register_shmem, stream>>>(
                    (const float*)q->data, (const half*)k->data, (const half*)v->data,
                    (const half*)p->data, (const float*)bias_u->data, (const float*)bias_v->data,
                    mask ? (const float*)mask->data : nullptr, (float*)dst->data, cache_k, cache_v,
                    active_slots, active_ring_heads, scale, q_sq, q_sh, q_sb, k_sj, k_sh, k_sb,
                    v_sj, v_sh, v_sb, cache_sj, cache_ss, p_sr, p_sh, o_si, o_sh, o_sb, m_sb);
        } else {
            fused_relpos_attn_q2_register_kernel<float>
                <<<register_grid, 256, register_shmem, stream>>>(
                    (const float*)q->data, (const float*)k->data, (const float*)v->data,
                    (const float*)p->data, (const float*)bias_u->data, (const float*)bias_v->data,
                    mask ? (const float*)mask->data : nullptr, (float*)dst->data, cache_k, cache_v,
                    active_slots, active_ring_heads, scale, q_sq, q_sh, q_sb, k_sj, k_sh, k_sb,
                    v_sj, v_sh, v_sb, cache_sj, cache_ss, p_sr, p_sh, o_si, o_sh, o_sb, m_sb);
        }
        update_cache();
        return;
    }
    if (use_register_common) {
        constexpr int register_warps = 8;
        constexpr int register_queries = 2;
        const size_t register_shmem =
            ((size_t)register_warps * register_queries +
             (size_t)register_warps * register_queries * RELPOS_ATTN_DK_128) *
            sizeof(float);
        GGML_ASSERT(register_shmem <= max_shmem);
        const dim3 register_grid(n_head, batch, (q_len + register_queries - 1) / register_queries);
        if (k->type == GGML_TYPE_F16) {
            fused_relpos_attn_common_q2_register_kernel<half>
                <<<register_grid, 256, register_shmem, stream>>>(
                    (const float*)q->data, (const half*)k->data, (const half*)v->data,
                    (const half*)p->data, (const float*)bias_u->data, (const float*)bias_v->data,
                    mask ? (const float*)mask->data : nullptr, (float*)dst->data, cache_k, cache_v,
                    active_slots, active_ring_heads, q_len, kv_len, cache_len, scale, q_sq, q_sh,
                    q_sb, k_sj, k_sh, k_sb, v_sj, v_sh, v_sb, cache_sj, cache_ss, p_sr, p_sh, o_si,
                    o_sh, o_sb, m_sb);
        } else {
            fused_relpos_attn_common_q2_register_kernel<float>
                <<<register_grid, 256, register_shmem, stream>>>(
                    (const float*)q->data, (const float*)k->data, (const float*)v->data,
                    (const float*)p->data, (const float*)bias_u->data, (const float*)bias_v->data,
                    mask ? (const float*)mask->data : nullptr, (float*)dst->data, cache_k, cache_v,
                    active_slots, active_ring_heads, q_len, kv_len, cache_len, scale, q_sq, q_sh,
                    q_sb, k_sj, k_sh, k_sb, v_sj, v_sh, v_sb, cache_sj, cache_ss, p_sr, p_sh, o_si,
                    o_sh, o_sb, m_sb);
        }
        update_cache();
        return;
    }
    if (use_sm100_q2) {
        const size_t warp_shmem =
            ((size_t)2 * RELPOS_ATTN_DK_128 + kv_len + RELPOS_ATTN_WARPS_128) * sizeof(float);
        const size_t q2_shmem = ((size_t)4 * RELPOS_ATTN_DK_128 + (size_t)2 * kv_len +
                                 (size_t)2 * RELPOS_ATTN_WARPS_128) *
                                sizeof(float);
        GGML_ASSERT(q2_shmem <= max_shmem);

        int max_single_blocks_per_sm;
        if (k->type == GGML_TYPE_F16) {
            max_single_blocks_per_sm =
                cached ? relpos_attn_warp_128_max_blocks_per_sm<half, true>(device, warp_shmem)
                       : relpos_attn_warp_128_max_blocks_per_sm<half, false>(device, warp_shmem);
        } else {
            max_single_blocks_per_sm =
                cached ? relpos_attn_warp_128_max_blocks_per_sm<float, true>(device, warp_shmem)
                       : relpos_attn_warp_128_max_blocks_per_sm<float, false>(device, warp_shmem);
        }
        const int64_t single_query_blocks = (int64_t)n_head * q_len * batch;
        const int64_t single_wave_blocks = (int64_t)ctx->nsm * max_single_blocks_per_sm;
        const bool fuse_queries = single_query_blocks > single_wave_blocks;
        const dim3 tuned_grid(n_head, fuse_queries ? 1 : q_len, batch);

        auto launch_tuned = [&](auto scalar, auto cache_tag) {
            using T = decltype(scalar);
            constexpr bool Cached = decltype(cache_tag)::value;
            if (fuse_queries) {
                fused_relpos_attn_q2_warp_128_kernel<T, Cached>
                    <<<tuned_grid, RELPOS_ATTN_DK_128, q2_shmem, stream>>>(
                        (const float*)q->data, (const T*)k->data, (const T*)v->data,
                        (const T*)p->data, (const float*)bias_u->data, (const float*)bias_v->data,
                        mask ? (const float*)mask->data : nullptr, (float*)dst->data, cache_k,
                        cache_v, active_slots, active_ring_heads, kv_len, cache_len, scale, q_sq,
                        q_sh, q_sb, k_sj, k_sh, k_sb, v_sj, v_sh, v_sb, cache_sj, cache_ss, p_sr,
                        p_sh, o_si, o_sh, o_sb, m_sb);
            } else {
                fused_relpos_attn_warp_128_kernel<T, Cached>
                    <<<tuned_grid, RELPOS_ATTN_DK_128, warp_shmem, stream>>>(
                        (const float*)q->data, (const T*)k->data, (const T*)v->data,
                        (const T*)p->data, (const float*)bias_u->data, (const float*)bias_v->data,
                        mask ? (const float*)mask->data : nullptr, (float*)dst->data, cache_k,
                        cache_v, active_slots, active_ring_heads, kv_len, cache_len, scale, q_sq,
                        q_sh, q_sb, k_sj, k_sh, k_sb, v_sj, v_sh, v_sb, cache_sj, cache_ss, p_sr,
                        p_sh, o_si, o_sh, o_sb, m_sb);
            }
        };
        if (k->type == GGML_TYPE_F16) {
            if (cached) {
                launch_tuned(half{}, std::true_type{});
            } else {
                launch_tuned(half{}, std::false_type{});
            }
        } else {
            if (cached) {
                launch_tuned(float{}, std::true_type{});
            } else {
                launch_tuned(float{}, std::false_type{});
            }
        }
        update_cache();
        return;
    }

    const dim3 grid(n_head, q_len, batch);
    auto launch_generic = [&](auto scalar, auto cache_tag) {
        using T = decltype(scalar);
        constexpr bool Cached = decltype(cache_tag)::value;
        fused_attention_kernel<T, Cached><<<grid, d_k, shmem, stream>>>(
            (const float*)q->data, (const T*)k->data, (const T*)v->data,
            relative ? (const T*)p->data : nullptr, relative ? (const float*)bias_u->data : nullptr,
            relative ? (const float*)bias_v->data : nullptr,
            mask ? (const float*)mask->data : nullptr, (float*)dst->data, cache_k, cache_v,
            active_slots, active_ring_heads, active_lengths, q_len, kv_len, n_head, cache_len,
            scale, relative, vec_aligned, q_sq, q_sh, q_sb, k_sj, k_sh, k_sb, v_sj, v_sh, v_sb,
            cache_sj, cache_ss, p_sr, p_sh, o_si, o_sh, o_sb, m_sq, m_sb);
    };
    if (k->type == GGML_TYPE_F16) {
        if (cached) {
            launch_generic(half{}, std::true_type{});
        } else {
            launch_generic(half{}, std::false_type{});
        }
    } else {
        if (cached) {
            launch_generic(float{}, std::true_type{});
        } else {
            launch_generic(float{}, std::false_type{});
        }
    }
    update_cache();
}

}  // namespace nemo_speech::kernels
