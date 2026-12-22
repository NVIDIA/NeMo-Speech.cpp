// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Attention over persistent per-stream K/V caches for in-flight batching (Phonon TTS):
//   fused_attn_window: windowed causal attention over a per-stream F16 K/V ring (the Mimi
//                      decoder's transformer);
//   fused_attn_slot:   causal attention over per-sequence F16 K/V caches, one query row per
//                      (slot, position) (the flow LM's step and batched prefill), batch-invariant.
// Builders and contracts: custom_ops.h.
#include <mma.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#include "cuda_common.cuh"
#include "custom_ops.h"

namespace nemo_speech::kernels {

namespace {

// The device's opt-in shared memory per block (the most a launch can ask for).
int
device_smem_optin(int device) {
    static std::atomic<int> cached[GGML_CUDA_MAX_DEVICES] = {};
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 48 * 1024;
    }
    int value = cached[device].load(std::memory_order_relaxed);
    if (value == 0) {
        if (cudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) !=
                cudaSuccess ||
            value <= 0) {
            (void)cudaGetLastError();
            value = 48 * 1024;
        }
        cached[device].store(value, std::memory_order_relaxed);
    }
    return value;
}

// Opt a kernel in, once per device, to the most shared memory supports() allows: every caller sets
// the same value, so concurrent first calls cannot leave the limit below a launch's request.
template <typename F>
void
set_smem_limit(F kernel, int device) {
    static std::atomic<bool> done[GGML_CUDA_MAX_DEVICES] = {};
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES && !done[device].load()) {
        NEMO_CUDA_CHECK(cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, device_smem_optin(device)));
        done[device].store(true);
    }
}

}  // namespace

// True when t's data, view offset and strides of dims 1-3 are multiples of n bytes, so vector
// loads of its rows are aligned. The view offset is checked too: supports_op may run before the
// graph is allocated.
static bool
fused_attn_aligned(const ggml_tensor* t, size_t n) {
    return (uintptr_t)t->data % n == 0 && (!t->view_src || t->view_offs % n == 0) &&
           t->nb[1] % n == 0 && t->nb[2] % n == 0 && t->nb[3] % n == 0;
}

// Windowed causal attention over a per-stream F16 K/V ring (ggml_fused_attn_window).
//
// Stream b owns arena slot s = slot_ids[b] and has done[b] steps before this call. Step p lives in
// ring row p % ring of the slot's K and V planes: arena [d_k, ring, n_head, 2 * n_slots], with
// plane 2s holding K and 2s + 1 holding V, i.e. per slot [K then V][head][ring][d_k] F16. The op
// first writes this call's T steps of k/v into the ring, then query step q = done + t attends key
// steps [q - ctx, q]. ring >= ctx + T, so the write never overwrites a key a query still sees.
// With rope_base > 0, q and k are rotated here by their step (ggml_rope mode 0: pair i of a head
// turns by step * rope_base^(-2i/64)), so no separate RoPE pass runs.
//
// One block per (query tile of up to 64 steps, head, stream): the tile's keys [q0 - ctx, q0 + QT)
// are read in place from the ring into shared memory, S = Q K^T and O = P V run on tensor cores
// (F16 in, F32 accumulate), softmax in F32. No mask tensor and no gather of the whole ring.
namespace window_attn_impl {

constexpr int kHd = 64, kQT = 64, kLd = kHd + 8, kMaxPer = 12;  // keys per lane: kp <= 384

static size_t
smem_bytes(int kp) {
    return (size_t)(kQT * kLd + 2 * kp * kLd) * sizeof(half) +
           (size_t)kQT * (kp + 8) * sizeof(float);
}

// keys a tile can see: ctx before its first query plus the tile itself, padded to 16
static int
keys_per_tile(int ctx, int T) {
    return (ctx + (T < kQT ? T : kQT) + 15) / 16 * 16;
}

struct strides {
    int64_t s1, s2, s3;  // elements; dim 0 is contiguous
};

// Pair i of a 64-wide head at step pos, rotated (theta_scale = rope_base^(-2/64); 0: no rotation).
static __device__ __forceinline__ float2
rotate(float2 x, int64_t pos, int i, float theta_scale) {
    if (theta_scale == 0.0f) {
        return x;
    }
    float sn, cs;
    sincosf((float)pos * powf(theta_scale, (float)i), &sn, &cs);
    return make_float2(x.x * cs - x.y * sn, x.x * sn + x.y * cs);
}

static __global__ void
kv_write(
    const float* k, const float* v, strides ks, strides vs, int H, int T, int B,
    const int32_t* slots, const int32_t* done, half* arena, int64_t slot_stride, int ring,
    float theta_scale) {
    const int64_t total = (int64_t)B * T * H * (kHd / 2);
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int p = (int)(i % (kHd / 2));
        const int h = (int)((i / (kHd / 2)) % H);
        const int64_t tok = i / ((int64_t)(kHd / 2) * H);
        const int b = (int)(tok / T), t = (int)(tok % T);
        const int64_t pos = (int64_t)done[b] + t;
        const float2 kk = rotate(
            *(const float2*)(k + h * ks.s1 + t * ks.s2 + b * ks.s3 + 2 * p), pos, p, theta_scale);
        const float2 vv = *(const float2*)(v + h * vs.s1 + t * vs.s2 + b * vs.s3 + 2 * p);
        half* kb = arena + (int64_t)slots[b] * slot_stride +
                   ((int64_t)h * ring + pos % ring) * kHd + 2 * p;
        *(half2*)kb = __floats2half2_rn(kk.x, kk.y);
        *(half2*)(kb + (int64_t)H * ring * kHd) = __floats2half2_rn(vv.x, vv.y);
    }
}

static __global__ void
__launch_bounds__(256) attn(
    const float* q, strides qs, const half* arena, int64_t slot_stride, const int32_t* slots,
    const int32_t* done, int T, int H, int ring, int ctx, int kp, float scale, float theta_scale,
    float* out) {
#if defined(GGML_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)
    GGML_UNUSED_VARS(
        q, qs, arena, slot_stride, slots, done, T, H, ring, ctx, kp, scale, theta_scale, out);
    NEMO_NO_DEVICE_CODE;  // unreachable: ggml_cuda_fused_attn_window_supported() requires Volta+
                          // code
#else
    using namespace nvcuda;
    extern __shared__ __align__(128) unsigned char smem[];
    half* Qs = (half*)smem;
    half* Ks = Qs + kQT * kLd;
    half* Vs = Ks + (size_t)kp * kLd;
    float* Sm = (float*)(Vs + (size_t)kp * kLd);
    const int SL = kp + 8;  // floats per score row; as F16 probabilities, 2 * SL halves
    const int C = H * kHd;
    const int b = blockIdx.z, h = blockIdx.y, t0 = blockIdx.x * kQT;
    const int QT = min(kQT, T - t0);  // multiple of 16 (T is)
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int64_t q0 = (int64_t)done[b] + t0;
    const int64_t kbeg = q0 - ctx > 0 ? q0 - ctx : 0;
    const int nk = (int)(q0 + QT - kbeg), nkp = (nk + 15) / 16 * 16;
    const half* Kg = arena + (int64_t)slots[b] * slot_stride + (int64_t)h * ring * kHd;
    const half* Vg = Kg + (int64_t)H * ring * kHd;
    for (int i = tid; i < kQT * (kHd / 2); i += blockDim.x) {
        const int r = i / (kHd / 2), c = i % (kHd / 2);
        half2 qq = __floats2half2_rn(0.0f, 0.0f);
        if (r < QT) {
            const float2 f = rotate(
                *(const float2*)(q + h * qs.s1 + (int64_t)(t0 + r) * qs.s2 + b * qs.s3 + 2 * c),
                q0 + r, c, theta_scale);
            qq = __floats2half2_rn(f.x, f.y);
        }
        *(half2*)(Qs + r * kLd + 2 * c) = qq;
    }
    const uint4 zero = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < nkp * (kHd / 8); i += blockDim.x) {
        const int r = i / (kHd / 8), c = i % (kHd / 8);
        uint4 kk = zero, vv = zero;
        if (r < nk) {
            const int64_t row = ((kbeg + r) % ring) * kHd + c * 8;
            kk = *(const uint4*)(Kg + row);
            vv = *(const uint4*)(Vg + row);
        }
        *(uint4*)(Ks + r * kLd + c * 8) = kk;
        *(uint4*)(Vs + r * kLd + c * 8) = vv;
    }
    __syncthreads();
    const int ntq = QT / 16, ntk = nkp / 16;
    for (int tile = warp; tile < ntq * ntk; tile += 8) {
        const int ti = tile / ntk, tj = tile % ntk;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int k = 0; k < kHd; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, Qs + ti * 16 * kLd + k, kLd);
            wmma::load_matrix_sync(fb, Ks + tj * 16 * kLd + k, kLd);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        wmma::store_matrix_sync(Sm + ti * 16 * SL + tj * 16, acc, SL, wmma::mem_row_major);
    }
    __syncthreads();
    // Softmax per row (one warp per row); the F16 probabilities overwrite the row in place once
    // the warp holds the row's scores in registers.
    for (int r = warp; r < QT; r += 8) {
        const int64_t qp = q0 + r;
        float sv[kMaxPer];
        float m = -INFINITY;
#pragma unroll
        for (int u = 0; u < kMaxPer; ++u) {
            const int j = lane + 32 * u;
            float sc = -INFINITY;
            if (j < nk) {
                const int64_t ks = kbeg + j;
                if (ks <= qp && ks >= qp - ctx) {
                    sc = Sm[r * SL + j] * scale;
                }
            }
            sv[u] = sc;
            m = fmaxf(m, sc);
        }
        for (int o = 16; o; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        float sum = 0.0f;
#pragma unroll
        for (int u = 0; u < kMaxPer; ++u) {
            sv[u] = sv[u] == -INFINITY ? 0.0f : __expf(sv[u] - m);
            sum += sv[u];
        }
        for (int o = 16; o; o >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float inv = 1.0f / sum;
        __syncwarp();
        half* P = (half*)(Sm + r * SL);
#pragma unroll
        for (int u = 0; u < kMaxPer; ++u) {
            const int j = lane + 32 * u;
            if (j < nkp) {
                P[j] = __float2half(sv[u] * inv);
            }
        }
    }
    __syncthreads();
    const half* P = (const half*)Sm;
    for (int tile = warp; tile < ntq * (kHd / 16); tile += 8) {
        const int ti = tile / (kHd / 16), td = tile % (kHd / 16);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int k = 0; k < ntk; ++k) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, P + (size_t)ti * 16 * 2 * SL + k * 16, 2 * SL);
            wmma::load_matrix_sync(fb, Vs + k * 16 * kLd + td * 16, kLd);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        wmma::store_matrix_sync(
            out + ((int64_t)b * T + t0 + ti * 16) * C + h * kHd + td * 16, acc, C,
            wmma::mem_row_major);
    }
#endif
}

static strides
strides_of(const ggml_tensor* t) {
    return {
        (int64_t)(t->nb[1] / sizeof(float)), (int64_t)(t->nb[2] / sizeof(float)),
        (int64_t)(t->nb[3] / sizeof(float))};
}

static void
run(const ggml_cuda_custom_op_ctx* ctx, ggml_tensor* dst) {
    const ggml_tensor* q = dst->src[0];
    const ggml_tensor* k = dst->src[1];
    const ggml_tensor* v = dst->src[2];
    ggml_tensor* arena = dst->src[7];
    const ggml_tensor* slot_ids = dst->src[8];
    const ggml_tensor* done = dst->src[9];
    const int H = (int)q->ne[1], T = (int)q->ne[2], B = (int)q->ne[3];
    const int ring = (int)arena->ne[1];
    WindowAttnParams prm;
    std::memcpy(&prm, ggml_custom_op_ext_params(dst), sizeof(prm));
    const int ctx_len = prm.ctx_len;
    const float scale = prm.scale;
    const float rope_base = prm.rope_base;
    const float theta_scale = rope_base > 0.0f ? powf(rope_base, -2.0f / kHd) : 0.0f;
    const int64_t slot_stride = 2 * (int64_t)H * ring * kHd;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);

    const int64_t pairs = (int64_t)B * T * H * (kHd / 2);
    const int blocks = (int)std::min<int64_t>((pairs + 255) / 256, 65535);
    kv_write<<<blocks, 256, 0, stream>>>(
        (const float*)k->data, (const float*)v->data, strides_of(k), strides_of(v), H, T, B,
        (const int32_t*)slot_ids->data, (const int32_t*)done->data, (half*)arena->data, slot_stride,
        ring, theta_scale);

    const int kp = keys_per_tile(ctx_len, T);
    const size_t smem = smem_bytes(kp);
    // Opt in once per device to the most supports_op allows: every caller sets the same value, so
    // concurrent first calls cannot leave the limit below a launch's request.
    set_smem_limit(attn, ctx->device);
    attn<<<dim3((T + kQT - 1) / kQT, H, B), 256, smem, stream>>>(
        (const float*)q->data, strides_of(q), (const half*)arena->data, slot_stride,
        (const int32_t*)slot_ids->data, (const int32_t*)done->data, T, H, ring, ctx_len, kp, scale,
        theta_scale, (float*)dst->data);
    NEMO_CUDA_CHECK(cudaGetLastError());
}

}  // namespace window_attn_impl

bool
fused_attn_window_supports(const ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    if (!NEMO_CUDA_CC_IS_NVIDIA(cc) || highest_compiled_arch < 700) {
        return false;
    }
    const ggml_tensor* q = op->src[0];
    // q/k/v rows are read as float2, the arena as 16-byte vectors
    if (!fused_attn_aligned(op->src[0], 8) || !fused_attn_aligned(op->src[1], 8) ||
        !fused_attn_aligned(op->src[2], 8) || !fused_attn_aligned(op->src[7], 16)) {
        return false;
    }
    WindowAttnParams prm;
    std::memcpy(&prm, ggml_custom_op_ext_params(op), sizeof(prm));
    const int ctx_len = prm.ctx_len;
    const int kp = window_attn_impl::keys_per_tile(ctx_len, (int)q->ne[2]);
    // the attention launch puts the heads in grid.y and the streams in grid.z
    return q->ne[0] == window_attn_impl::kHd && q->ne[1] <= 65535 && q->ne[3] <= 65535 &&
           kp <= 32 * window_attn_impl::kMaxPer &&
           window_attn_impl::smem_bytes(kp) <= (size_t)device_smem_optin(device);
}

// Causal attention over persistent per-sequence F16 K/V caches (ggml_fused_attn_slot).
//
// Row r has slot s = slot_ids[r] and position p = pos[r]. Three kernels:
//   kv_write: rotates k (when inv_freq is given) and stores k/v at row p of slot s, for every row
//             first, so a prefill row sees the rows of its own sequence written by this call;
//   attn:     one block per (key split, head, row) over keys [j0, j1) of [0, p], with the split
//             fixed by p alone (kSplit equal chunks), writing an unnormalized softmax partial
//             (values, max, sum);
//   merge:    combines a row's kSplit partials per head.
// When the device has no memory for the partials, attn_direct replaces attn and merge: one block
// per (head, row) over all keys in tiles of kMaxChunk, with a running softmax. Its result is close
// to the split path's but not bit-identical (another summation order).
// A row reads only its own slot, so its result does not depend on the other rows. The arithmetic
// (RoPE, scores, softmax and the partial merge) follows the attention of Phonon's CUDA flow step.
namespace slot_attn_impl {

constexpr int kThreads = 256, kWarps = kThreads / 32, kSplit = 4, kMaxChunk = 2048, kMaxHd = 64;

struct args {
    const float* q;
    int64_t qs1, qs2;  // elements: head, row
    const float* k;
    int64_t ks1, ks2;
    const float* v;
    int64_t vs1, vs2;
    half* kc;
    half* vc;
    int64_t slot_stride;  // elements per slot
    int cap, hd, H, R;
    const int32_t* slots;
    const int32_t* pos;
    const float* inv_freq;  // may be null
    float scale;
    float* part;  // [R][H][kSplit][hd + 2]
    float* out;   // [R][H * hd]
};

static __global__ void
kv_write(args a) {
    const int r = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, hd = a.hd;
    const int p = a.pos[r];
    const size_t base =
        (size_t)a.slots[r] * a.slot_stride + (size_t)h * a.cap * hd + (size_t)p * hd;
    const float* kh = a.k + r * a.ks2 + h * a.ks1;
    const float* vh = a.v + r * a.vs2 + h * a.vs1;
    if (tid < hd / 2) {
        const float k0 = kh[2 * tid], k1 = kh[2 * tid + 1];
        if (a.inv_freq) {
            float sn, cs;
            sincosf((float)p * a.inv_freq[tid], &sn, &cs);
            a.kc[base + 2 * tid] = __float2half(k0 * cs - k1 * sn);
            a.kc[base + 2 * tid + 1] = __float2half(k0 * sn + k1 * cs);
        } else {
            a.kc[base + 2 * tid] = __float2half(k0);
            a.kc[base + 2 * tid + 1] = __float2half(k1);
        }
    }
    for (int d = tid; d < hd; d += kThreads) {
        a.vc[base + d] = __float2half(vh[d]);
    }
}

static __device__ float
block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) {
        red[warp] = v;
    }
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < kWarps; ++i) {
        s += red[i];
    }
    return s;
}

static __global__ void
__launch_bounds__(kThreads) attn(args a) {
    __shared__ __align__(16) float scores[kMaxChunk];
    __shared__ float q[kMaxHd];
    __shared__ float partial[2 * kThreads];
    __shared__ float red[2 * kWarps];
    const int sp = blockIdx.x, h = blockIdx.y, r = blockIdx.z;
    const int tid = threadIdx.x, hd = a.hd;
    const int pos = a.pos[r];
    const int chunk = (pos + kSplit) / kSplit;
    const int j0 = sp * chunk, j1 = min(pos + 1, j0 + chunk);
    float* res = a.part + (((size_t)r * a.H + h) * kSplit + sp) * (hd + 2);
    if (j0 >= j1) {
        for (int d = tid; d < hd + 2; d += kThreads) {
            res[d] = d == hd ? -INFINITY : 0.0f;
        }
        return;
    }
    const float* qh = a.q + r * a.qs2 + h * a.qs1;
    const size_t base = (size_t)a.slots[r] * a.slot_stride + (size_t)h * a.cap * hd;
    const half* kcache = a.kc + base;
    const half* vcache = a.vc + base;
    if (tid < hd / 2) {
        const float q0 = qh[2 * tid], q1 = qh[2 * tid + 1];
        if (a.inv_freq) {
            float sn, cs;
            sincosf((float)pos * a.inv_freq[tid], &sn, &cs);
            q[2 * tid] = q0 * cs - q1 * sn;
            q[2 * tid + 1] = q0 * sn + q1 * cs;
        } else {
            q[2 * tid] = q0;
            q[2 * tid + 1] = q1;
        }
    }
    __syncthreads();
    // Scores: one thread per key, each reading its whole (contiguous) key row.
    float mx = -INFINITY;
    for (int j = j0 + tid; j < j1; j += kThreads) {
        const uint4* kr = (const uint4*)(kcache + (size_t)j * hd);
        float s = 0.0f;
        for (int c = 0; c < hd / 8; ++c) {
            const uint4 raw = kr[c];
            const half2* hv = (const half2*)&raw;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(hv[e]);
                s += f.x * q[c * 8 + 2 * e] + f.y * q[c * 8 + 2 * e + 1];
            }
        }
        s *= a.scale;
        scores[j - j0] = s;
        mx = fmaxf(mx, s);
    }
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    const int lane = tid % 32, warp = tid / 32;
    __syncthreads();
    if (lane == 0) {
        red[warp] = mx;
    }
    __syncthreads();
    mx = -INFINITY;
    for (int i = 0; i < kWarps; ++i) {
        mx = fmaxf(mx, red[i]);
    }
    __syncthreads();
    float sum = 0.0f;
    for (int j = tid; j < j1 - j0; j += kThreads) {
        const float e = __expf(scores[j] - mx);
        scores[j] = e;
        sum += e;
    }
    const float denom = block_sum(sum, red);
    __syncthreads();
    // Weighted values: lane = dim pair (coalesced half2 row reads), warp = key group.
    float2 acc = make_float2(0.0f, 0.0f);
    if (lane < hd / 2) {
        for (int j = j0 + warp; j < j1; j += kWarps) {
            const float p = scores[j - j0];
            const float2 vv = __half22float2(((const half2*)(vcache + (size_t)j * hd))[lane]);
            acc.x += p * vv.x;
            acc.y += p * vv.y;
        }
    }
    partial[2 * (warp * 32 + lane)] = acc.x;
    partial[2 * (warp * 32 + lane) + 1] = acc.y;
    __syncthreads();
    if (tid < hd) {
        const int pr = tid / 2, e = tid % 2;
        float s = 0.0f;
        for (int w = 0; w < kWarps; ++w) {
            s += partial[2 * (w * 32 + pr) + e];
        }
        res[tid] = s;
    }
    if (tid == 0) {
        res[hd] = mx;
        res[hd + 1] = denom;
    }
}

// attn and merge in one pass without partials (the device is out of memory for them): one block
// per (head, row) over keys [0, p] in tiles of kMaxChunk, rescaling the running sums at each tile.
static __global__ void
__launch_bounds__(kThreads) attn_direct(args a) {
    __shared__ __align__(16) float scores[kMaxChunk];
    __shared__ float q[kMaxHd];
    __shared__ float partial[2 * kThreads];
    __shared__ float red[2 * kWarps];
    const int h = blockIdx.x, r = blockIdx.y;
    const int tid = threadIdx.x, hd = a.hd, lane = tid % 32, warp = tid / 32;
    const int pos = a.pos[r];
    const float* qh = a.q + r * a.qs2 + h * a.qs1;
    const size_t base = (size_t)a.slots[r] * a.slot_stride + (size_t)h * a.cap * hd;
    const half* kcache = a.kc + base;
    const half* vcache = a.vc + base;
    if (tid < hd / 2) {
        const float q0 = qh[2 * tid], q1 = qh[2 * tid + 1];
        if (a.inv_freq) {
            float sn, cs;
            sincosf((float)pos * a.inv_freq[tid], &sn, &cs);
            q[2 * tid] = q0 * cs - q1 * sn;
            q[2 * tid + 1] = q0 * sn + q1 * cs;
        } else {
            q[2 * tid] = q0;
            q[2 * tid + 1] = q1;
        }
    }
    __syncthreads();
    float run_max = -INFINITY, run_sum = 0.0f;
    float2 acc = make_float2(0.0f, 0.0f);
    for (int j0 = 0; j0 <= pos; j0 += kMaxChunk) {
        const int j1 = min(pos + 1, j0 + kMaxChunk);
        float mx = -INFINITY;
        for (int j = j0 + tid; j < j1; j += kThreads) {
            const uint4* kr = (const uint4*)(kcache + (size_t)j * hd);
            float sc = 0.0f;
            for (int c = 0; c < hd / 8; ++c) {
                const uint4 raw = kr[c];
                const half2* hv = (const half2*)&raw;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = __half22float2(hv[e]);
                    sc += f.x * q[c * 8 + 2 * e] + f.y * q[c * 8 + 2 * e + 1];
                }
            }
            sc *= a.scale;
            scores[j - j0] = sc;
            mx = fmaxf(mx, sc);
        }
        for (int o = 16; o > 0; o >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        }
        __syncthreads();
        if (lane == 0) {
            red[warp] = mx;
        }
        __syncthreads();
        mx = run_max;
        for (int i = 0; i < kWarps; ++i) {
            mx = fmaxf(mx, red[i]);
        }
        const float rescale = __expf(run_max - mx);  // 0 on the first tile
        __syncthreads();
        float sum = 0.0f;
        for (int j = tid; j < j1 - j0; j += kThreads) {
            const float e = __expf(scores[j] - mx);
            scores[j] = e;
            sum += e;
        }
        run_sum = run_sum * rescale + block_sum(sum, red);
        run_max = mx;
        __syncthreads();
        acc.x *= rescale;
        acc.y *= rescale;
        if (lane < hd / 2) {
            for (int j = j0 + warp; j < j1; j += kWarps) {
                const float p = scores[j - j0];
                const float2 vv = __half22float2(((const half2*)(vcache + (size_t)j * hd))[lane]);
                acc.x += p * vv.x;
                acc.y += p * vv.y;
            }
        }
        __syncthreads();  // the next tile overwrites scores
    }
    partial[2 * (warp * 32 + lane)] = acc.x;
    partial[2 * (warp * 32 + lane) + 1] = acc.y;
    __syncthreads();
    if (tid < hd) {
        const int pr = tid / 2, e = tid % 2;
        float v = 0.0f;
        for (int w = 0; w < kWarps; ++w) {
            v += partial[2 * (w * 32 + pr) + e];
        }
        a.out[(size_t)r * a.H * hd + (size_t)h * hd + tid] = v / run_sum;
    }
}

// Merges a row's per-split partials: stride hd + 2 = [acc..., max, sum].
static __global__ void
merge(args a) {
    const int r = blockIdx.x, hd = a.hd, n = a.H * hd, stride = hd + 2;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int hh = i / hd, d = i % hd;
        const float* p = a.part + ((size_t)r * a.H + hh) * kSplit * stride;
        float m = -INFINITY;
        for (int sp = 0; sp < kSplit; ++sp) {
            m = fmaxf(m, p[sp * stride + hd]);
        }
        float num = 0.0f, den = 0.0f;
        for (int sp = 0; sp < kSplit; ++sp) {
            const float* q = p + sp * stride;
            const float e = q[hd + 1] > 0.0f ? __expf(q[hd] - m) : 0.0f;
            num += e * q[d];
            den += e * q[hd + 1];
        }
        a.out[(size_t)r * n + i] = num / den;
    }
}

static void
run(const ggml_cuda_custom_op_ctx* ctx, ggml_tensor* dst) {
    const ggml_tensor* q = dst->src[0];
    const ggml_tensor* k = dst->src[1];
    const ggml_tensor* v = dst->src[2];
    ggml_tensor* vc = dst->src[3];
    const ggml_tensor* inv_freq = dst->src[4];
    ggml_tensor* kc = dst->src[7];
    args a{};
    a.hd = (int)q->ne[0];
    a.H = (int)q->ne[1];
    a.R = (int)q->ne[2];
    if (a.R == 0) {
        return;
    }
    a.q = (const float*)q->data;
    a.qs1 = q->nb[1] / sizeof(float);
    a.qs2 = q->nb[2] / sizeof(float);
    a.k = (const float*)k->data;
    a.ks1 = k->nb[1] / sizeof(float);
    a.ks2 = k->nb[2] / sizeof(float);
    a.v = (const float*)v->data;
    a.vs1 = v->nb[1] / sizeof(float);
    a.vs2 = v->nb[2] / sizeof(float);
    a.kc = (half*)kc->data;
    a.vc = (half*)vc->data;
    a.cap = (int)kc->ne[1];
    a.slot_stride = kc->nb[3] / sizeof(half);
    a.slots = (const int32_t*)dst->src[8]->data;
    a.pos = (const int32_t*)dst->src[9]->data;
    a.inv_freq = inv_freq ? (const float*)inv_freq->data : nullptr;
    SlotAttnParams prm;
    std::memcpy(&prm, ggml_custom_op_ext_params(dst), sizeof(prm));
    a.scale = prm.scale;
    a.out = (float*)dst->data;
    // Out of memory for the partials: the single-pass form, rather than ending the process.
    PoolAlloc<float> part(ctx);
    a.part = part.try_alloc((size_t)a.R * a.H * kSplit * (a.hd + 2));
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    kv_write<<<dim3(a.R, a.H), 64, 0, stream>>>(a);
    if (a.part) {
        attn<<<dim3(kSplit, a.H, a.R), kThreads, 0, stream>>>(a);
        merge<<<a.R, 256, 0, stream>>>(a);
    } else {
        attn_direct<<<dim3(a.H, a.R), kThreads, 0, stream>>>(a);
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

}  // namespace slot_attn_impl

bool
fused_attn_slot_supports(const ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    GGML_UNUSED(device);
    GGML_UNUSED(cc);
    GGML_UNUSED(highest_compiled_arch);
    const ggml_tensor* q = op->src[0];
    const ggml_tensor* kc = op->src[7];
    // attn reads key rows as 16-byte vectors and value rows as half2 (the caches are contiguous
    // with d_k % 8 == 0, so only their base needs checking)
    if (!fused_attn_aligned(kc, 16) || !fused_attn_aligned(op->src[3], 16)) {
        return false;
    }
    // kv_write and attn put the heads in grid.y, attn the rows in grid.z
    return q->ne[0] <= slot_attn_impl::kMaxHd && q->ne[0] % 8 == 0 && q->ne[1] <= 65535 &&
           q->ne[2] <= 65535 &&
           kc->ne[1] <=
               (int64_t)slot_attn_impl::kSplit * slot_attn_impl::kMaxChunk - slot_attn_impl::kSplit;
}

void
fused_attn_window_compute(const ggml_cuda_custom_op_ctx* ctx, ggml_tensor* dst) {
    window_attn_impl::run(ctx, dst);
}

void
fused_attn_slot_compute(const ggml_cuda_custom_op_ctx* ctx, ggml_tensor* dst) {
    slot_attn_impl::run(ctx, dst);
}

}  // namespace nemo_speech::kernels
