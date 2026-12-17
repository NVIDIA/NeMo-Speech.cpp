// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Chunked SSD for the packed Mamba-2 scan (ssm_scan_packed.cu): the segments that the scan's chunk
// rows list are computed here, chunk by chunk, and the scan kernel skips them.

#include <cublas_v2.h>

#include <algorithm>

#include "cuda_common.cuh"
#include "ssm_scan_packed.cuh"

namespace nemo_speech::kernels {

// Shapes: d_state N, head_dim P, n_head H, n_group G, HG = H/G heads per group, Q = chunk length.
// Per (chunk c, group g) buffers keep the HG heads of the group side by side (row width HG*P),
// so every GEMM below has uniform strides over the batch index b = c*G + g.
//   Xd [b][Q][HG*P]  x*dt, zero after the chunk end
//   Xw [b][Q][HG*P]  Xd * exp(cs_last - cs_t)
//   Bc, Cc [b][Q][N]
//   CB [b][Q][Q]     Cc * Bc^T
//   M  [c][h][Q][Q]  CB * exp(cs_i - cs_j), causal
//   S  [b][N][HG*P]  chunk state, Sp: state before the chunk
//   Yi, Ys [b][Q][HG*P]  intra-chunk and state contributions

static constexpr int Q = GGML_NEMO_SSM_SSD_CHUNK;

static __device__ __forceinline__ float
softplus_dt(float v) {
    return v <= 20.0f ? log1pf(expf(v)) : v;
}

// One block per (chunk, head). Writes dt_sp and the inclusive cumsum of dt_sp*A.
static __global__ void
ssd_cumsum_kernel(
    const int32_t* chunks, const float* dt, const float* A, int64_t dt_stride_tok, int64_t A_stride,
    int H, float* cs, float* dts) {
    const int c = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const int start = chunks[4 * c + 1], len = chunks[4 * c + 2];
    const float a = A[h * A_stride];
    const float d = t < len ? softplus_dt(dt[(start + t) * dt_stride_tok + h]) : 0.0f;
    __shared__ float buf[Q];
    buf[t] = d * a;
    __syncthreads();
    for (int off = 1; off < Q; off <<= 1) {
        const float v = t >= off ? buf[t - off] : 0.0f;
        __syncthreads();
        buf[t] += v;
        __syncthreads();
    }
    cs[((int64_t)c * H + h) * Q + t] = buf[t];
    dts[((int64_t)c * H + h) * Q + t] = d;
}

// Packs x*dt (plain and decay-weighted), B and C of every chunk, zero-padded to Q rows.
template <typename TP>
static __global__ void
ssd_pack_kernel(
    const int32_t* chunks, const float* x, const float* B, const float* C, int64_t x_stride_tok,
    int64_t B_stride_tok, int64_t C_stride_tok, const float* cs, const float* dts, int H, int G,
    int P, int N, TP* Xd, TP* Xw, TP* Bc, TP* Cc) {
    const int c = blockIdx.x, g = blockIdx.y, t = blockIdx.z;
    const int HG = H / G, W = HG * P;
    const int start = chunks[4 * c + 1], len = chunks[4 * c + 2];
    const bool valid = t < len;
    const int64_t b = (int64_t)c * G + g;
    for (int i = threadIdx.x; i < W; i += blockDim.x) {
        const int hg = i / P, p = i % P, h = g * HG + hg;
        const int64_t ch = ((int64_t)c * H + h) * Q;
        const float xd = valid ? x[(start + t) * x_stride_tok + h * P + p] * dts[ch + t] : 0.0f;
        Xd[(b * Q + t) * W + i] = cuda_cast<TP>(xd);
        Xw[(b * Q + t) * W + i] = cuda_cast<TP>(xd * expf(cs[ch + Q - 1] - cs[ch + t]));
    }
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        Bc[(b * Q + t) * N + n] =
            cuda_cast<TP>(valid ? B[(start + t) * B_stride_tok + g * N + n] : 0.0f);
        Cc[(b * Q + t) * N + n] =
            cuda_cast<TP>(valid ? C[(start + t) * C_stride_tok + g * N + n] : 0.0f);
    }
}

// Yi[b][t][hg*P+p] = sum_{s<=t} CB[b][t][s] * exp(cs_t - cs_s) * Xd[b][s][hg*P+p], one block per
// (chunk, head), four rows at a time: the decay-masked rows are formed in shared memory instead of
// a [c][h][Q][Q] buffer.
template <typename TP>
static __global__ void
ssd_intra_kernel(
    const float* __restrict__ CB, const TP* __restrict__ Xd, const float* __restrict__ cs, int H,
    int G, int P, float* __restrict__ Yi) {
    const int c = blockIdx.x, h = blockIdx.y;
    const int HG = H / G, g = h / HG, hg = h % HG, W = HG * P;
    const int64_t b = (int64_t)c * G + g;
    __shared__ float s_x[Q * 64];
    __shared__ float s_cs[Q];
    __shared__ float s_w[4][Q];
    const float* cs_h = cs + ((int64_t)c * H + h) * Q;
    for (int i = threadIdx.x; i < Q; i += blockDim.x) s_cs[i] = cs_h[i];
    for (int i = threadIdx.x; i < Q * P; i += blockDim.x) {
        const int t = i / P, p = i % P;
        s_x[i] = cuda_cast<float>(Xd[(b * Q + t) * W + hg * P + p]);
    }
    __syncthreads();
    const int p = threadIdx.x % 64, r = threadIdx.x / 64;
    for (int t0 = 0; t0 < Q; t0 += 4) {
        for (int i = threadIdx.x; i < 4 * Q; i += blockDim.x) {
            const int rr = i / Q, s2 = i % Q, t = t0 + rr;
            s_w[rr][s2] = s2 <= t ? CB[(b * Q + t) * Q + s2] * expf(s_cs[t] - s_cs[s2]) : 0.0f;
        }
        __syncthreads();
        const int t = t0 + r;
        float acc = 0.0f;
        for (int s2 = 0; s2 <= t; ++s2) acc += s_w[r][s2] * s_x[s2 * P + p];
        Yi[(b * Q + t) * W + hg * P + p] = acc;
        __syncthreads();
    }
}

// Walks the chunks of each segment in order. One block per (first chunk of a segment, head).
// Reads the initial state through ids, stores the state before every chunk, writes the final state.
template <typename TI, typename TO, typename TS>
static __global__ void
ssd_state_pass_kernel(
    const int32_t* chunks, int n_chunks, const TI* s0, const int32_t* ids, int64_t s0_row,
    int64_t s0_head, const float* S, const float* cs, int H, int G, int P, int N, TS* Sp, TO* s_out,
    int K, int64_t snap_stride, int64_t out_row) {
    const int c0 = blockIdx.x, h = blockIdx.y;
    if (chunks[4 * c0 + 3] != 0)
        return;
    const int seg = chunks[4 * c0];
    const int HG = H / G, g = h / HG, hg = h % HG, W = HG * P;
    const TI* src = s0 + (int64_t)(ids ? ids[seg] : seg) * s0_row + h * s0_head;
    TO* dst = s_out + (int64_t)seg * out_row + (int64_t)h * P * N;
    for (int e = threadIdx.x; e < P * N; e += blockDim.x) {
        const int n = e / P, p = e % P;
        float s = cuda_cast<float>(src[p * N + n]);
        for (int c = c0; c < n_chunks && chunks[4 * c] == seg; ++c) {
            const int64_t at = (((int64_t)c * G + g) * N + n) * W + hg * P + p;
            Sp[at] = cuda_cast<TS>(s);
            s = s * expf(cs[((int64_t)c * H + h) * Q + Q - 1]) + S[at];
        }
        // slot 0 is the final state; a prompt segment is never rolled back, so the snapshot slots
        // get it too
        for (int k = 0; k < K; ++k) dst[k * snap_stride + p * N + n] = cuda_cast<TO>(s);
    }
}

// y[token][h][p] = Yi + exp(cs_t) * Ys for the valid rows of every chunk.
static __global__ void
ssd_unpack_kernel(
    const int32_t* chunks, const float* Yi, const float* Ys, const float* cs, int H, int G, int P,
    float* y) {
    const int c = blockIdx.x, g = blockIdx.y, t = blockIdx.z;
    const int HG = H / G, W = HG * P;
    const int start = chunks[4 * c + 1], len = chunks[4 * c + 2];
    if (t >= len)
        return;
    const int64_t row = ((int64_t)c * G + g) * Q + t;
    for (int i = threadIdx.x; i < W; i += blockDim.x) {
        const int h = g * HG + i / P;
        const float decay = expf(cs[((int64_t)c * H + h) * Q + t]);
        y[(int64_t)(start + t) * H * P + h * P + i % P] = Yi[row * W + i] + decay * Ys[row * W + i];
    }
}

// ---- Sequential-segment SSD (default fused path): one CTA per (segment, head) walks the segment
// in 64-token steps. The running state (N x P, F32) stays in registers across steps: no chunk-state
// buffers, no separate state pass. Per step: y = exp(cs_t) C_t.S + sum_{s<=t} (C_t.B_s) exp(cs_t -
// cs_s) dt_s x_s,  S <- exp(cs_last) S + sum_s exp(cs_last - cs_s) dt_s B_s x_s^T. 4 warps; warp w
// owns output rows [16w, 16w+16) of the step and state rows n in [32w, 32w+32). BF16 mma.sync, F32
// accumulation.
namespace ssdq {
constexpr int N = 128, P = 64, QS = 64, NT = 128;
constexpr int B_LD = N + 8, X_LD = P + 8, S_LD = P + 8;  // padded rows: conflict-free ldmatrix
constexpr size_t SB_BYTES = (size_t)QS * B_LD * 2, SX_BYTES = (size_t)QS * X_LD * 2,
                 SS_BYTES = (size_t)N * S_LD * 2;
constexpr size_t SMEM =
    SB_BYTES + SX_BYTES + SS_BYTES;  // also holds the F32 state staging (P*N*4 bytes)
static_assert(SMEM >= (size_t)P * N * 4, "state staging must fit");

static __device__ __forceinline__ uint32_t
pack(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *(uint32_t*)&v;
}
static __device__ __forceinline__ uint32_t
scale2(uint32_t u, float a, float b) {
    const float2 f = __bfloat1622float2(*(__nv_bfloat162*)&u);
    return pack(f.x * a, f.y * b);
}
// The kernel needs Ampere tensor cores (BF16 mma.sync); serving runs it on SM80 and newer only.
static __device__ __forceinline__ void
ldsm4(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= NEMO_CUDA_CC_AMPERE
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#else
    (void)r;
    (void)p;
    NEMO_NO_DEVICE_CODE;
#endif
}
static __device__ __forceinline__ void
ldsm4t(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= NEMO_CUDA_CC_AMPERE
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#else
    (void)r;
    (void)p;
    NEMO_NO_DEVICE_CODE;
#endif
}
static __device__ __forceinline__ void
mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= NEMO_CUDA_CC_AMPERE
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
    NEMO_NO_DEVICE_CODE;
#endif
}
}  // namespace ssdq

// x/B/C and y F32 (operands staged as BF16).
template <typename TI, typename TO>
static __global__ void
__launch_bounds__(ssdq::NT, 3) ssd_seq_kernel(
    const int32_t* __restrict__ chunks, int n_chunks, const float* __restrict__ x, int64_t x_st,
    const float* __restrict__ dt, int64_t dt_st, const float* __restrict__ A, int64_t A_st,
    const float* __restrict__ B, int64_t B_st, const float* __restrict__ C, int64_t C_st,
    const TI* s0, const int32_t* __restrict__ ids, const int32_t* __restrict__ wids, int64_t s0_row,
    int64_t s0_head, float* __restrict__ y, TO* s_out, int K, int64_t snap, int64_t out_row, int H,
    int G) {
    using namespace ssdq;
    const int h = blockIdx.x, c0 = blockIdx.y;
    if (chunks[4 * c0 + 3] != 0)
        return;
    const int seg = chunks[4 * c0], start = chunks[4 * c0 + 1];
    int L = 0;
    for (int c = c0; c < n_chunks && chunks[4 * c] == seg; ++c) L += chunks[4 * c + 2];
    const int g = h / (H / G);
    const int tid = threadIdx.x, w = tid / 32, lane = tid % 32, gr = lane / 4, qc = lane % 4;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* sB = (__nv_bfloat16*)smem_raw;               // [QS][B_LD]  B rows of the step
    __nv_bfloat16* sX = (__nv_bfloat16*)(smem_raw + SB_BYTES);  // [QS][X_LD]  x rows
    __nv_bfloat16* sS =
        (__nv_bfloat16*)(smem_raw + SB_BYTES + SX_BYTES);  // [N][S_LD]   state (BF16 copy)
    float* stage = (float*)smem_raw;                       // [P][N] state staging (in/out)
    __shared__ float sCs[QS], sDt[QS];

    // initial state -> registers (state rows n = 32w + 16mt + gr (+8), cols p = 8j + 2qc (+1))
    float sacc[2][8][4];
    int nz = 0;
    {
        const TI* src = s0 + (int64_t)(ids ? ids[seg] : seg) * s0_row + (int64_t)h * s0_head;
        for (int i = tid; i < P * N; i += NT) {
            const float v = cuda_cast<float>(src[i]);
            stage[i] = v;
            nz |= v != 0.0f;
        }
        nz = __syncthreads_or(nz);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int n = 32 * w + 16 * mt + gr + 8 * (e >> 1),
                              p = 8 * j + 2 * qc + (e & 1);
                    sacc[mt][j][e] = nz ? stage[p * N + n] : 0.0f;
                }
        __syncthreads();
    }
    const float a_h = A[(int64_t)h * A_st];
    const int64_t yrow = (int64_t)H * P;

    for (int t0 = 0; t0 < L; t0 += QS) {
        const int l = min(QS, L - t0);
        const int tok0 = start + t0;
        if (w == 0) {
            float v[2], d[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int t = 2 * lane + u;
                d[u] = t < l ? softplus_dt(dt[(int64_t)(tok0 + t) * dt_st + h]) : 0.0f;
                v[u] = d[u] * a_h;
            }
            float s = v[0] + v[1];
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float o = __shfl_up_sync(0xffffffff, s, off);
                if (lane >= off)
                    s += o;
            }
            sCs[2 * lane] = s - v[1];
            sCs[2 * lane + 1] = s;
            sDt[2 * lane] = d[0];
            sDt[2 * lane + 1] = d[1];
        }
        for (int i = tid; i < QS * (N / 4); i += NT) {
            const int t = i / (N / 4), q = i % (N / 4);
            uint2 o = make_uint2(0u, 0u);
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < l)
                v = *(const float4*)(B + (int64_t)(tok0 + t) * B_st + g * N + 4 * q);
            o.x = pack(v.x, v.y);
            o.y = pack(v.z, v.w);
            *(uint2*)(sB + t * B_LD + 4 * q) = o;
        }
        for (int i = tid; i < QS * (P / 4); i += NT) {
            const int t = i / (P / 4), q = i % (P / 4);
            uint2 o = make_uint2(0u, 0u);
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < l)
                v = *(const float4*)(x + (int64_t)(tok0 + t) * x_st + h * P + 4 * q);
            o.x = pack(v.x, v.y);
            o.y = pack(v.z, v.w);
            *(uint2*)(sX + t * X_LD + 4 * q) = o;
        }
        if (nz) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int n = 32 * w + 16 * mt + gr, p = 8 * j + 2 * qc;
                    *(uint32_t*)(sS + n * S_LD + p) = pack(sacc[mt][j][0], sacc[mt][j][1]);
                    *(uint32_t*)(sS + (n + 8) * S_LD + p) = pack(sacc[mt][j][2], sacc[mt][j][3]);
                }
        }
        __syncthreads();

        // ---- outputs for rows [16w, 16w+16) of the step
        if (16 * w < l) {
            uint32_t ca[8][4];
            {
                const int r0 = 16 * w + gr, r1 = r0 + 8;
                const float* c0p = C + (int64_t)(tok0 + r0) * C_st + g * N + 2 * qc;
                const float* c1p = C + (int64_t)(tok0 + r1) * C_st + g * N + 2 * qc;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const float2 z = make_float2(0.0f, 0.0f);
                    const float2 a0 = r0 < l ? *(const float2*)(c0p + 16 * kk) : z;
                    const float2 a1 = r1 < l ? *(const float2*)(c1p + 16 * kk) : z;
                    const float2 a2 = r0 < l ? *(const float2*)(c0p + 16 * kk + 8) : z;
                    const float2 a3 = r1 < l ? *(const float2*)(c1p + 16 * kk + 8) : z;
                    ca[kk][0] = pack(a0.x, a0.y);
                    ca[kk][1] = pack(a1.x, a1.y);
                    ca[kk][2] = pack(a2.x, a2.y);
                    ca[kk][3] = pack(a3.x, a3.y);
                }
            }
            float yacc[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) yacc[j][0] = yacc[j][1] = yacc[j][2] = yacc[j][3] = 0.0f;
            const int tr0 = 16 * w + gr, tr1 = tr0 + 8;
            const float cs0 = sCs[tr0], cs1 = sCs[tr1];
            if (nz) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        uint32_t b[4];
                        ldsm4t(
                            b, sS + (16 * kk + (lane & 7) + ((lane >> 3) & 1) * 8) * S_LD +
                                   16 * jj + (lane >> 4) * 8);
                        mma(yacc[2 * jj], ca[kk], b[0], b[1]);
                        mma(yacc[2 * jj + 1], ca[kk], b[2], b[3]);
                    }
                }
                const float e0 = __expf(cs0), e1 = __expf(cs1);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    yacc[j][0] *= e0;
                    yacc[j][1] *= e0;
                    yacc[j][2] *= e1;
                    yacc[j][3] *= e1;
                }
            }
            for (int js = 0; js <= w; ++js) {
                float cb[2][4] = {};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    uint32_t b[4];
                    ldsm4(
                        b, sB + (16 * js + (lane & 7) + ((lane >> 4) << 3)) * B_LD + 16 * kk +
                               ((lane >> 3) & 1) * 8);
                    mma(cb[0], ca[kk], b[0], b[1]);
                    mma(cb[1], ca[kk], b[2], b[3]);
                }
                uint32_t pa[4];
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int s = 16 * js + 8 * hh + 2 * qc;
                    const float cA = sCs[s], cB = sCs[s + 1], dA = sDt[s], dB = sDt[s + 1];
                    const float v00 = s <= tr0 ? cb[hh][0] * __expf(cs0 - cA) * dA : 0.0f;
                    const float v01 = s + 1 <= tr0 ? cb[hh][1] * __expf(cs0 - cB) * dB : 0.0f;
                    const float v10 = s <= tr1 ? cb[hh][2] * __expf(cs1 - cA) * dA : 0.0f;
                    const float v11 = s + 1 <= tr1 ? cb[hh][3] * __expf(cs1 - cB) * dB : 0.0f;
                    pa[2 * hh] = pack(v00, v01);
                    pa[2 * hh + 1] = pack(v10, v11);
                }
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    uint32_t b[4];
                    ldsm4t(
                        b, sX + (16 * js + (lane & 7) + ((lane >> 3) & 1) * 8) * X_LD + 16 * jj +
                               (lane >> 4) * 8);
                    mma(yacc[2 * jj], pa, b[0], b[1]);
                    mma(yacc[2 * jj + 1], pa, b[2], b[3]);
                }
            }
            float* y0 = y + (int64_t)(tok0 + tr0) * yrow + h * P + 2 * qc;
            float* y1 = y + (int64_t)(tok0 + tr1) * yrow + h * P + 2 * qc;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (tr0 < l)
                    *(float2*)(y0 + 8 * j) = make_float2(yacc[j][0], yacc[j][1]);
                if (tr1 < l)
                    *(float2*)(y1 + 8 * j) = make_float2(yacc[j][2], yacc[j][3]);
            }
        }

        // ---- state update for rows n in [32w, 32w+32)
        {
            const float cl = sCs[QS - 1];
            if (nz) {
                const float e = __expf(cl);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
#pragma unroll
                        for (int q = 0; q < 4; ++q) sacc[mt][j][q] *= e;
            }
            const int ks_n = (l + 15) / 16;
            for (int ks = 0; ks < ks_n; ++ks) {
                const int s = 16 * ks + 2 * qc;
                const float w0 = __expf(cl - sCs[s]) * sDt[s],
                            w1 = __expf(cl - sCs[s + 1]) * sDt[s + 1];
                const float w8 = __expf(cl - sCs[s + 8]) * sDt[s + 8],
                            w9 = __expf(cl - sCs[s + 9]) * sDt[s + 9];
                uint32_t bx[4][4];
#pragma unroll
                for (int jj = 0; jj < 4; ++jj)
                    ldsm4t(
                        bx[jj], sX + (16 * ks + (lane & 7) + ((lane >> 3) & 1) * 8) * X_LD +
                                    16 * jj + (lane >> 4) * 8);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    uint32_t a[4];
                    ldsm4t(
                        a, sB + (16 * ks + (lane & 7) + (lane >> 4) * 8) * B_LD + 32 * w + 16 * mt +
                               ((lane >> 3) & 1) * 8);
                    a[0] = scale2(a[0], w0, w1);
                    a[1] = scale2(a[1], w0, w1);
                    a[2] = scale2(a[2], w8, w9);
                    a[3] = scale2(a[3], w8, w9);
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        mma(sacc[mt][2 * jj], a, bx[jj][0], bx[jj][1]);
                        mma(sacc[mt][2 * jj + 1], a, bx[jj][2], bx[jj][3]);
                    }
                }
            }
        }
        nz = 1;
        __syncthreads();
    }

    // final state -> all K slots, [p][n] layout, coalesced through shared memory
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int n = 32 * w + 16 * mt + gr + 8 * (e >> 1), p = 8 * j + 2 * qc + (e & 1);
                stage[p * N + n] = sacc[mt][j][e];
            }
    __syncthreads();
    TO* dst = s_out + (int64_t)(wids ? wids[seg] : seg) * out_row +
              (int64_t)h * P * N;  // pinned cells: written by id
    for (int k = 0; k < K; ++k) {
        TO* d = dst + (int64_t)k * snap;
        for (int i = tid; i < P * N / 4; i += NT) {
            const float4 v = *(const float4*)(stage + 4 * i);
            d[4 * i] = cuda_cast<TO>(v.x);
            d[4 * i + 1] = cuda_cast<TO>(v.y);
            d[4 * i + 2] = cuda_cast<TO>(v.z);
            d[4 * i + 3] = cuda_cast<TO>(v.w);
        }
    }
}

static void
ssd_seq(const ggml_cuda_custom_op_ctx* ctx, ggml_tensor* dst) {
    const ggml_tensor *s0 = dst->src[0], *x = dst->src[1], *dt = dst->src[2], *A = dst->src[3];
    const ggml_tensor *B = dst->src[4], *C = dst->src[5], *ids = dst->src[6], *ch = dst->src[9];
    const int n_chunks = (int)ch->ne[1];
    const int N = (int)s0->ne[0], P = (int)s0->ne[1], H = (int)x->ne[1], G = (int)B->ne[1];
    GGML_ASSERT(N == ssdq::N && P == ssdq::P);
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    const int32_t* chunks = (const int32_t*)ch->data;
    const ggml_tensor* sdst = dst->src[8];
    const size_t ts = ggml_type_size(s0->type);
    const int32_t* ids_d = ids ? (const int32_t*)ids->data : nullptr;
    const int K = std::max(1, (int)ggml_ssm_scan_packed_get_params(dst)->K);
    const int64_t n_seq = dst->src[7]->ne[0] - 1;
    const int64_t snap =
        sdst ? (int64_t)(sdst->nb[2] / ggml_type_size(sdst->type)) : n_seq * H * P * N;
    const int64_t out_row =
        !sdst ? (int64_t)H * P * N : (int64_t)(sdst->nb[1] / ggml_type_size(sdst->type));
    const int64_t x_st = x->nb[2] / sizeof(float), B_st = B->nb[2] / sizeof(float),
                  C_st = C->nb[2] / sizeof(float);
    float* yd = (float*)dst->data;
    float* out_f32 =
        sdst ? (float*)sdst->data : (float*)((char*)dst->data + ggml_nelements(x) * sizeof(float));
    const bool out_f16 = sdst && sdst->type == GGML_TYPE_F16;
    // op_params[4]: ids holds [read cells | write cells] (pinned recurrent cells)
    const int32_t* wids = ggml_ssm_scan_packed_get_params(dst)->pinned ? ids_d + n_seq : nullptr;
    const dim3 grid(H, n_chunks);
    auto run = [&](auto* s0_d, auto* out) {
        ssd_seq_kernel<<<grid, ssdq::NT, ssdq::SMEM, stream>>>(
            chunks, n_chunks, (const float*)x->data, x_st, (const float*)dt->data,
            (int64_t)(dt->nb[1] / sizeof(float)), (const float*)A->data,
            (int64_t)(A->nb[1] / sizeof(float)), (const float*)B->data, B_st, (const float*)C->data,
            C_st, s0_d, ids_d, wids, (int64_t)(s0->nb[3] / ts), (int64_t)(s0->nb[2] / ts), yd, out,
            K, snap, out_row, H, G);
    };
    if (s0->type == GGML_TYPE_F16) {
        if (out_f16)
            run((const half*)s0->data, (half*)sdst->data);
        else
            run((const half*)s0->data, out_f32);
    } else {
        if (out_f16)
            run((const float*)s0->data, (half*)sdst->data);
        else
            run((const float*)s0->data, out_f32);
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

// The sequential kernel needs Ampere tensor cores, the backend's serving.fused switch and its state
// shape.
static bool
ssd_seq_usable(const ggml_cuda_custom_op_ctx* ctx, const ggml_tensor* dst) {
    return ctx->serving_fused && dst->src[0]->ne[0] == ssdq::N && NEMO_CUDA_CC_IS_NVIDIA(ctx->cc) &&
           ctx->cc >= NEMO_CUDA_CC_AMPERE && ctx->highest_compiled_arch >= NEMO_CUDA_CC_AMPERE;
}

bool
ssm_ssd_ragged_supported(const ggml_cuda_custom_op_ctx* ctx, const ggml_tensor* dst) {
    const ggml_tensor *s = dst->src[0], *x = dst->src[1], *A = dst->src[3], *B = dst->src[4],
                      *ch = dst->src[9];
    const ggml_ssm_scan_packed_params* params = ggml_ssm_scan_packed_get_params(dst);
    // K == 1: both paths write the final state only, not the rollback snapshots before it
    if (!(ch && dst->src[7] && params->K <= 1 && A->ne[0] == 1 && A->nb[1] == sizeof(float) &&
          s->ne[0] == B->ne[0] && s->ne[1] == ssdq::P && x->ne[1] % B->ne[1] == 0 &&
          ch->type == GGML_TYPE_I32 && ch->ne[0] == 4 && ggml_is_contiguous(ch) &&
          s->nb[1] == s->ne[0] * ggml_type_size(s->type) &&
          s->nb[2] == s->ne[0] * s->ne[1] * ggml_type_size(s->type))) {
        return false;
    }
    // pinned recurrent cells are written by the sequential kernel only
    return !params->pinned || ssd_seq_usable(ctx, dst);
}

bool
ssm_ssd_ragged(const ggml_cuda_custom_op_ctx* ctx, ggml_tensor* dst) {
    const ggml_tensor *s0 = dst->src[0], *x = dst->src[1], *dt = dst->src[2], *A = dst->src[3];
    const ggml_tensor *B = dst->src[4], *C = dst->src[5], *ids = dst->src[6], *ch = dst->src[9];
    const int n_chunks = (int)ch->ne[1];
    if (n_chunks == 0) {
        return false;
    }
    const int N = (int)s0->ne[0], P = (int)s0->ne[1], H = (int)x->ne[1], G = (int)B->ne[1];
    const int HG = H / G, W = HG * P;
    const int64_t nb = (int64_t)n_chunks * G;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    const int32_t* chunks = (const int32_t*)ch->data;
    GGML_ASSERT(P == 64);
    using TP =
        nv_bfloat16;  // packed GEMM operands; accumulation, chunk states and outputs stay F32
    if (ssd_seq_usable(ctx, dst)) {
        ssd_seq(ctx, dst);
        return true;
    }

    // Without memory for the workspace nothing is launched, and the scan kernel computes the
    // segments.
    // Declared in allocation order: the pool frees in reverse order only.
    PoolAlloc<float> cs(ctx), dts(ctx);
    PoolAlloc<TP> Xd(ctx), Xw(ctx), Bc(ctx), Cc(ctx);
    PoolAlloc<float> CB(ctx), S(ctx);
    PoolAlloc<TP> Sp(ctx);
    PoolAlloc<float> Yi(ctx), Ys(ctx);
    if (!cs.try_alloc((size_t)n_chunks * H * Q) || !dts.try_alloc((size_t)n_chunks * H * Q) ||
        !Xd.try_alloc((size_t)nb * Q * W) || !Xw.try_alloc((size_t)nb * Q * W) ||
        !Bc.try_alloc((size_t)nb * Q * N) || !Cc.try_alloc((size_t)nb * Q * N) ||
        !CB.try_alloc((size_t)nb * Q * Q) || !S.try_alloc((size_t)nb * N * W) ||
        !Sp.try_alloc((size_t)nb * N * W) || !Yi.try_alloc((size_t)nb * Q * W) ||
        !Ys.try_alloc((size_t)nb * Q * W)) {
        return false;
    }

    ssd_cumsum_kernel<<<dim3(n_chunks, H), Q, 0, stream>>>(
        chunks, (const float*)dt->data, (const float*)A->data, dt->nb[1] / sizeof(float),
        A->nb[1] / sizeof(float), H, cs.get(), dts.get());
    ssd_pack_kernel<TP><<<dim3(n_chunks, G, Q), 256, 0, stream>>>(
        chunks, (const float*)x->data, (const float*)B->data, (const float*)C->data,
        x->nb[2] / sizeof(float), B->nb[2] / sizeof(float), C->nb[2] / sizeof(float), cs.get(),
        dts.get(), H, G, P, N, Xd.get(), Xw.get(), Bc.get(), Cc.get());

    // Row-major Out(m x n) = L(m x k) * R(k x n) is cuBLAS col-major Out^T = R^T * L^T.
    cublasHandle_t handle = static_cast<cublasHandle_t>(ctx->cublas_handle(ctx->backend));
    NEMO_CUBLAS_CHECK(cublasSetStream(handle, stream));
    const float one = 1.0f, zero = 0.0f;
    const cublasComputeType_t ct = CUBLAS_COMPUTE_32F;
    // CB = Cc * Bc^T (per group)
    NEMO_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, Q, Q, N, &one, Bc.get(), CUDA_R_16BF, N, (int64_t)Q * N,
        Cc.get(), CUDA_R_16BF, N, (int64_t)Q * N, &zero, CB.get(), CUDA_R_32F, Q, (int64_t)Q * Q,
        nb, ct, CUBLAS_GEMM_DEFAULT));
    // Yi: decay-masked CB times Xd per head, formed in shared memory
    ssd_intra_kernel<TP>
        <<<dim3(n_chunks, H), 256, 0, stream>>>(CB.get(), Xd.get(), cs.get(), H, G, P, Yi.get());
    // S = Bc^T * Xw
    NEMO_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T, W, N, Q, &one, Xw.get(), CUDA_R_16BF, W, (int64_t)Q * W,
        Bc.get(), CUDA_R_16BF, N, (int64_t)Q * N, &zero, S.get(), CUDA_R_32F, W, (int64_t)N * W, nb,
        ct, CUBLAS_GEMM_DEFAULT));

    // final states go to src[8] (the cache) or after y in dst, rows of H*P*N elements
    GGML_ASSERT(
        !ggml_ssm_scan_packed_get_params(dst)->pinned &&
        "pinned recurrent cells need the ssd_seq path");
    const ggml_tensor* sdst = dst->src[8];
    GGML_ASSERT(!sdst || sdst->nb[1] >= (size_t)H * P * N * ggml_type_size(sdst->type));
    const int64_t out_row =
        sdst ? (int64_t)(sdst->nb[1] / ggml_type_size(sdst->type)) : (int64_t)H * P * N;
    const size_t ts = ggml_type_size(s0->type);
    const int32_t* ids_d = ids ? (const int32_t*)ids->data : nullptr;
    const int K = std::max(1, (int)ggml_ssm_scan_packed_get_params(dst)->K);
    const int64_t n_seq = dst->src[7]->ne[0] - 1;
    const int64_t snap =
        sdst ? (int64_t)(sdst->nb[2] / ggml_type_size(sdst->type)) : n_seq * H * P * N;
    auto pass = [&](auto* s0_d, auto* out) {
        ssd_state_pass_kernel<<<dim3(n_chunks, H), 256, 0, stream>>>(
            chunks, n_chunks, s0_d, ids_d, (int64_t)(s0->nb[3] / ts), (int64_t)(s0->nb[2] / ts),
            S.get(), cs.get(), H, G, P, N, Sp.get(), out, K, snap, out_row);
    };
    float* out_f32 =
        sdst ? (float*)sdst->data : (float*)((char*)dst->data + ggml_nelements(x) * sizeof(float));
    const bool out_f16 = sdst && sdst->type == GGML_TYPE_F16;
    if (s0->type == GGML_TYPE_F16) {
        if (out_f16)
            pass((const half*)s0->data, (half*)sdst->data);
        else
            pass((const half*)s0->data, out_f32);
    } else {
        if (out_f16)
            pass((const float*)s0->data, (half*)sdst->data);
        else
            pass((const float*)s0->data, out_f32);
    }
    // Ys = Cc * Sp
    NEMO_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, W, Q, N, &one, Sp.get(), CUDA_R_16BF, W, (int64_t)N * W,
        Cc.get(), CUDA_R_16BF, N, (int64_t)Q * N, &zero, Ys.get(), CUDA_R_32F, W, (int64_t)Q * W,
        nb, ct, CUBLAS_GEMM_DEFAULT));
    ssd_unpack_kernel<<<dim3(n_chunks, G, Q), 256, 0, stream>>>(
        chunks, Yi.get(), Ys.get(), cs.get(), H, G, P, (float*)dst->data);
    NEMO_CUDA_CHECK(cudaGetLastError());
    return true;
}

}  // namespace nemo_speech::kernels
