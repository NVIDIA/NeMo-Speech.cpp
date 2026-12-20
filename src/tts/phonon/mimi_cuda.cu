// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "phonon/mimi_cuda.h"
#include "phonon/model.h"

namespace nemo_speech::tts::phonon {

namespace {

#define MIMI_CUDA_CHECK(x)                                                                        \
    do {                                                                                          \
        cudaError_t e_ = (x);                                                                     \
        if (e_ != cudaSuccess)                                                                    \
            throw std::runtime_error(std::string("phonon Mimi CUDA: ") + cudaGetErrorString(e_)); \
    } while (0)

#define MIMI_CUBLAS_CHECK(x)                                                                       \
    do {                                                                                           \
        cublasStatus_t s_ = (x);                                                                   \
        if (s_ != CUBLAS_STATUS_SUCCESS)                                                           \
            throw std::runtime_error("phonon Mimi CUDA: cuBLAS error " + std::to_string((int)s_)); \
    } while (0)

__device__ __forceinline__ float
elu(float v) {
    return v > 0.0f ? v : expm1f(v);
}

// ---- Conv as GEMM. Output column n = (stream b, step t) = b * T + t; its im2col vector is the
// K * Cin contiguous halves at X + (b * Tp + t) * Cin (Tp = history + T steps per stream), so the
// window is read in place. W is [Coutp][K * Cin] (rows padded to the tile with zeros). K * Cin is
// a multiple of 16; past K * Cin (a last partial kBK tile) both operands load as zeros.
constexpr int kBM = 64, kBN = 128, kBK = 32, kThreads = 256;
constexpr int kLA = kBK + 8, kLB = kBK + 8, kLC = kBM + 4;
constexpr size_t kConvSmem = std::max<size_t>(
    (size_t)2 * (kBM * kLA + kBN * kLB) * sizeof(__half), (size_t)kBN* kLC * sizeof(float));

struct ConvArgs {
    const __half* W;
    int KC;  // K * Cin
    int Cout;
    const __half* X;
    int Cin;
    int Tp;             // steps per stream in X (history + T)
    int T;              // output steps per stream
    int N;              // n * T
    const float* bias;  // [Cout] or null
    __half* resid;      // [N][Cout]: added to the result (in place with out), or null
    __half* out;        // [N][Cout] or null
    __half* out_elu;    // ELU(result) into a [history | T] window per stream, or null
    int Hn;             // that window's history steps
};

__global__ void
__launch_bounds__(kThreads) conv_gemm_kernel(ConvArgs a) {
    using namespace nvcuda;
    extern __shared__ __align__(16) unsigned char smem[];
    __half* As = (__half*)smem;
    __half* Bs = As + 2 * kBM * kLA;
    const int o0 = blockIdx.x * kBM, n0 = blockIdx.y * kBN;
    const int tid = threadIdx.x, warp = tid >> 5;
    const int wm = warp & 1, wn = warp >> 1;  // 2 x 4 warps, 32 x 32 each
    const int lr = tid >> 2, lk = (tid & 3) * 8;
    const __half* ap = a.W + (size_t)(o0 + lr) * a.KC + lk;
    const __half* bp[2];
    bool bv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + lr + 64 * j;
        bv[j] = n < a.N;
        const int b = bv[j] ? n / a.T : 0, t = bv[j] ? n - b * a.T : 0;
        bp[j] = a.X + ((size_t)b * a.Tp + t) * a.Cin + lk;
    }
    uint4 ra, rb[2];
    auto gload = [&](int k0) {
        const bool kv = k0 + lk < a.KC;
        ra = kv ? *(const uint4*)(ap + k0) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int j = 0; j < 2; ++j)
            rb[j] = bv[j] && kv ? *(const uint4*)(bp[j] + k0) : make_uint4(0, 0, 0, 0);
    };
    auto sstore = [&](int buf) {
        *(uint4*)(As + buf * kBM * kLA + lr * kLA + lk) = ra;
#pragma unroll
        for (int j = 0; j < 2; ++j)
            *(uint4*)(Bs + buf * kBN * kLB + (lr + 64 * j) * kLB + lk) = rb[j];
    };
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    gload(0);
    sstore(0);
    __syncthreads();
    const int nk = (a.KC + kBK - 1) / kBK;
    for (int kt = 0; kt < nk; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < nk)
            gload((kt + 1) * kBK);
        const __half* A = As + cur * kBM * kLA;
        const __half* B = Bs + cur * kBN * kLB;
#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                wmma::load_matrix_sync(fa[i], A + (wm * 32 + i * 16) * kLA + kk, kLA);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::load_matrix_sync(fb[j], B + (wn * 32 + j * 16) * kLB + kk, kLB);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        if (kt + 1 < nk)
            sstore(cur ^ 1);
        __syncthreads();
    }
    float* Cs = (float*)smem;  // [kBN][kLC]: column n, rows o contiguous
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(
                Cs + (wn * 32 + j * 16) * kLC + wm * 32 + i * 16, acc[i][j], kLC,
                wmma::mem_col_major);
    __syncthreads();
    // 8 channels per thread (Cout is a multiple of 8): 16-byte loads and stores.
    for (int idx = tid; idx < kBN * (kBM / 8); idx += kThreads) {
        const int nl = idx / (kBM / 8), ol = (idx - nl * (kBM / 8)) * 8;
        const int n = n0 + nl, o = o0 + ol;
        if (n >= a.N || o >= a.Cout)
            continue;
        float v[8];
        const float4 c0 = *(const float4*)(Cs + nl * kLC + ol),
                     c1 = *(const float4*)(Cs + nl * kLC + ol + 4);
        v[0] = c0.x;
        v[1] = c0.y;
        v[2] = c0.z;
        v[3] = c0.w;
        v[4] = c1.x;
        v[5] = c1.y;
        v[6] = c1.z;
        v[7] = c1.w;
        if (a.bias) {
#pragma unroll
            for (int q = 0; q < 8; ++q) v[q] += a.bias[o + q];
        }
        const size_t off = (size_t)n * a.Cout + o;
        if (a.resid) {
            const uint4 r = *(const uint4*)(a.resid + off);
            const __half2* rh = (const __half2*)&r;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __half22float2(rh[q]);
                v[2 * q] += f.x;
                v[2 * q + 1] += f.y;
            }
        }
        if (a.out) {
            uint4 w;
            __half2* wh = (__half2*)&w;
#pragma unroll
            for (int q = 0; q < 4; ++q) wh[q] = __floats2half2_rn(v[2 * q], v[2 * q + 1]);
            *(uint4*)(a.out + off) = w;
        }
        if (a.out_elu) {
            const int b = n / a.T, t = n - b * a.T;
            uint4 w;
            __half2* wh = (__half2*)&w;
#pragma unroll
            for (int q = 0; q < 4; ++q) wh[q] = __floats2half2_rn(elu(v[2 * q]), elu(v[2 * q + 1]));
            *(uint4*)(a.out_elu + ((size_t)b * (a.Hn + a.T) + a.Hn + t) * a.Cout + o) = w;
        }
    }
}

// Transformer output F32 [C][n * T] -> F16 window [history | T] per stream.
__global__ void
pack_input_kernel(const float* x, __half* xp, int C, int T, int H, size_t total) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const size_t col = i / C;
        const int c = (int)(i - col * C);
        const int b = (int)(col / T), t = (int)(col - (size_t)b * T);
        xp[((size_t)b * (H + T) + H + t) * C + c] = __float2half(x[i]);
    }
}

// History [H][C] per slot <-> the first / last H steps of each stream's window.
__global__ void
gather_hist_kernel(__half* xp, const __half* arena, const int* slots, int H, int C, int Tp, int n) {
    const int per = H * C;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * per; i += gridDim.x * blockDim.x) {
        const int b = i / per, e = i - b * per;
        xp[(size_t)b * Tp * C + e] = arena[(size_t)slots[b] * per + e];
    }
}
__global__ void
scatter_hist_kernel(
    __half* arena, const __half* xp, const int* slots, int H, int C, int Tp, int n) {
    const int per = H * C;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * per; i += gridDim.x * blockDim.x) {
        const int b = i / per, e = i - b * per;
        arena[(size_t)slots[b] * per + e] = xp[((size_t)b * Tp + Tp - H) * C + e];
    }
}

// Transposed conv (kernel 2s, stride s): Z [n*T][2h] (h = s * Cout). Output step t*s + j, channel
// c (e = j * Cout + c) = Z[t][e] + (t ? Z[t-1][h + e] : carry[e]) + bias[c]. Writes x [n*s*T][Cout]
// and ELU(x) into the next conv's [2 | s*T] window.
__global__ void
overlap_add_kernel(
    const __half* Z, const __half* carry, const int* slots, const float* bias, int Cout, int h,
    int T, int n, __half* x, __half* xr, int Hr) {
    const int sT = T * (h / Cout), h2 = h / 2;
    for (int col = blockIdx.x; col < n * T; col += gridDim.x) {  // one input step of one stream
        const int b = col / T, t = col - b * T;
        const __half2* z = (const __half2*)(Z + (size_t)col * 2 * h);
        const __half2* prev = t ? (const __half2*)(Z + (size_t)(col - 1) * 2 * h + h)
                                : (const __half2*)(carry + (size_t)slots[b] * h);
        __half2* xo = (__half2*)(x + (size_t)col * h);
        __half2* ro = (__half2*)(xr + ((size_t)b * (Hr + sT) + Hr) * Cout + (size_t)t * h);
        for (int e2 = threadIdx.x; e2 < h2; e2 += blockDim.x) {
            const int c = (2 * e2) % Cout;
            const float2 a = __half22float2(z[e2]), p = __half22float2(prev[e2]);
            const float v0 = a.x + p.x + bias[c], v1 = a.y + p.y + bias[c + 1];
            xo[e2] = __floats2half2_rn(v0, v1);
            ro[e2] = __floats2half2_rn(elu(v0), elu(v1));
        }
    }
}
// As overlap_add_kernel, 8 channels (16 bytes) per thread over a flat (column, channel-group)
// range: no idle threads when h / 2 is not a multiple of the block size. Same arithmetic.
__global__ void
overlap_add_v8_kernel(
    const __half* Z, const __half* carry, const int* slots, const float* bias, int Cout, int h,
    int T, int n, __half* x, __half* xr, int Hr) {
    const int sT = T * (h / Cout), h8 = h / 8;
    const size_t total = (size_t)n * T * h8;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const int col = (int)(i / h8), e = (int)(i - (size_t)col * h8) * 8;
        const int b = col / T, t = col - b * T;
        const uint4 zv = *(const uint4*)(Z + (size_t)col * 2 * h + e);
        const uint4 pw = t ? *(const uint4*)(Z + (size_t)(col - 1) * 2 * h + h + e)
                           : *(const uint4*)(carry + (size_t)slots[b] * h + e);
        const __half2* zh = (const __half2*)&zv;
        const __half2* ph = (const __half2*)&pw;
        uint4 xw, ew;
        __half2* xh = (__half2*)&xw;
        __half2* eh = (__half2*)&ew;
        const int c0 = e % Cout;  // 8 channels never straddle a step (Cout % 8 == 0)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 a = __half22float2(zh[q]), p = __half22float2(ph[q]);
            const float v0 = a.x + p.x + bias[c0 + 2 * q], v1 = a.y + p.y + bias[c0 + 2 * q + 1];
            xh[q] = __floats2half2_rn(v0, v1);
            eh[q] = __floats2half2_rn(elu(v0), elu(v1));
        }
        *(uint4*)(x + (size_t)col * h + e) = xw;
        *(uint4*)(xr + ((size_t)b * (Hr + sT) + Hr) * Cout + (size_t)t * h + e) = ew;
    }
}
__global__ void
save_carry_kernel(__half* carry, const __half* Z, const int* slots, int h, int T, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * h; i += gridDim.x * blockDim.x) {
        const int b = i / h, e = i - b * h;
        carry[(size_t)slots[b] * h + e] = Z[((size_t)b * T + T - 1) * 2 * h + h + e];
    }
}

// Last conv: one output channel, K taps over Cin channels of the [K-1 | T] window.
// Block: 256 consecutive outputs of one stream (T is a multiple of 256 here, else guarded); the
// 256 + K - 1 input steps are staged in shared memory once.
template <int CIN, int K>
__global__ void
__launch_bounds__(256)
    final_conv_kernel(const __half* xp, const float* w, float bias, int T, int n, float* pcm) {
    constexpr int kOut = 256, kRows = kOut + K - 1;
    __shared__ float ws[CIN * K];
    __shared__ __align__(16) __half xs[kRows * CIN];
    for (int i = threadIdx.x; i < CIN * K; i += blockDim.x) ws[i] = w[i];
    const int tiles = (T + kOut - 1) / kOut;
    for (int blk = blockIdx.x; blk < n * tiles; blk += gridDim.x) {
        const int b = blk / tiles, t0 = (blk - b * tiles) * kOut;
        const int rows = min(kRows, T - t0 + K - 1);
        const uint4* src = (const uint4*)(xp + ((size_t)b * (T + K - 1) + t0) * CIN);
        __syncthreads();
        for (int i = threadIdx.x; i < rows * CIN / 8; i += blockDim.x) ((uint4*)xs)[i] = src[i];
        __syncthreads();
        const int t = t0 + threadIdx.x;
        if (t < T) {
            const __half2* s2 = (const __half2*)(xs + threadIdx.x * CIN);
            float acc = bias;
#pragma unroll 8
            for (int r = 0; r < CIN * K / 2; ++r) {
                const float2 f = __half22float2(s2[r]);
                acc += f.x * ws[2 * r] + f.y * ws[2 * r + 1];
            }
            pcm[(size_t)b * T + t] = acc;
        }
    }
}


// ---- Fused last stage (PHONON_SEANET_FUSE, default on). One block per (stream, 128 output steps):
// overlap-add + bias -> ELU -> r1 (k 3, 64 -> 32) + bias -> ELU -> r2 (1x1, 32 -> 64) + bias +
// residual -> ELU -> final conv (k 3, 64 -> 1) -> PCM, all in shared memory. Replaces
// overlap_add, two conv_gemm launches, final_conv and the history gathers/scatters of the stage,
// and their HBM round trips. Bit-identical to the unfused kernels by construction: the same
// tensor-core tiles (16 x 16 x 16) in the same K order as conv_gemm_kernel, the same F16 roundings
// of every intermediate, the same final-conv loop.
//
// PHONON_SEANET_FUSE=2 (opt-in) also folds in the stage's up conv (128 -> 512, the transposed
// conv's two taps): the block computes the Z rows it needs (r0 - 2 .. r0 + L/4 - 1) on tensor
// cores from the stage input, with conv_gemm_kernel's tiles, K order and F16 rounding, so Z never
// goes to HBM; the last tile writes the new carry. =1 (default) reads Z from the up conv's
// conv_gemm.
//
// Window rows: XE / XS hold ELU(x) / x for steps t0 - 4 .. t0 + L - 1 (row i = step t0 - 4 + i);
// r1 / r2 run for 144 columns n = steps t0 - 2 + n (the first L + 2 are used); YE holds ELU(y) for
// steps t0 - 2 + n (it reuses XE's memory once r1 is done). The 4-step halo before t0 is one input
// row of Z, recomputed here; tile 0 takes the 2-step histories from hin instead.
// 120 output steps per block: the up conv then needs 30 + 2 Z rows (2 tensor-core column tiles)
// and r1 / r2 run 128 columns; 120 divides the 1920 steps of a frame.
constexpr int kFL = 120;
constexpr int kFC = 64, kFR = 32;              // stage channels, r1 channels
constexpr int kFN = (kFL + 2 + 15) / 16 * 16;  // r1 / r2 columns (L + 2, rounded up to 16)
constexpr int kFRows = kFN + 2;                // window rows read by the k = 3 tiles
constexpr int kFR1 = kFR + 8;                  // r1 output row stride
constexpr int kFW1 = 3 * kFC + 8;              // r1 weight row stride (halves)
constexpr int kFW2 = kFR + 8;                  // r2 weight row stride
// ELU(x) window row stride: a multiple of 16 halves (tensor-core tiles start at any row, 32-byte
// aligned), padded so the 8 rows of a tile phase do not all hit the same banks. The r1 tiles
// read it tap by tap (rows n + tap), in the same K order as the im2col (tap * 64 + channel).
constexpr int kFX = kFC + 16;
// ELU(y) row stride for the final conv: an odd number of 32-bit words, so the 32 lanes (one
// output step each) read 32 different banks.
constexpr int kFY = kFC + 2;
constexpr int kFUpIn = 128;                     // up conv input channels
constexpr int kFZ = 2 * 4 * kFC;                // Z row: both taps, 4 steps x 64 channels
constexpr int kFZRows = kFL / 4 + 2;            // Z rows a block needs (2 rows of halo)
constexpr int kFZN = (kFZRows + 15) / 16 * 16;  // up conv columns
constexpr int kFZL = kFZ + 8;                   // Z row stride in shared memory
constexpr int kFEL = kFUpIn + 8;          // up conv input row stride (17 x 16 bytes: no conflicts)
constexpr int kFHin = 4 * kFC + kFZ / 2;  // per stream: r1 history, final history, carry
// Region 0 holds Z during the up conv and overlap-add, then the r1 / r2 weights and r1 outputs.
constexpr int kFR0 = std::max(kFZRows * kFZL, kFR* kFW1 + kFC * kFW2 + kFN * kFR1);
constexpr int kFWup = 64;  // up conv weight rows staged per chunk
static_assert(
    kFZN * kFEL + kFWup * kFEL <= kFRows * kFX + kFRows * kFC,
    "the up conv input and a weight chunk fit in the XE / XS windows");
static_assert(kFZN / 16 * (kFWup / 16) == 8, "one up conv tile per warp and chunk");
constexpr size_t kFusedSmem = (size_t)(kFR0 + kFRows * kFX + kFRows * kFC) * sizeof(__half) +
                              (size_t)8 * 256 * sizeof(float) +
                              (size_t)(3 * kFC + kFR + kFC + kFC) * sizeof(float);

// Per stream [r1 history 2 x 64 | final history 2 x 64 | carry 256] before the call: tile 0 reads
// these while the last tile writes the new values.
__global__ void
gather_fused_hist_kernel(
    __half* hin, const __half* hist_r1, const __half* hist_final, const __half* carry,
    const int* slots, int n) {
    constexpr int per = 2 * kFC, h = kFZ / 2;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * kFHin;
         i += gridDim.x * blockDim.x) {
        const int b = i / kFHin, e = i - b * kFHin;
        const size_t s = (size_t)slots[b];
        hin[i] = e < per       ? hist_r1[s * per + e]
                 : e < 2 * per ? hist_final[s * per + e - per]
                               : carry[s * h + e - 2 * per];
    }
}

struct FusedArgs {
    const __half* Z;    // [n * T1][2h], h = 4 * 64 (FUSE=1)
    const __half* E;    // up conv input [n * T1][128] (FUSE=2)
    const __half* Wup;  // up conv weights [512][128] (FUSE=2)
    __half* carry;      // per slot [h] (FUSE=2: written by the last tile)
    const int* slots;
    const float* up_b;  // [64]
    const __half* W1;   // [64 (padded)][192]
    const float* b1;    // [32]
    const __half* W2;   // [64][32]
    const float* b2;    // [64]
    const float* wf;    // [3 * 64]: tap k at k * 64
    float bf;
    const __half* hin;   // per stream [kFHin]: gather_fused_hist_kernel
    __half* hist_r1;     // per slot [2][64] (written by the last tile)
    __half* hist_final;  // per slot [2][64]
    int T1;              // input rows per stream
    int T;               // output steps per stream (4 * T1, a multiple of kFL)
    float* pcm;          // [n][T]
};

template <bool UP>
__global__ void
__launch_bounds__(256) seanet_tail_kernel(FusedArgs a) {
    using namespace nvcuda;
    extern __shared__ __align__(128) unsigned char smem[];
    __half* R0 = (__half*)smem;
    __half* Zs = R0;  // up conv output, row j = input row r0 - 2 + j (UP)
    __half* W1s = R0;
    __half* W2s = W1s + kFR * kFW1;
    __half* R1 = W2s + kFC * kFW2;
    __half* XE = R0 + kFR0;
    __half* Es = XE;  // up conv input, row j = input row r0 - 2 + j (UP)
    __half* XS = XE + kFRows * kFX;
    float* Cs = (float*)(XS + kFRows * kFC);
    float* wfs = Cs + 8 * 256;
    float* b1s = wfs + 3 * kFC;
    float* b2s = b1s + kFR;
    float* ubs = b2s + kFC;
    __half* YE = XE;
    const int tiles = a.T / kFL;
    const int b = blockIdx.x / tiles, tile = blockIdx.x - b * tiles, t0 = tile * kFL;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int h = 4 * kFC;
    for (int i = tid; i < 3 * kFC; i += 256) wfs[i] = a.wf[i];
    for (int i = tid; i < kFR; i += 256) b1s[i] = a.b1[i];
    for (int i = tid; i < kFC; i += 256) {
        b2s[i] = a.b2[i];
        ubs[i] = a.up_b[i];
    }
    const int r0 = t0 / 4;
    float* cw = Cs + warp * 256;  // this warp's 16 x 16 tile, column n at cw + n * 16
    if (UP) {
        // Up conv input rows r0 - 2 .. r0 + L/4 - 1 (zero outside the call and past them).
        for (int i = tid; i < kFZN * (kFUpIn / 8); i += 256) {
            const int j = i / (kFUpIn / 8), k = (i - j * (kFUpIn / 8)) * 8, row = r0 - 2 + j;
            *(uint4*)(Es + j * kFEL + k) =
                j < kFZRows && row >= 0
                    ? *(const uint4*)(a.E + ((size_t)b * a.T1 + row) * kFUpIn + k)
                    : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        // Z = Wup e as conv_gemm_kernel computes it: K ascending in 16-wide steps, F16 output.
        // The weights go through shared memory 64 rows at a time (after Es, in the XE / XS
        // windows): coalesced 16-byte loads, then conflict-free tile loads. One tile per warp.
        __half* Ws = Es + kFZN * kFEL;
        const int ot = warp % (kFWup / 16), nt = warp / (kFWup / 16);
        for (int o0 = 0; o0 < kFZ; o0 += kFWup) {
            for (int i = tid; i < kFWup * (kFUpIn / 8); i += 256) {
                const int r = i / (kFUpIn / 8), k = (i - r * (kFUpIn / 8)) * 8;
                *(uint4*)(Ws + r * kFEL + k) =
                    *(const uint4*)(a.Wup + (size_t)(o0 + r) * kFUpIn + k);
            }
            __syncthreads();
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < kFUpIn; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, Ws + ot * 16 * kFEL + k, kFEL);
                wmma::load_matrix_sync(fb, Es + nt * 16 * kFEL + k, kFEL);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(cw, acc, 16, wmma::mem_col_major);
            __syncwarp();
            for (int q = lane; q < 256; q += 32) {
                const int j = nt * 16 + q / 16;
                if (j < kFZRows)
                    Zs[j * kFZL + o0 + ot * 16 + q % 16] = __float2half_rn(cw[q]);
            }
            __syncthreads();  // the chunk is read before the next one overwrites it
        }
    }
    __syncthreads();
    // Overlap-add (as overlap_add_kernel): input rows r0 - 1 .. r0 + L/4 - 1 -> window rows 0..L+3.
    const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);
    // 8 channels (16 bytes) per thread and iteration; the arithmetic per element is unchanged.
    for (int i = tid; i < (kFL / 4 + 1) * (h / 8); i += 256) {
        const int rr = i / (h / 8), e8 = i - rr * (h / 8);
        const int row = r0 - 1 + rr;  // input row
        const int e = 8 * e8, j = e / kFC, c = e - j * kFC;
        const int wrow = rr * 4 + j;  // window row
        uint4 xw, ew;
        __half2* xh = (__half2*)&xw;
        __half2* eh = (__half2*)&ew;
        if (row < 0) {
            xw = make_uint4(0, 0, 0, 0);
            ew = wrow >= 2 ? *(const uint4*)(a.hin + (size_t)b * kFHin + (wrow - 2) * kFC + c)
                           : make_uint4(0, 0, 0, 0);
        } else {
            uint4 zv, pw;
            if (UP) {
                const int j = row - r0 + 2;
                zv = *(const uint4*)(Zs + j * kFZL + e);
                pw = row ? *(const uint4*)(Zs + (j - 1) * kFZL + h + e)
                         : *(const uint4*)(a.hin + (size_t)b * kFHin + 4 * kFC + e);
            } else {
                const size_t col = (size_t)b * a.T1 + row;
                zv = *(const uint4*)(a.Z + col * 2 * h + e);
                pw = row ? *(const uint4*)(a.Z + (col - 1) * 2 * h + h + e)
                         : *(const uint4*)(a.carry + (size_t)a.slots[b] * h + e);
            }
            const __half2* zh = (const __half2*)&zv;
            const __half2* ph = (const __half2*)&pw;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 za = __half22float2(zh[q]), p = __half22float2(ph[q]);
                const float v0 = za.x + p.x + ubs[c + 2 * q], v1 = za.y + p.y + ubs[c + 2 * q + 1];
                xh[q] = __floats2half2_rn(v0, v1);
                eh[q] = __floats2half2_rn(elu(v0), elu(v1));
            }
        }
        *(uint4*)(XS + wrow * kFC + c) = xw;
        *(uint4*)(XE + wrow * kFX + c) = ew;
    }
    for (int i = tid; i < (kFRows - (kFL + 4)) * kFC / 2; i += 256) {  // padding rows
        const int r = kFL + 4 + i / (kFC / 2), c2 = i % (kFC / 2);
        ((__half2*)(XE + r * kFX))[c2] = zero2;
        ((__half2*)(XS + r * kFC))[c2] = zero2;
    }
    if (UP && tile == tiles - 1) {  // new carry: the second tap of the last input row
        for (int i = tid; i < h; i += 256)
            a.carry[(size_t)a.slots[b] * h + i] = Zs[(kFZRows - 1) * kFZL + h + i];
    }
    __syncthreads();  // Z is dead: region 0 takes the r1 / r2 weights
    for (int i = tid; i < kFR * (3 * kFC / 8); i += 256) {
        const int o = i / (3 * kFC / 8), k = (i - o * (3 * kFC / 8)) * 8;
        *(uint4*)(W1s + o * kFW1 + k) = *(const uint4*)(a.W1 + (size_t)o * 3 * kFC + k);
    }
    for (int i = tid; i < kFC * (kFR / 8); i += 256) {
        const int o = i / (kFR / 8), k = (i - o * (kFR / 8)) * 8;
        *(uint4*)(W2s + o * kFW2 + k) = *(const uint4*)(a.W2 + (size_t)o * kFR + k);
    }
    if (tile == tiles - 1) {  // new r1 history: ELU(x) of the last 2 steps (window rows L+2, L+3)
        for (int i = tid; i < 2 * kFC; i += 256)
            a.hist_r1[(size_t)a.slots[b] * 2 * kFC + i] = XE[(kFL + 2 + i / kFC) * kFX + i % kFC];
    }
    __syncthreads();
    // r1: [32 x 192] x im2col (column n = window rows n .. n + 2) -> ELU -> R1[n][o].
    for (int tl = warp; tl < (kFR / 16) * (kFN / 16); tl += 8) {
        const int ot = tl % (kFR / 16), nt = tl / (kFR / 16);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
#pragma unroll
            for (int c = 0; c < kFC; c += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, W1s + ot * 16 * kFW1 + tap * kFC + c, kFW1);
                wmma::load_matrix_sync(fb, XE + (nt * 16 + tap) * kFX + c, kFX);
                wmma::mma_sync(acc, fa, fb, acc);
            }
        }
        wmma::store_matrix_sync(cw, acc, 16, wmma::mem_col_major);
        __syncwarp();
        for (int q = lane; q < 256; q += 32) {
            const int nl = q / 16, ol = q % 16, o = ot * 16 + ol;
            float v = cw[q];
            v += b1s[o];
            R1[(nt * 16 + nl) * kFR1 + o] = __float2half_rn(elu(v));
        }
        __syncwarp();
    }
    __syncthreads();  // XE is dead from here: YE takes its place
    // r2: [64 x 32] x R1 + bias + x -> ELU -> YE[n][o].
    for (int tl = warp; tl < (kFC / 16) * (kFN / 16); tl += 8) {
        const int ot = tl % (kFC / 16), nt = tl / (kFC / 16);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
#pragma unroll
        for (int k = 0; k < kFR; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, W2s + ot * 16 * kFW2 + k, kFW2);
            wmma::load_matrix_sync(fb, R1 + nt * 16 * kFR1 + k, kFR1);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        wmma::store_matrix_sync(cw, acc, 16, wmma::mem_col_major);
        __syncwarp();
        for (int q = lane; q < 256; q += 32) {
            const int nl = q / 16, ol = q % 16, o = ot * 16 + ol, n = nt * 16 + nl;
            float v = cw[q];
            v += b2s[o];
            v += __half2float(XS[(n + 2) * kFC + o]);
            YE[n * kFY + o] = __float2half_rn(elu(v));
        }
        __syncwarp();
    }
    __syncthreads();
    if (tile == 0) {  // ELU(y) of the 2 steps before the call: from the history
        for (int i = tid; i < 2 * kFC; i += 256)
            YE[(i / kFC) * kFY + i % kFC] = a.hin[(size_t)b * kFHin + 2 * kFC + i];
        __syncthreads();
    }
    if (tile == tiles - 1) {  // new final-conv history: ELU(y) of the last 2 steps
        for (int i = tid; i < 2 * kFC; i += 256)
            a.hist_final[(size_t)a.slots[b] * 2 * kFC + i] = YE[(kFL + i / kFC) * kFY + i % kFC];
    }
    // Final conv (as final_conv_kernel<64, 3>): output step t0 + i reads YE rows i .. i + 2.
    if (tid < kFL) {
        float acc = a.bf;
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
            const __half2* s2 = (const __half2*)(YE + (tid + tap) * kFY);
            const float* w = wfs + tap * kFC;
#pragma unroll 8
            for (int r = 0; r < kFC / 2; ++r) {
                const float2 f = __half22float2(s2[r]);
                acc += f.x * w[2 * r] + f.y * w[2 * r + 1];
            }
        }
        a.pcm[(size_t)b * a.T + t0 + tid] = acc;
    }
}

__global__ void
mask_kernel(__half* mask, int ring, int T, int B, const int64_t* done, int ctx) {
    const size_t total = (size_t)B * T * ring;
    const __half zero = __float2half(0.0f), ninf = __float2half(-INFINITY);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const int j = (int)(i % ring);
        const size_t bt = i / ring;
        const int b = (int)(bt / T), t = (int)(bt - (size_t)b * T);
        const int64_t last = done[b] + T - 1, q = done[b] + t;
        const int64_t s = last - (((last - j) % ring) + ring) % ring;  // newest step held by slot j
        mask[i] = (s >= 0 && s <= q && s >= q - ctx) ? zero : ninf;
    }
}

// ---- Transformer. Activations are token-major F32 [N][C], token = b * T + t (stream-major).

// Input projection bias + depthwise ConvTranspose (kernel 2S, stride S) with the per-slot carry:
// x[b, f*S + j, c] = xf[c] * up[j][c] + (f > 0 ? x(f-1)[c] * up[S+j][c] : carry[j][c]).
__global__ void
upsample_kernel(
    const float* xq, const float* bq, const float* up, const float* carry, const int* slots, int C,
    int S, int F, int n, float* x) {
    const size_t total = (size_t)n * F * S * C;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const int c = (int)(i % C);
        const size_t r = i / C;
        const int j = (int)(r % S);
        const size_t bf = r / S;  // b * F + f
        const int f = (int)(bf % F), b = (int)(bf / F);
        const float xf = xq[bf * C + c] + bq[c];
        const float prev = f > 0 ? (xq[(bf - 1) * C + c] + bq[c]) * up[(size_t)(S + j) * C + c]
                                 : carry[((size_t)slots[b] * S + j) * C + c];
        x[i] = xf * up[(size_t)j * C + c] + prev;
    }
}

__global__ void
upsample_carry_kernel(
    const float* xq, const float* bq, const float* up, float* carry, const int* slots, int C, int S,
    int F, int n) {
    const size_t total = (size_t)n * S * C;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const int c = (int)(i % C);
        const int j = (int)((i / C) % S), b = (int)(i / ((size_t)S * C));
        const size_t last = (size_t)b * F + F - 1;
        carry[((size_t)slots[b] * S + j) * C + c] =
            (xq[last * C + c] + bq[c]) * up[(size_t)(S + j) * C + c];
    }
}

// LayerNorm over C per token, one warp per token (as ggml_norm: biased variance, then w, b).
__global__ void
layer_norm_kernel(
    const float* x, const float* w, const float* b, float* y, int C, int N, float eps) {
    const int tok = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (tok >= N)
        return;
    const float* xr = x + (size_t)tok * C;
    float s = 0.0f;
    for (int c = lane; c < C; c += 32) s += xr[c];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / C;
    float v = 0.0f;
    for (int c = lane; c < C; c += 32) {
        const float d = xr[c] - mean;
        v += d * d;
    }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const float scale = 1.0f / sqrtf(v / C + eps);
    float* yr = y + (size_t)tok * C;
    for (int c = lane; c < C; c += 32) yr[c] = (xr[c] - mean) * scale * w[c] + b[c];
}

__global__ void
gelu_erf_kernel(float* x, size_t total) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    }
}

// KV arena: per slot and layer, K then V as [H][ring][64] F16; step s lives in ring row s % ring.
constexpr int kHd = 64;

// RoPE (interleaved pairs, as ggml rope mode 0: theta = pos * theta_scale^i) on q and k of
// qkv [N][3C]; writes q as F16 [N][C] and k, v into the stream's KV ring at its step.
__global__ void
rope_kv_kernel(
    const float* qkv, int C, int H, int T, int n, const int* slots, const int64_t* done, __half* qh,
    __half* kv, size_t slot_stride, int ring, float theta_scale) {
    const size_t total = (size_t)n * T * H * (kHd / 2);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const int p = (int)(i % (kHd / 2));
        const int h = (int)((i / (kHd / 2)) % H);
        const size_t tok = i / ((size_t)(kHd / 2) * H);
        const int b = (int)(tok / T), t = (int)(tok % T);
        const int64_t pos = done[b] + t;
        const float theta = (float)pos * powf(theta_scale, (float)p);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float* row = qkv + tok * 3 * C + h * kHd + 2 * p;
        const float q0 = row[0], q1 = row[1], k0 = row[C], k1 = row[C + 1];
        *(__half2*)(qh + tok * C + h * kHd + 2 * p) =
            __floats2half2_rn(q0 * cs - q1 * sn, q0 * sn + q1 * cs);
        __half* kb = kv + (size_t)slots[b] * slot_stride +
                     ((size_t)h * ring + (size_t)(pos % ring)) * kHd + 2 * p;
        *(__half2*)kb = __floats2half2_rn(k0 * cs - k1 * sn, k0 * sn + k1 * cs);
        *(__half2*)(kb + (size_t)H * ring * kHd) = __floats2half2_rn(row[2 * C], row[2 * C + 1]);
    }
}

// Windowed attention, one block per (query tile of up to 64 steps, head, stream). Query step q
// sees key steps [q - ctx, q]; the tile's keys [q0 - ctx, q0 + QT) are read in place from the
// stream's ring into shared memory, S = Q K^T and O = P V run on tensor cores (F16 in, F32
// accumulate), softmax in F32. No mask tensor and no gather of the whole ring.
constexpr int kQT = 64, kLd = kHd + 8, kMaxPer = 12;  // keys per lane in the softmax: kp <= 384

size_t
attn_smem(int kp) {
    return (size_t)(kQT * kLd + 2 * kp * kLd) * sizeof(__half) +
           (size_t)kQT * (kp + 8) * sizeof(float);
}

__global__ void
__launch_bounds__(256) attn_kernel(
    const __half* qh, const __half* kv, size_t slot_stride, const int* slots, const int64_t* done,
    int T, int H, int C, int ring, int ctx, int kp, float scale, float* out) {
    using namespace nvcuda;
    extern __shared__ __align__(128) unsigned char smem[];
    __half* Qs = (__half*)smem;
    __half* Ks = Qs + kQT * kLd;
    __half* Vs = Ks + (size_t)kp * kLd;
    float* Sm = (float*)(Vs + (size_t)kp * kLd);
    const int SL = kp + 8;  // floats per score row; as F16 probabilities, 2 * SL halves
    const int b = blockIdx.z, h = blockIdx.y, t0 = blockIdx.x * kQT;
    const int QT = min(kQT, T - t0);  // multiple of 16
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int64_t q0 = done[b] + t0;
    const int64_t kbeg = q0 - ctx > 0 ? q0 - ctx : 0;
    const int nk = (int)(q0 + QT - kbeg), nkp = (nk + 15) / 16 * 16;
    const __half* Kg = kv + (size_t)slots[b] * slot_stride + (size_t)h * ring * kHd;
    const __half* Vg = Kg + (size_t)H * ring * kHd;
    const uint4 zero = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < kQT * (kHd / 8); i += blockDim.x) {
        const int r = i / (kHd / 8), c = i % (kHd / 8);
        *(uint4*)(Qs + r * kLd + c * 8) =
            r < QT ? *(const uint4*)(qh + (size_t)(b * T + t0 + r) * C + h * kHd + c * 8) : zero;
    }
    for (int i = tid; i < nkp * (kHd / 8); i += blockDim.x) {
        const int r = i / (kHd / 8), c = i % (kHd / 8);
        uint4 kk = zero, vv = zero;
        if (r < nk) {
            const size_t row = (size_t)((kbeg + r) % ring) * kHd + c * 8;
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
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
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
        const int64_t q = q0 + r;
        float v[kMaxPer];
        float m = -INFINITY;
#pragma unroll
        for (int u = 0; u < kMaxPer; ++u) {
            const int j = lane + 32 * u;
            float s = -INFINITY;
            if (j < nk) {
                const int64_t ks = kbeg + j;
                if (ks <= q && ks >= q - ctx)
                    s = Sm[r * SL + j] * scale;
            }
            v[u] = s;
            m = fmaxf(m, s);
        }
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float sum = 0.0f;
#pragma unroll
        for (int u = 0; u < kMaxPer; ++u) {
            v[u] = v[u] == -INFINITY ? 0.0f : __expf(v[u] - m);
            sum += v[u];
        }
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float inv = 1.0f / sum;
        __syncwarp();
        __half* P = (__half*)(Sm + r * SL);
#pragma unroll
        for (int u = 0; u < kMaxPer; ++u) {
            const int j = lane + 32 * u;
            if (j < nkp)
                P[j] = __float2half(v[u] * inv);
        }
    }
    __syncthreads();
    const __half* P = (const __half*)Sm;
    for (int tile = warp; tile < ntq * (kHd / 16); tile += 8) {
        const int ti = tile / (kHd / 16), td = tile % (kHd / 16);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int k = 0; k < ntk; ++k) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, P + (size_t)ti * 16 * 2 * SL + k * 16, 2 * SL);
            wmma::load_matrix_sync(fb, Vs + k * 16 * kLd + td * 16, kLd);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        wmma::store_matrix_sync(
            out + (size_t)(b * T + t0 + ti * 16) * C + h * kHd + td * 16, acc, C,
            wmma::mem_row_major);
    }
}

// GEMM widths (tokens or frames) are rounded up to these buckets, and every bucket is run once at
// startup: cuBLAS picks (and lazily loads) a kernel per problem shape, and loading one mid-run
// stalls the device for milliseconds. Padded columns are computed and ignored.
int
gemm_bucket(int n) {
    return n <= 1024 ? (n + 63) / 64 * 64 : (n + 255) / 256 * 256;
}

int
grid_for(size_t total, int threads = 256) {
    return (int)std::min<size_t>((total + threads - 1) / threads, 65535);
}

std::vector<float>
host_f32(const ggml_tensor* t) {
    if (t->type != GGML_TYPE_F32)
        throw std::runtime_error("phonon Mimi CUDA: expected F32 decoder weights");
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

struct Conv {
    __half* W = nullptr;  // [Coutp][K * Cin]
    float* b = nullptr;
    int cin = 0, cout = 0, k = 1, coutp = 0;
};

class Impl final : public MimiSeanetCuda {
   public:
    Impl(const Model& m, int n_slots, int max_steps, bool transformer)
        : n_slots_(n_slots), max_steps_(max_steps) {
        // The destructor does not run when the constructor throws: release what was created, so
        // the ggml fallback does not allocate next to it.
        try {
            init(m, transformer);
        }
        catch (...) {
            release();
            throw;
        }
    }

    ~Impl() override { release(); }

   private:
    void init(const Model& m, bool transformer) {
        const int max_steps = max_steps_, n_slots = n_slots_;
        const Weights& w = m.weights();
        const Hparams& h = m.hparams();
        C_ = w.dec_init.cin;  // the SEANet's input width (decoder_dimension)
        MIMI_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        init_ = conv(w.dec_init.w, w.dec_init.b, w.dec_init.cin, w.dec_init.cout, w.dec_init.k);
        for (const SeanetStage& st : w.dec_stages) {
            Stage s;
            s.stride = st.up.stride;
            s.cout = st.up.cout;
            // [Cin, 2 s Cout] -> one k = 1 GEMM with 2 s Cout outputs; bias added in overlap-add.
            s.up = conv(st.up.w, nullptr, st.up.cin, 2 * st.up.stride * st.up.cout, 1);
            s.up_b = upload(host_f32(st.up.b));
            s.r1 = conv(st.r1.w, st.r1.b, st.r1.cin, st.r1.cout, st.r1.k);
            s.r2 = conv(st.r2.w, st.r2.b, st.r2.cin, st.r2.cout, st.r2.k);
            if (s.r2.k != 1 || s.r2.cout != s.cout || s.r1.cin != s.cout)
                throw std::runtime_error("phonon Mimi CUDA: stage layout");
            stages_.push_back(s);
        }
        const ConvW& df = w.dec_final;
        if (df.cout != 1 || (df.cin != 64 && df.cin != 32) || df.k != 3)
            throw std::runtime_error("phonon Mimi CUDA: final conv layout");
        final_cin_ = df.cin;
        final_w_ = upload(host_f32(df.w));  // [cin, 1, K]: tap k at k * cin
        final_b_ = host_f32(df.b)[0];
        // Buffers sized for every slot at the longest call.
        size_t z = 0, x = 0, xr = 0, r = 0, e = 0;
        int T = max_steps;
        e = std::max(e, (size_t)T * init_.cout);
        for (const Stage& s : stages_) {
            z = std::max(z, (size_t)T * s.up.cout);
            T *= s.stride;
            x = std::max(x, (size_t)T * s.cout);
            xr = std::max(xr, (size_t)(T + s.r1.k - 1) * s.cout);
            r = std::max(r, (size_t)T * s.r1.cout);
            e = std::max(e, (size_t)T * s.cout);
        }
        xr = std::max(xr, (size_t)(T + df.k - 1) * df.cin);
        out_steps_ = T / max_steps;
        const size_t S = n_slots;
        xp0_ = alloc_h(S * (max_steps + init_.k - 1) * init_.cin);
        z_ = alloc_h(S * z);
        x_ = alloc_h(S * x);
        xr_ = alloc_h(S * xr);
        r_ = alloc_h(S * r);
        e_ = alloc_h(S * e);
        pcm_ = alloc_f(S * T);
        slots_dev_ = (int*)alloc_bytes(S * sizeof(int));
        MIMI_CUDA_CHECK(cudaMallocHost(&slots_host_, S * sizeof(int)));
        // Step counts: decode() takes up to S streams; fill_mask() takes the ggml graph's padded
        // batch (MimiDecoder::batch_bucket: a power of two up to 8, then a multiple of 8).
        done_cap_ = std::max<size_t>({S + 1, 8, (S + 7) / 8 * 8});
        done_dev_ = (int64_t*)alloc_bytes(done_cap_ * sizeof(int64_t));
        MIMI_CUDA_CHECK(cudaMallocHost(&done_host_, done_cap_ * sizeof(int64_t)));
        // Per-slot state: conv histories (K-1 steps) and transposed-conv carries.
        hist_init_ = arena((size_t)(init_.k - 1) * init_.cin);
        for (Stage& s : stages_) {
            s.carry = arena((size_t)s.stride * s.cout);
            s.hist = arena((size_t)(s.r1.k - 1) * s.cout);
        }
        hist_final_ = arena((size_t)(df.k - 1) * df.cin);
        MIMI_CUDA_CHECK(cudaFuncSetAttribute(
            conv_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kConvSmem));
        {
            const Stage& ls = stages_.back();
            const char* e = std::getenv("PHONON_SEANET_FUSE");
            fuse_ = !(e && *e == '0') && ls.stride == 4 && ls.cout == kFC && ls.r1.cout == kFR &&
                    ls.r1.k == 3 && ls.r2.cin == kFR && (max_steps_ * out_steps_) % kFL == 0;
            // Opt-in: on H100 the folded up conv is no faster (each block re-stages the 128 KB of
            // up conv weights, which costs about what the Z round trip through HBM saved).
            fuse_up_ =
                fuse_ && e && *e == '2' && ls.up.cin == kFUpIn && ls.up.k == 1 && ls.up.cout == kFZ;
            if (fuse_) {
                hin_ = alloc_h((size_t)n_slots_ * kFHin);
                MIMI_CUDA_CHECK(cudaFuncSetAttribute(
                    seanet_tail_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                    (int)kFusedSmem));
                MIMI_CUDA_CHECK(cudaFuncSetAttribute(
                    seanet_tail_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                    (int)kFusedSmem));
            }
        }
        if (transformer)
            init_transformer(m);
        MIMI_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // Frees everything this object holds; also safe on a partly constructed one.
    void release() noexcept {
        if (stream_)
            cudaStreamSynchronize(stream_);
        if (cublas_)
            cublasDestroy(cublas_);
        cublas_ = nullptr;
        if (lat_host_)
            cudaFreeHost(lat_host_);
        lat_host_ = nullptr;
        for (void* p : owned_) cudaFree(p);
        owned_.clear();
        if (slots_host_)
            cudaFreeHost(slots_host_);
        slots_host_ = nullptr;
        if (done_host_)
            cudaFreeHost(done_host_);
        done_host_ = nullptr;
        if (stream_)
            cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }

   public:
    void reset(int slot) override {
        for (const auto& [p, per] : arenas_) {
            MIMI_CUDA_CHECK(
                cudaMemsetAsync(p + (size_t)slot * per, 0, per * sizeof(__half), stream_));
        }
        for (const auto& [p, per] : arenas_f32_) {
            MIMI_CUDA_CHECK(
                cudaMemsetAsync(p + (size_t)slot * per, 0, per * sizeof(float), stream_));
        }
    }
    void reset_all() override {
        for (const auto& [p, per] : arenas_) {
            MIMI_CUDA_CHECK(
                cudaMemsetAsync(p, 0, (size_t)n_slots_ * per * sizeof(__half), stream_));
        }
        for (const auto& [p, per] : arenas_f32_) {
            MIMI_CUDA_CHECK(cudaMemsetAsync(p, 0, (size_t)n_slots_ * per * sizeof(float), stream_));
        }
        MIMI_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    void run(int n, const int* slots, const float* xin, int steps, float* pcm) override {
        if (n <= 0 || n > n_slots_ || steps <= 0 || steps > max_steps_)
            throw std::runtime_error("phonon Mimi CUDA: bad call");
        std::copy(slots, slots + n, slots_host_);
        MIMI_CUDA_CHECK(cudaMemcpyAsync(
            slots_dev_, slots_host_, n * sizeof(int), cudaMemcpyHostToDevice, stream_));
        seanet(n, xin, steps, pcm);
    }

    bool has_transformer() const override { return cublas_ != nullptr; }

    void decode(
        int n, const int* slots, const float* latents, int frames, const int64_t* done,
        float* pcm) override {
        const int T = frames * S_;
        if (!cublas_ || n <= 0 || n > n_slots_ || frames <= 0 || T > max_steps_)
            throw std::runtime_error("phonon Mimi CUDA: bad call");
        std::copy(slots, slots + n, slots_host_);
        std::copy(done, done + n, done_host_);
        const size_t nf = (size_t)n * frames, N = (size_t)n * T;
        std::copy(latents, latents + nf * ldim_, lat_host_);
        MIMI_CUDA_CHECK(cudaMemcpyAsync(
            slots_dev_, slots_host_, n * sizeof(int), cudaMemcpyHostToDevice, stream_));
        MIMI_CUDA_CHECK(cudaMemcpyAsync(
            done_dev_, done_host_, n * sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
        MIMI_CUDA_CHECK(cudaMemcpyAsync(
            lat_dev_, lat_host_, nf * ldim_ * sizeof(float), cudaMemcpyHostToDevice, stream_));
        // Latent -> C, then the depthwise transposed-conv upsample to T = frames * S steps.
        const int nfp = gemm_bucket((int)nf), Np = gemm_bucket((int)N);
        sgemm(qproj_w_, ldim_, C_, lat_dev_, nfp, xq_, 0.0f);
        upsample_kernel<<<grid_for(N * C_), 256, 0, stream_>>>(
            xq_, qproj_b_, up_w_, up_carry_, slots_dev_, C_, S_, frames, n, xt_);
        upsample_carry_kernel<<<grid_for((size_t)n * S_ * C_), 256, 0, stream_>>>(
            xq_, qproj_b_, up_w_, up_carry_, slots_dev_, C_, S_, frames, n);
        const float scale = 1.0f / std::sqrt((float)kHd);
        const size_t slot_stride = (size_t)layers_.size() * 2 * H_ * ring_ * kHd;
        for (size_t l = 0; l < layers_.size(); ++l) {
            const Layer& L = layers_[l];
            __half* kv = kv_ + l * 2 * H_ * ring_ * kHd;
            layer_norm_kernel<<<(unsigned)((N + 7) / 8), 256, 0, stream_>>>(
                xt_, L.ln1_w, L.ln1_b, y_, C_, (int)N, 1e-5f);
            sgemm(L.qkv, C_, 3 * C_, y_, Np, big_, 0.0f);
            rope_kv_kernel<<<grid_for(N * H_ * (kHd / 2)), 256, 0, stream_>>>(
                big_, C_, H_, T, n, slots_dev_, done_dev_, qh_, kv, slot_stride, ring_,
                theta_scale_);
            attn_kernel<<<dim3((T + kQT - 1) / kQT, H_, n), 256, attn_smem_, stream_>>>(
                qh_, kv, slot_stride, slots_dev_, done_dev_, T, H_, C_, ring_, ctx_, kp_, scale,
                y_);
            sgemm(L.out, C_, C_, y_, Np, xt_, 1.0f);  // x += ls1 * (W_out a), ls1 folded into W_out
            layer_norm_kernel<<<(unsigned)((N + 7) / 8), 256, 0, stream_>>>(
                xt_, L.ln2_w, L.ln2_b, y_, C_, (int)N, 1e-5f);
            sgemm(L.ff1, C_, ff_, y_, Np, big_, 0.0f);
            gelu_erf_kernel<<<grid_for(N * ff_), 256, 0, stream_>>>(big_, N * ff_);
            sgemm(L.ff2, ff_, C_, big_, Np, xt_, 1.0f);  // x += ls2 * (W_ff2 h), ls2 folded in
        }
        MIMI_CUDA_CHECK(cudaGetLastError());
        seanet(n, xt_, T, pcm);
    }

    // SEANet over the transformer output xin (device F32 [n * steps][C]); slots_dev_ is set.
    void seanet(int n, const float* xin, int steps, float* pcm) {
        int T = steps;
        // dec_init over [history | transformer output], ELU into the first up-conv input.
        const int H0 = init_.k - 1, Tp0 = H0 + T;
        const size_t tot0 = (size_t)n * T * C_;
        pack_input_kernel<<<grid_for(tot0), 256, 0, stream_>>>(xin, xp0_, C_, T, H0, tot0);
        gather_hist_kernel<<<grid_for((size_t)n * H0 * C_), 256, 0, stream_>>>(
            xp0_, hist_init_, slots_dev_, H0, C_, Tp0, n);
        scatter_hist_kernel<<<grid_for((size_t)n * H0 * C_), 256, 0, stream_>>>(
            hist_init_, xp0_, slots_dev_, H0, C_, Tp0, n);
        gemm(init_, xp0_, Tp0, T, n, nullptr, nullptr, e_, 0);
        for (size_t si = 0; si < stages_.size(); ++si) {
            const Stage& s = stages_[si];
            const int h = s.stride * s.cout, sT = s.stride * T;
            const bool fused = fuse_ && si + 1 == stages_.size() && sT % kFL == 0;
            const bool up_in = fused && fuse_up_;
            // Up conv: Z = W e (no bias), then overlap-add with the carry.
            if (!up_in)
                gemm(s.up, e_, T, T, n, nullptr, z_, nullptr, 0);
            if (fused) {
                // The whole last stage and the final conv in one kernel (seanet_tail_kernel).
                gather_fused_hist_kernel<<<grid_for((size_t)n * kFHin), 256, 0, stream_>>>(
                    hin_, s.hist, hist_final_, s.carry, slots_dev_, n);
                FusedArgs fa;
                fa.Z = z_;
                fa.E = e_;
                fa.Wup = s.up.W;
                fa.carry = s.carry;
                fa.slots = slots_dev_;
                fa.up_b = s.up_b;
                fa.W1 = s.r1.W;
                fa.b1 = s.r1.b;
                fa.W2 = s.r2.W;
                fa.b2 = s.r2.b;
                fa.wf = final_w_;
                fa.bf = final_b_;
                fa.hin = hin_;
                fa.hist_r1 = s.hist;
                fa.hist_final = hist_final_;
                fa.T1 = T;
                fa.T = sT;
                fa.pcm = pcm_;
                // PHONON_SEANET_CHECK=1: also run the unfused kernels from the same state and
                // report the first difference (debug).
                static const bool check = [] {
                    const char* e = std::getenv("PHONON_SEANET_CHECK");
                    return e && *e == '1';
                }();
                const size_t per_c = (size_t)n_slots_ * h, per_h = (size_t)n_slots_ * 2 * kFC;
                __half* const state[3] = {s.carry, s.hist, hist_final_};
                const size_t sizes[3] = {per_c, per_h, per_h};
                if (check) {
                    if (chk_.empty())
                        for (size_t i = 0; i < 6; ++i)
                            chk_.push_back(alloc_h(i % 3 ? per_h : per_c));
                    for (size_t i = 0; i < 3; ++i)
                        MIMI_CUDA_CHECK(cudaMemcpyAsync(
                            chk_[i], state[i], sizes[i] * 2, cudaMemcpyDeviceToDevice, stream_));
                }
                if (up_in) {
                    seanet_tail_kernel<true><<<n*(sT / kFL), 256, kFusedSmem, stream_>>>(fa);
                } else {
                    seanet_tail_kernel<false><<<n*(sT / kFL), 256, kFusedSmem, stream_>>>(fa);
                    save_carry_kernel<<<grid_for((size_t)n * h), 256, 0, stream_>>>(
                        s.carry, z_, slots_dev_, h, T, n);
                }
                MIMI_CUDA_CHECK(cudaGetLastError());
                if (!check) {
                    MIMI_CUDA_CHECK(cudaMemcpyAsync(
                        pcm, pcm_, (size_t)n * sT * sizeof(float), cudaMemcpyDeviceToHost,
                        stream_));
                    MIMI_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    return;
                }
                chk_pcm_.resize((size_t)n * sT);
                MIMI_CUDA_CHECK(cudaMemcpyAsync(
                    chk_pcm_.data(), pcm_, chk_pcm_.size() * 4, cudaMemcpyDeviceToHost, stream_));
                for (size_t i = 0; i < 3; ++i) {  // fused state -> chk_[3+i]; restore the old
                    MIMI_CUDA_CHECK(cudaMemcpyAsync(
                        chk_[3 + i], state[i], sizes[i] * 2, cudaMemcpyDeviceToDevice, stream_));
                    MIMI_CUDA_CHECK(cudaMemcpyAsync(
                        state[i], chk_[i], sizes[i] * 2, cudaMemcpyDeviceToDevice, stream_));
                }
                if (up_in)  // the unfused path needs Z
                    gemm(s.up, e_, T, T, n, nullptr, z_, nullptr, 0);
                chk_pending_ = true;
                chk_n_ = n;
                chk_T_ = sT;
                chk_T1_ = T;
                // fall through: the unfused kernels, compared at the end of seanet()
            }
            const int Hr = s.r1.k - 1;
            if (fuse_ && s.cout % 8 == 0) {  // PHONON_SEANET_FUSE also selects the 16-byte form
                overlap_add_v8_kernel<<<grid_for((size_t)n * T * (h / 8)), 256, 0, stream_>>>(
                    z_, s.carry, slots_dev_, s.up_b, s.cout, h, T, n, x_, xr_, Hr);
            } else {
                overlap_add_kernel<<<std::min(n * T, 65535), 256, 0, stream_>>>(
                    z_, s.carry, slots_dev_, s.up_b, s.cout, h, T, n, x_, xr_, Hr);
            }
            save_carry_kernel<<<grid_for((size_t)n * h), 256, 0, stream_>>>(
                s.carry, z_, slots_dev_, h, T, n);
            gather_hist_kernel<<<grid_for((size_t)n * Hr * s.cout), 256, 0, stream_>>>(
                xr_, s.hist, slots_dev_, Hr, s.cout, Hr + sT, n);
            scatter_hist_kernel<<<grid_for((size_t)n * Hr * s.cout), 256, 0, stream_>>>(
                s.hist, xr_, slots_dev_, Hr, s.cout, Hr + sT, n);
            T = sT;
            // Residual: r = r2(ELU(r1(ELU(x)))); x += r; ELU(x) feeds the next stage (or the last
            // conv).
            gemm(s.r1, xr_, Hr + T, T, n, nullptr, nullptr, r_, 0);
            const bool last = si + 1 == stages_.size();
            const int Hn = last ? 2 : 0;
            gemm(s.r2, r_, T, T, n, x_, x_, last ? xr_ : e_, Hn);
        }
        // Last conv over [history | ELU(x)] (xr_ now holds that window).
        const int Hf = 2;
        const int Cf = final_cin_;
        gather_hist_kernel<<<grid_for((size_t)n * Hf * Cf), 256, 0, stream_>>>(
            xr_, hist_final_, slots_dev_, Hf, Cf, Hf + T, n);
        scatter_hist_kernel<<<grid_for((size_t)n * Hf * Cf), 256, 0, stream_>>>(
            hist_final_, xr_, slots_dev_, Hf, Cf, Hf + T, n);
        const int fblocks = std::min(n * ((T + 255) / 256), 65535);
        if (Cf == 64)
            final_conv_kernel<64, 3>
                <<<fblocks, 256, 0, stream_>>>(xr_, final_w_, final_b_, T, n, pcm_);
        else
            final_conv_kernel<32, 3>
                <<<fblocks, 256, 0, stream_>>>(xr_, final_w_, final_b_, T, n, pcm_);
        MIMI_CUDA_CHECK(cudaGetLastError());
        MIMI_CUDA_CHECK(cudaMemcpyAsync(
            pcm, pcm_, (size_t)n * T * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        MIMI_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (chk_pending_) {
            chk_pending_ = false;
            ++chk_calls_;
            const Stage& ls = stages_.back();
            const size_t per_c = (size_t)n_slots_ * ls.stride * ls.cout,
                         per_h = (size_t)n_slots_ * 2 * kFC;
            const char* names[3] = {"carry", "hist_r1", "hist_final"};
            const __half* now[3] = {ls.carry, ls.hist, hist_final_};
            int bad_state = -1;
            for (int i = 0; i < 3 && bad_state < 0; ++i) {
                const size_t sz = i ? per_h : per_c;
                std::vector<uint16_t> u(sz), f(sz);
                MIMI_CUDA_CHECK(cudaMemcpy(u.data(), now[i], sz * 2, cudaMemcpyDeviceToHost));
                MIMI_CUDA_CHECK(cudaMemcpy(f.data(), chk_[3 + i], sz * 2, cudaMemcpyDeviceToHost));
                if (u != f) {
                    bad_state = i;
                    for (size_t j = 0; j < sz; ++j)
                        if (u[j] != f[j]) {
                            std::fprintf(
                                stderr, "SEANET_CHECK call %d: state %s differs at %zu\n",
                                chk_calls_, names[i], j);
                            break;
                        }
                }
            }
            for (size_t i = 0; i < chk_pcm_.size(); ++i) {
                if (std::memcmp(&chk_pcm_[i], pcm + i, 4) != 0) {
                    std::fprintf(
                        stderr,
                        "SEANET_CHECK call %d: n %d T1 %d T %d: pcm differs at stream %zu step %zu "
                        "(tile %zu, offset %zu): fused %.9g unfused %.9g\n",
                        chk_calls_, chk_n_, chk_T1_, chk_T_, i / chk_T_, i % chk_T_,
                        (i % chk_T_) / kFL, (i % chk_T_) % kFL, chk_pcm_[i], pcm[i]);
                    ++chk_bad_;
                    break;
                }
            }
            if (chk_calls_ == 1 || chk_calls_ % 200 == 0)
                std::fprintf(
                    stderr, "SEANET_CHECK: %d calls, %d with pcm differences\n", chk_calls_,
                    chk_bad_);
            // Keep the unfused state (as the unfused run would).
        }
    }

    void fill_mask(void* mask, int ring, int steps, int B, const int64_t* done, int ctx) override {
        if (B <= 0 || (size_t)B > done_cap_)
            throw std::runtime_error("phonon Mimi CUDA: mask batch out of range");
        std::copy(done, done + B, done_host_);
        MIMI_CUDA_CHECK(cudaMemcpyAsync(
            done_dev_, done_host_, B * sizeof(int64_t), cudaMemcpyHostToDevice, stream_));
        mask_kernel<<<grid_for((size_t)B * steps * ring), 256, 0, stream_>>>(
            (__half*)mask, ring, steps, B, done_dev_, ctx);
        MIMI_CUDA_CHECK(cudaGetLastError());
        MIMI_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    size_t device_bytes() const override { return bytes_; }

   private:
    struct Layer {
        float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
        float *qkv, *out, *ff1, *ff2;  // ggml layout [out][in]; out and ff2 scaled by ls1 / ls2
    };

    void init_transformer(const Model& m) {
        const Hparams& h = m.hparams();
        const Weights& w = m.weights();
        H_ = h.tf_heads;
        S_ = h.upsample_stride;
        ldim_ = h.ldim;
        ctx_ = h.tf_context;
        // No input/output projections: the transformer, the codec and the SEANet share one width.
        if (C_ != H_ * kHd || h.mimi_dim != C_ || h.tf_dim != C_ || max_steps_ % 16 ||
            max_steps_ % S_)
            throw std::runtime_error("phonon Mimi CUDA: transformer layout");
        // A query tile's keys: ctx before its first query plus the tile; the ring keeps the window
        // and the current call's steps.
        kp_ = (ctx_ + std::min(kQT, max_steps_) + 15) / 16 * 16;
        ring_ = (ctx_ + max_steps_ + 15) / 16 * 16;
        attn_smem_ = attn_smem(kp_);
        if (kp_ > 32 * kMaxPer || attn_smem_ > 227 * 1024)
            throw std::runtime_error("phonon Mimi CUDA: attention context too long");
        MIMI_CUDA_CHECK(cudaFuncSetAttribute(
            attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)attn_smem_));
        theta_scale_ = std::pow(h.tf_max_period, -2.0f / kHd);
        auto need = [](const ggml_tensor* t, int64_t a, int64_t b) {
            if (!t || t->ne[0] != a || t->ne[1] != b)
                throw std::runtime_error("phonon Mimi CUDA: transformer weight shape");
        };
        need(w.mm_qproj_w, ldim_, C_);
        need(w.mm_up_w, C_, 2 * S_);
        qproj_w_ = upload(host_f32(w.mm_qproj_w));
        qproj_b_ = upload(host_f32(w.mm_qproj_b));
        up_w_ = upload(host_f32(w.mm_up_w));
        for (const TfLayer& t : w.mm_tf) {
            ff_ = (int)t.ff1->ne[1];
            need(t.qkv, C_, 3 * C_);
            need(t.out, C_, C_);
            need(t.ff1, C_, ff_);
            need(t.ff2, ff_, C_);
            auto scaled = [&](const ggml_tensor* wt, const ggml_tensor* ls, int in, int outc) {
                std::vector<float> v = host_f32(wt);
                const std::vector<float> s = host_f32(ls);
                if ((int)s.size() != outc)
                    throw std::runtime_error("phonon Mimi CUDA: layer scale shape");
                for (int o = 0; o < outc; ++o)
                    for (int i = 0; i < in; ++i) v[(size_t)o * in + i] *= s[o];
                return upload(v);
            };
            Layer L;
            L.ln1_w = upload(host_f32(t.ln1_w));
            L.ln1_b = upload(host_f32(t.ln1_b));
            L.ln2_w = upload(host_f32(t.ln2_w));
            L.ln2_b = upload(host_f32(t.ln2_b));
            L.qkv = upload(host_f32(t.qkv));
            L.out = scaled(t.out, t.ls1, C_, C_);
            L.ff1 = upload(host_f32(t.ff1));
            L.ff2 = scaled(t.ff2, t.ls2, ff_, C_);
            layers_.push_back(L);
        }
        const size_t S = n_slots_, N = gemm_bucket((int)(S * max_steps_)),
                     nf = gemm_bucket((int)(S * (max_steps_ / S_)));
        MIMI_CUDA_CHECK(cudaMallocHost(&lat_host_, nf * ldim_ * sizeof(float)));
        lat_dev_ = alloc_f(nf * ldim_);
        xq_ = alloc_f(nf * C_);
        xt_ = alloc_f(N * C_);
        y_ = alloc_f(N * C_);
        big_ = alloc_f(N * std::max(3 * C_, ff_));
        qh_ = alloc_h(N * C_);
        kv_ = alloc_h(S * layers_.size() * 2 * H_ * ring_ * kHd);
        MIMI_CUDA_CHECK(
            cudaMemset(kv_, 0, S * layers_.size() * 2 * H_ * ring_ * kHd * sizeof(__half)));
        up_carry_ = alloc_f(S * S_ * C_);
        MIMI_CUDA_CHECK(cudaMemset(up_carry_, 0, S * S_ * C_ * sizeof(float)));
        arenas_f32_.emplace_back(up_carry_, (size_t)S_ * C_);
        MIMI_CUBLAS_CHECK(cublasCreate(&cublas_));
        MIMI_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
        MIMI_CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_TF32_TENSOR_OP_MATH));
        // Zeroed so padded columns stay finite; then load every GEMM kernel the buckets use.
        for (auto [p, n] :
             {std::pair<float*, size_t>{lat_dev_, nf * ldim_},
              {xq_, nf * C_},
              {xt_, N * C_},
              {y_, N * C_},
              {big_, N * std::max(3 * C_, ff_)}}) {
            MIMI_CUDA_CHECK(cudaMemsetAsync(p, 0, n * sizeof(float), stream_));
        }
        for (int b = gemm_bucket(1); b <= (int)nf; b = gemm_bucket(b + 1))
            sgemm(qproj_w_, ldim_, C_, lat_dev_, b, xq_, 0.0f);
        const Layer& L = layers_[0];
        for (int b = gemm_bucket(1); b <= (int)N; b = gemm_bucket(b + 1)) {
            sgemm(L.qkv, C_, 3 * C_, y_, b, big_, 0.0f);
            sgemm(L.out, C_, C_, y_, b, xt_, 1.0f);
            sgemm(L.ff1, C_, ff_, y_, b, big_, 0.0f);
            sgemm(L.ff2, ff_, C_, big_, b, xt_, 1.0f);
        }
        MIMI_CUDA_CHECK(cudaStreamSynchronize(stream_));
        // xt_ only holds warm-up sums; every decode rewrites it before use.
    }

    // Y [N][out] (= beta * Y +) W x for W in ggml layout [out][in] (column-major [in x out]).
    void sgemm(const float* W, int in, int out, const float* X, int N, float* Y, float beta) {
        const float alpha = 1.0f;
        MIMI_CUBLAS_CHECK(cublasSgemm(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N, out, N, in, &alpha, W, in, X, in, &beta, Y, out));
    }

    struct Stage {
        int stride = 1, cout = 0;
        Conv up, r1, r2;
        float* up_b = nullptr;
        __half* carry = nullptr;
        __half* hist = nullptr;
    };

    // Note: the r1/r2 history windows hold the conv inputs as the ggml graph does (ELU'd values).
    void gemm(
        const Conv& c, const __half* X, int Tp, int T, int n, __half* resid, __half* out,
        __half* out_elu, int Hn) {
        ConvArgs a;
        a.W = c.W;
        a.KC = c.k * c.cin;
        a.Cout = c.cout;
        a.X = X;
        a.Cin = c.cin;
        a.Tp = Tp;
        a.T = T;
        a.N = n * T;
        a.bias = c.b;
        a.resid = resid;
        a.out = out;
        a.out_elu = out_elu;
        a.Hn = Hn;
        const dim3 grid(c.coutp / kBM, (a.N + kBN - 1) / kBN);
        conv_gemm_kernel<<<grid, kThreads, kConvSmem, stream_>>>(a);
    }

    Conv conv(const ggml_tensor* w, const ggml_tensor* b, int cin, int cout, int k) {
        if (cin % 8 || (k * cin) % 16)
            throw std::runtime_error("phonon Mimi CUDA: conv shape");
        const std::vector<float> wf = host_f32(w);  // [cin, cout, k]
        Conv c;
        c.cin = cin;
        c.cout = cout;
        c.k = k;
        c.coutp = (cout + kBM - 1) / kBM * kBM;
        const int KC = k * cin;
        std::vector<__half> p((size_t)c.coutp * KC, __float2half(0.0f));
        for (int o = 0; o < cout; ++o)
            for (int t = 0; t < k; ++t)
                for (int i = 0; i < cin; ++i)
                    p[(size_t)o * KC + t * cin + i] =
                        __float2half(wf[i + (size_t)cin * o + (size_t)cin * cout * t]);
        c.W = (__half*)alloc_bytes(p.size() * sizeof(__half));
        MIMI_CUDA_CHECK(
            cudaMemcpy(c.W, p.data(), p.size() * sizeof(__half), cudaMemcpyHostToDevice));
        if (b)
            c.b = upload(host_f32(b));
        return c;
    }
    float* upload(const std::vector<float>& v) {
        float* d = (float*)alloc_bytes(v.size() * sizeof(float));
        MIMI_CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        return d;
    }
    void* alloc_bytes(size_t n) {
        void* p = nullptr;
        MIMI_CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 16)));
        owned_.push_back(p);
        bytes_ += n;
        return p;
    }
    __half* alloc_h(size_t n) { return (__half*)alloc_bytes(n * sizeof(__half)); }
    float* alloc_f(size_t n) { return (float*)alloc_bytes(n * sizeof(float)); }
    __half* arena(size_t per) {
        __half* p = alloc_h((size_t)n_slots_ * per);
        MIMI_CUDA_CHECK(cudaMemset(p, 0, (size_t)n_slots_ * per * sizeof(__half)));
        arenas_.emplace_back(p, per);
        return p;
    }

    int n_slots_ = 0, max_steps_ = 0, C_ = 0, out_steps_ = 0;
    bool fuse_ = false;     // last stage + final conv in seanet_tail_kernel
    bool fuse_up_ = false;  // ... with the stage's up conv folded in (PHONON_SEANET_FUSE=2)
    __half* hin_ = nullptr;
    std::vector<__half*> chk_;  // PHONON_SEANET_CHECK state copies
    std::vector<float> chk_pcm_;
    bool chk_pending_ = false;
    int chk_n_ = 0, chk_T_ = 0, chk_T1_ = 0, chk_calls_ = 0, chk_bad_ = 0;
    cudaStream_t stream_ = nullptr;
    Conv init_;
    std::vector<Stage> stages_;
    float* final_w_ = nullptr;
    float final_b_ = 0.0f;
    int final_cin_ = 64;  // final conv input channels (64: 31m/40m, 32: the small decoders)
    __half *xp0_ = nullptr, *z_ = nullptr, *x_ = nullptr, *xr_ = nullptr, *r_ = nullptr,
           *e_ = nullptr;
    __half *hist_init_ = nullptr, *hist_final_ = nullptr;
    float* pcm_ = nullptr;
    int* slots_dev_ = nullptr;
    int* slots_host_ = nullptr;
    int64_t* done_dev_ = nullptr;
    int64_t* done_host_ = nullptr;
    size_t done_cap_ = 0;  // entries of done_dev_ / done_host_
    std::vector<void*> owned_;
    std::vector<std::pair<__half*, size_t>> arenas_;
    std::vector<std::pair<float*, size_t>> arenas_f32_;
    size_t bytes_ = 0;
    // Transformer (null cublas_ when the ggml graph runs it).
    cublasHandle_t cublas_ = nullptr;
    int H_ = 0, S_ = 1, ldim_ = 0, ctx_ = 0, ff_ = 0, kp_ = 0, ring_ = 0;
    size_t attn_smem_ = 0;
    float theta_scale_ = 1.0f;
    float *qproj_w_ = nullptr, *qproj_b_ = nullptr, *up_w_ = nullptr, *up_carry_ = nullptr;
    std::vector<Layer> layers_;
    float* lat_host_ = nullptr;
    float *lat_dev_ = nullptr, *xq_ = nullptr, *xt_ = nullptr, *y_ = nullptr, *big_ = nullptr;
    __half *qh_ = nullptr, *kv_ = nullptr;
};

}  // namespace

std::unique_ptr<MimiSeanetCuda>
MimiSeanetCuda::create(const Model& model, int n_slots, int max_steps, bool transformer) {
    try {
        return std::make_unique<Impl>(model, n_slots, max_steps, transformer);
    }
    catch (const std::exception& e) {
        std::fprintf(
            stderr, "phonon: CUDA Mimi decoder unavailable (%s); using the ggml graph\n", e.what());
        return nullptr;
    }
}

}  // namespace nemo_speech::tts::phonon
