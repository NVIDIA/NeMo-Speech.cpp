// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Batch-invariant matrix product (matmul_bi in custom_ops.h).
//
// dst[r, c] = sum_k src0[k, r] * src1[k, c] for the columns c of src1 (all of ne11 * ne12 * ne13,
// flattened). A block stages the F32 inputs of a group of G columns in shared memory and reads
// every weight once for all of them. Each (row, column) dot product is split over `lanes` lanes
// (set by the row length only), each lane walks a fixed index sequence with explicitly rounded
// multiply-adds, and the lane partials are combined by a fixed shuffle tree. Neither G, nor the
// number of rows a warp computes in turn, nor the column count changes that sequence, so a
// column's output does not depend on the batch. Activations stay F32 (no q8_1 quantization).
//
// The op takes a per-column prologue while staging (LayerNorm,
// then an adaLN modulation) and an epilogue (bias, activation, gate, residual). Both are
// per-column too, and the prologue and epilogue kinds are template parameters (runtime branches
// in the unrolled column loop cost occupancy).
//
// GEMM form (kMatMulBiGemm, for many columns such as a prefill):
// tensor-core tiles of 64 columns x 64 rows, F16 inputs with F32 accumulation, Q8_0 weights.
// The K range is split into a number of parts fixed by the weight shape (never by the column
// count), summed in part order: on Hopper and later through distributed shared memory within a
// thread-block cluster (the parts of a tile), elsewhere by a second kernel over a partials buffer;
// both give the same result. A column's tile arithmetic does not involve the other columns of the
// tile, so this form is batch-invariant too. It rounds activations to F16, so it differs
// (slightly) from the GEMV form. It takes every prologue and epilogue the GEMV form takes.
#include <cooperative_groups.h>
#include <mma.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>

#include "cuda_common.cuh"
#include "custom_ops.h"

#define GGML_MMV_BI_TC 1

namespace nemo_speech::kernels {

// Prologue and epilogue fused into the product (all optional):
//   x'[k, c] = src1[k, c], or with ln: LayerNorm(src1[:, c])[k] * ln_w[k] + ln_b[k],
//              then with mod_scale: x'[k, c] * mod_scale[k, c] + mod_shift[k, c];
//   v[r, c]  = sum_k src0[k, r] * x'[k, c] (+ bias[r]), then act(v) or * gate[r, c], then + res[r,
//   c].
struct ggml_cuda_mmv_bi_fusion {
    bool ln = false;
    const ggml_tensor* ln_w = nullptr;  // F32 [ne00], may be null
    const ggml_tensor* ln_b = nullptr;  // F32 [ne00], may be null
    float eps = 0.0f;
    const ggml_tensor* mod_scale = nullptr;  // F32, src1's shape (needs ln)
    const ggml_tensor* mod_shift = nullptr;  // F32, src1's shape (with mod_scale)
    const ggml_tensor* bias = nullptr;       // F32 [ne01]
    int act = -1;                            // ggml_unary_op: GELU_ERF or SILU, -1 none
    const ggml_tensor* gate = nullptr;       // F32, dst's shape (with bias and res)
    const ggml_tensor* res = nullptr;        // F32, dst's shape
    bool gemm = false;                       // the GEMM form
};

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxGroup = 8;
// The group's input vectors (dynamic shared memory). Without an opt-in, static and dynamic shared
// memory together must fit in 48 KB, and the prologue's reduction holds 2 * kWarps static floats.
constexpr int kSmem = 48 * 1024 - 2 * kWarps * (int)sizeof(float);
constexpr int kQ8Block = 32;
constexpr int kQ8Bytes = 34;  // half scale + 32 int8

enum { W_F32 = 0, W_F16 = 1, W_Q8 = 2 };
enum { PRO_NONE = 0, PRO_LN = 1, PRO_LN_MOD = 2 };
enum {
    EPI_STORE = 0,
    EPI_BIAS = 1,
    EPI_BIAS_GELU = 2,
    EPI_BIAS_SILU = 3,
    EPI_RES = 4,
    EPI_GELU = 5,
    EPI_SILU = 6,
    EPI_BIAS_RES = 7,
    EPI_BIAS_GATE_RES = 8,
};

struct col {  // F32 columns at p + c * stride (bytes)
    const char* p;
    size_t stride;

    __device__ __forceinline__ const float* operator[](int c) const {
        return (const float*)(p + (size_t)c * stride);
    }
};

struct BiArgs {
    const char* w;  // row r at w + r * row_bytes
    size_t row_bytes;
    col x;
    char* y;  // column c at y + c * y_stride (bytes), F32
    size_t y_stride;
    int in;
    int out;
    int n;      // columns
    int lanes;  // lanes per row (power of two <= 32)
    int rows_per_warp;
    const float* ln_w;  // prologue (may be null)
    const float* ln_b;
    float eps;
    col mod_scale, mod_shift;
    const float* bias;  // epilogue
    col gate, res;
};

__device__ __forceinline__ float
gelu_erf(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.70710678118654752440084436210484f));
}

__device__ __forceinline__ float
silu(float v) {
    return v / (1.0f + expf(-v));
}

__device__ __forceinline__ float2
block_sum2(float a, float b, float* red) {
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) {
        red[warp] = a;
        red[kWarps + warp] = b;
    }
    __syncthreads();
    float2 r = make_float2(0.0f, 0.0f);
    for (int i = 0; i < kWarps; ++i) {
        r.x += red[i];
        r.y += red[kWarps + i];
    }
    return r;
}

// Prologue of one staged column c in place (every block of the launch does this for its columns).
template <int PRO>
__device__ void
prologue(const BiArgs& a, float* xs, float* red, int c) {
    const int tid = threadIdx.x;
    // two passes (the mean, then the centered second moment), as the GEMM form: E[x^2] - mean^2
    // cancels when the mean is large against the spread
    float s = 0.0f;
    for (int i = tid; i < a.in; i += kThreads) {
        s += xs[i];
    }
    const float mean = block_sum2(s, 0.0f, red).x / a.in;
    float q = 0.0f;
    for (int i = tid; i < a.in; i += kThreads) {
        const float t = xs[i] - mean;
        q = __fmaf_rn(t, t, q);
    }
    const float inv = rsqrtf(block_sum2(q, 0.0f, red).x / a.in + a.eps);
    const float* scale = PRO == PRO_LN_MOD ? a.mod_scale[c] : nullptr;
    const float* shift = PRO == PRO_LN_MOD ? a.mod_shift[c] : nullptr;
    for (int i = tid; i < a.in; i += kThreads) {
        float v = __fmul_rn(xs[i] - mean, inv);
        if (a.ln_w) {
            v = __fmul_rn(v, a.ln_w[i]);
        }
        if (a.ln_b) {
            v = __fadd_rn(v, a.ln_b[i]);
        }
        if (PRO == PRO_LN_MOD) {
            v = __fadd_rn(__fmul_rn(v, scale[i]), shift[i]);
        }
        xs[i] = v;
    }
}

// Each epilogue step rounds separately, as the unfused ops would.
template <int EPI>
__device__ __forceinline__ float
epilogue(const BiArgs& a, float acc, int row, int c) {
    float v = acc;
    if (EPI == EPI_BIAS || EPI == EPI_BIAS_GELU || EPI == EPI_BIAS_SILU || EPI == EPI_BIAS_RES ||
        EPI == EPI_BIAS_GATE_RES) {
        v = __fadd_rn(v, a.bias[row]);
    }
    if (EPI == EPI_BIAS_GELU || EPI == EPI_GELU) {
        v = gelu_erf(v);
    } else if (EPI == EPI_BIAS_SILU || EPI == EPI_SILU) {
        v = silu(v);
    }
    if (EPI == EPI_BIAS_GATE_RES) {
        v = __fmul_rn(v, a.gate[c][row]);
    }
    if (EPI == EPI_RES || EPI == EPI_BIAS_RES || EPI == EPI_BIAS_GATE_RES) {
        v = __fadd_rn(a.res[c][row], v);
    }
    return v;
}

template <int WT, int G>
__device__ __forceinline__ void
row_dot(const BiArgs& a, const float* xs, int row, int sub, float (&acc)[G]) {
    const char* base = a.w + (size_t)row * a.row_bytes;
    if (WT == W_Q8) {
#pragma unroll 2
        for (int i = sub * 4; i < a.in; i += a.lanes * 4) {
            const char* blk = base + (size_t)(i / kQ8Block) * kQ8Bytes;
            const float d = __half2float(*(const half*)blk);
            // Quants are only 2-byte aligned (34-byte blocks): two 16-bit loads.
            const short* qp = (const short*)(blk + 2 + (i % kQ8Block));
            const short lo = qp[0], hi = qp[1];
            const float w0 = (float)(signed char)(lo & 0xff), w1 = (float)(signed char)(lo >> 8);
            const float w2 = (float)(signed char)(hi & 0xff), w3 = (float)(signed char)(hi >> 8);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float4 xv = *(const float4*)(xs + g * a.in + i);
                float s = __fmul_rn(w0, xv.x);
                s = __fmaf_rn(w1, xv.y, s);
                s = __fmaf_rn(w2, xv.z, s);
                s = __fmaf_rn(w3, xv.w, s);
                acc[g] = __fmaf_rn(d, s, acc[g]);
            }
        }
    } else if (WT == W_F16) {
        const half2* w2 = (const half2*)base;
#pragma unroll 2
        for (int i = sub; i < a.in / 2; i += a.lanes) {
            const float2 wv = __half22float2(w2[i]);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float* x = xs + g * a.in;
                acc[g] = __fmaf_rn(wv.y, x[2 * i + 1], __fmaf_rn(wv.x, x[2 * i], acc[g]));
            }
        }
    } else {
        const float* wf = (const float*)base;
        for (int i = sub; i < a.in; i += a.lanes) {
            const float wv = wf[i];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[g] = __fmaf_rn(wv, xs[g * a.in + i], acc[g]);
            }
        }
    }
}

template <int WT, int G, int EPI>
__device__ __forceinline__ void
one_row(const BiArgs& a, const float* xs, int c0, int ng, int row, int sub) {
    float acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        acc[g] = 0.0f;
    }
    if (row < a.out) {
        row_dot<WT, G>(a, xs, row, sub, acc);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        for (int o = a.lanes / 2; o > 0; o >>= 1) {
            acc[g] += __shfl_xor_sync(0xffffffffu, acc[g], o, a.lanes);
        }
    }
    if (sub == 0 && row < a.out) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g < ng) {
                ((float*)(a.y + (size_t)(c0 + g) * a.y_stride))[row] =
                    epilogue<EPI>(a, acc[g], row, c0 + g);
            }
        }
    }
}

template <int WT, int G, int PRO, int EPI>
__global__ void
__launch_bounds__(kThreads) mmv_bi_kernel(BiArgs a) {
    extern __shared__ float4 dyn_smem[];
    float* xs = reinterpret_cast<float*>(dyn_smem);
    __shared__ float red[2 * kWarps];
    const int c0 = blockIdx.y * G;
    if (c0 >= a.n) {
        return;
    }
    const int ng = min(G, a.n - c0);
    for (int g = 0; g < ng; ++g) {
        const float* x = a.x[c0 + g];
        for (int i = threadIdx.x; i < a.in; i += kThreads) {
            xs[g * a.in + i] = x[i];
        }
        if (PRO != PRO_NONE) {
            __syncthreads();
            prologue<PRO>(a, xs + g * a.in, red, c0 + g);
        }
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int sub = lane % a.lanes, slot = lane / a.lanes;
    for (int rr = 0; rr < a.rows_per_warp; ++rr) {
        const int row =
            ((blockIdx.x * kWarps + warp) * a.rows_per_warp + rr) * (32 / a.lanes) + slot;
        one_row<WT, G, EPI>(a, xs, c0, ng, row, sub);
    }
}

int
wtype_of(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:
            return W_F32;
        case GGML_TYPE_F16:
            return W_F16;
        case GGML_TYPE_Q8_0:
            return W_Q8;
        default:
            return -1;
    }
}

int
group_for(int in, int n) {
    int g = 1;
    while (g * 2 <= std::min(n, kMaxGroup) && (size_t)g * 2 * in * sizeof(float) <= kSmem) {
        g *= 2;
    }
    return g;
}

// Columns of a [ne0, ne1, ne2, ne3] tensor as one strided list: rows (dims 1..3) must be evenly
// spaced. Returns false otherwise.
bool
flat_columns(const ggml_tensor* t, size_t& stride) {
    stride = t->nb[1];
    return t->nb[0] == ggml_type_size(t->type) && t->nb[2] == t->ne[1] * t->nb[1] &&
           t->nb[3] == t->ne[2] * t->nb[2];
}

col
col_of(const ggml_tensor* t) {
    col c{nullptr, 0};
    if (t) {
        c.p = (const char*)t->data;
        flat_columns(t, c.stride);
    }
    return c;
}

int
pro_of(const ggml_cuda_mmv_bi_fusion& f) {
    return f.mod_scale ? PRO_LN_MOD : f.ln ? PRO_LN : PRO_NONE;
}

// -1 when the combination has no kernel.
int
epi_of(const ggml_cuda_mmv_bi_fusion& f) {
    const bool gelu = f.act == GGML_UNARY_OP_GELU_ERF, silu = f.act == GGML_UNARY_OP_SILU;
    if (f.act >= 0 && !gelu && !silu) {
        return -1;
    }
    if (f.gate) {
        return f.bias && f.res && f.act < 0 ? EPI_BIAS_GATE_RES : -1;
    }
    if (f.res) {
        return f.act >= 0 ? -1 : f.bias ? EPI_BIAS_RES : EPI_RES;
    }
    if (f.bias) {
        return gelu ? EPI_BIAS_GELU : silu ? EPI_BIAS_SILU : EPI_BIAS;
    }
    return gelu ? EPI_GELU : silu ? EPI_SILU : EPI_STORE;
}

template <int WT, int PRO, int EPI>
void
launch(const BiArgs& a, int g, dim3 grid, size_t smem, cudaStream_t stream) {
    switch (g) {
        case 1:
            mmv_bi_kernel<WT, 1, PRO, EPI><<<grid, kThreads, smem, stream>>>(a);
            break;
        case 2:
            mmv_bi_kernel<WT, 2, PRO, EPI><<<grid, kThreads, smem, stream>>>(a);
            break;
        case 4:
            mmv_bi_kernel<WT, 4, PRO, EPI><<<grid, kThreads, smem, stream>>>(a);
            break;
        default:
            mmv_bi_kernel<WT, 8, PRO, EPI><<<grid, kThreads, smem, stream>>>(a);
            break;
    }
}

template <int WT, int PRO>
void
launch(const BiArgs& a, int g, dim3 grid, size_t smem, cudaStream_t stream, int epi) {
    switch (epi) {
        case EPI_BIAS:
            launch<WT, PRO, EPI_BIAS>(a, g, grid, smem, stream);
            break;
        case EPI_BIAS_GELU:
            launch<WT, PRO, EPI_BIAS_GELU>(a, g, grid, smem, stream);
            break;
        case EPI_BIAS_SILU:
            launch<WT, PRO, EPI_BIAS_SILU>(a, g, grid, smem, stream);
            break;
        case EPI_RES:
            launch<WT, PRO, EPI_RES>(a, g, grid, smem, stream);
            break;
        case EPI_GELU:
            launch<WT, PRO, EPI_GELU>(a, g, grid, smem, stream);
            break;
        case EPI_SILU:
            launch<WT, PRO, EPI_SILU>(a, g, grid, smem, stream);
            break;
        case EPI_BIAS_RES:
            launch<WT, PRO, EPI_BIAS_RES>(a, g, grid, smem, stream);
            break;
        case EPI_BIAS_GATE_RES:
            launch<WT, PRO, EPI_BIAS_GATE_RES>(a, g, grid, smem, stream);
            break;
        default:
            launch<WT, PRO, EPI_STORE>(a, g, grid, smem, stream);
            break;
    }
}

template <int WT>
void
launch(const BiArgs& a, int g, dim3 grid, size_t smem, cudaStream_t stream, int pro, int epi) {
    switch (pro) {
        case PRO_LN:
            launch<WT, PRO_LN>(a, g, grid, smem, stream, epi);
            break;
        case PRO_LN_MOD:
            launch<WT, PRO_LN_MOD>(a, g, grid, smem, stream, epi);
            break;
        default:
            launch<WT, PRO_NONE>(a, g, grid, smem, stream, epi);
            break;
    }
}

// ---- GEMM form (tensor cores) ----
constexpr int kTcCols = 64, kTcOuts = 64, kTcK = 32, kTcLd = kTcK + 8;

struct TcArgs {
    const float* x;  // [n][in], contiguous columns
    const float* ln_w;
    const float* ln_b;
    float eps;
    col mod_scale, mod_shift;
    const char* w;  // Q8_0 rows
    size_t row_bytes;
    int in, out, n, ksplit;
    const float* bias;
    col gate, res;
    float* y;     // [n][out]
    float* part;  // [ksplit][n][out] when ksplit > 1
};

// As epilogue() of the GEMV form: each step rounds separately, as the unfused ops would.
template <int EPI>
__device__ __forceinline__ float
tc_epilogue(float v, const TcArgs& a, int c, int o) {
    if (EPI == EPI_BIAS || EPI == EPI_BIAS_GELU || EPI == EPI_BIAS_SILU || EPI == EPI_BIAS_RES ||
        EPI == EPI_BIAS_GATE_RES) {
        v = __fadd_rn(v, a.bias[o]);
    }
    if (EPI == EPI_BIAS_GELU || EPI == EPI_GELU) {
        v = gelu_erf(v);
    } else if (EPI == EPI_BIAS_SILU || EPI == EPI_SILU) {
        v = silu(v);
    }
    if (EPI == EPI_BIAS_GATE_RES) {
        v = __fmul_rn(v, a.gate[c][o]);
    }
    if (EPI == EPI_RES || EPI == EPI_BIAS_RES || EPI == EPI_BIAS_GATE_RES) {
        v = __fadd_rn(a.res[c][o], v);
    }
    return v;
}

// CL (Hopper+): the K parts of a tile run as one thread-block cluster, and the parts are summed
// through distributed shared memory in part order (the same order as mmv_bi_tc_reduce, so the
// result is identical), without the partials buffer and the second launch.
template <int PRO, int EPI, bool CL>
static __global__ void
__launch_bounds__(128) mmv_bi_tc_kernel(const TcArgs a) {
#if defined(GGML_MMV_BI_TC) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr bool LN = PRO != PRO_NONE;
    __shared__ __align__(32) half as[kTcCols][kTcLd];
    __shared__ __align__(32) half bs[kTcOuts][kTcLd];
    __shared__ __align__(32) float cs[kTcCols][kTcOuts + 4];
    __shared__ float mean_s[kTcCols], inv_s[kTcCols];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int o0 = blockIdx.x * kTcOuts, c0 = blockIdx.y * kTcCols;
    const int in = a.in, klen = in / a.ksplit, kb = blockIdx.z * klen;
    if (LN) {
        for (int cc = warp; cc < kTcCols; cc += 4) {
            const int c = c0 + cc;
            float s = 0.0f;
            if (c < a.n) {
                for (int k = lane; k < in; k += 32) {
                    s += a.x[(size_t)c * in + k];
                }
            }
            for (int o = 16; o > 0; o >>= 1) {
                s += __shfl_xor_sync(0xffffffffu, s, o);
            }
            const float mean = s / in;
            float v = 0.0f;
            if (c < a.n) {
                for (int k = lane; k < in; k += 32) {
                    const float t = a.x[(size_t)c * in + k] - mean;
                    v = __fmaf_rn(t, t, v);
                }
            }
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, o);
            }
            if (lane == 0) {
                mean_s[cc] = mean;
                inv_s[cc] = rsqrtf(v / in + a.eps);
            }
        }
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }
    const int wr = warp / 2, wc = warp % 2;
    // Staging: thread tid stages 16 inputs of column c0 + tid / 2 and 16 quants of row o0 + tid / 2
    // per K step. The next step's global loads go to registers while this step's MMAs run.
    const int st = tid / 2, half_blk = tid % 2, skk = half_blk * 16;
    const int sc = c0 + st, srow = o0 + st;
    float4 xr[4];
    short qr[8];
    half dr = __float2half(0.0f);
    auto load = [&](int k0) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            xr[q] = sc < a.n ? *(const float4*)(a.x + (size_t)sc * in + k0 + skk + 4 * q)
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (srow < a.out) {
            const char* blk = a.w + (size_t)srow * a.row_bytes + (size_t)(k0 / kQ8Block) * kQ8Bytes;
            dr = *(const half*)blk;
            // Quants are only 2-byte aligned (34-byte blocks): 16-bit loads.
            const short* qp = (const short*)(blk + 2 + skk);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qr[i] = qp[i];
            }
        }
    };
    auto store = [&](int k0) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int k = k0 + skk + 4 * q;
            float e[4] = {xr[q].x, xr[q].y, xr[q].z, xr[q].w};
            if (LN && sc < a.n) {
                const float m = mean_s[st], iv = inv_s[st];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float u = __fmul_rn(e[t] - m, iv);
                    if (a.ln_w) {
                        u = __fmul_rn(u, a.ln_w[k + t]);
                    }
                    if (a.ln_b) {
                        u = __fadd_rn(u, a.ln_b[k + t]);
                    }
                    if (PRO == PRO_LN_MOD) {
                        u = __fadd_rn(__fmul_rn(u, a.mod_scale[sc][k + t]), a.mod_shift[sc][k + t]);
                    }
                    e[t] = u;
                }
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                as[st][skk + 4 * q + t] = __float2half(e[t]);
            }
        }
        if (srow < a.out) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                bs[st][skk + 2 * i] = __hmul(dr, __int2half_rn((int)(signed char)(qr[i] & 0xff)));
                bs[st][skk + 2 * i + 1] = __hmul(dr, __int2half_rn((int)(signed char)(qr[i] >> 8)));
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                bs[st][skk + i] = __float2half(0.0f);
            }
        }
    };
    load(kb);
    for (int k0 = kb; k0 < kb + klen; k0 += kTcK) {
        __syncthreads();  // the previous step's MMAs are done with as / bs
        store(k0);
        __syncthreads();
        if (k0 + kTcK < kb + klen) {
            load(k0 + kTcK);
        }
#pragma unroll
        for (int kk = 0; kk < kTcK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(fa[i], &as[wr * 32 + 16 * i][kk], kTcLd);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::load_matrix_sync(fb[j], &bs[wc * 32 + 16 * j][kk], kTcLd);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(
                &cs[wr * 32 + 16 * i][wc * 32 + 16 * j], acc[i][j], kTcOuts + 4,
                wmma::mem_row_major);
        }
    }
    __syncthreads();
    if (CL) {
#if __CUDA_ARCH__ >= 900
        cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
        cl.sync();
        const int ks = a.ksplit;
        for (int e = blockIdx.z * 128 + tid; e < kTcCols * kTcOuts; e += 128 * ks) {
            const int cc = e / kTcOuts, oo = e % kTcOuts;
            const int c = c0 + cc, o = o0 + oo;
            if (c >= a.n || o >= a.out) {
                continue;
            }
            float v = 0.0f;
            for (int q = 0; q < ks; ++q) {
                v += *cl.map_shared_rank(&cs[cc][oo], q);
            }
            a.y[(size_t)c * a.out + o] = tc_epilogue<EPI>(v, a, c, o);
        }
        cl.sync();  // keep this block's tile alive until the cluster has read it
#else
        NEMO_NO_DEVICE_CODE;  // unreachable: tc_run() launches the cluster form only with Hopper+
                              // code
#endif
        return;
    }
    for (int e = tid; e < kTcCols * kTcOuts; e += 128) {
        const int cc = e / kTcOuts, oo = e % kTcOuts;
        const int c = c0 + cc, o = o0 + oo;
        if (c >= a.n || o >= a.out) {
            continue;
        }
        const float v = cs[cc][oo];
        const size_t i = (size_t)c * a.out + o;
        if (a.ksplit > 1) {
            a.part[(size_t)blockIdx.z * a.n * a.out + i] = v;
        } else {
            a.y[i] = tc_epilogue<EPI>(v, a, c, o);
        }
    }
#else
    GGML_UNUSED(a);
    NEMO_NO_DEVICE_CODE;
#endif
}

// Sums the K parts in part order, then the epilogue.
template <int EPI>
static __global__ void
mmv_bi_tc_reduce(const TcArgs a) {
    const size_t n = (size_t)a.n * a.out;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        float v = 0.0f;
        for (int z = 0; z < a.ksplit; ++z) {
            v += a.part[(size_t)z * n + i];
        }
        a.y[i] = tc_epilogue<EPI>(v, a, (int)(i / a.out), (int)(i % a.out));
    }
}

// K parts for a weight shape: at least 128 values each, at most 8 parts.
int
tc_ksplit(int in) {
    int s = 1;
    while (s < 8 && in % (2 * s * kTcK) == 0 && in / (2 * s) >= 128) {
        s *= 2;
    }
    return s;
}

// The largest cluster of the kernel's blocks the device runs (0 when unknown or none): the maximum
// is below 8 on some GPU and MIG configurations. Queried once per kernel and device.
template <int PRO, int EPI>
int
tc_max_cluster(int device) {
    static std::atomic<int> cached[64] = {};  // the maximum + 1, 0 not yet queried
    if (device < 0 || device >= 64) {
        return 0;
    }
    int v = cached[device].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(1, 1, 8);
        cfg.blockDim = dim3(128);
        int n = 0;
        if (cudaOccupancyMaxPotentialClusterSize(&n, mmv_bi_tc_kernel<PRO, EPI, true>, &cfg) !=
            cudaSuccess) {
            (void)cudaGetLastError();
            n = 0;
        }
        v = n + 1;
        cached[device].store(v, std::memory_order_relaxed);
    }
    return v - 1;
}

template <int PRO, int EPI>
void
tc_launch(TcArgs a, const ggml_cuda_custom_op_ctx* ctx, bool cluster) {
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    cluster = cluster && a.ksplit > 1 && tc_max_cluster<PRO, EPI>(ctx->device) >= a.ksplit;
    // Without the cluster, the K parts are summed by a second kernel from a partials buffer. When
    // the device is out of memory for it, the product runs as one part (no partials): same
    // result for every batch size, a different summation order than with the parts.
    PoolAlloc<float> part(ctx);
    if (!cluster && a.ksplit > 1 && part.try_alloc((size_t)a.ksplit * a.n * a.out) == nullptr) {
        a.ksplit = 1;
    }
    a.part = part.get();
    const dim3 grid((a.out + kTcOuts - 1) / kTcOuts, (a.n + kTcCols - 1) / kTcCols, a.ksplit);
    if (cluster) {
        cudaLaunchConfig_t cfg = {};
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeClusterDimension;
        at[0].val.clusterDim.x = 1;
        at[0].val.clusterDim.y = 1;
        at[0].val.clusterDim.z = (unsigned)a.ksplit;
        cfg.gridDim = grid;
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cfg.attrs = at;
        cfg.numAttrs = 1;
        NEMO_CUDA_CHECK(cudaLaunchKernelEx(&cfg, mmv_bi_tc_kernel<PRO, EPI, true>, a));
        return;
    }
    mmv_bi_tc_kernel<PRO, EPI, false><<<grid, 128, 0, stream>>>(a);
    if (a.ksplit > 1) {
        const size_t total = (size_t)a.n * a.out;
        mmv_bi_tc_reduce<EPI>
            <<<(unsigned)std::min<size_t>(4096, (total + 255) / 256), 256, 0, stream>>>(a);
    }
}

template <int PRO>
void
tc_launch(const TcArgs& a, const ggml_cuda_custom_op_ctx* ctx, bool cl, int epi) {
    switch (epi) {
        case EPI_BIAS:
            tc_launch<PRO, EPI_BIAS>(a, ctx, cl);
            break;
        case EPI_BIAS_GELU:
            tc_launch<PRO, EPI_BIAS_GELU>(a, ctx, cl);
            break;
        case EPI_BIAS_SILU:
            tc_launch<PRO, EPI_BIAS_SILU>(a, ctx, cl);
            break;
        case EPI_RES:
            tc_launch<PRO, EPI_RES>(a, ctx, cl);
            break;
        case EPI_GELU:
            tc_launch<PRO, EPI_GELU>(a, ctx, cl);
            break;
        case EPI_SILU:
            tc_launch<PRO, EPI_SILU>(a, ctx, cl);
            break;
        case EPI_BIAS_RES:
            tc_launch<PRO, EPI_BIAS_RES>(a, ctx, cl);
            break;
        case EPI_BIAS_GATE_RES:
            tc_launch<PRO, EPI_BIAS_GATE_RES>(a, ctx, cl);
            break;
        default:
            tc_launch<PRO, EPI_STORE>(a, ctx, cl);
            break;
    }
}

// True when the GEMM form runs this product (shape and fusion); otherwise the GEMV form does.
// Every prologue and epilogue of the GEMV form is supported; the input and output columns must be
// contiguous.
bool
tc_eligible(
    const ggml_tensor* src0, const ggml_tensor* src1, const ggml_cuda_mmv_bi_fusion& f,
    const ggml_tensor* dst, int highest_compiled_arch) {
#if defined(GGML_MMV_BI_TC)
    // the device code the driver runs is the highest compiled arch the device takes, not the
    // device's
    if (!f.gemm || src0->type != GGML_TYPE_Q8_0 || highest_compiled_arch < 700 || epi_of(f) < 0) {
        return false;
    }
    const int64_t in = src0->ne[0], out = src0->ne[1];
    size_t xs, ys, st;
    if (in % kTcK != 0 || !flat_columns(src1, xs) || !flat_columns(dst, ys) ||
        xs != in * sizeof(float) || ys != out * sizeof(float) ||
        ((uintptr_t)src1->data) % 16 != 0) {
        return false;
    }
    for (const ggml_tensor* t : {f.res, f.gate, f.mod_scale, f.mod_shift}) {
        if (t && (!flat_columns(t, st) || st % sizeof(float) != 0)) {
            return false;
        }
    }
    return ggml_nrows(src1) <= (int64_t)65535 * kTcCols;
#else
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(f);
    GGML_UNUSED(dst);
    GGML_UNUSED(highest_compiled_arch);
    return false;
#endif
}

void
tc_run(
    const ggml_cuda_custom_op_ctx* ctx, const ggml_tensor* src0, const ggml_tensor* src1,
    const ggml_cuda_mmv_bi_fusion& f, ggml_tensor* dst) {
    TcArgs a{};
    a.x = (const float*)src1->data;
    a.ln_w = f.ln_w ? (const float*)f.ln_w->data : nullptr;
    a.ln_b = f.ln_b ? (const float*)f.ln_b->data : nullptr;
    a.eps = f.eps;
    a.mod_scale = col_of(f.mod_scale);
    a.mod_shift = col_of(f.mod_shift);
    a.w = (const char*)src0->data;
    a.row_bytes = src0->nb[1];
    a.in = (int)src0->ne[0];
    a.out = (int)src0->ne[1];
    a.n = (int)ggml_nrows(src1);
    a.ksplit = tc_ksplit(a.in);
    a.bias = f.bias ? (const float*)f.bias->data : nullptr;
    a.gate = col_of(f.gate);
    a.res = col_of(f.res);
    a.y = (float*)dst->data;
    if (a.n == 0) {
        return;
    }
    // GGML_CUDA_MMV_BI_CLUSTER=0: the separate reduce kernel on Hopper too (A/B; same result).
    static const bool cluster_env = [] {
        const char* e = getenv("GGML_CUDA_MMV_BI_CLUSTER");
        return e == nullptr || atoi(e) != 0;
    }();
    // gated on the compiled arch the device runs: below Hopper the kernel has no cluster code
    const bool cl =
        cluster_env && NEMO_CUDA_CC_IS_NVIDIA(ctx->cc) && ctx->highest_compiled_arch >= 900;
    const int epi = epi_of(f);
    switch (pro_of(f)) {
        case PRO_LN:
            tc_launch<PRO_LN>(a, ctx, cl, epi);
            break;
        case PRO_LN_MOD:
            tc_launch<PRO_LN_MOD>(a, ctx, cl, epi);
            break;
        default:
            tc_launch<PRO_NONE>(a, ctx, cl, epi);
            break;
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

// True when the kernel handles this product (types, shapes, strides): src[0] the weights, src[1]
// the input columns.
bool
ggml_cuda_mmv_bi_supported(const ggml_tensor* dst) {
    const ggml_tensor* src0 = dst->src[0];
    const ggml_tensor* src1 = dst->src[1];
    const int wt = wtype_of(src0->type);
    if (wt < 0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t in = src0->ne[0];
    if (in % (wt == W_Q8 ? kQ8Block : 4) != 0 || (size_t)in * sizeof(float) > kSmem) {
        return false;
    }
    // One weight matrix for every column; rows of src0 contiguous.
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src0->nb[0] != ggml_type_size(src0->type) ||
        src0->nb[1] % 2 != 0) {
        return false;
    }
    size_t xs, ys;
    if (!flat_columns(src1, xs) || !flat_columns(dst, ys) || xs % 4 != 0 || ys % 4 != 0) {
        return false;
    }
    // grid.y holds the column groups; long rows make the groups smaller than kMaxGroup
    const int64_t n = ggml_nrows(src1);
    const int g = group_for((int)in, (int)std::min<int64_t>(n, kMaxGroup));
    return n <= (int64_t)65535 * g && src0->ne[1] <= INT_MAX;
}

bool
ggml_cuda_mmv_bi_fusion_supported(const ggml_cuda_mmv_bi_fusion& f) {
    if (f.mod_scale && (!f.ln || !f.mod_shift)) {
        return false;
    }
    return epi_of(f) >= 0;
}

bool
ggml_cuda_mmv_bi_columns_ok(const ggml_tensor* t) {
    size_t stride;
    return t->type == GGML_TYPE_F32 && flat_columns(t, stride) && stride % 4 == 0;
}

void
ggml_cuda_mul_mat_bi_fused(
    const ggml_cuda_custom_op_ctx* ctx, const ggml_tensor* src0, const ggml_tensor* src1,
    const ggml_cuda_mmv_bi_fusion& f, ggml_tensor* dst) {
    GGML_ASSERT(ggml_cuda_mmv_bi_fusion_supported(f));
    if (tc_eligible(src0, src1, f, dst, ctx->highest_compiled_arch)) {
        tc_run(ctx, src0, src1, f, dst);
        return;
    }
    BiArgs a{};
    a.w = (const char*)src0->data;
    a.row_bytes = src0->nb[1];
    a.x = col_of(src1);
    a.y = (char*)dst->data;
    flat_columns(dst, a.y_stride);
    a.ln_w = f.ln_w ? (const float*)f.ln_w->data : nullptr;
    a.ln_b = f.ln_b ? (const float*)f.ln_b->data : nullptr;
    a.eps = f.eps;
    a.mod_scale = col_of(f.mod_scale);
    a.mod_shift = col_of(f.mod_shift);
    a.bias = f.bias ? (const float*)f.bias->data : nullptr;
    a.gate = col_of(f.gate);
    a.res = col_of(f.res);
    a.in = (int)src0->ne[0];
    a.out = (int)src0->ne[1];
    a.n = (int)ggml_nrows(src1);
    const int wt = wtype_of(src0->type);
    const int units = wt == W_Q8 ? a.in / 4 : (wt == W_F16 ? a.in / 2 : a.in);
    a.lanes = 32;
    while (a.lanes > 1 && a.lanes / 2 >= units) {
        a.lanes /= 2;
    }
    const int g = group_for(a.in, a.n);
    const int groups = (a.n + g - 1) / g;
    // One row per lane group for small batches; with 4+ columns, up to 8 rows per lane group while
    // the grid keeps at least two blocks per SM (amortizes staging the group's inputs).
    a.rows_per_warp = 1;
    if (a.n >= 4) {
        const int nsm = ctx->nsm;
        auto blocks = [&](int r) {
            const int rpb = kWarps * r * (32 / a.lanes);
            return (a.out + rpb - 1) / rpb * groups;
        };
        while (a.rows_per_warp < 8 && blocks(a.rows_per_warp * 2) >= 2 * nsm) {
            a.rows_per_warp *= 2;
        }
    }
    const int rows_per_block = kWarps * a.rows_per_warp * (32 / a.lanes);
    const dim3 grid((a.out + rows_per_block - 1) / rows_per_block, groups);
    const size_t smem = (size_t)g * a.in * sizeof(float);
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    const int pro = pro_of(f), epi = epi_of(f);
    switch (wt) {
        case W_Q8:
            launch<W_Q8>(a, g, grid, smem, stream, pro, epi);
            break;
        case W_F16:
            launch<W_F16>(a, g, grid, smem, stream, pro, epi);
            break;
        default:
            launch<W_F32>(a, g, grid, smem, stream, pro, epi);
            break;
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

namespace {

ggml_cuda_mmv_bi_fusion
fusion_of(const ggml_tensor* op) {
    MatMulBiParams prm;
    std::memcpy(&prm, ggml_custom_op_ext_params(op), sizeof(prm));
    ggml_cuda_mmv_bi_fusion f;
    f.ln = (prm.flags & kMatMulBiLayerNorm) != 0;
    f.eps = prm.eps;
    f.gemm = (prm.flags & kMatMulBiGemm) != 0;
    f.act = prm.act;
    f.ln_w = op->src[2];
    f.ln_b = op->src[3];
    f.mod_scale = op->src[4];
    f.mod_shift = op->src[5];
    f.bias = op->src[6];
    f.gate = op->src[7];
    f.res = op->src[8];
    return f;
}

}  // namespace

bool
matmul_bi_supports(const ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    GGML_UNUSED(device);
    GGML_UNUSED(cc);
    GGML_UNUSED(highest_compiled_arch);
    if (!ggml_cuda_mmv_bi_supported(op) || !ggml_cuda_mmv_bi_fusion_supported(fusion_of(op))) {
        return false;
    }
    for (int i = 4; i <= 8; ++i) {
        if (i != 6 && op->src[i] && !ggml_cuda_mmv_bi_columns_ok(op->src[i])) {
            return false;
        }
    }
    return true;
}

void
matmul_bi_compute(const ggml_cuda_custom_op_ctx* ctx, ggml_tensor* dst) {
    ggml_cuda_mul_mat_bi_fused(ctx, dst->src[0], dst->src[1], fusion_of(dst), dst);
}

}  // namespace nemo_speech::kernels
