// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The step is a fixed list of phases (GEMVs with fused prologues/epilogues, and the attention of
// each layer), built once on the host and launched as one kernel per phase. It is captured into
// CUDA graphs (one per in-flight slot and batch-size bucket), with the per-step stream list
// (KV slot, position, noise) uploaded and the latents/EOS logits read back by memcpy nodes on
// pinned memory.
//
// A step serves up to `max_batch` independent streams. Each GEMV block loads the inputs of a group
// of G streams and reads every weight once for all of them; each (row, stream) dot product uses
// the same lane split, the same explicitly rounded multiply-adds and the same shuffle tree for
// any G, so a stream's results do not depend on which other streams share the step. (A persistent
// megakernel with a software grid barrier between phases was tried and was slower: on this GPU a
// barrier plus the per-block input prologue costs about as much as a kernel boundary inside a
// graph.)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "ggml-backend.h"
#include "phonon/flow_step_cuda.h"
#include "phonon/model.h"
#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif

namespace nemo_speech::tts::phonon {

namespace {

#define PHONON_CUDA_CHECK(expr)                                                          \
    do {                                                                                 \
        cudaError_t err_ = (expr);                                                       \
        if (err_ != cudaSuccess) {                                                       \
            throw std::runtime_error(                                                    \
                std::string("phonon CUDA: ") + #expr + ": " + cudaGetErrorString(err_)); \
        }                                                                                \
    } while (0)

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxIn = 2048;  // largest GEMV input (d_ff); also the attention score buffer
constexpr int kQ8Block = 32;
constexpr int kQ8Bytes = 34;   // half scale + 32 int8
constexpr int kAttnSplit = 4;  // key blocks per head, merged in the out-projection prologue

enum WType { W_F32 = 0, W_F16 = 1, W_Q8 = 2 };
// PRO_GATHER: the input is the previous latent of the stream's KV slot, prev[slot][ldim].
enum Pro { PRO_NONE = 0, PRO_LN = 1, PRO_LN_MOD = 2, PRO_SILU = 3, PRO_ATTN = 4, PRO_GATHER = 5 };
enum Epi {
    EPI_BIAS = 0,
    EPI_RESID = 1,
    EPI_GELU = 2,
    EPI_SILU = 3,
    EPI_GATE_RESID = 4,
    EPI_FINAL = 5
};
enum Kind { K_GEMV = 0, K_ATTN = 1 };

constexpr int kMaxBatch = 2048;       // streams per step
constexpr int kMaxGroup = 8;          // streams per GEMV block
constexpr int kGemvSmem = 48 * 1024;  // dynamic shared memory for the group's input vectors

// Per-step inputs. Stream b (< n) runs at KV row pos[b] of cache slot slot[b] with noise[b].
struct Params {
    int n;
    int slot[kMaxBatch];
    int pos[kMaxBatch];
    float noise[kMaxBatch][64];
};

// Per-stream vectors are strided: stream b's input is x + b * x_stride, and so on.
struct GemvArgs {
    const float* x;  // input [in]
    int x_stride;
    const float* ln_w;  // prologue layer norm (optional affine)
    const float* ln_b;
    float eps;
    const float* shift;  // prologue modulate: x * (1 + scale) + shift
    const float* scale;
    int mod_stride;  // shift/scale/gate stride
    const void* w;   // [out][in] rows
    size_t row_bytes;
    int wt;
    int in;
    int out;
    int lanes;          // lanes per row (power of two <= 32)
    int rows_per_warp;  // rows each lane group computes in turn (set per launch)
    const float* bias;  // optional
    // Optional per-slot bias [slot][bias_slot_stride] (voice-table checkpoints: the input
    // projection's bias is the stream's voice); replaces `bias`.
    const float* bias_slot;
    int bias_slot_stride;
    int final_noise;  // EPI_FINAL: 1 adds the noise to the output (LSD, pointwise), 0 not
    float* y;         // output [out] (in place for residual epilogues)
    int y_stride;
    const float* gate;     // EPI_GATE_RESID
    const Params* params;  // stream count; EPI_FINAL: noise and KV slots
    float* prev;           // EPI_FINAL: also store the latent here, [slot][ldim]
    int ldim;
    int head_dim;  // PRO_ATTN: x holds [heads][kAttnSplit][head_dim + 2] partials
};

struct AttnArgs {
    const float* qkv;  // stream b: qkv + b * 3 * d_model
    __half* kc;        // slot s: kc + s * slot_stride
    __half* vc;
    size_t slot_stride;
    int cap;
    int d_model;
    int head_dim;
    int n_heads;
    const float* inv_freq;
    float scale;
    const Params* params;
    float* out;  // stream b: out + b * out_stride, [heads][kAttnSplit][head_dim + 2]
    int out_stride;
};

struct Phase {
    int kind;
    int pro;
    int epi;
    GemvArgs g;
    AttnArgs at;
};

struct Smem {
    __align__(16) float xs[kMaxIn];
    float q[64];
    float partial[2 * kThreads];
    float red[2 * kWarps];
};

__device__ __forceinline__ float
silu(float v) {
    return v / (1.0f + __expf(-v));
}

__device__ __forceinline__ float
gelu_erf(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
}

__device__ float
block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0)
        red[warp] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < kWarps; ++i) s += red[i];
    return s;
}

__device__ float2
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

// Builds one stream's GEMV input vector in shared memory (every block of the phase does this for
// each stream of its group).
template <int PRO>
__device__ void
prologue(const GemvArgs& a, float* xs, float* red, int b) {
    const int tid = threadIdx.x;
    const float* x =
        PRO == PRO_GATHER ? a.x + (size_t)a.params->slot[b] * a.ldim : a.x + (size_t)b * a.x_stride;
    __syncthreads();  // xs and red may still be in use
    if (PRO == PRO_ATTN) {
        // Merge the per-split softmax partials: stride head_dim + 2 = [acc..., max, sum].
        const int stride = a.head_dim + 2;
        for (int i = tid; i < a.in; i += kThreads) {
            const int hh = i / a.head_dim, d = i % a.head_dim;
            const float* p = x + (size_t)hh * kAttnSplit * stride;
            float m = -INFINITY;
            for (int sp = 0; sp < kAttnSplit; ++sp) m = fmaxf(m, p[sp * stride + a.head_dim]);
            float num = 0.0f, den = 0.0f;
            for (int sp = 0; sp < kAttnSplit; ++sp) {
                const float* q = p + sp * stride;
                const float e = q[a.head_dim + 1] > 0.0f ? __expf(q[a.head_dim] - m) : 0.0f;
                num += e * q[d];
                den += e * q[a.head_dim + 1];
            }
            xs[i] = num / den;
        }
    } else {
        for (int i = tid; i < a.in; i += kThreads) xs[i] = PRO == PRO_SILU ? silu(x[i]) : x[i];
    }
    if (PRO == PRO_LN || PRO == PRO_LN_MOD) {
        __syncthreads();
        float s = 0.0f, q = 0.0f;
        for (int i = tid; i < a.in; i += kThreads) {
            s += xs[i];
            q += xs[i] * xs[i];
        }
        const float2 sq = block_sum2(s, q, red);
        const float mean = sq.x / a.in;
        const float inv = rsqrtf(fmaxf(sq.y / a.in - mean * mean, 0.0f) + a.eps);
        const float* shift = a.shift + (size_t)b * a.mod_stride;
        const float* scale = a.scale + (size_t)b * a.mod_stride;
        for (int i = tid; i < a.in; i += kThreads) {
            float v = (xs[i] - mean) * inv;
            if (a.ln_w)
                v *= a.ln_w[i];
            if (a.ln_b)
                v += a.ln_b[i];
            if (PRO == PRO_LN_MOD)
                v = v * (1.0f + scale[i]) + shift[i];
            xs[i] = v;
        }
    }
}

// Partial dot products of one weight row with the G input vectors xs[g * in ...]: each weight is
// read once. The rounding of every multiply-add is explicit so the result per vector is the same
// for every G.
template <int WT, int G>
__device__ __forceinline__ void
row_dot(const GemvArgs& a, const float* xs, int row, int sub, float (&acc)[G]) {
    const char* base = (const char*)a.w + (size_t)row * a.row_bytes;
    if (WT == W_Q8) {
        // Each lane takes 4 consecutive weights at a time; consecutive lanes read consecutive
        // weights and activations (no shared-memory bank conflicts).
#pragma unroll 2
        for (int i = sub * 4; i < a.in; i += a.lanes * 4) {
            const char* blk = base + (size_t)(i / kQ8Block) * kQ8Bytes;
            const float d = __half2float(*(const __half*)blk);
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
        const __half2* w2 = (const __half2*)base;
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
            for (int g = 0; g < G; ++g) acc[g] = __fmaf_rn(wv, xs[g * a.in + i], acc[g]);
        }
    }
}

template <int EPI>
__device__ __forceinline__ void
epilogue(const GemvArgs& a, int row, float acc, int b) {
    const float v =
        acc + (a.bias_slot ? a.bias_slot[(size_t)a.params->slot[b] * a.bias_slot_stride + row]
                           : (a.bias ? a.bias[row] : 0.0f));
    float* y = a.y + (size_t)b * a.y_stride;
    if (EPI == EPI_BIAS) {
        y[row] = v;
    } else if (EPI == EPI_RESID) {
        y[row] += v;
    } else if (EPI == EPI_GELU) {
        y[row] = gelu_erf(v);
    } else if (EPI == EPI_SILU) {
        y[row] = silu(v);
    } else if (EPI == EPI_GATE_RESID) {
        y[row] += a.gate[(size_t)b * a.mod_stride + row] * v;
    } else {
        const float lat = a.final_noise ? a.params->noise[b][row] + v : v;
        y[row] = lat;
        a.prev[(size_t)a.params->slot[b] * a.ldim + row] = lat;
    }
}

// One row per lane group (rows_per_warp of them in turn) and G streams per block; the grid covers
// all rows (x) and stream groups (y). Several rows per warp amortize the block's prologue (G input
// vectors) when many streams share the step.
template <int WT, int EPI, int G>
__device__ __forceinline__ void
gemv_row(const GemvArgs& a, const float* xs, int b0, int ng, int row, int sub) {
    float acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) acc[g] = 0.0f;
    if (row < a.out)
        row_dot<WT, G>(a, xs, row, sub, acc);
#pragma unroll
    for (int g = 0; g < G; ++g) {
        for (int o = a.lanes / 2; o > 0; o >>= 1)
            acc[g] += __shfl_xor_sync(0xffffffffu, acc[g], o, a.lanes);
    }
    if (sub == 0 && row < a.out) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g < ng)
                epilogue<EPI>(a, row, acc[g], b0 + g);
        }
    }
}

template <int WT, int EPI, int G>
__device__ __forceinline__ void
gemv_rows(const GemvArgs& a, const float* xs, int b0, int ng) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int sub = lane % a.lanes, slot = lane / a.lanes;
    if (a.rows_per_warp == 1) {
        gemv_row<WT, EPI, G>(
            a, xs, b0, ng, (blockIdx.x * kWarps + warp) * (32 / a.lanes) + slot, sub);
        return;
    }
    for (int rr = 0; rr < a.rows_per_warp; ++rr) {
        const int row =
            ((blockIdx.x * kWarps + warp) * a.rows_per_warp + rr) * (32 / a.lanes) + slot;
        float acc[G];
#pragma unroll
        for (int g = 0; g < G; ++g) acc[g] = 0.0f;
        if (row < a.out)
            row_dot<WT, G>(a, xs, row, sub, acc);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            for (int o = a.lanes / 2; o > 0; o >>= 1)
                acc[g] += __shfl_xor_sync(0xffffffffu, acc[g], o, a.lanes);
        }
        if (sub == 0 && row < a.out) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                if (g < ng)
                    epilogue<EPI>(a, row, acc[g], b0 + g);
            }
        }
    }
}

template <int PRO, int EPI, int G>
__global__ void
__launch_bounds__(kThreads) gemv_kernel(GemvArgs a) {
    extern __shared__ float4 dyn_smem[];
    float* xs = reinterpret_cast<float*>(dyn_smem);
    __shared__ float red[2 * kWarps];
    const int b0 = blockIdx.y * G;
    const int n = a.params->n;
    if (b0 >= n)
        return;
    const int ng = min(G, n - b0);
    for (int g = 0; g < ng; ++g) prologue<PRO>(a, xs + g * a.in, red, b0 + g);
    __syncthreads();
    if (a.wt == W_Q8)
        gemv_rows<W_Q8, EPI, G>(a, xs, b0, ng);
    else if (a.wt == W_F16)
        gemv_rows<W_F16, EPI, G>(a, xs, b0, ng);
    else
        gemv_rows<W_F32, EPI, G>(a, xs, b0, ng);
}

// Attention work item (head h, key split sp): handles key rows [j0, j1) and writes its softmax
// partial (unnormalized values, max, sum). The item whose range holds `pos` applies RoPE to this
// frame's key and appends k/v to the f16 cache first.
__device__ void
attn_item(const AttnArgs& A, int b, int h, int sp, Smem& sm) {
    float* q = sm.q;
    float* scores = sm.xs;
    const int tid = threadIdx.x, hd = A.head_dim;
    const int pos = A.params->pos[b];
    const int chunk = (pos + kAttnSplit) / kAttnSplit;
    const int j0 = sp * chunk, j1 = min(pos + 1, j0 + chunk);
    float* res = A.out + (size_t)b * A.out_stride + ((size_t)h * kAttnSplit + sp) * (hd + 2);
    __syncthreads();
    if (j0 >= j1) {
        for (int d = tid; d < hd + 2; d += kThreads) res[d] = d == hd ? -INFINITY : 0.0f;
        return;
    }
    const bool owns_new = j1 == pos + 1;
    const float* qkv = A.qkv + (size_t)b * 3 * A.d_model;
    const float* qh = qkv + h * hd;
    const float* kh = qkv + A.d_model + h * hd;
    const float* vh = qkv + 2 * A.d_model + h * hd;
    const size_t base = (size_t)A.params->slot[b] * A.slot_stride + (size_t)h * A.cap * hd;
    __half* kcache = A.kc + base;
    __half* vcache = A.vc + base;
    if (tid < hd / 2) {
        float sn, cs;
        sincosf((float)pos * A.inv_freq[tid], &sn, &cs);
        const float q0 = qh[2 * tid], q1 = qh[2 * tid + 1];
        q[2 * tid] = q0 * cs - q1 * sn;
        q[2 * tid + 1] = q0 * sn + q1 * cs;
        if (owns_new) {
            const float k0 = kh[2 * tid], k1 = kh[2 * tid + 1];
            kcache[(size_t)pos * hd + 2 * tid] = __float2half(k0 * cs - k1 * sn);
            kcache[(size_t)pos * hd + 2 * tid + 1] = __float2half(k0 * sn + k1 * cs);
        }
    }
    if (owns_new) {
        for (int d = tid; d < hd; d += kThreads) vcache[(size_t)pos * hd + d] = __float2half(vh[d]);
    }
    __syncthreads();
    // Scores: one thread per key, each reading its whole (contiguous) key row.
    float mx = -INFINITY;
    for (int j = j0 + tid; j < j1; j += kThreads) {
        const uint4* kr = (const uint4*)(kcache + (size_t)j * hd);
        float s = 0.0f;
        for (int c = 0; c < hd / 8; ++c) {
            const uint4 raw = kr[c];
            const __half2* hv = (const __half2*)&raw;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(hv[e]);
                s += f.x * q[c * 8 + 2 * e] + f.y * q[c * 8 + 2 * e + 1];
            }
        }
        s *= A.scale;
        scores[j - j0] = s;
        mx = fmaxf(mx, s);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const int lane = tid % 32, warp = tid / 32;
    __syncthreads();
    if (lane == 0)
        sm.red[warp] = mx;
    __syncthreads();
    mx = -INFINITY;
    for (int i = 0; i < kWarps; ++i) mx = fmaxf(mx, sm.red[i]);
    __syncthreads();
    float sum = 0.0f;
    for (int j = tid; j < j1 - j0; j += kThreads) {
        const float e = __expf(scores[j] - mx);
        scores[j] = e;
        sum += e;
    }
    const float denom = block_sum(sum, sm.red);
    __syncthreads();
    // Weighted values: lane = dim pair (coalesced half2 row reads), warp = key group.
    float2 acc = make_float2(0.0f, 0.0f);
    if (lane < hd / 2) {
        for (int j = j0 + warp; j < j1; j += kWarps) {
            const float p = scores[j - j0];
            const float2 vv = __half22float2(((const __half2*)(vcache + (size_t)j * hd))[lane]);
            acc.x += p * vv.x;
            acc.y += p * vv.y;
        }
    }
    sm.partial[2 * (warp * 32 + lane)] = acc.x;
    sm.partial[2 * (warp * 32 + lane) + 1] = acc.y;
    __syncthreads();
    if (tid < hd) {
        const int pr = tid / 2, e = tid % 2;
        float s = 0.0f;
        for (int w = 0; w < kWarps; ++w) s += sm.partial[2 * (w * 32 + pr) + e];
        res[tid] = s;
    }
    if (tid == 0) {
        res[hd] = mx;
        res[hd + 1] = denom;
    }
}

__global__ void
__launch_bounds__(kThreads) attn_kernel(AttnArgs at) {
    __shared__ Smem sm;
    if ((int)blockIdx.y >= at.params->n)
        return;
    attn_item(at, blockIdx.y, blockIdx.x / kAttnSplit, blockIdx.x % kAttnSplit, sm);
}

int
wtype_of(const ggml_tensor* t) {
    switch (t->type) {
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

// ---------------------------------------------------------------------------------------------
// Voice-prefix start of one slot in one launch: every layer's K and V prefix rows (all heads) and
// the BOS latent. Replaces one cudaMemcpy2DAsync per layer and K/V (G4).
constexpr int kMaxKvCopies = 64;  // 2 x layers

struct KvPrefixCopy {
    const char* src[kMaxKvCopies];  // head h at src + h * src_head (bytes)
    char* dst[kMaxKvCopies];        // head h at dst + h * dst_head
    size_t src_head[kMaxKvCopies];
    size_t dst_head;
    int n_copies;
    int units;  // 16-byte units per head: rows * row_bytes / 16
    const float* bos;
    float* prev;
    int ldim;
};

// grid (heads, copies); 16-byte copies, alignment checked by the caller.
__global__ void
kv_prefix_copy_kernel(const KvPrefixCopy a) {
    const int h = blockIdx.x, c = blockIdx.y;
    const int4* src = (const int4*)(a.src[c] + (size_t)h * a.src_head[c]);
    int4* dst = (int4*)(a.dst[c] + (size_t)h * a.dst_head);
    for (int i = threadIdx.x; i < a.units; i += blockDim.x) dst[i] = src[i];
    if (h == 0 && c == 0) {
        for (int i = threadIdx.x; i < a.ldim; i += blockDim.x) a.prev[i] = a.bos[i];
    }
}

// ---------------------------------------------------------------------------------------------
// Batched text prefill (EVALUATION PROTOTYPE). The rows of many sequences go through the backbone
// together, ~5 kernels per layer, writing each row's K/V straight into its stream's KV slot (the
// voice prefix is already there). Every output element accumulates in a fixed order that does not
// depend on which rows share the launch, so a sequence's KV is the same alone or batched.
constexpr int kPfRows = 32;  // rows per GEMM tile
constexpr int kPfOuts = 64;  // outputs per GEMM tile
constexpr int kPfMaxRows = 2048;
enum PfEpi { PF_STORE = 0, PF_RESID = 1, PF_GELU = 2 };

struct PfMeta {
    const int* slot;  // [R]
    const int* pos;   // [R] KV row
    const int* tok;   // [R]
};

__global__ void
pf_embed_kernel(const __half* embd, size_t row_halves, PfMeta m, float* x, int d) {
    const int r = blockIdx.x;
    const __half* e = embd + (size_t)m.tok[r] * row_halves;
    for (int i = threadIdx.x; i < d; i += blockDim.x) x[(size_t)r * d + i] = __half2float(e[i]);
}

// Y[r][o] (op)= sum_k X'[r][k] * W[o][k], X' = LN(X) when LN. W is q8_0 rows of `in` weights.
template <bool LN, int EPI>
__global__ void
__launch_bounds__(kThreads) pf_gemm_kernel(
    const float* X, const float* ln_w, const float* ln_b, float eps, const char* W,
    size_t row_bytes, int in, int out, float* Y, int R) {
    __shared__ float ws[kPfOuts][kQ8Block + 1];
    __shared__ float xs[kPfRows][kQ8Block + 1];
    __shared__ float mean_s[kPfRows], inv_s[kPfRows];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int o0 = blockIdx.x * kPfOuts, r0 = blockIdx.y * kPfRows;
    if (LN) {
        for (int rr = warp; rr < kPfRows; rr += kWarps) {
            const int r = r0 + rr;
            float s = 0.0f;
            if (r < R)
                for (int k = lane; k < in; k += 32) s += X[(size_t)r * in + k];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const float mean = s / in;
            float v = 0.0f;
            if (r < R) {
                for (int k = lane; k < in; k += 32) {
                    const float t = X[(size_t)r * in + k] - mean;
                    v = __fmaf_rn(t, t, v);
                }
            }
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) {
                mean_s[rr] = mean;
                inv_s[rr] = rsqrtf(v / in + eps);
            }
        }
    }
    float acc[4][2] = {};
    const int tx = tid % 32, ty = tid / 32;
    for (int k0 = 0; k0 < in; k0 += kQ8Block) {
        __syncthreads();
        {  // weights: 64 rows x 32, 8 per thread
            const int o = tid / 4, part = tid % 4;
            const int row = o0 + o;
            if (row < out) {
                const char* blk = W + (size_t)row * row_bytes + (size_t)(k0 / kQ8Block) * kQ8Bytes;
                const float dsc = __half2float(*(const __half*)blk);
                const short* qp = (const short*)(blk + 2 + part * 8);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const short q = qp[i];
                    ws[o][part * 8 + 2 * i] = dsc * (float)(signed char)(q & 0xff);
                    ws[o][part * 8 + 2 * i + 1] = dsc * (float)(signed char)(q >> 8);
                }
            } else {
                for (int i = 0; i < 8; ++i) ws[o][part * 8 + i] = 0.0f;
            }
        }
        {  // inputs: 32 rows x 32, 4 per thread
            const int rr = tid / 8, kk = (tid % 8) * 4;
            const int r = r0 + rr;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < R) {
                v = *(const float4*)(X + (size_t)r * in + k0 + kk);
                if (LN) {
                    const float m = mean_s[rr], iv = inv_s[rr];
                    v.x = (v.x - m) * iv * ln_w[k0 + kk + 0] + ln_b[k0 + kk + 0];
                    v.y = (v.y - m) * iv * ln_w[k0 + kk + 1] + ln_b[k0 + kk + 1];
                    v.z = (v.z - m) * iv * ln_w[k0 + kk + 2] + ln_b[k0 + kk + 2];
                    v.w = (v.w - m) * iv * ln_w[k0 + kk + 3] + ln_b[k0 + kk + 3];
                }
            }
            xs[rr][kk + 0] = v.x;
            xs[rr][kk + 1] = v.y;
            xs[rr][kk + 2] = v.z;
            xs[rr][kk + 3] = v.w;
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < kQ8Block; ++k) {
            const float w0 = ws[tx][k], w1 = ws[tx + 32][k];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float xv = xs[ty + 8 * i][k];
                acc[i][0] = __fmaf_rn(w0, xv, acc[i][0]);
                acc[i][1] = __fmaf_rn(w1, xv, acc[i][1]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + ty + 8 * i;
        if (r >= R)
            continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int o = o0 + tx + 32 * j;
            if (o >= out)
                continue;
            float* y = Y + (size_t)r * out + o;
            if (EPI == PF_STORE)
                *y = acc[i][j];
            else if (EPI == PF_RESID)
                *y += acc[i][j];
            else
                *y = gelu_erf(acc[i][j]);
        }
    }
}

// Tensor-core form: Y (op)= X'·W^T with f16 inputs and f32 accumulation (WMMA 16x16x16). Tile 64
// rows x 64 outputs, 4 warps of 32x32; K in steps of 32 (one q8_0 block). With ksplit > 1, block z
// covers its fixed K range and writes partials P[z][r][o]; pf_reduce sums them in z order. The K
// order of every output is fixed by the GEMM shape alone, never by the number of rows.
constexpr int kTcRows = 64, kTcOuts = 64, kTcK = 32, kTcLd = kTcK + 8;
template <bool LN, int EPI>
__global__ void
__launch_bounds__(128) pf_gemm_tc_kernel(
    const float* X, const float* ln_w, const float* ln_b, float eps, const char* W,
    size_t row_bytes, int in, int out, float* Y, int R, int ksplit, float* P) {
    using namespace nvcuda;
    __shared__ __align__(32) __half as[kTcRows][kTcLd];
    __shared__ __align__(32) __half bs[kTcOuts][kTcLd];
    __shared__ __align__(32) float cs[kTcRows][kTcOuts + 4];
    __shared__ float mean_s[kTcRows], inv_s[kTcRows];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int o0 = blockIdx.x * kTcOuts, r0 = blockIdx.y * kTcRows;
    const int klen = in / ksplit, kb = blockIdx.z * klen;
    if (LN) {
        for (int rr = warp; rr < kTcRows; rr += 4) {
            const int r = r0 + rr;
            float s = 0.0f;
            if (r < R)
                for (int k = lane; k < in; k += 32) s += X[(size_t)r * in + k];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const float mean = s / in;
            float v = 0.0f;
            if (r < R) {
                for (int k = lane; k < in; k += 32) {
                    const float t = X[(size_t)r * in + k] - mean;
                    v = __fmaf_rn(t, t, v);
                }
            }
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) {
                mean_s[rr] = mean;
                inv_s[rr] = rsqrtf(v / in + eps);
            }
        }
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    const int wr = warp / 2, wc = warp % 2;
    for (int k0 = kb; k0 < kb + klen; k0 += kTcK) {
        __syncthreads();
        {  // A: 64 rows x 32 -> 16 values per thread
            const int rr = tid / 2, kk = (tid % 2) * 16;
            const int r = r0 + rr;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const int k = k0 + kk + 4 * c;
                if (r < R) {
                    v = *(const float4*)(X + (size_t)r * in + k);
                    if (LN) {
                        const float m = mean_s[rr], iv = inv_s[rr];
                        v.x = (v.x - m) * iv * ln_w[k + 0] + ln_b[k + 0];
                        v.y = (v.y - m) * iv * ln_w[k + 1] + ln_b[k + 1];
                        v.z = (v.z - m) * iv * ln_w[k + 2] + ln_b[k + 2];
                        v.w = (v.w - m) * iv * ln_w[k + 3] + ln_b[k + 3];
                    }
                }
                as[rr][kk + 4 * c + 0] = __float2half(v.x);
                as[rr][kk + 4 * c + 1] = __float2half(v.y);
                as[rr][kk + 4 * c + 2] = __float2half(v.z);
                as[rr][kk + 4 * c + 3] = __float2half(v.w);
            }
        }
        {  // B: 64 outputs x one q8_0 block -> 16 quants per thread
            const int o = tid / 2, part = tid % 2;
            const int row = o0 + o;
            if (row < out) {
                const char* blk = W + (size_t)row * row_bytes + (size_t)(k0 / kQ8Block) * kQ8Bytes;
                const __half dsc = *(const __half*)blk;
                const short* qp = (const short*)(blk + 2 + part * 16);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const short q = qp[i];
                    bs[o][part * 16 + 2 * i] = __hmul(dsc, __int2half_rn((signed char)(q & 0xff)));
                    bs[o][part * 16 + 2 * i + 1] =
                        __hmul(dsc, __int2half_rn((signed char)(q >> 8)));
                }
            } else {
                for (int i = 0; i < 16; ++i) bs[o][part * 16 + i] = __float2half(0.0f);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < kTcK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                wmma::load_matrix_sync(fa[i], &as[wr * 32 + 16 * i][kk], kTcLd);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::load_matrix_sync(fb[j], &bs[wc * 32 + 16 * j][kk], kTcLd);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(
                &cs[wr * 32 + 16 * i][wc * 32 + 16 * j], acc[i][j], kTcOuts + 4,
                wmma::mem_row_major);
    __syncthreads();
    for (int e = tid; e < kTcRows * kTcOuts; e += 128) {
        const int rr = e / kTcOuts, oo = e % kTcOuts;
        const int r = r0 + rr, o = o0 + oo;
        if (r >= R || o >= out)
            continue;
        const float v = cs[rr][oo];
        if (ksplit > 1) {
            P[((size_t)blockIdx.z * R + r) * out + o] = v;
            continue;
        }
        float* y = Y + (size_t)r * out + o;
        if (EPI == PF_STORE)
            *y = v;
        else if (EPI == PF_RESID)
            *y += v;
        else
            *y = gelu_erf(v);
    }
}

template <int EPI>
__global__ void
pf_reduce_kernel(const float* P, int ksplit, int R, int out, float* Y) {
    const size_t n = (size_t)R * out;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        float v = 0.0f;
        for (int z = 0; z < ksplit; ++z) v += P[(size_t)z * n + i];
        if (EPI == PF_STORE)
            Y[i] = v;
        else if (EPI == PF_RESID)
            Y[i] += v;
        else
            Y[i] = gelu_erf(v);
    }
}

// RoPE on q (in place) and k; k and v appended to the row's KV slot at its position.
__global__ void
pf_rope_kv_kernel(
    float* qkv, PfMeta m, __half* kc, __half* vc, size_t slot_stride, int cap, int d, int hd,
    const float* inv_freq) {
    const int r = blockIdx.x;
    const int pairs = hd / 2;
    const int pos = m.pos[r];
    float* row = qkv + (size_t)r * 3 * d;
    for (int t = threadIdx.x; t < d / 2; t += blockDim.x) {
        const int h = t / pairs, p = t % pairs;
        float sn, cs;
        sincosf((float)pos * inv_freq[p], &sn, &cs);
        float* q = row + h * hd + 2 * p;
        const float q0 = q[0], q1 = q[1];
        q[0] = q0 * cs - q1 * sn;
        q[1] = q0 * sn + q1 * cs;
        const float* k = row + d + h * hd + 2 * p;
        const float* v = row + 2 * d + h * hd + 2 * p;
        const size_t at =
            (size_t)m.slot[r] * slot_stride + (size_t)h * cap * hd + (size_t)pos * hd + 2 * p;
        kc[at] = __float2half(k[0] * cs - k[1] * sn);
        kc[at + 1] = __float2half(k[0] * sn + k[1] * cs);
        vc[at] = __float2half(v[0]);
        vc[at + 1] = __float2half(v[1]);
    }
}

// One block per (row, head): causal attention over the slot's KV rows [0, pos].
__global__ void
__launch_bounds__(kThreads) pf_attn_kernel(
    const float* qkv, PfMeta m, const __half* kc, const __half* vc, size_t slot_stride, int cap,
    int d, int hd, float scale, float* out) {
    extern __shared__ float scores[];
    __shared__ float q[64];
    __shared__ float red[2 * kWarps];
    __shared__ float part[kWarps][64];
    const int r = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int pos = m.pos[r];
    const size_t base = (size_t)m.slot[r] * slot_stride + (size_t)h * cap * hd;
    if (tid < hd)
        q[tid] = qkv[(size_t)r * 3 * d + h * hd + tid];
    __syncthreads();
    float mx = -INFINITY;
    for (int j = tid; j <= pos; j += kThreads) {
        const uint4* kr = (const uint4*)(kc + base + (size_t)j * hd);
        float s = 0.0f;
        for (int c = 0; c < hd / 8; ++c) {
            const uint4 raw = kr[c];
            const __half2* hv = (const __half2*)&raw;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(hv[e]);
                s += f.x * q[c * 8 + 2 * e] + f.y * q[c * 8 + 2 * e + 1];
            }
        }
        s *= scale;
        scores[j] = s;
        mx = fmaxf(mx, s);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const int lane = tid % 32, warp = tid / 32;
    __syncthreads();
    if (lane == 0)
        red[warp] = mx;
    __syncthreads();
    mx = -INFINITY;
    for (int i = 0; i < kWarps; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float sum = 0.0f;
    for (int j = tid; j <= pos; j += kThreads) {
        const float e = __expf(scores[j] - mx);
        scores[j] = e;
        sum += e;
    }
    const float denom = block_sum(sum, red);
    __syncthreads();
    float2 acc = make_float2(0.0f, 0.0f);
    if (lane < hd / 2) {
        for (int j = warp; j <= pos; j += kWarps) {
            const float p = scores[j];
            const float2 vv = __half22float2(((const __half2*)(vc + base + (size_t)j * hd))[lane]);
            acc.x += p * vv.x;
            acc.y += p * vv.y;
        }
        part[warp][2 * lane] = acc.x;
        part[warp][2 * lane + 1] = acc.y;
    }
    __syncthreads();
    if (tid < hd) {
        float s = 0.0f;
        for (int w = 0; w < kWarps; ++w) s += part[w][tid];
        out[(size_t)r * d + h * hd + tid] = s / denom;
    }
}
// ---------------------------------------------------------------------------------------------

class CudaFlowStepImpl final : public CudaFlowStep {
   public:
    CudaFlowStepImpl(
        const Model& m, ggml_tensor* prev, ggml_tensor* cond, const std::vector<ggml_tensor*>& k,
        const std::vector<ggml_tensor*>& v, int capacity, int n_slots, int max_batch)
        : m_(m), prev_((float*)prev->data), cond_(cond ? (float*)cond->data : nullptr),
          cap_(capacity), n_slots_(n_slots) {
        // The destructor does not run when the constructor throws: release what was created.
        try {
            init(k, v, max_batch);
        }
        catch (...) {
            release();
            throw;
        }
    }

    ~CudaFlowStepImpl() override { release(); }

    int slots() const override { return kSlots; }
    int max_batch() const override { return max_batch_; }
    int pending() const override { return pending_; }

   private:
    void init(
        const std::vector<ggml_tensor*>& k, const std::vector<ggml_tensor*>& v, int max_batch) {
        const Model& m = m_;
        const Hparams& h = m.hparams();
        for (size_t l = 0; l < k.size(); ++l) {
            kc_.push_back((__half*)k[l]->data);
            vc_.push_back((__half*)v[l]->data);
        }
        slot_stride_ = (size_t)h.n_heads * cap_ * h.head_dim();
        max_batch_ = std::max(1, std::min(max_batch, kMaxBatch));
        while (bmax_ < max_batch_) bmax_ *= 2;
        for (int b = 1; b <= bmax_; b *= 2) ++n_buckets_;
        int dev = 0;
        PHONON_CUDA_CHECK(cudaGetDevice(&dev));
        PHONON_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count_, cudaDevAttrMultiProcessorCount, dev));
        int lo = 0, hi = 0;
        PHONON_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        PHONON_CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, hi));
        // The slot-start copy kernel (G4) runs here and the next step waits for it: at the step
        // stream's priority, or a saturated GPU (codec work) delays it and with it every stream.
        PHONON_CUDA_CHECK(cudaStreamCreateWithPriority(&side_stream_, cudaStreamNonBlocking, hi));
        ada_rows_ = (int)m.weights().fn_ada_w->ne[1];
        attn_floats_ = h.n_heads * kAttnSplit * (h.head_dim() + 2);
        auto round4 = [](size_t n) { return (n + 3) / 4 * 4; };
        const size_t per_stream = round4(h.d_model) + round4(3 * (size_t)h.d_model) +
                                  round4(attn_floats_) + round4(h.d_ff) + 3 * round4(h.flow_dim) +
                                  round4(ada_rows_) + 64;
        const size_t floats = per_stream * bmax_ + round4(h.head_dim());
        PHONON_CUDA_CHECK(cudaMalloc(&scratch_, floats * sizeof(float) + sizeof(Params) + 64));
        float* p = scratch_;
        auto take = [&](size_t n) {
            float* r = p;
            p += round4(n) * bmax_;
            return r;
        };
        x_ = take(h.d_model);
        qkv_ = take(3 * (size_t)h.d_model);
        attn_ = take(attn_floats_);
        ff_ = take(h.d_ff);
        y_ = take(h.flow_dim);
        xf_ = take(h.flow_dim);
        hh_ = take(h.flow_dim);
        ada_ = take(ada_rows_);
        out_ = take(64);
        inv_freq_ = p;
        p += round4(h.head_dim());
        params_ = (Params*)p;
        std::vector<float> inv(h.head_dim() / 2);
        for (int i = 0; i < h.head_dim() / 2; ++i) {
            inv[i] = std::pow(h.max_period, -2.0f * i / (float)h.head_dim());
        }
        PHONON_CUDA_CHECK(
            cudaMemcpy(inv_freq_, inv.data(), inv.size() * sizeof(float), cudaMemcpyHostToDevice));
        PHONON_CUDA_CHECK(cudaMallocHost(&params_host_, kSlots * sizeof(Params)));
        PHONON_CUDA_CHECK(cudaMallocHost(&out_host_, (size_t)kSlots * bmax_ * 64 * sizeof(float)));
        for (int i = 0; i < kSlots; ++i) {
            PHONON_CUDA_CHECK(cudaEventCreateWithFlags(&done_[i], cudaEventDisableTiming));
        }
        PHONON_CUDA_CHECK(cudaEventCreateWithFlags(&copied_, cudaEventDisableTiming));
        graph_.assign((size_t)n_buckets_ * kSlots, nullptr);
        exec_.assign((size_t)n_buckets_ * kSlots, nullptr);
        exec_epoch_.assign((size_t)n_buckets_ * kSlots, 0);
        reinstantiate_after_us_ = reinstantiate_env_us();
        if (reinstantiate_after_us_ < 0) {
            int integrated = 0;
            if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess) {
                (void)cudaGetLastError();
                integrated = 0;
            }
            reinstantiate_after_us_ = integrated ? 250 * 1000 : 0;
        }
        build_phases();
        ensure_bucket(0);
    }

    // Frees everything this object holds; also safe on a partly constructed one (every handle
    // starts null).
    void release() noexcept {
        if (stream_)
            cudaStreamSynchronize(stream_);
        if (side_stream_)
            cudaStreamSynchronize(side_stream_);
        for (size_t i = 0; i < exec_.size(); ++i) {
            if (exec_[i])
                cudaGraphExecDestroy(exec_[i]);
            if (graph_[i])
                cudaGraphDestroy(graph_[i]);
        }
        exec_.clear();
        graph_.clear();
        for (cudaEvent_t& e : done_) {
            if (e)
                cudaEventDestroy(e);
            e = nullptr;
        }
        if (copied_)
            cudaEventDestroy(copied_);
        copied_ = nullptr;
        release_prefill();
        if (params_host_)
            cudaFreeHost(params_host_);
        params_host_ = nullptr;
        if (out_host_)
            cudaFreeHost(out_host_);
        out_host_ = nullptr;
        if (scratch_)
            cudaFree(scratch_);
        scratch_ = nullptr;
        if (side_stream_)
            cudaStreamDestroy(side_stream_);
        side_stream_ = nullptr;
        if (stream_)
            cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }

    // The batched prefill's scratch, stream and events (see init_prefill()).
    void release_prefill() noexcept {
        if (pf_stream_)
            cudaStreamSynchronize(pf_stream_);
        for (cudaEvent_t& e : pf_events_) {
            if (e)
                cudaEventDestroy(e);
            e = nullptr;
        }
        if (pf_stream_)
            cudaStreamDestroy(pf_stream_);
        pf_stream_ = nullptr;
        if (pf_meta_host_)
            cudaFreeHost(pf_meta_host_);
        pf_meta_host_ = nullptr;
        if (pf_meta_)
            cudaFree(pf_meta_);
        pf_meta_ = nullptr;
        if (pf_x_)
            cudaFree(pf_x_);
        pf_x_ = pf_qkv_ = pf_a_ = pf_h_ = pf_p_ = nullptr;
    }

   public:
    void submit(int n, const int* slot, const int* pos, const float* noise) override {
        if (n < 1 || n > max_batch_)
            throw std::runtime_error("phonon CUDA: bad step batch size");
        if (pending_ >= kSlots)
            throw std::runtime_error("phonon CUDA: too many steps in flight");
        check_usable();
        const int ldim = m_.hparams().ldim;
        const int ps = (head_ + pending_) % kSlots;
        Params* p = params_host_ + ps;
        p->n = n;
        for (int b = 0; b < n; ++b) {
            if (slot[b] < 0 || slot[b] >= n_slots_ || pos[b] < 0 || pos[b] >= cap_) {
                throw std::runtime_error("phonon CUDA: step slot or position out of range");
            }
            p->slot[b] = slot[b];
            p->pos[b] = pos[b];
            std::memcpy(p->noise[b], noise + (size_t)b * ldim, (size_t)ldim * sizeof(float));
        }
        int bucket = 0;
        while ((1 << bucket) < n) ++bucket;
        ensure_bucket(bucket);
        launch(bucket, ps);
        PHONON_CUDA_CHECK(cudaEventRecord(done_[ps], stream_));
        batch_n_[ps] = n;
        last_batch_ = n;
        ++pending_;
    }

    int collect(float* latents, float* eos) override {
        if (pending_ == 0)
            throw std::runtime_error("phonon CUDA: nothing to collect");
        const int ps = head_;
        const cudaError_t err = cudaEventSynchronize(done_[ps]);
        if (err != cudaSuccess) {
            // The caller drops this step either way, so the queue retires it too. Its work may not
            // have finished (or the context is lost): refuse new steps, so the pinned slots are
            // never reused; each later collect retires its own step.
            failed_ = true;
            head_ = (head_ + 1) % kSlots;
            --pending_;
            throw std::runtime_error(
                std::string("phonon CUDA: cudaEventSynchronize: ") + cudaGetErrorString(err));
        }
        const int ldim = m_.hparams().ldim;
        const int n = batch_n_[ps];
        const float* o = out_host_ + (size_t)ps * bmax_ * 64;
        for (int b = 0; b < n; ++b) {
            std::memcpy(
                latents + (size_t)b * ldim, o + (size_t)b * 64, (size_t)ldim * sizeof(float));
            eos[b] = o[(size_t)b * 64 + ldim];
        }
        head_ = (head_ + 1) % kSlots;
        --pending_;
        return n;
    }

    void start_slot(
        int slot, const std::vector<ggml_tensor*>& k, const std::vector<ggml_tensor*>& v, int rows,
        int voice) override {
        const Hparams& h = m_.hparams();
        const int hd = h.head_dim();
        if (slot < 0 || slot >= n_slots_ || rows < 0 || rows > cap_ || k.size() != kc_.size() ||
            (cond_ && (voice < 0 || voice >= (int)m_.voice_names().size()))) {
            throw std::runtime_error("phonon CUDA: bad KV prefix copy");
        }
        check_usable();
        // No queued step uses this slot, so the copies run right away on the side stream and
        // later steps wait for them.
        const size_t row_bytes = (size_t)hd * sizeof(__half);
        const int ldim = h.ldim;
        KvPrefixCopy a{};
        // One kernel for all layers when everything is 16-byte aligned (always, for ggml
        // allocations and hd a multiple of 8); otherwise one 2-D copy per layer and K/V.
        static const bool copy_kernel = [] {  // PHONON_KV_COPY_KERNEL=0: 2-D copies (A/B)
            const char* e = std::getenv("PHONON_KV_COPY_KERNEL");
            return !(e && *e == '0');
        }();
        bool one_launch = copy_kernel && rows > 0 && 2 * kc_.size() <= (size_t)kMaxKvCopies &&
                          (rows * row_bytes) % 16 == 0 && ((size_t)cap_ * row_bytes) % 16 == 0 &&
                          slot_stride_ * sizeof(__half) % 16 == 0;
        for (size_t l = 0; l < kc_.size(); ++l) {
            for (int kv = 0; kv < 2; ++kv) {
                const ggml_tensor* src = kv ? v[l] : k[l];
                if (src->type != GGML_TYPE_F16 || src->ne[0] != hd || src->ne[1] < rows) {
                    throw std::runtime_error("phonon CUDA: KV prefix source layout");
                }
                one_launch = one_launch && (uintptr_t)src->data % 16 == 0 && src->nb[2] % 16 == 0 &&
                             src->nb[1] == row_bytes;
            }
        }
        if (one_launch) {
            for (size_t l = 0; l < kc_.size(); ++l) {
                for (int kv = 0; kv < 2; ++kv) {
                    const ggml_tensor* src = kv ? v[l] : k[l];
                    const int c = (int)(2 * l + kv);
                    a.src[c] = (const char*)src->data;
                    a.src_head[c] = src->nb[2];
                    a.dst[c] = (char*)((kv ? vc_[l] : kc_[l]) + (size_t)slot * slot_stride_);
                }
            }
            a.dst_head = (size_t)cap_ * row_bytes;
            a.n_copies = (int)(2 * kc_.size());
            a.units = (int)(rows * row_bytes / 16);
            a.bos = (const float*)m_.weights().bos->data;
            a.prev = prev_ + (size_t)slot * ldim;
            a.ldim = ldim;
            kv_prefix_copy_kernel<<<dim3(h.n_heads, a.n_copies), 256, 0, side_stream_>>>(a);
            PHONON_CUDA_CHECK(cudaGetLastError());
        } else {
            for (size_t l = 0; l < kc_.size() && rows > 0; ++l) {
                for (int kv = 0; kv < 2; ++kv) {
                    const ggml_tensor* src = kv ? v[l] : k[l];
                    __half* dst = (kv ? vc_[l] : kc_[l]) + (size_t)slot * slot_stride_;
                    PHONON_CUDA_CHECK(cudaMemcpy2DAsync(
                        dst, (size_t)cap_ * row_bytes, src->data, src->nb[2], rows * row_bytes,
                        h.n_heads, cudaMemcpyDeviceToDevice, side_stream_));
                }
            }
            PHONON_CUDA_CHECK(cudaMemcpyAsync(
                prev_ + (size_t)slot * ldim, m_.weights().bos->data, ldim * sizeof(float),
                cudaMemcpyDeviceToDevice, side_stream_));
        }
        if (cond_) {  // the slot's input bias: its voice's row of voice_cond
            const ggml_tensor* vc = m_.weights().voice_cond;
            PHONON_CUDA_CHECK(cudaMemcpyAsync(
                cond_ + (size_t)slot * h.d_model, (const char*)vc->data + (size_t)voice * vc->nb[1],
                (size_t)h.d_model * sizeof(float), cudaMemcpyDeviceToDevice, side_stream_));
        }
        PHONON_CUDA_CHECK(cudaEventRecord(copied_, side_stream_));
        PHONON_CUDA_CHECK(cudaStreamWaitEvent(stream_, copied_, 0));
    }

    bool can_prefill() const override {
        const Weights& w = m_.weights();
        if (w.text_embd->type != GGML_TYPE_F16 || m_.hparams().head_dim() > 64)
            return false;
        for (const TfLayer& L : w.lm) {
            for (const ggml_tensor* t : {L.qkv, L.out, L.ff1, L.ff2}) {
                if (t->type != GGML_TYPE_Q8_0 || t->ne[0] % kQ8Block)
                    return false;
            }
        }
        // An invalid PHONON_PF_SPLITS override: the caller keeps the per-stream prefill.
        if (!pf_splits_valid()) {
            std::fprintf(stderr, "phonon: invalid PHONON_PF_SPLITS; batched CUDA prefill off\n");
            return false;
        }
        return true;
    }

    uint64_t prefill(
        int n_seq, const int* slot, const int* pos0, const int* n_tok,
        const int32_t* const* tokens) override {
        const Hparams& h = m_.hparams();
        const int d = h.d_model, hd = h.head_dim(), F = h.d_ff;
        check_usable();
        if (!pf_splits_valid())
            throw std::runtime_error("phonon CUDA: invalid PHONON_PF_SPLITS");
        if (!pf_x_) {
            // All or nothing: a failed setup frees what it made, and the next call tries again.
            try {
                init_prefill();
            }
            catch (...) {
                release_prefill();
                throw;
            }
        }
        // The prefill runs on its own stream: after this call's voice-prefix copies (side stream),
        // overlapping the decode steps already queued on stream_.
        const bool same = pf_same_ || (pf_auto_ && last_batch_ >= pf_auto_n_);
        const cudaStream_t ps = same ? stream_ : pf_stream_;
        if (!same)
            PHONON_CUDA_CHECK(cudaStreamWaitEvent(pf_stream_, copied_, 0));
        int s0 = 0;
        while (s0 < n_seq) {
            // Whole sequences per launch, up to kPfMaxRows rows.
            int s1 = s0, R = 0;
            while (s1 < n_seq && R + n_tok[s1] <= kPfMaxRows) R += n_tok[s1++];
            if (s1 == s0)
                throw std::runtime_error("phonon CUDA: prefill sequence too long");
            // Pinned metadata ring (G3): launch t fills host buffer t % kPfMetaRing, so the host
            // waits only for launch t - kPfMetaRing (not the previous one, which on the step
            // stream sits behind every queued step).
            // PHONON_PF_RING (1..kPfMetaRing, default kPfMetaRing): launches in flight; 1 is the
            // old behaviour (wait for the previous launch).
            static const int ring = [] {
                const char* e = std::getenv("PHONON_PF_RING");
                const int r = e ? std::atoi(e) : kPfMetaRing;
                return std::max(1, std::min(r, kPfMetaRing));
            }();
            const uint64_t t = pf_ticket_ + 1;
            if (t > (uint64_t)ring)
                PHONON_CUDA_CHECK(cudaEventSynchronize(pf_event(t - ring)));
            int* hs = pf_meta_host_ + (size_t)(t % ring) * 3 * kPfMaxRows;
            int r = 0;
            for (int s = s0; s < s1; ++s) {
                if (slot[s] < 0 || slot[s] >= n_slots_ || pos0[s] < 0 ||
                    pos0[s] + n_tok[s] > cap_) {
                    throw std::runtime_error("phonon CUDA: prefill slot or rows out of range");
                }
                for (int t = 0; t < n_tok[s]; ++t, ++r) {
                    hs[r] = slot[s];
                    hs[kPfMaxRows + r] = pos0[s] + t;
                    hs[2 * kPfMaxRows + r] = tokens[s][t];
                }
            }
            s0 = s1;
            if (R == 0)
                continue;
            // The device metadata and scratch are shared by all launches: a launch on the other
            // stream than the previous one waits for it on the GPU.
            if (pf_ticket_ > 0 && ps != pf_last_stream_)
                PHONON_CUDA_CHECK(cudaStreamWaitEvent(ps, pf_event(pf_ticket_), 0));
            pf_last_stream_ = ps;
            PHONON_CUDA_CHECK(cudaMemcpyAsync(
                pf_meta_, hs, 3 * kPfMaxRows * sizeof(int), cudaMemcpyHostToDevice, ps));
            const PfMeta meta{pf_meta_, pf_meta_ + kPfMaxRows, pf_meta_ + 2 * kPfMaxRows};
            const Weights& w = m_.weights();
            pf_embed_kernel<<<R, 128, 0, ps>>>(
                (const __half*)w.text_embd->data, w.text_embd->nb[1] / sizeof(__half), meta, pf_x_,
                d);
            const int ry = (R + kTcRows - 1) / kTcRows;
            auto gx = [](int out) { return (out + kTcOuts - 1) / kTcOuts; };
            const int* splits = pf_splits();
            auto gemm = [&](auto ln_tag, auto epi_tag, const float* X, const ggml_tensor* lw,
                            const ggml_tensor* lb, const ggml_tensor* W, int in, int out, float* Y,
                            int split) {
                constexpr bool LN = decltype(ln_tag)::value;
                constexpr int EPI = decltype(epi_tag)::value;
                const float* lnw = lw ? (const float*)lw->data : nullptr;
                const float* lnb = lb ? (const float*)lb->data : nullptr;
                pf_gemm_tc_kernel<LN, EPI><<<dim3(gx(out), ry, split), 128, 0, ps>>>(
                    X, lnw, lnb, 1e-5f, (const char*)W->data, W->nb[1], in, out, Y, R, split,
                    pf_p_);
                if (split > 1) {
                    pf_reduce_kernel<EPI><<<std::min(2048, (R * out + 255) / 256), 256, 0, ps>>>(
                        pf_p_, split, R, out, Y);
                }
            };
            using T = std::true_type;
            using Fz = std::false_type;
            using St = std::integral_constant<int, PF_STORE>;
            using Re = std::integral_constant<int, PF_RESID>;
            using Ge = std::integral_constant<int, PF_GELU>;
            for (int l = 0; l < h.n_layers; ++l) {
                const TfLayer& L = w.lm[l];
                gemm(T{}, St{}, pf_x_, L.ln1_w, L.ln1_b, L.qkv, d, 3 * d, pf_qkv_, splits[0]);
                pf_rope_kv_kernel<<<R, 256, 0, ps>>>(
                    pf_qkv_, meta, kc_[l], vc_[l], slot_stride_, cap_, d, hd, inv_freq_);
                if (l == h.n_layers - 1)
                    break;  // the last layer only writes K/V
                pf_attn_kernel<<<dim3(R, h.n_heads), kThreads, (size_t)cap_ * sizeof(float), ps>>>(
                    pf_qkv_, meta, kc_[l], vc_[l], slot_stride_, cap_, d, hd,
                    1.0f / std::sqrt((float)hd), pf_a_);
                gemm(Fz{}, Re{}, pf_a_, nullptr, nullptr, L.out, d, d, pf_x_, splits[1]);
                gemm(T{}, Ge{}, pf_x_, L.ln2_w, L.ln2_b, L.ff1, d, F, pf_h_, splits[2]);
                gemm(Fz{}, Re{}, pf_h_, nullptr, nullptr, L.ff2, F, d, pf_x_, splits[3]);
            }
            PHONON_CUDA_CHECK(cudaGetLastError());
            // Per-launch event (pinned metadata reuse); the call's ticket is its last launch.
            ++pf_ticket_;
            PHONON_CUDA_CHECK(cudaEventRecord(pf_event(pf_ticket_), ps));
        }
        // Event mode: steps submitted from now on wait for the prefill (steps already queued do
        // not). Skip mode: the caller leaves these streams out of steps until prefill_done(ticket).
        if (!pf_skip_ && !same && pf_ticket_ > 0)
            PHONON_CUDA_CHECK(cudaStreamWaitEvent(stream_, pf_event(pf_ticket_), 0));
        return pf_ticket_;
    }

    bool prefill_skip_mode() const override { return pf_skip_; }
    bool prefill_done(uint64_t ticket) override {
        if (ticket == 0 || ticket + kPfEvents <= pf_ticket_)
            return true;  // older than the event ring
        const cudaError_t e = cudaEventQuery(pf_event(ticket));
        if (e == cudaErrorNotReady)
            return false;
        PHONON_CUDA_CHECK(e);
        return true;
    }
    void prefill_wait(uint64_t ticket) override {
        if (ticket == 0 || ticket + kPfEvents <= pf_ticket_)
            return;
        PHONON_CUDA_CHECK(cudaEventSynchronize(pf_event(ticket)));
    }

    void wait_copies() override { PHONON_CUDA_CHECK(cudaEventSynchronize(copied_)); }

    void synchronize() override { PHONON_CUDA_CHECK(cudaStreamSynchronize(stream_)); }

    bool unusable() const override { return failed_; }
    void simulate_failure() override { failed_ = true; }

   private:
    // Fixed K split per prefill GEMM shape (never per row count), so results do not depend on R:
    // qkv, out, ff1, ff2. PHONON_PF_SPLITS=a,b,c,d overrides them.
    static const int* pf_splits() {
        static const int* v = [] {
            static int s[4] = {4, 4, 4, 8};
            if (const char* e = std::getenv("PHONON_PF_SPLITS"))
                std::sscanf(e, "%d,%d,%d,%d", &s[0], &s[1], &s[2], &s[3]);
            return s;
        }();
        return v;
    }
    // Each split must cut its GEMM's input into whole kTcK tiles (whole q8_0 blocks), and its
    // partial sums must fit the scratch (pf_partials() floats per row).
    size_t pf_partials() const { return 8 * (size_t)m_.hparams().d_ff; }  // split x out <= 8 x d_ff
    bool pf_splits_valid() const {
        const Hparams& h = m_.hparams();
        const int d = h.d_model, F = h.d_ff;
        const int in[4] = {d, d, d, F}, out[4] = {3 * d, d, F, d};
        const int* sp = pf_splits();
        for (int i = 0; i < 4; ++i) {
            // sp[i] <= in[i] / kTcK first: sp[i] * kTcK must not overflow.
            if (sp[i] < 1 || sp[i] > in[i] / kTcK || in[i] % (sp[i] * kTcK) != 0 ||
                (sp[i] > 1 && (size_t)sp[i] * out[i] > pf_partials()))
                return false;
        }
        return true;
    }

    // Batched prefill scratch, metadata, stream and events (first prefill).
    void init_prefill() {
        const Hparams& h = m_.hparams();
        const int d = h.d_model, F = h.d_ff;
        const size_t floats = (size_t)kPfMaxRows * (d + 3 * (size_t)d + d + F + pf_partials());
        PHONON_CUDA_CHECK(cudaMalloc(&pf_x_, floats * sizeof(float)));
        pf_qkv_ = pf_x_ + (size_t)kPfMaxRows * d;
        pf_a_ = pf_qkv_ + (size_t)kPfMaxRows * 3 * d;
        pf_h_ = pf_a_ + (size_t)kPfMaxRows * d;
        pf_p_ = pf_h_ + (size_t)kPfMaxRows * F;
        PHONON_CUDA_CHECK(cudaMalloc(&pf_meta_, 3 * kPfMaxRows * sizeof(int)));
        PHONON_CUDA_CHECK(
            cudaMallocHost(&pf_meta_host_, (size_t)kPfMetaRing * 3 * kPfMaxRows * sizeof(int)));
        int lo = 0, hi = 0;
        PHONON_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        // Priority (PHONON_PF_PRIO = hi | mid | lo; default lo): below the decode steps, so the
        // prefill fills SMs the steps leave idle instead of competing with them.
        const char* pr = std::getenv("PHONON_PF_PRIO");
        const std::string prs = pr ? pr : "lo";
        const int prio = prs == "hi" ? hi : prs == "mid" ? (lo + hi) / 2 : lo;
        PHONON_CUDA_CHECK(cudaStreamCreateWithPriority(&pf_stream_, cudaStreamNonBlocking, prio));
        for (cudaEvent_t& e : pf_events_)
            PHONON_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        const char* mode = std::getenv("PHONON_PF_OVERLAP");
        // PHONON_PF_OVERLAP: auto (default) | event | same | skip.
        //   event: own stream, overlapping queued steps; later steps wait on its event.
        //   same:  on the step stream (no overlap).
        //   skip:  own stream; the caller keeps these streams out of steps until done.
        //   auto:  event while the last step had fewer than PHONON_PF_AUTO_N streams (default
        //   8),
        //          else same: overlap pays at low load, competes with steps and Mimi at high.
        const std::string m = mode ? mode : "auto";
        pf_skip_ = m == "skip";
        pf_same_ = m == "same";
        pf_auto_ = m == "auto";
        const char* an = std::getenv("PHONON_PF_AUTO_N");
        pf_auto_n_ = an ? std::atoi(an) : 8;
    }

    Phase gemv(int pro, int epi, const ggml_tensor* w, GemvArgs a) {
        Phase p{};
        p.kind = K_GEMV;
        p.pro = pro;
        p.epi = epi;
        a.wt = wtype_of(w);
        a.w = w->data;
        a.in = (int)w->ne[0];
        a.out = (int)w->ne[1];
        a.row_bytes = w->nb[1];
        a.params = params_;
        a.ldim = m_.hparams().ldim;
        const int units = a.wt == W_Q8 ? a.in / 4 : (a.wt == W_F16 ? a.in / 2 : a.in);
        a.lanes = 32;
        while (a.lanes > 1 && a.lanes / 2 >= units) a.lanes /= 2;
        p.g = a;
        return p;
    }

    void build_phases() {
        const Hparams& h = m_.hparams();
        const Weights& w = m_.weights();
        const int d = h.d_model, hd = h.head_dim(), C = h.flow_dim;
        auto st = [](size_t n) { return (int)((n + 3) / 4 * 4); };
        const int sd = st(d), sqkv = st(3 * (size_t)d), sattn = st(attn_floats_), sff = st(h.d_ff);
        const int sc = st(C), sada = st(ada_rows_);
        std::vector<Phase>& ph = phases_;
        GemvArgs a{};
        // x = input_linear(prev) + summed conditioners. The previous latent is per KV slot, so
        // the first phase gathers it: prev_ is read through the slot list (see PRO_NONE below).
        a.x = prev_;
        a.x_stride = -1;  // gathered by slot
        a.bias = (const float*)w.input_b->data;
        if (cond_) {  // voice-table checkpoints: the stream's voice, per slot
            a.bias_slot = cond_;
            a.bias_slot_stride = d;
        }
        a.y = x_;
        a.y_stride = sd;
        ph.push_back(gemv(PRO_NONE, EPI_BIAS, w.input_w, a));
        for (int l = 0; l < h.n_layers; ++l) {
            const TfLayer& L = w.lm[l];
            a = GemvArgs{};
            a.x = x_;
            a.x_stride = sd;
            a.ln_w = (const float*)L.ln1_w->data;
            a.ln_b = (const float*)L.ln1_b->data;
            a.eps = 1e-5f;
            a.y = qkv_;
            a.y_stride = sqkv;
            ph.push_back(gemv(PRO_LN, EPI_BIAS, L.qkv, a));
            Phase at{};
            at.kind = K_ATTN;
            at.at = AttnArgs{qkv_,    kc_[l], vc_[l],    slot_stride_, cap_,
                             d,       hd,     h.n_heads, inv_freq_,    1.0f / std::sqrt((float)hd),
                             params_, attn_,  sattn};
            ph.push_back(at);
            a = GemvArgs{};
            a.x = attn_;
            a.x_stride = sattn;
            a.head_dim = hd;
            a.y = x_;
            a.y_stride = sd;
            ph.push_back(gemv(PRO_ATTN, EPI_RESID, L.out, a));
            a = GemvArgs{};
            a.x = x_;
            a.x_stride = sd;
            a.ln_w = (const float*)L.ln2_w->data;
            a.ln_b = (const float*)L.ln2_b->data;
            a.eps = 1e-5f;
            a.y = ff_;
            a.y_stride = sff;
            ph.push_back(gemv(PRO_LN, EPI_GELU, L.ff1, a));
            a = GemvArgs{};
            a.x = ff_;
            a.x_stride = sff;
            a.y = x_;
            a.y_stride = sd;
            ph.push_back(gemv(PRO_NONE, EPI_RESID, L.ff2, a));
        }
        // EOS logit and the flow head's conditioning, both from out_norm(x); then the noise input
        // projection and the adaLN projections.
        a = GemvArgs{};
        a.x = x_;
        a.x_stride = sd;
        a.ln_w = (const float*)w.out_norm_w->data;
        a.ln_b = (const float*)w.out_norm_b->data;
        a.eps = 1e-5f;
        a.bias = (const float*)w.eos_b->data;
        a.y = out_ + h.ldim;
        a.y_stride = 64;
        ph.push_back(gemv(PRO_LN, EPI_BIAS, w.eos_w, a));
        a.bias = (const float*)w.fn_cond_b->data;
        a.y = y_;
        a.y_stride = sc;
        ph.push_back(gemv(PRO_LN, EPI_BIAS, w.fn_cond_w, a));
        a = GemvArgs{};
        a.x = reinterpret_cast<const float*>(
            reinterpret_cast<const char*>(params_) + offsetof(Params, noise));
        a.x_stride = 64;
        a.bias = (const float*)w.fn_in_b->data;
        a.y = xf_;
        a.y_stride = sc;
        ph.push_back(gemv(PRO_NONE, EPI_BIAS, w.fn_in_w, a));
        a = GemvArgs{};
        a.x = y_;
        a.x_stride = sc;
        a.bias = (const float*)w.fn_ada_b->data;
        a.y = ada_;
        a.y_stride = sada;
        ph.push_back(gemv(PRO_SILU, EPI_BIAS, w.fn_ada_w, a));
        for (int i = 0; i < h.flow_depth; ++i) {
            const ResBlockW& r = w.fn_res[i];
            const float* shift = ada_ + (size_t)i * 3 * C;
            a = GemvArgs{};
            a.x = xf_;
            a.x_stride = sc;
            a.ln_w = (const float*)r.ln_w->data;
            a.ln_b = (const float*)r.ln_b->data;
            a.eps = 1e-6f;
            a.shift = shift;
            a.scale = shift + C;
            a.mod_stride = sada;
            a.bias = (const float*)r.mlp0_b->data;
            a.y = hh_;
            a.y_stride = sc;
            ph.push_back(gemv(PRO_LN_MOD, EPI_SILU, r.mlp0_w, a));
            a = GemvArgs{};
            a.x = hh_;
            a.x_stride = sc;
            a.bias = (const float*)r.mlp2_b->data;
            a.gate = shift + 2 * C;
            a.mod_stride = sada;
            a.y = xf_;
            a.y_stride = sc;
            ph.push_back(gemv(PRO_NONE, EPI_GATE_RESID, r.mlp2_w, a));
        }
        const float* shift = ada_ + (size_t)h.flow_depth * 3 * C;
        a = GemvArgs{};
        a.x = xf_;
        a.x_stride = sc;
        a.eps = 1e-6f;
        a.shift = shift;
        a.scale = shift + C;
        a.mod_stride = sada;
        a.bias = (const float*)w.fn_final_b->data;
        a.y = out_;
        a.y_stride = 64;
        a.prev = prev_;
        a.final_noise = h.latent_adds_noise() ? 1 : 0;
        ph.push_back(gemv(PRO_LN_MOD, EPI_FINAL, w.fn_final_w, a));
    }

    // Streams per GEMV block: the group's input vectors must fit the dynamic shared memory.
    static int group_for(int in, int bcap) {
        int g = 1;
        while (g * 2 <= std::min(bcap, kMaxGroup) &&
               (size_t)g * 2 * in * sizeof(float) <= kGemvSmem)
            g *= 2;
        return g;
    }

    template <int PRO, int EPI>
    void launch_gemv(GemvArgs a, int bcap, cudaStream_t s) {
        const int g = group_for(a.in, bcap);
        const int groups = (bcap + g - 1) / g;
        // One row per lane group for small batches (as the single-stream step); with 4+ streams,
        // up to 8 rows while the grid keeps at least two blocks per SM.
        a.rows_per_warp = 1;
        if (bcap >= 4) {
            auto blocks = [&](int r) {
                const int rpb = kWarps * r * (32 / a.lanes);
                return (a.out + rpb - 1) / rpb * groups;
            };
            while (a.rows_per_warp < 8 && blocks(a.rows_per_warp * 2) >= 2 * sm_count_)
                a.rows_per_warp *= 2;
        }
        const int rows_per_block = kWarps * a.rows_per_warp * (32 / a.lanes);
        const dim3 grid((a.out + rows_per_block - 1) / rows_per_block, groups);
        const size_t smem = (size_t)g * a.in * sizeof(float);
        switch (g) {
            case 1:
                gemv_kernel<PRO, EPI, 1><<<grid, kThreads, smem, s>>>(a);
                break;
            case 2:
                gemv_kernel<PRO, EPI, 2><<<grid, kThreads, smem, s>>>(a);
                break;
            case 4:
                gemv_kernel<PRO, EPI, 4><<<grid, kThreads, smem, s>>>(a);
                break;
            default:
                gemv_kernel<PRO, EPI, 8><<<grid, kThreads, smem, s>>>(a);
                break;
        }
    }

    void launch_phase(const Phase& p, int bcap, cudaStream_t s) {
        if (p.kind == K_ATTN) {
            attn_kernel<<<dim3(p.at.n_heads * kAttnSplit, bcap), kThreads, 0, s>>>(p.at);
            return;
        }
        const GemvArgs& a = p.g;
        switch (p.pro * 16 + p.epi) {
            case PRO_NONE * 16 + EPI_BIAS:
                if (a.x_stride < 0)
                    launch_gemv<PRO_GATHER, EPI_BIAS>(a, bcap, s);
                else
                    launch_gemv<PRO_NONE, EPI_BIAS>(a, bcap, s);
                break;
            case PRO_LN * 16 + EPI_BIAS:
                launch_gemv<PRO_LN, EPI_BIAS>(a, bcap, s);
                break;
            case PRO_ATTN * 16 + EPI_RESID:
                launch_gemv<PRO_ATTN, EPI_RESID>(a, bcap, s);
                break;
            case PRO_LN * 16 + EPI_GELU:
                launch_gemv<PRO_LN, EPI_GELU>(a, bcap, s);
                break;
            case PRO_NONE * 16 + EPI_RESID:
                launch_gemv<PRO_NONE, EPI_RESID>(a, bcap, s);
                break;
            case PRO_SILU * 16 + EPI_BIAS:
                launch_gemv<PRO_SILU, EPI_BIAS>(a, bcap, s);
                break;
            case PRO_LN_MOD * 16 + EPI_SILU:
                launch_gemv<PRO_LN_MOD, EPI_SILU>(a, bcap, s);
                break;
            case PRO_NONE * 16 + EPI_GATE_RESID:
                launch_gemv<PRO_NONE, EPI_GATE_RESID>(a, bcap, s);
                break;
            case PRO_LN_MOD * 16 + EPI_FINAL:
                launch_gemv<PRO_LN_MOD, EPI_FINAL>(a, bcap, s);
                break;
            default:
                throw std::runtime_error("phonon CUDA: unknown phase");
        }
    }

    // One step of bcap streams from pinned slot ps, queued on s (captured, or run directly).
    void record(int bcap, int ps, cudaStream_t s) {
        const size_t in_bytes = offsetof(Params, noise) + (size_t)bcap * sizeof(float) * 64;
        PHONON_CUDA_CHECK(
            cudaMemcpyAsync(params_, params_host_ + ps, in_bytes, cudaMemcpyHostToDevice, s));
        for (const Phase& p : phases_) launch_phase(p, bcap, s);
        PHONON_CUDA_CHECK(cudaMemcpyAsync(
            out_host_ + (size_t)ps * bmax_ * 64, out_, (size_t)bcap * 64 * sizeof(float),
            cudaMemcpyDeviceToHost, s));
    }

    // Captures the graphs of batch bucket 2^bucket on the (drained) side stream; steps of other
    // buckets may still be running on stream_. The bucket's graphs are published together, once
    // all of them are instantiated; a failure leaves no trace (the next step tries again).
    void ensure_bucket(int bucket) {
        if (bucket >= n_buckets_)
            throw std::runtime_error("phonon CUDA: batch bucket out of range");
        const size_t i0 = (size_t)bucket * kSlots;
        if (graph_[i0])
            return;
        PHONON_CUDA_CHECK(cudaStreamSynchronize(side_stream_));
        cudaGraph_t g[kSlots] = {};
        cudaGraphExec_t e[kSlots] = {};
        try {
            for (int ps = 0; ps < kSlots; ++ps) {
                PHONON_CUDA_CHECK(
                    cudaStreamBeginCapture(side_stream_, cudaStreamCaptureModeThreadLocal));
                try {
                    record(1 << bucket, ps, side_stream_);
                }
                catch (...) {
                    cudaGraph_t partial = nullptr;  // end the capture, so the stream is usable
                    if (cudaStreamEndCapture(side_stream_, &partial) == cudaSuccess && partial)
                        cudaGraphDestroy(partial);
                    (void)cudaGetLastError();
                    throw;
                }
                PHONON_CUDA_CHECK(cudaStreamEndCapture(side_stream_, &g[ps]));
                PHONON_CUDA_CHECK(cudaGraphInstantiate(&e[ps], g[ps], 0));
            }
        }
        catch (...) {
            for (int ps = 0; ps < kSlots; ++ps) {
                if (e[ps])
                    cudaGraphExecDestroy(e[ps]);
                if (g[ps])
                    cudaGraphDestroy(g[ps]);
            }
            throw;
        }
        for (int ps = 0; ps < kSlots; ++ps) {
            graph_[i0 + ps] = g[ps];
            exec_[i0 + ps] = e[ps];
            exec_epoch_[i0 + ps] = idle_epoch_;
        }
    }

    // Launches the graph of bucket `bucket`, pinned slot ps, on stream_. On integrated GPUs
    // (Jetson Thor), an executable can fault or give wrong results after the GPU power-gates
    // while idle, and a new instance of the same graph is correct (the ggml-cuda patch
    // "re-instantiate CUDA graphs that sat idle on integrated GPUs"). The same policy here: a
    // pause between launches longer than GGML_CUDA_GRAPH_REINSTANTIATE_AFTER_MS (default 250 ms
    // on integrated GPUs, off on discrete ones) starts a new idle epoch, and executables from an
    // earlier epoch are instantiated again before they run. Only this object's launches count, so
    // it errs toward re-instantiating. If that fails, the step's kernels run directly.
    void launch(int bucket, int ps) {
        const size_t i = (size_t)bucket * kSlots + ps;
        if (reinstantiate_after_us_ > 0) {
            const int64_t now = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count();
            if (last_launch_us_ != 0 && now - last_launch_us_ > reinstantiate_after_us_)
                ++idle_epoch_;
            last_launch_us_ = now;
            if (exec_[i] && exec_epoch_[i] != idle_epoch_) {
                cudaGraphExecDestroy(exec_[i]);  // freed once a launch still in flight is done
                exec_[i] = nullptr;
            }
            if (!exec_[i]) {
                const cudaError_t err = cudaGraphInstantiate(&exec_[i], graph_[i], 0);
                if (err != cudaSuccess) {
                    (void)cudaGetLastError();
                    exec_[i] = nullptr;
                    if (!warned_instantiate_) {
                        warned_instantiate_ = true;
                        std::fprintf(
                            stderr,
                            "phonon CUDA: cudaGraphInstantiate failed (%s), running the step "
                            "directly\n",
                            cudaGetErrorString(err));
                    }
                    record(1 << bucket, ps, stream_);  // the next launch tries again
                    return;
                }
                exec_epoch_[i] = idle_epoch_;
            }
        }
        PHONON_CUDA_CHECK(cudaGraphLaunch(exec_[i], stream_));
    }

    // GGML_CUDA_GRAPH_REINSTANTIATE_AFTER_MS, as ggml-cuda reads it: microseconds, or -1 if unset
    // or invalid.
    static int64_t reinstantiate_env_us() {
        static const int64_t us = [] {
            const char* value = std::getenv("GGML_CUDA_GRAPH_REINSTANTIATE_AFTER_MS");
            if (value == nullptr || value[0] == '\0')
                return (int64_t)-1;
            char* end = nullptr;
            const long long ms = std::strtoll(value, &end, 10);
            return end == value || *end != '\0' || ms < 0 ? (int64_t)-1 : (int64_t)ms * 1000;
        }();
        return us;
    }

    // After a failed step wait the stream's state is unknown (see collect()).
    void check_usable() const {
        if (failed_)
            throw std::runtime_error("phonon CUDA: flow step unusable after an earlier error");
    }

    const Model& m_;
    float* prev_ = nullptr;
    float* cond_ = nullptr;  // [slot][d_model] per-slot input bias (voice-table checkpoints)
    int cap_ = 0;
    int n_slots_ = 1;
    size_t slot_stride_ = 0;
    int max_batch_ = 1;
    int bmax_ = 1;
    int n_buckets_ = 0;
    int ada_rows_ = 0;
    int attn_floats_ = 0;
    int sm_count_ = 1;
    std::vector<__half*> kc_, vc_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t side_stream_ = nullptr;
    float* scratch_ = nullptr;
    float *x_ = nullptr, *qkv_ = nullptr, *attn_ = nullptr, *ff_ = nullptr, *y_ = nullptr;
    float *xf_ = nullptr, *hh_ = nullptr, *ada_ = nullptr, *out_ = nullptr, *inv_freq_ = nullptr;
    Params* params_ = nullptr;
    Params* params_host_ = nullptr;
    float* out_host_ = nullptr;
    std::vector<Phase> phases_;
    static constexpr int kSlots = 3;
    std::vector<cudaGraph_t> graph_;
    std::vector<cudaGraphExec_t> exec_;
    std::vector<uint64_t> exec_epoch_;    // idle_epoch_ when exec_[i] was instantiated
    int64_t reinstantiate_after_us_ = 0;  // 0: never (discrete GPUs by default)
    int64_t last_launch_us_ = 0;
    uint64_t idle_epoch_ = 0;
    bool failed_ = false;  // a step wait failed: no further work
    bool warned_instantiate_ = false;
    cudaEvent_t done_[kSlots] = {};
    cudaEvent_t copied_ = nullptr;  // last start_slot copies
    // Batched prefill scratch (allocated on first use).
    float *pf_x_ = nullptr, *pf_qkv_ = nullptr, *pf_a_ = nullptr, *pf_h_ = nullptr,
          *pf_p_ = nullptr;
    int* pf_meta_ = nullptr;
    int* pf_meta_host_ = nullptr;
    static constexpr uint64_t kPfEvents = 64;  // ring of per-launch prefill events
    static constexpr int kPfMetaRing = 8;      // pinned metadata buffers (<= kPfEvents)
    cudaStream_t pf_last_stream_ = nullptr;    // stream of the last prefill launch
    cudaStream_t pf_stream_ = nullptr;
    cudaEvent_t pf_events_[kPfEvents] = {};
    uint64_t pf_ticket_ = 0;  // launches so far; ticket t uses pf_events_[t % kPfEvents]
    bool pf_skip_ = false;
    bool pf_same_ = false;
    bool pf_auto_ = true;
    int pf_auto_n_ = 8;
    int last_batch_ = 0;  // streams in the last submitted step
    cudaEvent_t pf_event(uint64_t t) const { return pf_events_[t % kPfEvents]; }
    int batch_n_[kSlots] = {};
    int head_ = 0;     // oldest outstanding slot
    int pending_ = 0;  // steps submitted and not yet collected
};

bool
supported(const Model& m, const std::vector<ggml_tensor*>& k, int capacity) {
    const Hparams& h = m.hparams();
    const Weights& w = m.weights();
    // The kernels read the model's buffers as CUDA device memory: is_gpu() is also true for
    // another GPU backend (Vulkan, in a build with both).
#if defined(GGML_USE_CUDA)
    if (!m.is_gpu() || !ggml_backend_is_cuda(m.flow_backend()))
        return false;
#else
    return false;
#endif
    if (k.empty() || k[0]->type != GGML_TYPE_F16)
        return false;
    if (h.ldim > 64 || h.d_ff > kMaxIn || h.d_model > kMaxIn || h.flow_dim > kMaxIn)
        return false;
    if (h.head_dim() > 64 || h.head_dim() % 8 != 0)
        return false;
    if (capacity / kAttnSplit + 1 > kMaxIn)
        return false;
    std::vector<const ggml_tensor*> lin = {w.input_w,  w.eos_w,   w.fn_cond_w,
                                           w.fn_ada_w, w.fn_in_w, w.fn_final_w};
    for (const TfLayer& L : w.lm) {
        lin.insert(lin.end(), {L.qkv, L.out, L.ff1, L.ff2});
    }
    for (const ResBlockW& r : w.fn_res) {
        lin.insert(lin.end(), {r.mlp0_w, r.mlp2_w});
    }
    for (const ggml_tensor* t : lin) {
        if (wtype_of(t) < 0 || !ggml_is_contiguous(t) || t->ne[0] % 4 != 0 || t->ne[0] > kMaxIn)
            return false;
    }
    for (const ggml_tensor* t :
         {w.input_b, w.out_norm_w, w.out_norm_b, w.eos_b, w.fn_cond_b, w.fn_ada_b, w.fn_in_b,
          w.fn_final_b}) {
        if (t->type != GGML_TYPE_F32)
            return false;
    }
    return true;
}

}  // namespace

std::unique_ptr<CudaFlowStep>
make_cuda_flow_step(
    const Model& model, ggml_tensor* prev, ggml_tensor* cond, const std::vector<ggml_tensor*>& k,
    const std::vector<ggml_tensor*>& v, int capacity, int n_slots, int max_batch) {
    if (std::getenv("PHONON_GGML_STEP") || !supported(model, k, capacity))
        return nullptr;
    return std::make_unique<CudaFlowStepImpl>(
        model, prev, cond, k, v, capacity, n_slots, max_batch);
}

}  // namespace nemo_speech::tts::phonon
