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
// any G, so a stream's results do not depend on which other streams share the step. (A persistent megakernel with a
// software grid barrier between phases was tried and was slower: on this GPU a barrier plus the
// per-block input prologue costs about as much as a kernel boundary inside a graph.)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "phonon/flow_step_cuda.h"
#include "phonon/model.h"

namespace nemo_speech::tts::phonon {

namespace {

#define PHONON_CUDA_CHECK(expr)                                                            \
    do {                                                                                   \
        cudaError_t err_ = (expr);                                                         \
        if (err_ != cudaSuccess) {                                                         \
            throw std::runtime_error(std::string("phonon CUDA: ") + #expr + ": " +         \
                                     cudaGetErrorString(err_));                            \
        }                                                                                  \
    } while (0)

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxIn = 2048;  // largest GEMV input (d_ff); also the attention score buffer
constexpr int kQ8Block = 32;
constexpr int kQ8Bytes = 34;  // half scale + 32 int8
constexpr int kAttnSplit = 4; // key blocks per head, merged in the out-projection prologue

enum WType { W_F32 = 0, W_F16 = 1, W_Q8 = 2 };
// PRO_GATHER: the input is the previous latent of the stream's KV slot, prev[slot][ldim].
enum Pro { PRO_NONE = 0, PRO_LN = 1, PRO_LN_MOD = 2, PRO_SILU = 3, PRO_ATTN = 4, PRO_GATHER = 5 };
enum Epi { EPI_BIAS = 0, EPI_RESID = 1, EPI_GELU = 2, EPI_SILU = 3, EPI_GATE_RESID = 4, EPI_FINAL = 5 };
enum Kind { K_GEMV = 0, K_ATTN = 1 };

constexpr int kMaxBatch = 32;    // streams per step
constexpr int kMaxGroup = 8;     // streams per GEMV block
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
    const float* x;        // input [in]
    int x_stride;
    const float* ln_w;     // prologue layer norm (optional affine)
    const float* ln_b;
    float eps;
    const float* shift;    // prologue modulate: x * (1 + scale) + shift
    const float* scale;
    int mod_stride;        // shift/scale/gate stride
    const void* w;         // [out][in] rows
    size_t row_bytes;
    int wt;
    int in;
    int out;
    int lanes;             // lanes per row (power of two <= 32)
    int rows_per_warp;     // rows each lane group computes in turn (set per launch)
    const float* bias;     // optional
    float* y;              // output [out] (in place for residual epilogues)
    int y_stride;
    const float* gate;     // EPI_GATE_RESID
    const Params* params;  // stream count; EPI_FINAL: noise and KV slots
    float* prev;           // EPI_FINAL: also store the latent here, [slot][ldim]
    int ldim;
    int head_dim;          // PRO_ATTN: x holds [heads][kAttnSplit][head_dim + 2] partials
};

struct AttnArgs {
    const float* qkv;      // stream b: qkv + b * 3 * d_model
    __half* kc;            // slot s: kc + s * slot_stride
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
    if (lane == 0) red[warp] = v;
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
    const float* x = PRO == PRO_GATHER ? a.x + (size_t)a.params->slot[b] * a.ldim
                                       : a.x + (size_t)b * a.x_stride;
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
            if (a.ln_w) v *= a.ln_w[i];
            if (a.ln_b) v += a.ln_b[i];
            if (PRO == PRO_LN_MOD) v = v * (1.0f + scale[i]) + shift[i];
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
    const float v = acc + (a.bias ? a.bias[row] : 0.0f);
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
        const float lat = a.params->noise[b][row] + v;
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
    if (row < a.out) row_dot<WT, G>(a, xs, row, sub, acc);
#pragma unroll
    for (int g = 0; g < G; ++g) {
        for (int o = a.lanes / 2; o > 0; o >>= 1) acc[g] += __shfl_xor_sync(0xffffffffu, acc[g], o, a.lanes);
    }
    if (sub == 0 && row < a.out) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g < ng) epilogue<EPI>(a, row, acc[g], b0 + g);
        }
    }
}

template <int WT, int EPI, int G>
__device__ __forceinline__ void
gemv_rows(const GemvArgs& a, const float* xs, int b0, int ng) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int sub = lane % a.lanes, slot = lane / a.lanes;
    if (a.rows_per_warp == 1) {
        gemv_row<WT, EPI, G>(a, xs, b0, ng, (blockIdx.x * kWarps + warp) * (32 / a.lanes) + slot, sub);
        return;
    }
    for (int rr = 0; rr < a.rows_per_warp; ++rr) {
        const int row = ((blockIdx.x * kWarps + warp) * a.rows_per_warp + rr) * (32 / a.lanes) + slot;
        float acc[G];
#pragma unroll
        for (int g = 0; g < G; ++g) acc[g] = 0.0f;
        if (row < a.out) row_dot<WT, G>(a, xs, row, sub, acc);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            for (int o = a.lanes / 2; o > 0; o >>= 1) acc[g] += __shfl_xor_sync(0xffffffffu, acc[g], o, a.lanes);
        }
        if (sub == 0 && row < a.out) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                if (g < ng) epilogue<EPI>(a, row, acc[g], b0 + g);
            }
        }
    }
}

template <int PRO, int EPI, int G>
__global__ void __launch_bounds__(kThreads)
gemv_kernel(GemvArgs a) {
    extern __shared__ float4 dyn_smem[];
    float* xs = reinterpret_cast<float*>(dyn_smem);
    __shared__ float red[2 * kWarps];
    const int b0 = blockIdx.y * G;
    const int n = a.params->n;
    if (b0 >= n) return;
    const int ng = min(G, n - b0);
    for (int g = 0; g < ng; ++g) prologue<PRO>(a, xs + g * a.in, red, b0 + g);
    __syncthreads();
    if (a.wt == W_Q8) gemv_rows<W_Q8, EPI, G>(a, xs, b0, ng);
    else if (a.wt == W_F16) gemv_rows<W_F16, EPI, G>(a, xs, b0, ng);
    else gemv_rows<W_F32, EPI, G>(a, xs, b0, ng);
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
    if (lane == 0) sm.red[warp] = mx;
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

__global__ void __launch_bounds__(kThreads)
attn_kernel(AttnArgs at) {
    __shared__ Smem sm;
    if ((int)blockIdx.y >= at.params->n) return;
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

class CudaFlowStepImpl final : public CudaFlowStep {
   public:
    CudaFlowStepImpl(
        const Model& m, ggml_tensor* prev, const std::vector<ggml_tensor*>& k,
        const std::vector<ggml_tensor*>& v, int capacity, int n_slots, int max_batch)
        : m_(m), prev_((float*)prev->data), cap_(capacity), n_slots_(n_slots) {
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
        PHONON_CUDA_CHECK(cudaStreamCreateWithFlags(&side_stream_, cudaStreamNonBlocking));
        ada_rows_ = (int)m.weights().fn_ada_w->ne[1];
        attn_floats_ = h.n_heads * kAttnSplit * (h.head_dim() + 2);
        auto round4 = [](size_t n) { return (n + 3) / 4 * 4; };
        const size_t per_stream = round4(h.d_model) + round4(3 * (size_t)h.d_model) + round4(attn_floats_) +
                                  round4(h.d_ff) + 3 * round4(h.flow_dim) + round4(ada_rows_) + 64;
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
        PHONON_CUDA_CHECK(cudaMemcpy(inv_freq_, inv.data(), inv.size() * sizeof(float), cudaMemcpyHostToDevice));
        PHONON_CUDA_CHECK(cudaMallocHost(&params_host_, kSlots * sizeof(Params)));
        PHONON_CUDA_CHECK(cudaMallocHost(&out_host_, (size_t)kSlots * bmax_ * 64 * sizeof(float)));
        for (int i = 0; i < kSlots; ++i) {
            PHONON_CUDA_CHECK(cudaEventCreateWithFlags(&done_[i], cudaEventDisableTiming));
        }
        PHONON_CUDA_CHECK(cudaEventCreateWithFlags(&copied_, cudaEventDisableTiming));
        graph_.assign((size_t)n_buckets_ * kSlots, nullptr);
        exec_.assign((size_t)n_buckets_ * kSlots, nullptr);
        build_phases();
        ensure_bucket(0);
    }

    ~CudaFlowStepImpl() override {
        if (stream_) cudaStreamSynchronize(stream_);
        for (size_t i = 0; i < exec_.size(); ++i) {
            if (exec_[i]) cudaGraphExecDestroy(exec_[i]);
            if (graph_[i]) cudaGraphDestroy(graph_[i]);
        }
        for (int i = 0; i < kSlots; ++i) {
            if (done_[i]) cudaEventDestroy(done_[i]);
        }
        if (copied_) cudaEventDestroy(copied_);
        if (params_host_) cudaFreeHost(params_host_);
        if (out_host_) cudaFreeHost(out_host_);
        if (scratch_) cudaFree(scratch_);
        if (side_stream_) cudaStreamDestroy(side_stream_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    int slots() const override { return kSlots; }
    int max_batch() const override { return max_batch_; }
    int pending() const override { return pending_; }

    void submit(int n, const int* slot, const int* pos, const float* noise) override {
        if (n < 1 || n > max_batch_) throw std::runtime_error("phonon CUDA: bad step batch size");
        if (pending_ >= kSlots) throw std::runtime_error("phonon CUDA: too many steps in flight");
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
        PHONON_CUDA_CHECK(cudaGraphLaunch(exec_[(size_t)bucket * kSlots + ps], stream_));
        PHONON_CUDA_CHECK(cudaEventRecord(done_[ps], stream_));
        batch_n_[ps] = n;
        ++pending_;
    }

    int collect(float* latents, float* eos) override {
        if (pending_ == 0) throw std::runtime_error("phonon CUDA: nothing to collect");
        const int ps = head_;
        PHONON_CUDA_CHECK(cudaEventSynchronize(done_[ps]));
        const int ldim = m_.hparams().ldim;
        const int n = batch_n_[ps];
        const float* o = out_host_ + (size_t)ps * bmax_ * 64;
        for (int b = 0; b < n; ++b) {
            std::memcpy(latents + (size_t)b * ldim, o + (size_t)b * 64, (size_t)ldim * sizeof(float));
            eos[b] = o[(size_t)b * 64 + ldim];
        }
        head_ = (head_ + 1) % kSlots;
        --pending_;
        return n;
    }

    void start_slot(
        int slot, const std::vector<ggml_tensor*>& k, const std::vector<ggml_tensor*>& v,
        int rows) override {
        const Hparams& h = m_.hparams();
        const int hd = h.head_dim();
        if (slot < 0 || slot >= n_slots_ || rows <= 0 || rows > cap_ || k.size() != kc_.size()) {
            throw std::runtime_error("phonon CUDA: bad KV prefix copy");
        }
        // No queued step uses this slot, so the copies run right away on the side stream and
        // later steps wait for them.
        const size_t row_bytes = (size_t)hd * sizeof(__half);
        for (size_t l = 0; l < kc_.size(); ++l) {
            for (int kv = 0; kv < 2; ++kv) {
                const ggml_tensor* src = kv ? v[l] : k[l];
                if (src->type != GGML_TYPE_F16 || src->ne[0] != hd || src->ne[1] < rows) {
                    throw std::runtime_error("phonon CUDA: KV prefix source layout");
                }
                __half* dst = (kv ? vc_[l] : kc_[l]) + (size_t)slot * slot_stride_;
                PHONON_CUDA_CHECK(cudaMemcpy2DAsync(
                    dst, (size_t)cap_ * row_bytes, src->data, src->nb[2], rows * row_bytes, h.n_heads,
                    cudaMemcpyDeviceToDevice, side_stream_));
            }
        }
        const int ldim = h.ldim;
        PHONON_CUDA_CHECK(cudaMemcpyAsync(prev_ + (size_t)slot * ldim, m_.weights().bos->data,
                                          ldim * sizeof(float), cudaMemcpyDeviceToDevice, side_stream_));
        PHONON_CUDA_CHECK(cudaEventRecord(copied_, side_stream_));
        PHONON_CUDA_CHECK(cudaStreamWaitEvent(stream_, copied_, 0));
    }

    void wait_copies() override { PHONON_CUDA_CHECK(cudaEventSynchronize(copied_)); }

    void synchronize() override { PHONON_CUDA_CHECK(cudaStreamSynchronize(stream_)); }

   private:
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
            at.at = AttnArgs{qkv_, kc_[l], vc_[l], slot_stride_, cap_, d, hd, h.n_heads, inv_freq_,
                             1.0f / std::sqrt((float)hd), params_, attn_, sattn};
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
        a.x = reinterpret_cast<const float*>(reinterpret_cast<const char*>(params_) + offsetof(Params, noise));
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
        ph.push_back(gemv(PRO_LN_MOD, EPI_FINAL, w.fn_final_w, a));
    }

    // Streams per GEMV block: the group's input vectors must fit the dynamic shared memory.
    static int group_for(int in, int bcap) {
        int g = 1;
        while (g * 2 <= std::min(bcap, kMaxGroup) && (size_t)g * 2 * in * sizeof(float) <= kGemvSmem) g *= 2;
        return g;
    }

    template <int PRO, int EPI>
    void launch_gemv(GemvArgs a, int bcap) {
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
            while (a.rows_per_warp < 8 && blocks(a.rows_per_warp * 2) >= 2 * sm_count_) a.rows_per_warp *= 2;
        }
        const int rows_per_block = kWarps * a.rows_per_warp * (32 / a.lanes);
        const dim3 grid((a.out + rows_per_block - 1) / rows_per_block, groups);
        const size_t smem = (size_t)g * a.in * sizeof(float);
        switch (g) {
            case 1: gemv_kernel<PRO, EPI, 1><<<grid, kThreads, smem, stream_>>>(a); break;
            case 2: gemv_kernel<PRO, EPI, 2><<<grid, kThreads, smem, stream_>>>(a); break;
            case 4: gemv_kernel<PRO, EPI, 4><<<grid, kThreads, smem, stream_>>>(a); break;
            default: gemv_kernel<PRO, EPI, 8><<<grid, kThreads, smem, stream_>>>(a); break;
        }
    }

    void launch_phase(const Phase& p, int bcap) {
        if (p.kind == K_ATTN) {
            attn_kernel<<<dim3(p.at.n_heads * kAttnSplit, bcap), kThreads, 0, stream_>>>(p.at);
            return;
        }
        const GemvArgs& a = p.g;
        switch (p.pro * 16 + p.epi) {
            case PRO_NONE * 16 + EPI_BIAS:
                if (a.x_stride < 0) launch_gemv<PRO_GATHER, EPI_BIAS>(a, bcap);
                else launch_gemv<PRO_NONE, EPI_BIAS>(a, bcap);
                break;
            case PRO_LN * 16 + EPI_BIAS: launch_gemv<PRO_LN, EPI_BIAS>(a, bcap); break;
            case PRO_ATTN * 16 + EPI_RESID: launch_gemv<PRO_ATTN, EPI_RESID>(a, bcap); break;
            case PRO_LN * 16 + EPI_GELU: launch_gemv<PRO_LN, EPI_GELU>(a, bcap); break;
            case PRO_NONE * 16 + EPI_RESID: launch_gemv<PRO_NONE, EPI_RESID>(a, bcap); break;
            case PRO_SILU * 16 + EPI_BIAS: launch_gemv<PRO_SILU, EPI_BIAS>(a, bcap); break;
            case PRO_LN_MOD * 16 + EPI_SILU: launch_gemv<PRO_LN_MOD, EPI_SILU>(a, bcap); break;
            case PRO_NONE * 16 + EPI_GATE_RESID: launch_gemv<PRO_NONE, EPI_GATE_RESID>(a, bcap); break;
            case PRO_LN_MOD * 16 + EPI_FINAL: launch_gemv<PRO_LN_MOD, EPI_FINAL>(a, bcap); break;
            default: throw std::runtime_error("phonon CUDA: unknown phase");
        }
    }

    void record(int bcap, int ps) {
        const size_t in_bytes = offsetof(Params, noise) + (size_t)bcap * sizeof(float) * 64;
        PHONON_CUDA_CHECK(cudaMemcpyAsync(params_, params_host_ + ps, in_bytes, cudaMemcpyHostToDevice, stream_));
        for (const Phase& p : phases_) launch_phase(p, bcap);
        PHONON_CUDA_CHECK(cudaMemcpyAsync(out_host_ + (size_t)ps * bmax_ * 64, out_, (size_t)bcap * 64 * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream_));
    }

    // Captures the graphs of batch bucket 2^bucket on the (drained) side stream; steps of other
    // buckets may still be running on stream_.
    void ensure_bucket(int bucket) {
        if (bucket >= n_buckets_) throw std::runtime_error("phonon CUDA: batch bucket out of range");
        if (exec_[(size_t)bucket * kSlots]) return;
        PHONON_CUDA_CHECK(cudaStreamSynchronize(side_stream_));
        cudaStream_t run = stream_;
        stream_ = side_stream_;
        for (int ps = 0; ps < kSlots; ++ps) {
            const size_t i = (size_t)bucket * kSlots + ps;
            PHONON_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            record(1 << bucket, ps);
            PHONON_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph_[i]));
            PHONON_CUDA_CHECK(cudaGraphInstantiate(&exec_[i], graph_[i], 0));
        }
        stream_ = run;
    }

    const Model& m_;
    float* prev_ = nullptr;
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
    cudaEvent_t done_[kSlots] = {};
    cudaEvent_t copied_ = nullptr;  // last start_slot copies
    int batch_n_[kSlots] = {};
    int head_ = 0;     // oldest outstanding slot
    int pending_ = 0;  // steps submitted and not yet collected
};

bool
supported(const Model& m, const std::vector<ggml_tensor*>& k, int capacity) {
    const Hparams& h = m.hparams();
    const Weights& w = m.weights();
    if (!m.is_gpu() || k.empty() || k[0]->type != GGML_TYPE_F16) return false;
    if (h.ldim > 64 || h.d_ff > kMaxIn || h.d_model > kMaxIn || h.flow_dim > kMaxIn) return false;
    if (h.head_dim() > 64 || h.head_dim() % 8 != 0) return false;
    if (capacity / kAttnSplit + 1 > kMaxIn) return false;
    std::vector<const ggml_tensor*> lin = {w.input_w, w.eos_w, w.fn_cond_w, w.fn_ada_w, w.fn_in_w, w.fn_final_w};
    for (const TfLayer& L : w.lm) {
        lin.insert(lin.end(), {L.qkv, L.out, L.ff1, L.ff2});
    }
    for (const ResBlockW& r : w.fn_res) {
        lin.insert(lin.end(), {r.mlp0_w, r.mlp2_w});
    }
    for (const ggml_tensor* t : lin) {
        if (wtype_of(t) < 0 || !ggml_is_contiguous(t) || t->ne[0] % 4 != 0 || t->ne[0] > kMaxIn) return false;
    }
    for (const ggml_tensor* t : {w.input_b, w.out_norm_w, w.out_norm_b, w.eos_b, w.fn_cond_b, w.fn_ada_b, w.fn_in_b, w.fn_final_b}) {
        if (t->type != GGML_TYPE_F32) return false;
    }
    return true;
}

}  // namespace

std::unique_ptr<CudaFlowStep>
make_cuda_flow_step(
    const Model& model, ggml_tensor* prev, const std::vector<ggml_tensor*>& k,
    const std::vector<ggml_tensor*>& v, int capacity, int n_slots, int max_batch) {
    if (std::getenv("PHONON_GGML_STEP") || !supported(model, k, capacity)) return nullptr;
    return std::make_unique<CudaFlowStepImpl>(model, prev, k, v, capacity, n_slots, max_batch);
}

}  // namespace nemo_speech::tts::phonon
