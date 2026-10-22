// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The step is a fixed list of phases (GEMVs with fused prologues/epilogues, and the attention of
// each layer), built once on the host and launched as one kernel per phase. It is captured into
// CUDA graphs (one per in-flight slot), with the per-step position/noise uploaded and the
// latent/EOS logit read back by memcpy nodes on pinned memory. (A persistent megakernel with a
// software grid barrier between phases was tried and was slower: on this GPU a barrier plus the
// per-block input prologue costs about as much as a kernel boundary inside a graph.)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
enum Pro { PRO_NONE = 0, PRO_LN = 1, PRO_LN_MOD = 2, PRO_SILU = 3, PRO_ATTN = 4 };
enum Epi { EPI_BIAS = 0, EPI_RESID = 1, EPI_GELU = 2, EPI_SILU = 3, EPI_GATE_RESID = 4, EPI_FINAL = 5 };
enum Kind { K_GEMV = 0, K_ATTN = 1 };

struct Params {
    int pos;
    float noise[64];
};

struct GemvArgs {
    const float* x;        // input [in]
    const float* ln_w;     // prologue layer norm (optional affine)
    const float* ln_b;
    float eps;
    const float* shift;    // prologue modulate: x * (1 + scale) + shift
    const float* scale;
    const void* w;         // [out][in] rows
    size_t row_bytes;
    int wt;
    int in;
    int out;
    int lanes;             // lanes per row (power of two <= 32)
    const float* bias;     // optional
    float* y;              // output [out] (in place for residual epilogues)
    const float* gate;     // EPI_GATE_RESID
    const Params* params;  // EPI_FINAL: noise
    float* prev;           // EPI_FINAL: also store the latent here
    int head_dim;          // PRO_ATTN: x holds [heads][kAttnSplit][head_dim + 2] partials
};

struct AttnArgs {
    const float* qkv;
    __half* kc;
    __half* vc;
    int cap;
    int d_model;
    int head_dim;
    int n_heads;
    const float* inv_freq;
    float scale;
    const Params* params;
    float* out;  // [heads][kAttnSplit][head_dim + 2]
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

// Builds the GEMV input vector in shared memory (every block of the phase does this).
template <int PRO>
__device__ void
prologue(const GemvArgs& a, Smem& sm) {
    float* xs = sm.xs;
    const int tid = threadIdx.x;
    __syncthreads();  // xs may still be in use by the previous phase
    if (PRO == PRO_ATTN) {
        // Merge the per-split softmax partials: stride head_dim + 2 = [acc..., max, sum].
        const int stride = a.head_dim + 2;
        for (int i = tid; i < a.in; i += kThreads) {
            const int hh = i / a.head_dim, d = i % a.head_dim;
            const float* p = a.x + (size_t)hh * kAttnSplit * stride;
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
        for (int i = tid; i < a.in; i += kThreads) xs[i] = PRO == PRO_SILU ? silu(a.x[i]) : a.x[i];
    }
    if (PRO == PRO_LN || PRO == PRO_LN_MOD) {
        __syncthreads();
        float s = 0.0f, q = 0.0f;
        for (int i = tid; i < a.in; i += kThreads) {
            s += xs[i];
            q += xs[i] * xs[i];
        }
        const float2 sq = block_sum2(s, q, sm.red);
        const float mean = sq.x / a.in;
        const float inv = rsqrtf(fmaxf(sq.y / a.in - mean * mean, 0.0f) + a.eps);
        for (int i = tid; i < a.in; i += kThreads) {
            float v = (xs[i] - mean) * inv;
            if (a.ln_w) v *= a.ln_w[i];
            if (a.ln_b) v += a.ln_b[i];
            if (PRO == PRO_LN_MOD) v = v * (1.0f + a.scale[i]) + a.shift[i];
            xs[i] = v;
        }
    }
    __syncthreads();
}

template <int WT>
__device__ __forceinline__ float
row_dot(const GemvArgs& a, const float* xs, int row, int sub) {
    float acc = 0.0f;
    const char* base = (const char*)a.w + (size_t)row * a.row_bytes;
    if (WT == W_Q8) {
        // Each lane takes 4 consecutive weights at a time; consecutive lanes read consecutive
        // weights and activations (no shared-memory bank conflicts).
#pragma unroll 4
        for (int i = sub * 4; i < a.in; i += a.lanes * 4) {
            const char* blk = base + (size_t)(i / kQ8Block) * kQ8Bytes;
            const float d = __half2float(*(const __half*)blk);
            // Quants are only 2-byte aligned (34-byte blocks): two 16-bit loads.
            const short* qp = (const short*)(blk + 2 + (i % kQ8Block));
            const short lo = qp[0], hi = qp[1];
            const float4 xv = *(const float4*)(xs + i);
            acc += d * ((float)(signed char)(lo & 0xff) * xv.x + (float)(signed char)(lo >> 8) * xv.y +
                        (float)(signed char)(hi & 0xff) * xv.z + (float)(signed char)(hi >> 8) * xv.w);
        }
    } else if (WT == W_F16) {
        const __half2* w2 = (const __half2*)base;
#pragma unroll 4
        for (int i = sub; i < a.in / 2; i += a.lanes) {
            const float2 wv = __half22float2(w2[i]);
            acc += wv.x * xs[2 * i] + wv.y * xs[2 * i + 1];
        }
    } else {
        const float* wf = (const float*)base;
        for (int i = sub; i < a.in; i += a.lanes) acc += wf[i] * xs[i];
    }
    return acc;
}

template <int EPI>
__device__ __forceinline__ void
epilogue(const GemvArgs& a, int row, float acc) {
    const float v = acc + (a.bias ? a.bias[row] : 0.0f);
    if (EPI == EPI_BIAS) {
        a.y[row] = v;
    } else if (EPI == EPI_RESID) {
        a.y[row] += v;
    } else if (EPI == EPI_GELU) {
        a.y[row] = gelu_erf(v);
    } else if (EPI == EPI_SILU) {
        a.y[row] = silu(v);
    } else if (EPI == EPI_GATE_RESID) {
        a.y[row] += a.gate[row] * v;
    } else {
        const float lat = a.params->noise[row] + v;
        a.y[row] = lat;
        a.prev[row] = lat;
    }
}

// One row per lane group; the grid covers all rows.
template <int WT, int EPI>
__device__ __forceinline__ void
gemv_rows(const GemvArgs& a, const float* xs) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int sub = lane % a.lanes, slot = lane / a.lanes;
    const int row = (blockIdx.x * kWarps + warp) * (32 / a.lanes) + slot;
    float acc = row < a.out ? row_dot<WT>(a, xs, row, sub) : 0.0f;
    for (int o = a.lanes / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o, a.lanes);
    if (sub == 0 && row < a.out) epilogue<EPI>(a, row, acc);
}

template <int PRO, int EPI>
__global__ void __launch_bounds__(kThreads)
gemv_kernel(GemvArgs a) {
    __shared__ Smem sm;
    prologue<PRO>(a, sm);
    if (a.wt == W_Q8) gemv_rows<W_Q8, EPI>(a, sm.xs);
    else if (a.wt == W_F16) gemv_rows<W_F16, EPI>(a, sm.xs);
    else gemv_rows<W_F32, EPI>(a, sm.xs);
}

// Attention work item (head h, key split sp): handles key rows [j0, j1) and writes its softmax
// partial (unnormalized values, max, sum). The item whose range holds `pos` applies RoPE to this
// frame's key and appends k/v to the f16 cache first.
__device__ void
attn_item(const AttnArgs& A, int h, int sp, Smem& sm) {
    float* q = sm.q;
    float* scores = sm.xs;
    const int tid = threadIdx.x, hd = A.head_dim;
    const int pos = A.params->pos;
    const int chunk = (pos + kAttnSplit) / kAttnSplit;
    const int j0 = sp * chunk, j1 = min(pos + 1, j0 + chunk);
    float* res = A.out + ((size_t)h * kAttnSplit + sp) * (hd + 2);
    __syncthreads();
    if (j0 >= j1) {
        for (int d = tid; d < hd + 2; d += kThreads) res[d] = d == hd ? -INFINITY : 0.0f;
        return;
    }
    const bool owns_new = j1 == pos + 1;
    const float* qh = A.qkv + h * hd;
    const float* kh = A.qkv + A.d_model + h * hd;
    const float* vh = A.qkv + 2 * A.d_model + h * hd;
    __half* kcache = A.kc + (size_t)h * A.cap * hd;
    __half* vcache = A.vc + (size_t)h * A.cap * hd;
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
    attn_item(at, blockIdx.x / kAttnSplit, blockIdx.x % kAttnSplit, sm);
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
        const std::vector<ggml_tensor*>& v, int capacity)
        : m_(m), prev_((float*)prev->data), cap_(capacity) {
        const Hparams& h = m.hparams();
        for (size_t l = 0; l < k.size(); ++l) {
            kc_.push_back((__half*)k[l]->data);
            vc_.push_back((__half*)v[l]->data);
        }
        int dev = 0;
        PHONON_CUDA_CHECK(cudaGetDevice(&dev));
        int lo = 0, hi = 0;
        PHONON_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        PHONON_CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, hi));
        const size_t ada_rows = (size_t)m.weights().fn_ada_w->ne[1];
        const size_t attn_floats = (size_t)h.n_heads * kAttnSplit * (h.head_dim() + 2);
        const size_t floats = (size_t)h.d_model * 2 + 3 * (size_t)h.d_model + attn_floats + h.d_ff +
                              3 * (size_t)h.flow_dim + ada_rows + 64 + h.head_dim() + 64;
        PHONON_CUDA_CHECK(cudaMalloc(&scratch_, floats * sizeof(float) + sizeof(Params) + 64));
        float* p = scratch_;
        auto take = [&](size_t n) {
            float* r = p;
            p += (n + 3) / 4 * 4;
            return r;
        };
        x_ = take(h.d_model);
        qkv_ = take(3 * (size_t)h.d_model);
        attn_ = take(attn_floats);
        ff_ = take(h.d_ff);
        y_ = take(h.flow_dim);
        xf_ = take(h.flow_dim);
        hh_ = take(h.flow_dim);
        ada_ = take(ada_rows);
        out_ = take(64);
        inv_freq_ = take(h.head_dim());
        params_ = (Params*)p;
        std::vector<float> inv(h.head_dim() / 2);
        for (int i = 0; i < h.head_dim() / 2; ++i) {
            inv[i] = std::pow(h.max_period, -2.0f * i / (float)h.head_dim());
        }
        PHONON_CUDA_CHECK(cudaMemcpy(inv_freq_, inv.data(), inv.size() * sizeof(float), cudaMemcpyHostToDevice));
        PHONON_CUDA_CHECK(cudaMallocHost(&params_host_, kSlots * sizeof(Params)));
        PHONON_CUDA_CHECK(cudaMallocHost(&out_host_, kSlots * 64 * sizeof(float)));
        for (int i = 0; i < kSlots; ++i) {
            PHONON_CUDA_CHECK(cudaEventCreateWithFlags(&done_[i], cudaEventDisableTiming));
        }
        build_phases();
        capture();
    }

    ~CudaFlowStepImpl() override {
        if (stream_) cudaStreamSynchronize(stream_);
        for (int i = 0; i < kSlots; ++i) {
            if (exec_[i]) cudaGraphExecDestroy(exec_[i]);
            if (graph_[i]) cudaGraphDestroy(graph_[i]);
            if (done_[i]) cudaEventDestroy(done_[i]);
        }
        if (params_host_) cudaFreeHost(params_host_);
        if (out_host_) cudaFreeHost(out_host_);
        if (scratch_) cudaFree(scratch_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    float step(int pos, const float* noise, float* latent) override {
        submit(pos, noise);
        return collect(latent);
    }

    int slots() const override { return kSlots; }

    void submit(int pos, const float* noise) override {
        if (pending_ >= kSlots) throw std::runtime_error("phonon CUDA: too many steps in flight");
        const int slot = (head_ + pending_) % kSlots;
        Params* p = params_host_ + slot;
        p->pos = pos;
        std::memcpy(p->noise, noise, (size_t)m_.hparams().ldim * sizeof(float));
        PHONON_CUDA_CHECK(cudaGraphLaunch(exec_[slot], stream_));
        PHONON_CUDA_CHECK(cudaEventRecord(done_[slot], stream_));
        ++pending_;
    }

    float collect(float* latent) override {
        if (pending_ == 0) throw std::runtime_error("phonon CUDA: nothing to collect");
        const int slot = head_;
        PHONON_CUDA_CHECK(cudaEventSynchronize(done_[slot]));
        const int ldim = m_.hparams().ldim;
        const float* o = out_host_ + slot * 64;
        std::memcpy(latent, o, (size_t)ldim * sizeof(float));
        head_ = (head_ + 1) % kSlots;
        --pending_;
        return o[ldim];
    }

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
        std::vector<Phase>& ph = phases_;
        GemvArgs a{};
        // x = input_linear(prev) + summed conditioners
        a.x = prev_;
        a.bias = (const float*)w.input_b->data;
        a.y = x_;
        ph.push_back(gemv(PRO_NONE, EPI_BIAS, w.input_w, a));
        for (int l = 0; l < h.n_layers; ++l) {
            const TfLayer& L = w.lm[l];
            a = GemvArgs{};
            a.x = x_;
            a.ln_w = (const float*)L.ln1_w->data;
            a.ln_b = (const float*)L.ln1_b->data;
            a.eps = 1e-5f;
            a.y = qkv_;
            ph.push_back(gemv(PRO_LN, EPI_BIAS, L.qkv, a));
            Phase at{};
            at.kind = K_ATTN;
            at.at = AttnArgs{qkv_, kc_[l], vc_[l], cap_, d, hd, h.n_heads, inv_freq_,
                             1.0f / std::sqrt((float)hd), params_, attn_};
            ph.push_back(at);
            a = GemvArgs{};
            a.x = attn_;
            a.head_dim = hd;
            a.y = x_;
            ph.push_back(gemv(PRO_ATTN, EPI_RESID, L.out, a));
            a = GemvArgs{};
            a.x = x_;
            a.ln_w = (const float*)L.ln2_w->data;
            a.ln_b = (const float*)L.ln2_b->data;
            a.eps = 1e-5f;
            a.y = ff_;
            ph.push_back(gemv(PRO_LN, EPI_GELU, L.ff1, a));
            a = GemvArgs{};
            a.x = ff_;
            a.y = x_;
            ph.push_back(gemv(PRO_NONE, EPI_RESID, L.ff2, a));
        }
        // EOS logit and the flow head's conditioning, both from out_norm(x); then the noise input
        // projection and the adaLN projections.
        a = GemvArgs{};
        a.x = x_;
        a.ln_w = (const float*)w.out_norm_w->data;
        a.ln_b = (const float*)w.out_norm_b->data;
        a.eps = 1e-5f;
        a.bias = (const float*)w.eos_b->data;
        a.y = out_ + h.ldim;
        ph.push_back(gemv(PRO_LN, EPI_BIAS, w.eos_w, a));
        a.bias = (const float*)w.fn_cond_b->data;
        a.y = y_;
        ph.push_back(gemv(PRO_LN, EPI_BIAS, w.fn_cond_w, a));
        a = GemvArgs{};
        a.x = reinterpret_cast<const float*>(reinterpret_cast<const char*>(params_) + offsetof(Params, noise));
        a.bias = (const float*)w.fn_in_b->data;
        a.y = xf_;
        ph.push_back(gemv(PRO_NONE, EPI_BIAS, w.fn_in_w, a));
        a = GemvArgs{};
        a.x = y_;
        a.bias = (const float*)w.fn_ada_b->data;
        a.y = ada_;
        ph.push_back(gemv(PRO_SILU, EPI_BIAS, w.fn_ada_w, a));
        for (int i = 0; i < h.flow_depth; ++i) {
            const ResBlockW& r = w.fn_res[i];
            const float* shift = ada_ + (size_t)i * 3 * C;
            a = GemvArgs{};
            a.x = xf_;
            a.ln_w = (const float*)r.ln_w->data;
            a.ln_b = (const float*)r.ln_b->data;
            a.eps = 1e-6f;
            a.shift = shift;
            a.scale = shift + C;
            a.bias = (const float*)r.mlp0_b->data;
            a.y = hh_;
            ph.push_back(gemv(PRO_LN_MOD, EPI_SILU, r.mlp0_w, a));
            a = GemvArgs{};
            a.x = hh_;
            a.bias = (const float*)r.mlp2_b->data;
            a.gate = shift + 2 * C;
            a.y = xf_;
            ph.push_back(gemv(PRO_NONE, EPI_GATE_RESID, r.mlp2_w, a));
        }
        const float* shift = ada_ + (size_t)h.flow_depth * 3 * C;
        a = GemvArgs{};
        a.x = xf_;
        a.eps = 1e-6f;
        a.shift = shift;
        a.scale = shift + C;
        a.bias = (const float*)w.fn_final_b->data;
        a.y = out_;
        a.prev = prev_;
        ph.push_back(gemv(PRO_LN_MOD, EPI_FINAL, w.fn_final_w, a));
    }

    void launch_phase(const Phase& p) {
        if (p.kind == K_ATTN) {
            attn_kernel<<<p.at.n_heads * kAttnSplit, kThreads, 0, stream_>>>(p.at);
            return;
        }
        const int rows_per_block = kWarps * (32 / p.g.lanes);
        const int grid = (p.g.out + rows_per_block - 1) / rows_per_block;
        const GemvArgs& a = p.g;
        switch (p.pro * 16 + p.epi) {
            case PRO_NONE * 16 + EPI_BIAS: gemv_kernel<PRO_NONE, EPI_BIAS><<<grid, kThreads, 0, stream_>>>(a); break;
            case PRO_LN * 16 + EPI_BIAS: gemv_kernel<PRO_LN, EPI_BIAS><<<grid, kThreads, 0, stream_>>>(a); break;
            case PRO_ATTN * 16 + EPI_RESID: gemv_kernel<PRO_ATTN, EPI_RESID><<<grid, kThreads, 0, stream_>>>(a); break;
            case PRO_LN * 16 + EPI_GELU: gemv_kernel<PRO_LN, EPI_GELU><<<grid, kThreads, 0, stream_>>>(a); break;
            case PRO_NONE * 16 + EPI_RESID: gemv_kernel<PRO_NONE, EPI_RESID><<<grid, kThreads, 0, stream_>>>(a); break;
            case PRO_SILU * 16 + EPI_BIAS: gemv_kernel<PRO_SILU, EPI_BIAS><<<grid, kThreads, 0, stream_>>>(a); break;
            case PRO_LN_MOD * 16 + EPI_SILU: gemv_kernel<PRO_LN_MOD, EPI_SILU><<<grid, kThreads, 0, stream_>>>(a); break;
            case PRO_NONE * 16 + EPI_GATE_RESID: gemv_kernel<PRO_NONE, EPI_GATE_RESID><<<grid, kThreads, 0, stream_>>>(a); break;
            case PRO_LN_MOD * 16 + EPI_FINAL: gemv_kernel<PRO_LN_MOD, EPI_FINAL><<<grid, kThreads, 0, stream_>>>(a); break;
            default: throw std::runtime_error("phonon CUDA: unknown phase");
        }
    }

    void record(int slot) {
        const Hparams& h = m_.hparams();
        PHONON_CUDA_CHECK(cudaMemcpyAsync(params_, params_host_ + slot, sizeof(Params), cudaMemcpyHostToDevice, stream_));
        for (const Phase& p : phases_) launch_phase(p);
        PHONON_CUDA_CHECK(cudaMemcpyAsync(out_host_ + slot * 64, out_, (h.ldim + 1) * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }

    void capture() {
        for (int slot = 0; slot < kSlots; ++slot) {
            PHONON_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            record(slot);
            PHONON_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph_[slot]));
            PHONON_CUDA_CHECK(cudaGraphInstantiate(&exec_[slot], graph_[slot], 0));
        }
    }

    const Model& m_;
    float* prev_ = nullptr;
    int cap_ = 0;
    std::vector<__half*> kc_, vc_;
    cudaStream_t stream_ = nullptr;
    float* scratch_ = nullptr;
    float *x_ = nullptr, *qkv_ = nullptr, *attn_ = nullptr, *ff_ = nullptr, *y_ = nullptr;
    float *xf_ = nullptr, *hh_ = nullptr, *ada_ = nullptr, *out_ = nullptr, *inv_freq_ = nullptr;
    Params* params_ = nullptr;
    Params* params_host_ = nullptr;
    float* out_host_ = nullptr;
    std::vector<Phase> phases_;
    static constexpr int kSlots = 3;
    cudaGraph_t graph_[kSlots] = {};
    cudaGraphExec_t exec_[kSlots] = {};
    cudaEvent_t done_[kSlots] = {};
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
    const std::vector<ggml_tensor*>& v, int capacity) {
    if (std::getenv("PHONON_GGML_STEP") || !supported(model, k, capacity)) return nullptr;
    return std::make_unique<CudaFlowStepImpl>(model, prev, k, v, capacity);
}

}  // namespace nemo_speech::tts::phonon
