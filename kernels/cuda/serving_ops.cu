// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Custom ops of the batched speech-LLM decoder, built by ggml_build_kq_mask(),
// ggml_ssm_gate_norm(), ggml_ssm_conv_ragged*() and ggml_dflash_conv() in the patched ggml (ids and
// parameters in ggml.h):
//   - the dense KQ mask from key positions, sequence-membership words and queries, and the node
//     that keeps a metadata-only mask's sources allocated (ggml_kq_mask_hold)
//   - the Mamba-2 output gate with its group RMS norm
//   - the packed Mamba conv: ragged batches, one-token decode in place, and MTP verify
//   - the DFlash2 drafter's dynamic grouped convolution
// The packed Mamba scan is in ssm_scan_packed.cu.

#include "cuda_common.cuh"

namespace nemo_speech::kernels {

namespace {

constexpr int kWarpSize = 32;

__device__ __forceinline__ float
warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, kWarpSize);
    }
    return x;
}

// Each block writes a contiguous stripe of one query's mask. Only compact integer
// metadata crosses PCIe; the dense F16/F32 mask stays on the device.
template <typename T>
__global__ void
build_kq_mask(const int32_t* pos, const uint32_t* seq, const int32_t* query, T* out, int64_t nk) {
    const int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int q = blockIdx.y;
    if (k >= nk) {
        return;
    }
    const int qp = query[2 * q], qs = query[2 * q + 1];
    const bool visible =
        (seq[int64_t(qs / 32) * nk + k] & (uint32_t(1) << (qs % 32))) && pos[k] <= qp;
    out[int64_t(q) * nk + k] = (T)(visible ? 0.0f : -INFINITY);
}

// One block per (group, token): v = (y + x*D[head]) * silu(z); out = v * rsqrt(mean(v^2) + eps) *
// w. Replaces mul, add, cont(z), swiglu, rms_norm and the weight mul of the unfused Mamba-2 output
// path.
template <int NPT>
__global__ void
ssm_gate_norm_f32(
    const float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ D,
    const float* __restrict__ z, const float* __restrict__ w, float* __restrict__ out,
    const int head_dim, const int gs, const int64_t y_h, const int64_t y_t, const int64_t x_h,
    const int64_t x_t, const int64_t z_h, const int64_t z_t, const int64_t o_t, const float eps) {
    const int g = blockIdx.x;
    const int64_t t = blockIdx.y;
    float v[NPT];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        const int c = g * gs + threadIdx.x + k * blockDim.x;
        v[k] = 0.0f;
        if (threadIdx.x + k * blockDim.x < gs) {
            const int h = c / head_dim, p = c % head_dim;
            const float zz = z[t * z_t + h * z_h + p];
            const float val = (y[t * y_t + h * y_h + p] + x[t * x_t + h * x_h + p] * D[h]) *
                              (zz / (1.0f + expf(-zz)));
            v[k] = val;
            ss += val * val;
        }
    }
    ss = warp_reduce_sum(ss);
    __shared__ float s_part[32];
    const int lane = threadIdx.x % kWarpSize, warp = threadIdx.x / kWarpSize;
    if (lane == 0) {
        s_part[warp] = ss;
    }
    __syncthreads();
    if (warp == 0) {
        ss = lane < (int)(blockDim.x / kWarpSize) ? s_part[lane] : 0.0f;
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            s_part[0] = ss;
        }
    }
    __syncthreads();
    const float scale = rsqrtf(s_part[0] / gs + eps);
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
        const int c = g * gs + threadIdx.x + k * blockDim.x;
        if (threadIdx.x + k * blockDim.x < gs) {
            out[t * o_t + c] = v[k] * scale * w[c];
        }
    }
}

// Packed convolution: sequence boundaries are runtime data, not graph shapes.
template <bool bias_silu>
__global__ void
ssm_conv_ragged_f32(
    const float* x, const float* w, const float* states, const int* offsets, float* y, int channels,
    int tokens, int sequences, int width, int stride, const float* bias) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels)
        return;
    const int first = blockIdx.y * 32;
    int lo = 0, hi = sequences;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if (offsets[mid] <= first)
            lo = mid;
        else
            hi = mid;
    }
    int seq = lo;
    for (int t = first; t < min(tokens, first + 32); ++t) {
        while (seq + 1 < sequences && t >= offsets[seq + 1]) ++seq;
        const int local = t - offsets[seq];
        float sum = 0;
        for (int j = 0; j < width; ++j) {
            const int pos = local + j - (width - 1);
            const float v = pos >= 0
                                ? x[(int64_t)(offsets[seq] + pos) * stride + ch]
                                : states[(seq * channels + ch) * (width - 1) + pos + width - 1];
            sum += v * w[ch * width + j];
        }
        if constexpr (bias_silu) {
            sum += bias[ch];
            sum = sum / (1.0f + expf(-sum));
        }
        y[(int64_t)t * channels + ch] = sum;
    }
}

// Final conv states (the last width-1 inputs of each sequence) into out[slot][seq] rows.
__global__ void
ssm_conv_ragged_states(
    const float* x, const float* states, const int* offsets, float* out, int channels,
    int sequences, int width, int stride, int K) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int D = channels * (width - 1);
    if (i >= K * sequences * D)
        return;
    const int j = i % (width - 1), ch = (i / (width - 1)) % channels;
    const int seq = (i / D) % sequences, slot = i / (D * sequences);
    const int end = max(0, offsets[seq + 1] - offsets[seq] - slot);
    const int pos = end - (width - 1) + j;
    const float v = pos >= 0 ? x[(int64_t)(offsets[seq] + pos) * stride + ch]
                             : states[(seq * channels + ch) * (width - 1) + pos + width - 1];
    out[i] = v;
}

// One token per sequence (decode): y and the shifted state window in one pass, state rows addressed
// by cell id (read row ids[s], write row ids[n_seq + s]; pinned recurrent cells).
template <bool bias_silu>
__global__ void
ssm_conv_decode_inplace_f32(
    const float* __restrict__ x, int stride, const float* __restrict__ w, float* rows,
    int64_t row_stride, const int* __restrict__ ids, const int* __restrict__ offsets, int n_seq,
    int channels, float* __restrict__ y, const float* __restrict__ bias) {
    constexpr int W = 4;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x, seq = blockIdx.y;
    if (ch >= channels)
        return;
    const int t = offsets[seq];
    const float* src = rows + (int64_t)ids[seq] * row_stride + (int64_t)ch * (W - 1);
    float* dst = rows + (int64_t)ids[n_seq + seq] * row_stride + (int64_t)ch * (W - 1);
    const float s0 = src[0], s1 = src[1], s2 = src[2];
    const float xt = x[(int64_t)t * stride + ch];
    const float4 wv = *(const float4*)(w + (int64_t)ch * W);
    float sum = s0 * wv.x + s1 * wv.y + s2 * wv.z + xt * wv.w;
    if constexpr (bias_silu) {
        sum += bias[ch];
        sum = sum / (1.0f + expf(-sum));
    }
    y[(int64_t)t * channels + ch] = sum;
    dst[0] = s1;
    dst[1] = s2;
    dst[2] = xt;
}

// MTP verify (serving mtp_replay): each sequence brings seg tokens. First commit the previous
// call's accepted inputs: the window advances by adv = ids[2n + s] rows of the input history (hist
// row of the write cell, [MAXT][channels]). Then y for the seg new tokens; their inputs replace the
// history and the stored window stays at the committed point.
template <bool bias_silu>
__global__ void
ssm_conv_verify_f32(
    const float* __restrict__ x, int stride, const float* __restrict__ w, float* rows,
    int64_t row_stride, float* hist, int64_t hist_stride, int maxt, const int* __restrict__ ids,
    const int* __restrict__ offsets, int n_seq, int channels, float* __restrict__ y,
    const float* __restrict__ bias) {
    constexpr int W = 4;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x, seq = blockIdx.y;
    if (ch >= channels)
        return;
    const int rid = ids[seq], wid = ids[n_seq + seq], adv = rid == wid ? ids[2 * n_seq + seq] : 0;
    const float* src = rows + (int64_t)rid * row_stride + (int64_t)ch * (W - 1);
    float* dst = rows + (int64_t)wid * row_stride + (int64_t)ch * (W - 1);
    float* hrow = hist + (int64_t)wid * hist_stride + ch;
    float s0 = src[0], s1 = src[1], s2 = src[2];
    for (int k = 0; k < adv && k < maxt; ++k) {
        s0 = s1;
        s1 = s2;
        s2 = hrow[(int64_t)k * channels];
    }
    dst[0] = s0;
    dst[1] = s1;
    dst[2] = s2;
    const float4 wv = *(const float4*)(w + (int64_t)ch * W);
    const int t0 = offsets[seq], seg = min(offsets[seq + 1] - t0, maxt);
    for (int i = 0; i < seg; ++i) {
        const float xt = x[(int64_t)(t0 + i) * stride + ch];
        float sum = s0 * wv.x + s1 * wv.y + s2 * wv.z + xt * wv.w;
        if constexpr (bias_silu) {
            sum += bias[ch];
            sum = sum / (1.0f + expf(-sum));
        }
        y[(int64_t)(t0 + i) * channels + ch] = sum;
        hrow[(int64_t)i * channels] = xt;
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
}

int64_t
stride_f32(const ggml_tensor* t, int dim) {
    return static_cast<int64_t>(t->nb[dim] / sizeof(float));
}

// DFlash2 dynamic grouped convolution: one thread per (channel, token), taps unrolled for K > 0.
// y[h, t] = sum_j (coef[h / group, j, t] + base[h, j]) * x[h, t - j] within a block of `block`
// tokens.
template <int K>
__global__ void
dflash_conv_f32(
    const float* __restrict__ x, const char* __restrict__ coef, const char* __restrict__ base,
    float* __restrict__ y, const int64_t n_embd, const int64_t group, const int block,
    const size_t c0, const size_t c1, const size_t c2, const size_t b0, const size_t b1, int k) {
    const int64_t h = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (h >= n_embd) {
        return;
    }
    const int pos = (int)(t % block);
    const char* c = coef + (h / group) * c0 + t * c2;
    const char* b = base + h * b0;
    float acc = 0.0f;
    const int kk = K > 0 ? K : k;
#pragma unroll
    for (int j = 0; j < (K > 0 ? K : 8); ++j) {
        if (j >= kk) {
            break;
        }
        if (pos >= j) {
            const float w = *(const float*)(c + j * c1) + *(const float*)(b + j * b1);
            acc += w * x[(t - j) * n_embd + h];
        }
    }
    y[t * n_embd + h] = acc;
}

}  // namespace

bool
kq_mask_supports(const struct ggml_tensor* op, int, int, int) {
    return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
}

void
kq_mask_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    if (ggml_is_kq_mask_meta(dst)) {
        return;  // metadata only: flash attention reads the sources
    }
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    const dim3 grid((dst->ne[0] + 255) / 256, dst->ne[1]);
    const auto* pos = static_cast<const int32_t*>(dst->src[0]->data);
    const auto* seq = static_cast<const uint32_t*>(dst->src[1]->data);
    const auto* query = static_cast<const int32_t*>(dst->src[2]->data);
    if (dst->type == GGML_TYPE_F16) {
        build_kq_mask<<<grid, 256, 0, stream>>>(
            pos, seq, query, static_cast<half*>(dst->data), dst->ne[0]);
    } else {
        build_kq_mask<<<grid, 256, 0, stream>>>(
            pos, seq, query, static_cast<float*>(dst->data), dst->ne[0]);
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

// ggml_kq_mask_hold: the node exists for the allocator, which keeps its sources until it has run.
bool
kq_mask_hold_supports(const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    (void)op;
    (void)device;
    (void)cc;
    (void)highest_compiled_arch;
    return true;
}

void
kq_mask_hold_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    (void)ctx;
    (void)dst;
}

bool
ssm_gate_norm_supports(const struct ggml_tensor* op, int, int, int) {
    return op->type == GGML_TYPE_F32;
}

void
ssm_gate_norm_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    const ggml_tensor* y = dst->src[0];
    const ggml_tensor* x = dst->src[1];
    const ggml_tensor* D = dst->src[2];
    const ggml_tensor* z = dst->src[3];
    const ggml_tensor* w = dst->src[4];
    const auto* params =
        static_cast<const ggml_ssm_gate_norm_params*>(ggml_custom_op_ext_params(dst));
    const int head_dim = static_cast<int>(y->ne[0]);
    const int n_head = static_cast<int>(y->ne[1]);
    const int gs = head_dim * n_head / params->n_group;
    constexpr int kThreads = 256;
    GGML_ASSERT(gs <= kThreads * 4);
    const dim3 grid(params->n_group, static_cast<unsigned>(y->ne[2]));
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    const auto launch = [&](auto kernel) {
        kernel<<<grid, kThreads, 0, stream>>>(
            static_cast<const float*>(y->data), static_cast<const float*>(x->data),
            static_cast<const float*>(D->data), static_cast<const float*>(z->data),
            static_cast<const float*>(w->data), static_cast<float*>(dst->data), head_dim, gs,
            stride_f32(y, 1), stride_f32(y, 2), stride_f32(x, 1), stride_f32(x, 2),
            stride_f32(z, 1), stride_f32(z, 2), stride_f32(dst, 1), params->eps);
    };
    if (gs <= kThreads) {
        launch(ssm_gate_norm_f32<1>);
    } else if (gs <= 2 * kThreads) {
        launch(ssm_gate_norm_f32<2>);
    } else {
        launch(ssm_gate_norm_f32<4>);
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

bool
ssm_conv_ragged_supports(const struct ggml_tensor* op, int, int, int) {
    return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32;
}

void
ssm_conv_ragged_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    const ggml_tensor* x = dst->src[0];
    const ggml_tensor* w = dst->src[1];
    const ggml_tensor* state = dst->src[2];
    const ggml_tensor* offsets = dst->src[3];
    const ggml_tensor* bias_t = dst->src[4];
    const ggml_tensor* ids = dst->src[5];
    const ggml_tensor* hist = dst->src[6];
    const auto* params =
        static_cast<const ggml_ssm_conv_ragged_params*>(ggml_custom_op_ext_params(dst));
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    const bool bias_silu = params->bias_silu == 1;
    GGML_ASSERT(!bias_silu || bias_t != nullptr);
    const float* bias = bias_silu ? static_cast<const float*>(bias_t->data) : nullptr;
    const int channels = static_cast<int>(x->ne[0]);
    const int sequences = static_cast<int>(offsets->ne[0]) - 1;
    const int width = static_cast<int>(w->ne[0]);
    const int stride = static_cast<int>(x->nb[1] / sizeof(float));
    const auto* xd = static_cast<const float*>(x->data);
    const auto* wd = static_cast<const float*>(w->data);
    const auto* od = static_cast<const int*>(offsets->data);
    auto* yd = static_cast<float*>(dst->data);
    GGML_ASSERT(x->nb[0] == sizeof(float));

    if (params->mode == GGML_SSM_CONV_RAGGED_VERIFY) {
        GGML_ASSERT(
            width == 4 && ids && ids->ne[0] == 3 * sequences && hist &&
            hist->type == GGML_TYPE_F32);
        const int maxt = static_cast<int>(hist->ne[0] / channels);
        const dim3 grid((channels + 127) / 128, sequences);
        auto* fn = bias_silu ? ssm_conv_verify_f32<true> : ssm_conv_verify_f32<false>;
        fn<<<grid, 128, 0, stream>>>(
            xd, stride, wd, static_cast<float*>(state->data), state->nb[1] / sizeof(float),
            static_cast<float*>(hist->data), hist->nb[1] / sizeof(float), maxt,
            static_cast<const int*>(ids->data), od, sequences, channels, yd, bias);
    } else if (params->mode == GGML_SSM_CONV_RAGGED_INPLACE) {
        GGML_ASSERT(width == 4 && x->ne[1] == sequences && ids);
        const dim3 grid((channels + 127) / 128, sequences);
        auto* fn =
            bias_silu ? ssm_conv_decode_inplace_f32<true> : ssm_conv_decode_inplace_f32<false>;
        fn<<<grid, 128, 0, stream>>>(
            xd, stride, wd, static_cast<float*>(state->data), state->nb[1] / sizeof(float),
            static_cast<const int*>(ids->data), od, sequences, channels, yd, bias);
    } else {
        const int tokens = static_cast<int>(x->ne[1]);
        GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_contiguous(state));
        const dim3 grid((channels + 127) / 128, (tokens + 31) / 32);
        const auto* sd = static_cast<const float*>(state->data);
        auto* fn = bias_silu ? ssm_conv_ragged_f32<true> : ssm_conv_ragged_f32<false>;
        fn<<<grid, 128, 0, stream>>>(
            xd, wd, sd, od, yd, channels, tokens, sequences, width, stride, bias);
        const int count = params->K * sequences * channels * (width - 1);
        float* sout = yd + static_cast<size_t>(channels) * tokens;
        ssm_conv_ragged_states<<<(count + 255) / 256, 256, 0, stream>>>(
            xd, sd, od, sout, channels, sequences, width, stride, params->K);
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

bool
dflash_conv_supports(const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    (void)device;
    (void)cc;
    (void)highest_compiled_arch;
    const ggml_tensor* x = op->src[0];
    const ggml_tensor* coef = op->src[1];
    const ggml_tensor* base = op->src[2];
    if (!x || !coef || !base || x->type != GGML_TYPE_F32 || coef->type != GGML_TYPE_F32 ||
        base->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    // up to 8 taps, one grid row per token
    return ggml_is_contiguous(x) && coef->ne[0] > 0 && coef->ne[1] >= 1 && coef->ne[1] <= 8 &&
           op->ne[1] <= 65535;
}

void
dflash_conv_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    const ggml_tensor* x = dst->src[0];
    const ggml_tensor* coef = dst->src[1];
    const ggml_tensor* base = dst->src[2];
    const auto* params =
        static_cast<const ggml_dflash_conv_params*>(ggml_custom_op_ext_params(dst));
    const int k = (int)coef->ne[1];
    GGML_ASSERT(k >= 1 && k <= 8);
    const int64_t n_embd = x->ne[0], n_tokens = x->ne[1];
    const int64_t group = n_embd / coef->ne[0];
    GGML_ASSERT(n_tokens <= 65535 && "dflash_conv: grid y limit");
    const dim3 grid((n_embd + 255) / 256, n_tokens);
    auto launch = [&](auto kernel) {
        kernel<<<grid, 256, 0, static_cast<cudaStream_t>(ctx->stream)>>>(
            (const float*)x->data, (const char*)coef->data, (const char*)base->data,
            (float*)dst->data, n_embd, group, params->block, coef->nb[0], coef->nb[1], coef->nb[2],
            base->nb[0], base->nb[1], k);
    };
    if (k == 2) {
        launch(dflash_conv_f32<2>);
    } else {
        launch(dflash_conv_f32<0>);
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

}  // namespace nemo_speech::kernels
