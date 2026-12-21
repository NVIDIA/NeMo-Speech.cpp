// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// FastConformer convolution kernels as custom ops: the convolution-module core
// (kOpConformerConvDw) and the striding subsampler's stem (kOpConvStem) and 1x1 convolutions
// (kOpConvPointwise).

#include <cublas_v2.h>

#include "cuda_common.cuh"
#include "custom_ops.h"

namespace nemo_speech::kernels {

namespace {

__device__ __forceinline__ float
op_silu(float x) {
    return x / (1.0f + expf(-x));
}

// GLU -> padding mask -> depthwise conv -> BatchNorm -> SiLU in one pass over
// channel-inner [2C, T, B] activations. Unfused, these are seven full-tensor
// passes with two layout transposes between the channel-inner pointwise convs
// and the time-inner depthwise conv.

static constexpr int CCDW_C = 32;    // channels per block (one warp, coalesced)
static constexpr int CCDW_T = 64;    // output frames per block
static constexpr int CCDW_ROWS = 8;  // warps per block

template <typename W, typename O>
static __global__ void
conformer_conv_dw_kernel(
    const float* __restrict__ x, const float* __restrict__ valid, const W* __restrict__ w,
    const float* __restrict__ dw_bias, const float* __restrict__ mean,
    const float* __restrict__ var, const float* __restrict__ gamma, const float* __restrict__ beta,
    const float* __restrict__ eps, O* __restrict__ dst, int C, int T, int K) {
    __shared__ float g[(CCDW_T + kConformerConvDwMaxK - 1) * CCDW_C];
    const int lane = threadIdx.x, row = threadIdx.y;
    const int c = blockIdx.x * CCDW_C + lane;
    const int t0 = blockIdx.y * CCDW_T;
    const int b = blockIdx.z;
    const int pad = (K - 1) / 2;
    const int span = CCDW_T + K - 1;

    for (int r = row; r < span; r += CCDW_ROWS) {
        const int t = t0 + r - pad;
        float v = 0.0f;
        if (c < C && t >= 0 && t < T) {
            const float* xt = x + ((size_t)b * T + t) * 2 * C;
            v = xt[c] * (1.0f / (1.0f + expf(-xt[C + c])));
            if (valid) {
                v *= valid[(size_t)b * T + t];
            }
        }
        g[r * CCDW_C + lane] = v;
    }
    __syncthreads();
    if (c >= C) {
        return;
    }

    const float bias = dw_bias ? dw_bias[c] : 0.0f;
    const float m = mean[c], sd = sqrtf(var[c] + eps[0]), ga = gamma[c], be = beta[c];
    for (int r = row; r < CCDW_T; r += CCDW_ROWS) {
        const int t = t0 + r;
        if (t >= T) {
            break;
        }
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += (float)w[(size_t)c * K + k] * g[(r + k) * CCDW_C + lane];
        }
        const float y = ((acc + bias - m) / sd) * ga + be;
        dst[((size_t)b * T + t) * C + c] = (O)op_silu(y);
    }
}

}  // namespace

bool
conformer_conv_dw_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    (void)device;
    (void)cc;
    (void)highest_compiled_arch;
    return op->src[2] != nullptr && op->src[2]->ne[0] <= kConformerConvDwMaxK;
}

void
conformer_conv_dw_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    const ggml_tensor* x = dst->src[0];
    const ggml_tensor* w = dst->src[2];
    const int C = (int)dst->ne[0], T = (int)dst->ne[1], B = (int)dst->ne[2];
    const int K = (int)w->ne[0];
    GGML_ASSERT(K <= kConformerConvDwMaxK && K % 2 == 1);

    auto f = [](const ggml_tensor* t) { return t ? (const float*)t->data : nullptr; };
    const dim3 grid((C + CCDW_C - 1) / CCDW_C, (T + CCDW_T - 1) / CCDW_T, B);
    const dim3 block(CCDW_C, CCDW_ROWS);
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    auto launch = [&](auto wtag, auto otag) {
        using W = decltype(wtag);
        using O = decltype(otag);
        conformer_conv_dw_kernel<W, O><<<grid, block, 0, stream>>>(
            f(x), f(dst->src[1]), (const W*)w->data, f(dst->src[3]), f(dst->src[4]), f(dst->src[5]),
            f(dst->src[6]), f(dst->src[7]), f(dst->src[8]), (O*)dst->data, C, T, K);
    };
    if (w->type == GGML_TYPE_F16) {
        dst->type == GGML_TYPE_F16 ? launch(half(), half()) : launch(half(), float());
    } else {
        dst->type == GGML_TYPE_F16 ? launch(float(), half()) : launch(float(), float());
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

namespace {

// Subsampler stem: 3x3 stride-2 convolution from one input channel, bias, ReLU and the time
// mask. Unfused it is im2col, a K=9 GEMM, an F32 conversion, a layout permute and three
// elementwise passes over the largest activation of the encoder. Each thread reads its 3x3
// input window once and produces CONV_STEM_C channels.
static constexpr int CONV_STEM_C = 16;

template <typename W>
static __global__ void
conv_stem_kernel(
    const float* __restrict__ x, const W* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ mask, float* __restrict__ dst, int IW, int IH, int OW, int OH,
    int C) {
    __shared__ float ws[CONV_STEM_C][9];
    __shared__ float bs[CONV_STEM_C];
    const int c0 = blockIdx.y * CONV_STEM_C;
    const int b = blockIdx.z;
    for (int i = threadIdx.x; i < CONV_STEM_C * 9; i += blockDim.x) {
        const int c = c0 + i / 9;
        ws[i / 9][i % 9] = c < C ? (float)w[(size_t)c * 9 + i % 9] : 0.0f;
    }
    for (int i = threadIdx.x; i < CONV_STEM_C; i += blockDim.x) {
        bs[i] = c0 + i < C ? bias[c0 + i] : 0.0f;
    }
    __syncthreads();

    const int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= (int64_t)OW * OH) {
        return;
    }
    const int ow = p % OW, oh = p / OW;
    const float* xb = x + (size_t)b * IW * IH;
    float in[9];
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
#pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            const int iw = 2 * ow - 1 + kw, ih = 2 * oh - 1 + kh;
            in[kh * 3 + kw] =
                iw >= 0 && iw < IW && ih >= 0 && ih < IH ? xb[(size_t)ih * IW + iw] : 0.0f;
        }
    }
    const float m = mask ? mask[(size_t)b * OH + oh] : 1.0f;
    float* out = dst + ((size_t)b * C + c0) * OW * OH + p;
    for (int c = 0; c < CONV_STEM_C && c0 + c < C; ++c) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            acc += ws[c][k] * in[k];
        }
        out[(size_t)c * OW * OH] = fmaxf(acc + bs[c], 0.0f) * m;
    }
}

}  // namespace

bool
conv_stem_supports(const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    (void)op;
    (void)device;
    (void)cc;
    (void)highest_compiled_arch;
    return true;
}

void
conv_stem_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    const ggml_tensor* x = dst->src[0];
    const ggml_tensor* w = dst->src[1];
    const ggml_tensor* bias = dst->src[2];
    const ggml_tensor* mask = dst->src[3];
    const int IW = (int)x->ne[0], IH = (int)x->ne[1];
    const int OW = (int)dst->ne[0], OH = (int)dst->ne[1], C = (int)dst->ne[2], B = (int)dst->ne[3];
    const dim3 grid(
        (unsigned)(((int64_t)OW * OH + 255) / 256), (C + CONV_STEM_C - 1) / CONV_STEM_C, B);
    const float* m = mask ? (const float*)mask->data : nullptr;
    if (w->type == GGML_TYPE_F16) {
        conv_stem_kernel<half><<<grid, 256, 0, stream>>>(
            (const float*)x->data, (const half*)w->data, (const float*)bias->data, m,
            (float*)dst->data, IW, IH, OW, OH, C);
    } else {
        conv_stem_kernel<float><<<grid, 256, 0, stream>>>(
            (const float*)x->data, (const float*)w->data, (const float*)bias->data, m,
            (float*)dst->data, IW, IH, OW, OH, C);
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

namespace {

// Subsampler 1x1 convolution over [W, H, C, B]: per item, [W*H, C] x [C, O] is a GEMM whose
// column-major result is already [W, H, O]. ggml instead lowers it to im2col, an F16 GEMM, an
// F32 conversion and a permute before the bias, ReLU and mask passes.
static __global__ void
conv_pointwise_epilogue(
    float* __restrict__ y, const float* __restrict__ bias, const float* __restrict__ mask,
    int64_t n, int WH, int W, int H, int O) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int64_t plane = i / WH;  // b * O + o
    const int o = plane % O;
    const int b = plane / O;
    const int h = (i % WH) / W;
    y[i] = fmaxf(y[i] + bias[o], 0.0f) * (mask ? mask[(size_t)b * H + h] : 1.0f);
}

// F16 weights to the F32 operand of the TF32 GEMM.
__global__ void
half_to_float_kernel(const half* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __half2float(src[i]);
    }
}

}  // namespace

bool
conv_pointwise_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    (void)op;
    (void)device;
    (void)cc;
    (void)highest_compiled_arch;
    return true;
}

void
conv_pointwise_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    const ggml_tensor* x = dst->src[0];
    const ggml_tensor* w = dst->src[1];
    const ggml_tensor* bias = dst->src[2];
    const ggml_tensor* mask = dst->src[3];
    const int W = (int)x->ne[0], H = (int)x->ne[1], C = (int)x->ne[2], B = (int)x->ne[3];
    const int O = (int)dst->ne[2];
    const int WH = W * H;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    cublasHandle_t handle = static_cast<cublasHandle_t>(ctx->cublas_handle(ctx->backend));

    PoolAlloc<float> w32(ctx, w->type == GGML_TYPE_F16 ? (size_t)C * O : 0);
    const float* wp = (const float*)w->data;
    if (w->type == GGML_TYPE_F16) {
        const int64_t nw = (int64_t)C * O;
        half_to_float_kernel<<<(unsigned)((nw + 255) / 256), 256, 0, stream>>>(
            (const half*)w->data, w32.get(), nw);
        NEMO_CUDA_CHECK(cudaGetLastError());
        wp = w32.get();
    }
    const float one = 1.0f, zero = 0.0f;
    for (int b = 0; b < B; ++b) {
        const float* xb = (const float*)x->data + (size_t)b * WH * C;
        float* yb = (float*)dst->data + (size_t)b * WH * O;
        NEMO_CUBLAS_CHECK(cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, WH, O, C, &one, xb, CUDA_R_32F, WH, wp, CUDA_R_32F, C,
            &zero, yb, CUDA_R_32F, WH, CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    const int64_t n = ggml_nelements(dst);
    conv_pointwise_epilogue<<<(n + 255) / 256, 256, 0, stream>>>(
        (float*)dst->data, (const float*)bias->data, mask ? (const float*)mask->data : nullptr, n,
        WH, W, H, O);
    NEMO_CUDA_CHECK(cudaGetLastError());
}

}  // namespace nemo_speech::kernels
