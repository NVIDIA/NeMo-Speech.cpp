// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// NeMo FastConformer CUDA graph-fusion passes registered via
// ggml_cuda_register_fusion_pass():
//   - BatchNorm (6-node) and BatchNorm + Permute + Cont + SiLU (9-node)
//   - Macaron residual (SCALE + ADD)
//   - SiLU -> F16 / BF16 cast epilogue
//   - LayerNorm + gamma + beta [-> F16 / BF16 cast epilogue] with 768/1024 tuning

#include <algorithm>
#include <cstring>

#include "cuda_common.cuh"

namespace nemo_speech::kernels {

namespace {

constexpr int kScaleBlockSize = 256;
constexpr int kSiluBlockSize = 256;
constexpr int64_t kMaxGridDimX = 65535;

__device__ __forceinline__ float
op_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float2
warp_reduce_sum_f2(float2 v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v.x += __shfl_xor_sync(0xffffffff, v.x, offset);
        v.y += __shfl_xor_sync(0xffffffff, v.y, offset);
    }
    return v;
}

template <int block_size>
__device__ __forceinline__ float2
block_reduce_sum_f2(float2 v, float2* s_buf) {
    v = warp_reduce_sum_f2(v);
    if constexpr (block_size > 32) {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        constexpr int nwarps = block_size / 32;
        if (lane == 0) {
            s_buf[warp] = v;
        }
        __syncthreads();
        if (warp == 0) {
            v = (lane < nwarps) ? s_buf[lane] : make_float2(0.0f, 0.0f);
            v = warp_reduce_sum_f2(v);
            if (lane == 0) {
                s_buf[0] = v;
            }
        }
        __syncthreads();
        v = s_buf[0];
    }
    return v;
}

template <int block_size, bool do_add, typename T>
__global__ void
norm_mul_add_cast_kernel(
    const float* __restrict__ x, const float* __restrict__ mul, const float* __restrict__ add,
    T* __restrict__ dst, const int ncols, const int64_t stride_row, const int64_t stride_channel,
    const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int nchannels = gridDim.y;

    const int row = blockIdx.x;
    const int channel = blockIdx.y;
    const int sample = blockIdx.z;
    const int tid = threadIdx.x;

    x += sample * stride_sample + channel * stride_channel + row * stride_row;
    dst += ((sample * nchannels + channel) * nrows + row) * ncols;

    float2 mean_var = make_float2(0.0f, 0.0f);
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        mean_var.x += xi;
        mean_var.y += xi * xi;
    }

    extern __shared__ float2 s_sum2[];
    mean_var = block_reduce_sum_f2<block_size>(mean_var, s_sum2);

    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);

    for (int col = tid; col < ncols; col += block_size) {
        float v = (x[col] - mean) * inv_std * mul[col];
        if constexpr (do_add) {
            v += add[col];
        }
        dst[col] = cuda_cast<T>(v);
    }
}

template <typename T>
void
launch_norm_mul_add_cast(
    const ggml_cuda_custom_op_ctx* ctx, const float* x, const float* mul, const float* add, T* dst,
    int ncols, int nrows, int nchannels, int nsamples, int64_t stride_row, int64_t stride_channel,
    int64_t stride_sample, float eps) {
    const dim3 blocks_num(nrows, nchannels, nsamples);
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    if (ncols == 768 && ctx->warp_size == 32) {
        constexpr int block_size = 384;
        if (add) {
            norm_mul_add_cast_kernel<block_size, true, T>
                <<<blocks_num, block_size, 12 * sizeof(float2), stream>>>(
                    x, mul, add, dst, ncols, stride_row, stride_channel, stride_sample, eps);
        } else {
            norm_mul_add_cast_kernel<block_size, false, T>
                <<<blocks_num, block_size, 12 * sizeof(float2), stream>>>(
                    x, mul, add, dst, ncols, stride_row, stride_channel, stride_sample, eps);
        }
    } else if (ncols < 1024) {
        const dim3 block_dims(32, 1, 1);
        if (add) {
            norm_mul_add_cast_kernel<32, true, T><<<blocks_num, block_dims, 0, stream>>>(
                x, mul, add, dst, ncols, stride_row, stride_channel, stride_sample, eps);
        } else {
            norm_mul_add_cast_kernel<32, false, T><<<blocks_num, block_dims, 0, stream>>>(
                x, mul, add, dst, ncols, stride_row, stride_channel, stride_sample, eps);
        }
    } else if (ncols == 1024 && NEMO_CUDA_CC_IS_NVIDIA(ctx->cc) && ctx->cc >= NEMO_CUDA_CC_AMPERE) {
        const dim3 block_dims(256, 1, 1);
        if (add) {
            norm_mul_add_cast_kernel<256, true, T>
                <<<blocks_num, block_dims, 8 * sizeof(float2), stream>>>(
                    x, mul, add, dst, ncols, stride_row, stride_channel, stride_sample, eps);
        } else {
            norm_mul_add_cast_kernel<256, false, T>
                <<<blocks_num, block_dims, 8 * sizeof(float2), stream>>>(
                    x, mul, add, dst, ncols, stride_row, stride_channel, stride_sample, eps);
        }
    } else {
        const dim3 block_dims(1024, 1, 1);
        if (add) {
            norm_mul_add_cast_kernel<1024, true, T>
                <<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
                    x, mul, add, dst, ncols, stride_row, stride_channel, stride_sample, eps);
        } else {
            norm_mul_add_cast_kernel<1024, false, T>
                <<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
                    x, mul, add, dst, ncols, stride_row, stride_channel, stride_sample, eps);
        }
    }
}

__global__ void
batch_norm_f32_kernel(
    const float* __restrict__ x, const float* __restrict__ mean, const float* __restrict__ variance,
    const float* __restrict__ epsilon, const float* __restrict__ weight,
    const float* __restrict__ bias, float* __restrict__ dst, int64_t nelements, int64_t ntime,
    int64_t nchannels) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nelements) {
        return;
    }

    const int64_t channel = (i / ntime) % nchannels;
    const float centered = __fsub_rn(x[i], mean[channel]);
    const float denominator = sqrtf(__fadd_rn(variance[channel], epsilon[0]));
    const float normalized = __fdiv_rn(centered, denominator);
    dst[i] = __fadd_rn(__fmul_rn(normalized, weight[channel]), bias[channel]);
}

__global__ void
batch_norm_silu_transpose_f32_kernel(
    const float* __restrict__ x, const float* __restrict__ mean, const float* __restrict__ variance,
    const float* __restrict__ epsilon, const float* __restrict__ weight,
    const float* __restrict__ bias, float* __restrict__ dst, int64_t nelements, int64_t ntime,
    int64_t nchannels) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nelements) {
        return;
    }

    const int64_t channel = (i / ntime) % nchannels;
    const int64_t time = i % ntime;
    const int64_t sample = i / (ntime * nchannels);
    const float centered = __fsub_rn(x[i], mean[channel]);
    const float denominator = sqrtf(__fadd_rn(variance[channel], epsilon[0]));
    const float normalized = __fdiv_rn(centered, denominator);
    const float affine = __fadd_rn(__fmul_rn(normalized, weight[channel]), bias[channel]);
    dst[channel + nchannels * (time + ntime * sample)] = op_silu_f32(affine);
}

__global__ void
scale_add_f32_kernel(
    const float* __restrict__ x, const float* __restrict__ residual, float* __restrict__ dst,
    const float scale, const int64_t nelements) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = tid; i < nelements; i += stride) {
        dst[i] = residual[i] + scale * x[i];
    }
}

__global__ void
silu_f32_to_f16_kernel(const float* __restrict__ x, half* __restrict__ dst, int64_t nelements) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < nelements) {
        dst[i] = __float2half(op_silu_f32(x[i]));
    }
}

__global__ void
silu_f32_to_bf16_kernel(
    const float* __restrict__ x, nv_bfloat16* __restrict__ dst, int64_t nelements) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= NEMO_CUDA_CC_AMPERE
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < nelements) {
        dst[i] = __float2bfloat16(op_silu_f32(x[i]));
    }
#else
    (void)x;
    (void)dst;
    (void)nelements;
    NEMO_NO_DEVICE_CODE;
#endif
}

}  // namespace

int
try_fuse_batch_norm(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int i) {
    static constexpr enum ggml_op kBatchNormOps[6] = {
        GGML_OP_SUB, GGML_OP_ADD, GGML_OP_SQRT, GGML_OP_DIV, GGML_OP_MUL, GGML_OP_ADD,
    };
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    if (i + 6 > n_nodes) {
        return 0;
    }
    for (int k = 0; k < 6; ++k) {
        if (ggml_graph_node(cgraph, i + k)->op != kBatchNormOps[k]) {
            return 0;
        }
    }
    const int out_node = i + 5;
    if (!ctx->can_fuse_subgraph(cgraph, i, 6, kBatchNormOps, &out_node, 1)) {
        return 0;
    }

    ggml_tensor* sub = ggml_graph_node(cgraph, i);
    ggml_tensor* var_add = ggml_graph_node(cgraph, i + 1);
    ggml_tensor* sqrt_t = ggml_graph_node(cgraph, i + 2);
    ggml_tensor* div_t = ggml_graph_node(cgraph, i + 3);
    ggml_tensor* mul = ggml_graph_node(cgraph, i + 4);
    ggml_tensor* out = ggml_graph_node(cgraph, i + 5);

    const ggml_tensor* input = sub->src[0];
    const ggml_tensor* mean = sub->src[1];
    const ggml_tensor* variance = nullptr;
    const ggml_tensor* epsilon = nullptr;
    if (ggml_nelements(var_add->src[0]) == 1) {
        epsilon = var_add->src[0];
        variance = var_add->src[1];
    } else if (ggml_nelements(var_add->src[1]) == 1) {
        variance = var_add->src[0];
        epsilon = var_add->src[1];
    }

    const ggml_tensor* weight = mul->src[0] == div_t   ? mul->src[1]
                                : mul->src[1] == div_t ? mul->src[0]
                                                       : nullptr;
    const ggml_tensor* bias = out->src[0] == mul   ? out->src[1]
                              : out->src[1] == mul ? out->src[0]
                                                   : nullptr;

    const int64_t channels = input->ne[1];
    const bool graph_ok =
        sqrt_t->src[0] == var_add && div_t->src[0] == sub && div_t->src[1] == sqrt_t;
    // one value per channel, along the channel axis: any other broadcast stays unfused
    const auto per_channel = [&](const ggml_tensor* t) {
        return t != nullptr && t->ne[1] == channels && ggml_nelements(t) == channels;
    };
    const bool params_ok = epsilon != nullptr && per_channel(mean) && per_channel(variance) &&
                           per_channel(weight) && per_channel(bias);
    const bool types_ok =
        input->type == GGML_TYPE_F32 && mean->type == GGML_TYPE_F32 && variance != nullptr &&
        variance->type == GGML_TYPE_F32 && epsilon != nullptr && epsilon->type == GGML_TYPE_F32 &&
        weight != nullptr && weight->type == GGML_TYPE_F32 && bias != nullptr &&
        bias->type == GGML_TYPE_F32 && sub->type == GGML_TYPE_F32 &&
        var_add->type == GGML_TYPE_F32 && sqrt_t->type == GGML_TYPE_F32 &&
        div_t->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && out->type == GGML_TYPE_F32;
    const bool layout_ok =
        ggml_is_contiguous(input) && ggml_is_contiguous(mean) && variance != nullptr &&
        ggml_is_contiguous(variance) && epsilon != nullptr && ggml_is_contiguous(epsilon) &&
        weight != nullptr && ggml_is_contiguous(weight) && bias != nullptr &&
        ggml_is_contiguous(bias) && ggml_is_contiguous(out) && ggml_are_same_shape(input, out);

    if (!graph_ok || !params_ok || !types_ok || !layout_ok) {
        return 0;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    const int64_t nelements = ggml_nelements(input);
    constexpr int kBlockSize = 256;
    const int64_t blocks = (nelements + kBlockSize - 1) / kBlockSize;

    static constexpr enum ggml_op kBatchNormTransposeOps[9] = {
        GGML_OP_SUB, GGML_OP_ADD,     GGML_OP_SQRT, GGML_OP_DIV,   GGML_OP_MUL,
        GGML_OP_ADD, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_UNARY,
    };
    const int transpose_out_node = i + 8;
    if (ctx->can_fuse_subgraph(cgraph, i, 9, kBatchNormTransposeOps, &transpose_out_node, 1)) {
        ggml_tensor* permute = ggml_graph_node(cgraph, i + 6);
        ggml_tensor* cont = ggml_graph_node(cgraph, i + 7);
        ggml_tensor* silu = ggml_graph_node(cgraph, i + 8);
        const bool transpose_ok =
            permute->src[0] == out && cont->src[0] == permute && silu->src[0] == cont &&
            ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && permute->type == GGML_TYPE_F32 &&
            cont->type == GGML_TYPE_F32 && silu->type == GGML_TYPE_F32 &&
            permute->ne[0] == input->ne[1] && permute->ne[1] == input->ne[0] &&
            permute->ne[2] == input->ne[2] && permute->ne[3] == input->ne[3] &&
            permute->nb[0] == out->nb[1] && permute->nb[1] == out->nb[0] &&
            permute->nb[2] == out->nb[2] && permute->nb[3] == out->nb[3] &&
            ggml_is_contiguous(cont) && ggml_is_contiguous(silu) && ggml_are_same_shape(cont, silu);
        if (transpose_ok && ctx->check_fusion_memory_ranges(cgraph, i, 9, &transpose_out_node, 1)) {
            batch_norm_silu_transpose_f32_kernel<<<blocks, kBlockSize, 0, stream>>>(
                static_cast<const float*>(input->data), static_cast<const float*>(mean->data),
                static_cast<const float*>(variance->data), static_cast<const float*>(epsilon->data),
                static_cast<const float*>(weight->data), static_cast<const float*>(bias->data),
                static_cast<float*>(silu->data), nelements, input->ne[0], input->ne[1]);
            return 9;
        }
    }

    if (ctx->check_fusion_memory_ranges(cgraph, i, 6, &out_node, 1)) {
        batch_norm_f32_kernel<<<blocks, kBlockSize, 0, stream>>>(
            static_cast<const float*>(input->data), static_cast<const float*>(mean->data),
            static_cast<const float*>(variance->data), static_cast<const float*>(epsilon->data),
            static_cast<const float*>(weight->data), static_cast<const float*>(bias->data),
            static_cast<float*>(out->data), nelements, input->ne[0], input->ne[1]);
        return 6;
    }

    return 0;
}

int
try_fuse_scale_add(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int i) {
    static constexpr enum ggml_op kOps[2] = {GGML_OP_SCALE, GGML_OP_ADD};
    if (!ctx->can_fuse(cgraph, i, kOps, 2)) {
        return 0;
    }

    const ggml_tensor* scale_node = ggml_graph_node(cgraph, i);
    ggml_tensor* add_node = ggml_graph_node(cgraph, i + 1);
    const ggml_tensor* residual = add_node->src[0] == scale_node   ? add_node->src[1]
                                  : add_node->src[1] == scale_node ? add_node->src[0]
                                                                   : nullptr;

    float scale = 0.0f;
    float bias = 0.0f;
    std::memcpy(&scale, scale_node->op_params, sizeof(float));
    std::memcpy(&bias, reinterpret_cast<const float*>(scale_node->op_params) + 1, sizeof(float));
    const bool eligible = residual != nullptr && bias == 0.0f &&
                          scale_node->src[0]->type == GGML_TYPE_F32 &&
                          residual->type == GGML_TYPE_F32 && add_node->type == GGML_TYPE_F32 &&
                          ggml_are_same_shape(scale_node->src[0], residual) &&
                          ggml_are_same_shape(scale_node->src[0], add_node) &&
                          ggml_is_contiguous(scale_node->src[0]) && ggml_is_contiguous(residual) &&
                          ggml_is_contiguous(add_node);
    // The kernel reads element i of both inputs before it writes element i, so the output may be
    // one of the inputs (an in-place add) but must not overlap an input in any other way.
    const auto overlap_ok = [add_node](const ggml_tensor* in) {
        const char* out0 = static_cast<const char*>(add_node->data);
        const char* in0 = static_cast<const char*>(in->data);
        return out0 == in0 || out0 + ggml_nbytes(add_node) <= in0 || in0 + ggml_nbytes(in) <= out0;
    };
    if (!eligible || !overlap_ok(scale_node->src[0]) || !overlap_ok(residual)) {
        return 0;
    }

    const int64_t nelements = ggml_nelements(scale_node->src[0]);
    const int64_t num_blocks =
        std::min(kMaxGridDimX, (nelements + kScaleBlockSize - 1) / kScaleBlockSize);
    scale_add_f32_kernel<<<
        num_blocks, kScaleBlockSize, 0, static_cast<cudaStream_t>(ctx->stream)>>>(
        static_cast<const float*>(scale_node->src[0]->data),
        static_cast<const float*>(residual->data), static_cast<float*>(add_node->data), scale,
        nelements);
    return 2;
}

int
try_fuse_silu_to_16(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int i) {
    static constexpr enum ggml_op kOps[2] = {GGML_OP_UNARY, GGML_OP_CPY};
    if (!ctx->can_fuse(cgraph, i, kOps, 2)) {
        return 0;
    }

    const ggml_tensor* silu_node = ggml_graph_node(cgraph, i);
    ggml_tensor* cast_node = ggml_graph_node(cgraph, i + 1);
    const bool native_bf16 = NEMO_CUDA_CC_IS_NVIDIA(ctx->cc) && ctx->cc >= NEMO_CUDA_CC_AMPERE &&
                             ctx->highest_compiled_arch >= NEMO_CUDA_CC_AMPERE;
    const bool cast_supported =
        cast_node->type == GGML_TYPE_F16 || (cast_node->type == GGML_TYPE_BF16 && native_bf16);
    const bool eligible =
        cast_supported && ggml_get_unary_op(silu_node) == GGML_UNARY_OP_SILU &&
        cast_node->src[0] == silu_node && silu_node->src[0]->type == GGML_TYPE_F32 &&
        silu_node->type == GGML_TYPE_F32 && ggml_are_same_shape(silu_node->src[0], cast_node) &&
        ggml_is_contiguous(silu_node->src[0]) && ggml_is_contiguous(cast_node);
    const int out_node = i + 1;
    if (!eligible || !ctx->check_fusion_memory_ranges(cgraph, i, 2, &out_node, 1)) {
        return 0;
    }

    const ggml_tensor* src = silu_node->src[0];
    const int64_t nelements = ggml_nelements(src);
    const int64_t num_blocks = (nelements + kSiluBlockSize - 1) / kSiluBlockSize;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    if (cast_node->type == GGML_TYPE_BF16) {
        silu_f32_to_bf16_kernel<<<num_blocks, kSiluBlockSize, 0, stream>>>(
            static_cast<const float*>(src->data), static_cast<nv_bfloat16*>(cast_node->data),
            nelements);
    } else {
        silu_f32_to_f16_kernel<<<num_blocks, kSiluBlockSize, 0, stream>>>(
            static_cast<const float*>(src->data), static_cast<half*>(cast_node->data), nelements);
    }
    return 2;
}

int
try_fuse_norm_mul_add_cast(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int i) {
    static constexpr enum ggml_op kCastOps[4] = {
        GGML_OP_NORM,
        GGML_OP_MUL,
        GGML_OP_ADD,
        GGML_OP_CPY,
    };
    const bool native_bf16 = NEMO_CUDA_CC_IS_NVIDIA(ctx->cc) && ctx->cc >= NEMO_CUDA_CC_AMPERE &&
                             ctx->highest_compiled_arch >= NEMO_CUDA_CC_AMPERE;

    if (ctx->can_fuse(cgraph, i, kCastOps, 4)) {
        ggml_tensor* norm = ggml_graph_node(cgraph, i);
        ggml_tensor* mul = ggml_graph_node(cgraph, i + 1);
        ggml_tensor* add = ggml_graph_node(cgraph, i + 2);
        ggml_tensor* cast = ggml_graph_node(cgraph, i + 3);

        const ggml_tensor* gamma = mul->src[0] == norm   ? mul->src[1]
                                   : mul->src[1] == norm ? mul->src[0]
                                                         : nullptr;
        const ggml_tensor* beta = add->src[0] == mul   ? add->src[1]
                                  : add->src[1] == mul ? add->src[0]
                                                       : nullptr;
        const bool cast_supported =
            cast->type == GGML_TYPE_F16 || (cast->type == GGML_TYPE_BF16 && native_bf16);
        const bool eligible =
            cast_supported && cast->src[0] == add && norm->src[0]->type == GGML_TYPE_F32 &&
            norm->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
            add->type == GGML_TYPE_F32 && gamma != nullptr && beta != nullptr &&
            gamma->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 && ggml_is_vector(gamma) &&
            gamma->ne[0] == norm->ne[0] && ggml_is_vector(beta) && beta->ne[0] == norm->ne[0] &&
            ggml_is_contiguous(gamma) && ggml_is_contiguous(beta) && ggml_is_contiguous(mul) &&
            ggml_is_contiguous(add) && ggml_is_contiguous(cast) && ggml_are_same_shape(norm, cast);
        const int out_node = i + 3;
        if (eligible && ctx->check_fusion_memory_ranges(cgraph, i, 4, &out_node, 1)) {
            const ggml_tensor* norm_src = norm->src[0];
            float eps = 0.0f;
            std::memcpy(&eps, norm->op_params, sizeof(float));
            const size_t ts0 = ggml_type_size(norm_src->type);
            const int64_t s01 = norm_src->nb[1] / ts0;
            const int64_t s02 = norm_src->nb[2] / ts0;
            const int64_t s03 = norm_src->nb[3] / ts0;
            if (cast->type == GGML_TYPE_BF16) {
                launch_norm_mul_add_cast(
                    ctx, static_cast<const float*>(norm_src->data),
                    static_cast<const float*>(gamma->data), static_cast<const float*>(beta->data),
                    static_cast<nv_bfloat16*>(cast->data), static_cast<int>(norm_src->ne[0]),
                    static_cast<int>(norm_src->ne[1]), static_cast<int>(norm_src->ne[2]),
                    static_cast<int>(norm_src->ne[3]), s01, s02, s03, eps);
            } else {
                launch_norm_mul_add_cast(
                    ctx, static_cast<const float*>(norm_src->data),
                    static_cast<const float*>(gamma->data), static_cast<const float*>(beta->data),
                    static_cast<half*>(cast->data), static_cast<int>(norm_src->ne[0]),
                    static_cast<int>(norm_src->ne[1]), static_cast<int>(norm_src->ne[2]),
                    static_cast<int>(norm_src->ne[3]), s01, s02, s03, eps);
            }
            return 4;
        }
    }

    // Tuned F32 LayerNorm affine for FastConformer widths (ncols == 768 or 1024).
    if (ctx->can_fuse(cgraph, i, kCastOps, 3)) {
        ggml_tensor* norm = ggml_graph_node(cgraph, i);
        const int64_t ncols = norm->ne[0];
        if (ncols != 768 && ncols != 1024) {
            return 0;
        }
        ggml_tensor* mul = ggml_graph_node(cgraph, i + 1);
        ggml_tensor* add = ggml_graph_node(cgraph, i + 2);
        const ggml_tensor* gamma = mul->src[0] == norm   ? mul->src[1]
                                   : mul->src[1] == norm ? mul->src[0]
                                                         : nullptr;
        const ggml_tensor* beta = add->src[0] == mul   ? add->src[1]
                                  : add->src[1] == mul ? add->src[0]
                                                       : nullptr;
        const bool eligible =
            norm->src[0]->type == GGML_TYPE_F32 && norm->type == GGML_TYPE_F32 &&
            mul->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && gamma != nullptr &&
            beta != nullptr && gamma->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 &&
            ggml_is_vector(gamma) && gamma->ne[0] == ncols && ggml_is_vector(beta) &&
            beta->ne[0] == ncols && ggml_is_contiguous(gamma) && ggml_is_contiguous(beta) &&
            ggml_is_contiguous(mul) && ggml_is_contiguous(add) && ggml_are_same_shape(norm, add);
        const int out_node = i + 2;
        if (eligible && ctx->check_fusion_memory_ranges(cgraph, i, 3, &out_node, 1)) {
            const ggml_tensor* norm_src = norm->src[0];
            float eps = 0.0f;
            std::memcpy(&eps, norm->op_params, sizeof(float));
            const size_t ts0 = ggml_type_size(norm_src->type);
            const int64_t s01 = norm_src->nb[1] / ts0;
            const int64_t s02 = norm_src->nb[2] / ts0;
            const int64_t s03 = norm_src->nb[3] / ts0;
            launch_norm_mul_add_cast(
                ctx, static_cast<const float*>(norm_src->data),
                static_cast<const float*>(gamma->data), static_cast<const float*>(beta->data),
                static_cast<float*>(add->data), static_cast<int>(norm_src->ne[0]),
                static_cast<int>(norm_src->ne[1]), static_cast<int>(norm_src->ne[2]),
                static_cast<int>(norm_src->ne[3]), s01, s02, s03, eps);
            return 3;
        }
    }

    return 0;
}

}  // namespace nemo_speech::kernels
