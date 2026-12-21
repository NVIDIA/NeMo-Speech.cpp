// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// VoiceChat perception-stem BF16 bias + round (+ optional ReLU) epilogue fusion,
// registered via ggml_cuda_register_fusion_pass().

#include "cuda_common.cuh"

namespace nemo_speech::kernels {

namespace {

template <bool apply_relu>
__global__ void
f32_add_bias_round_bf16_to_f32_kernel(
    const float* __restrict__ src, const float* __restrict__ bias, float* __restrict__ dst,
    int64_t count, int64_t ne0, int64_t ne1, int64_t ne2, int64_t bne0, int64_t bne1, int64_t bne2,
    int64_t bne3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= NEMO_CUDA_CC_AMPERE
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }

    int64_t coordinate = i;
    const int64_t i0 = coordinate % ne0;
    coordinate /= ne0;
    const int64_t i1 = coordinate % ne1;
    coordinate /= ne1;
    const int64_t i2 = coordinate % ne2;
    const int64_t i3 = coordinate / ne2;
    const int64_t bias_index =
        (bne0 == 1 ? 0 : i0) +
        bne0 * ((bne1 == 1 ? 0 : i1) + bne1 * ((bne2 == 1 ? 0 : i2) + bne2 * (bne3 == 1 ? 0 : i3)));

    float value = __bfloat162float(__float2bfloat16(src[i] + bias[bias_index]));
    if constexpr (apply_relu) {
        value = fmaxf(value, 0.0f);
    }
    dst[i] = value;
#else
    (void)src;
    (void)bias;
    (void)dst;
    (void)count;
    (void)ne0;
    (void)ne1;
    (void)ne2;
    (void)bne0;
    (void)bne1;
    (void)bne2;
    (void)bne3;
    NEMO_NO_DEVICE_CODE;
#endif
}

void
launch_f32_add_bias_round_bf16_to_f32(
    const ggml_tensor* src, const ggml_tensor* bias, ggml_tensor* dst, bool apply_relu,
    cudaStream_t stream) {
    constexpr int kBlockSize = 256;
    const int64_t count = ggml_nelements(src);
    const int64_t blocks = (count + kBlockSize - 1) / kBlockSize;
    if (apply_relu) {
        f32_add_bias_round_bf16_to_f32_kernel<true><<<blocks, kBlockSize, 0, stream>>>(
            static_cast<const float*>(src->data), static_cast<const float*>(bias->data),
            static_cast<float*>(dst->data), count, src->ne[0], src->ne[1], src->ne[2], bias->ne[0],
            bias->ne[1], bias->ne[2], bias->ne[3]);
    } else {
        f32_add_bias_round_bf16_to_f32_kernel<false><<<blocks, kBlockSize, 0, stream>>>(
            static_cast<const float*>(src->data), static_cast<const float*>(bias->data),
            static_cast<float*>(dst->data), count, src->ne[0], src->ne[1], src->ne[2], bias->ne[0],
            bias->ne[1], bias->ne[2], bias->ne[3]);
    }
}

}  // namespace

int
try_fuse_bias_round_bf16(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int i) {
    static constexpr enum ggml_op kOpsRelu[4] = {
        GGML_OP_ADD,
        GGML_OP_CPY,
        GGML_OP_CPY,
        GGML_OP_UNARY,
    };
    static constexpr enum ggml_op kOpsNoRelu[3] = {
        GGML_OP_ADD,
        GGML_OP_CPY,
        GGML_OP_CPY,
    };

    const bool native_bf16 = NEMO_CUDA_CC_IS_NVIDIA(ctx->cc) && ctx->cc >= NEMO_CUDA_CC_AMPERE &&
                             ctx->highest_compiled_arch >= NEMO_CUDA_CC_AMPERE;
    if (!native_bf16) {
        return 0;
    }

    bool round_with_relu = false;
    bool round_pattern = false;
    if (ctx->can_fuse(cgraph, i, kOpsRelu, 4)) {
        ggml_tensor* relu_node = ggml_graph_node(cgraph, i + 3);
        round_with_relu = ggml_get_unary_op(relu_node) == GGML_UNARY_OP_RELU;
        round_pattern = round_with_relu;
    }
    if (!round_pattern && ctx->can_fuse(cgraph, i, kOpsNoRelu, 3)) {
        round_pattern = true;
    }
    if (!round_pattern) {
        return 0;
    }

    ggml_tensor* add_node = ggml_graph_node(cgraph, i);
    ggml_tensor* bf16_node = ggml_graph_node(cgraph, i + 1);
    ggml_tensor* rounded_node = ggml_graph_node(cgraph, i + 2);
    ggml_tensor* output_node = round_with_relu ? ggml_graph_node(cgraph, i + 3) : rounded_node;

    const ggml_tensor* activation =
        ggml_are_same_shape(add_node, add_node->src[0])   ? add_node->src[0]
        : ggml_are_same_shape(add_node, add_node->src[1]) ? add_node->src[1]
                                                          : nullptr;
    const ggml_tensor* bias = activation == add_node->src[0]   ? add_node->src[1]
                              : activation == add_node->src[1] ? add_node->src[0]
                                                               : nullptr;
    bool broadcast_ok = bias != nullptr;
    for (int d = 0; broadcast_ok && d < GGML_MAX_DIMS; ++d) {
        broadcast_ok = bias->ne[d] == 1 || bias->ne[d] == activation->ne[d];
    }

    const bool eligible = activation != nullptr && bias != nullptr &&
                          bf16_node->src[0] == add_node && rounded_node->src[0] == bf16_node &&
                          (!round_with_relu || output_node->src[0] == rounded_node) &&
                          activation->type == GGML_TYPE_F32 && bias->type == GGML_TYPE_F32 &&
                          add_node->type == GGML_TYPE_F32 && bf16_node->type == GGML_TYPE_BF16 &&
                          rounded_node->type == GGML_TYPE_F32 &&
                          output_node->type == GGML_TYPE_F32 && broadcast_ok &&
                          ggml_is_contiguous(activation) && ggml_is_contiguous(bias) &&
                          ggml_is_contiguous(add_node) && ggml_is_contiguous(bf16_node) &&
                          ggml_is_contiguous(rounded_node) && ggml_is_contiguous(output_node) &&
                          ggml_are_same_shape(activation, output_node);

    const int n_nodes = round_with_relu ? 4 : 3;
    const int output_index = i + n_nodes - 1;
    if (eligible && ctx->check_fusion_memory_ranges(cgraph, i, n_nodes, &output_index, 1)) {
        launch_f32_add_bias_round_bf16_to_f32(
            activation, bias, output_node, round_with_relu, static_cast<cudaStream_t>(ctx->stream));
        return n_nodes;
    }

    return 0;
}

}  // namespace nemo_speech::kernels
