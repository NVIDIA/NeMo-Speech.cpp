// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "cuda_common.cuh"
#include "custom_ops.h"
#include "ggml-cuda.h"

namespace nemo_speech::kernels {

namespace {

struct CustomOp {
    uint32_t id;
    ggml_cuda_custom_op_supports_fn supports;
    ggml_cuda_custom_op_compute_fn compute;
};

struct FusionPass {
    uint32_t id;
    ggml_cuda_fusion_pass_fn pass;
};

// One table for register and unregister. The fusion passes run in this order.
constexpr CustomOp kCustomOps[] = {
    {kOpFusedAttn, fused_attention_supports, fused_attention_compute},
    {kOpConv1dFused, conv1d_fused_supports, conv1d_fused_compute},
};

constexpr FusionPass kFusionPasses[] = {
    {kFusionConvTranspose1dGrouped2, try_fuse_conv_transpose_1d_grouped2},
    {kFusionHalfSnake, try_fuse_half_snake},
    {kFusionBatchNorm, try_fuse_batch_norm},
    {kFusionScaleAdd, try_fuse_scale_add},
    {kFusionSiluTo16, try_fuse_silu_to_16},
    {kFusionNormMulAddCast, try_fuse_norm_mul_add_cast},
    {kFusionBiasRoundBf16, try_fuse_bias_round_bf16},
};

}  // namespace

void
register_cuda_ops_impl() {
    for (const CustomOp& op : kCustomOps) {
        ggml_cuda_register_custom_op(op.id, op.supports, op.compute);
    }
    for (const FusionPass& pass : kFusionPasses) {
        ggml_cuda_register_fusion_pass(pass.id, pass.pass);
    }
}

void
unregister_cuda_ops_impl() {
    for (const CustomOp& op : kCustomOps) {
        ggml_cuda_unregister_custom_op(op.id, op.compute);
    }
    for (const FusionPass& pass : kFusionPasses) {
        ggml_cuda_unregister_fusion_pass(pass.id, pass.pass);
    }
}

}  // namespace nemo_speech::kernels
