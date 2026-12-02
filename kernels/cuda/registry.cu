// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "cuda_common.cuh"
#include "custom_ops.h"
#include "ggml-cuda.h"

namespace nemo_speech::kernels {

void
register_cuda_ops_impl() {
    ggml_cuda_register_custom_op(kOpFusedAttn, fused_attention_supports, fused_attention_compute);
    ggml_cuda_register_custom_op(kOpConv1dFused, conv1d_fused_supports, conv1d_fused_compute);

    ggml_cuda_register_fusion_pass(
        kFusionConvTranspose1dGrouped2, try_fuse_conv_transpose_1d_grouped2);
    ggml_cuda_register_fusion_pass(kFusionHalfSnake, try_fuse_half_snake);
    ggml_cuda_register_fusion_pass(kFusionBatchNorm, try_fuse_batch_norm);
    ggml_cuda_register_fusion_pass(kFusionScaleAdd, try_fuse_scale_add);
    ggml_cuda_register_fusion_pass(kFusionSiluTo16, try_fuse_silu_to_16);
    ggml_cuda_register_fusion_pass(kFusionNormMulAddCast, try_fuse_norm_mul_add_cast);
    ggml_cuda_register_fusion_pass(kFusionBiasRoundBf16, try_fuse_bias_round_bf16);
}

}  // namespace nemo_speech::kernels
