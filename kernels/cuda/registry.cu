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
    {kOpConformerConvDw, conformer_conv_dw_supports, conformer_conv_dw_compute},
    {kOpConvStem, conv_stem_supports, conv_stem_compute},
    {kOpConvPointwise, conv_pointwise_supports, conv_pointwise_compute},
    {kOpStftPower, stft_power_supports, stft_power_compute},
    {kOpFusedAttnWindow, fused_attn_window_supports, fused_attn_window_compute},
    {kOpFusedAttnSlot, fused_attn_slot_supports, fused_attn_slot_compute},
    {kOpConvTranspose1dStream, conv_transpose1d_stream_supports, conv_transpose1d_stream_compute},
    {kOpMatMulBi, matmul_bi_supports, matmul_bi_compute},
    // built by the patched ggml, ids in ggml.h
    {GGML_NEMO_OP_BUILD_KQ_MASK, kq_mask_supports, kq_mask_compute},
    {GGML_NEMO_OP_KQ_MASK_HOLD, kq_mask_hold_supports, kq_mask_hold_compute},
    {GGML_NEMO_OP_SSM_GATE_NORM, ssm_gate_norm_supports, ssm_gate_norm_compute},
    {GGML_NEMO_OP_SSM_CONV_RAGGED, ssm_conv_ragged_supports, ssm_conv_ragged_compute},
    {GGML_NEMO_OP_SSM_SCAN_PACKED, ssm_scan_packed_supports, ssm_scan_packed_compute},
    {GGML_NEMO_OP_DFLASH_CONV, dflash_conv_supports, dflash_conv_compute},
};

constexpr FusionPass kFusionPasses[] = {
    {kFusionConvTranspose1dGrouped2, try_fuse_conv_transpose_1d_grouped2},
    {kFusionHalfSnake, try_fuse_half_snake},
    {kFusionBatchNorm, try_fuse_batch_norm},
    {kFusionScaleAdd, try_fuse_scale_add},
    {kFusionSiluTo16, try_fuse_silu_to_16},
    {kFusionNormMulAddCast, try_fuse_norm_mul_add_cast},
    {kFusionBiasRoundBf16, try_fuse_bias_round_bf16},
    {kFusionGemmEpilogue, try_fuse_gemm_epilogue},
};

}  // namespace

bool
register_cuda_ops_impl() {
    // The table holds no zero id or null function, so a registration fails only when the host is
    // out of memory. The caller then removes the entries that were added.
    for (const CustomOp& op : kCustomOps) {
        if (!ggml_cuda_register_custom_op(op.id, op.supports, op.compute)) {
            return false;
        }
    }
    for (const FusionPass& pass : kFusionPasses) {
        if (!ggml_cuda_register_fusion_pass(pass.id, pass.pass)) {
            return false;
        }
    }
    return true;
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
