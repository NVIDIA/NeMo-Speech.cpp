// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#include "ggml.h"

namespace nemo_speech::kernels {

// Stable op IDs for ggml_custom_op_ext / ggml_cuda_register_custom_op.
constexpr uint32_t kOpFusedAttn = 0x4E4D0001u;
constexpr uint32_t kOpConv1dFused = 0x4E4D0002u;

// Stable fusion pass IDs for ggml_cuda_register_fusion_pass.
constexpr uint32_t kFusionConvTranspose1dGrouped2 = 0x4E4D1001u;
constexpr uint32_t kFusionHalfSnake = 0x4E4D1002u;
constexpr uint32_t kFusionBatchNorm = 0x4E4D1003u;
constexpr uint32_t kFusionScaleAdd = 0x4E4D1004u;
constexpr uint32_t kFusionSiluTo16 = 0x4E4D1005u;
constexpr uint32_t kFusionNormMulAddCast = 0x4E4D1006u;
constexpr uint32_t kFusionBiasRoundBf16 = 0x4E4D1007u;

// Inline op_params payloads (must fit within GGML_CUSTOM_OP_EXT_MAX_PARAMS = 52 bytes).
struct FusedAttnParams {
    float scale;
    int32_t cache_len;
};

struct Conv1dFusedParams {
    float slope;
    int32_t snake_channels;
    int32_t cout;
    int32_t max_pad;
    uint16_t kernels[3];
    uint16_t dilations[3];
    uint8_t groups;
    uint8_t has_alpha;
    uint8_t shared_input;
    uint8_t residual_shared;
};

static_assert(sizeof(FusedAttnParams) <= 52, "FusedAttnParams exceeds inline op_params limit");
static_assert(sizeof(Conv1dFusedParams) <= 52, "Conv1dFusedParams exceeds inline op_params limit");

// Idempotent registration of all NeMo-Speech CUDA custom ops and graph-fusion passes.
// Safe to call from any thread; no-op when CUDA custom kernels are not compiled in.
// The registration is removed when the library that holds this code is unloaded.
void register_cuda_ops();

// Fused multi-head attention with relative-position (Transformer-XL) terms.
// CUDA-only (reports unsupported on CPU / other backends).
struct ggml_tensor* fused_relpos_attn(
    struct ggml_context* ctx, struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v,
    struct ggml_tensor* p, struct ggml_tensor* bias_u, struct ggml_tensor* bias_v,
    struct ggml_tensor* mask, float scale, bool merge_heads);

// Streaming variant with a persistent circular K/V ring arena.
struct ggml_tensor* fused_relpos_attn_cached(
    struct ggml_context* ctx, struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v,
    struct ggml_tensor* p, struct ggml_tensor* bias_u, struct ggml_tensor* bias_v,
    struct ggml_tensor* mask, struct ggml_tensor* kv_cache, struct ggml_tensor* slot_ids,
    struct ggml_tensor* cache_state, int64_t cache_len, float scale, bool merge_heads);

// Standard cached attention (no relative-position terms) for MagpieTTS.
struct ggml_tensor* fused_attn_cached(
    struct ggml_context* ctx, struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v,
    struct ggml_tensor* mask, struct ggml_tensor* kv_cache, struct ggml_tensor* slot_ids,
    struct ggml_tensor* cache_state, int64_t cache_len, float scale, bool merge_heads);

// Fused causal 1-D convolution with optional half-snake / leaky-ReLU activation.
struct ggml_tensor* conv1d_fused(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* cache,
    struct ggml_tensor* w_packed, struct ggml_tensor* bias, struct ggml_tensor* alpha,
    struct ggml_tensor* alpha_inv, int kernel, int dilation, int cout, int snake_channels,
    float slope);

// Grouped fused causal 1-D convolution (up to 3 kernel-size branches).
struct ggml_tensor* conv1d_fused_grouped(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* cache,
    struct ggml_tensor* w_packed, struct ggml_tensor* bias, struct ggml_tensor* alpha,
    struct ggml_tensor* alpha_inv, struct ggml_tensor* residual, int groups, const int* kernels,
    const int* dilations, int cout, int snake_channels, float slope, bool shared_input,
    bool residual_shared);

}  // namespace nemo_speech::kernels
