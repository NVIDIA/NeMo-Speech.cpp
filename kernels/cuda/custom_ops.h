// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#include "ggml.h"

namespace nemo_speech::kernels {

// Stable op IDs for ggml_custom_op_ext / ggml_cuda_register_custom_op.
constexpr uint32_t kOpFusedAttn = 0x4E4D0001u;
constexpr uint32_t kOpConv1dFused = 0x4E4D0002u;
constexpr uint32_t kOpConformerConvDw = 0x4E4D0003u;
constexpr uint32_t kOpConvStem = 0x4E4D0004u;
constexpr uint32_t kOpConvPointwise = 0x4E4D0005u;
constexpr uint32_t kOpStftPower = 0x4E4D0006u;
constexpr uint32_t kOpConvTranspose1dGrouped2 = 0x4E4D0007u;

// Stable fusion pass IDs for ggml_cuda_register_fusion_pass.
constexpr uint32_t kFusionConvTranspose1dGrouped2 = 0x4E4D1001u;
constexpr uint32_t kFusionHalfSnake = 0x4E4D1002u;
constexpr uint32_t kFusionBatchNorm = 0x4E4D1003u;
constexpr uint32_t kFusionScaleAdd = 0x4E4D1004u;
constexpr uint32_t kFusionSiluTo16 = 0x4E4D1005u;
constexpr uint32_t kFusionNormMulAddCast = 0x4E4D1006u;
constexpr uint32_t kFusionBiasRoundBf16 = 0x4E4D1007u;
constexpr uint32_t kFusionGemmEpilogue = 0x4E4D1008u;

// Largest depthwise kernel of conformer_conv_dw.
constexpr int kConformerConvDwMaxK = 31;

// FFT algorithm of stft_power.
enum StftAlgo : int32_t {
    kStftAlgoAuto = 0,       // radix-2 for power-of-two n_fft, Bluestein otherwise
    kStftAlgoRadix2 = 1,     // power-of-two n_fft only (<= 4096)
    kStftAlgoBluestein = 2,  // any n_fft (<= 2048): radix-2 transforms of 2^k >= 2*n_fft - 1 points
};

// Inline op_params payloads (must fit within GGML_CUSTOM_OP_EXT_MAX_PARAMS = 52 bytes).
struct FusedAttnParams {
    float scale;
    int32_t cache_len;
    int32_t tensor_cores;  // fused_attn_set_tensor_cores
};

struct StftPowerParams {
    int32_t hop;
    int32_t p0;
    int32_t algo;  // StftAlgo, never kStftAlgoAuto
};

struct ConvTranspose1dGrouped2Params {
    int32_t stride;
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
static_assert(sizeof(StftPowerParams) <= 52, "StftPowerParams exceeds inline op_params limit");
static_assert(
    sizeof(ConvTranspose1dGrouped2Params) <= 52,
    "ConvTranspose1dGrouped2Params exceeds inline op_params limit");

// Idempotent registration of all NeMo-Speech custom ops and CUDA graph-fusion passes: the CUDA
// kernels when they are compiled in, and the CPU functions of the ops that have one.
// Safe to call from any thread; no-op without the patched ggml.
// The registration is removed when the library that holds this code is unloaded.
// Throws std::bad_alloc, with nothing registered, when the host is out of memory.
void register_cuda_ops();

// Fused multi-head attention with optional relative-position (Transformer-XL) terms and an
// optional persistent circular K/V cache, on the CUDA and CPU backends; others report the op as
// unsupported.
//
// Types: Q and the output are F32. K and V share one type, F32 or F16, and P has the same type.
// The CUDA backend also needs a power-of-two d_k.
struct ggml_tensor* fused_relpos_attn(
    struct ggml_context* ctx, struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v,
    struct ggml_tensor* p, struct ggml_tensor* bias_u, struct ggml_tensor* bias_v,
    struct ggml_tensor* mask, float scale, bool merge_heads);

// Compute an offline fused_relpos_attn node with F16 K/V/P as cuBLAS tensor-core GEMMs (F16
// operands, F32 accumulation) and one shift/mask/softmax kernel on CUDA, instead of the per-query
// kernels. The CPU, and nodes with F32 K/V/P, ignore the flag.
void fused_attn_set_tensor_cores(struct ggml_tensor* a, bool enable);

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
// cache: the streams' histories [pad, C, batch], or with cache_rows a slot arena [pad * C, rows]
// (F32, contiguous): stream b reads row cache_rows[b] and the op writes its next history (the
// last pad columns of [history | x]) to row cache_rows[batch + b] (cache_rows I32 [batch, 2],
// rows that must differ from every row read), so no gather or scatter runs around the op.
struct ggml_tensor* conv1d_fused(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* cache,
    struct ggml_tensor* w_packed, struct ggml_tensor* bias, struct ggml_tensor* alpha,
    struct ggml_tensor* alpha_inv, int kernel, int dilation, int cout, int snake_channels,
    float slope, struct ggml_tensor* cache_rows = nullptr);

// Grouped fused causal 1-D convolution (up to 3 kernel-size branches).
struct ggml_tensor* conv1d_fused_grouped(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* cache,
    struct ggml_tensor* w_packed, struct ggml_tensor* bias, struct ggml_tensor* alpha,
    struct ggml_tensor* alpha_inv, struct ggml_tensor* residual, int groups, const int* kernels,
    const int* dilations, int cout, int snake_channels, float slope, bool shared_input,
    bool residual_shared, struct ggml_tensor* cache_rows = nullptr);

// Transposed 1-D convolution of a batch of streams (CUDA only), for the NanoCodec upsampling
// layers: grouped convolutions with two input channels per output channel, stored dense.
//   out[t][co][b] = sum_{i, k: i * stride + k = t} sum_{c in {2co, 2co+1}} w[k][co][c] * x[i][c][b]
// w [2 * stride, Cout, 2 * Cout] F32 contiguous (ne[0] = K, as ggml_conv_transpose_1d); only its
// two non-zero input channels per output channel are read. x [T, 2 * Cout, B] F32 contiguous.
// Output [(T - 1) * stride + K, Cout, B] F32: the same values as ggml_conv_transpose_1d (padding
// 0, dilation 1) of each stream, which does not accept a batch.
struct ggml_tensor* conv_transpose_1d_grouped2(
    struct ggml_context* ctx, struct ggml_tensor* w, struct ggml_tensor* x, int stride);

// FastConformer convolution-module core over channel-inner activations (CUDA only):
//   g   = x[0:C] * sigmoid(x[C:2C]) * valid          (GLU, then zeroed padding frames)
//   y   = depthwise_conv(g, w, "same" padding) + dw_bias
//   out = silu((y - mean) / sqrt(var + eps) * gamma + beta)
// x [2C, T, B] F32 contiguous; valid: T*B elements (frame t of item b at b*T + t) or null;
// w: K*C elements, F32 or F16, ne[0] = K (odd, <= kConformerConvDwMaxK); dw_bias (or null),
// mean, var, gamma, beta: C elements F32; eps: 1 element F32. Output [C, T, B] of `type`
// (F32 or F16).
struct ggml_tensor* conformer_conv_dw(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* valid,
    struct ggml_tensor* w, struct ggml_tensor* dw_bias, struct ggml_tensor* mean,
    struct ggml_tensor* var, struct ggml_tensor* gamma, struct ggml_tensor* beta,
    struct ggml_tensor* eps, enum ggml_type type);

// First stage of a FastConformer striding subsampler (CUDA only):
//   out = relu(conv2d(x, w, stride 2, padding 1) + bias) * mask
// x [W, H, 1, B] F32; w [3, 3, 1, C] F32 or F16; bias: C elements F32; mask: OH*B elements F32
// (row oh of item b at b*OH + oh, broadcast over OW and C) or null.
// Output [OW, OH, C, B] F32 with OW = (W - 1) / 2 + 1, OH = (H - 1) / 2 + 1.
struct ggml_tensor* conv_stem(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* w,
    struct ggml_tensor* bias, struct ggml_tensor* mask);

// 1x1 convolution of a striding subsampler with its bias, ReLU and mask (CUDA only):
//   out[w, h, o, b] = relu(sum_c w[c, o] * x[w, h, c, b] + bias[o]) * mask[b * H + h]
// x [W, H, C, B] F32 contiguous; w: C*O elements (c fastest), F32 or F16; bias: O elements F32;
// mask: H*B elements F32 or null. Output [W, H, O, B] F32. Computed in TF32.
struct ggml_tensor* conv_pointwise(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* w,
    struct ggml_tensor* bias, struct ggml_tensor* mask);

// Power spectrum of hop-strided, windowed frames (CUDA only):
//   frame t of item b holds x[t*hop - p0 + j, 0, b] * window[j], j < n_fft (zeros outside x)
//   out[k, t, b] = |FFT(frame)[k]|^2, k <= n_fft/2, computed in F32
// x [n, 1, B] F32 (rows may be strided); window [n_fft] F32.
// Output [n_fft/2 + 1, (n + 2*p0 - n_fft)/hop + 1, B] F32.
struct ggml_tensor* stft_power(
    struct ggml_context* ctx, struct ggml_tensor* x, struct ggml_tensor* window, int hop, int p0,
    StftAlgo algo);

}  // namespace nemo_speech::kernels
