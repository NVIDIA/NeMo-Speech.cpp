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
constexpr uint32_t kOpFusedAttnWindow = 0x4E4D0007u;
constexpr uint32_t kOpFusedAttnSlot = 0x4E4D0008u;
constexpr uint32_t kOpConvTranspose1dStream = 0x4E4D0009u;
constexpr uint32_t kOpMatMulBi = 0x4E4D000Au;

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

struct WindowAttnParams {
    float scale;
    int32_t ctx_len;
    float rope_base;
};

struct SlotAttnParams {
    float scale;
};

// act_copy of conv_transpose1d_stream
enum ConvStreamAct : int32_t {
    kConvStreamActNone = 0,
    kConvStreamActElu = 1,
};

struct ConvTransposeStreamParams {
    int32_t stride;
    int32_t act_copy;  // ConvStreamAct
};

// flags of matmul_bi
enum MatMulBiFlags : int32_t {
    kMatMulBiLayerNorm = 1,  // LayerNorm prologue
    kMatMulBiGemm = 2,       // tensor-core GEMM form
};

struct MatMulBiParams {
    float eps;      // LayerNorm epsilon
    int32_t flags;  // MatMulBiFlags
    int32_t act;    // GGML_UNARY_OP_GELU_ERF or GGML_UNARY_OP_SILU after the bias, -1 none
};

static_assert(sizeof(WindowAttnParams) <= 52, "WindowAttnParams exceeds inline op_params limit");
static_assert(sizeof(SlotAttnParams) <= 52, "SlotAttnParams exceeds inline op_params limit");
static_assert(
    sizeof(ConvTransposeStreamParams) <= 52,
    "ConvTransposeStreamParams exceeds inline op_params limit");
static_assert(sizeof(MatMulBiParams) <= 52, "MatMulBiParams exceeds inline op_params limit");
static_assert(sizeof(FusedAttnParams) <= 52, "FusedAttnParams exceeds inline op_params limit");
static_assert(sizeof(Conv1dFusedParams) <= 52, "Conv1dFusedParams exceeds inline op_params limit");
static_assert(sizeof(StftPowerParams) <= 52, "StftPowerParams exceeds inline op_params limit");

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

// ---- In-flight batching ops (Phonon TTS). CUDA only: callers check ggml_backend_supports_op.

// Windowed causal attention over a persistent per-stream K/V ring, for streaming transformers with
// a fixed attention context (Phonon's Mimi decoder). Volta+ device code.
//   q, k, v: F32 [64, n_head, T, B]; each 64-wide row contiguous, otherwise any strides (e.g. views
//            of a fused QKV projection) that are multiples of 8 bytes, as is a view's offset.
//            T % 16 == 0.
//   kv:      F16 [64, ring, n_head, 2 * n_slots] persistent arena, 16-byte aligned (as is a view's
//            offset): slot s keeps K in plane 2s and V in plane 2s + 1; step p of a stream is ring
//            row p % ring.
//   slot_ids: I32 [B] arena slot of each stream; done: I32 [B] steps each stream decoded before
//            this call (0 after a reset).
//   rope_base: > 0 rotates q and k by their step (RoPE on interleaved pairs, as ggml_rope mode 0
//            with freq_base rope_base); 0 when q and k are already rotated.
// Writes this call's k/v (steps done .. done + T - 1) into the ring, then query step q = done + t
// attends key steps [max(0, q - ctx), q]. Needs ring >= ctx + T. No mask.
// Output: F32 [64 * n_head, T, B] (heads merged). The op writes kv as a side effect: the caller
// advances done after the graph runs.
struct ggml_tensor* fused_attn_window(
    struct ggml_context* ctx, struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v,
    struct ggml_tensor* kv, struct ggml_tensor* slot_ids, struct ggml_tensor* done, int ctx_len,
    float scale, float rope_base);

// Causal attention over persistent per-sequence F16 K/V caches, one query row per (slot,
// position): the decoder step of many independent streams (one row each), or the prefill of
// several sequences (consecutive positions each).
//   q, k, v:  F32 [d_k, n_head, R]; each d_k-wide row contiguous, otherwise any strides (e.g.
//             views of a fused QKV projection). d_k <= 64, d_k % 8 == 0.
//   k_cache, v_cache: F16 [d_k, cap, n_head, n_slots], contiguous and 16-byte aligned (as is a
//             view's offset); cap <= 8188.
//   slot_ids, pos: I32 [R]; row r writes its k/v at row pos[r] of slot slot_ids[r], then attends
//             rows [0, pos[r]] of that slot. Rows must write distinct (slot, pos).
//   inv_freq: F32 [d_k / 2] or null. Rotates q and k by their position (RoPE on interleaved
//             pairs: pair i turns by pos * inv_freq[i]); null when they are already rotated.
// Every row's result depends only on its own slot's cache, never on the other rows, so the op is
// batch-invariant. Output: F32 [d_k * n_head, R] (heads merged). The caches are written as a side
// effect.
struct ggml_tensor* fused_attn_slot(
    struct ggml_context* ctx, struct ggml_tensor* q, struct ggml_tensor* k, struct ggml_tensor* v,
    struct ggml_tensor* k_cache, struct ggml_tensor* v_cache, struct ggml_tensor* slot_ids,
    struct ggml_tensor* pos, struct ggml_tensor* inv_freq, float scale);

// Streaming transposed 1-D convolution over the channel-major activations of n independent
// streams, each with its carry in a per-slot arena (the arena is updated in place as a side
// effect, after the op has read it). Kernel 2 * stride and stride `stride`, as overlap-add of
// per-step products z[:, t, b] = [z0 | z1] (2 * stride * cout values; element j * cout + c of each
// half is output step j, channel c):
//   y[c, t*stride + j, b] = z0[j*cout + c, t, b] + (t > 0 ? z1[j*cout + c, t - 1, b]
//                           : carry[j*cout + c, slot b]) + bias[c]
// Afterwards carry[slot b] = z1[:, T - 1, b]. With dw (F32 [cout, 2 * stride], depthwise) z is
// instead the input x [cout, T, n] and the products are z[e, t] = x[e % cout, t] * dw[e].
//   z: [2 * stride * cout, T, n] (or [cout, T, n] with dw) F16 or F32, contiguous
//   carry: [stride * cout, n_slots] F16 or F32; slots: I32 [n]; bias: F32 [cout] or null
// Result [cout, stride * T, n] of out_type (F16 or F32). With act_copy kConvStreamActElu the
// result is [cout, stride * T, n, 2]: y, then elu(y), so consumers of either take a contiguous
// view and the activation runs once.
struct ggml_tensor* conv_transpose1d_stream(
    struct ggml_context* ctx, struct ggml_tensor* z, struct ggml_tensor* dw,
    struct ggml_tensor* carry, struct ggml_tensor* slots, struct ggml_tensor* bias, int stride,
    int cout, ConvStreamAct act_copy, enum ggml_type out_type);

// Batch-invariant matrix product: column c of the result depends only on column c of x, never on
// how many columns share the product, so a stream's output is bit-identical alone or batched.
// Activations stay F32 (no quantization). Weights w: Q8_0, F16 or F32 [k, m], rows contiguous;
// x: F32 [k, n, ...] with evenly spaced columns (strided views allowed).
//   result[r, c] = act(sum_k w[k, r] * x'[k, c] + bias[r]), or with gate and res
//                  (bias[r] + sum ...) * gate[r, c] + res[r, c], or + res[r, c] alone
// with the prologue x' = x, or LayerNorm(x[:, c]) (eps; then * ln_w + ln_b when given), then
// * mod_scale + mod_shift (per-column adaLN modulation, needs the LayerNorm). All the optional
// tensors are F32; bias, ln_w and ln_b are vectors, mod_scale and mod_shift have x's shape, gate
// and res the result's. act is GGML_UNARY_OP_GELU_ERF, GGML_UNARY_OP_SILU or -1 (none; not with
// gate). gemm selects the tensor-core GEMM form for Q8_0 weights (F16 activations, F32
// accumulation; the weight's other types take the GEMV form), meant for many columns such as a
// prefill; both forms are batch-invariant, and they differ slightly from each other.
// Output F32 [m, n, ...].
struct MatMulBiFusion {
    bool layer_norm = false;
    float eps = 0.0f;
    struct ggml_tensor* ln_w = nullptr;
    struct ggml_tensor* ln_b = nullptr;
    struct ggml_tensor* mod_scale = nullptr;
    struct ggml_tensor* mod_shift = nullptr;
    struct ggml_tensor* bias = nullptr;
    int act = -1;
    struct ggml_tensor* gate = nullptr;
    struct ggml_tensor* res = nullptr;
    bool gemm = false;
};

struct ggml_tensor* matmul_bi(
    struct ggml_context* ctx, struct ggml_tensor* w, struct ggml_tensor* x,
    const MatMulBiFusion& f = {});

}  // namespace nemo_speech::kernels
