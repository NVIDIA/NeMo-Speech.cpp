// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "model.h"

namespace nemo_speech::tts {

class DecoderKvCache;
class DecoderCrossKvCache;

ggml_tensor* layer_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* weight);
ggml_tensor* linear(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, ggml_tensor* b = nullptr);
ggml_tensor* batch_mul_mat(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x);
ggml_tensor* batch_linear(
    ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, ggml_tensor* b = nullptr);
// joined (optional): the taps joined along the input dimension (magpietts_layer::ff_*_cat);
// then one GEMM over the stacked shifted inputs instead of one per tap
ggml_tensor* causal_conv1d(
    ggml_context* ctx, ggml_tensor* x, const std::vector<ggml_tensor*>& kernels,
    ggml_tensor* joined = nullptr);
bool magpietts_joined_convs_enabled();
ggml_tensor* self_attention(
    ggml_context* ctx, const magpietts_transformer& tr, const magpietts_layer& layer,
    ggml_tensor* x);
ggml_tensor* self_attention_cached(
    ggml_context* ctx, ggml_cgraph* gf, const magpietts_transformer& tr,
    const magpietts_layer& layer, DecoderKvCache& kv, int layer_index, int n_past, ggml_tensor* x);
ggml_tensor* cross_attention(
    ggml_context* ctx, const magpietts_transformer& tr, const magpietts_layer& layer,
    ggml_tensor* x, ggml_tensor* memory, ggml_tensor* attn_prior = nullptr,
    ggml_tensor** last_attn = nullptr);
// softmax_bias (optional): additive [n_kv_override] bias fused into soft_max_ext (scale + bias +
// softmax in one kernel); the attention then spans n_kv_override cached rows (padded text
// capacity) and attn_prior is ignored (fold the log prior into the bias).
ggml_tensor* cross_attention_cached(
    ggml_context* ctx, const magpietts_transformer& tr, const magpietts_layer& layer,
    const DecoderCrossKvCache& cross_kv, int layer_index, ggml_tensor* x,
    ggml_tensor* attn_prior = nullptr, ggml_tensor** last_attn = nullptr, bool prior_is_log = false,
    ggml_tensor* softmax_bias = nullptr, int64_t n_kv_override = 0);
ggml_tensor* transformer_forward(
    ggml_context* ctx, const magpietts_transformer& tr, ggml_tensor* x, ggml_tensor* pos,
    ggml_tensor* cond, ggml_tensor* attn_prior = nullptr,
    std::vector<ggml_tensor*>* alignment_outputs = nullptr);
ggml_tensor* transformer_forward_cached(
    ggml_context* ctx, ggml_cgraph* gf, const magpietts_transformer& tr, ggml_tensor* x,
    ggml_tensor* pos, ggml_tensor* cond, DecoderKvCache& kv, DecoderCrossKvCache* cross_kv,
    int n_past, ggml_tensor* attn_prior = nullptr,
    std::vector<ggml_tensor*>* alignment_outputs = nullptr, ggml_tensor* cross_bias = nullptr,
    ggml_tensor* cross_bias_prior = nullptr, int64_t cross_n_kv = 0);
// cross_bias / cross_bias_prior: additive [cross_n_kv, n_tokens] softmax biases for the cached
// cross-attention over cross_n_kv rows (padding mask; the prior's layers take cross_bias_prior,
// the mask plus the log prior). attn_prior is ignored when they are given.
ggml_context* new_graph_context();
// Text lengths padded to a few fixed sizes, so graphs over the text keep stable shapes.
bool magpietts_text_buckets_enabled();
int magpietts_text_bucket(int n, int max_len);
void tag_graph_first_node(ggml_cgraph* gf);
bool compute_graph(
    const magpietts_model& model, ggml_context* ctx, ggml_cgraph* gf,
    const std::vector<std::pair<std::string, std::vector<int32_t>>>& i32_inputs,
    const std::vector<std::pair<std::string, std::vector<float>>>& f32_inputs, int threads,
    ggml_gallocr_t* keep_allocr = nullptr, ggml_backend_t backend = nullptr, bool one_shot = false);
// keep_allocr: when it already holds an allocator that one is reused (its buffer grows on
// demand) and handed back, so repeated graphs do not malloc/free per call. backend: overrides
// model.backend for allocation and compute (a side stream for background work). one_shot: the
// graph runs once per request (encoder, cross K/V, decoder prefill); it is computed on
// model.backend without CUDA graph capture.
std::vector<int32_t> positions(int n);
std::vector<int32_t> positions_range(int start, int n);

}  // namespace nemo_speech::tts
