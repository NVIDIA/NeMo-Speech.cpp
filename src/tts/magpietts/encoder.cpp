// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "encoder.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "graph.h"
#include "nvtx_utils.h"

namespace nemo_speech::tts {


bool
MagpieEncoder::eval(
    const std::vector<int32_t>& tokens, int threads, std::vector<float>& out) const {
    const ggml_nvtx::range nvtx_range("magpietts_encoder_eval");
    const int n = (int)tokens.size();
    if (n <= 0 || n > model_.hparams.n_ctx) {
        fprintf(stderr, "invalid token length %d (max %d)\n", n, model_.hparams.n_ctx);
        return false;
    }

    ggml_context* ctx = new_graph_context();
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, MAGPIETTS_MAX_NODES, false);

    ggml_tensor* tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    ggml_set_name(tok, "magpietts_encoder_tokens");
    ggml_set_input(tok);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    ggml_set_name(pos, "magpietts_encoder_positions");
    ggml_set_input(pos);

    ggml_tensor* x = ggml_get_rows(ctx, model_.text_embedding, tok);
    x = transformer_forward(ctx, model_.encoder, x, pos, nullptr);
    x = ggml_cont(ctx, ggml_cast(ctx, x, GGML_TYPE_F32));
    ggml_set_name(x, "magpietts_encoder_out");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);

    ggml_gallocr_t allocr = nullptr;
    const bool ok = compute_graph(
        model_, ctx, gf,
        {{"magpietts_encoder_tokens", tokens}, {"magpietts_encoder_positions", positions(n)}}, {},
        threads, &allocr, nullptr, true);
    if (!ok) {
        ggml_free(ctx);
        return false;
    }

    out.resize((size_t)model_.hparams.n_embd * n);
    MagpiePinnedHostScratch output_staging;
    magpietts_backend_tensor_get_staged(
        model_, output_staging, x, out.data(), 0, out.size() * sizeof(float));
    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    return true;
}

struct MagpieEncoder::CachedGraph {
    ggml_context* ctx = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_tensor* out = nullptr;
    ggml_gallocr_t allocr = nullptr;
    std::mutex mutex;  // one evaluation at a time per graph
    ~CachedGraph() {
        if (allocr)
            ggml_gallocr_free(allocr);
        if (ctx)
            ggml_free(ctx);
    }
};

MagpieEncoder::~MagpieEncoder() = default;

MagpieEncoder::CachedGraph*
MagpieEncoder::cachedGraph(int n_graph, ggml_backend_t backend) const {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    auto& slot = cache_[{backend, n_graph}];
    if (slot)
        return slot.get();
    auto g = std::make_shared<CachedGraph>();
    g->ctx = new_graph_context();
    g->gf = ggml_new_graph_custom(g->ctx, MAGPIETTS_MAX_NODES, false);
    ggml_tensor* tok = ggml_new_tensor_1d(g->ctx, GGML_TYPE_I32, n_graph);
    ggml_set_name(tok, "magpietts_encoder_tokens");
    ggml_set_input(tok);
    ggml_tensor* pos = ggml_new_tensor_1d(g->ctx, GGML_TYPE_I32, n_graph);
    ggml_set_name(pos, "magpietts_encoder_positions");
    ggml_set_input(pos);
    ggml_tensor* x = ggml_get_rows(g->ctx, model_.text_embedding, tok);
    x = transformer_forward(g->ctx, model_.encoder, x, pos, nullptr);
    x = ggml_cont(g->ctx, ggml_cast(g->ctx, x, GGML_TYPE_F32));
    ggml_set_name(x, "magpietts_encoder_out");
    ggml_set_output(x);
    ggml_build_forward_expand(g->gf, x);
    g->out = x;
    g->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!g->allocr)
        return nullptr;
    slot = std::move(g);
    return slot.get();
}

bool
MagpieEncoder::evalDevice(
    const std::vector<int32_t>& tokens, int threads, magpietts_backend_tensor& out,
    ggml_backend_t backend, ggml_gallocr_t* keep_allocr) const {
    const ggml_nvtx::range nvtx_range("magpietts_encoder_eval_device");
    (void)keep_allocr;  // each cached graph keeps its own allocator
    const int n = (int)tokens.size();
    if (n <= 0 || n > model_.hparams.n_ctx) {
        fprintf(stderr, "invalid token length %d (max %d)\n", n, model_.hparams.n_ctx);
        return false;
    }
    if (!out.alloc2d(model_, GGML_TYPE_F32, model_.hparams.n_embd, n, "text_cond_device")) {
        return false;
    }
    if (!backend)
        backend = model_.backend;

    // The text encoder is causal (masked self-attention, causal convolutions): tokens appended
    // after the text cannot change the text's own outputs. Padding to a bucket length keeps the
    // prebuilt graph's shapes, so the CUDA backend replays its captured CUDA graph.
    const int n_graph =
        magpietts_text_buckets_enabled() ? magpietts_text_bucket(n, model_.hparams.n_ctx) : n;
    std::vector<int32_t> graph_tokens = tokens;
    // pad with the last token: any valid id works, the padded rows are discarded
    graph_tokens.resize((size_t)n_graph, tokens.back());

    CachedGraph* g = cachedGraph(n_graph, backend);
    if (!g)
        return false;
    std::lock_guard<std::mutex> lock(g->mutex);
    ggml_gallocr_t allocr = g->allocr;
    const bool ok = compute_graph(
        model_, g->ctx, g->gf,
        {{"magpietts_encoder_tokens", graph_tokens},
         {"magpietts_encoder_positions", positions(n_graph)}},
        {}, threads, &allocr, backend);
    if (!ok)
        return false;

    // only the text's own rows leave the encoder
    ggml_init_params params = {ggml_tensor_overhead(), nullptr, true};
    ggml_context* vctx = ggml_init(params);
    ggml_tensor* rows = ggml_view_2d(vctx, g->out, g->out->ne[0], n, g->out->nb[1], 0);
    ggml_backend_view_init(rows);
    ggml_backend_tensor_copy(rows, out.tensor);
    ggml_free(vctx);
    return true;
}

}  // namespace nemo_speech::tts
