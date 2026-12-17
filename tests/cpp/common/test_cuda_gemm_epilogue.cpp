// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstdio>
#include <vector>

#include "custom_ops.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

namespace {

bool
test_projection_bias(ggml_backend_t gpu, bool per_row) {
    constexpr int width = 32;
    ggml_context* ctx =
        ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, width);
    ggml_tensor* input = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, width, width);
    // [1, width] and [width] have the same element count and broadcast along different axes.
    ggml_tensor* bias =
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, per_row ? 1 : width, per_row ? width : 1);
    ggml_tensor* output = ggml_add(ctx, ggml_mul_mat(ctx, weights, input), bias);
    ggml_tensor* reference = ggml_mul_mat(ctx, weights, input);
    ggml_set_output(reference);
    ggml_set_output(output);
    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    ggml_build_forward_expand(graph, reference);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buffer);
    std::vector<ggml_fp16_t> w(width * width, ggml_fp32_to_fp16(0.0f));
    std::vector<ggml_fp16_t> x = w;
    for (int i = 0; i < width; ++i) {
        // One nonzero product per dot. The product rounds differently in F16 and F32,
        // so comparing with standalone GEMM also checks the accumulation policy on Volta.
        w[i * width] = ggml_fp32_to_fp16(0.875f);
        x[i * width] = ggml_fp32_to_fp16(0.73193359375f);
    }
    std::vector<float> b(width);
    for (int i = 0; i < width; ++i) b[i] = i * 0.125f;
    ggml_backend_tensor_set(weights, w.data(), 0, ggml_nbytes(weights));
    ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
    ggml_backend_tensor_set(bias, b.data(), 0, ggml_nbytes(bias));
    GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);

    std::vector<float> got(width * width), product(width * width);
    ggml_backend_tensor_get(output, got.data(), 0, ggml_nbytes(output));
    ggml_backend_tensor_get(reference, product.data(), 0, ggml_nbytes(reference));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);

    for (int i = 0; i < width * width; ++i) {
        const float want = product[i] + b[per_row ? i / width : i % width];
        if (got[i] != want) {
            std::fprintf(
                stderr, "%s projection bias at %d: got %g, expected %g\n",
                per_row ? "per-row" : "per-column", i, got[i], want);
            return false;
        }
    }
    return true;
}

enum class LayerNormCase { ResidualOutput, PerRowGamma, PerRowBeta };

bool
test_residual_layer_norm(ggml_backend_t gpu, LayerNormCase variant, bool cast) {
    constexpr int width = 1024;
    constexpr int inner = 32;
    constexpr float eps = 1.0e-5f;
    const bool residual_output = variant == LayerNormCase::ResidualOutput;
    const bool row_gamma = variant == LayerNormCase::PerRowGamma;
    const bool row_beta = variant == LayerNormCase::PerRowBeta;
    const int rows = residual_output ? 32 : width;
    ggml_context* ctx =
        ggml_init({ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, inner, width);
    ggml_tensor* input = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, inner, rows);
    ggml_tensor* bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    ggml_tensor* skip = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    ggml_tensor* gamma =
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row_gamma ? 1 : width, row_gamma ? rows : 1);
    ggml_tensor* beta =
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row_beta ? 1 : width, row_beta ? rows : 1);
    ggml_tensor* residual =
        ggml_add(ctx, ggml_add(ctx, ggml_mul_mat(ctx, weights, input), bias), skip);
    ggml_tensor* affine = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, residual, eps), gamma), beta);
    ggml_tensor* output = cast ? ggml_cast(ctx, affine, GGML_TYPE_F16) : affine;
    if (residual_output)
        ggml_set_output(residual);
    ggml_set_output(output);
    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buffer);
    for (ggml_tensor* zero : {weights, input, bias, residual})
        ggml_backend_tensor_memset(zero, 0, 0, ggml_nbytes(zero));
    std::vector<float> skip_values(width * rows), gamma_values(width), beta_values(width);
    for (int i = 0; i < width * rows; ++i) skip_values[i] = 1.0f + (i % 16);
    for (int i = 0; i < width; ++i) {
        gamma_values[i] = 1.0f + (i % 7) * 0.25f;
        beta_values[i] = (i % 5) * 0.25f;
    }
    ggml_backend_tensor_set(skip, skip_values.data(), 0, ggml_nbytes(skip));
    ggml_backend_tensor_set(gamma, gamma_values.data(), 0, ggml_nbytes(gamma));
    ggml_backend_tensor_set(beta, beta_values.data(), 0, ggml_nbytes(beta));
    GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);

    std::vector<float> got(width * rows), got_residual;
    if (cast) {
        std::vector<ggml_fp16_t> half(got.size());
        ggml_backend_tensor_get(output, half.data(), 0, ggml_nbytes(output));
        ggml_fp16_to_fp32_row(half.data(), got.data(), got.size());
    } else {
        ggml_backend_tensor_get(output, got.data(), 0, ggml_nbytes(output));
    }
    if (residual_output) {
        got_residual.resize(got.size());
        ggml_backend_tensor_get(residual, got_residual.data(), 0, ggml_nbytes(residual));
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);

    if (residual_output && got_residual != skip_values) {
        std::fprintf(stderr, "LayerNorm did not preserve the residual graph output\n");
        return false;
    }
    for (int i = 0; i < width * rows; ++i) {
        const int row = i / width;
        const int col = i % width;
        // Every input row is 1..16 repeated, with mean 8.5 and variance 21.25.
        const float norm = (skip_values[i] - 8.5f) / std::sqrt(21.25f + eps);
        const float want =
            norm * gamma_values[row_gamma ? row : col] + beta_values[row_beta ? row : col];
        if (!(std::fabs(got[i] - want) <= (cast ? 0.002f : 1.0e-5f))) {
            std::fprintf(
                stderr, "LayerNorm case %d (cast=%d) at %d: got %g, expected %g\n",
                static_cast<int>(variant), cast, i, got[i], want);
            return false;
        }
    }
    return true;
}

}  // namespace

int
main() {
    ggml_backend_load_all();
    // the projection fusion is a registered pass
    nemo_speech::kernels::register_cuda_ops();
    ggml_backend_t gpu = ggml_backend_init_by_name("CUDA0", nullptr);
    if (!gpu) {
        std::fprintf(stderr, "no CUDA backend available; skipping\n");
        return 77;
    }
    bool ok = test_projection_bias(gpu, true);
    ok &= test_projection_bias(gpu, false);
    ok &= test_residual_layer_norm(gpu, LayerNormCase::ResidualOutput, false);
    for (bool cast : {false, true}) {
        ok &= test_residual_layer_norm(gpu, LayerNormCase::PerRowGamma, cast);
        ok &= test_residual_layer_norm(gpu, LayerNormCase::PerRowBeta, cast);
    }
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
