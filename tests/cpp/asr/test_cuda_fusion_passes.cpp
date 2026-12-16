// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GPU correctness tests for first-party CUDA graph-fusion passes registered via
// ggml_cuda_register_fusion_pass():
//   - BatchNorm (6-node) and BatchNorm + Permute + Cont + SiLU (9-node)
//   - Macaron SCALE + ADD
//   - SiLU -> F16 / BF16 cast epilogue
//   - LayerNorm + gamma + beta -> BF16 cast epilogue (and tuned ncols=768 F32)
//   - VoiceChat bias + BF16-round (+ optional ReLU) epilogue
// and for the registry itself: a second registration of a pass id takes over when the first is
// removed, as when one of two libraries that link the kernels is unloaded.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "custom_ops.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

namespace {

float
silu_ref(float x) {
    return x / (1.0f + std::exp(-x));
}

float
round_bf16_ref(float x) {
    return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x));
}

bool
check_close(
    const char* name, const std::vector<float>& got, const std::vector<float>& ref, float tol) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL [%s]: %zu values, expected %zu\n", name, got.size(), ref.size());
        return false;
    }
    float max_err = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        // std::max drops a NaN second argument, so check each value
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            std::fprintf(stderr, "FAIL [%s]: non-finite value at index %zu\n", name, i);
            return false;
        }
        max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
    }
    if (max_err > tol) {
        std::fprintf(stderr, "FAIL [%s]: max_err=%g > tol=%g\n", name, max_err, tol);
        return false;
    }
    std::printf("OK [%s]: max_err=%g\n", name, max_err);
    return true;
}

bool
test_batch_norm_fusions(ggml_backend_t backend, bool with_silu_transpose) {
    constexpr int64_t T = 17;
    constexpr int64_t C = 32;
    constexpr int64_t B = 2;
    const size_t n = static_cast<size_t>(T * C * B);

    ggml_init_params p{ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(p);

    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, C, B);
    ggml_tensor* mean = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, C, 1);
    ggml_tensor* var = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, C, 1);
    ggml_tensor* eps = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor* weight = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, C, 1);
    ggml_tensor* bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, C, 1);

    ggml_tensor* sub = ggml_sub(ctx, x, mean);
    ggml_tensor* var_add = ggml_add(ctx, var, eps);
    ggml_tensor* denom = ggml_sqrt(ctx, var_add);
    ggml_tensor* norm = ggml_div(ctx, sub, denom);
    ggml_tensor* mul = ggml_mul(ctx, norm, weight);
    ggml_tensor* out = ggml_add(ctx, mul, bias);
    if (with_silu_transpose) {
        ggml_tensor* perm = ggml_permute(ctx, out, 1, 0, 2, 3);
        ggml_tensor* cont = ggml_cont(ctx, perm);
        out = ggml_silu(ctx, cont);
    }

    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> hx(n), hmean(C), hvar(C), hw(C), hb(C);
    float heps = 1e-5f;
    for (size_t i = 0; i < n; ++i) hx[i] = std::sin(0.07f * static_cast<float>(i)) * 2.0f;
    for (int64_t c = 0; c < C; ++c) {
        hmean[c] = 0.1f * std::cos(static_cast<float>(c));
        hvar[c] = 0.5f + 0.05f * static_cast<float>(c);
        hw[c] = 0.8f + 0.02f * static_cast<float>(c);
        hb[c] = -0.3f + 0.01f * static_cast<float>(c);
    }
    ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));
    ggml_backend_tensor_set(mean, hmean.data(), 0, hmean.size() * sizeof(float));
    ggml_backend_tensor_set(var, hvar.data(), 0, hvar.size() * sizeof(float));
    ggml_backend_tensor_set(eps, &heps, 0, sizeof(float));
    ggml_backend_tensor_set(weight, hw.data(), 0, hw.size() * sizeof(float));
    ggml_backend_tensor_set(bias, hb.data(), 0, hb.size() * sizeof(float));

    ggml_backend_graph_compute(backend, graph);

    std::vector<float> got(n), ref(n);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t t = 0; t < T; ++t) {
                const size_t idx = static_cast<size_t>((b * C + c) * T + t);
                const float v = ((hx[idx] - hmean[c]) / std::sqrt(hvar[c] + heps)) * hw[c] + hb[c];
                if (with_silu_transpose) {
                    const size_t dst_idx = static_cast<size_t>((b * T + t) * C + c);
                    ref[dst_idx] = silu_ref(v);
                } else {
                    ref[idx] = v;
                }
            }
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return check_close(with_silu_transpose ? "bn_silu_transpose" : "bn", got, ref, 1e-5f);
}

bool
test_scale_add_and_silu_cast(ggml_backend_t backend) {
    constexpr int64_t N = 2048;
    ggml_init_params p{ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(p);

    ggml_tensor* x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor* res = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor* scaled = ggml_scale(ctx, x, 0.5f);
    ggml_tensor* macaron = ggml_add(ctx, scaled, res);

    ggml_tensor* silu = ggml_silu(ctx, x);
    ggml_tensor* silu_bf16 = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, N);
    ggml_tensor* cast_bf16 = ggml_cpy(ctx, silu, silu_bf16);

    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, macaron);
    ggml_build_forward_expand(graph, cast_bf16);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> hx(N), hres(N);
    for (int64_t i = 0; i < N; ++i) {
        hx[i] = std::sin(0.013f * static_cast<float>(i)) * 3.0f;
        hres[i] = std::cos(0.017f * static_cast<float>(i));
    }
    ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));
    ggml_backend_tensor_set(res, hres.data(), 0, hres.size() * sizeof(float));

    ggml_backend_graph_compute(backend, graph);

    std::vector<float> got_mac(N), ref_mac(N), got_silu(N), ref_silu(N);
    std::vector<ggml_bf16_t> raw_bf16(N);
    ggml_backend_tensor_get(macaron, got_mac.data(), 0, got_mac.size() * sizeof(float));
    ggml_backend_tensor_get(cast_bf16, raw_bf16.data(), 0, raw_bf16.size() * sizeof(ggml_bf16_t));
    for (int64_t i = 0; i < N; ++i) {
        ref_mac[i] = hres[i] + 0.5f * hx[i];
        got_silu[i] = ggml_bf16_to_fp32(raw_bf16[i]);
        ref_silu[i] = round_bf16_ref(silu_ref(hx[i]));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return check_close("scale_add", got_mac, ref_mac, 1e-6f) &&
           check_close("silu_to_bf16", got_silu, ref_silu, 2e-2f);
}

bool
test_norm_mul_add_cast(ggml_backend_t backend) {
    constexpr int64_t D = 768;
    constexpr int64_t T = 8;
    constexpr float kEps = 1e-5f;

    ggml_init_params p{ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(p);

    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
    ggml_tensor* gamma = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
    ggml_tensor* beta = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
    ggml_tensor* norm = ggml_norm(ctx, x, kEps);
    ggml_tensor* mul = ggml_mul(ctx, norm, gamma);
    ggml_tensor* add = ggml_add(ctx, mul, beta);
    ggml_tensor* dst = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, D, T);
    ggml_tensor* out = ggml_cpy(ctx, add, dst);

    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> hx(D * T), hg(D), hb(D);
    for (int64_t i = 0; i < D * T; ++i) hx[i] = std::sin(0.011f * static_cast<float>(i)) * 2.0f;
    for (int64_t d = 0; d < D; ++d) {
        hg[d] = 0.7f + 0.3f * std::cos(0.02f * static_cast<float>(d));
        hb[d] = -0.2f + 0.1f * std::sin(0.03f * static_cast<float>(d));
    }
    ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));
    ggml_backend_tensor_set(gamma, hg.data(), 0, hg.size() * sizeof(float));
    ggml_backend_tensor_set(beta, hb.data(), 0, hb.size() * sizeof(float));

    ggml_backend_graph_compute(backend, graph);

    std::vector<ggml_bf16_t> raw(D * T);
    ggml_backend_tensor_get(out, raw.data(), 0, raw.size() * sizeof(ggml_bf16_t));
    std::vector<float> got(D * T), ref(D * T);
    for (int64_t t = 0; t < T; ++t) {
        double sum = 0.0, sum2 = 0.0;
        for (int64_t d = 0; d < D; ++d) {
            const double v = hx[t * D + d];
            sum += v;
            sum2 += v * v;
        }
        const double mean = sum / D;
        const double var = sum2 / D - mean * mean;
        const double inv_std = 1.0 / std::sqrt(var + kEps);
        for (int64_t d = 0; d < D; ++d) {
            const float v = static_cast<float>((hx[t * D + d] - mean) * inv_std) * hg[d] + hb[d];
            got[t * D + d] = ggml_bf16_to_fp32(raw[t * D + d]);
            ref[t * D + d] = round_bf16_ref(v);
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return check_close("norm_mul_add_bf16", got, ref, 2e-2f);
}

bool
test_voicechat_bias_round_bf16(ggml_backend_t backend, bool with_relu) {
    constexpr int64_t W = 16;
    constexpr int64_t H = 12;
    constexpr int64_t C = 8;
    const size_t n = static_cast<size_t>(W * H * C);

    ggml_init_params p{ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(p);

    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, W, H, C);
    ggml_tensor* bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, C);
    ggml_tensor* added = ggml_add(ctx, x, bias);
    ggml_tensor* bf16_buf = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, W, H, C);
    ggml_tensor* to_bf16 = ggml_cpy(ctx, added, bf16_buf);
    ggml_tensor* f32_buf = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, W, H, C);
    ggml_tensor* out = ggml_cpy(ctx, to_bf16, f32_buf);
    if (with_relu) {
        out = ggml_relu(ctx, out);
    }

    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> hx(n), hb(C);
    for (size_t i = 0; i < n; ++i) hx[i] = std::sin(0.05f * static_cast<float>(i)) * 2.5f;
    for (int64_t c = 0; c < C; ++c) hb[c] = -0.4f + 0.12f * static_cast<float>(c);
    ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));
    ggml_backend_tensor_set(bias, hb.data(), 0, hb.size() * sizeof(float));

    ggml_backend_graph_compute(backend, graph);

    std::vector<float> got(n), ref(n);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t w = 0; w < W; ++w) {
                const size_t idx = static_cast<size_t>((c * H + h) * W + w);
                float v = round_bf16_ref(hx[idx] + hb[c]);
                if (with_relu) {
                    v = std::max(v, 0.0f);
                }
                ref[idx] = v;
            }
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return check_close(with_relu ? "bias_round_bf16_relu" : "bias_round_bf16", got, ref, 1e-6f);
}

int g_first_calls = 0;
int g_second_calls = 0;

int
count_first(const ggml_cuda_custom_op_ctx*, ggml_cgraph*, int) {
    ++g_first_calls;
    return 0;
}

int
count_second(const ggml_cuda_custom_op_ctx*, ggml_cgraph*, int) {
    ++g_second_calls;
    return 0;
}

// Computes a one-node graph. Each call uses another size, so no CUDA graph is replayed and the
// fusion passes run.
void
compute_sqr(ggml_backend_t backend, int64_t n) {
    ggml_init_params p{ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(p);
    ggml_tensor* x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor* out = ggml_sqr(ctx, x);
    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    const std::vector<float> hx(static_cast<size_t>(n), 1.0f);
    ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));
    g_first_calls = 0;
    g_second_calls = 0;
    ggml_backend_graph_compute(backend, graph);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

bool
test_registry_takeover(ggml_backend_t backend) {
    constexpr uint32_t kTestPass = 0x7E570001u;
    bool ok = ggml_cuda_register_fusion_pass(kTestPass, count_first) &&
              ggml_cuda_register_fusion_pass(kTestPass, count_second) &&
              ggml_cuda_register_fusion_pass(kTestPass, count_first);

    compute_sqr(backend, 16);
    ok = ok && g_first_calls > 0 && g_second_calls == 0;

    ggml_cuda_unregister_fusion_pass(kTestPass, count_first);
    compute_sqr(backend, 17);
    ok = ok && g_first_calls == 0 && g_second_calls > 0;

    ggml_cuda_unregister_fusion_pass(kTestPass, count_second);
    compute_sqr(backend, 18);
    ok = ok && g_first_calls == 0 && g_second_calls == 0;

    if (!ok) {
        std::fprintf(stderr, "FAIL [registry_takeover]\n");
        return false;
    }
    std::printf("OK [registry_takeover]\n");
    return true;
}

}  // namespace

int
main() {
    nemo_speech::kernels::register_cuda_ops();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!backend) {
        std::fprintf(stderr, "no GPU backend available; skipping\n");
        return 77;
    }

    bool ok = true;
    ok = test_batch_norm_fusions(backend, false) && ok;
    ok = test_batch_norm_fusions(backend, true) && ok;
    ok = test_scale_add_and_silu_cast(backend) && ok;
    ok = test_norm_mul_add_cast(backend) && ok;
    ok = test_voicechat_bias_round_bf16(backend, false) && ok;
    ok = test_voicechat_bias_round_bf16(backend, true) && ok;
    ok = test_registry_takeover(backend) && ok;

    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
