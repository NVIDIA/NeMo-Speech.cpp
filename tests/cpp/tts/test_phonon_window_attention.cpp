// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// ggml_fused_attn_window (patched CUDA ggml) against a host reference: windowed causal attention
// over per-stream F16 K/V rings, across calls of different lengths, ring wrap-around, streams on
// non-contiguous arena slots, a stream reset, and q/k/v given as strided views of a fused QKV
// buffer; with q/k rotated by the caller (rope_base 0) and by the op. Exits 77 (skipped) without
// a CUDA device.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

namespace {

constexpr int kHd = 64, kH = 8, kC = kHd * kH, kCtx = 250, kRing = 320, kSlots = 4, kB = 3;

float
f16_round(float x) {
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
}

// Rotates pair i of a 64-wide head by step pos (ggml_rope mode 0, freq base `base`).
void
rotate(float* x, int64_t pos, float base) {
    if (base == 0.0f)
        return;
    for (int i = 0; i < kHd / 2; ++i) {
        const float th = (float)pos * std::pow(base, -2.0f * i / kHd);
        const float c = std::cos(th), s = std::sin(th), a = x[2 * i], b = x[2 * i + 1];
        x[2 * i] = a * c - b * s;
        x[2 * i + 1] = a * s + b * c;
    }
}

// 1: pass, 0: fail, 77: unsupported.
int
run(ggml_backend_t backend, float rope_base) {
    // Persistent arena.
    ggml_init_params ap = {ggml_tensor_overhead() * 4, nullptr, true};
    ggml_context* actx = ggml_init(ap);
    ggml_tensor* arena = ggml_new_tensor_4d(actx, GGML_TYPE_F16, kHd, kRing, kH, 2 * kSlots);
    ggml_backend_buffer_t abuf = ggml_backend_alloc_ctx_tensors(actx, backend);
    ggml_backend_buffer_clear(abuf, 0);

    const int slots[kB] = {2, 0, 3};
    std::vector<std::vector<float>> hist_k(kB), hist_v(kB);  // [step][h][d], F16-rounded
    int done[kB] = {0, 0, 0};
    const int lengths[] = {64, 64, 16, 32, 64, 64, 48, 64, 64, 16, 64, 64, 64, 32};
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float scale = 1.0f / std::sqrt((float)kHd);
    double worst = 0.0;
    bool ok = true, checked_support = false;
    int call = 0;
    for (int T : lengths) {
        if (call == 7) {  // stream 1 restarts
            done[1] = 0;
            hist_k[1].clear();
            hist_v[1].clear();
        }
        ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
        ggml_context* ctx = ggml_init(gp);
        ggml_tensor* qkv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3 * kC, T, kB);
        const size_t es = sizeof(float);
        auto view = [&](int part) {
            return ggml_view_4d(
                ctx, qkv, kHd, kH, T, kB, kHd * es, qkv->nb[1], qkv->nb[2], (size_t)part * kC * es);
        };
        ggml_tensor* sl = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kB);
        ggml_tensor* dn = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kB);
        ggml_tensor* out = ggml_fused_attn_window(
            ctx, view(0), view(1), view(2), arena, sl, dn, kCtx, scale, rope_base);
        if (!checked_support) {
            if (!ggml_backend_supports_op(backend, out)) {
                std::fprintf(stderr, "SKIP: ggml_fused_attn_window unsupported on this device\n");
                ggml_free(ctx);
                ggml_backend_buffer_free(abuf);
                ggml_free(actx);
                return 77;
            }
            checked_support = true;
        }
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

        std::vector<float> h_qkv((size_t)3 * kC * T * kB);
        for (float& x : h_qkv) x = nd(rng);
        int32_t h_done[kB];
        for (int b = 0; b < kB; ++b) h_done[b] = done[b];
        ggml_backend_tensor_set(qkv, h_qkv.data(), 0, h_qkv.size() * es);
        ggml_backend_tensor_set(sl, slots, 0, sizeof(slots));
        ggml_backend_tensor_set(dn, h_done, 0, sizeof(h_done));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL: graph compute\n");
            return 0;
        }
        std::vector<float> got((size_t)kC * T * kB);
        ggml_backend_tensor_get(out, got.data(), 0, got.size() * es);

        // Reference: append this call's K/V, then attend the window.
        for (int b = 0; b < kB; ++b) {
            for (int t = 0; t < T; ++t) {
                const float* row = &h_qkv[((size_t)b * T + t) * 3 * kC];
                std::vector<float> kr(row + kC, row + 2 * kC);
                for (int h = 0; h < kH; ++h) rotate(&kr[(size_t)h * kHd], done[b] + t, rope_base);
                for (int i = 0; i < kC; ++i) {
                    hist_k[b].push_back(f16_round(kr[i]));
                    hist_v[b].push_back(f16_round(row[2 * kC + i]));
                }
            }
            for (int t = 0; t < T; ++t) {
                const int q = done[b] + t;
                const int k0 = std::max(0, q - kCtx);
                std::vector<float> qr(
                    &h_qkv[((size_t)b * T + t) * 3 * kC],
                    &h_qkv[((size_t)b * T + t) * 3 * kC] + kC);
                for (int h = 0; h < kH; ++h) rotate(&qr[(size_t)h * kHd], q, rope_base);
                for (int h = 0; h < kH; ++h) {
                    std::vector<double> s(q - k0 + 1);
                    double m = -1e30;
                    for (int j = k0; j <= q; ++j) {
                        double acc = 0;
                        for (int d = 0; d < kHd; ++d)
                            acc += (double)f16_round(qr[h * kHd + d]) *
                                   hist_k[b][(size_t)j * kC + h * kHd + d];
                        s[j - k0] = acc * scale;
                        m = std::max(m, s[j - k0]);
                    }
                    double den = 0;
                    for (double& x : s) den += (x = std::exp(x - m));
                    for (int d = 0; d < kHd; ++d) {
                        double o = 0;
                        for (int j = k0; j <= q; ++j)
                            o += s[j - k0] * hist_v[b][(size_t)j * kC + h * kHd + d];
                        o /= den;
                        const double g = got[((size_t)b * T + t) * kC + h * kHd + d];
                        if (!std::isfinite(g))
                            ok = false;
                        worst = std::max(worst, std::fabs(g - o));
                    }
                }
            }
            done[b] += T;
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ++call;
    }
    // F16 inputs and F16 probabilities: errors of a few 1e-3 on O(1) outputs are expected.
    ok = ok && worst < 1e-2;
    std::printf(
        "%s: windowed ring attention (rope_base %g) vs reference over %d calls (max |diff| "
        "%.2e)\n",
        ok ? "ok" : "FAIL", rope_base, call, worst);
    ggml_backend_buffer_free(abuf);
    ggml_free(actx);
    return ok ? 1 : 0;
}

}  // namespace

int
main() {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "SKIP: CUDA backend unavailable\n");
        return 77;
    }
    int failed = 0;
    for (float base : {0.0f, 10000.0f}) {
        const int r = run(backend, base);
        if (r == 77) {
            ggml_backend_free(backend);
            return 77;
        }
        failed += r == 0;
    }
    ggml_backend_free(backend);
    return failed ? 1 : 0;
}
