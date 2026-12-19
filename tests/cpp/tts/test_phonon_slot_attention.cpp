// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// ggml_fused_attn_slot (patched CUDA ggml) against a host reference: causal attention over
// per-sequence F16 K/V slot caches, with decode calls (one row per stream, streams on shuffled
// slots) and prefill calls (consecutive positions of several sequences in one call), q/k/v given
// as strided views of a fused QKV buffer, with and without RoPE. Also checks batch invariance: a
// row computed alone is bit-identical to the same row in a batch. Exits 77 (skipped) without a
// CUDA device.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

namespace {

constexpr int kHd = 64, kH = 8, kC = kHd * kH, kCap = 1024, kSlots = 6;

float
f16_round(float x) {
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
}

struct Fixture {
    ggml_backend_t be;
    ggml_context* actx = nullptr;
    ggml_backend_buffer_t abuf = nullptr;
    ggml_tensor *kc = nullptr, *vc = nullptr, *freq = nullptr;
    std::vector<float> inv;
};

// Runs one call: rows (slot, pos) with qkv rows [R][3C]. Returns 1 ok, 0 failure, 77 unsupported.
int
call(
    Fixture& f, bool rope, const std::vector<int>& slot, const std::vector<int>& pos,
    const std::vector<float>& qkv, std::vector<float>& out) {
    const int R = (int)slot.size();
    ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(gp);
    ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * kC, R);
    const size_t es = sizeof(float);
    auto view = [&](int part) {
        return ggml_view_3d(ctx, t, kHd, kH, R, kHd * es, t->nb[1], (size_t)part * kC * es);
    };
    ggml_tensor* sl = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, R);
    ggml_tensor* ps = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, R);
    ggml_tensor* o = ggml_fused_attn_slot(
        ctx, view(0), view(1), view(2), f.kc, f.vc, sl, ps, rope ? f.freq : nullptr,
        1.0f / std::sqrt((float)kHd));
    if (!ggml_backend_supports_op(f.be, o)) {
        ggml_free(ctx);
        return 77;
    }
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, f.be);
    ggml_backend_tensor_set(t, qkv.data(), 0, qkv.size() * es);
    ggml_backend_tensor_set(sl, slot.data(), 0, R * sizeof(int));
    ggml_backend_tensor_set(ps, pos.data(), 0, R * sizeof(int));
    const bool ok = ggml_backend_graph_compute(f.be, gf) == GGML_STATUS_SUCCESS;
    out.resize((size_t)R * kC);
    ggml_backend_tensor_get(o, out.data(), 0, out.size() * es);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? 1 : 0;
}

int
run(ggml_backend_t be, bool rope) {
    Fixture f;
    f.be = be;
    ggml_init_params ap = {ggml_tensor_overhead() * 4, nullptr, true};
    f.actx = ggml_init(ap);
    f.kc = ggml_new_tensor_4d(f.actx, GGML_TYPE_F16, kHd, kCap, kH, kSlots);
    f.vc = ggml_new_tensor_4d(f.actx, GGML_TYPE_F16, kHd, kCap, kH, kSlots);
    f.freq = ggml_new_tensor_1d(f.actx, GGML_TYPE_F32, kHd / 2);
    f.abuf = ggml_backend_alloc_ctx_tensors(f.actx, be);
    ggml_backend_buffer_clear(f.abuf, 0);
    f.inv.resize(kHd / 2);
    for (int i = 0; i < kHd / 2; ++i) f.inv[i] = std::pow(10000.0f, -2.0f * i / (float)kHd);
    ggml_backend_tensor_set(f.freq, f.inv.data(), 0, f.inv.size() * sizeof(float));

    // Host mirror of every slot: rotated, F16-rounded keys and values per position.
    std::vector<std::vector<float>> hk(kSlots, std::vector<float>((size_t)kCap * kC));
    std::vector<std::vector<float>> hv(kSlots, std::vector<float>((size_t)kCap * kC));
    std::vector<int> len(kSlots, 0);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float scale = 1.0f / std::sqrt((float)kHd);
    double worst = 0.0;
    bool ok = true;
    int calls = 0, bi_checks = 0;

    auto rot = [&](float* x, int p) {
        if (!rope)
            return;
        for (int i = 0; i < kHd / 2; ++i) {
            const float th = (float)p * f.inv[i], c = std::cos(th), s = std::sin(th);
            const float a = x[2 * i], b = x[2 * i + 1];
            x[2 * i] = a * c - b * s;
            x[2 * i + 1] = a * s + b * c;
        }
    };

    // Schedule: prefill of 4 sequences (lengths 37, 5, 100, 1), then decode steps of 6 streams on
    // shuffled slots, another prefill appending to two of them, more decode.
    struct Call {
        std::vector<int> slot, pos;
    };
    std::vector<Call> plan;
    auto prefill = [&](std::vector<std::pair<int, int>> seqs) {  // (slot, rows)
        Call c;
        for (auto [s, n] : seqs)
            for (int i = 0; i < n; ++i) {
                c.slot.push_back(s);
                c.pos.push_back(len[s] + i);
            }
        for (auto [s, n] : seqs) len[s] += n;
        plan.push_back(c);
    };
    auto decode = [&](int steps) {
        for (int st = 0; st < steps; ++st) {
            std::vector<int> order(kSlots);
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), rng);
            Call c;
            for (int s : order) {
                c.slot.push_back(s);
                c.pos.push_back(len[s]++);
            }
            plan.push_back(c);
        }
    };
    prefill({{2, 37}, {0, 5}, {4, 100}, {5, 1}, {1, 16}, {3, 9}});
    decode(5);
    prefill({{3, 64}, {0, 20}});
    decode(4);
    std::fill(len.begin(), len.end(), 0);  // the mirror is rebuilt as the plan replays

    for (const Call& c : plan) {
        const int R = (int)c.slot.size();
        std::vector<float> qkv((size_t)R * 3 * kC);
        for (float& x : qkv) x = nd(rng);
        std::vector<float> got;
        if (int r = call(f, rope, c.slot, c.pos, qkv, got); r != 1) {
            ggml_backend_buffer_free(f.abuf);
            ggml_free(f.actx);
            return r;
        }
        // Mirror the writes, then check every row.
        for (int r = 0; r < R; ++r) {
            const float* row = &qkv[(size_t)r * 3 * kC];
            for (int h = 0; h < kH; ++h) {
                std::vector<float> k(row + kC + h * kHd, row + kC + (h + 1) * kHd);
                rot(k.data(), c.pos[r]);
                for (int d = 0; d < kHd; ++d) {
                    hk[c.slot[r]][(size_t)c.pos[r] * kC + h * kHd + d] = f16_round(k[d]);
                    hv[c.slot[r]][(size_t)c.pos[r] * kC + h * kHd + d] =
                        f16_round(row[2 * kC + h * kHd + d]);
                }
            }
        }
        for (int r = 0; r < R; ++r) {
            const int s = c.slot[r], p = c.pos[r];
            for (int h = 0; h < kH; ++h) {
                std::vector<float> q(
                    &qkv[(size_t)r * 3 * kC + h * kHd], &qkv[(size_t)r * 3 * kC + (h + 1) * kHd]);
                rot(q.data(), p);
                std::vector<double> sc(p + 1);
                double m = -1e30;
                for (int j = 0; j <= p; ++j) {
                    double a = 0;
                    for (int d = 0; d < kHd; ++d)
                        a += (double)q[d] * hk[s][(size_t)j * kC + h * kHd + d];
                    sc[j] = a * scale;
                    m = std::max(m, sc[j]);
                }
                double den = 0;
                for (double& x : sc) den += (x = std::exp(x - m));
                for (int d = 0; d < kHd; ++d) {
                    double o = 0;
                    for (int j = 0; j <= p; ++j) o += sc[j] * hv[s][(size_t)j * kC + h * kHd + d];
                    const double g = got[(size_t)r * kC + h * kHd + d];
                    if (!std::isfinite(g))
                        ok = false;
                    worst = std::max(worst, std::fabs(g - o / den));
                }
            }
        }
        // Batch invariance: recompute the last row of the call alone (it rewrites identical K/V).
        {
            const int r = R - 1;
            std::vector<float> one(
                qkv.data() + (size_t)r * 3 * kC, qkv.data() + (size_t)(r + 1) * 3 * kC),
                solo;
            if (call(f, rope, {c.slot[r]}, {c.pos[r]}, one, solo) != 1 ||
                std::memcmp(solo.data(), &got[(size_t)r * kC], kC * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: call %d row %d differs alone vs batched\n", calls, r);
                ok = false;
            }
            ++bi_checks;
        }
        ++calls;
    }
    ok = ok && worst < 1e-2;
    std::printf(
        "%s: slot attention (%s) vs reference over %d calls, max |diff| %.2e; %d solo-vs-batch "
        "checks\n",
        ok ? "ok" : "FAIL", rope ? "RoPE in op" : "no RoPE", calls, worst, bi_checks);
    ggml_backend_buffer_free(f.abuf);
    ggml_free(f.actx);
    return ok ? 1 : 0;
}

}  // namespace

int
main() {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) {
        std::fprintf(stderr, "SKIP: CUDA backend unavailable\n");
        return 77;
    }
    int failed = 0;
    for (bool rope : {false, true}) {
        const int r = run(be, rope);
        if (r == 77) {
            std::fprintf(stderr, "SKIP: ggml_fused_attn_slot unsupported\n");
            ggml_backend_free(be);
            return 77;
        }
        failed += r == 0;
    }
    ggml_backend_free(be);
    return failed ? 1 : 0;
}
