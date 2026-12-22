// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Phonon's patched CUDA ggml ops against host references:
//   * kernels::fused_attn_window: windowed causal attention over per-stream F16 K/V rings, across
//   calls
//     of different lengths, ring wrap-around, streams on non-contiguous arena slots, a stream
//     reset, and q/k/v given as strided views of a fused QKV buffer; with q/k rotated by the
//     caller (rope_base 0) and by the op.
//   * kernels::fused_attn_slot: causal attention over per-sequence F16 K/V slot caches, with decode
//     calls (one row per stream, shuffled slots) and prefill calls (consecutive positions of
//     several sequences in one call), with and without RoPE; a row computed alone must be
//     bit-identical to the same row in a batch.
//   * kernels::matmul_bi, the batch-invariant product, plain and with the fused LayerNorm/adaLN
//     prologues and bias/activation/gate/residual epilogues of the Phonon step (GEMV and
//     tensor-core GEMM forms): a column's result must be bit-identical whatever the number of
//     columns and their order, for flow-LM shapes with Q8_0, F16 and F32 weights at batch sizes on
//     both sides of every kernel switch.
// An op the device cannot run is skipped; exits 77 (skipped) without a CUDA device or when no op
// can run.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "custom_ops.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

namespace kernels = nemo_speech::kernels;

namespace {

float
f16_round(float x) {
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
}

namespace window {

constexpr int kHd = 64, kH = 8, kC = kHd * kH, kCtx = 250, kRing = 320, kSlots = 4, kB = 3;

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
        ggml_tensor* out = kernels::fused_attn_window(
            ctx, view(0), view(1), view(2), arena, sl, dn, kCtx, scale, rope_base);
        if (!checked_support) {
            if (!ggml_backend_supports_op(backend, out)) {
                std::fprintf(stderr, "SKIP: fused_attn_window unsupported on this device\n");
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

}  // namespace window

namespace slot {

constexpr int kHd = 64, kH = 8, kC = kHd * kH, kCap = 1024, kSlots = 6;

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
    ggml_tensor* o = kernels::fused_attn_slot(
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

}  // namespace slot

namespace batch_invariant {

constexpr int kRef = 256;

// Computes W x for the given columns of X (host [k, kRef]); returns [m, cols.size()].
// gemm selects the tensor-core GEMM form of kernels::matmul_bi (the form the Phonon step and
// prefill use) instead of the GEMV form. 1 on success, 0 when the compute
// fails (out is then left empty), 77 when the backend cannot run the node.
int
product(
    ggml_backend_t be, ggml_type wt, bool gemm, int k, int m, const std::vector<uint8_t>& w_bytes,
    const std::vector<float>& X, const std::vector<int>& cols, std::vector<float>& out) {
    const int n = (int)cols.size();
    ggml_init_params ip = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(ctx, wt, k, m);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    kernels::MatMulBiFusion f;
    f.gemm = gemm;
    ggml_tensor* y = kernels::matmul_bi(ctx, w, x, f);
    if (!ggml_backend_supports_op(be, y)) {
        ggml_free(ctx);
        return 77;
    }
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());
    std::vector<float> xs((size_t)k * n);
    for (int i = 0; i < n; ++i)
        std::memcpy(&xs[(size_t)i * k], &X[(size_t)cols[i] * k], (size_t)k * sizeof(float));
    ggml_backend_tensor_set(x, xs.data(), 0, xs.size() * sizeof(float));
    const bool ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    out.clear();
    if (ok) {
        out.resize((size_t)m * n);
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? 1 : 0;
}

// 1: pass, 0: fail, 77: unsupported.
int
run(ggml_backend_t be) {
    struct Shape {
        int k, m;
    };
    const Shape shapes[] = {{512, 1536}, {2048, 512}, {512, 1}, {32, 512}};
    const int sizes[] = {1, 2, 3, 4, 5, 8, 9, 13, 16, 31, 64, 129, 255};
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int failed = 0, ran = 0;
    for (bool gemm : {false, true}) {
        for (ggml_type wt : {GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_F32}) {
            for (const Shape& s : shapes) {
                std::vector<float> wf((size_t)s.k * s.m);
                for (float& v : wf) v = 0.05f * nd(rng);
                std::vector<uint8_t> wb(ggml_row_size(wt, s.k) * s.m);
                ggml_quantize_chunk(wt, wf.data(), wb.data(), 0, s.m, s.k, nullptr);
                std::vector<float> X((size_t)s.k * kRef);
                for (float& v : X) v = nd(rng);
                std::vector<int> all(kRef);
                std::iota(all.begin(), all.end(), 0);
                std::vector<float> ref;
                const int r = product(be, wt, gemm, s.k, s.m, wb, X, all, ref);
                if (r == 77)  // this form or shape is unsupported here: check the others
                    continue;
                ++ran;
                if (r != 1) {
                    std::printf(
                        "FAIL: %s %s [%d x %d], reference compute failed\n", gemm ? "gemm" : "gemv",
                        ggml_type_name(wt), s.m, s.k);
                    ++failed;
                    continue;
                }
                int bad = 0;
                for (int n : sizes) {
                    std::vector<int> cols = all;
                    std::shuffle(cols.begin(), cols.end(), rng);
                    cols.resize(n);
                    std::vector<float> got;
                    if (product(be, wt, gemm, s.k, s.m, wb, X, cols, got) != 1) {
                        ++bad;
                        continue;
                    }
                    for (int i = 0; i < n; ++i) {
                        if (std::memcmp(
                                &got[(size_t)i * s.m], &ref[(size_t)cols[i] * s.m],
                                (size_t)s.m * sizeof(float)) != 0) {
                            ++bad;
                            break;
                        }
                    }
                }
                std::printf(
                    "%s: %s %s [%d x %d], %zu batch sizes vs %d columns\n", bad ? "FAIL" : "ok",
                    gemm ? "gemm" : "gemv", ggml_type_name(wt), s.m, s.k,
                    sizeof(sizes) / sizeof(sizes[0]), kRef);
                failed += bad != 0;
            }
        }
    }
    // 77 only when no case ran: an unsupported case must not hide the failures of the others
    return failed ? 0 : ran ? 1 : 77;
}

// The fused prologues and epilogues the Phonon step uses, against a host reference (double
// precision, the weights as the device sees them), and a column alone vs batched (bit for bit).
struct FusedCase {
    const char* name;
    bool ln, ln_wb, mod, bias, gate, res;
    int act;
};

// Runs the fused product for the given columns of X (host [k, kRef]) and of the per-column
// operands; out [m, n]. 1 ok, 0 failure, 77 unsupported.
int
fused_product(
    ggml_backend_t be, ggml_type wt, bool gemm, const FusedCase& c, int k, int m,
    const std::vector<uint8_t>& wb, const std::vector<float>& X, const std::vector<float>& lnw,
    const std::vector<float>& lnb, const std::vector<float>& sc, const std::vector<float>& sh,
    const std::vector<float>& bias, const std::vector<float>& gate, const std::vector<float>& res,
    const std::vector<int>& cols, std::vector<float>& out) {
    const int n = (int)cols.size();
    ggml_init_params ip = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(ctx, wt, k, m);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    kernels::MatMulBiFusion f;
    f.gemm = gemm;
    f.layer_norm = c.ln;
    f.eps = 1e-5f;
    f.act = c.act;
    if (c.ln_wb) {
        f.ln_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        f.ln_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
    }
    if (c.mod) {
        f.mod_scale = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        f.mod_shift = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    }
    if (c.bias)
        f.bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
    if (c.gate)
        f.gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n);
    if (c.res)
        f.res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, n);
    ggml_tensor* y = kernels::matmul_bi(ctx, w, x, f);
    if (!ggml_backend_supports_op(be, y)) {
        ggml_free(ctx);
        return 77;
    }
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(w, wb.data(), 0, wb.size());
    auto cols_of = [&](ggml_tensor* t, const std::vector<float>& all, int rows) {
        std::vector<float> v((size_t)rows * n);
        for (int i = 0; i < n; ++i)
            std::memcpy(&v[(size_t)i * rows], &all[(size_t)cols[i] * rows], rows * sizeof(float));
        ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
    };
    cols_of(x, X, k);
    if (f.ln_w) {
        ggml_backend_tensor_set(f.ln_w, lnw.data(), 0, k * sizeof(float));
        ggml_backend_tensor_set(f.ln_b, lnb.data(), 0, k * sizeof(float));
    }
    if (f.mod_scale) {
        cols_of(f.mod_scale, sc, k);
        cols_of(f.mod_shift, sh, k);
    }
    if (f.bias)
        ggml_backend_tensor_set(f.bias, bias.data(), 0, m * sizeof(float));
    if (f.gate)
        cols_of(f.gate, gate, m);
    if (f.res)
        cols_of(f.res, res, m);
    const bool ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
    out.clear();
    if (ok) {
        out.resize((size_t)m * n);
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? 1 : 0;
}

// 1: pass, 0: fail, 77: unsupported.
int
run_fused(ggml_backend_t be) {
    const FusedCase cases[] = {
        // name                          ln     ln_wb  mod    bias   gate   res    act
        {"LayerNorm", true, true, false, false, false, false, -1},
        {"LayerNorm + GELU", true, true, false, false, false, false, GGML_UNARY_OP_GELU_ERF},
        {"residual", false, false, false, false, false, true, -1},
        {"bias", false, false, false, true, false, false, -1},
        {"bias + SiLU", false, false, false, true, false, false, GGML_UNARY_OP_SILU},
        {"LayerNorm + adaLN + bias + SiLU", true, true, true, true, false, false,
         GGML_UNARY_OP_SILU},
        {"bias + gate + residual", false, false, false, true, true, true, -1},
        {"norm + adaLN + bias + residual", true, false, true, true, false, true, -1},
    };
    const int k = 512, m = 192, kN = 64;
    const int sizes[] = {1, 3, 8, 13, 64};
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> wf((size_t)k * m), X((size_t)k * kN), lnw(k), lnb(k), sc((size_t)k * kN),
        sh((size_t)k * kN), bias(m), gate((size_t)m * kN), res((size_t)m * kN);
    for (float& v : wf) v = 0.05f * nd(rng);
    for (float& v : X) v = 2.0f * nd(rng) + 0.5f;
    for (float& v : lnw) v = 1.0f + 0.1f * nd(rng);
    for (auto* vec : {&lnb, &sh, &bias, &gate, &res})
        for (float& v : *vec) v = 0.5f * nd(rng);
    for (float& v : sc) v = 1.0f + 0.2f * nd(rng);
    std::vector<int> all(kN);
    std::iota(all.begin(), all.end(), 0);
    int failed = 0, ran = 0;
    for (ggml_type wt : {GGML_TYPE_Q8_0, GGML_TYPE_F32}) {
        std::vector<uint8_t> wb(ggml_row_size(wt, k) * m);
        ggml_quantize_chunk(wt, wf.data(), wb.data(), 0, m, k, nullptr);
        std::vector<float> wd((size_t)k * m);  // the weights as the device sees them
        if (wt == GGML_TYPE_Q8_0)
            ggml_get_type_traits(wt)->to_float(wb.data(), wd.data(), (int64_t)k * m);
        else
            wd = wf;
        for (bool gemm : {false, true}) {
            for (const FusedCase& c : cases) {
                std::vector<float> got;
                const int r = fused_product(
                    be, wt, gemm, c, k, m, wb, X, lnw, lnb, sc, sh, bias, gate, res, all, got);
                if (r == 77)
                    continue;
                ++ran;
                double worst = 0.0;
                bool ok = r == 1;
                for (int col = 0; ok && col < kN; ++col) {
                    std::vector<double> xv(k);
                    double mean = 0.0, var = 0.0;
                    for (int i = 0; i < k; ++i) mean += X[(size_t)col * k + i];
                    mean /= k;
                    for (int i = 0; i < k; ++i) {
                        const double d = X[(size_t)col * k + i] - mean;
                        var += d * d;
                    }
                    var /= k;
                    for (int i = 0; i < k; ++i) {
                        double v = X[(size_t)col * k + i];
                        if (c.ln) {
                            v = (v - mean) / std::sqrt(var + 1e-5);
                            if (c.ln_wb)
                                v = v * lnw[i] + lnb[i];
                            if (c.mod)
                                v = v * sc[(size_t)col * k + i] + sh[(size_t)col * k + i];
                        }
                        xv[i] = v;
                    }
                    for (int row = 0; row < m; ++row) {
                        double v = 0.0;
                        for (int i = 0; i < k; ++i) v += (double)wd[(size_t)row * k + i] * xv[i];
                        if (c.bias)
                            v += bias[row];
                        if (c.act == GGML_UNARY_OP_GELU_ERF)
                            v = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
                        else if (c.act == GGML_UNARY_OP_SILU)
                            v = v / (1.0 + std::exp(-v));
                        if (c.gate)
                            v *= gate[(size_t)col * m + row];
                        if (c.res)
                            v += res[(size_t)col * m + row];
                        worst = std::max(worst, std::fabs(v - got[(size_t)col * m + row]));
                    }
                }
                // the GEMM form rounds the (normalized) activations to F16
                ok = ok && worst < (gemm ? 3e-2 : 1e-3);
                int bad = 0;
                for (int n : sizes) {
                    std::vector<int> cols = all;
                    std::shuffle(cols.begin(), cols.end(), rng);
                    cols.resize(n);
                    std::vector<float> sub;
                    if (fused_product(
                            be, wt, gemm, c, k, m, wb, X, lnw, lnb, sc, sh, bias, gate, res, cols,
                            sub) != 1) {
                        ++bad;
                        continue;
                    }
                    for (int i = 0; i < n; ++i)
                        if (std::memcmp(
                                &sub[(size_t)i * m], &got[(size_t)cols[i] * m],
                                (size_t)m * sizeof(float)) != 0) {
                            ++bad;
                            break;
                        }
                }
                ok = ok && bad == 0;
                std::printf(
                    "%s: fused %s, %s %s, max |diff| vs reference %.2e, %zu batch sizes bit for "
                    "bit\n",
                    ok ? "ok" : "FAIL", c.name, gemm ? "gemm" : "gemv", ggml_type_name(wt), worst,
                    sizeof(sizes) / sizeof(sizes[0]));
                failed += !ok;
            }
        }
    }
    return failed ? 0 : ran ? 1 : 77;
}

}  // namespace batch_invariant

}  // namespace

int
main() {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) {
        std::fprintf(stderr, "SKIP: CUDA backend unavailable\n");
        return 77;
    }
    int failed = 0, ran = 0;
    auto record = [&](const char* op, int r) {
        if (r == 77) {
            std::fprintf(stderr, "SKIP: %s unsupported on this device\n", op);
            return false;
        }
        ++ran;
        failed += r == 0;
        return true;
    };
    for (float base : {0.0f, 10000.0f})
        if (!record("fused_attn_window", window::run(be, base)))
            break;
    for (bool rope : {false, true})
        if (!record("fused_attn_slot", slot::run(be, rope)))
            break;
    record("matmul_bi", batch_invariant::run(be));
    record("matmul_bi (fused)", batch_invariant::run_fused(be));
    ggml_backend_free(be);
    if (!ran)
        return 77;
    return failed ? 1 : 0;
}
