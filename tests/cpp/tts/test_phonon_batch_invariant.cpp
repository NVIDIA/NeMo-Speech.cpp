// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Batch-invariant MUL_MAT (ggml_mul_mat_set_batch_invariant, patched CUDA ggml): a column's
// result must be bit-identical whatever the number of columns and their order. Runs flow-LM
// shapes with Q8_0, F16 and F32 weights at batch sizes on both sides of every kernel switch, each
// as a shuffled subset of 256 reference columns. Exits 77 (skipped) without a CUDA device.
#include <algorithm>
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

constexpr int kRef = 256;

// Computes W x for the given columns of X (host [k, kRef]); returns [m, cols.size()].
// gemm selects ggml_mul_mat_set_batch_invariant_gemm() (the form the Phonon step and prefill use
// by default) instead of ggml_mul_mat_set_batch_invariant(). 1 on success, 0 when the compute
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
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    if (gemm)
        ggml_mul_mat_set_batch_invariant_gemm(y);
    else
        ggml_mul_mat_set_batch_invariant(y);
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

}  // namespace

int
main() {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) {
        std::fprintf(stderr, "SKIP: CUDA backend unavailable\n");
        return 77;
    }
    struct Shape {
        int k, m;
    };
    const Shape shapes[] = {{512, 1536}, {2048, 512}, {512, 1}, {32, 512}};
    const int sizes[] = {1, 2, 3, 4, 5, 8, 9, 13, 16, 31, 64, 129, 255};
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int failed = 0;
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
                if (r == 77) {
                    std::fprintf(stderr, "SKIP: batch-invariant MUL_MAT unsupported\n");
                    ggml_backend_free(be);
                    return 77;
                }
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
    ggml_backend_free(be);
    return failed ? 1 : 0;
}
