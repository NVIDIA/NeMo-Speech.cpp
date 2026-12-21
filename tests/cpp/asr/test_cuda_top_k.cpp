// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GPU test of the small-k top-k kernel of the patched CUDA ggml (k of 8, 16 or 32 over long F32
// rows): the columns of each row's k largest values, largest first, lower column first on a tie.
// Rows with fewer than k values above -inf must still give k different columns.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

namespace {

std::vector<int32_t>
top_k_ref(const float* row, int ncols, int k) {
    std::vector<int32_t> cols(static_cast<size_t>(ncols));
    std::iota(cols.begin(), cols.end(), 0);
    // -inf and NaN rank last, by column
    const auto key = [row](int32_t c) {
        return row[c] > -std::numeric_limits<float>::infinity()
                   ? row[c]
                   : -std::numeric_limits<float>::infinity();
    };
    std::stable_sort(
        cols.begin(), cols.end(), [&](int32_t a, int32_t b) { return key(a) > key(b); });
    cols.resize(static_cast<size_t>(k));
    return cols;
}

bool
test_top_k(ggml_backend_t backend, int k) {
    constexpr int ncols = 4096;
    constexpr int nrows = 4;
    const float ninf = -std::numeric_limits<float>::infinity();

    std::vector<float> logits(static_cast<size_t>(ncols) * nrows);
    uint32_t state = 12345u + static_cast<uint32_t>(k);
    for (float& v : logits) {
        state = state * 1664525u + 1013904223u;
        v = static_cast<float>(state >> 8) / static_cast<float>(1u << 24) * 20.0f - 10.0f;
    }
    // row 1: ties; row 2: five values above -inf and one NaN; row 3: nothing above -inf
    for (int c = 0; c < ncols; ++c) {
        logits[static_cast<size_t>(ncols) + c] = static_cast<float>(c % 7);
        logits[static_cast<size_t>(2 * ncols) + c] = ninf;
        logits[static_cast<size_t>(3 * ncols) + c] = ninf;
    }
    const int kept[5] = {4000, 17, 2049, 300, 1023};
    for (int i = 0; i < 5; ++i) {
        logits[static_cast<size_t>(2 * ncols) + kept[i]] = static_cast<float>(i);
    }
    logits[static_cast<size_t>(2 * ncols) + 9] = std::numeric_limits<float>::quiet_NaN();

    ggml_init_params params{ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(params);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
    ggml_tensor* top = ggml_top_k(ctx, x, k);
    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, top);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    bool ok = ggml_gallocr_alloc_graph(alloc, graph);
    if (ok) {
        ggml_backend_tensor_set(x, logits.data(), 0, ggml_nbytes(x));
        ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    }
    std::vector<int32_t> got(static_cast<size_t>(k) * nrows);
    if (ok) {
        ok = top->type == GGML_TYPE_I32 && ggml_nbytes(top) == got.size() * sizeof(int32_t);
    }
    if (ok) {
        ggml_backend_tensor_get(top, got.data(), 0, ggml_nbytes(top));
        for (int r = 0; r < nrows && ok; ++r) {
            const std::vector<int32_t> ref =
                top_k_ref(logits.data() + static_cast<size_t>(r) * ncols, ncols, k);
            for (int i = 0; i < k; ++i) {
                if (got[static_cast<size_t>(r) * k + i] != ref[static_cast<size_t>(i)]) {
                    std::fprintf(
                        stderr, "FAIL [top_k k=%d]: row %d rank %d is column %d, expected %d\n", k,
                        r, i, got[static_cast<size_t>(r) * k + i], ref[static_cast<size_t>(i)]);
                    ok = false;
                    break;
                }
            }
        }
    } else {
        std::fprintf(stderr, "FAIL [top_k k=%d]: the graph did not run\n", k);
    }
    if (ok) {
        std::printf("OK [top_k k=%d]\n", k);
    }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return ok;
}

}  // namespace

int
main() {
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!backend) {
        std::fprintf(stderr, "no GPU backend available; skipping\n");
        return 77;
    }
    bool ok = true;
    for (int k : {8, 16, 32}) {
        ok = test_top_k(backend, k) && ok;
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
