// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Small ggml building blocks shared by the Phonon flow LM and Mimi graphs.
#pragma once

#include <ggml.h>

#include <cmath>
#include <vector>

#include "phonon/model.h"

namespace nemo_speech::tts::phonon::ops {

inline ggml_tensor*
linear(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, ggml_tensor* b = nullptr) {
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    return b ? ggml_add(ctx, y, b) : y;
}

inline ggml_tensor*
layer_norm(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, float eps) {
    ggml_tensor* y = ggml_norm(ctx, x, eps);
    if (w)
        y = ggml_mul(ctx, y, w);
    if (b)
        y = ggml_add(ctx, y, b);
    return y;
}

// x * (1 + scale) + shift
inline ggml_tensor*
modulate(ggml_context* ctx, ggml_tensor* x, ggml_tensor* shift, ggml_tensor* scale) {
    return ggml_add(ctx, ggml_mul(ctx, x, ggml_scale_bias(ctx, scale, 1.0f, 1.0f)), shift);
}

inline ggml_tensor*
rope(ggml_context* ctx, ggml_tensor* x, ggml_tensor* pos, int head_dim, float base) {
    // Interleaved (GPT-J) pairs: the reference's rope_i.
    return ggml_rope_ext(
        ctx, x, pos, nullptr, head_dim, GGML_ROPE_TYPE_NORMAL, 0, base, 1.0f, 0.0f, 1.0f, 0.0f,
        0.0f);
}

// Causal conv (stride 1, dilation 1) over channel-major frames x [Cin, T] with a K-1 frame history
// `prev` [Cin, K-1] (null for K == 1): sum over taps of W_k @ x[t + k]. Returns y [Cout, T]; when
// `prev` is given, also returns in `new_prev` the last K-1 input frames to write back.
inline ggml_tensor*
causal_conv(
    ggml_context* ctx, const ConvW& c, ggml_tensor* x, ggml_tensor* prev, ggml_tensor** new_prev) {
    const int64_t T = x->ne[1];
    ggml_tensor* xp = x;
    if (c.k > 1) {
        xp = ggml_concat(ctx, prev, x, 1);  // [Cin, T + K - 1]
        *new_prev = ggml_view_2d(ctx, xp, c.cin, c.k - 1, xp->nb[1], (size_t)T * xp->nb[1]);
    }
    ggml_tensor* y = nullptr;
    for (int k = 0; k < c.k; ++k) {
        ggml_tensor* wk = ggml_view_2d(ctx, c.w, c.cin, c.cout, c.w->nb[1], (size_t)k * c.w->nb[2]);
        ggml_tensor* xk = ggml_view_2d(ctx, xp, c.cin, T, xp->nb[1], (size_t)k * xp->nb[1]);
        ggml_tensor* yk = ggml_mul_mat(ctx, wk, xk);
        y = y ? ggml_add(ctx, y, yk) : yk;
    }
    return ggml_add(ctx, y, c.b);
}

// causal_conv for a single output channel: frames are the GEMM rows (x_k^T w_k), so the work
// splits over time instead of over one output row. Returns y [T] (as [T, 1]).
inline ggml_tensor*
causal_conv_mono(
    ggml_context* ctx, const ConvW& c, ggml_tensor* x, ggml_tensor* prev, ggml_tensor** new_prev) {
    const int64_t T = x->ne[1];
    ggml_tensor* xp = ggml_concat(ctx, prev, x, 1);  // [Cin, T + K - 1]
    *new_prev = ggml_view_2d(ctx, xp, c.cin, c.k - 1, xp->nb[1], (size_t)T * xp->nb[1]);
    ggml_tensor* w = c.w->type == GGML_TYPE_F32 ? c.w : ggml_cast(ctx, c.w, GGML_TYPE_F32);
    ggml_tensor* y = nullptr;
    for (int k = 0; k < c.k; ++k) {
        ggml_tensor* wk = ggml_view_2d(ctx, w, c.cin, 1, w->nb[1], (size_t)k * w->nb[2]);
        ggml_tensor* xk = ggml_view_2d(ctx, xp, c.cin, T, xp->nb[1], (size_t)k * xp->nb[1]);
        ggml_tensor* yk = ggml_mul_mat(ctx, xk, wk);  // [T, 1]
        y = y ? ggml_add(ctx, y, yk) : yk;
    }
    return ggml_add(ctx, y, c.b);
}

// Transposed conv with kernel 2*stride over channel-major frames x [Cin, T]: one GEMM gives every
// tap's contribution z [2*s*Cout, T]; output block j (s frames of Cout channels) is the first
// half of z[:, j] plus the second half of z[:, j-1], with z[:, -1] carried in `partial`
// [s*Cout] (bias-free). Returns y [Cout, s*T] and the new partial view to write back.
inline ggml_tensor*
conv_transpose(
    ggml_context* ctx, ggml_tensor* z, ggml_tensor* b, int stride, int cout, ggml_tensor* partial,
    ggml_tensor** new_partial) {
    const int64_t T = z->ne[1];
    const int64_t half = (int64_t)stride * cout;
    ggml_tensor* first = ggml_view_2d(ctx, z, half, T, z->nb[1], 0);
    ggml_tensor* carry = ggml_reshape_2d(ctx, partial, half, 1);
    ggml_tensor* shifted = carry;
    if (T > 1) {
        ggml_tensor* head =
            ggml_view_2d(ctx, z, half, T - 1, z->nb[1], (size_t)half * ggml_element_size(z));
        shifted = ggml_concat(ctx, carry, head, 1);
    }
    ggml_tensor* y = ggml_add(ctx, first, shifted);  // [s*Cout, T], contiguous
    *new_partial = ggml_view_1d(
        ctx, z, half, (size_t)(T - 1) * z->nb[1] + (size_t)half * ggml_element_size(z));
    y = ggml_reshape_2d(ctx, y, cout, (int64_t)stride * T);
    return b ? ggml_add(ctx, y, b) : y;
}

inline uint16_t
f16(float v) {
    return ggml_fp32_to_fp16(v);
}

}  // namespace nemo_speech::tts::phonon::ops
