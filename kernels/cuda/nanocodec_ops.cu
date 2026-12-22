// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstring>

#include "cuda_common.cuh"
#include "custom_ops.h"

namespace nemo_speech::kernels {

namespace {

constexpr int kConvTranspose1dBlockSize = 256;

// NanoCodec upsampling convolutions are grouped (2 input channels per output
// channel) but converted as dense, mostly-zero weights. This kernel reads only
// the two non-zero input channels of each output channel.
__global__ void
conv_transpose_1d_grouped2_kernel(
    const int s0, const int output_size, const int src0_ne0, const int src0_ne1, const int src1_ne0,
    const int src1_ne1, const int dst_ne0, const int dst_ne1, const float* src0, const float* src1,
    float* dst) {
    const int global_index = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_index >= output_size) {
        return;
    }

    const int out_t = global_index % dst_ne0;
    const int out_c = (global_index / dst_ne0) % dst_ne1;
    const int out_b = global_index / (dst_ne0 * dst_ne1);

    const int in_end = min(src1_ne0 - 1, out_t / s0);
    const int in_start = max(0, (out_t - src0_ne0 + s0) / s0);

    const int c0 = out_c * 2;
    const int c1 = c0 + 1;
    const int input_offset0 = src1_ne0 * (c0 + src1_ne1 * out_b);
    const int input_offset1 = src1_ne0 * (c1 + src1_ne1 * out_b);
    const int kernel_offset0 = src0_ne0 * (out_c + src0_ne1 * c0);
    const int kernel_offset1 = src0_ne0 * (out_c + src0_ne1 * c1);

    float accumulator = 0.0f;
    for (int i = in_start; i <= in_end; ++i) {
        const int weight_idx = out_t - i * s0;
        accumulator += src0[kernel_offset0 + weight_idx] * src1[input_offset0 + i];
        accumulator += src0[kernel_offset1 + weight_idx] * src1[input_offset1 + i];
    }
    dst[global_index] = accumulator;
}

bool
conv_transpose_1d_use_nanocodec_grouped2(
    const ggml_tensor* src0, const ggml_tensor* src1, const ggml_tensor* dst, const int s0) {
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const bool shape_matches = src0->ne[0] == 2 * s0 && src0->ne[2] == 2 * src0->ne[1] &&
                               src1->ne[1] == src0->ne[2] && dst->ne[1] == src0->ne[1] &&
                               src1->ne[2] == dst->ne[2] && src1->ne[3] == dst->ne[3];

    const char* name = src0->name;
    const bool is_nanocodec_up_weight = name != nullptr && std::strncmp(name, "dec.up.", 7) == 0 &&
                                        std::strstr(name + 7, ".w") != nullptr;

    return shape_matches && is_nanocodec_up_weight;
}

void
launch_conv_transpose_1d_grouped2(
    cudaStream_t stream, const ggml_tensor* src0, const ggml_tensor* src1, ggml_tensor* dst,
    const int s0) {
    const int64_t output_size = ggml_nelements(dst);
    const int num_blocks =
        static_cast<int>((output_size + kConvTranspose1dBlockSize - 1) / kConvTranspose1dBlockSize);
    conv_transpose_1d_grouped2_kernel<<<num_blocks, kConvTranspose1dBlockSize, 0, stream>>>(
        s0, static_cast<int>(output_size), static_cast<int>(src0->ne[0]),
        static_cast<int>(src0->ne[1]), static_cast<int>(src1->ne[0]), static_cast<int>(src1->ne[1]),
        static_cast<int>(dst->ne[0]), static_cast<int>(dst->ne[1]),
        static_cast<const float*>(src0->data), static_cast<const float*>(src1->data),
        static_cast<float*>(dst->data));
}

template <typename T>
__global__ void
half_snake_kernel(
    const T* __restrict__ x_snake, const T* __restrict__ x_lrelu, const float* __restrict__ a,
    const float* __restrict__ inv_b, T* __restrict__ dst, const int total, const int T_len,
    const int snake_channels, const int lrelu_channels, const int channels,
    const float negative_slope, const long plane_snake, const long plane_lrelu) {
    // plane_*: elements between batch planes of each input view (rows are contiguous)
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int t = idx % T_len;
    const int c = (idx / T_len) % channels;
    const int plane = idx / (T_len * channels);

    if (c < snake_channels) {
        const long src_idx = plane * plane_snake + static_cast<long>(c) * T_len + t;
        const float xi = cuda_cast<float>(x_snake[src_idx]);
        const float s = sinf(a[c] * xi);
        dst[idx] = cuda_cast<T>(xi + s * s * inv_b[c]);
    } else {
        const int lc = c - snake_channels;
        const long src_idx = plane * plane_lrelu + static_cast<long>(lc) * T_len + t;
        const float xi = cuda_cast<float>(x_lrelu[src_idx]);
        dst[idx] = cuda_cast<T>(fmaxf(xi, 0.0f) + fminf(xi, 0.0f) * negative_slope);
    }
}

void
launch_half_snake(
    cudaStream_t stream, const ggml_tensor* x_snake, const ggml_tensor* x_lrelu,
    const ggml_tensor* a, const ggml_tensor* inv_b, const ggml_tensor* lrelu, ggml_tensor* dst) {
    float negative_slope = 0.0f;
    std::memcpy(&negative_slope, lrelu->op_params, sizeof(float));

    const int T = static_cast<int>(dst->ne[0]);
    const int snake_channels = static_cast<int>(x_snake->ne[1]);
    const int lrelu_channels = static_cast<int>(x_lrelu->ne[1]);
    const int channels = static_cast<int>(dst->ne[1]);
    const int total = static_cast<int>(ggml_nelements(dst));
    const long plane_snake = static_cast<long>(x_snake->nb[2] / ggml_element_size(x_snake));
    const long plane_lrelu = static_cast<long>(x_lrelu->nb[2] / ggml_element_size(x_lrelu));

    const int block_size = 256;
    const int grid_size = (total + block_size - 1) / block_size;

    const float* a_d = static_cast<const float*>(a->data);
    const float* inv_b_d = static_cast<const float*>(inv_b->data);

    switch (dst->type) {
        case GGML_TYPE_F32:
            half_snake_kernel<<<grid_size, block_size, 0, stream>>>(
                static_cast<const float*>(x_snake->data), static_cast<const float*>(x_lrelu->data),
                a_d, inv_b_d, static_cast<float*>(dst->data), total, T, snake_channels,
                lrelu_channels, channels, negative_slope, plane_snake, plane_lrelu);
            break;
        case GGML_TYPE_F16:
            half_snake_kernel<<<grid_size, block_size, 0, stream>>>(
                static_cast<const half*>(x_snake->data), static_cast<const half*>(x_lrelu->data),
                a_d, inv_b_d, static_cast<half*>(dst->data), total, T, snake_channels,
                lrelu_channels, channels, negative_slope, plane_snake, plane_lrelu);
            break;
        case GGML_TYPE_BF16:
            half_snake_kernel<<<grid_size, block_size, 0, stream>>>(
                static_cast<const nv_bfloat16*>(x_snake->data),
                static_cast<const nv_bfloat16*>(x_lrelu->data), a_d, inv_b_d,
                static_cast<nv_bfloat16*>(dst->data), total, T, snake_channels, lrelu_channels,
                channels, negative_slope, plane_snake, plane_lrelu);
            break;
        default:
            GGML_ABORT("half_snake: unsupported type");
    }
}

bool
node_can_be_elided(
    const ggml_cuda_custom_op_ctx* ctx, const ggml_cgraph* cgraph, int node_idx,
    int32_t expected_uses) {
    const ggml_tensor* node = ggml_graph_node(const_cast<ggml_cgraph*>(cgraph), node_idx);
    return (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
           (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
           ctx->node_use_count(cgraph, node_idx) == expected_uses;
}

}  // namespace

int
try_fuse_conv_transpose_1d_grouped2(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int node_idx) {
    ggml_tensor* dst = ggml_graph_node(cgraph, node_idx);
    if (dst->op != GGML_OP_CONV_TRANSPOSE_1D) {
        return 0;
    }

    const ggml_tensor* src0 = dst->src[0];
    const ggml_tensor* src1 = dst->src[1];
    const int32_t* opts = reinterpret_cast<const int32_t*>(dst->op_params);
    const int s0 = opts[0];
    const int p0 = opts[1];
    const int d0 = opts[2];

    if (p0 != 0 || d0 != 1 || !conv_transpose_1d_use_nanocodec_grouped2(src0, src1, dst, s0)) {
        return 0;
    }

    launch_conv_transpose_1d_grouped2(
        static_cast<cudaStream_t>(ctx->stream), src0, src1, dst, s0);
    return 1;
}

int
try_fuse_half_snake(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int i) {
    if (i <= 0 || i + 7 >= ggml_graph_n_nodes(cgraph)) {
        return 0;
    }

    ggml_tensor* mul0 = ggml_graph_node(cgraph, i + 0);
    ggml_tensor* sin_t = ggml_graph_node(cgraph, i + 1);
    ggml_tensor* sqr = ggml_graph_node(cgraph, i + 2);
    ggml_tensor* mul1 = ggml_graph_node(cgraph, i + 3);
    ggml_tensor* add = ggml_graph_node(cgraph, i + 4);
    ggml_tensor* view_l = ggml_graph_node(cgraph, i + 5);
    ggml_tensor* lrelu = ggml_graph_node(cgraph, i + 6);
    ggml_tensor* concat = ggml_graph_node(cgraph, i + 7);

    if (mul0->op != GGML_OP_MUL || sin_t->op != GGML_OP_SIN || sqr->op != GGML_OP_SQR ||
        mul1->op != GGML_OP_MUL || add->op != GGML_OP_ADD || view_l->op != GGML_OP_VIEW ||
        lrelu->op != GGML_OP_LEAKY_RELU || concat->op != GGML_OP_CONCAT) {
        return 0;
    }

    if (!node_can_be_elided(ctx, cgraph, i + 0, 1) || !node_can_be_elided(ctx, cgraph, i + 1, 1) ||
        !node_can_be_elided(ctx, cgraph, i + 2, 1) || !node_can_be_elided(ctx, cgraph, i + 3, 1) ||
        !node_can_be_elided(ctx, cgraph, i + 4, 1) || !node_can_be_elided(ctx, cgraph, i + 5, 1) ||
        !node_can_be_elided(ctx, cgraph, i + 6, 1)) {
        return 0;
    }

    const ggml_tensor* x_snake =
        ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor* alpha = (x_snake == mul0->src[0]) ? mul0->src[1] : mul0->src[0];
    if (x_snake->op != GGML_OP_VIEW || x_snake != ggml_graph_node(cgraph, i - 1)) {
        return 0;
    }
    if (!node_can_be_elided(ctx, cgraph, i - 1, 2)) {
        return 0;
    }

    const ggml_tensor* inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];
    const ggml_tensor* x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];
    if (sin_t->src[0] != mul0 || sqr->src[0] != sin_t ||
        (mul1->src[0] != sqr && mul1->src[1] != sqr) || x_in_add != x_snake ||
        lrelu->src[0] != view_l || concat->src[0] != add || concat->src[1] != lrelu) {
        return 0;
    }

    const int32_t concat_dim = reinterpret_cast<const int32_t*>(concat->op_params)[0];
    const bool type_ok = (x_snake->type == GGML_TYPE_F32 || x_snake->type == GGML_TYPE_F16 ||
                          x_snake->type == GGML_TYPE_BF16) &&
                         x_snake->type == view_l->type && x_snake->type == concat->type;
    const bool shape_ok =
        x_snake->view_src == view_l->view_src && concat_dim == 1 &&
        x_snake->ne[0] == view_l->ne[0] && x_snake->ne[2] == view_l->ne[2] &&
        x_snake->ne[3] == view_l->ne[3] && concat->ne[0] == x_snake->ne[0] &&
        concat->ne[1] == x_snake->ne[1] + view_l->ne[1] && concat->ne[2] == x_snake->ne[2] &&
        concat->ne[3] == x_snake->ne[3] && alpha->type == GGML_TYPE_F32 &&
        inv_b->type == GGML_TYPE_F32 && ggml_is_contiguous(alpha) && ggml_is_contiguous(inv_b) &&
        ggml_nelements(alpha) == x_snake->ne[1] && ggml_nelements(inv_b) == x_snake->ne[1] &&
        // the two views may be planes of a batch: contiguous rows, one plane stride
        x_snake->nb[0] == ggml_element_size(x_snake) &&
        x_snake->nb[1] == x_snake->ne[0] * ggml_element_size(x_snake) &&
        view_l->nb[0] == ggml_element_size(view_l) &&
        view_l->nb[1] == view_l->ne[0] * ggml_element_size(view_l) &&
        x_snake->nb[2] == view_l->nb[2] && x_snake->ne[3] == 1 && ggml_is_contiguous(concat);

    if (!type_ok || !shape_ok) {
        return 0;
    }

    // Aliasing guard: the graph allocator planned buffers for the unfused sequence.
    // Fuse only when output is disjoint from both inputs or aliases them exactly.
    const char* dst_beg = static_cast<const char*>(concat->data);
    const char* dst_end = dst_beg + ggml_nbytes(concat);
    const char* snk_beg = static_cast<const char*>(x_snake->data);
    const char* snk_end = snk_beg + ggml_nbytes(x_snake);
    const char* lrl_beg = static_cast<const char*>(view_l->data);
    const char* lrl_end = lrl_beg + ggml_nbytes(view_l);

    bool disjoint =
        (snk_end <= dst_beg || dst_end <= snk_beg) && (lrl_end <= dst_beg || dst_end <= lrl_beg);
    bool exact_inplace = dst_beg == snk_beg && lrl_beg == snk_end && dst_end == lrl_end;
    if (x_snake->ne[2] > 1) {
        // a batch: the two views interleave plane by plane inside their parent, so compare the
        // output with the parent: disjoint from all of it, or the parent itself in place (same
        // layout, the views at their channel offsets, so each thread again reads and writes one
        // address)
        const ggml_tensor* parent = x_snake->view_src;
        const char* par_beg = static_cast<const char*>(parent->data);
        const char* par_end = par_beg + ggml_nbytes(parent);
        disjoint = dst_end <= par_beg || par_end <= dst_beg;
        exact_inplace = dst_beg == par_beg && snk_beg == par_beg &&
                        lrl_beg == par_beg + x_snake->ne[1] * parent->nb[1] &&
                        ggml_are_same_shape(concat, parent) && ggml_is_contiguous(parent) &&
                        concat->nb[1] == parent->nb[1] && concat->nb[2] == parent->nb[2];
    }

    if (!disjoint && !exact_inplace) {
        return 0;
    }

    launch_half_snake(
        static_cast<cudaStream_t>(ctx->stream), x_snake, view_l, alpha, inv_b, lrelu, concat);
    return 8;
}


bool
conv_transpose_1d_grouped2_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    (void)device;
    (void)cc;
    (void)highest_compiled_arch;
    const ggml_tensor* w = op->src[0];
    const ggml_tensor* x = op->src[1];
    ConvTranspose1dGrouped2Params prm{};
    std::memcpy(&prm, ggml_custom_op_ext_params(op), sizeof(prm));
    // int indexing in the kernel
    return w != nullptr && x != nullptr && op->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
           x->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_is_contiguous(x) &&
           ggml_is_contiguous(op) && prm.stride >= 1 && w->ne[0] == 2 * prm.stride &&
           w->ne[2] == 2 * w->ne[1] && x->ne[1] == w->ne[2] && op->ne[1] == w->ne[1] &&
           op->ne[2] == x->ne[2] && op->ne[0] == (x->ne[0] - 1) * prm.stride + w->ne[0] &&
           ggml_nelements(op) <= INT32_MAX && ggml_nelements(x) <= INT32_MAX;
}

void
conv_transpose_1d_grouped2_compute(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    ConvTranspose1dGrouped2Params prm{};
    std::memcpy(&prm, ggml_custom_op_ext_params(dst), sizeof(prm));
    launch_conv_transpose_1d_grouped2(
        static_cast<cudaStream_t>(ctx->stream), dst->src[0], dst->src[1], dst, prm.stride);
    NEMO_CUDA_CHECK(cudaGetLastError());
}

}  // namespace nemo_speech::kernels
