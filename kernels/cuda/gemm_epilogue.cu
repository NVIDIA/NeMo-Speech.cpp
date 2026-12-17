// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Graph-fusion pass (kFusionGemmEpilogue): an F16-weight projection with its bias and what
// consumes it.
//
// ggml runs a projection with F16 weights as an F16 cuBLAS GEMM, converts the F16 result back to
// F32, then adds the bias, applies the activation and converts again for the next F16 projection,
// one full pass each. Here the GEMM writes an F16 temporary and a single pass applies the bias and
// what follows it: SiLU and a cast to F16 (the next projection's input), a scaled residual add, a
// residual add, or nothing. A residual add followed by a LayerNorm (and its F16 cast) is fused
// with it too: one block per row writes the residual and the normalized row.
//
// The GEMM call, the bias add, the SiLU, the residual arithmetic and the LayerNorm's row loop and
// reduction are those of the unfused ops. The fusion only applies where ggml itself would have
// run that cuBLAS GEMM.

#include <cublas_v2.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#include "cuda_common.cuh"
#include "custom_ops.h"

namespace nemo_speech::kernels {

namespace {

constexpr int kCcPascal = 600;
constexpr int kCcVolta = 700;

__device__ __forceinline__ float
op_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float2
warp_reduce_sum(float2 v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v.x += __shfl_xor_sync(0xffffffff, v.x, offset);
        v.y += __shfl_xor_sync(0xffffffff, v.y, offset);
    }
    return v;
}

// The reduction of ggml's block_reduce: per-warp sums, then one warp sums those.
template <int block_size>
__device__ __forceinline__ float2
block_reduce_sum(float2 v, float2* s_buf) {
    v = warp_reduce_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int nwarps = block_size / 32;
    if (lane == 0) {
        s_buf[warp] = v;
    }
    __syncthreads();
    v = (lane < nwarps) ? s_buf[lane] : make_float2(0.0f, 0.0f);
    return warp_reduce_sum(v);
}

bool
bias_ok(const ggml_tensor* mm, const ggml_tensor* bias_add, const ggml_tensor** bias) {
    if (bias_add->op != GGML_OP_ADD || bias_add->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor* b = bias_add->src[0] == mm   ? bias_add->src[1]
                           : bias_add->src[1] == mm ? bias_add->src[0]
                                                    : nullptr;
    if (b == nullptr || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || !ggml_is_vector(b) ||
        b->ne[0] != mm->ne[0] || (uintptr_t)b->data % alignof(float2) != 0) {
        return false;
    }
    *bias = b;
    return ggml_are_same_shape(mm, bias_add) && ggml_is_contiguous(bias_add);
}

bool
supported(const ggml_tensor* mm, const ggml_tensor* bias_add) {
    const ggml_tensor* w = mm->src[0];
    const ggml_tensor* x = mm->src[1];
    const ggml_tensor* b = nullptr;
    return mm->op == GGML_OP_MUL_MAT && mm->op_params[1] != GGML_HINT_KEEP_BATCH_DIMENSIONS &&
           mm->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F16 &&
           (x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_F32) && w->ne[2] == 1 &&
           w->ne[3] == 1 && ggml_is_contiguous(w) && ggml_is_contiguous(x) && mm->ne[0] % 2 == 0 &&
           ggml_is_contiguous(mm) && mm->op_params[0] != GGML_PREC_F32 &&
           // where ggml would pick this same cuBLAS GEMM (narrower F32 inputs use mmvf/mmf)
           (x->type == GGML_TYPE_F16 || x->ne[1] > 16) &&
           std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") == nullptr && bias_ok(mm, bias_add, &b);
}

__global__ void
float_to_half_kernel(const float* __restrict__ src, half* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half(src[i]);
    }
}

// out[M, N] (column-major, ld M) = W^T x in F16 with F16 accumulation, as ggml's cuBLAS path.
// Returns false, with nothing launched, when the F16 copy of an F32 input cannot be allocated.
bool
gemm_f16(const ggml_cuda_custom_op_ctx* ctx, const ggml_tensor* mm, half* out) {
    const ggml_tensor* w = mm->src[0];
    const ggml_tensor* x = mm->src[1];
    const int64_t M = w->ne[1], K = w->ne[0], N = ggml_nrows(x);
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);

    PoolAlloc<half> x16(ctx);
    const half* xp = static_cast<const half*>(x->data);
    if (x->type == GGML_TYPE_F32) {
        const int64_t n = ggml_nelements(x);
        if (x16.try_alloc(static_cast<size_t>(n)) == nullptr) {
            return false;
        }
        float_to_half_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(
            static_cast<const float*>(x->data), x16.get(), n);
        NEMO_CUDA_CHECK(cudaGetLastError());
        xp = x16.get();
    }
    const half one = 1.0f, zero = 0.0f;
    cublasHandle_t handle = static_cast<cublasHandle_t>(ctx->cublas_handle(ctx->backend));
    NEMO_CUBLAS_CHECK(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &one, w->data, CUDA_R_16F,
        w->nb[1] / sizeof(half), xp, CUDA_R_16F, K, &zero, out, CUDA_R_16F, M, CUBLAS_COMPUTE_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return true;
}

// The GEMM into a temporary F16 buffer `y`. Returns false, with nothing launched, when the device
// is out of memory: the caller leaves the nodes unfused.
bool
gemm_to_temporary(const ggml_cuda_custom_op_ctx* ctx, const ggml_tensor* mm, PoolAlloc<half>& y) {
    return y.try_alloc(static_cast<size_t>(ggml_nelements(mm))) != nullptr &&
           gemm_f16(ctx, mm, y.get());
}

__global__ void
bias_silu_f16(
    const half2* __restrict__ y, const float* __restrict__ bias, half2* __restrict__ dst,
    int64_t n2, int64_t m2) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) {
        return;
    }
    const float2 v = __half22float2(y[i]);
    const float2 b = ((const float2*)bias)[i % m2];
    const float a0 = v.x + b.x, a1 = v.y + b.y;
    dst[i] = __floats2half2_rn(op_silu(a0), op_silu(a1));
}

__global__ void
bias_residual_f32(
    const half2* __restrict__ y, const float* __restrict__ bias,
    const float2* __restrict__ residual, float2* __restrict__ dst, float scale, int64_t n2,
    int64_t m2) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n2) {
        return;
    }
    const float2 v = __half22float2(y[i]);
    const float2 b = ((const float2*)bias)[i % m2];
    float2 o = make_float2((v.x + b.x) * scale, (v.y + b.y) * scale);
    if (residual) {
        const float2 r = residual[i];
        o.x += r.x;
        o.y += r.y;
    }
    dst[i] = o;
}

// silu(mm + bias) stored to the F16 cast node.
bool
gemm_bias_silu_f16(
    const ggml_cuda_custom_op_ctx* ctx, const ggml_tensor* mm, const ggml_tensor* bias_add,
    ggml_tensor* cast) {
    const ggml_tensor* bias = nullptr;
    GGML_ASSERT(bias_ok(mm, bias_add, &bias));
    GGML_ASSERT(cast->type == GGML_TYPE_F16 && ggml_is_contiguous(cast) && mm->ne[0] % 2 == 0);
    // Not in place: the allocator may have given the cast node the GEMM input's buffer.
    PoolAlloc<half> y(ctx);
    if (!gemm_to_temporary(ctx, mm, y)) {
        return false;
    }
    const int64_t n2 = ggml_nelements(cast) / 2;
    bias_silu_f16<<<(n2 + 255) / 256, 256, 0, static_cast<cudaStream_t>(ctx->stream)>>>(
        (const half2*)y.get(), (const float*)bias->data, (half2*)cast->data, n2, mm->ne[0] / 2);
    NEMO_CUDA_CHECK(cudaGetLastError());
    return true;
}

// (mm + bias) * scale + residual (residual may be null) stored to the F32 node dst.
bool
gemm_bias_residual(
    const ggml_cuda_custom_op_ctx* ctx, const ggml_tensor* mm, const ggml_tensor* bias_add,
    float scale, const ggml_tensor* residual, ggml_tensor* dst) {
    const ggml_tensor* bias = nullptr;
    GGML_ASSERT(bias_ok(mm, bias_add, &bias));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) && mm->ne[0] % 2 == 0);
    GGML_ASSERT(
        residual == nullptr || (residual->type == GGML_TYPE_F32 && ggml_is_contiguous(residual) &&
                                ggml_are_same_shape(residual, dst)));
    PoolAlloc<half> y(ctx);
    if (!gemm_to_temporary(ctx, mm, y)) {
        return false;
    }
    const int64_t n2 = ggml_nelements(dst) / 2;
    bias_residual_f32<<<(n2 + 255) / 256, 256, 0, static_cast<cudaStream_t>(ctx->stream)>>>(
        (const half2*)y.get(), (const float*)bias->data,
        residual ? (const float2*)residual->data : nullptr, (float2*)dst->data, scale, n2,
        mm->ne[0] / 2);
    NEMO_CUDA_CHECK(cudaGetLastError());
    return true;
}

// Residual epilogue followed by the next LayerNorm: one block per row writes the residual
// stream (when anything else reads it) and the normalized row, F16 for a following F16
// projection. The row loop and reduction are those of the 1024-column LayerNorm.
template <typename T>
__global__ void
bias_residual_ln(
    const half* __restrict__ y, const float* __restrict__ bias, const float* residual, float scale,
    float* r_out, const float* __restrict__ gamma, const float* __restrict__ beta,
    T* __restrict__ ln_out, int ncols, float eps) {
    constexpr int block_size = 256;
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    y += row * ncols;
    ln_out += row * ncols;
    if (residual) {
        residual += row * ncols;
    }
    if (r_out) {
        r_out += row * ncols;
    }

    float2 mean_var = make_float2(0.0f, 0.0f);
    for (int col = tid; col < ncols; col += block_size) {
        float v = (__half2float(y[col]) + bias[col]) * scale;
        if (residual) {
            v += residual[col];
        }
        if (r_out) {
            r_out[col] = v;  // may alias residual: each element is read before it is written
        }
        mean_var.x += v;
        mean_var.y += v * v;
    }
    extern __shared__ float2 s_sum2[];
    mean_var = block_reduce_sum<block_size>(mean_var, s_sum2);
    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);

    for (int col = tid; col < ncols; col += block_size) {
        float v;
        if (r_out) {
            v = r_out[col];
        } else {
            v = (__half2float(y[col]) + bias[col]) * scale;
            if (residual) {
                v += residual[col];
            }
        }
        ln_out[col] = (T)((v - mean) * inv_std * gamma[col] + beta[col]);
    }
}

// (mm + bias) * scale + residual, then LayerNorm(gamma, beta, eps) into ln_out (F32 or F16). The
// residual sum is stored to r_out unless it is null (nothing else reads it).
bool
gemm_bias_residual_ln(
    const ggml_cuda_custom_op_ctx* ctx, const ggml_tensor* mm, const ggml_tensor* bias_add,
    float scale, const ggml_tensor* residual, ggml_tensor* r_out, const ggml_tensor* gamma,
    const ggml_tensor* beta, float eps, ggml_tensor* ln_out) {
    const ggml_tensor* bias = nullptr;
    GGML_ASSERT(bias_ok(mm, bias_add, &bias));
    const int ncols = (int)mm->ne[0];
    GGML_ASSERT(ncols == 1024);
    PoolAlloc<half> y(ctx);
    if (!gemm_to_temporary(ctx, mm, y)) {
        return false;
    }
    const int64_t rows = ggml_nrows(mm);
    float* r = r_out ? (float*)r_out->data : nullptr;
    const float* res = residual ? (const float*)residual->data : nullptr;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    if (ln_out->type == GGML_TYPE_F16) {
        bias_residual_ln<half><<<rows, 256, 8 * sizeof(float2), stream>>>(
            y.get(), (const float*)bias->data, res, scale, r, (const float*)gamma->data,
            (const float*)beta->data, (half*)ln_out->data, ncols, eps);
    } else {
        bias_residual_ln<float><<<rows, 256, 8 * sizeof(float2), stream>>>(
            y.get(), (const float*)bias->data, res, scale, r, (const float*)gamma->data,
            (const float*)beta->data, (float*)ln_out->data, ncols, eps);
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
    return true;
}

float
op_param_f32(const ggml_tensor* t, int i) {
    float v;
    std::memcpy(&v, reinterpret_cast<const char*>(t->op_params) + i * sizeof(float), sizeof(v));
    return v;
}

}  // namespace

// F16 projection + bias + its consumer (SiLU into the next F16 projection, or the scaled residual
// add): one GEMM into F16 and one epilogue pass.
int
try_fuse_gemm_epilogue(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int i) {
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    ggml_tensor* node = ggml_graph_node(cgraph, i);
    const int cc = ctx->cc;
    // fast F16 hardware whose cuBLAS F16 GEMM writes F16
    const bool f16_gemm =
        NEMO_CUDA_CC_IS_NVIDIA(cc) && cc >= kCcPascal && cc != 610 && cc != kCcVolta;
    if (node->op != GGML_OP_MUL_MAT || i + 1 >= n_nodes || !f16_gemm ||
        !supported(node, ggml_graph_node(cgraph, i + 1))) {
        return 0;
    }
    ggml_tensor* bias_add = ggml_graph_node(cgraph, i + 1);
    // Memory: the GEMM reads its weights and input into a temporary before the epilogue writes,
    // so an output may have the input's buffer. The epilogue reads the residual one element
    // before it writes that element, so the output may be the residual itself (an in-place add),
    // but must not overlap it in any other way. It reads the bias, and the LayerNorm weights,
    // while other threads write, so an output must not overlap those at all.
    const auto overlaps = [](const ggml_tensor* a, const ggml_tensor* b) {
        const char* a0 = (const char*)a->data;
        const char* b0 = (const char*)b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    const ggml_tensor* bias = nullptr;
    if (!bias_ok(node, bias_add, &bias)) {
        return 0;
    }
    // A fusion pass must not fuse views as intermediate nodes. An in-place bias add is a view of
    // the GEMM output only, and both are replaced here, so it may be one.
    const auto internal = [&](int idx, const ggml_tensor* view_of) {
        const ggml_tensor* t = ggml_graph_node(cgraph, idx);
        return ctx->node_use_count(cgraph, idx) == 1 &&
               (t->view_src == nullptr || t->view_src == view_of) &&
               !(t->flags & GGML_TENSOR_FLAG_OUTPUT);
    };
    const bool head_ok = internal(i, nullptr) && internal(i + 1, node);
    // nodes i+2.. form `ops`, each consuming the previous node.
    const auto tail = [&](std::initializer_list<enum ggml_op> ops) {
        int idx = i + 2;
        const ggml_tensor* prev = bias_add;
        for (enum ggml_op op : ops) {
            if (idx >= n_nodes) {
                return false;
            }
            const ggml_tensor* t = ggml_graph_node(cgraph, idx);
            if (t->op != op || !(t->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                (t->src[0] != prev && t->src[1] != prev) || !ggml_are_same_shape(t, prev) ||
                (idx < i + 1 + (int)ops.size() && !internal(idx, nullptr))) {
                return false;
            }
            prev = t;
            ++idx;
        }
        return true;
    };
    if (head_ok && tail({GGML_OP_UNARY, GGML_OP_CPY})) {
        const ggml_tensor* silu = ggml_graph_node(cgraph, i + 2);
        ggml_tensor* cast = ggml_graph_node(cgraph, i + 3);
        if (ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && silu->src[0] == bias_add &&
            silu->type == GGML_TYPE_F32 && cast->src[0] == silu && cast->type == GGML_TYPE_F16 &&
            ggml_is_contiguous(cast) && (uintptr_t)cast->data % alignof(half2) == 0 &&
            !overlaps(cast, bias)) {
            return gemm_bias_silu_f16(ctx, node, bias_add, cast) ? 4 : 0;
        }
    }
    auto residual_of = [&](const ggml_tensor* add,
                           const ggml_tensor* operand) -> const ggml_tensor* {
        const ggml_tensor* r = add->src[0] == operand   ? add->src[1]
                               : add->src[1] == operand ? add->src[0]
                                                        : nullptr;
        return r && add->type == GGML_TYPE_F32 && r->type == GGML_TYPE_F32 &&
                       ggml_is_contiguous(r) && ggml_is_contiguous(add) &&
                       ggml_are_same_shape(r, add) && ggml_are_same_shape(add, bias_add) &&
                       (uintptr_t)r->data % alignof(float2) == 0 &&
                       (uintptr_t)add->data % alignof(float2) == 0 &&
                       (add->data == r->data || !overlaps(add, r)) && !overlaps(add, bias)
                   ? r
                   : nullptr;
    };
    // A residual add (node j) followed by the next LayerNorm (NORM, MUL gamma, ADD beta, and an
    // F16 cast when an F16 projection consumes it): one row-wise epilogue for all of them.
    // Returns the number of extra nodes fused after j, or 0.
    const auto try_residual_ln = [&](int j, float scale, const ggml_tensor* residual) -> int {
        ggml_tensor* add = ggml_graph_node(cgraph, j);
        if (j + 3 >= n_nodes || add->ne[0] != 1024 || ggml_nrows(add) != ggml_nrows(node)) {
            return 0;
        }
        ggml_tensor* norm = ggml_graph_node(cgraph, j + 1);
        ggml_tensor* mul = ggml_graph_node(cgraph, j + 2);
        ggml_tensor* shift = ggml_graph_node(cgraph, j + 3);
        const int add_uses = ctx->node_use_count(cgraph, j);
        if (norm->op != GGML_OP_NORM || norm->src[0] != add || add->view_src ||
            (add_uses != 1 && add_uses != 2) || mul->op != GGML_OP_MUL ||
            shift->op != GGML_OP_ADD || !internal(j + 1, nullptr) || !internal(j + 2, nullptr)) {
            return 0;
        }
        const ggml_tensor* gamma = mul->src[0] == norm   ? mul->src[1]
                                   : mul->src[1] == norm ? mul->src[0]
                                                         : nullptr;
        const ggml_tensor* beta = shift->src[0] == mul   ? shift->src[1]
                                  : shift->src[1] == mul ? shift->src[0]
                                                         : nullptr;
        const auto row_vector = [&](const ggml_tensor* t) {
            return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_is_vector(t) &&
                   t->ne[0] == add->ne[0];
        };
        if (!row_vector(gamma) || !row_vector(beta) || !ggml_are_same_shape(shift, add) ||
            !ggml_is_contiguous(shift) || shift->type != GGML_TYPE_F32) {
            return 0;
        }
        ggml_tensor* out = shift;
        int extra = 3;
        if (j + 4 < n_nodes && ggml_graph_node(cgraph, j + 4)->op == GGML_OP_CPY &&
            ggml_graph_node(cgraph, j + 4)->src[0] == shift &&
            ggml_graph_node(cgraph, j + 4)->type == GGML_TYPE_F16 && internal(j + 3, nullptr) &&
            ggml_is_contiguous(ggml_graph_node(cgraph, j + 4))) {
            out = ggml_graph_node(cgraph, j + 4);
            extra = 4;
        }
        // The output may have been given the residual's buffer once its readers were fused away.
        // A graph output must be written even when LayerNorm is its only graph reader.
        ggml_tensor* residual_out =
            add_uses == 2 || (add->flags & GGML_TENSOR_FLAG_OUTPUT) ? add : nullptr;
        const auto reads_while_writing = [&](const ggml_tensor* written) {
            return overlaps(written, bias) || overlaps(written, gamma) || overlaps(written, beta);
        };
        if ((residual && overlaps(out, residual)) ||
            (residual_out && overlaps(out, residual_out)) || reads_while_writing(out) ||
            (residual_out && reads_while_writing(residual_out))) {
            return 0;
        }
        float eps;
        std::memcpy(&eps, norm->op_params, sizeof(float));
        return gemm_bias_residual_ln(
                   ctx, node, bias_add, scale, residual, residual_out, gamma, beta, eps, out)
                   ? extra
                   : 0;
    };
    if (head_ok && tail({GGML_OP_SCALE, GGML_OP_ADD})) {
        const ggml_tensor* scale = ggml_graph_node(cgraph, i + 2);
        ggml_tensor* add = ggml_graph_node(cgraph, i + 3);
        const ggml_tensor* residual = residual_of(add, scale);
        if (scale->src[0] == bias_add && op_param_f32(scale, 1) == 0.0f && residual) {
            if (const int extra = try_residual_ln(i + 3, op_param_f32(scale, 0), residual)) {
                return 4 + extra;
            }
            return gemm_bias_residual(ctx, node, bias_add, op_param_f32(scale, 0), residual, add)
                       ? 4
                       : 0;
        }
    }
    if (head_ok && tail({GGML_OP_ADD})) {
        ggml_tensor* add = ggml_graph_node(cgraph, i + 2);
        const ggml_tensor* residual = residual_of(add, bias_add);
        if (residual) {
            if (const int extra = try_residual_ln(i + 2, 1.0f, residual)) {
                return 3 + extra;
            }
            return gemm_bias_residual(ctx, node, bias_add, 1.0f, residual, add) ? 3 : 0;
        }
    }
    static constexpr enum ggml_op kMulMatAdd[2] = {GGML_OP_MUL_MAT, GGML_OP_ADD};
    if ((uintptr_t)bias_add->data % alignof(float2) == 0 && !overlaps(bias_add, bias) &&
        ctx->can_fuse(cgraph, i, kMulMatAdd, 2)) {
        return gemm_bias_residual(ctx, node, bias_add, 1.0f, nullptr, bias_add) ? 2 : 0;
    }
    return 0;
}

}  // namespace nemo_speech::kernels
