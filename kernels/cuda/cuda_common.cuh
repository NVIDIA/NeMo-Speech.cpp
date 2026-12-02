// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "ggml-cuda.h"
#include "ggml.h"

#define NEMO_CUDA_CC_AMPERE 800
#define NEMO_CUDA_CC_OFFSET_MTHREADS 0x010000
#define NEMO_CUDA_CC_IS_NVIDIA(cc) ((cc) < NEMO_CUDA_CC_OFFSET_MTHREADS)

#ifdef __CUDA_ARCH__
#define NEMO_NO_DEVICE_CODE __trap()
#else
#define NEMO_NO_DEVICE_CODE
#endif

#define NEMO_CUDA_CHECK(err)                                                     \
    do {                                                                         \
        cudaError_t err_ = (err);                                                \
        if (err_ != cudaSuccess) {                                               \
            std::fprintf(                                                        \
                stderr, "CUDA error %d (%s) at %s:%d\n", static_cast<int>(err_), \
                cudaGetErrorString(err_), __FILE__, __LINE__);                   \
            GGML_ABORT("CUDA error");                                            \
        }                                                                        \
    } while (0)

namespace nemo_speech::kernels {

template <typename T>
class PoolAlloc {
   public:
    PoolAlloc(const ggml_cuda_custom_op_ctx* ctx, size_t num_elements)
        : ctx_(ctx), ptr_(nullptr), actual_size_(0) {
        if (num_elements > 0) {
            ptr_ = static_cast<T*>(
                ctx_->pool_alloc(ctx_->pool, num_elements * sizeof(T), &actual_size_));
        }
    }

    ~PoolAlloc() {
        if (ptr_ != nullptr) {
            ctx_->pool_free(ctx_->pool, ptr_, actual_size_);
        }
    }

    PoolAlloc(const PoolAlloc&) = delete;
    PoolAlloc& operator=(const PoolAlloc&) = delete;

    T* get() const { return ptr_; }

   private:
    const ggml_cuda_custom_op_ctx* ctx_;
    T* ptr_;
    size_t actual_size_;
};

template <typename Dst, typename Src>
static __device__ __forceinline__ Dst cuda_cast(Src x);

template <>
__device__ __forceinline__ float
cuda_cast<float, float>(float x) {
    return x;
}
template <>
__device__ __forceinline__ float
cuda_cast<float, half>(half x) {
    return __half2float(x);
}
template <>
__device__ __forceinline__ float
cuda_cast<float, nv_bfloat16>(nv_bfloat16 x) {
    return __bfloat162float(x);
}
template <>
__device__ __forceinline__ half
cuda_cast<half, float>(float x) {
    return __float2half(x);
}
template <>
__device__ __forceinline__ nv_bfloat16
cuda_cast<nv_bfloat16, float>(float x) {
    return __float2bfloat16(x);
}

inline bool
check_fusion_memory_ranges(
    const struct ggml_cgraph* cgraph, int node_idx, int node_count, const int* out_nodes,
    int out_count) {
    auto nodes_overlap = [](const ggml_tensor* a, const ggml_tensor* b) {
        const int64_t a_start = reinterpret_cast<int64_t>(a->data);
        const int64_t a_end =
            a_start + ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(a->buffer), a);
        const int64_t b_start = reinterpret_cast<int64_t>(b->data);
        const int64_t b_end =
            b_start + ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(b->buffer), b);
        return (b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end);
    };

    ggml_cgraph* cg = const_cast<ggml_cgraph*>(cgraph);
    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor* dst = ggml_graph_node(cg, out_nodes[i]);
        for (int j = node_idx; j < node_idx + node_count; ++j) {
            const ggml_tensor* node_j = ggml_graph_node(cg, j);
            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor* src = node_j->src[src_idx];
                if (!src || src->op == GGML_OP_NONE) {
                    continue;
                }
                if (nodes_overlap(dst, src)) {
                    bool found = false;
                    for (int k = node_idx; k < j; ++k) {
                        if (src == ggml_graph_node(cg, k)) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

// Forward declarations for registration in registry.cu.
bool fused_attention_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void fused_attention_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool conv1d_fused_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void conv1d_fused_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

int try_fuse_conv_transpose_1d_grouped2(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int node_idx);
int try_fuse_half_snake(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int node_idx);
int try_fuse_batch_norm(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int node_idx);
int try_fuse_scale_add(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int node_idx);
int try_fuse_silu_to_16(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int node_idx);
int try_fuse_norm_mul_add_cast(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int node_idx);
int try_fuse_bias_round_bf16(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int node_idx);

}  // namespace nemo_speech::kernels
