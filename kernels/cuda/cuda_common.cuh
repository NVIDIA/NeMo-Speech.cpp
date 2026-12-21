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

// cuBLAS status check for the kernels that multiply with the backend's handle
// (ggml_cuda_custom_op_ctx::cublas_handle). Include <cublas_v2.h> to use it.
#define NEMO_CUBLAS_CHECK(err)                                                                     \
    do {                                                                                           \
        cublasStatus_t err_ = (err);                                                               \
        if (err_ != CUBLAS_STATUS_SUCCESS) {                                                       \
            std::fprintf(                                                                          \
                stderr, "cuBLAS error %d at %s:%d\n", static_cast<int>(err_), __FILE__, __LINE__); \
            GGML_ABORT("cuBLAS error");                                                            \
        }                                                                                          \
    } while (0)

namespace nemo_speech::kernels {

template <typename T>
class PoolAlloc {
   public:
    explicit PoolAlloc(const ggml_cuda_custom_op_ctx* ctx)
        : ctx_(ctx), ptr_(nullptr), actual_size_(0) {}

    PoolAlloc(const ggml_cuda_custom_op_ctx* ctx, size_t num_elements)
        : ctx_(ctx), ptr_(nullptr), actual_size_(0) {
        if (num_elements > 0) {
            ptr_ = static_cast<T*>(
                ctx_->pool_alloc(ctx_->pool, num_elements * sizeof(T), &actual_size_));
        }
    }

    // Allocate after construction. Returns nullptr, without aborting, when the device is out of
    // memory.
    T* try_alloc(size_t num_elements) {
        GGML_ASSERT(ptr_ == nullptr);
        ptr_ = static_cast<T*>(
            ctx_->pool_alloc_try(ctx_->pool, num_elements * sizeof(T), &actual_size_));
        return ptr_;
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

// Forward declarations for registration in registry.cu.
bool fused_attention_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void fused_attention_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool conv1d_fused_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void conv1d_fused_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool conformer_conv_dw_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void conformer_conv_dw_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool conv_stem_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void conv_stem_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool conv_pointwise_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void conv_pointwise_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool fused_attn_window_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void fused_attn_window_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool fused_attn_slot_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void fused_attn_slot_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool conv_transpose1d_stream_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void conv_transpose1d_stream_compute(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool matmul_bi_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void matmul_bi_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool stft_power_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void stft_power_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool kq_mask_supports(const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void kq_mask_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool kq_mask_hold_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void kq_mask_hold_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool ssm_gate_norm_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void ssm_gate_norm_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool ssm_conv_ragged_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void ssm_conv_ragged_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool ssm_scan_packed_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void ssm_scan_packed_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

bool dflash_conv_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch);
void dflash_conv_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst);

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
int try_fuse_gemm_epilogue(
    const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_cgraph* cgraph, int node_idx);

}  // namespace nemo_speech::kernels
