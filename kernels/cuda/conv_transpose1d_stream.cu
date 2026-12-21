// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Streaming transposed 1-D convolution (conv_transpose1d_stream), as used by a batched audio
// decoder (the upsampling in front of Phonon's Mimi transformer): n independent streams decode T
// new steps each, and every stream's transposed-conv carry lives in its row of a per-slot arena.
//
// Kernel 2 * stride: the per-step products come from a K = 1 conv (or, depthwise, are formed on the
// fly); one kernel overlap-adds consecutive steps (the first step with the slot's carry) and adds
// the bias, a second saves the new carry.
#include <algorithm>
#include <climits>
#include <cstring>
#include <type_traits>

#include "cuda_common.cuh"
#include "custom_ops.h"

namespace nemo_speech::kernels {

namespace {

__device__ __forceinline__ float
elu(float v) {
    return v > 0.0f ? v : expm1f(v);
}

template <int ACT>
__device__ __forceinline__ float
act_of(float v) {
    return ACT == kConvStreamActElu ? elu(v) : v;
}

__device__ __forceinline__ float
to_f(float v) {
    return v;
}
__device__ __forceinline__ float
to_f(half v) {
    return __half2float(v);
}
template <typename T>
__device__ __forceinline__ T from_f(float v);
template <>
__device__ __forceinline__ float
from_f<float>(float v) {
    return v;
}
template <>
__device__ __forceinline__ half
from_f<half>(float v) {
    return __float2half(v);
}

struct OaArgs {
    const void* z;    // [2h, T, n], or [Cout, T, n] with dw
    const float* dw;  // [2h] or null
    void* carry;      // [h] per slot
    const int32_t* slots;
    const float* bias;  // [Cout] or null
    void* out;          // [Cout, s * T, n] (then the act_copy plane)
    int Cout, h, T, n, act_copy;
};

template <typename ZT, bool DW>
__device__ __forceinline__ float
zval(const OaArgs& a, int b, int t, int e) {
    const ZT* z = (const ZT*)a.z;
    if (DW) {
        return to_f(z[((size_t)b * a.T + t) * a.Cout + e % a.Cout]) * a.dw[e];
    }
    return to_f(z[((size_t)b * a.T + t) * 2 * a.h + e]);
}

// One block per input step of one stream: output steps t*s .. t*s + s - 1.
template <typename ZT, typename CT, typename OT, bool DW, int AC>
static __global__ void
overlap_add(const OaArgs a) {
    const size_t plane = (size_t)a.n * a.T * a.h;  // the act_copy plane
    for (int col = blockIdx.x; col < a.n * a.T; col += gridDim.x) {
        const int b = col / a.T, t = col - b * a.T;
        const CT* carry = (const CT*)a.carry + (size_t)a.slots[b] * a.h;
        OT* y = (OT*)a.out + (size_t)col * a.h;
        // Two channels per thread (h and Cout are even; see supports).
        for (int e = 2 * threadIdx.x; e < a.h; e += 2 * blockDim.x) {
            float v[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                v[q] = zval<ZT, DW>(a, b, t, e + q) +
                       (t ? zval<ZT, DW>(a, b, t - 1, a.h + e + q) : to_f(carry[e + q]));
                if (a.bias) {
                    v[q] += a.bias[(e + q) % a.Cout];
                }
            }
            if constexpr (std::is_same<OT, half>::value) {
                *(half2*)(y + e) = __floats2half2_rn(v[0], v[1]);
                if (AC != kConvStreamActNone) {
                    *(half2*)(y + plane + e) =
                        __floats2half2_rn(act_of<AC>(v[0]), act_of<AC>(v[1]));
                }
            } else {
                *(float2*)(y + e) = make_float2(v[0], v[1]);
                if (AC != kConvStreamActNone) {
                    *(float2*)(y + plane + e) = make_float2(act_of<AC>(v[0]), act_of<AC>(v[1]));
                }
            }
        }
    }
}

template <typename ZT, typename CT, bool DW>
static __global__ void
save_carry(const OaArgs a) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < a.n * a.h;
         i += gridDim.x * blockDim.x) {
        const int b = i / a.h, e = i - b * a.h;
        ((CT*)a.carry)[(size_t)a.slots[b] * a.h + e] =
            from_f<CT>(zval<ZT, DW>(a, b, a.T - 1, a.h + e));
    }
}

unsigned
grid_for(size_t total, int threads = 256) {
    return (unsigned)std::min<size_t>((total + threads - 1) / threads, 65535);
}

bool
contiguous_f(const ggml_tensor* t) {
    return t && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) && ggml_is_contiguous(t);
}

template <typename ZT, typename CT, typename OT, bool DW>
void
oa_launch(const OaArgs& a, cudaStream_t stream) {
    if (a.act_copy == kConvStreamActElu) {
        overlap_add<ZT, CT, OT, DW, kConvStreamActElu>
            <<<std::min(a.n * a.T, 65535), 256, 0, stream>>>(a);
    } else {
        overlap_add<ZT, CT, OT, DW, kConvStreamActNone>
            <<<std::min(a.n * a.T, 65535), 256, 0, stream>>>(a);
    }
    save_carry<ZT, CT, DW><<<grid_for((size_t)a.n * a.h), 256, 0, stream>>>(a);
}

template <typename ZT, typename CT, typename OT>
void
oa_launch(const OaArgs& a, cudaStream_t stream) {
    if (a.dw) {
        oa_launch<ZT, CT, OT, true>(a, stream);
    } else {
        oa_launch<ZT, CT, OT, false>(a, stream);
    }
}

template <typename ZT, typename CT>
void
oa_launch(const OaArgs& a, cudaStream_t stream, bool out_f16) {
    if (out_f16) {
        oa_launch<ZT, CT, half>(a, stream);
    } else {
        oa_launch<ZT, CT, float>(a, stream);
    }
}

template <typename ZT>
void
oa_launch(const OaArgs& a, cudaStream_t stream, bool carry_f16, bool out_f16) {
    if (carry_f16) {
        oa_launch<ZT, half>(a, stream, out_f16);
    } else {
        oa_launch<ZT, float>(a, stream, out_f16);
    }
}

void
run_transpose(const ggml_cuda_custom_op_ctx* ctx, ggml_tensor* dst) {
    const ggml_tensor* z = dst->src[0];
    const ggml_tensor* carry = dst->src[2];
    ConvTransposeStreamParams prm;
    std::memcpy(&prm, ggml_custom_op_ext_params(dst), sizeof(prm));
    const int s = prm.stride;
    OaArgs a{};
    a.z = z->data;
    a.dw = dst->src[1] ? (const float*)dst->src[1]->data : nullptr;
    a.carry = carry->data;
    a.slots = (const int32_t*)dst->src[3]->data;
    a.bias = dst->src[4] ? (const float*)dst->src[4]->data : nullptr;
    a.out = dst->data;
    a.Cout = (int)dst->ne[0];
    a.h = s * a.Cout;
    a.T = (int)z->ne[1];
    a.n = (int)z->ne[2];
    a.act_copy = prm.act_copy;
    if (a.n * a.T == 0) {
        return;
    }
    const bool carry_f16 = carry->type == GGML_TYPE_F16, out_f16 = dst->type == GGML_TYPE_F16;
    if (z->type == GGML_TYPE_F16) {
        oa_launch<half>(a, static_cast<cudaStream_t>(ctx->stream), carry_f16, out_f16);
    } else {
        oa_launch<float>(a, static_cast<cudaStream_t>(ctx->stream), carry_f16, out_f16);
    }
}

}  // namespace

bool
conv_transpose1d_stream_supports(
    const ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    GGML_UNUSED(device);
    GGML_UNUSED(cc);
    GGML_UNUSED(highest_compiled_arch);
    const ggml_tensor* z = op->src[0];
    const ggml_tensor* slots = op->src[3];
    if (!contiguous_f(z) || !slots || !ggml_is_contiguous(slots) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (z->ne[1] * z->ne[2] > INT_MAX) {
        return false;
    }
    return contiguous_f(op->src[2]) && (!op->src[1] || ggml_is_contiguous(op->src[1])) &&
           op->ne[0] % 2 == 0;
}

void
conv_transpose1d_stream_compute(const ggml_cuda_custom_op_ctx* ctx, ggml_tensor* dst) {
    run_transpose(ctx, dst);
    NEMO_CUDA_CHECK(cudaGetLastError());
}

}  // namespace nemo_speech::kernels
