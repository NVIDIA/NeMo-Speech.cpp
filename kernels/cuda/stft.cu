// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Power spectrum of hop-strided windowed frames (kOpStftPower): one block per frame runs an FP32
// FFT in shared memory, radix-2 or Bluestein (StftPowerParams::algo).

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#include "cuda_common.cuh"
#include "custom_ops.h"

namespace nemo_speech::kernels {

namespace {

static constexpr double stft_pi = 3.14159265358979323846;

static int
fft_log2(int size) {
    int levels = 0;
    for (; size > 1; size >>= 1) {
        ++levels;
    }
    return levels;
}
// Frame t of item b: x[t*hop - p0 + j] * window[j], j < n_fft, zero outside [0, n).
static __device__ __forceinline__ float
stft_sample(const float* xb, const float* window, int64_t n, int t, int j, int hop, int p0) {
    const int64_t i = (int64_t)t * hop - p0 + j;
    return i >= 0 && i < n ? xb[i] * window[j] : 0.0f;
}

// In-place radix-2 FFT stages over v[0..m) in shared memory: bit-reversed input, natural-order
// output, forward sign, twiddles from sincospif.
static __device__ void
fft_radix2_stages(float2* v, int m) {
    for (int half = 1; half < m; half <<= 1) {
        for (int i = threadIdx.x; i < m / 2; i += blockDim.x) {
            const int pos = i & (half - 1);
            const int a = ((i - pos) << 1) + pos;
            float s, c;
            sincospif(-(float)pos / half, &s, &c);
            const float2 u = v[a], w = v[a + half];
            const float2 tw = make_float2(w.x * c - w.y * s, w.x * s + w.y * c);
            v[a] = make_float2(u.x + tw.x, u.y + tw.y);
            v[a + half] = make_float2(u.x - tw.x, u.y - tw.y);
        }
        __syncthreads();
    }
}

// One block per frame: the windowed frame is loaded in bit-reversed order into shared memory,
// transformed by log2(N) radix-2 stages and written as |X[k]|^2.
static __global__ void
stft_radix2_kernel(
    const float* __restrict__ x, const float* __restrict__ window, float* __restrict__ dst,
    int64_t n, int64_t x_sb, int n_fft, int log2n, int hop, int p0, int n_frames) {
    extern __shared__ float2 v[];
    const int t = blockIdx.x, b = blockIdx.y;
    const float* xb = x + (size_t)b * x_sb;
    for (int j = threadIdx.x; j < n_fft; j += blockDim.x) {
        v[__brev(j) >> (32 - log2n)] = make_float2(stft_sample(xb, window, n, t, j, hop, p0), 0.0f);
    }
    __syncthreads();
    fft_radix2_stages(v, n_fft);
    const int n_bins = n_fft / 2 + 1;
    float* out = dst + ((size_t)b * n_frames + t) * n_bins;
    for (int k = threadIdx.x; k < n_bins; k += blockDim.x) {
        out[k] = v[k].x * v[k].x + v[k].y * v[k].y;
    }
}

// Bluestein: an N-point DFT of any length as a circular convolution of length M (a power of two,
// M >= 2N - 1) done with radix-2 FFTs. With the chirp w[n] = exp(-i*pi*n^2/N),
//   X[k] = w[k] * sum_n (x[n] w[n]) conj(w[k - n]),
// so X = w * IFFT(FFT(a) * B) with a = x*w and B = FFT of conj(w) laid out circularly. |w| = 1, so
// the power spectrum needs no post-multiply: |X[k]|^2 = |IFFT(...)[k]|^2. The inverse transform
// runs as a forward FFT of the conjugate, which yields M * conj(IFFT), hence the 1/M^2.
static __global__ void
stft_bluestein_kernel(
    const float* __restrict__ x, const float* __restrict__ window, const float2* __restrict__ B,
    float* __restrict__ dst, int64_t n, int64_t x_sb, int n_fft, int m, int log2m, int hop, int p0,
    int n_frames) {
    extern __shared__ float2 v[];
    const int t = blockIdx.x, b = blockIdx.y;
    const float* xb = x + (size_t)b * x_sb;
    const int shift = 32 - log2m;
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        float2 a = make_float2(0.0f, 0.0f);
        if (j < n_fft) {
            const float sample = stft_sample(xb, window, n, t, j, hop, p0);
            float sn, cs;  // chirp angle pi * (j^2 mod 2N) / N, exact in its integer part
            sincospif((float)((j * j) % (2 * n_fft)) / n_fft, &sn, &cs);
            a = make_float2(sample * cs, -sample * sn);
        }
        v[__brev(j) >> shift] = a;
    }
    __syncthreads();
    fft_radix2_stages(v, m);
    for (int k = threadIdx.x; k < m; k += blockDim.x) {
        const float2 A = v[k], f = B[k];
        v[k] = make_float2(A.x * f.x - A.y * f.y, -(A.x * f.y + A.y * f.x));  // conj(A * B)
    }
    __syncthreads();
    for (int k = threadIdx.x; k < m; k += blockDim.x) {
        const int r = __brev(k) >> shift;
        if (k < r) {
            const float2 tmp = v[k];
            v[k] = v[r];
            v[r] = tmp;
        }
    }
    __syncthreads();
    fft_radix2_stages(v, m);
    const int n_bins = n_fft / 2 + 1;
    const float scale = 1.0f / ((float)m * (float)m);
    float* out = dst + ((size_t)b * n_frames + t) * n_bins;
    for (int k = threadIdx.x; k < n_bins; k += blockDim.x) {
        out[k] = (v[k].x * v[k].x + v[k].y * v[k].y) * scale;
    }
}

// A cold-cache fallback for non-power-of-two inputs when filter setup fails.
static __global__ void
stft_dft_kernel(
    const float* x, const float* window, float* dst, int64_t n, int64_t x_sb, int n_fft, int hop,
    int p0, int n_frames) {
    const int t = blockIdx.x, b = blockIdx.y;
    const float* xb = x + (size_t)b * x_sb;
    const int n_bins = n_fft / 2 + 1;
    float* out = dst + ((size_t)b * n_frames + t) * n_bins;
    for (int k = threadIdx.x; k < n_bins; k += blockDim.x) {
        float re = 0, im = 0;
        for (int j = 0; j < n_fft; ++j) {
            float sn, cs;
            sincospif(-2.0f * ((k * j) % n_fft) / n_fft, &sn, &cs);
            const float sample = stft_sample(xb, window, n, t, j, hop, p0);
            re += sample * cs;
            im += sample * sn;
        }
        out[k] = re * re + im * im;
    }
}

// FFT of the circular conj-chirp filter for (device, N), computed once in double on the host.
static const float2*
bluestein_filter(int device, int n_fft, int m, cudaStream_t stream) {
    // Never destroyed: at unload they would go before the registration that routes calls here.
    static std::mutex& mu = *new std::mutex;
    static auto& cache = *new std::map<std::pair<int, int>, float2*>;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find({device, n_fft});
    if (it != cache.end()) {
        return it->second;
    }
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return nullptr;
    }
    std::vector<double> br(m, 0.0), bi(m, 0.0);
    for (int j = 0; j < n_fft; ++j) {
        const double ang = stft_pi * (double)(((int64_t)j * j) % (2 * n_fft)) / n_fft;
        br[j] = std::cos(ang);
        bi[j] = std::sin(ang);  // conj(w[j])
        if (j > 0) {
            br[m - j] = br[j];
            bi[m - j] = bi[j];
        }
    }
    std::vector<float2> f(m);
    for (int k = 0; k < m; ++k) {  // direct DFT: once per size, m <= 4096
        double re = 0.0, im = 0.0;
        for (int j = 0; j < m; ++j) {
            const double ang = -2.0 * stft_pi * (double)(((int64_t)k * j) % m) / m;
            re += br[j] * std::cos(ang) - bi[j] * std::sin(ang);
            im += br[j] * std::sin(ang) + bi[j] * std::cos(ang);
        }
        f[k] = make_float2((float)re, (float)im);
    }
    auto entry = cache.try_emplace({device, n_fft}, nullptr).first;
    float2* d = nullptr;
    cudaError_t status = cudaMalloc(&d, m * sizeof(float2));
    if (status == cudaSuccess) {
        status = cudaMemcpy(d, f.data(), m * sizeof(float2), cudaMemcpyHostToDevice);
        if (status == cudaSuccess) {
            // The pageable copy can return after staging and before device DMA completes.
            status = cudaStreamSynchronize(nullptr);
        }
    }
    if (status != cudaSuccess) {
        if (d) {
            (void)cudaFree(d);
        }
        (void)cudaGetLastError();
        cache.erase(entry);
        return nullptr;
    }
    entry->second = d;
    return d;
}

}  // namespace

bool
stft_power_supports(const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    (void)device;
    (void)cc;
    (void)highest_compiled_arch;
    return op->ne[1] <= INT_MAX && op->ne[2] <= INT_MAX;
}

void
stft_power_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    const ggml_tensor* x = dst->src[0];
    const ggml_tensor* window = dst->src[1];
    StftPowerParams params{};
    std::memcpy(&params, ggml_custom_op_ext_params(dst), sizeof(params));
    const int hop = params.hop;
    const int p0 = params.p0;
    const int n_fft = (int)ggml_nelements(window);
    const int n_frames = (int)dst->ne[1];
    const int B = (int)dst->ne[2];
    const int64_t n = x->ne[0];
    const int64_t x_sb = x->nb[2] / sizeof(float);
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    const float* xd = (const float*)x->data;
    const float* wd = (const float*)window->data;
    float* out = (float*)dst->data;

    const bool radix2 = params.algo == kStftAlgoRadix2;
    const bool pow2 = (n_fft & (n_fft - 1)) == 0;
    int m = 1;
    const float2* filt = nullptr;
    if (!radix2) {
        while (m < 2 * n_fft - 1) {
            m <<= 1;
        }
        try {
            filt = bluestein_filter(ctx->device, n_fft, m, stream);
        }
        catch (const std::bad_alloc&) {
            // The DFT and radix-2 fallbacks do not allocate device workspace.
        }
    }

    const size_t dst_sb = (size_t)n_frames * (n_fft / 2 + 1);
    constexpr int max_grid_y = 65535;
    for (int64_t first = 0; first < B; first += max_grid_y) {
        const dim3 grid(n_frames, std::min<int64_t>(B - first, max_grid_y));
        const float* batch_x = xd + first * x_sb;
        float* batch_out = out + first * dst_sb;
        if (filt) {
            stft_bluestein_kernel<<<grid, std::min(m / 2, 512), m * sizeof(float2), stream>>>(
                batch_x, wd, filt, batch_out, n, x_sb, n_fft, m, fft_log2(m), hop, p0, n_frames);
        } else if (pow2) {
            stft_radix2_kernel<<<grid, std::min(n_fft / 2, 256), n_fft * sizeof(float2), stream>>>(
                batch_x, wd, batch_out, n, x_sb, n_fft, fft_log2(n_fft), hop, p0, n_frames);
        } else {
            stft_dft_kernel<<<grid, 256, 0, stream>>>(
                batch_x, wd, batch_out, n, x_sb, n_fft, hop, p0, n_frames);
        }
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

}  // namespace nemo_speech::kernels
