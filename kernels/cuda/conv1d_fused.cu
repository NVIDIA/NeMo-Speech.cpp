// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cstring>
#include <map>
#include <mutex>

#include "cuda_common.cuh"
#include "custom_ops.h"

// Fused causal 1-D convolution as an implicit GEMM on tensor cores (mma.sync m16n8k16, F16 in,
// F32 accumulate):
//   y[co][t] = bias[co] + sum_{ci,k} act(xcat[ci][t + k*d]) * w[k][co][ci]
// xcat = [cache | x] along time; act is an optional half-snake applied while the input window is
// staged in shared memory. A block owns a BM(time) x BN(cout) tile and a range of 16-channel
// chunks (split-K over channels for small grids, reduced with atomics into a zeroed output).
// Weights are packed [K][cout_pad][cin_pad] (ci contiguous) so B fragments are 32-bit loads.
namespace {

// Block skeleton (rev. 2): 4 warps per block on BM 64/32 x BN 32 tiles, the per-thread window
// mapping computed once, snake parameters staged per chunk, cp.async weight ring with one
// __syncthreads per 16-channel chunk, and split-K partials reduced by the last block to arrive
// per tile (self-resetting counters) instead of a memset + output atomics. The per-launch cost
// is dominated by prologue/epilogue latency, so the grid is kept within one resident wave.
// Footprint (<= 168 regs x 128 threads, <= 41 KB shared) leaves room beside a resident
// MagpieTTS persistent-kernel block so the codec keeps overlapping the decoder path.
constexpr int CF_THREADS = 128;
constexpr int CF_BK = 16;
constexpr int CF_BN = 32;
constexpr int CF_LDW = 24;
constexpr int CF_LDB = 24;
constexpr int CF_MAX_K = 11;
constexpr int CF_MAX_WIN = 64 + 10 * 5;
constexpr int CF_PF = 16;  // window elements per thread: CF_BK * 128 / 128
constexpr int CF_STAGES = 2;

struct conv1d_fused_params {
    const half* activated;  // optional [group][cache_len+T][cin_pad], prepared once
    const float* x;
    const float* cache;
    const half* w;
    const float* bias;
    const float* alpha;
    const float* inv_b;
    float* y;
    float* partials;        // [splits][tiles][BM*BN] scratch when splits > 1
    int* counters;          // [tiles] arrival counters, zero between launches
    const float* residual;  // optional [cout (x groups)][T] added to the output
    long xs, cs, ys, rs;
    int T, cache_len, t_out, cin, cin_pad, cout, cout_pad, K, d, snake_ch;
    int chunks_per_split, n_chunks, splits;
    float slope;
    // grouped problems (blockIdx.y = group * tiles_n + cout tile): per-group kernel/dilation,
    // weight offset (halves) and channel bases; cache_len is the largest pad, each group reads
    // the last (K_g-1)*d_g cache columns.
    int groups, tiles_n, shared_input, residual_shared;
    int Kg[3], dg[3];
    long w_off[3];
};

__device__ __forceinline__ void
cp_async16(void* smem, const void* gmem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void
cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void
cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void
mma_16816(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Pack and activate once per element, instead of once per output-channel tile.
__global__ void
conv1d_activate_pack(conv1d_fused_params p, half* dst) {
    const int ci = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int grp = blockIdx.z;
    if (ci >= p.cin_pad)
        return;
    float v = 0.0f;
    if (ci < p.cin) {
        const int cb = (p.shared_input ? 0 : grp * p.cin) + ci;
        v = t < p.cache_len ? p.cache[(size_t)cb * p.cs + t]
                            : p.x[(size_t)cb * p.xs + t - p.cache_len];
        if (p.alpha) {
            if (ci < p.snake_ch) {
                const float sn = __sinf(p.alpha[grp * p.snake_ch + ci] * v);
                v = v + sn * sn * p.inv_b[grp * p.snake_ch + ci];
            } else {
                v = v > 0.f ? v : v * p.slope;
            }
        }
    }
    dst[((size_t)grp * (p.cache_len + p.T) + t) * p.cin_pad + ci] = __float2half(v);
}

constexpr int CF_MAX_REGS = 168;
// __maxnreg__ is a CUDA 12.4+ toolkit macro; older toolkits and HIP get plain launch bounds.
#if defined(__maxnreg__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define CF_LAUNCH_BOUNDS __maxnreg__(CF_MAX_REGS)
#else
#define CF_LAUNCH_BOUNDS __launch_bounds__(CF_THREADS)
#endif

template <int BM, bool PACKED = false>
// 128 threads x <= 168 registers (21.5K) fit beside a resident MagpieTTS persistent kernel block
// (168 x 256 = 43K) in the 64K-register file, so codec blocks co-schedule instead of serializing.
__global__ void CF_LAUNCH_BOUNDS
conv1d_fused_kernel(const conv1d_fused_params p) {
#if defined(GGML_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800)
    GGML_UNUSED(p);
    NEMO_NO_DEVICE_CODE;  // unreachable: conv1d_fused_supports() requires Ampere code
#else
    constexpr int WARPS_M = 2;  // 4 warps: 2x2 (BM 64: 32x16 warp tiles; BM 32: 16x16)
    constexpr int WARPS_N = 4 / WARPS_M;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = CF_BN / WARPS_N;
    constexpr int FM = WM / 16;
    constexpr int FN = WN / 8;
    constexpr int LDC = CF_BN + 4;
    const int grp = p.groups > 1 ? (int)blockIdx.y / p.tiles_n : 0;
    const int K = p.groups > 1 ? p.Kg[grp] : p.K;
    const int dil = p.groups > 1 ? p.dg[grp] : p.d;
    const half* wg = p.w + (p.groups > 1 ? p.w_off[grp] : 0);
    const int pad_g = (K - 1) * dil;             // cache columns this group needs
    const int cache_col0 = p.cache_len - pad_g;  // ... the last ones of the shared cache
    const int cin_base = p.shared_input ? 0 : grp * p.cin;
    const int cout_base = grp * p.cout;
    extern __shared__ __align__(16) half cf_dyn[];
    const int B_CHUNK = K * CF_BN * CF_LDB;
    const int win = BM + (K - 1) * dil;
    const int W_CHUNK = win * CF_LDW;
    half* s_b = cf_dyn;
    half* s_win = cf_dyn + CF_STAGES * B_CHUNK;
    float* s_c = reinterpret_cast<float*>(cf_dyn);
    __shared__ int s_last;
    __shared__ float s_alpha[2][CF_BK],
        s_invb[2][CF_BK];  // snake params of the chunk in each window buffer

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WARPS_M;
    const int wn = warp / WARPS_M;
    const int t0 = blockIdx.x * BM;
    const int co0 = (p.groups > 1 ? (int)blockIdx.y % p.tiles_n : (int)blockIdx.y) * CF_BN;
    const int total_in = pad_g + p.T;
    const int c_begin = blockIdx.z * p.chunks_per_split;
    const int c_end = min(p.n_chunks, c_begin + p.chunks_per_split);
    const int n_iter = c_end - c_begin;

    float acc[FM][FN][4];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

    // Window mapping of this thread's elements, computed once: element e = tid + i*128 of the
    // [CF_BK][win] chunk window is channel j = e / win at window position u = e % win; the
    // global time is g = t0 + u (cache rows first, then x). Packed as (j << 16) | u, 0xffff = none.
    unsigned map[CF_PF];
#pragma unroll
    for (int i = 0; i < CF_PF; ++i) {
        const int e = tid + i * CF_THREADS;
        unsigned m = 0xffffffffu;
        if (e < CF_BK * win) {
            const int j = e / win;
            const int u = e - j * win;
            if (t0 + u < total_in)
                m = ((unsigned)j << 16) | (unsigned)u;
        }
        map[i] = m;
    }

    auto stage_b = [&](int c, int slot) {
        if (c < c_end) {
            const int ci0 = c * CF_BK;
            half* dst = s_b + slot * B_CHUNK;
            for (int e = tid; e < K * CF_BN * 2; e += CF_THREADS) {
                const int row = e >> 1;
                const int piece = e & 1;
                const int k = row / CF_BN;
                const int n = row - k * CF_BN;
                const int co = co0 + n;
                half* d = dst + (k * CF_BN + n) * CF_LDB + piece * 8;
                if (co < p.cout_pad) {
                    cp_async16(d, wg + ((size_t)k * p.cout_pad + co) * p.cin_pad + ci0 + piece * 8);
                } else {
                    *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        cp_async_commit();
    };
    auto fetch_window = [&](int c, float (&pf)[CF_PF]) {
        const int ci0 = c * CF_BK;
#pragma unroll
        for (int i = 0; i < CF_PF; ++i) {
            float v = 0.0f;
            const unsigned m = map[i];
            if (c < c_end && m != 0xffffffffu) {
                const int ci = ci0 + (int)(m >> 16);
                const int g = t0 + (int)(m & 0xffffu);
                if (ci < p.cin) {
                    v = g < pad_g ? p.cache[(size_t)(cin_base + ci) * p.cs + cache_col0 + g]
                                  : p.x[(size_t)(cin_base + ci) * p.xs + (g - pad_g)];
                }
            }
            pf[i] = v;
        }
    };
    auto stage_act = [&](int c, int buf) {
        if (tid < CF_BK && p.alpha) {
            const int ci = c * CF_BK + tid;
            const bool ok = c < c_end && ci < p.snake_ch;
            s_alpha[buf][tid] = ok ? p.alpha[grp * p.snake_ch + ci] : 0.0f;
            s_invb[buf][tid] = ok ? p.inv_b[grp * p.snake_ch + ci] : 0.0f;
        }
    };
    auto store_window = [&](int c, const float (&pf)[CF_PF], int buf) {
        const int ci0 = c * CF_BK;
        half* dst = s_win + buf * W_CHUNK;
#pragma unroll
        for (int i = 0; i < CF_PF; ++i) {
            const unsigned m = map[i];
            if (m != 0xffffffffu) {
                const int j = (int)(m >> 16);
                const int u = (int)(m & 0xffffu);
                const int ci = ci0 + j;
                float v = pf[i];
                if (p.alpha && ci < p.cin) {
                    if (ci < p.snake_ch) {
                        const float sn = __sinf(s_alpha[buf][j] * v);
                        v = v + sn * sn * s_invb[buf][j];
                    } else {
                        v = v > 0.0f ? v : v * p.slope;
                    }
                }
                dst[u * CF_LDW + j] = __float2half(v);
            }
        }
        // window positions past total_in (never mapped) must read as zero: only the last time tile
        if (t0 + win > total_in) {
            for (int e = tid; e < CF_BK * win; e += CF_THREADS) {
                const int j = e / win;
                const int u = e - j * win;
                if (t0 + u >= total_in)
                    dst[u * CF_LDW + j] = __float2half(0.0f);
            }
        }
    };
    auto stage_packed = [&](int c, int buf) {
        if (c < c_end) {
            for (int e = tid; e < win * 2; e += CF_THREADS) {
                const int u = e >> 1, seg = e & 1;
                half* dst = s_win + buf * W_CHUNK + u * CF_LDW + seg * 8;
                const int t = cache_col0 + t0 + u;
                if (t < p.cache_len + p.T) {
                    const half* src = p.activated +
                                      ((size_t)grp * (p.cache_len + p.T) + t) * p.cin_pad +
                                      c * CF_BK + seg * 8;
                    cp_async16(dst, src);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        cp_async_commit();
    };
    float pf0[CF_PF], pf1[CF_PF];
    for (int q = 0; q < CF_STAGES - 1; ++q) stage_b(c_begin + q, q);
    if constexpr (PACKED) {
        stage_packed(c_begin, 0);
    } else {
        fetch_window(c_begin + 0, pf0);
        fetch_window(c_begin + 1, pf1);
        stage_act(c_begin + 0, 0);
        stage_act(c_begin + 1, 1);
    }
    __syncthreads();

    const int a_row = lane >> 2;
    const int a_col = (lane & 3) * 2;
    for (int it = 0; it < n_iter; ++it) {
        const int c = c_begin + it;
        const int slot = it % CF_STAGES;
        const int wbuf = it & 1;
        if constexpr (!PACKED) {
            if (it & 1)
                store_window(c, pf1, wbuf);
            else
                store_window(c, pf0, wbuf);
        }
        cp_async_wait<CF_STAGES - 2>();
        __syncthreads();
        stage_b(c + CF_STAGES - 1, (it + CF_STAGES - 1) % CF_STAGES);
        if constexpr (PACKED) {
            stage_packed(c + 1, wbuf ^ 1);
        } else {
            if (it & 1)
                fetch_window(c + 2, pf1);
            else
                fetch_window(c + 2, pf0);
            stage_act(c + 2, wbuf);
        }  // chunk it's params were consumed by store_window above (before the sync)
        const half* bcur = s_b + slot * B_CHUNK;
        const half* wcur = s_win + wbuf * W_CHUNK;
        for (int k = 0; k < K; ++k) {
            const int shift = k * dil;  // per-group dilation (grouped problems)
            unsigned bfrag[FN][2];
#pragma unroll
            for (int j = 0; j < FN; ++j) {
                const half* brow = bcur + (k * CF_BN + wn * WN + j * 8 + a_row) * CF_LDB + a_col;
                bfrag[j][0] = *reinterpret_cast<const unsigned*>(brow);
                bfrag[j][1] = *reinterpret_cast<const unsigned*>(brow + 8);
            }
#pragma unroll
            for (int i = 0; i < FM; ++i) {
                const half* arow = wcur + (shift + wm * WM + i * 16 + a_row) * CF_LDW + a_col;
                unsigned afrag[4];
                afrag[0] = *reinterpret_cast<const unsigned*>(arow);
                afrag[1] = *reinterpret_cast<const unsigned*>(arow + 8 * CF_LDW);
                afrag[2] = *reinterpret_cast<const unsigned*>(arow + 8);
                afrag[3] = *reinterpret_cast<const unsigned*>(arow + 8 * CF_LDW + 8);
#pragma unroll
                for (int j = 0; j < FN; ++j) mma_16816(acc[i][j], afrag, bfrag[j]);
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();
    // accumulators -> shared [t][co]
#pragma unroll
    for (int i = 0; i < FM; ++i) {
#pragma unroll
        for (int j = 0; j < FN; ++j) {
            const int m = wm * WM + i * 16 + a_row;
            const int n = wn * WN + j * 8 + a_col;
            s_c[m * LDC + n] = acc[i][j][0];
            s_c[m * LDC + n + 1] = acc[i][j][1];
            s_c[(m + 8) * LDC + n] = acc[i][j][2];
            s_c[(m + 8) * LDC + n + 1] = acc[i][j][3];
        }
    }
    __syncthreads();
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    const int tiles = gridDim.x * gridDim.y;
    if (p.splits > 1) {
        // partial tile -> scratch; the last block to arrive for this tile reduces
        float* part = p.partials + ((size_t)blockIdx.z * tiles + tile) * (BM * CF_BN);
        for (int e = tid; e < BM * CF_BN; e += CF_THREADS) {
            const int n = e / BM, m = e - n * BM;
            part[e] = s_c[m * LDC + n];
        }
        __threadfence();
        __syncthreads();
        if (tid == 0)
            s_last = (atomicAdd(p.counters + tile, 1) == p.splits - 1) ? 1 : 0;
        __syncthreads();
        if (!s_last)
            return;
        __threadfence();
        for (int e = tid; e < BM * CF_BN; e += CF_THREADS) {
            const int n = e / BM, m = e - n * BM;
            const int t = t0 + m, co = co0 + n;
            if (t < p.t_out && co < p.cout) {
                float v = p.bias ? p.bias[cout_base + co] : 0.0f;
                for (int z = 0; z < p.splits; ++z)
                    v += p.partials[((size_t)z * tiles + tile) * (BM * CF_BN) + e];
                if (p.residual)
                    v += p.residual[(size_t)((p.residual_shared ? 0 : cout_base) + co) * p.rs + t];
                p.y[(size_t)(cout_base + co) * p.ys + t] = v;
            }
        }
        if (tid == 0)
            p.counters[tile] = 0;  // ready for the next launch
    } else {
        for (int e = tid; e < BM * CF_BN; e += CF_THREADS) {
            const int n = e / BM, m = e - n * BM;
            const int t = t0 + m, co = co0 + n;
            if (t < p.t_out && co < p.cout) {
                float v = s_c[m * LDC + n] + (p.bias ? p.bias[cout_base + co] : 0.0f);
                if (p.residual)
                    v += p.residual[(size_t)((p.residual_shared ? 0 : cout_base) + co) * p.rs + t];
                p.y[(size_t)(cout_base + co) * p.ys + t] = v;
            }
        }
    }
#endif
}

// launch geometry shared by the bench and the ggml op
struct geometry {
    int BM, tiles_m, tiles_n, splits, chunks_per_split;
    size_t smem, partial_floats;
};
static inline geometry
plan(const conv1d_fused_params& p) {
    geometry g{};
    const int n_chunks = p.cin_pad / CF_BK;
    g.BM = p.t_out >= 64 ? 64 : 32;
    g.tiles_m = (p.t_out + g.BM - 1) / g.BM;
    g.tiles_n = ((p.cout + CF_BN - 1) / CF_BN) * (p.groups > 1 ? p.groups : 1);
    const int tiles = g.tiles_m * g.tiles_n;
    // Split the channel chunks across blocks up to one resident wave (~128 blocks). With a
    // MagpieTTS persistent kernel resident on every SM only one codec block fits per SM, so extra
    // waves cost more than longer per-block chains (measured: a waves x chain cost model chose more
    // splits for the grouped launches and lost 4% end to end).
    int splits = 1;
    if (tiles < 128)
        splits = min(n_chunks, max(1, 128 / tiles));
    g.splits = splits;
    g.chunks_per_split = (n_chunks + splits - 1) / splits;
    int kmax = p.K, padmax = (p.K - 1) * p.d;
    for (int i = 0; i < (p.groups > 1 ? p.groups : 0); ++i) {
        kmax = p.Kg[i] > kmax ? p.Kg[i] : kmax;
        padmax = (p.Kg[i] - 1) * p.dg[i] > padmax ? (p.Kg[i] - 1) * p.dg[i] : padmax;
    }
    const int win = g.BM + padmax;
    g.smem = (size_t)(CF_STAGES * kmax * CF_BN * CF_LDB + 2 * win * CF_LDW) * sizeof(half);
    if (g.smem < (size_t)g.BM * (CF_BN + 4) * sizeof(float))
        g.smem = (size_t)g.BM * (CF_BN + 4) * sizeof(float);
    g.partial_floats = splits > 1 ? (size_t)splits * tiles * g.BM * CF_BN : 0;
    return g;
}

}  // namespace

namespace nemo_speech::kernels {

bool
conv1d_fused_supports(const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    (void)device;
    // mma.sync m16n8k16 + cp.async: needs an NVIDIA sm_80+ device running sm_80+ device code
    // (a 75-virtual-only build JIT-compiled on Ampere gets the pre-Ampere stub).
    if (!NEMO_CUDA_CC_IS_NVIDIA(cc) || highest_compiled_arch < NEMO_CUDA_CC_AMPERE)
        return false;
    const ggml_tensor* x = op->src[0];
    const ggml_tensor* w = op->src[1];
    const ggml_tensor* cache = op->src[3];
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F16 || op->type != GGML_TYPE_F32)
        return false;
    if (x->nb[0] != sizeof(float) || (cache && cache->nb[0] != sizeof(float)))
        return false;
    if (!ggml_is_contiguous(w))
        return false;
    Conv1dFusedParams prm{};
    std::memcpy(&prm, ggml_custom_op_ext_params(op), sizeof(prm));
    const int groups = prm.groups > 1 ? prm.groups : 1;
    for (int i = 0; i < groups; ++i) {
        if (prm.kernels[i] < 1 || prm.kernels[i] > CF_MAX_K ||
            64 + (prm.kernels[i] - 1) * prm.dilations[i] > CF_MAX_WIN)
            return false;
    }
    if (groups > 1) {
        if ((w->ne[0] % 16) != 0)
            return false;
    } else {
        if ((w->ne[0] % 16) != 0 || (w->ne[1] % 16) != 0)
            return false;
    }
    const ggml_tensor* residual = op->src[6];
    if (residual && (residual->type != GGML_TYPE_F32 || residual->nb[0] != sizeof(float)))
        return false;
    return true;
}

// Split-K scratch: partial tiles plus arrival counters, one allocation per CUDA stream.
constexpr size_t CF_SCRATCH_FLOATS = 1u << 20;  // 4 MB of partials
constexpr int CF_MAX_TILES = 4096;
struct conv1d_fused_scratch {
    float* partials = nullptr;
    int* counters = nullptr;
    bool kernels_ready = false;
};
static conv1d_fused_scratch&
conv1d_fused_get_scratch(int device, cudaStream_t stream) {
    // Never destroyed: at unload they would go before the registration that routes calls here.
    static std::mutex& mutex = *new std::mutex;
    static auto& scratch = *new std::map<std::pair<int, cudaStream_t>, conv1d_fused_scratch>;
    std::lock_guard<std::mutex> lock(mutex);
    conv1d_fused_scratch& sc = scratch[{device, stream}];
    if (!sc.kernels_ready) {
        NEMO_CUDA_CHECK(cudaFuncSetAttribute(
            conv1d_fused_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
        NEMO_CUDA_CHECK(cudaFuncSetAttribute(
            conv1d_fused_kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
        NEMO_CUDA_CHECK(cudaFuncSetAttribute(
            conv1d_fused_kernel<64, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
        NEMO_CUDA_CHECK(cudaFuncSetAttribute(
            conv1d_fused_kernel<32, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
        sc.kernels_ready = true;
    }
    if (!sc.partials) {
        // Not while the stream is capturing: the zero-fill below would only be recorded, and lost
        // with a capture that is discarded. That call runs unsplit.
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
            capture != cudaStreamCaptureStatusNone) {
            (void)cudaGetLastError();
            return sc;
        }
        // Out of memory leaves the stream without scratch: its convolutions run unsplit, and a
        // later call tries again.
        if (cudaMalloc(&sc.partials, CF_SCRATCH_FLOATS * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&sc.counters, CF_MAX_TILES * sizeof(int)) != cudaSuccess) {
            (void)cudaGetLastError();
            if (sc.partials) {
                NEMO_CUDA_CHECK(cudaFree(sc.partials));
            }
            sc.partials = nullptr;
            sc.counters = nullptr;
            return sc;
        }
        // On the stream that uses them: a cudaMemset on the legacy default stream is not ordered
        // against ggml's non-blocking streams, so a first launch on a busy GPU could read the
        // counters before they were zeroed.
        NEMO_CUDA_CHECK(cudaMemsetAsync(sc.counters, 0, CF_MAX_TILES * sizeof(int), stream));
    }
    return sc;
}

void
conv1d_fused_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    const ggml_tensor* x = dst->src[0];
    const ggml_tensor* w = dst->src[1];
    const ggml_tensor* bias = dst->src[2];
    const ggml_tensor* cache = dst->src[3];
    const ggml_tensor* alpha = dst->src[4];
    const ggml_tensor* inv_b = dst->src[5];
    Conv1dFusedParams prm{};
    std::memcpy(&prm, ggml_custom_op_ext_params(dst), sizeof(prm));

    conv1d_fused_params p{};
    p.x = (const float*)x->data;
    p.cache = cache ? (const float*)cache->data : nullptr;
    p.w = (const half*)w->data;
    p.bias = bias ? (const float*)bias->data : nullptr;
    p.alpha = (prm.has_alpha && alpha) ? (const float*)alpha->data : nullptr;
    p.inv_b = (prm.has_alpha && inv_b) ? (const float*)inv_b->data : nullptr;
    p.y = (float*)dst->data;
    p.xs = (long)(x->nb[1] / sizeof(float));
    p.cs = cache ? (long)(cache->nb[1] / sizeof(float)) : 0;
    p.ys = (long)(dst->nb[1] / sizeof(float));
    p.T = (int)x->ne[0];
    p.cache_len = cache ? (int)cache->ne[0] : 0;
    p.t_out = (int)dst->ne[0];
    p.cin = (int)x->ne[1];
    p.cin_pad = (int)w->ne[0];
    p.cout = (int)dst->ne[1];
    p.cout_pad = (int)w->ne[1];
    p.K = prm.kernels[0];
    p.d = prm.dilations[0];
    p.snake_ch = prm.snake_channels;
    p.slope = prm.slope;
    p.groups = prm.groups > 1 ? prm.groups : 1;
    if (p.groups > 1) {
        p.shared_input = prm.shared_input;
        p.residual_shared = prm.residual_shared;
        p.cout = prm.cout;
        p.cin = p.shared_input ? (int)x->ne[1] : (int)x->ne[1] / p.groups;
        p.cin_pad = (int)w->ne[0];
        p.cout_pad = (p.cout + 15) / 16 * 16;
        p.Kg[0] = prm.kernels[0];
        p.Kg[1] = prm.kernels[1];
        p.Kg[2] = prm.kernels[2];
        p.dg[0] = prm.dilations[0];
        p.dg[1] = prm.dilations[1];
        p.dg[2] = prm.dilations[2];
        long off = 0;
        for (int i = 0; i < p.groups; ++i) {
            p.w_off[i] = off;
            off += (long)p.Kg[i] * p.cout_pad * p.cin_pad;
        }
        GGML_ASSERT(off == ggml_nelements(w));
        GGML_ASSERT(p.cache_len == prm.max_pad);
        p.tiles_n = (p.cout + CF_BN - 1) / CF_BN;
    } else {
        p.Kg[0] = p.K;
        p.dg[0] = p.d;
        p.w_off[0] = 0;
        p.tiles_n = (p.cout + CF_BN - 1) / CF_BN;
    }
    const ggml_tensor* residual = dst->src[6];
    p.residual = residual ? (const float*)residual->data : nullptr;
    p.rs = residual ? (long)(residual->nb[1] / sizeof(float)) : 0;
    p.n_chunks = p.cin_pad / CF_BK;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    geometry g = plan(p);
    conv1d_fused_scratch& sc = conv1d_fused_get_scratch(ctx->device, stream);
    if (!sc.partials || g.partial_floats > CF_SCRATCH_FLOATS ||
        g.tiles_m * g.tiles_n > CF_MAX_TILES) {
        g.splits = 1;
        g.chunks_per_split = p.n_chunks;
        g.partial_floats = 0;
    }
    p.splits = g.splits;
    p.chunks_per_split = g.chunks_per_split;
    p.partials = sc.partials;
    p.counters = sc.counters;
    dim3 grid(g.tiles_m, g.tiles_n, g.splits);
    // Grouped convolutions read a packed, activated copy of the input. Without memory for it the
    // unpacked kernel computes the same convolution.
    PoolAlloc<half> activated(ctx);
    if (p.groups > 1 && p.tiles_n > 1 && p.cache_len + p.T <= 65535 &&
        activated.try_alloc((size_t)p.groups * (p.cache_len + p.T) * p.cin_pad) != nullptr) {
        p.activated = activated.get();
        conv1d_activate_pack<<<
            dim3((p.cin_pad + 127) / 128, p.cache_len + p.T, p.groups), 128, 0, stream>>>(
            p, activated.get());
        if (g.BM == 64)
            conv1d_fused_kernel<64, true><<<grid, CF_THREADS, g.smem, stream>>>(p);
        else
            conv1d_fused_kernel<32, true><<<grid, CF_THREADS, g.smem, stream>>>(p);
    } else {
        if (g.BM == 64)
            conv1d_fused_kernel<64><<<grid, CF_THREADS, g.smem, stream>>>(p);
        else
            conv1d_fused_kernel<32><<<grid, CF_THREADS, g.smem, stream>>>(p);
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

}  // namespace nemo_speech::kernels
