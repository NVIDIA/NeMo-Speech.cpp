// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cstring>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>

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

// Streaming state in a slot arena (the batched NanoCodec decoder): stream b reads its history from
// arena row crow[b] and the op writes the next history to row wrow[b] (a different row: the
// decoder alternates each slot between two rows), so no gather or scatter runs around the op.
__device__ __forceinline__ long
cf_row(const int* crow, int b) {
    return crow ? crow[b] : b;
}

struct cf_state_wb {
    float* arena = nullptr;  // nullptr: no write-back from this launch
    const float* x = nullptr;
    const int* crow = nullptr;  // rows read (the current history)
    const int* wrow = nullptr;  // rows written (the next history)
    long xs = 0, xb = 0, cb = 0;
    int len = 0, C = 0, T = 0, batch = 0;
};

// Next history of every stream: the last len columns of [history | x]. Spread over every thread of
// the launch; reads row crow[b] and writes row wrow[b], which nothing in the op reads.
__device__ __forceinline__ void
cf_state_writeback(const cf_state_wb& wb) {
    if (!wb.arena)
        return;
    const long threads = (long)blockDim.x * blockDim.y * blockDim.z;
    const long block = blockIdx.x + (long)gridDim.x * (blockIdx.y + (long)gridDim.y * blockIdx.z);
    const long stride = (long)gridDim.x * gridDim.y * gridDim.z * threads;
    const long per = (long)wb.len * wb.C;
    const long total = per * wb.batch;
    for (long i = block * threads + threadIdx.x + blockDim.x * (threadIdx.y + (long)blockDim.y *
                                                                                  threadIdx.z);
         i < total; i += stride) {
        const int b = (int)(i / per);
        const long r = i - b * per;
        const int c = (int)(r / wb.len);
        const int t = (int)(r - (long)c * wb.len);
        const int col = wb.T - wb.len + t;  // column of x; negative: still in the history
        const float v = col >= 0 ? wb.x[b * wb.xb + c * wb.xs + col]
                                 : wb.arena[wb.crow[b] * wb.cb + (long)c * wb.len + wb.T + t];
        wb.arena[wb.wrow[b] * wb.cb + (long)c * wb.len + t] = v;
    }
}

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
    // batch (ne[2]) of independent streams sharing the weights: blockIdx.y = b * y_tiles + tile y
    // (pack: blockIdx.z = b * groups + group); per-stream strides of x, cache, y and residual
    int batch, y_tiles;
    long xb, cb, yb, rb;
    // multi-stream tiles (MULTI kernels): a tile's BM rows hold spt streams' t_out positions back
    // to back (blockIdx.x = group of spt streams, blockIdx.y = cout tile); each stream's input
    // window of win_s = pad + t_out rows is staged consecutively, so one weight chunk in shared
    // memory serves spt streams instead of one stream with mostly padding rows
    int spt;
    const int* crow;  // slot arena: stream b's history is cache row crow[b] (nullptr: row b)
    cf_state_wb wb;   // slot arena: the next histories, written by the op's first launch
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
    cf_state_writeback(p.wb);
    const int ci = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int bg = blockIdx.z;  // b * groups + group
    const int grp = bg % p.groups;
    const int bat = bg / p.groups;
    if (ci >= p.cin_pad)
        return;
    float v = 0.0f;
    if (ci < p.cin) {
        const int cb = (p.shared_input ? 0 : grp * p.cin) + ci;
        v = t < p.cache_len ? p.cache[(size_t)cf_row(p.crow, bat) * p.cb + (size_t)cb * p.cs + t]
                            : p.x[(size_t)bat * p.xb + (size_t)cb * p.xs + t - p.cache_len];
        if (p.alpha) {
            if (ci < p.snake_ch) {
                const float sn = __sinf(p.alpha[grp * p.snake_ch + ci] * v);
                v = v + sn * sn * p.inv_b[grp * p.snake_ch + ci];
            } else {
                v = v > 0.f ? v : v * p.slope;
            }
        }
    }
    dst[((size_t)bg * (p.cache_len + p.T) + t) * p.cin_pad + ci] = __float2half(v);
}

constexpr int CF_MAX_REGS = 168;
// __maxnreg__ is a CUDA 12.4+ toolkit macro; older toolkits and HIP get plain launch bounds.
#if defined(__maxnreg__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define CF_LAUNCH_BOUNDS __maxnreg__(CF_MAX_REGS)
#else
#define CF_LAUNCH_BOUNDS __launch_bounds__(CF_THREADS)
#endif

template <int BM, bool PACKED = false, bool MULTI = false>
// 128 threads x <= 168 registers (21.5K) fit beside a resident MagpieTTS persistent kernel block
// (168 x 256 = 43K) in the 64K-register file, so codec blocks co-schedule instead of serializing.
__global__ void CF_LAUNCH_BOUNDS
conv1d_fused_kernel(const conv1d_fused_params p) {
#if defined(GGML_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800)
    GGML_UNUSED(p);
    NEMO_NO_DEVICE_CODE;  // unreachable: conv1d_fused_supports() requires Ampere code
#else
    cf_state_writeback(p.wb);
    constexpr int WARPS_M = 2;  // 4 warps: 2x2 (BM 64: 32x16 warp tiles; BM 32: 16x16)
    constexpr int WARPS_N = 4 / WARPS_M;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = CF_BN / WARPS_N;
    constexpr int FM = WM / 16;
    constexpr int FN = WN / 8;
    constexpr int LDC = CF_BN + 4;
    // MULTI: streams bat0 .. bat0 + spt - 1 share the tile; else one stream per tile
    const int bat = MULTI ? 0 : (int)blockIdx.y / p.y_tiles;
    const int by = MULTI ? (int)blockIdx.y : (int)blockIdx.y - bat * p.y_tiles;
    const int spt = MULTI ? p.spt : 1;
    const int bat0 = MULTI ? (int)blockIdx.x * spt : bat;
    const float* px = p.x + (size_t)bat * p.xb;
    const float* pcache = p.cache ? p.cache + (size_t)cf_row(p.crow, bat) * p.cb : nullptr;
    float* py = p.y + (size_t)bat * p.yb;
    const float* pres = p.residual ? p.residual + (size_t)bat * p.rb : nullptr;
    const half* pact = p.activated
                           ? p.activated + (size_t)bat * p.groups * (p.cache_len + p.T) * p.cin_pad
                           : nullptr;
    const int grp = p.groups > 1 ? by / p.tiles_n : 0;
    const int K = p.groups > 1 ? p.Kg[grp] : p.K;
    const int dil = p.groups > 1 ? p.dg[grp] : p.d;
    const half* wg = p.w + (p.groups > 1 ? p.w_off[grp] : 0);
    const int pad_g = (K - 1) * dil;             // cache columns this group needs
    const int cache_col0 = p.cache_len - pad_g;  // ... the last ones of the shared cache
    const int cin_base = p.shared_input ? 0 : grp * p.cin;
    const int cout_base = grp * p.cout;
    extern __shared__ __align__(16) half cf_dyn[];
    const int B_CHUNK = K * CF_BN * CF_LDB;
    const int win_s = (K - 1) * dil + p.t_out;  // MULTI: one stream's window rows
    const int win = MULTI ? spt * win_s : BM + (K - 1) * dil;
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
    const int t0 = MULTI ? 0 : blockIdx.x * BM;
    const int co0 = (p.groups > 1 ? by % p.tiles_n : by) * CF_BN;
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
            if constexpr (MULTI) {
                // (j, stream s, position ul); bit 31: no input (zero) at a mapped position
                const int s = u / win_s;
                const int ul = u - s * win_s;
                m = ((unsigned)j << 16) | ((unsigned)s << 8) | (unsigned)ul;
                if (ul >= total_in || bat0 + s >= p.batch)
                    m |= 0x80000000u;
            } else {
                if (t0 + u < total_in)
                    m = ((unsigned)j << 16) | (unsigned)u;
            }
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
    };
    auto fetch_window = [&](int c, float(&pf)[CF_PF]) {
        const int ci0 = c * CF_BK;
#pragma unroll
        for (int i = 0; i < CF_PF; ++i) {
            float v = 0.0f;
            const unsigned m = map[i];
            if constexpr (MULTI) {
                if (c < c_end && !(m & 0x80000000u)) {
                    const int ci = ci0 + (int)((m >> 16) & 0x7fffu);
                    const int s = (int)((m >> 8) & 0xffu);
                    const int g = (int)(m & 0xffu);
                    if (ci < p.cin) {
                        const size_t b = (size_t)(bat0 + s);
                        v = g < pad_g
                                ? p.cache[(size_t)cf_row(p.crow, (int)b) * p.cb +
                                          (size_t)(cin_base + ci) * p.cs + cache_col0 + g]
                                : p.x[b * p.xb + (size_t)(cin_base + ci) * p.xs + (g - pad_g)];
                    }
                }
            } else if (c < c_end && m != 0xffffffffu) {
                const int ci = ci0 + (int)(m >> 16);
                const int g = t0 + (int)(m & 0xffffu);
                if (ci < p.cin) {
                    v = g < pad_g ? pcache[(size_t)(cin_base + ci) * p.cs + cache_col0 + g]
                                  : px[(size_t)(cin_base + ci) * p.xs + (g - pad_g)];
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
    auto store_window = [&](int c, const float(&pf)[CF_PF], int buf) {
        const int ci0 = c * CF_BK;
        half* dst = s_win + buf * W_CHUNK;
#pragma unroll
        for (int i = 0; i < CF_PF; ++i) {
            const unsigned m = map[i];
            if (m != 0xffffffffu) {
                int j, u;
                if constexpr (MULTI) {
                    j = (int)((m >> 16) & 0x7fffu);
                    u = (int)((m >> 8) & 0xffu) * win_s + (int)(m & 0xffu);
                } else {
                    j = (int)(m >> 16);
                    u = (int)(m & 0xffffu);
                }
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
        // (MULTI maps every position, writing zeros where there is no input)
        if (!MULTI && t0 + win > total_in) {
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
                int t, b = bat;
                if constexpr (MULTI) {
                    const int s = u / win_s;
                    t = cache_col0 + (u - s * win_s);
                    b = bat0 + s;
                } else {
                    t = cache_col0 + t0 + u;
                }
                if (t < p.cache_len + p.T && b < p.batch) {
                    const half* pa =
                        MULTI ? p.activated + (size_t)b * p.groups * (p.cache_len + p.T) * p.cin_pad
                              : pact;
                    const half* src = pa + ((size_t)grp * (p.cache_len + p.T) + t) * p.cin_pad +
                                      c * CF_BK + seg * 8;
                    cp_async16(dst, src);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
        }
    };
    float pf0[CF_PF], pf1[CF_PF];
    // One cp.async group per chunk: its weights (and, packed, its input window), CF_STAGES - 1
    // chunks ahead, so waiting for all but the newest CF_STAGES - 2 groups covers the chunk about
    // to be multiplied whatever the depth.
    for (int q = 0; q < CF_STAGES - 1; ++q) {
        stage_b(c_begin + q, q);
        if constexpr (PACKED)
            stage_packed(c_begin + q, q);
        cp_async_commit();
    }
    if constexpr (!PACKED) {
        fetch_window(c_begin + 0, pf0);
        fetch_window(c_begin + 1, pf1);
        stage_act(c_begin + 0, 0);
        stage_act(c_begin + 1, 1);
    }
    __syncthreads();

    const int a_row = lane >> 2;
    const int a_col = (lane & 3) * 2;
    // window row of each A fragment row (rows a_row and a_row + 8 of fragment i); MULTI maps a
    // tile row m to stream m / t_out at position m % t_out (rows past the streams read row 0)
    int arow_base[FM][2];
#pragma unroll
    for (int i = 0; i < FM; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = wm * WM + i * 16 + a_row + h * 8;
            if constexpr (MULTI) {
                arow_base[i][h] = r < spt * p.t_out ? (r / p.t_out) * win_s + r % p.t_out : 0;
            } else {
                arow_base[i][h] = r;
            }
        }
    }
    for (int it = 0; it < n_iter; ++it) {
        const int c = c_begin + it;
        const int slot = it % CF_STAGES;
        const int wbuf = PACKED ? slot : (it & 1);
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
            stage_packed(c + CF_STAGES - 1, (it + CF_STAGES - 1) % CF_STAGES);
        } else {
            if (it & 1)
                fetch_window(c + 2, pf1);
            else
                fetch_window(c + 2, pf0);
            stage_act(c + 2, wbuf);
        }  // chunk it's params were consumed by store_window above (before the sync)
        cp_async_commit();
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
                const half* arow0 = wcur + (shift + arow_base[i][0]) * CF_LDW + a_col;
                const half* arow1 = wcur + (shift + arow_base[i][1]) * CF_LDW + a_col;
                unsigned afrag[4];
                afrag[0] = *reinterpret_cast<const unsigned*>(arow0);
                afrag[1] = *reinterpret_cast<const unsigned*>(arow1);
                afrag[2] = *reinterpret_cast<const unsigned*>(arow0 + 8);
                afrag[3] = *reinterpret_cast<const unsigned*>(arow1 + 8);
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
            int t = t0 + m, b = bat;
            if constexpr (MULTI) {
                b = bat0 + m / p.t_out;
                t = m < spt * p.t_out ? m % p.t_out : p.t_out;
            }
            const int co = co0 + n;
            if (t < p.t_out && co < p.cout && b < p.batch) {
                float v = p.bias ? p.bias[cout_base + co] : 0.0f;
                for (int z = 0; z < p.splits; ++z)
                    v += p.partials[((size_t)z * tiles + tile) * (BM * CF_BN) + e];
                const float* rb =
                    MULTI ? (p.residual ? p.residual + (size_t)b * p.rb : nullptr) : pres;
                float* yb = MULTI ? p.y + (size_t)b * p.yb : py;
                if (p.residual)
                    v += rb[(size_t)((p.residual_shared ? 0 : cout_base) + co) * p.rs + t];
                yb[(size_t)(cout_base + co) * p.ys + t] = v;
            }
        }
        if (tid == 0)
            p.counters[tile] = 0;  // ready for the next launch
    } else {
        for (int e = tid; e < BM * CF_BN; e += CF_THREADS) {
            const int n = e / BM, m = e - n * BM;
            int t = t0 + m, b = bat;
            if constexpr (MULTI) {
                b = bat0 + m / p.t_out;
                t = m < spt * p.t_out ? m % p.t_out : p.t_out;
            }
            const int co = co0 + n;
            if (t < p.t_out && co < p.cout && b < p.batch) {
                float v = s_c[m * LDC + n] + (p.bias ? p.bias[cout_base + co] : 0.0f);
                const float* rb =
                    MULTI ? (p.residual ? p.residual + (size_t)b * p.rb : nullptr) : pres;
                float* yb = MULTI ? p.y + (size_t)b * p.yb : py;
                if (p.residual)
                    v += rb[(size_t)((p.residual_shared ? 0 : cout_base) + co) * p.rs + t];
                yb[(size_t)(cout_base + co) * p.ys + t] = v;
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
    g.smem = (size_t)(CF_STAGES * kmax * CF_BN * CF_LDB +
                      (CF_STAGES > 2 ? CF_STAGES : 2) * win * CF_LDW) *
             sizeof(half);
    if (g.smem < (size_t)g.BM * (CF_BN + 4) * sizeof(float))
        g.smem = (size_t)g.BM * (CF_BN + 4) * sizeof(float);
    g.partial_floats = splits > 1 ? (size_t)splits * tiles * g.BM * CF_BN : 0;
    return g;
}

// ---------------------------------------------------------------------------------------------
// v2 (grouped problems): the input is activated and transposed once into F16 rows
// act[stream][group][t][cin_pad]; the convolution is then a multistage implicit GEMM over
// (tap, 32-channel chunk) whose A tile for tap k is the packed input shifted by k * dilation,
// loaded straight from memory with cp.async (zero-fill past the streams / channels), ldmatrix
// fragments and mma.m16n8k16 (F16 in, F32 accumulate). Rows flatten (stream, t) over the batch,
// so short streams fill whole tiles.
namespace v2 {

constexpr int BK = 32;
constexpr int LDS = BK + 8;  // halves per shared row: 80 B stride, conflict-free ldmatrix
constexpr int STAGES = 3;

struct params {
    const half* act;    // [batch][groups][Tp][cin_pad]
    const half* w;      // the groups' [K_g][cout_pad][cin_pad] back to back
    const float* bias;  // [groups * cout]
    const float* residual;
    float* y;
    float* partials;
    int* counters;
    long ys, yb, rs, rb;
    int batch, groups, Tp, cin_pad, cout, cout_pad, t_out, max_pad, residual_shared;
    int Kg[3], dg[3];
    long w_off[3];
    int tiles_m, tiles_n, splits;
};

__device__ __forceinline__ void
cp_async16_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void
ldmatrix_x4(unsigned (&r)[4], const void* smem) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void
ldmatrix_x2(unsigned (&r)[2], const void* smem) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(a));
}

// Activate and transpose [cache | x] (channel rows, time contiguous) into act[b][g][t][cin_pad]
// through a 32 x 32 shared tile: coalesced reads along t, coalesced writes along channels.
__global__ void
pack_kernel(
    const float* x, const float* cache, const float* alpha, const float* inv_b, half* dst, int T,
    int max_pad, int cin, int cin_pad, int groups, int shared_input, long xs, long xb, long cs,
    long cb, int snake_ch, float slope, const int* crow, cf_state_wb wb) {
    cf_state_writeback(wb);
    __shared__ float tile[32][33];
    const int bg = blockIdx.z, b = bg / groups, g = bg - b * groups;
    const int Tp = max_pad + T;
    const int t0 = blockIdx.x * 32, c0 = blockIdx.y * 32;
    const int tx = threadIdx.x, ty = threadIdx.y;
    for (int j = ty; j < 32; j += 8) {
        const int c = c0 + j, t = t0 + tx;
        float v = 0.0f;
        if (c < cin && t < Tp) {
            const long src = (shared_input ? 0 : (long)g * cin) + c;
            v = t < max_pad ? cache[cf_row(crow, b) * cb + src * cs + t]
                            : x[(long)b * xb + src * xs + (t - max_pad)];
            if (alpha) {
                if (c < snake_ch) {
                    const float sn = __sinf(alpha[g * snake_ch + c] * v);
                    v = v + sn * sn * inv_b[g * snake_ch + c];
                } else {
                    v = v > 0.0f ? v : v * slope;
                }
            }
        }
        tile[j][tx] = v;
    }
    __syncthreads();
    for (int j = ty; j < 32; j += 8) {
        const int t = t0 + j, c = c0 + tx;
        if (t < Tp && c < cin_pad)
            dst[((long)bg * Tp + t) * cin_pad + c] = __float2half(tile[tx][j]);
    }
}

template <int BM, int BN, int WARPS_M, int WARPS_N>
__global__ void
__launch_bounds__(WARPS_M* WARPS_N * 32) conv_kernel(const params p) {
#if defined(GGML_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800)
    GGML_UNUSED(p);
    NEMO_NO_DEVICE_CODE;
#else
    constexpr int THREADS = WARPS_M * WARPS_N * 32;
    constexpr int WTM = BM / WARPS_M, WTN = BN / WARPS_N;
    constexpr int FM = WTM / 16, FN = WTN / 8;
    static_assert(FN % 2 == 0, "B fragments load in pairs");
    constexpr int A_CHUNKS = BM * (BK / 8), B_CHUNKS = BN * (BK / 8);
    constexpr int A_PER = (A_CHUNKS + THREADS - 1) / THREADS,
                  B_PER = (B_CHUNKS + THREADS - 1) / THREADS;
    extern __shared__ __align__(16) half v2_smem[];
    half* sA = v2_smem;                             // [STAGES][BM][LDS]
    half* sB = v2_smem + STAGES * BM * LDS;         // [STAGES][BN][LDS]
    float* sC = reinterpret_cast<float*>(v2_smem);  // epilogue [BN][BM + 4]
    __shared__ int s_last;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M;
    const int g = blockIdx.y / p.tiles_n, nt = blockIdx.y - g * p.tiles_n;
    const int K = p.Kg[g], dil = p.dg[g];
    const int col0 = p.max_pad - (K - 1) * dil;  // first packed row this group reads
    const int m0 = blockIdx.x * BM, n0 = nt * BN;
    const int M = p.batch * p.t_out;
    const int nck = (p.cin_pad + BK - 1) / BK;
    const int total = K * nck;
    const int per = (total + p.splits - 1) / p.splits;
    const int it0 = min(total, (int)blockIdx.z * per), it1 = min(total, it0 + per);
    const half* wg = p.w + p.w_off[g];

    // per-thread source rows (computed once): A rows map tile row m to (stream, t)
    const half* a_src[A_PER];
    int a_row[A_PER], a_ck[A_PER];
    bool a_ok[A_PER];
#pragma unroll
    for (int i = 0; i < A_PER; ++i) {
        const int idx = tid + i * THREADS;
        a_row[i] = idx / (BK / 8);
        a_ck[i] = idx % (BK / 8);
        const int m = m0 + a_row[i];
        a_ok[i] = idx < A_CHUNKS && m < M;
        const int s = a_ok[i] ? m / p.t_out : 0, t = a_ok[i] ? m - s * p.t_out : 0;
        a_src[i] = p.act + ((long)(s * p.groups + g) * p.Tp + col0 + t) * p.cin_pad + a_ck[i] * 8;
    }
    const half* b_src[B_PER];
    int b_row[B_PER], b_ck[B_PER];
    bool b_ok[B_PER];
#pragma unroll
    for (int i = 0; i < B_PER; ++i) {
        const int idx = tid + i * THREADS;
        b_row[i] = idx / (BK / 8);
        b_ck[i] = idx % (BK / 8);
        const int co = n0 + b_row[i];
        b_ok[i] = idx < B_CHUNKS && co < p.cout_pad;
        b_src[i] = wg + (long)(b_ok[i] ? co : 0) * p.cin_pad + b_ck[i] * 8;
    }
    auto load_stage = [&](int it, int slot) {
        if (it < it1) {
            const int tap = it / nck, c0 = (it - tap * nck) * BK;
            const long a_off = (long)tap * dil * p.cin_pad + c0;
            const long b_off = (long)tap * p.cout_pad * p.cin_pad + c0;
#pragma unroll
            for (int i = 0; i < A_PER; ++i) {
                if (tid + i * THREADS < A_CHUNKS) {
                    const bool ok = a_ok[i] && c0 + a_ck[i] * 8 < p.cin_pad;
                    cp_async16_zfill(
                        sA + (slot * BM + a_row[i]) * LDS + a_ck[i] * 8,
                        ok ? a_src[i] + a_off : p.act, ok);
                }
            }
#pragma unroll
            for (int i = 0; i < B_PER; ++i) {
                if (tid + i * THREADS < B_CHUNKS) {
                    const bool ok = b_ok[i] && c0 + b_ck[i] * 8 < p.cin_pad;
                    cp_async16_zfill(
                        sB + (slot * BN + b_row[i]) * LDS + b_ck[i] * 8,
                        ok ? b_src[i] + b_off : p.w, ok);
                }
            }
        }
        cp_async_commit();
    };

    float acc[FM][FN][4];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) load_stage(it0 + s, s);
    for (int it = it0; it < it1; ++it) {
        const int slot = (it - it0) % STAGES;
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        load_stage(it + STAGES - 1, (it - it0 + STAGES - 1) % STAGES);
        const half* a = sA + slot * BM * LDS;
        const half* b = sB + slot * BN * LDS;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            unsigned af[FM][4], bf[FN][2];
#pragma unroll
            for (int i = 0; i < FM; ++i)
                ldmatrix_x4(
                    af[i], a + (wm * WTM + i * 16 + (lane & 15)) * LDS + kk + (lane >> 4) * 8);
#pragma unroll
            for (int j = 0; j < FN; j += 2) {
                unsigned r4[4];
                // lanes 0-7: n 0-7 k0; 8-15: n 0-7 k8; 16-23: n 8-15 k0; 24-31: n 8-15 k8
                ldmatrix_x4(
                    r4, b + (wn * WTN + j * 8 + (lane & 7) + ((lane >> 4) << 3)) * LDS + kk +
                            ((lane >> 3) & 1) * 8);
                bf[j][0] = r4[0];
                bf[j][1] = r4[1];
                bf[j + 1][0] = r4[2];
                bf[j + 1][1] = r4[3];
            }
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int j = 0; j < FN; ++j) mma_16816(acc[i][j], af[i], bf[j]);
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    // accumulators -> shared [n][m] (time fastest, for coalesced output rows)
    constexpr int LDC = BM + 4;
    const int ar = lane >> 2, ac = (lane & 3) * 2;
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) {
            const int m = wm * WTM + i * 16 + ar, n = wn * WTN + j * 8 + ac;
            sC[n * LDC + m] = acc[i][j][0];
            sC[(n + 1) * LDC + m] = acc[i][j][1];
            sC[n * LDC + m + 8] = acc[i][j][2];
            sC[(n + 1) * LDC + m + 8] = acc[i][j][3];
        }
    __syncthreads();
    const int cout_base = g * p.cout;
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    const int tiles = gridDim.x * gridDim.y;
    auto store = [&](int n, int m, float v) {
        const int co = n0 + n, mm = m0 + m;
        if (co >= p.cout || mm >= M)
            return;
        const int s = mm / p.t_out, t = mm - s * p.t_out;
        v += p.bias ? p.bias[cout_base + co] : 0.0f;
        if (p.residual)
            v += p.residual
                     [(long)s * p.rb + (long)((p.residual_shared ? 0 : cout_base) + co) * p.rs + t];
        p.y[(long)s * p.yb + (long)(cout_base + co) * p.ys + t] = v;
    };
    if (p.splits > 1) {
        float* part = p.partials + ((long)blockIdx.z * tiles + tile) * (BM * BN);
        for (int e = tid; e < BM * BN; e += THREADS) {
            const int n = e / BM, m = e - n * BM;
            part[e] = sC[n * LDC + m];
        }
        __threadfence();
        __syncthreads();
        if (tid == 0)
            s_last = (atomicAdd(p.counters + tile, 1) == p.splits - 1) ? 1 : 0;
        __syncthreads();
        if (!s_last)
            return;
        __threadfence();
        for (int e = tid; e < BM * BN; e += THREADS) {
            const int n = e / BM, m = e - n * BM;
            float v = 0.0f;
            for (int z = 0; z < p.splits; ++z)
                v += p.partials[((long)z * tiles + tile) * (BM * BN) + e];
            store(n, m, v);
        }
        if (tid == 0)
            p.counters[tile] = 0;
    } else {
        for (int e = tid; e < BM * BN; e += THREADS) {
            const int n = e / BM, m = e - n * BM;
            store(n, m, sC[n * LDC + m]);
        }
    }
#endif
}

// v3 (streams of at least BM outputs): one stream per tile. Per 32-channel chunk the block reads
// its F32 input window [t0 - pad, t0 + BM) once (coalesced along t), activates it and stores it
// transposed to shared memory as F16; every tap reads that window at its shift, so no packed copy
// of the input goes through memory. Weights stream per (chunk, tap) through a cp.async ring.
constexpr int V3_WSTAGES = 3;
constexpr int V3_MAX_PAD = 64;

struct params3 {
    const float *x, *cache, *alpha, *inv_b;
    const half* w;
    const float *bias, *residual;
    float *y, *partials;
    int* counters;
    long xs, xb, cs, cb, ys, yb, rs, rb;
    int batch, groups, cin, cin_pad, cout, cout_pad, t_out, max_pad, snake_ch, shared_input,
        residual_shared;
    float slope;
    int Kg[3], dg[3];
    long w_off[3];
    int order[3];
    int tiles_t, tiles_n, splits;
    const int* crow;
    cf_state_wb wb;
};

template <int BM, int BN, int WARPS_M, int WARPS_N>
__global__ void
__launch_bounds__(WARPS_M* WARPS_N * 32) conv3_kernel(const params3 p) {
#if defined(GGML_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800)
    GGML_UNUSED(p);
    NEMO_NO_DEVICE_CODE;
#else
    cf_state_writeback(p.wb);
    constexpr int THREADS = WARPS_M * WARPS_N * 32;
    constexpr int WTM = BM / WARPS_M, WTN = BN / WARPS_N;
    constexpr int FM = WTM / 16, FN = WTN / 8;
    static_assert(FN % 2 == 0, "B fragments load in pairs");
    constexpr int WIN = BM + V3_MAX_PAD;                             // window rows (allocation)
    constexpr int PAIRS = (WIN * (BK / 2) + THREADS - 1) / THREADS;  // channel pairs per thread
    constexpr int B_CHUNKS = BN * (BK / 8);
    constexpr int B_PER = (B_CHUNKS + THREADS - 1) / THREADS;
    extern __shared__ __align__(16) half v3_smem[];
    half* sW = v3_smem;                  // [2][WIN][LDS] activated input windows
    half* sB = v3_smem + 2 * WIN * LDS;  // [V3_WSTAGES][BN][LDS] weights
    float* sC = reinterpret_cast<float*>(v3_smem);
    __shared__ int s_last;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp % WARPS_M, wn = warp / WARPS_M;
    // n tiles fastest: the blocks sharing an input window run back to back (L2 reuse)
    const int nt = blockIdx.x % p.tiles_n, mt = blockIdx.x / p.tiles_n;
    const int s = mt / p.tiles_t, t0 = (mt - s * p.tiles_t) * BM;
    // groups in descending work order (the host sorts them): the longest blocks start first
    const int g = p.order[blockIdx.y];
    const int K = p.Kg[g], dil = p.dg[g], pad = (K - 1) * dil;
    const int col0 = p.max_pad - pad;  // first [cache | x] column this group reads
    const int win = BM + pad;
    const int total_in = pad + p.t_out;  // window positions with input (relative to col0)
    const int n0 = nt * BN;
    const int nck = (p.cin_pad + BK - 1) / BK;
    const int per = (nck + p.splits - 1) / p.splits;
    const int c_begin = min(nck, (int)blockIdx.z * per), c_end = min(nck, c_begin + per);
    const int iters = (c_end - c_begin) * K;
    const half* wg = p.w + p.w_off[g];
    const long cin_base = p.shared_input ? 0 : (long)g * p.cin;
    const float* xsrc = p.x + (long)s * p.xb;
    const float* csrc = p.cache ? p.cache + cf_row(p.crow, s) * p.cb : nullptr;

    // window element pairs of this thread: (row u, channel pair jp) with u fastest (coalesced)
    float pf[PAIRS][2];
    auto fetch = [&](int c) {
        const int c0 = c * BK;
#pragma unroll
        for (int i = 0; i < PAIRS; ++i) {
            const int e = tid + i * THREADS;
            const int jp = e / win, u = e - jp * win;
            float v0 = 0.0f, v1 = 0.0f;
            if (c < c_end && jp < BK / 2 && t0 + u < total_in) {
                const int ci = c0 + jp * 2;
                const int col = col0 + t0 + u;  // column of [cache | x]
                if (ci < p.cin) {
                    const long ch = cin_base + ci;
                    v0 = col < p.max_pad ? csrc[ch * p.cs + col]
                                         : xsrc[ch * p.xs + (col - p.max_pad)];
                }
                if (ci + 1 < p.cin) {
                    const long ch = cin_base + ci + 1;
                    v1 = col < p.max_pad ? csrc[ch * p.cs + col]
                                         : xsrc[ch * p.xs + (col - p.max_pad)];
                }
            }
            pf[i][0] = v0;
            pf[i][1] = v1;
        }
    };
    auto store = [&](int c, int buf) {
        const int c0 = c * BK;
        half* dst = sW + buf * WIN * LDS;
#pragma unroll
        for (int i = 0; i < PAIRS; ++i) {
            const int e = tid + i * THREADS;
            const int jp = e / win, u = e - jp * win;
            if (jp < BK / 2) {
                float v[2] = {pf[i][0], pf[i][1]};
                if (p.alpha) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int ci = c0 + jp * 2 + h;
                        if (ci < p.snake_ch) {
                            const float sn = __sinf(__ldg(p.alpha + g * p.snake_ch + ci) * v[h]);
                            v[h] = v[h] + sn * sn * __ldg(p.inv_b + g * p.snake_ch + ci);
                        } else if (ci < p.cin) {
                            v[h] = v[h] > 0.0f ? v[h] : v[h] * p.slope;
                        }
                    }
                }
                *reinterpret_cast<half2*>(dst + u * LDS + jp * 2) = __floats2half2_rn(v[0], v[1]);
            }
        }
    };
    // weights of (chunk, tap) into ring slot
    const half* b_src[B_PER];
    int b_row[B_PER], b_ck[B_PER];
    bool b_ok[B_PER];
#pragma unroll
    for (int i = 0; i < B_PER; ++i) {
        const int idx = tid + i * THREADS;
        b_row[i] = idx / (BK / 8);
        b_ck[i] = idx % (BK / 8);
        const int co = n0 + b_row[i];
        b_ok[i] = idx < B_CHUNKS && co < p.cout_pad;
        b_src[i] = wg + (long)(b_ok[i] ? co : 0) * p.cin_pad + b_ck[i] * 8;
    }
    auto load_w = [&](int it, int slot) {
        if (it < iters) {
            const int c = c_begin + it / K, tap = it - (it / K) * K;
            const int c0 = c * BK;
            const long off = (long)tap * p.cout_pad * p.cin_pad + c0;
#pragma unroll
            for (int i = 0; i < B_PER; ++i) {
                if (tid + i * THREADS < B_CHUNKS) {
                    const bool ok = b_ok[i] && c0 + b_ck[i] * 8 < p.cin_pad;
                    cp_async16_zfill(
                        sB + (slot * BN + b_row[i]) * LDS + b_ck[i] * 8, ok ? b_src[i] + off : p.w,
                        ok);
                }
            }
        }
        cp_async_commit();
    };

    float acc[FM][FN][4];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

    if (iters > 0) {
        fetch(c_begin);
        store(c_begin, 0);
        fetch(c_begin + 1);
    }
#pragma unroll
    for (int q = 0; q < V3_WSTAGES - 1; ++q) load_w(q, q);
    for (int it = 0; it < iters; ++it) {
        const int ci = it / K, tap = it - ci * K;
        const int c = c_begin + ci;
        cp_async_wait<V3_WSTAGES - 2>();
        __syncthreads();
        load_w(it + V3_WSTAGES - 1, (it + V3_WSTAGES - 1) % V3_WSTAGES);
        const half* a = sW + (ci & 1) * WIN * LDS + tap * dil * LDS;
        const half* b = sB + (it % V3_WSTAGES) * BN * LDS;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            unsigned af[FM][4], bf[FN][2];
#pragma unroll
            for (int i = 0; i < FM; ++i)
                ldmatrix_x4(
                    af[i], a + (wm * WTM + i * 16 + (lane & 15)) * LDS + kk + (lane >> 4) * 8);
#pragma unroll
            for (int j = 0; j < FN; j += 2) {
                unsigned r4[4];
                ldmatrix_x4(
                    r4, b + (wn * WTN + j * 8 + (lane & 7) + ((lane >> 4) << 3)) * LDS + kk +
                            ((lane >> 3) & 1) * 8);
                bf[j][0] = r4[0];
                bf[j][1] = r4[1];
                bf[j + 1][0] = r4[2];
                bf[j + 1][1] = r4[3];
            }
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int j = 0; j < FN; ++j) mma_16816(acc[i][j], af[i], bf[j]);
        }
        if (tap == K - 1 && c + 1 < c_end) {
            // the next chunk's window: its buffer was last read two chunks ago
            store(c + 1, (ci + 1) & 1);
            fetch(c + 2);
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    constexpr int LDC = BM + 4;
    const int ar = lane >> 2, ac = (lane & 3) * 2;
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) {
            const int m = wm * WTM + i * 16 + ar, n = wn * WTN + j * 8 + ac;
            sC[n * LDC + m] = acc[i][j][0];
            sC[(n + 1) * LDC + m] = acc[i][j][1];
            sC[n * LDC + m + 8] = acc[i][j][2];
            sC[(n + 1) * LDC + m + 8] = acc[i][j][3];
        }
    __syncthreads();
    const int cout_base = g * p.cout;
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    const int tiles = gridDim.x * gridDim.y;
    auto out = [&](int n, int m, float v) {
        const int co = n0 + n, t = t0 + m;
        if (co >= p.cout || t >= p.t_out)
            return;
        v += p.bias ? p.bias[cout_base + co] : 0.0f;
        if (p.residual)
            v += p.residual
                     [(long)s * p.rb + (long)((p.residual_shared ? 0 : cout_base) + co) * p.rs + t];
        p.y[(long)s * p.yb + (long)(cout_base + co) * p.ys + t] = v;
    };
    if (p.splits > 1) {
        float* part = p.partials + ((long)blockIdx.z * tiles + tile) * (BM * BN);
        for (int e = tid; e < BM * BN; e += THREADS) {
            const int n = e / BM, m = e - n * BM;
            part[e] = sC[n * LDC + m];
        }
        __threadfence();
        __syncthreads();
        if (tid == 0)
            s_last = (atomicAdd(p.counters + tile, 1) == p.splits - 1) ? 1 : 0;
        __syncthreads();
        if (!s_last)
            return;
        __threadfence();
        for (int e = tid; e < BM * BN; e += THREADS) {
            const int n = e / BM, m = e - n * BM;
            float v = 0.0f;
            for (int z = 0; z < p.splits; ++z)
                v += p.partials[((long)z * tiles + tile) * (BM * BN) + e];
            out(n, m, v);
        }
        if (tid == 0)
            p.counters[tile] = 0;
    } else {
        for (int e = tid; e < BM * BN; e += THREADS) {
            const int n = e / BM, m = e - n * BM;
            out(n, m, sC[n * LDC + m]);
        }
    }
#endif
}

template <int BM, int BN, int WM, int WN>
static size_t
smem3_bytes() {
    const size_t pipe = (size_t)(2 * (BM + V3_MAX_PAD) + V3_WSTAGES * BN) * LDS * sizeof(half);
    const size_t epi = (size_t)BN * (BM + 4) * sizeof(float);
    return pipe > epi ? pipe : epi;
}

template <int BM, int BN, int WM, int WN>
static size_t
smem_bytes() {
    const size_t pipe = (size_t)STAGES * (BM + BN) * LDS * sizeof(half);
    const size_t epi = (size_t)BN * (BM + 4) * sizeof(float);
    return pipe > epi ? pipe : epi;
}

}  // namespace v2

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
    const ggml_tensor* rows = op->src[7];  // slot arena rows (see conv1d_fused in custom_ops.h)
    if (rows && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || !cache ||
                 !ggml_is_contiguous(cache)))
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
        NEMO_CUDA_CHECK(cudaFuncSetAttribute(
            conv1d_fused_kernel<64, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            96 * 1024));
        NEMO_CUDA_CHECK(cudaFuncSetAttribute(
            conv1d_fused_kernel<64, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            96 * 1024));
        // window kernel (v3) and pack + shifted-load kernel (v2) of the grouped convolutions
        NEMO_CUDA_CHECK(cudaFuncSetAttribute(
            v2::conv3_kernel<128, 64, 4, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)v2::smem3_bytes<128, 64, 4, 2>()));
        NEMO_CUDA_CHECK(cudaFuncSetAttribute(
            v2::conv3_kernel<128, 32, 4, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)v2::smem3_bytes<128, 32, 4, 1>()));
        NEMO_CUDA_CHECK(cudaFuncSetAttribute(
            v2::conv_kernel<128, 64, 4, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)v2::smem_bytes<128, 64, 4, 2>()));
        NEMO_CUDA_CHECK(cudaFuncSetAttribute(
            v2::conv_kernel<128, 32, 4, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)v2::smem_bytes<128, 32, 4, 1>()));
        NEMO_CUDA_CHECK(cudaFuncSetAttribute(
            v2::conv_kernel<64, 64, 2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)v2::smem_bytes<64, 64, 2, 2>()));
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
    // slot arena (src[7]): cache is [max_pad * C, rows], see below
    p.cache_len = dst->src[7] ? (int)prm.max_pad : cache ? (int)cache->ne[0] : 0;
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
    // a batch of streams (ne[2]) runs each stream's tiles with the one-stream plan, so every
    // stream's result is the same as when it is decoded alone
    p.batch = (int)x->ne[2];
    p.xb = (long)(x->nb[2] / sizeof(float));
    p.cb = cache ? (long)(cache->nb[2] / sizeof(float)) : 0;
    p.yb = (long)(dst->nb[2] / sizeof(float));
    p.rb = residual ? (long)(residual->nb[2] / sizeof(float)) : 0;
    // Slot arena: cache is [max_pad * C, rows], stream b's history is row rows[b] and the next
    // history goes to row rows[batch + b]; the op's first launch writes it (no gather / scatter).
    const ggml_tensor* rows = dst->src[7];
    if (rows) {
        GGML_ASSERT(cache && rows->ne[0] == p.batch && rows->ne[1] == 2);
        const int C = (int)x->ne[1];
        p.cache_len = prm.max_pad;
        p.cs = p.cache_len;
        p.cb = (long)(cache->nb[1] / sizeof(float));
        GGML_ASSERT(cache->ne[0] == (int64_t)p.cache_len * C);
        p.crow = (const int*)rows->data;
        p.wb.arena = (float*)cache->data;
        p.wb.x = p.x;
        p.wb.crow = p.crow;
        p.wb.wrow = p.crow + p.batch;
        p.wb.xs = p.xs;
        p.wb.xb = p.xb;
        p.wb.cb = p.cb;
        p.wb.len = p.cache_len;
        p.wb.C = C;
        p.wb.T = p.T;
        p.wb.batch = p.batch;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);
    // Sets the kernels' shared-memory limits on first use, and holds this stream's split-K
    // scratch (no scratch while the stream is capturing or out of memory: those calls run unsplit).
    conv1d_fused_scratch& sc = conv1d_fused_get_scratch(ctx->device, stream);

    // Split-K scratch for one launch: the stream's static scratch when it is there and large
    // enough, else pool memory with counters zeroed on the stream. false: run unsplit.
    // The ggml pool frees in reverse allocation order (VMM pool: a stack). The packed activations
    // are allocated before any split-K scratch, so they are declared first (destroyed last).
    PoolAlloc<half> v2_act(ctx);     // v2 (pack + shifted-load kernel): packed, activated input
    PoolAlloc<half> activated(ctx);  // original kernel, grouped: packed, activated input
    PoolAlloc<float> pool_partials(ctx);
    PoolAlloc<int> pool_counters(ctx);
    auto split_scratch = [&](size_t floats, size_t tiles, float*& partials, int*& counters) {
        if (sc.partials && floats <= CF_SCRATCH_FLOATS && tiles <= CF_MAX_TILES) {
            partials = sc.partials;
            counters = sc.counters;
            return true;
        }
        if (pool_partials.try_alloc(floats) == nullptr || pool_counters.try_alloc(tiles) == nullptr)
            return false;
        partials = pool_partials.get();
        counters = pool_counters.get();
        NEMO_CUDA_CHECK(cudaMemsetAsync(counters, 0, tiles * sizeof(int), stream));
        return true;
    };

    // Grouped problems (the NanoCodec residual layers) pick the kernel by shape:
    //  - window kernel (v3): streams of >= 128 outputs, batched (or single streams of >= 2048)
    //  - pack + shifted-load kernel (v2): batched short streams
    //  - the original kernel otherwise (single short streams, non-grouped convolutions).
    // NEMO_SPEECH_CONV1D_IMPL=1 forces the original kernel, =2 the new ones wherever they apply.
    const char* impl_env = getenv("NEMO_SPEECH_CONV1D_IMPL");
    const int impl = impl_env ? atoi(impl_env) : 0;
    const bool use_v3 = p.groups > 1 && impl != 1 && p.t_out >= 128 &&
                        p.cache_len <= v2::V3_MAX_PAD &&
                        (impl == 2 || p.batch > 1 || p.t_out >= 2048);
    const bool use_v2 =
        p.groups > 1 && impl != 1 && !use_v3 && p.t_out < 128 && (impl == 2 || p.batch > 1);
    if (use_v3) {
        v2::params3 q{};
        q.x = p.x;
        q.cache = p.cache;
        q.alpha = p.alpha;
        q.inv_b = p.inv_b;
        q.w = p.w;
        q.bias = p.bias;
        q.residual = p.residual;
        q.y = p.y;
        q.xs = p.xs;
        q.xb = p.xb;
        q.cs = p.cs;
        q.cb = p.cb;
        q.ys = p.ys;
        q.yb = p.yb;
        q.rs = p.rs;
        q.rb = p.rb;
        q.batch = p.batch;
        q.groups = p.groups;
        q.cin = p.cin;
        q.cin_pad = p.cin_pad;
        q.cout = p.cout;
        q.cout_pad = p.cout_pad;
        q.t_out = p.t_out;
        q.max_pad = p.cache_len;
        q.snake_ch = p.snake_ch;
        q.shared_input = p.shared_input;
        q.residual_shared = p.residual_shared;
        q.slope = p.slope;
        q.crow = p.crow;
        q.wb = p.wb;
        for (int i = 0; i < 3; ++i) {
            q.Kg[i] = p.Kg[i];
            q.dg[i] = p.dg[i];
            q.w_off[i] = p.w_off[i];
            q.order[i] = i;
        }
        if (!(impl_env && strchr(impl_env, 'f'))) {  // 'f': launch order as given (A/B)
            std::sort(q.order, q.order + p.groups, [&](int a, int b) { return p.Kg[a] > p.Kg[b]; });
        }
        auto launch3 = [&](auto kernel, int BM, int BN, int threads, size_t smem) {
            q.tiles_t = (p.t_out + BM - 1) / BM;
            q.tiles_n = (p.cout_pad + BN - 1) / BN;
            const int ctas = q.tiles_t * p.batch * q.tiles_n * p.groups;
            const int nck = (p.cin_pad + v2::BK - 1) / v2::BK;
            int splits = 1;
            if (ctas < 96)
                splits = std::max(1, std::min({(96 + ctas - 1) / ctas, nck, 8}));
            if (splits > 1 &&
                !split_scratch((size_t)splits * ctas * BM * BN, ctas, q.partials, q.counters))
                splits = 1;
            q.splits = splits;
            kernel<<<
                dim3(q.tiles_n * q.tiles_t * p.batch, p.groups, splits), threads, smem, stream>>>(
                q);
            NEMO_CUDA_CHECK(cudaGetLastError());
        };
        if (p.cout_pad <= 32) {
            launch3(
                v2::conv3_kernel<128, 32, 4, 1>, 128, 32, 128, v2::smem3_bytes<128, 32, 4, 1>());
        } else {
            launch3(
                v2::conv3_kernel<128, 64, 4, 2>, 128, 64, 256, v2::smem3_bytes<128, 64, 4, 2>());
        }
        return;
    }
    // The pack kernel needs its packed input; without memory for it the original kernel computes
    // the same convolution.
    const int Tp = p.cache_len + p.T;
    if (use_v2 && v2_act.try_alloc((size_t)p.batch * p.groups * Tp * p.cin_pad) != nullptr) {
        const int M = p.batch * p.t_out;
        v2::pack_kernel<<<
            dim3((Tp + 31) / 32, (p.cin_pad + 31) / 32, p.batch * p.groups), dim3(32, 8), 0,
            stream>>>(
            p.x, p.cache, p.alpha, p.inv_b, v2_act.get(), p.T, p.cache_len, p.cin, p.cin_pad,
            p.groups, p.shared_input, p.xs, p.xb, p.cs, p.cb, p.snake_ch, p.slope, p.crow, p.wb);
        v2::params q{};
        q.act = v2_act.get();
        q.w = p.w;
        q.bias = p.bias;
        q.residual = p.residual;
        q.y = p.y;
        q.ys = p.ys;
        q.yb = p.yb;
        q.rs = p.rs;
        q.rb = p.rb;
        q.batch = p.batch;
        q.groups = p.groups;
        q.Tp = Tp;
        q.cin_pad = p.cin_pad;
        q.cout = p.cout;
        q.cout_pad = p.cout_pad;
        q.t_out = p.t_out;
        q.max_pad = p.cache_len;
        q.residual_shared = p.residual_shared;
        int kmin = 1 << 30;
        for (int i = 0; i < 3; ++i) {
            q.Kg[i] = p.Kg[i];
            q.dg[i] = p.dg[i];
            q.w_off[i] = p.w_off[i];
        }
        for (int i = 0; i < p.groups; ++i) kmin = std::min(kmin, p.Kg[i]);
        auto launch = [&](auto kernel, int BM, int BN, int threads, size_t smem) {
            q.tiles_m = (M + BM - 1) / BM;
            q.tiles_n = (p.cout_pad + BN - 1) / BN;
            const int ctas = q.tiles_m * q.tiles_n * p.groups;
            const int nck = (p.cin_pad + v2::BK - 1) / v2::BK;
            int splits = 1;
            if (ctas < 96)
                splits = std::max(1, std::min({(96 + ctas - 1) / ctas, kmin * nck, 8}));
            if (splits > 1 &&
                !split_scratch((size_t)splits * ctas * BM * BN, ctas, q.partials, q.counters))
                splits = 1;
            q.splits = splits;
            kernel<<<dim3(q.tiles_m, p.groups * q.tiles_n, splits), threads, smem, stream>>>(q);
            NEMO_CUDA_CHECK(cudaGetLastError());
        };
        if (p.cout_pad <= 32) {
            launch(v2::conv_kernel<128, 32, 4, 1>, 128, 32, 128, v2::smem_bytes<128, 32, 4, 1>());
        } else if (M <= 64) {
            launch(v2::conv_kernel<64, 64, 2, 2>, 64, 64, 128, v2::smem_bytes<64, 64, 2, 2>());
        } else {
            launch(v2::conv_kernel<128, 64, 4, 2>, 128, 64, 256, v2::smem_bytes<128, 64, 4, 2>());
        }
        return;
    }
    if (getenv("NEMO_SPEECH_CONV1D_FUSED_LOG")) {
        // shape census (diagnostics): one line per distinct launch shape, with a running count
        static std::mutex& log_mutex = *new std::mutex;
        static auto& seen = *new std::map<std::vector<int>, long>;
        std::vector<int> key = {
            p.T,
            p.cache_len,
            p.t_out,
            p.cin,
            p.cout,
            p.K,
            p.d,
            p.groups,
            p.batch,
            p.Kg[1],
            p.Kg[2],
            p.dg[1],
            p.dg[2],
            p.shared_input,
            p.residual ? 1 : 0,
            p.alpha ? 1 : 0};
        std::lock_guard<std::mutex> lock(log_mutex);
        const long n = ++seen[key];
        if ((n & (n - 1)) == 0)  // 1, 2, 4, 8, ...
            fprintf(
                stderr,
                "CONV1D T=%d cache=%d t_out=%d cin=%d cout=%d K=%d d=%d groups=%d batch=%d "
                "Kg=%d,%d dg=%d,%d shared=%d res=%d act=%d count=%ld\n",
                p.T, p.cache_len, p.t_out, p.cin, p.cout, p.K, p.d, p.groups, p.batch, p.Kg[1],
                p.Kg[2], p.dg[1], p.dg[2], p.shared_input, p.residual ? 1 : 0, p.alpha ? 1 : 0, n);
    }
    geometry g = plan(p);
    // The one-stream plan runs unsplit without static scratch (or when it does not fit); every
    // stream of a batch follows the one-stream plan, so its result matches its own launch.
    if (!sc.partials || g.partial_floats > CF_SCRATCH_FLOATS ||
        (size_t)g.tiles_m * g.tiles_n > CF_MAX_TILES) {
        g.splits = 1;
        g.chunks_per_split = p.n_chunks;
        g.partial_floats = 0;
    }

    // Multi-stream tiles: a batch of short streams (the early layers of a streamed chunk span a
    // few time steps, leaving a 32-row tile mostly padding) packs several streams into one 64-row
    // tile. Every output keeps the one-stream plan's channel chunks, taps and split-K partition,
    // so each stream's result is bit-identical to its own launch.
    static const bool multi_on = [] {
        const char* v = getenv("NEMO_SPEECH_CONV1D_FUSED_MULTI");
        return !(v && v[0] == '0');
    }();
    int padmax = (p.K - 1) * p.d, kmax = p.K;
    for (int i = 0; i < (p.groups > 1 ? p.groups : 0); ++i) {
        padmax = std::max(padmax, (p.Kg[i] - 1) * p.dg[i]);
        kmax = std::max(kmax, p.Kg[i]);
    }
    int spt = 0;
    if (multi_on && p.batch > 1 && p.t_out <= 32) {
        spt = std::min(std::min(64 / p.t_out, 128 / (padmax + p.t_out)), p.batch);
        spt = std::min(spt, 255);
    }
    // NEMO_SPEECH_CONV1D_FUSED_PACK=0: activate inside each tile's input staging instead of one
    // pack-and-activate pass (grouped multi-tile layers)
    static const bool pack_on = [] {
        const char* v = getenv("NEMO_SPEECH_CONV1D_FUSED_PACK");
        return !(v && v[0] == '0');
    }();
    // Grouped convolutions read a packed, activated copy of the input. Without memory for it the
    // unpacked kernel computes the same convolution.
    const bool packed = pack_on && p.groups > 1 && p.tiles_n > 1 && p.cache_len + p.T <= 65535 &&
                        activated.try_alloc(
                            (size_t)p.batch * p.groups * (p.cache_len + p.T) * p.cin_pad) != nullptr;
    if (packed) {
        p.activated = activated.get();
        conv1d_activate_pack<<<
            dim3((p.cin_pad + 127) / 128, p.cache_len + p.T, p.groups * p.batch), 128, 0, stream>>>(
            p, activated.get());
        p.wb.arena = nullptr;  // written by the pack launch
    }
    if (spt >= 2) {
        p.spt = spt;
        const int tiles_x = (p.batch + spt - 1) / spt;
        const size_t tiles = (size_t)tiles_x * g.tiles_n;
        if (g.splits > 1 && !split_scratch(
                                (size_t)g.splits * tiles * 64 * CF_BN, tiles, p.partials,
                                p.counters)) {
            g.splits = 1;
            g.chunks_per_split = p.n_chunks;
        }
        p.splits = g.splits;
        p.chunks_per_split = g.chunks_per_split;
        p.y_tiles = g.tiles_n;
        const int win = spt * (padmax + p.t_out);
        size_t smem = (size_t)(CF_STAGES * kmax * CF_BN * CF_LDB +
                               (CF_STAGES > 2 ? CF_STAGES : 2) * win * CF_LDW) *
                      sizeof(half);
        smem = std::max(smem, (size_t)64 * (CF_BN + 4) * sizeof(float));
        GGML_ASSERT(g.tiles_n <= 65535);
        dim3 grid(tiles_x, g.tiles_n, g.splits);
        if (packed)
            conv1d_fused_kernel<64, true, true><<<grid, CF_THREADS, smem, stream>>>(p);
        else
            conv1d_fused_kernel<64, false, true><<<grid, CF_THREADS, smem, stream>>>(p);
        NEMO_CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (g.splits > 1 && !split_scratch(
                            g.partial_floats * (size_t)p.batch,
                            (size_t)g.tiles_m * g.tiles_n * p.batch, p.partials, p.counters)) {
        g.splits = 1;
        g.chunks_per_split = p.n_chunks;
    }
    p.splits = g.splits;
    p.chunks_per_split = g.chunks_per_split;
    p.y_tiles = g.tiles_n;
    GGML_ASSERT((size_t)g.tiles_n * p.batch <= 65535);
    dim3 grid(g.tiles_m, g.tiles_n * p.batch, g.splits);
    if (packed) {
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
