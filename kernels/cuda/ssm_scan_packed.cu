// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Packed Mamba-2 scan of the batched speech-LLM decoder, built by ggml_ssm_scan_ragged(),
// ggml_ssm_scan_to() and ggml_ssm_scan_to_indexed() in the patched ggml (id, sources and parameters
// in ggml.h). Three modes:
//   - scan: sequences of different lengths, F32 or F16 states, states written to the state cache.
//     Long segments go through the chunked SSD (ssm_ssd_ragged.cu).
//   - ReplaySSM decode: one token per sequence against a checkpoint state and a replay cache.
//   - ReplaySSM verify: an MTP verify step whose rejected drafts roll back for free.
//
// ssm_scan_f32_group is a modified copy of the Mamba-2 scan kernel in llama.cpp,
// ggml/src/ggml-cuda/ssm-scan.cu at release v1.1.0:
//   Copyright (c) 2023-2026 The ggml authors, MIT License
// The license text is in THIRD_PARTY_NOTICES.md.

#include <climits>

#include "cuda_common.cuh"
#include "ssm_scan_packed.cuh"

namespace nemo_speech::kernels {

namespace {

constexpr int kWarpSize = 32;
constexpr int kReplayRows = 16;  // ReplaySSM cache entries per state row

__device__ __forceinline__ float
warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, kWarpSize);
    }
    return x;
}

// Mamba-2 scan, one block of d_state threads per group of c_factor state rows and sequence. From
// llama.cpp (see the file header), with these changes: F32 or F16 states in (TI) and out (TO),
// sequences of different lengths packed along the token axis (offsets), states written to the rows
// of a separate tensor (state_out, out_row, wids), and segments left to the chunked SSD skipped.
template <int c_factor, int d_state, typename TI, typename TO>
__global__ void
__launch_bounds__(d_state, 1) ssm_scan_f32_group(
    const TI* src0_ptr, const float* src1_ptr, const float* src2_ptr, const float* src3_ptr,
    const float* src4_ptr, const float* src5_ptr, const int32_t* src6_ptr, float* dst_ptr,
    const int src0_nb2, const int src0_nb3, const int src1_nb2, const int src1_nb3,
    const int src2_nb1, const int src2_nb2, const int src3_nb1, const int src4_nb2,
    const int src4_nb3, const int src5_nb2, const int src5_nb3, const int64_t n_head,
    const int64_t d_head, const int64_t n_group, const int64_t n_tok, const int64_t K,
    const int32_t* offsets, TO* state_out, int64_t snapshot_stride, const int skip_len,
    const int64_t out_row, const int32_t* wids) {
    const TI* src0 = src0_ptr;
    const float* src1 = src1_ptr;
    const float* src2 = src2_ptr;
    const float* src3 = src3_ptr;
    const float* src4 = src4_ptr;
    const float* src5 = src5_ptr;
    const int32_t* src6 = src6_ptr;
    float* dst = dst_ptr;

    const int warp = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x % kWarpSize;
    const int warp_idx = blockIdx.x * c_factor + warp;

    // the last block can have unused warps when n_head*d_head is not a multiple of c_factor
    if (warp_idx >= n_head * d_head) {
        return;
    }

    const int head_idx = warp_idx / d_head;
    const int head_p = warp_idx % d_head;
    const int seq_idx = blockIdx.y;
    const int64_t start = offsets ? offsets[seq_idx] : seq_idx * n_tok;
    const int64_t length = offsets ? offsets[seq_idx + 1] - start : n_tok;
    if (skip_len > 0 && length >= skip_len)
        return;  // done by chunked SSD

    const int group_off = (head_idx / (n_head / n_group)) * d_state * sizeof(float);

    // TODO: refactor strides to be in elements/floats instead of bytes to be cleaner and consistent
    // with the rest of the codebase
    const TI* s0_warp =
        (const TI*)((const char*)src0 + int64_t(src6 ? src6[seq_idx] : seq_idx) * src0_nb3 +
                    head_idx * src0_nb2) +
        int64_t(head_p) * d_state;
    const float* x_warp =
        (const float*)((const char*)src1 + (offsets ? start * src1_nb2 : seq_idx * src1_nb3) +
                       (warp_idx * sizeof(float)));
    const float* dt_warp =
        (const float*)((const char*)src2 + (offsets ? start * src2_nb1 : seq_idx * src2_nb2) +
                       head_idx * sizeof(float));
    const float* A_warp = (const float*)((const char*)src3 + head_idx * src3_nb1);
    const float* B_warp =
        (const float*)((const char*)src4 + (offsets ? start * src4_nb2 : seq_idx * src4_nb3) +
                       (group_off));
    const float* C_warp =
        (const float*)((const char*)src5 + (offsets ? start * src5_nb2 : seq_idx * src5_nb3) +
                       (group_off));
    float* y_warp = dst + (start * n_head * d_head) + warp_idx;
    TO* s_warp = state_out + int64_t(wids ? wids[seq_idx] : seq_idx) * out_row +
                 (int64_t(head_idx) * d_head + head_p) * d_state;

    // strides across n_seq_tokens
    const int stride_x = src1_nb2 / sizeof(float);
    const int stride_dt = src2_nb1 / sizeof(float);
    const int stride_B = src4_nb2 / sizeof(float);
    const int stride_C = src5_nb2 / sizeof(float);
    const int stride_y = n_head * d_head;

    float state[c_factor];
    float state_sum = 0.0f;

#pragma unroll
    for (int j = 0; j < c_factor; j++) state[j] = cuda_cast<float>(s0_warp[kWarpSize * j + lane]);

    // Snapshots preceding this segment retain its initial state. Verification
    // segments keep their complete rollback tail, but short prefills need every
    // allocated output slot initialized as well.
    if (offsets) {
        for (int64_t slot = length; slot < K; ++slot) {
            TO* out = s_warp + slot * snapshot_stride;
            for (int j = 0; j < c_factor; ++j) out[kWarpSize * j + lane] = cuda_cast<TO>(state[j]);
        }
    }

    for (int64_t i = 0; i < length; i++) {
        // NOTE: dt_soft_plus, dA and x_dt have the same value for a warp here.
        // Recalculation is intentional; sharing via shuffles/smem proved slower due to sync
        // overhead.
        const float dt_soft_plus =
            (dt_warp[i * stride_dt] <= 20.0f ? log1pf(expf(dt_warp[i * stride_dt]))
                                             : dt_warp[i * stride_dt]);

        state_sum = 0.0f;
        const float dA = expf(dt_soft_plus * A_warp[0]);
        const float x_dt = cuda_cast<float>(x_warp[i * stride_x]) * dt_soft_plus;
#pragma unroll
        for (int j = 0; j < c_factor; j++) {
            const float B_val = cuda_cast<float>(B_warp[i * stride_B + kWarpSize * j + lane]);
            const float C_val = cuda_cast<float>(C_warp[i * stride_C + kWarpSize * j + lane]);
            state[j] = (state[j] * dA) + (B_val * x_dt);
            state_sum += state[j] * C_val;
        }

        // parallel accumulation for output
        state_sum = warp_reduce_sum(state_sum);

        if (lane == 0) {
            y_warp[i * stride_y] = cuda_cast<float>(state_sum);
        }

        // Slot 0 is the final state written below; slots 1..K-1 are rollback snapshots.
        const int64_t slot = length - 1 - i;
        if (K > 1 && slot > 0 && slot < K) {
            TO* s_snapshot_warp = s_warp + slot * snapshot_stride;
#pragma unroll
            for (int j = 0; j < c_factor; j++) {
                s_snapshot_warp[kWarpSize * j + lane] = cuda_cast<TO>(state[j]);
            }
        }
    }

    // write back the state
#pragma unroll
    for (int j = 0; j < c_factor; j++) {
        s_warp[kWarpSize * j + lane] = cuda_cast<TO>(state[j]);
    }
}


// ---- ReplaySSM decode (serving mtp_replay)
// ---------------------------------------------------------------------- Row layout (F16 elements):
// state [H][P][N] | pos[H] | dt[L][H] (F32) | x[L][H*P] | B[L][G*N]. One block per (sequence,
// head). The state h0 is a checkpoint: each step appends (x, softplus(dt), B) and computes y =
// exp(sum dA) * C.h0 + sum_k exp(sum_{m>k} dA_m) dt_k (C.B_k) x_k; h0 is rewritten only every L
// tokens.
static __global__ void
ssm_replay_reset_pos(half* rows, int64_t row, int64_t S, const int32_t* wids) {
    rows[(wids ? wids[blockIdx.x] : blockIdx.x) * row + S + threadIdx.x] = __float2half(0.0f);
}

template <int L>
static __global__ void
__launch_bounds__(128) ssm_replay_f16(
    half* __restrict__ rows, const int64_t row_stride, const int64_t S, const float* __restrict__ x,
    const int64_t x_tok, const float* __restrict__ dt, const int64_t dt_tok,
    const float* __restrict__ A, const int64_t A_h, const float* __restrict__ B,
    const int64_t B_tok, const float* __restrict__ C, const int64_t C_tok,
    const int32_t* __restrict__ offsets, float* __restrict__ y, const int H, const int G,
    const int32_t* __restrict__ wids) {
    constexpr int P = 64, N = 128;
    const int seq = blockIdx.x, h = blockIdx.y, g = h / (H / G);
    const int tid = threadIdx.x, lane = tid % kWarpSize, warp = tid / kWarpSize;
    const int64_t t = offsets[seq];
    half* row = rows + (int64_t)(wids ? wids[seq] : seq) *
                           row_stride;  // pinned cells: the row is the sequence's cell
    half* h0 = row + (int64_t)h * P * N;
    half* pos = row + S;
    float* dtc = (float*)(row + S + H);
    half* xc = row + S + H + 2 * L * H;
    half* bc = xc + (int64_t)L * H * P;

    __shared__ float s_C[N], s_Bt[N], s_dt[L], s_cb[L], s_coef[L], s_dd[L], s_y[P], s_total;
    __shared__ int s_j;
    const float a = A[h * A_h];
    if (tid == 0)
        s_j = (int)__half2float(pos[h]);
    s_C[tid] = C[t * C_tok + g * N + tid];
    s_Bt[tid] = B[t * B_tok + g * N + tid];
    __syncthreads();
    const int j = s_j;
    if (tid == 0) {
        float d = dt[t * dt_tok + h];
        s_dt[j] = d <= 20.0f ? log1pf(expf(d)) : d;
    }
    if (tid < j)
        s_dt[tid] = dtc[tid * H + h];
    for (int k = warp; k <= j; k += 4) {
        float acc = 0.0f;
        for (int n = lane; n < N; n += kWarpSize) {
            const float bk = k < j ? __half2float(bc[(int64_t)k * G * N + g * N + n]) : s_Bt[n];
            acc += bk * s_C[n];
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0)
            s_cb[k] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float dec = 1.0f;  // exp(sum_{m=k+1..j} dA_m)
        for (int k = j; k >= 0; --k) {
            s_dd[k] = dec * s_dt[k];
            s_coef[k] = s_dd[k] * s_cb[k];
            dec *= expf(s_dt[k] * a);
        }
        s_total = dec;
    }
    __syncthreads();
    const float xt = tid < P ? x[t * x_tok + h * P + tid] : 0.0f;
    if (tid < P) {
        float acc = s_coef[j] * xt;
        for (int k = 0; k < j; ++k)
            acc += s_coef[k] * __half2float(xc[(int64_t)k * H * P + h * P + tid]);
        s_y[tid] = acc;
        xc[(int64_t)j * H * P + h * P + tid] = __float2half(xt);
    }
    bc[(int64_t)j * G * N + g * N + tid] =
        __float2half(s_Bt[tid]);  // identical values from every head of the group
    if (tid == 0)
        dtc[j * H + h] = s_dt[j];
    __syncthreads();
    const float total = s_total;
    // 16-byte loads: half a warp per checkpoint row (N = 128 halves), two rows per warp per
    // iteration
    const int l16 = lane & 15;
#pragma unroll
    for (int it = 0; it < P / 8; ++it) {
        const int p = warp * (P / 4) + it * 2 + (lane >> 4);
        float acc = 0.0f;
        const uint4 v = ((const uint4*)(h0 + (int64_t)p * N))[l16];
        const half2* hv = (const half2*)&v;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __half22float2(hv[q]);
            const int n = l16 * 8 + q * 2;
            acc += f.x * s_C[n] + f.y * s_C[n + 1];
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
        if (l16 == 0)
            y[t * H * P + h * P + p] = total * acc + s_y[p];
    }
    if (j == L - 1) {
        __shared__ float s_xk[L][P], s_bk[L][N];
        __syncthreads();
        for (int i = tid; i < L * P; i += blockDim.x)
            s_xk[i / P][i % P] = __half2float(xc[(int64_t)(i / P) * H * P + h * P + i % P]);
        for (int k = 0; k < L; ++k)
            s_bk[k][tid] = k < j ? __half2float(bc[(int64_t)k * G * N + g * N + tid]) : s_Bt[tid];
        __syncthreads();
        for (int e = tid; e < P * N; e += blockDim.x) {
            const int p = e / N, n = e % N;
            float v;
            v = total * __half2float(h0[e]);
#pragma unroll
            for (int k = 0; k < L; ++k) v += s_dd[k] * s_xk[k][p] * s_bk[k][n];
            h0[e] = __float2half(v);
        }
        if (tid == 0)
            pos[h] = __float2half(0.0f);
    } else if (tid == 0) {
        pos[h] = __float2half((float)(j + 1));
    }
}


// ---- ReplaySSM verify (serving mtp_replay: speculative decoding with native rollback)
// ------------------------------ Each sequence brings seg <= MAXT tokens (last accepted token +
// drafts). Committed cache entries: j = pos[h] + adv[s] (adv = rows of the previous call the host
// accepted). If j + seg > L the committed entries are folded into the checkpoint first (j = 0). The
// seg new entries are appended at [j, j + seg) but stay uncommitted (pos[h] = j), so a rejected
// draft costs nothing: the next call's adv simply does not cover it and the slots are overwritten.
// y_i = exp(cum[e]) C_i.h0 + sum_{k<=e} exp(cum[e]-cum[k]) dt_k (C_i.B_k) x_k with e = j + i, cum =
// prefix sums of dt*A. Fold pass of the verify step: sequences whose committed entries plus this
// step's tokens overflow the cache fold the committed entries into the checkpoint here (a separate
// kernel keeps the verify kernel's register count low), and store pos = -adv so the verify kernel's
// j = pos + adv starts at 0.
template <int L>
static __global__ void
__launch_bounds__(128) ssm_replay_fold(
    half* __restrict__ rows, const int64_t row_stride, const int64_t S, const float* __restrict__ A,
    const int64_t A_h, const int32_t* __restrict__ offsets, const int H, const int G,
    const int32_t* __restrict__ ids, const int n_seq, const int maxt) {
    constexpr int P = 64, N = 128;
    const int seq = blockIdx.x, h = blockIdx.y, g = h / (H / G);
    const int tid = threadIdx.x, lane = tid % kWarpSize, warp = tid / kWarpSize;
    const int seg = min((int)(offsets[seq + 1] - offsets[seq]), maxt);
    const int rid = ids[seq], wid = ids[n_seq + seq], adv = ids[2 * n_seq + seq];
    if (rid != wid)
        return;
    half* row = rows + (int64_t)wid * row_stride;
    half* h0 = row + (int64_t)h * P * N;
    half* pos = row + S;
    const int j = min(max((int)__half2float(pos[h]) + adv, 0), L);
    if (j + seg <= L)
        return;
    const float* dtc = (const float*)(row + S + H);
    const half* xc = row + S + H + 2 * L * H;
    const half* bc = xc + (int64_t)L * H * P;
    const float a = A[h * A_h];
    __shared__ float s_x[L][P];  // dd_k * x_k[p]
    __shared__ float s_dd[L], s_d[L], s_tot;
    if (tid < j)
        s_d[tid] = dtc[tid * H + h];  // parallel loads; the scan below runs on shared memory
    __syncthreads();
    if (tid == 0) {
        float dec = 1.0f;  // exp(sum_{m=k+1..j-1} dA_m)
        for (int k = j - 1; k >= 0; --k) {
            s_dd[k] = dec * s_d[k];
            dec *= __expf(s_d[k] * a);
        }
        s_tot = dec;
    }
    __syncthreads();
    for (int i = tid; i < j * P; i += blockDim.x) {
        const int k = i / P, p = i % P;
        s_x[k][p] = s_dd[k] * __half2float(xc[(int64_t)k * H * P + h * P + p]);
    }
    // B_k columns of this lane (4 consecutive n), 8-byte loads
    float bk[L][4];
#pragma unroll
    for (int k = 0; k < L; ++k) {
        if (k < j) {
            const uint2 v = *(const uint2*)(bc + (int64_t)k * G * N + g * N + lane * 4);
            const half2* hh = (const half2*)&v;
            const float2 f0 = __half22float2(hh[0]), f1 = __half22float2(hh[1]);
            bk[k][0] = f0.x;
            bk[k][1] = f0.y;
            bk[k][2] = f1.x;
            bk[k][3] = f1.y;
        } else {
            bk[k][0] = bk[k][1] = bk[k][2] = bk[k][3] = 0.0f;
        }
    }
    __syncthreads();
    const float total = s_tot;
    constexpr int RPW = P / 4;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int p = warp + 4 * r;
        float v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = total * __half2float(h0[(int64_t)p * N + lane * 4 + q]);
#pragma unroll
        for (int k = 0; k < L; ++k) {
            const float xk = k < j ? s_x[k][p] : 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) v[q] += xk * bk[k][q];
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) h0[(int64_t)p * N + lane * 4 + q] = __float2half(v[q]);
    }
    __syncthreads();
    if (tid == 0)
        pos[h] = __float2half((float)-adv);
}

// The verify step on tensor cores: its two dot-product phases are F16 mma.sync with F32
// accumulation (C and the new B rounded to F16, which the cache stores anyway): C_i.h0 (64 state
// rows x 128 x the tokens) and C_i.B_k (the tokens x 128 x the window entries). Ampere tensor cores
// (mma.sync m16n8k16); serving runs these kernels on SM80 and newer only.
namespace ssm_tc {
static __device__ __forceinline__ void
mma16816(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= NEMO_CUDA_CC_AMPERE
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
    NEMO_NO_DEVICE_CODE;
#endif
}
static __device__ __forceinline__ uint32_t
lds32(const half* p) {
    return *(const uint32_t*)p;
}
}  // namespace ssm_tc

template <int L, int MAXT>
static __global__ void
__launch_bounds__(128) ssm_replay_verify_tc(
    half* __restrict__ rows, const int64_t row_stride, const int64_t S, const float* __restrict__ x,
    const int64_t x_tok, const float* __restrict__ dt, const int64_t dt_tok,
    const float* __restrict__ A, const int64_t A_h, const float* __restrict__ B,
    const int64_t B_tok, const float* __restrict__ C, const int64_t C_tok,
    const int32_t* __restrict__ offsets, float* __restrict__ y, const int H, const int G,
    const int32_t* __restrict__ ids, const int n_seq) {
    using namespace ssm_tc;
    constexpr int P = 64, N = 128,
                  LD = N + 8;  // F16 rows padded by 16 bytes: conflict-free fragment loads
    constexpr int MT = MAXT <= 8 ? 8 : 16;  // token columns of C.h0 (n-tiles of 8)
    static_assert(L <= 16 && MAXT <= 16, "the C.B product covers 16 tokens and 16 window entries");
    const int seq = blockIdx.x, h = blockIdx.y, g = h / (H / G);
    const int tid = threadIdx.x, lane = tid % kWarpSize, warp = tid / kWarpSize, gr = lane / 4,
              qc = lane % 4;
    const int64_t t0 = offsets[seq];
    const int seg = min((int)(offsets[seq + 1] - t0), MAXT);
    const int rid = ids[seq], wid = ids[n_seq + seq], adv = ids[2 * n_seq + seq];
    half* row = rows + (int64_t)wid * row_stride;
    half* h0 = row + (int64_t)h * P * N;
    half* pos = row + S;
    float* dtc = (float*)(row + S + H);
    half* xc = row + S + H + 2 * L * H;
    half* bc = xc + (int64_t)L * H * P;
    const float a = A[h * A_h];

    __shared__ __align__(16) half s_C[16][LD];  // C_i, rows past seg zero
    __shared__ __align__(16)
        half s_B[16][LD];  // B_k of the window [0, E): cache entries, then new; past E zero
    __shared__ __align__(16) float s_xk[L][P];
    __shared__ float s_ch[MT][P];
    __shared__ float s_dt[L], s_cum[L], s_coef[16][16], s_dtn[MAXT], s_tot[MAXT];
    __shared__ int s_j;

    if (tid == 0) {
        const int j =
            rid == wid ? (int)__half2float(pos[h]) + adv : 0;  // a fresh cell starts empty
        s_j = min(max(j, 0), L);
    }
    __syncthreads();
    const int j = s_j;
    if (rid != wid) {  // fresh cell: zero checkpoint
        for (int e = tid; e < P * N; e += blockDim.x) h0[e] = __float2half(0.0f);
        __syncthreads();
    }
    const int E = j + seg;
    // C rows of the tokens and B rows of the window (cache entries, then the new ones). Rows past
    // seg (C) and past E (B) only reach results that are not used, so they are not staged. 4 values
    // per load when the rows are 16-byte aligned.
    const bool vec4 = (((uintptr_t)C | (uintptr_t)B) % 16 == 0) && C_tok % 4 == 0 &&
                      B_tok % 4 == 0 && ((uintptr_t)bc % 8 == 0) && (G * N) % 4 == 0;
    if (vec4) {
        for (int e = tid; e < 16 * (N / 4); e += blockDim.x) {
            const int i = e / (N / 4), n = 4 * (e % (N / 4));
            if (i < seg) {
                const float4 c = *(const float4*)(C + (t0 + i) * C_tok + g * N + n);
                *(half2*)&s_C[i][n] = __floats2half2_rn(c.x, c.y);
                *(half2*)&s_C[i][n + 2] = __floats2half2_rn(c.z, c.w);
            }
            if (i < j) {
                *(uint2*)&s_B[i][n] = *(const uint2*)(bc + (int64_t)i * G * N + g * N + n);
            } else if (i < E) {
                const float4 b = *(const float4*)(B + (t0 + i - j) * B_tok + g * N + n);
                *(half2*)&s_B[i][n] = __floats2half2_rn(b.x, b.y);
                *(half2*)&s_B[i][n + 2] = __floats2half2_rn(b.z, b.w);
            }
        }
    } else {
        for (int e = tid; e < 16 * N; e += blockDim.x) {
            const int i = e / N, n = e % N;
            if (i < seg)
                s_C[i][n] = __float2half(C[(t0 + i) * C_tok + g * N + n]);
            if (i < j)
                s_B[i][n] = bc[(int64_t)i * G * N + g * N + n];
            else if (i < E)
                s_B[i][n] = __float2half(B[(t0 + i - j) * B_tok + g * N + n]);
        }
    }
    if (vec4 && (uintptr_t)x % 16 == 0 && x_tok % 4 == 0 && (uintptr_t)xc % 8 == 0) {
        for (int e = tid; e < E * (P / 4); e += blockDim.x) {
            const int k = e / (P / 4), p = 4 * (e % (P / 4));
            float4 v;
            if (k < j) {
                const uint2 u = *(const uint2*)(xc + (int64_t)k * H * P + h * P + p);
                const float2 a = __half22float2(*(const half2*)&u.x),
                             b = __half22float2(*(const half2*)&u.y);
                v = make_float4(a.x, a.y, b.x, b.y);
            } else {
                v = *(const float4*)(x + (t0 + k - j) * x_tok + h * P + p);
            }
            *(float4*)&s_xk[k][p] = v;
        }
    } else {
        for (int e = tid; e < E * P; e += blockDim.x) {
            const int k = e / P, p = e % P;
            s_xk[k][p] = k < j ? __half2float(xc[(int64_t)k * H * P + h * P + p])
                               : x[(t0 + k - j) * x_tok + h * P + p];
        }
    }
    if (tid < seg) {
        const float d = dt[(t0 + tid) * dt_tok + h];
        s_dtn[tid] = d <= 20.0f ? log1pf(expf(d)) : d;
    }
    __syncthreads();
    if (tid < j)
        s_dt[tid] = dtc[tid * H + h];
    else if (tid < E)
        s_dt[tid] = s_dtn[tid - j];
    __syncthreads();
    if (tid == 0) {
        float c = 0.0f;
        for (int k = 0; k < E; ++k) {
            c += s_dt[k] * a;
            s_cum[k] = c;
        }
    }

    // C_i.B_k: warps 0 and 1 take window entries [8w, 8w + 8) (16 tokens x 8 entries x 128)
    if (warp < 2 && 8 * warp < E) {
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int kb = 8 * warp + gr;
#pragma unroll
        for (int ks = 0; ks < N / 16; ++ks) {
            const int n0 = 16 * ks + 2 * qc;
            mma16816(
                d, lds32(&s_C[gr][n0]), lds32(&s_C[gr + 8][n0]), lds32(&s_C[gr][n0 + 8]),
                lds32(&s_C[gr + 8][n0 + 8]), lds32(&s_B[kb][n0]), lds32(&s_B[kb][n0 + 8]));
        }
        const int k0 = 8 * warp + 2 * qc;
        s_coef[gr][k0] = d[0];
        s_coef[gr][k0 + 1] = d[1];
        s_coef[gr + 8][k0] = d[2];
        s_coef[gr + 8][k0 + 1] = d[3];
    }
    // C_i.h0: warp w takes state rows [16w, 16w + 16) (16 rows x MT tokens x 128); the checkpoint
    // is read once
    {
        const int p0 = 16 * warp;
        float d[MT / 8][4] = {};
#pragma unroll
        for (int ks = 0; ks < N / 16; ++ks) {
            const int n0 = 16 * ks + 2 * qc;
            uint32_t a0, a1, a2, a3;
            const half* r0 = h0 + (int64_t)(p0 + gr) * N;
            a0 = lds32(r0 + n0);
            a1 = lds32(r0 + 8 * N + n0);
            a2 = lds32(r0 + n0 + 8);
            a3 = lds32(r0 + 8 * N + n0 + 8);
#pragma unroll
            for (int nt = 0; nt < MT / 8; ++nt)
                mma16816(
                    d[nt], a0, a1, a2, a3, lds32(&s_C[8 * nt + gr][n0]),
                    lds32(&s_C[8 * nt + gr][n0 + 8]));
        }
#pragma unroll
        for (int nt = 0; nt < MT / 8; ++nt) {
            const int i0 = 8 * nt + 2 * qc;
            s_ch[i0][p0 + gr] = d[nt][0];
            s_ch[i0 + 1][p0 + gr] = d[nt][1];
            s_ch[i0][p0 + gr + 8] = d[nt][2];
            s_ch[i0 + 1][p0 + gr + 8] = d[nt][3];
        }
    }
    __syncthreads();
    // coef[i][k] = exp(cum[j+i] - cum[k]) dt_k (C_i.B_k) for k <= j + i
    for (int t = tid; t < seg * E; t += blockDim.x) {
        const int i = t / E, k = t % E;
        s_coef[i][k] = k <= j + i ? expf(s_cum[j + i] - s_cum[k]) * s_dt[k] * s_coef[i][k] : 0.0f;
    }
    if (tid < seg)
        s_tot[tid] = expf(s_cum[j + tid]);
    __syncthreads();
    if (tid < P) {
        float yx[MAXT];
#pragma unroll
        for (int i = 0; i < MAXT; ++i) yx[i] = 0.0f;
        for (int k = 0; k < E; ++k) {
            const float xk = s_xk[k][tid];
#pragma unroll
            for (int i = 0; i < MAXT; ++i) yx[i] += i < seg ? s_coef[i][k] * xk : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < MAXT; ++i) {
            if (i < seg) {
                y[(t0 + i) * H * P + h * P + tid] = s_tot[i] * s_ch[i][tid] + yx[i];
                xc[(int64_t)(j + i) * H * P + h * P + tid] = __float2half(s_xk[j + i][tid]);
            }
        }
    }
    for (int i = 0; i < seg; ++i) bc[(int64_t)(j + i) * G * N + g * N + tid] = s_B[j + i][tid];
    if (tid < seg)
        dtc[(j + tid) * H + h] = s_dtn[tid];
    if (tid == 0)
        pos[h] =
            __float2half((float)j);  // the new entries stay uncommitted until the next call adv
}

template <typename TI, typename TO>
void
launch_scan(
    const TI* s, const ggml_tensor* dst, const int32_t* ids, const int32_t* offsets, TO* state_out,
    int64_t snapshot_stride, int64_t out_row, const int32_t* wids, int skip_len, int64_t n_seq,
    int64_t K, cudaStream_t stream) {
    const ggml_tensor* src0 = dst->src[0];
    const ggml_tensor* src1 = dst->src[1];
    const ggml_tensor* src2 = dst->src[2];
    const ggml_tensor* src3 = dst->src[3];
    const ggml_tensor* src4 = dst->src[4];
    const ggml_tensor* src5 = dst->src[5];
    const int64_t d_state = src0->ne[0];
    const int64_t head_dim = src0->ne[1];
    const int64_t n_head = src1->ne[1];
    const int64_t n_group = src4->ne[1];
    const int64_t n_tok = src1->ne[2];
    auto run = [&](auto kernel, int threads) {
        const int num_warps = threads / kWarpSize;
        const dim3 blocks((n_head * head_dim + (num_warps - 1)) / num_warps, n_seq, 1);
        kernel<<<blocks, threads, 0, stream>>>(
            s, (const float*)src1->data, (const float*)src2->data, (const float*)src3->data,
            (const float*)src4->data, (const float*)src5->data, ids, (float*)dst->data,
            (int)src0->nb[2], (int)src0->nb[3], (int)src1->nb[2], (int)src1->nb[3],
            (int)src2->nb[1], (int)src2->nb[2], (int)src3->nb[1], (int)src4->nb[2],
            (int)src4->nb[3], (int)src5->nb[2], (int)src5->nb[3], n_head, head_dim, n_group, n_tok,
            K, offsets, state_out, snapshot_stride, skip_len, out_row, wids);
    };
    // The supports function accepts the same state sizes.
    switch (d_state) {
        case 64:
            run(ssm_scan_f32_group<64 / kWarpSize, 64, TI, TO>, 64);
            break;
        case 96:
            run(ssm_scan_f32_group<96 / kWarpSize, 96, TI, TO>, 96);
            break;
        case 128:
            run(ssm_scan_f32_group<128 / kWarpSize, 128, TI, TO>, 128);
            break;
        case 256:
            run(ssm_scan_f32_group<256 / kWarpSize, 256, TI, TO>, 256);
            break;
        default:
            GGML_ABORT("packed Mamba-2 scan: d_state must be 64, 96, 128 or 256");
    }
}

// Elements of a ReplaySSM state row: state, write positions, dt, x and B entries.
int64_t
replay_row_elements(int64_t d_state, int64_t head_dim, int64_t n_head, int64_t n_group) {
    return d_state * head_dim * n_head + n_head + 2 * kReplayRows * n_head +
           kReplayRows * n_head * head_dim + kReplayRows * n_group * d_state;
}

}  // namespace

bool
ssm_scan_packed_supports(
    const struct ggml_tensor* op, int device, int cc, int highest_compiled_arch) {
    (void)device;
    const ggml_ssm_scan_packed_params* params = ggml_ssm_scan_packed_get_params(op);
    const ggml_tensor* s = op->src[0];
    const ggml_tensor* x = op->src[1];
    const ggml_tensor* dt = op->src[2];
    const ggml_tensor* A = op->src[3];
    const ggml_tensor* B = op->src[4];
    const ggml_tensor* C = op->src[5];
    const ggml_tensor* ids = op->src[6];
    const ggml_tensor* offsets = op->src[7];
    const ggml_tensor* sdst = op->src[8];
    if (params == nullptr || !s || !x || !dt || !A || !B || !C) {
        return false;
    }
    if ((s->type != GGML_TYPE_F32 && s->type != GGML_TYPE_F16) || x->type != GGML_TYPE_F32 ||
        dt->type != GGML_TYPE_F32 || A->type != GGML_TYPE_F32 || B->type != GGML_TYPE_F32 ||
        C->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if ((ids && ids->type != GGML_TYPE_I32) || (offsets && offsets->type != GGML_TYPE_I32) ||
        (sdst && sdst->type != GGML_TYPE_F32 && sdst->type != GGML_TYPE_F16)) {
        return false;
    }
    const int64_t d_state = s->ne[0];
    const int64_t head_dim = s->ne[1];
    const int64_t n_head = x->ne[1];
    const int64_t n_group = B->ne[1];
    const int64_t n_seq = offsets ? offsets->ne[0] - 1 : x->ne[3];
    const int64_t K = params->K > 0 ? params->K : 1;
    // Mamba-2 (one decay per head), whole warps per state row, whole groups of heads
    if (A->ne[0] != 1 || A->nb[1] != sizeof(float) || head_dim % 16 != 0 || n_group <= 0 ||
        n_head % n_group != 0 ||
        (d_state != 64 && d_state != 96 && d_state != 128 && d_state != 256)) {
        return false;
    }
    if (params->pinned && !(sdst && ids && K == 1 && ids->ne[0] >= 2 * n_seq)) {
        return false;
    }
    if (params->replay > 0) {
        // decode and verify steps: one state shape, F16 ReplaySSM rows in the state destination
        if (params->replay != kReplayRows || K != 1 || !sdst || sdst->type != GGML_TYPE_F16 ||
            d_state != 128 || head_dim != 64 || !offsets ||
            sdst->nb[1] <
                (size_t)replay_row_elements(d_state, head_dim, n_head, n_group) * sizeof(half)) {
            return false;
        }
        if (params->maxt > 0) {
            // the verify kernel runs on Ampere tensor cores
            if (params->maxt > kReplayRows || !ids || ids->ne[0] != 3 * n_seq ||
                !NEMO_CUDA_CC_IS_NVIDIA(cc) || cc < NEMO_CUDA_CC_AMPERE ||
                highest_compiled_arch < NEMO_CUDA_CC_AMPERE) {
                return false;
            }
        }
    }
    return true;
}

void
ssm_scan_packed_compute(const struct ggml_cuda_custom_op_ctx* ctx, struct ggml_tensor* dst) {
    const ggml_ssm_scan_packed_params* params = ggml_ssm_scan_packed_get_params(dst);
    GGML_ASSERT(params != nullptr);
    const ggml_tensor* src0 = dst->src[0];     // s
    const ggml_tensor* src1 = dst->src[1];     // x
    const ggml_tensor* src2 = dst->src[2];     // dt
    const ggml_tensor* src3 = dst->src[3];     // A
    const ggml_tensor* src4 = dst->src[4];     // B
    const ggml_tensor* src5 = dst->src[5];     // C
    const ggml_tensor* src6 = dst->src[6];     // ids
    const ggml_tensor* offsets = dst->src[7];  // packed sequences
    const ggml_tensor* sdst = dst->src[8];     // state destination

    const int64_t nc = src0->ne[0];                                  // d_state
    const int64_t nr = src0->ne[1];                                  // head_dim
    const int64_t nh = src1->ne[1];                                  // n_head
    const int64_t ng = src4->ne[1];                                  // n_group
    const int64_t n_s = offsets ? offsets->ne[0] - 1 : src1->ne[3];  // packed or equal sequences
    const int64_t K = params->K > 0 ? params->K : 1;

    GGML_ASSERT(ggml_nelements(src1) + (sdst ? 0 : K * nc * nr * nh * n_s) == ggml_nelements(dst));
    GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src2->nb[0] == sizeof(float));
    GGML_ASSERT(src3->nb[0] == sizeof(float));
    GGML_ASSERT(src4->nb[0] == sizeof(float));
    GGML_ASSERT(src5->nb[0] == sizeof(float));
    GGML_ASSERT(!src6 || src6->nb[0] == sizeof(int32_t));

    const float* src1_d = (const float*)src1->data;
    const float* src2_d = (const float*)src2->data;
    const float* src3_d = (const float*)src3->data;
    const float* src4_d = (const float*)src4->data;
    const float* src5_d = (const float*)src5->data;
    const int32_t* src6_d = src6 ? (const int32_t*)src6->data : nullptr;
    const int32_t* offsets_d = offsets ? (const int32_t*)offsets->data : nullptr;
    float* dst_d = (float*)dst->data;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx->stream);

    // pinned recurrent cells: ids holds [read cells | write cells]; states are written to their
    // cell rows
    const int32_t* wids = params->pinned ? src6_d + n_s : nullptr;
    GGML_ASSERT(!wids || (sdst && src6_d && K == 1));

    if (params->replay > 0) {
        constexpr int L = kReplayRows;
        GGML_ASSERT(
            params->replay == L && K == 1 && sdst && sdst->type == GGML_TYPE_F16 && nc == 128 &&
            nr == 64 && offsets_d && src3->nb[1] == sizeof(float));
        GGML_ASSERT(sdst->nb[1] >= (size_t)replay_row_elements(nc, nr, nh, ng) * sizeof(half));
        half* rows = (half*)sdst->data;
        const int64_t row = (int64_t)(sdst->nb[1] / sizeof(half));
        const int64_t x_tok = (int64_t)(src1->nb[2] / sizeof(float));
        const int64_t dt_tok = (int64_t)(src2->nb[1] / sizeof(float));
        const int64_t A_h = (int64_t)(src3->nb[1] / sizeof(float));
        const int64_t B_tok = (int64_t)(src4->nb[2] / sizeof(float));
        const int64_t C_tok = (int64_t)(src5->nb[2] / sizeof(float));
        const dim3 grid((unsigned)n_s, (unsigned)nh);
        if (params->maxt > 0) {
            // MTP verify: ids = [read | write | accepted rows of the previous call]
            const int maxt = params->maxt;
            GGML_ASSERT(maxt <= L && src6 && src6->ne[0] == 3 * n_s);
            ssm_replay_fold<L><<<grid, 128, 0, stream>>>(
                rows, row, nc * nr * nh, src3_d, A_h, offsets_d, (int)nh, (int)ng, src6_d, (int)n_s,
                maxt);
            auto* kern = maxt <= 4    ? ssm_replay_verify_tc<L, 4>
                         : maxt <= 8  ? ssm_replay_verify_tc<L, 8>
                         : maxt <= 12 ? ssm_replay_verify_tc<L, 12>
                                      : ssm_replay_verify_tc<L, L>;
            kern<<<grid, 128, 0, stream>>>(
                rows, row, nc * nr * nh, src1_d, x_tok, src2_d, dt_tok, src3_d, A_h, src4_d, B_tok,
                src5_d, C_tok, offsets_d, dst_d, (int)nh, (int)ng, src6_d, (int)n_s);
        } else {
            ssm_replay_f16<L><<<grid, 128, 0, stream>>>(
                rows, row, nc * nr * nh, src1_d, x_tok, src2_d, dt_tok, src3_d, A_h, src4_d, B_tok,
                src5_d, C_tok, offsets_d, dst_d, (int)nh, (int)ng, wids);
        }
        NEMO_CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Byte strides are narrowed to int.
    GGML_ASSERT(src0->nb[2] <= (size_t)INT_MAX);
    GGML_ASSERT(src0->nb[3] <= (size_t)INT_MAX);
    GGML_ASSERT(src1->nb[2] <= (size_t)INT_MAX);
    GGML_ASSERT(src1->nb[3] <= (size_t)INT_MAX);
    GGML_ASSERT(src2->nb[1] <= (size_t)INT_MAX);
    GGML_ASSERT(src2->nb[2] <= (size_t)INT_MAX);
    GGML_ASSERT(src3->nb[1] <= (size_t)INT_MAX);
    GGML_ASSERT(src4->nb[2] <= (size_t)INT_MAX);
    GGML_ASSERT(src4->nb[3] <= (size_t)INT_MAX);
    GGML_ASSERT(src5->nb[2] <= (size_t)INT_MAX);
    GGML_ASSERT(src5->nb[3] <= (size_t)INT_MAX);

    // The scan kernel skips the long segments only when the chunked SSD has computed them.
    const bool chunked = ssm_ssd_ragged_supported(ctx, dst) && ssm_ssd_ragged(ctx, dst);
    // final and snapshot states: into the state destination, or after y in dst (F32)
    const int skip = chunked ? GGML_NEMO_SSM_SSD_MIN_LEN : 0;
    const int64_t out_snap =
        sdst ? (int64_t)(sdst->nb[2] / ggml_type_size(sdst->type)) : n_s * nc * nr * nh;
    const int64_t out_row =
        sdst ? (int64_t)(sdst->nb[1] / ggml_type_size(sdst->type)) : nc * nr * nh;
    float* out_f32 = sdst ? (float*)sdst->data : dst_d + ggml_nelements(src1);
    const bool out_f16 = sdst && sdst->type == GGML_TYPE_F16;
    auto run = [&](auto* s0, auto* out) {
        launch_scan(s0, dst, src6_d, offsets_d, out, out_snap, out_row, wids, skip, n_s, K, stream);
    };
    if (src0->type == GGML_TYPE_F16) {
        if (out_f16) {
            run((const half*)src0->data, (half*)sdst->data);
        } else {
            run((const half*)src0->data, out_f32);
        }
    } else {
        if (out_f16) {
            run((const float*)src0->data, (half*)sdst->data);
        } else {
            run((const float*)src0->data, out_f32);
        }
    }
    // ReplaySSM rows carry a per-head write position after the state: a prefilled state is a fresh
    // checkpoint.
    if (out_f16 && sdst->nb[1] > (size_t)(nc * nr * nh) * sizeof(half)) {
        const int64_t row = (int64_t)(sdst->nb[1] / sizeof(half));
        ssm_replay_reset_pos<<<(unsigned)n_s, (unsigned)nh, 0, stream>>>(
            (half*)sdst->data, row, nc * nr * nh, wids);
    }
    NEMO_CUDA_CHECK(cudaGetLastError());
}

}  // namespace nemo_speech::kernels
