// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Settings of the MagpieTTS in-flight batching engine (see GOAL.md).
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "batching/scheduler.h"
#include "model.h"

namespace nemo_speech::tts {

struct MagpieBatchConfig {
    // Requests decoding together (slots of the K/V arenas). Each one owns its self-attention
    // cache rows and its cross-attention (text) rows until it finishes.
    int max_slots = 8;
    // NanoCodec lanes (CUDA streams) for the requests' audio; 0 = auto (one per slot, 4 to 64).
    int codec_lanes = 0;
    // CUDA: run the baked-context prefill and slot seeding on a worker thread with its own stream,
    // alongside decode steps (see MagpieBatchModelBackend::prefillsAsync).
    bool async_prefill = false;
    // CUDA: decode the requests' audio chunks together in batched NanoCodec calls.
    bool codec_batch = false;
    // Fused CUDA kernels: keep the self-attention K/V arenas in F16 (half the attention reads;
    // the audio differs slightly from the F32 arenas'). Requires the fused kernels.
    bool kv_f16 = false;
    // Decode each request's first audio chunk on a dedicated highest-priority codec stream.
    bool codec_priority_first_chunk = false;
    // CFG prefill over the text padded to a length bucket, with the padding masked, as prebuilt
    // graphs replayed as CUDA graphs (MagpieDecoder::prefillPairBucketed). Faster, but not
    // bit-identical to the serial runtime's prefill; the runtime turns it on.
    bool prefill_buckets = false;
    // CUDA, CFG, fused sampling: prefill the rows admitted together in one batched pass
    // (MagpieDecoder::prefillBatched); the requests then defer their text encoder to it.
    bool batched_prefill = false;
    // Every request of the engine runs classifier-free guidance (two lanes per request:
    // conditional and unconditional), or none does (one lane).
    bool use_cfg = true;
    // Decode-step graph shapes: a step with B active requests runs the smallest bucket >= B,
    // the tail padded with the reserved dummy slot. Must be ascending; the largest bucket must
    // be >= max_slots (it is raised to max_slots otherwise).
    std::vector<int> buckets = {1, 2, 4, 8, 16};
    // Text rows per slot of the cross-attention arena: the longest text window (longform
    // history + chunk tokens) a request may use.
    int text_capacity = 512;
    // Decoder steps (stacked frames) a request may take per text chunk; 0 = the model's
    // max_decoder_steps. Sizes the per-slot self-attention ring cache.
    int max_decoder_positions = 0;
    // Prefill work (text encoder + baked-context decoder prefill + first frame) the scheduler
    // runs between two decode steps, and how many decode steps may run back to back while
    // requests wait for prefill.
    int max_prefills_per_iter = 2;
    int burst_prefills_per_iter = 0;  // see batching::SchedulerConfig
    int max_decode_steps_before_prefill = 1;
    // Requests waiting for a slot; submissions beyond it are rejected.
    size_t max_queue_depth = 256;
    // CPU threads for CPU backends (encoder, decoder, local transformer).
    int threads = 4;
    magpietts_backend_preference lt_backend = MAGPIETTS_BACKEND_AUTO;
    magpietts_backend_preference sampling_backend = MAGPIETTS_BACKEND_AUTO;
    bool lt_fp32 = false;
    // Use the fused CUDA kernels (Q8_0 models on sm_80+) when available.
    bool use_fused_kernels = true;

    batching::SchedulerConfig schedulerConfig() const {
        batching::SchedulerConfig c;
        c.max_slots = max_slots;
        c.max_prefills_per_iter = max_prefills_per_iter;
        c.burst_prefills_per_iter = burst_prefills_per_iter;
        c.max_decode_steps_before_prefill = max_decode_steps_before_prefill;
        // Leave room to reuse every decoder slot while a full batch drains its codec workers.
        c.max_live_requests = 2 * static_cast<size_t>(std::max(0, max_slots));
        c.max_queue_depth = max_queue_depth;
        return c;
    }
};

}  // namespace nemo_speech::tts
