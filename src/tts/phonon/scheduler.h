// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// In-flight batching for Phonon on the GPU. Concurrent requests share every flow-LM step and every
// Mimi decode:
//   * a stepper thread admits requests into KV slots (prefill on the single-stream staging FlowLm,
//     then a copy into the slot), and steps all active streams together through FlowBatch, up to
//     its pipeline depth ahead; each stream draws its own noise, keeps its own EOS countdown and
//     frame budget, and rewinds its own RNG on stop, so its latents are bit-identical to a solo
//     run with the same text, voice and seed;
//   * a codec thread decodes the latents of many streams per call (MimiDecoder slots);
//   * PCM is handed to each request's own thread, which runs its callback, so a slow consumer
//     never stalls the shared threads.
// Streams join and leave at step boundaries; requests beyond the slot count wait in FIFO order.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "phonon/runtime.h"

struct ggml_context;
struct ggml_tensor;
struct ggml_backend_buffer;

namespace nemo_speech::tts::phonon {

class Model;
class FlowLm;
class FlowBatch;
class MimiDecoder;
struct ChunkPlan;

struct SchedulerConfig {
    int max_queue = 0;        // requests waiting for a slot; 0 = unlimited
    int codec_min_batch = 4;  // frames per Mimi decode after a stream's first audio
    bool verbose = false;
};

class Scheduler {
   public:
    // `staging` is the single-stream FlowLm used for prefill (the scheduler owns its use from now
    // on); `flow` and `mimi` have one slot per concurrent stream.
    Scheduler(
        const Model& model, FlowLm& staging, std::unique_ptr<FlowBatch> flow,
        std::unique_ptr<MimiDecoder> mimi, const SchedulerConfig& cfg);
    ~Scheduler();
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    int max_streams() const;
    // Runs one request to completion; blocks the calling thread, which also runs on_pcm. on_frame
    // (a testing hook) runs on the stepper thread. Throws std::runtime_error when the wait queue
    // is full.
    PhononSynthesisStats run(
        const std::vector<ChunkPlan>& chunks, int voice, const PhononSynthesisOptions& opts,
        const PhononRuntime::PcmCallback& on_pcm, const PhononRuntime::FrameCallback& on_frame);

   private:
    struct Request;
    void stepper_loop();
    void codec_loop();
    bool start_chunk(Request& r);
    // Batched form (fused prefill): voice prefix copies, then one prefill of every stream's text.
    void start_chunks(std::vector<Request*>& rs);
    bool fused_prefill_ = false;
    // Chunk-tail residues (< frames latents, then a marker): 0 = as before, 1 = pad into the
    // current decode, 2 = decode them first in their own round (PHONON_CODEC_RESIDUE).
    int codec_residue_ = 0;
    int codec_first_ = 1;  // frames of a stream's first decode (PHONON_CODEC_FIRST)
    int codec_ramp_ = 2;   // frames of a stream's second decode (PHONON_CODEC_RAMP; 0 = off)
    // PHONON_SCHED_SPLIT_LOCK=1: each request's PCM queue has its own mutex, so request threads
    // never take mu_ after admission; the codec builds PCM outside every lock, and the stepper
    // queues a prefill batch's chunk starts under one lock.
    bool split_lock_ = false;
    // Voice-prefix cache (PHONON_VOICE_CACHE, default on with the batched prefill): every voice's
    // prefix KV rows, computed once at startup, so a stream starts from its voice without
    // re-prefilling the staging sequence (which stalls the stepper on every voice switch).
    void build_voice_cache();
    std::vector<std::vector<ggml_tensor*>> voice_k_, voice_v_;  // [voice][layer]
    std::vector<int> voice_rows_;
    ggml_context* voice_ctx_ = nullptr;
    ggml_backend_buffer* voice_buf_ = nullptr;
    void finish_flow(Request& r);
    void release_slot(Request& r);
    // A worker thread is leaving (error or shutdown); the last one fails every pending request.
    void thread_exit(std::exception_ptr e);

    const Model& model_;
    FlowLm& staging_;
    std::unique_ptr<FlowBatch> flow_;
    std::unique_ptr<MimiDecoder> mimi_;
    SchedulerConfig cfg_;

    // Shared state (mu_): admission queue, free slots, codec work, shutdown.
    std::mutex mu_;
    std::condition_variable step_cv_;   // stepper: new request or a freed slot
    std::condition_variable codec_cv_;  // codec: new latents or markers
    std::deque<Request*> waiting_;
    std::vector<int> free_slots_;
    std::vector<Request*> codec_streams_;  // requests with codec work pending or in progress
    bool stop_ = false;
    int running_ = 0;            // worker threads still running
    std::exception_ptr broken_;  // a device failure: every later request fails with it

    // Stepper-thread state.
    std::vector<Request*> active_;  // streams with a slot (stepping, draining or between chunks)
    std::deque<std::vector<Request*>> in_flight_;  // per queued step: its streams in order
    int staging_voice_ = -1;
    int staging_rows_ = 0;

    std::thread stepper_;
    std::thread codec_;
};

}  // namespace nemo_speech::tts::phonon
