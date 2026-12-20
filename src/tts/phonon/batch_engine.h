// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// In-flight batching for Phonon on the GPU, on the shared batching runtime (src/batching,
// docs/development/batching.md). Concurrent requests share every flow-LM step and every Mimi
// decode:
//   * the batching::Scheduler admits requests into KV slots, prefills their text chunks (one
//     batched prefill of every starting stream, from a cached voice prefix) and steps all active
//     streams together through FlowBatch, pipelined up to its depth; each stream draws its own
//     noise, keeps its own EOS countdown and frame budget, and rewinds its own RNG on stop, so its
//     latents are bit-identical to a solo run with the same text, voice and seed;
//   * a batching::StreamStage decodes the latents of many streams per Mimi call (the stream's
//     Mimi state lives in its KV slot's index, so a slot is reused only after its audio drained);
//   * PCM is handed to each request's own thread, which runs its callback, so a slow consumer
//     never stalls the shared threads.
// Streams join and leave at step boundaries; requests beyond the slot count wait in FIFO order.
#pragma once

#include <memory>
#include <vector>

#include "phonon/runtime.h"

namespace nemo_speech::tts::phonon {

class Model;
class FlowLm;
class FlowBatch;
class MimiDecoder;
struct ChunkPlan;

struct BatchEngineConfig {
    int max_queue = 0;           // requests waiting for a slot; 0 = unlimited
    int codec_min_batch = 4;     // frames per Mimi decode after a stream's first audio
    int codec_first_frames = 1;  // frames of a stream's first Mimi decode (time to first audio)
    int codec_ramp_frames = 2;   // frames of its second decode (0 = codec_min_batch)
    bool codec_pad_residues = false;  // a chunk's last frames are padded into the current decode
    bool fused_prefill = true;  // one batched prefill of every starting stream (when supported)
    bool voice_cache = true;    // every voice's prefix KV rows computed once (fused prefill)
    bool verbose = false;
};

class BatchEngine {
   public:
    // `staging` is the single-stream FlowLm used for (unfused) prefill and the voice cache; `flow`
    // and `mimi` have one slot per concurrent stream.
    BatchEngine(
        const Model& model, FlowLm& staging, std::unique_ptr<FlowBatch> flow,
        std::unique_ptr<MimiDecoder> mimi, const BatchEngineConfig& config);
    ~BatchEngine();
    BatchEngine(const BatchEngine&) = delete;
    BatchEngine& operator=(const BatchEngine&) = delete;

    int max_streams() const;
    // False once the shared scheduler, the flow step (a device failure) or the Mimi stage stopped
    // on a fault: every later request fails until the engine is rebuilt (readiness probes should
    // report it). A request-local error (e.g. a sequence over the KV capacity) leaves it true.
    bool healthy() const;
    // Runs one request to completion; blocks the calling thread, which also runs on_pcm. on_frame
    // (a testing hook) runs on the scheduler thread. Throws std::runtime_error when the wait queue
    // is full (max_queue requests beyond the stream slots) or the engine is not healthy().
    PhononSynthesisStats run(
        const std::vector<ChunkPlan>& chunks, int voice, const PhononSynthesisOptions& opts,
        const PhononRuntime::PcmCallback& on_pcm, const PhononRuntime::FrameCallback& on_frame);

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nemo_speech::tts::phonon
