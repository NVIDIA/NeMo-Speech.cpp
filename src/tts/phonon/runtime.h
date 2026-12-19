// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Phonon synthesis runtime: text -> chunks -> flow LM frames -> Mimi PCM, streamed through a
// callback. Request semantics follow the reference (xn-ptts synth.rs): one RNG per request shared
// across chunks, each chunk restarts from the voice-primed KV prefix with a fresh Mimi state.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace nemo_speech::tts::phonon {

class Model;
class FlowLm;
class MimiDecoder;
struct ChunkPlan;
class BatchEngine;

// True when `path` is a GGUF whose general.architecture is "phonon".
bool is_phonon_gguf(const std::string& path);

struct PhononRuntimeConfig {
    std::string model_path;
    bool use_gpu = true;
    int gpu_device = 0;
    int flow_threads = 0;
    int codec_threads = 0;
    int kv_capacity = 1280;
    int codec_min_batch = 0;  // frames per Mimi decode after the first audio; 0 = auto
    // GPU: concurrent requests stepped together (in-flight batching), up to 32; 1 runs requests
    // one at a time. Requests beyond it wait for a free stream (max_queue: 0 = no limit).
    int max_streams = 16;
    int max_queue = 0;
    bool verbose = false;
};

struct PhononSynthesisOptions {
    std::string voice;  // empty = "default" voice, else the first
    std::string language = "en";
    float temperature = -1.0f;  // < 0: model default (0.3)
    uint64_t seed = 4242424242424242ULL;
    const std::vector<float>* replay_noise = nullptr;  // testing: replayed (cycled) noise values
};

struct PhononSynthesisStats {
    double ttfa_ms = 0.0;
    double total_ms = 0.0;
    double queue_ms = 0.0;  // in-flight batching: wait for a free stream
    double prep_ms = 0.0;
    double plan_ms = 0.0;  // text planning in synthesize() (part of prep_ms and ttfa_ms)
    double flow_ms = 0.0;
    double codec_ms = 0.0;
    double audio_seconds = 0.0;
    uint64_t samples = 0;
    int frames = 0;
    int chunks = 0;
    int text_tokens = 0;
    bool cancelled = false;
};

class PhononRuntime {
   public:
    // pcm: float samples in [-1, 1]; return false to cancel.
    using PcmCallback = std::function<bool(const float* pcm, size_t n)>;
    // Per frame: latent [ldim] and the raw EOS logit (testing/parity hooks).
    using FrameCallback = std::function<void(int chunk, int frame, const float* latent, float eos)>;

    explicit PhononRuntime(const PhononRuntimeConfig& cfg);
    ~PhononRuntime();

    int sample_rate() const;
    double frame_rate() const;
    const std::vector<std::string>& voice_names() const;
    const std::string& model_name() const;
    const Model& model() const { return *model_; }
    // Concurrent requests batched together (1 when requests run one at a time).
    int max_streams() const;
    // False once the GPU batching engine stopped on a fault (every later request fails until the
    // runtime is recreated); for readiness probes.
    bool healthy() const;
    std::string default_voice() const;
    int find_voice(const std::string& name) const;  // -1 if unknown or ambiguous
    const std::vector<std::string>& languages() const;

    // Normalize (`language`: en/fr/de/es/pt or none) and split into model-sized chunks.
    std::vector<ChunkPlan> plan(const std::string& text, const std::string& language) const;

    PhononSynthesisStats synthesize(
        const std::string& text, const PhononSynthesisOptions& opts, const PcmCallback& on_pcm,
        const FrameCallback& on_frame = {});
    PhononSynthesisStats synthesize_chunks(
        const std::vector<ChunkPlan>& chunks, const PhononSynthesisOptions& opts,
        const PcmCallback& on_pcm, const FrameCallback& on_frame = {});

   private:
    void prime_voice(int voice);
    PhononSynthesisStats synthesize_locked(
        const std::vector<ChunkPlan>& chunks, const PhononSynthesisOptions& opts,
        const PcmCallback& on_pcm, const FrameCallback& on_frame);
    void executor_loop();

    PhononRuntimeConfig cfg_;
    std::unique_ptr<Model> model_;
    std::unique_ptr<FlowLm> flow_;
    std::unique_ptr<MimiDecoder> mimi_;
    std::unique_ptr<BatchEngine> engine_;  // GPU in-flight batching (uses flow_ for prefill)
    std::mutex mutex_;
    int primed_voice_ = -1;
    int voice_rows_ = 0;
    bool flow_broken_ = false;  // flow_ may hold a failed request's steps: rebuilt before reuse
    std::atomic<int> serial_requests_{0};  // one-at-a-time path: running and waiting (max_queue)

    // CPU only: requests run on this one thread. ggml-cpu's OpenMP thread teams belong to the
    // calling thread, so a server handing requests to whichever of its threads is free would
    // otherwise keep switching between cold teams (about 30% slower through riva_server).
    std::thread executor_;
    std::mutex executor_mutex_;
    std::condition_variable executor_cv_;
    std::function<void()> executor_task_;
    bool executor_stop_ = false;
};

}  // namespace nemo_speech::tts::phonon
