// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "phonon/runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>

#include "phonon/batch_engine.h"
#include "phonon/model.h"
#include "phonon/rng.h"
#include "phonon/text.h"

#ifdef PHONON_CUDA_STEP
#include <nvtx3/nvToolsExt.h>  // phase range for nsys (no-op without a tool)
#endif

namespace nemo_speech::tts::phonon {

namespace {

using Clock = std::chrono::steady_clock;

double
ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// The batching engine's settings. Evaluation overrides stay available as environment variables:
// PHONON_FUSED_PREFILL=0, PHONON_VOICE_CACHE=0, PHONON_CODEC_RESIDUE=pad, PHONON_CODEC_FIRST=N
// (frames of a stream's first Mimi decode), PHONON_CODEC_RAMP=N (of its second; 0 = off).
BatchEngineConfig
batch_engine_config(const PhononRuntimeConfig& cfg) {
    auto env_int = [](const char* name, int fallback) {
        const char* v = std::getenv(name);
        return v && *v ? std::atoi(v) : fallback;
    };
    BatchEngineConfig ec;
    ec.max_queue = cfg.max_queue;
    ec.codec_min_batch = std::clamp(
        cfg.codec_min_batch > 0 ? cfg.codec_min_batch : 4, 1, MimiDecoder::kMaxStreamFrames);
    // Startup ramp: the first decode is one frame (80 ms of audio), so the second must land within
    // 80 ms of it; waiting for a full codec_min_batch of frames there set the run's worst slack
    // (headroom -3 ms at 512 streams on H100, +19 ms with the ramp).
    ec.codec_ramp_frames = std::clamp(env_int("PHONON_CODEC_RAMP", 2), 0, ec.codec_min_batch);
    // More first-decode frames raise TTFA by about one per-stream step interval each and add 80 ms
    // of audio to the first delivery, which is what the next delivery has to beat (headroom).
    ec.codec_first_frames =
        std::clamp(env_int("PHONON_CODEC_FIRST", 1), 1, MimiDecoder::kMaxStreamFrames);
    const char* residue = std::getenv("PHONON_CODEC_RESIDUE");
    ec.codec_pad_residues = residue && std::string(residue) == "pad";
    ec.fused_prefill = env_int("PHONON_FUSED_PREFILL", 1) != 0;
    ec.voice_cache = env_int("PHONON_VOICE_CACHE", 1) != 0;
    ec.verbose = cfg.verbose;
    return ec;
}

}  // namespace

PhononRuntime::PhononRuntime(const PhononRuntimeConfig& cfg) : cfg_(cfg) {
    ModelOptions mo;
    mo.use_gpu = cfg.use_gpu;
    mo.gpu_device = cfg.gpu_device;
    mo.flow_threads = cfg.flow_threads;
    mo.codec_threads = cfg.codec_threads;
    mo.verbose = cfg.verbose;
    model_ = Model::load(cfg.model_path, mo);
    flow_ = std::make_unique<FlowLm>(*model_, cfg.kv_capacity);
    if (model_->is_gpu() && cfg.max_streams > 1) {
        constexpr int kMaxStreams = 2048;  // fused flow step kMaxBatch
        const int n = std::min(cfg.max_streams, kMaxStreams);
        if (cfg.max_streams > kMaxStreams) {
            std::fprintf(
                stderr, "phonon: max_streams %d clamped to %d\n", cfg.max_streams, kMaxStreams);
        }
        if (auto batch = FlowBatch::create(*model_, cfg.kv_capacity, n)) {
            auto mimi = std::make_unique<MimiDecoder>(*model_, n);
            if (cfg.verbose) {
                std::fprintf(
                    stderr,
                    "phonon: in-flight batching, %d streams: flow KV %.1f MiB, Mimi state %.1f "
                    "MiB, "
                    "Mimi compute %.1f MiB\n",
                    n, batch->state_bytes() / 1048576.0, mimi->state_bytes() / 1048576.0,
                    mimi->compute_bytes() / 1048576.0);
            }
            engine_ = std::make_unique<BatchEngine>(
                *model_, *flow_, std::move(batch), std::move(mimi), batch_engine_config(cfg));
        }
    }
    if (!engine_)
        mimi_ = std::make_unique<MimiDecoder>(*model_);
    if (!model_->is_gpu())
        executor_ = std::thread([this] { executor_loop(); });
}

PhononRuntime::~PhononRuntime() {
    if (executor_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(executor_mutex_);
            executor_stop_ = true;
        }
        executor_cv_.notify_all();
        executor_.join();
    }
}

void
PhononRuntime::executor_loop() {
    std::unique_lock<std::mutex> lk(executor_mutex_);
    for (;;) {
        executor_cv_.wait(lk, [&] { return executor_stop_ || executor_task_; });
        if (!executor_task_)
            return;
        auto task = std::move(executor_task_);
        executor_task_ = nullptr;
        lk.unlock();
        task();
        lk.lock();
    }
}

int
PhononRuntime::max_streams() const {
    return engine_ ? engine_->max_streams() : 1;
}

bool
PhononRuntime::healthy() const {
    return !engine_ || engine_->healthy();
}

int
PhononRuntime::sample_rate() const {
    return model_->hparams().sample_rate;
}

double
PhononRuntime::frame_rate() const {
    return model_->hparams().frame_rate;
}

const std::vector<std::string>&
PhononRuntime::voice_names() const {
    return model_->voice_names();
}

const std::string&
PhononRuntime::model_name() const {
    return model_->name();
}

std::string
PhononRuntime::default_voice() const {
    const auto& names = model_->voice_names();
    for (const std::string& n : names) {
        if (n == "default")
            return n;
    }
    return names.empty() ? std::string() : names.front();
}

void
PhononRuntime::prime_voice(int voice) {
    if (voice == primed_voice_)
        return;
    const std::vector<float> emb = model_->voice_embedding(voice);
    const int rows = model_->voice_frames(voice);
    flow_->prefill_embeddings(emb.data(), rows, 0);
    flow_->set_voice(voice);  // voice-table checkpoints: the voice is the input bias
    primed_voice_ = voice;
    voice_rows_ = rows;
}

int
PhononRuntime::find_voice(const std::string& name) const {
    return model_->find_voice(name);
}

const std::vector<std::string>&
PhononRuntime::languages() const {
    return model_->languages();
}

std::vector<ChunkPlan>
PhononRuntime::plan(const std::string& text, const std::string& language) const {
    return plan_chunks(model_->tokenizer(), text, language, model_->hparams().frame_rate);
}

PhononSynthesisStats
PhononRuntime::synthesize(
    const std::string& text, const PhononSynthesisOptions& opts, const PcmCallback& on_pcm,
    const FrameCallback& on_frame) {
    const auto t0 = Clock::now();
#ifdef PHONON_CUDA_STEP
    nvtxRangePushA("plan");
#endif
    const std::vector<ChunkPlan> chunks = plan(text, opts.language);
#ifdef PHONON_CUDA_STEP
    nvtxRangePop();
#endif
    const double plan_ms = ms_since(t0);
    PhononSynthesisStats st = synthesize_chunks(chunks, opts, on_pcm, on_frame);
    st.prep_ms += plan_ms;
    st.plan_ms = plan_ms;
    st.ttfa_ms += plan_ms;
    st.total_ms += plan_ms;
    return st;
}

PhononSynthesisStats
PhononRuntime::synthesize_chunks(
    const std::vector<ChunkPlan>& chunks, const PhononSynthesisOptions& opts,
    const PcmCallback& on_pcm, const FrameCallback& on_frame) {
    if (engine_) {
        const std::string voice_name = opts.voice.empty() ? default_voice() : opts.voice;
        const int voice = model_->find_voice(voice_name);
        if (voice < 0) {
            std::string known;
            for (const std::string& n : model_->voice_names())
                known += (known.empty() ? "" : ", ") + n;
            throw std::invalid_argument(
                "unknown voice '" + voice_name + "'; known voices: " + known);
        }
        return engine_->run(chunks, voice, opts, on_pcm, on_frame);
    }
    // One request runs at a time; at most max_queue wait for it.
    int n = serial_requests_.load();
    do {
        if (cfg_.max_queue > 0 && int64_t{n} >= int64_t{1} + cfg_.max_queue)
            throw std::runtime_error("phonon: too many requests waiting for a stream slot");
    } while (!serial_requests_.compare_exchange_weak(n, n + 1));
    struct Admitted {
        std::atomic<int>& n;
        ~Admitted() { --n; }
    } admitted{serial_requests_};
    std::lock_guard<std::mutex> lock(mutex_);
    if (!executor_.joinable())
        return synthesize_locked(chunks, opts, on_pcm, on_frame);
    std::packaged_task<PhononSynthesisStats()> task(
        [&] { return synthesize_locked(chunks, opts, on_pcm, on_frame); });
    auto result = task.get_future();
    {
        std::lock_guard<std::mutex> lk(executor_mutex_);
        executor_task_ = [&task] { task(); };
    }
    executor_cv_.notify_all();
    return result.get();
}

PhononSynthesisStats
PhononRuntime::synthesize_locked(
    const std::vector<ChunkPlan>& chunks, const PhononSynthesisOptions& opts,
    const PcmCallback& on_pcm, const FrameCallback& on_frame) {
    PhononSynthesisStats st;
    const auto t0 = Clock::now();
    const Hparams& h = model_->hparams();
    if (chunks.empty())
        throw std::invalid_argument("nothing to synthesize: the text is empty");

    const std::string voice_name = opts.voice.empty() ? default_voice() : opts.voice;
    const int voice = model_->find_voice(voice_name);
    if (voice < 0) {
        std::string known;
        for (const std::string& n : model_->voice_names()) known += (known.empty() ? "" : ", ") + n;
        throw std::invalid_argument("unknown voice '" + voice_name + "'; known voices: " + known);
    }
    if (flow_broken_) {
        // A failed request left steps queued that could not be collected: start over.
        flow_.reset();
        primed_voice_ = -1;
        flow_ = std::make_unique<FlowLm>(*model_, cfg_.kv_capacity);
        flow_broken_ = false;
    }
    prime_voice(voice);
    st.prep_ms = ms_since(t0);

    const float temperature = opts.temperature < 0.0f ? h.default_temperature : opts.temperature;
    NormalRng rng(temperature, opts.seed);
    size_t replay_index = 0;
    const int ldim = h.ldim;
    const int frame_samples = h.frame_samples();

    // Codec worker: decodes every latent already queued in one call (powers of two up to
    // kMaxBatch, never waiting for a batch to fill) while the flow LM keeps stepping. A chunk
    // boundary resets the decoder and ends the batch.
    struct Item {
        bool chunk_start = false;
        std::vector<float> latent;
    };
    std::mutex qm;
    std::condition_variable qcv;
    std::deque<Item> queue;
    bool done = false, cancelled = false, first_decoded = false;
    std::exception_ptr codec_error;
    double codec_ms = 0.0;
    uint64_t samples = 0;
    const size_t min_batch =
        (size_t)(cfg_.codec_min_batch > 0 ? cfg_.codec_min_batch : (model_->is_gpu() ? 4 : 2));
    // Allocated before the worker starts: past that point, failures go through the catch below.
    std::vector<float> noise(ldim), discard(ldim);
    int outstanding = 0;  // flow steps submitted and not collected
    std::thread worker([&]() {
        std::vector<float> lat, pcm;
        try {
            for (;;) {
                std::vector<Item> batch;
                {
                    std::unique_lock<std::mutex> lk(qm);
                    // After the first audio, wait for a few frames (or a chunk end) so each decode
                    // amortizes its fixed cost; the flow LM runs far ahead of real time.
                    qcv.wait(lk, [&] {
                        if (done || cancelled)
                            return true;
                        if (queue.empty())
                            return false;
                        if (!first_decoded || queue.front().chunk_start)
                            return true;
                        size_t n = 0;
                        while (n < queue.size() && !queue[n].chunk_start) ++n;
                        return n >= min_batch || n < queue.size();
                    });
                    if (cancelled || (queue.empty() && done))
                        break;
                    if (queue.front().chunk_start) {
                        queue.pop_front();
                        mimi_->reset();
                        continue;
                    }
                    size_t avail = 0;
                    while (avail < queue.size() && !queue[avail].chunk_start) ++avail;
                    size_t take = 1;
                    while (take * 2 <= std::min<size_t>(avail, MimiDecoder::kMaxBatch)) take *= 2;
                    for (size_t i = 0; i < take; ++i) {
                        batch.push_back(std::move(queue.front()));
                        queue.pop_front();
                    }
                }
                lat.resize(batch.size() * ldim);
                for (size_t i = 0; i < batch.size(); ++i) {
                    std::copy(
                        batch[i].latent.begin(), batch[i].latent.end(), lat.begin() + i * ldim);
                }
                pcm.resize(batch.size() * frame_samples);
                const auto tc = Clock::now();
                mimi_->decode(lat.data(), (int)batch.size(), pcm.data());
                codec_ms += ms_since(tc);
                const bool keep = !on_pcm || on_pcm(pcm.data(), pcm.size());
                std::lock_guard<std::mutex> lk(qm);
                samples += pcm.size();
                if (!first_decoded) {
                    first_decoded = true;
                    st.ttfa_ms = ms_since(t0);
                }
                if (!keep)
                    cancelled = true;
                qcv.notify_all();
            }
        }
        catch (...) {
            std::lock_guard<std::mutex> lk(qm);
            codec_error = std::current_exception();
            cancelled = true;
            qcv.notify_all();
        }
    });
    auto push = [&](Item&& it) {
        std::lock_guard<std::mutex> lk(qm);
        queue.push_back(std::move(it));
        qcv.notify_all();
    };
    auto is_cancelled = [&]() {
        std::lock_guard<std::mutex> lk(qm);
        return cancelled;
    };

    try {
        for (size_t ci = 0; ci < chunks.size() && !is_cancelled(); ++ci) {
            const ChunkPlan& chunk = chunks[ci];
            const int text_pos = voice_rows_;
            const int needed = text_pos + (int)chunk.tokens.size() + chunk.frame_budget;
            const int n_kv = flow_->bucket(needed);
            auto tf = Clock::now();
            flow_->prefill_tokens(chunk.tokens, text_pos);
            flow_->reset_latent();
            st.flow_ms += ms_since(tf);
            push(Item{true, {}});
            st.text_tokens += (int)chunk.tokens.size();
            int pos = text_pos + (int)chunk.tokens.size();
            EosPolicy eos{chunk.frames_after_eos};
            // Steps are queued up to the flow LM's pipeline depth ahead of their results (the
            // previous latent stays on the device), so the host round trip is off the critical
            // path. On EOS the speculative steps are dropped and the RNG rewound to just after the
            // last kept frame's draw, which keeps output identical to stepping one at a time.
            const int depth = flow_->pipeline_depth();
            std::deque<std::pair<NormalRng, size_t>> snaps;
            int submitted = 0, collected = 0;
            bool stop = false;
            while (collected < chunk.frame_budget && !stop) {
                while (submitted < chunk.frame_budget && submitted - collected < depth) {
                    if (opts.replay_noise && !opts.replay_noise->empty()) {
                        for (int i = 0; i < ldim; ++i) {
                            noise[i] =
                                (*opts.replay_noise)[replay_index++ % opts.replay_noise->size()];
                        }
                    } else {
                        rng.fill(noise.data(), (size_t)ldim);
                    }
                    tf = Clock::now();
                    flow_->submit(pos + submitted, n_kv, noise.data());
                    ++outstanding;
                    st.flow_ms += ms_since(tf);
                    snaps.emplace_back(rng, replay_index);
                    ++submitted;
                }
                Item it;
                it.latent.resize(ldim);
                tf = Clock::now();
                const float logit = flow_->collect(it.latent.data());
                --outstanding;
                st.flow_ms += ms_since(tf);
                const auto after = snaps.front();
                snaps.pop_front();
                if (on_frame)
                    on_frame((int)ci, collected, it.latent.data(), logit);
                push(std::move(it));
                ++collected;
                ++st.frames;
                if (st.frames == 1 && !model_->is_gpu()) {
                    // As the reference: hold the second step until the first audio is out, so
                    // the first decode (all TTFA waits on) does not compete for the CPU.
                    std::unique_lock<std::mutex> lk(qm);
                    qcv.wait(lk, [&] { return first_decoded || cancelled; });
                }
                if (is_cancelled())
                    stop = true;
                if (eos.should_stop(logit > h.eos_threshold)) {
                    stop = true;
                    rng = after.first;
                    replay_index = after.second;
                }
            }
            while (collected < submitted) {
                flow_->collect(discard.data());
                --outstanding;
                ++collected;
            }
            ++st.chunks;
        }
    }
    catch (...) {
        {
            std::lock_guard<std::mutex> lk(qm);
            cancelled = true;
            qcv.notify_all();
        }
        worker.join();
        // Retire the steps still queued (pipelined), so the next request does not collect them.
        try {
            for (; outstanding > 0; --outstanding) flow_->collect(discard.data());
        }
        catch (...) {
            flow_broken_ = true;
        }
        throw;
    }
    {
        std::lock_guard<std::mutex> lk(qm);
        done = true;
        qcv.notify_all();
    }
    worker.join();
    if (codec_error)
        std::rethrow_exception(codec_error);
    st.cancelled = cancelled;
    st.codec_ms = codec_ms;
    st.samples = samples;
    st.total_ms = ms_since(t0);
    st.audio_seconds = (double)st.samples / h.sample_rate;
    return st;
}

}  // namespace nemo_speech::tts::phonon
