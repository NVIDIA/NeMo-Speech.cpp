// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "phonon/scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <utility>

#include "phonon/model.h"
#include "phonon/rng.h"
#include "phonon/text.h"

namespace nemo_speech::tts::phonon {

namespace {

using Clock = std::chrono::steady_clock;

double
ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

enum ItemKind { kLatent = 0, kChunkStart = 1, kEnd = 2 };

}  // namespace

struct Scheduler::Request {
    Request(float temperature, uint64_t seed) : rng(temperature, seed) {}

    // Inputs.
    const std::vector<ChunkPlan>* chunks = nullptr;
    int voice = 0;
    NormalRng rng;
    const std::vector<float>* replay = nullptr;
    size_t replay_index = 0;
    const PhononRuntime::FrameCallback* on_frame = nullptr;
    Clock::time_point t0;
    std::atomic<bool> cancelled{false};

    // Stepper thread.
    int slot = -1;
    size_t chunk = 0;
    int pos0 = 0;  // KV row of the chunk's first frame
    int submitted = 0;
    int collected = 0;
    EosPolicy eos{1};
    std::deque<std::pair<NormalRng, size_t>> snaps;  // RNG state after each queued step's draw
    bool needs_start = true;  // the current chunk still needs its prefill and slot copy
    bool chunk_done = false;  // stopped; speculative steps may still be in flight
    int in_flight = 0;

    // Shared (Scheduler::mu_).
    struct Item {
        int kind = kLatent;
        std::vector<float> latent;
    };
    std::deque<Item> codec_q;
    bool first_audio = false;  // codec: the stream's first decode is done
    int slot_refs = 0;         // flow + codec
    std::deque<std::vector<float>> pcm;
    bool finished = false;
    std::exception_ptr error;
    std::condition_variable out_cv;

    // Stats: flow fields by the stepper, codec fields by the codec thread; read after finished.
    PhononSynthesisStats st;
};

Scheduler::Scheduler(
    const Model& model, FlowLm& staging, std::unique_ptr<FlowBatch> flow, std::unique_ptr<MimiDecoder> mimi,
    const SchedulerConfig& cfg)
    : model_(model), staging_(staging), flow_(std::move(flow)), mimi_(std::move(mimi)), cfg_(cfg) {
    if (!flow_ || !mimi_ || mimi_->n_slots() < flow_->n_slots()) {
        throw std::invalid_argument("phonon: scheduler needs flow and Mimi slots");
    }
    cfg_.codec_min_batch = std::clamp(cfg_.codec_min_batch, 1, MimiDecoder::kMaxStreamFrames);
    for (int s = flow_->n_slots() - 1; s >= 0; --s) free_slots_.push_back(s);
    running_ = 2;
    stepper_ = std::thread([this] { stepper_loop(); });
    codec_ = std::thread([this] { codec_loop(); });
}

Scheduler::~Scheduler() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    step_cv_.notify_all();
    codec_cv_.notify_all();
    if (stepper_.joinable()) stepper_.join();
    if (codec_.joinable()) codec_.join();
}

int
Scheduler::max_streams() const {
    return flow_->n_slots();
}

PhononSynthesisStats
Scheduler::run(
    const std::vector<ChunkPlan>& chunks, int voice, const PhononSynthesisOptions& opts,
    const PhononRuntime::PcmCallback& on_pcm, const PhononRuntime::FrameCallback& on_frame) {
    if (chunks.empty()) throw std::invalid_argument("nothing to synthesize: the text is empty");
    const Hparams& h = model_.hparams();
    const float temperature = opts.temperature < 0.0f ? h.default_temperature : opts.temperature;
    Request r(temperature, opts.seed);
    r.chunks = &chunks;
    r.voice = voice;
    r.replay = opts.replay_noise && !opts.replay_noise->empty() ? opts.replay_noise : nullptr;
    r.on_frame = on_frame ? &on_frame : nullptr;
    r.t0 = Clock::now();
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (broken_) std::rethrow_exception(broken_);
        if (stop_) throw std::runtime_error("phonon: the scheduler is shutting down");
        if (cfg_.max_queue > 0 && free_slots_.empty() && (int)waiting_.size() >= cfg_.max_queue) {
            throw std::runtime_error("phonon: too many requests waiting for a stream slot");
        }
        waiting_.push_back(&r);
    }
    step_cv_.notify_all();

    // Deliver PCM on this thread until the scheduler is done with the request.
    double ttfa = 0.0;
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        r.out_cv.wait(lk, [&] { return !r.pcm.empty() || r.finished; });
        if (r.pcm.empty()) break;
        std::vector<float> chunk = std::move(r.pcm.front());
        r.pcm.pop_front();
        lk.unlock();
        if (!r.cancelled.load()) {
            if (ttfa == 0.0) ttfa = ms_since(r.t0);
            if (on_pcm && !on_pcm(chunk.data(), chunk.size())) r.cancelled = true;
        }
        lk.lock();
    }
    lk.unlock();
    if (r.error) std::rethrow_exception(r.error);
    PhononSynthesisStats st = r.st;
    st.ttfa_ms = ttfa;
    st.total_ms = ms_since(r.t0);
    st.cancelled = r.cancelled.load();
    st.audio_seconds = (double)st.samples / h.sample_rate;
    return st;
}

// Prefill the current chunk on the staging FlowLm and copy its KV rows into the stream's slot.
// Returns false (with the request's error set) if the chunk cannot run.
bool
Scheduler::start_chunk(Request& r) {
    const ChunkPlan& c = (*r.chunks)[r.chunk];
    const auto t = Clock::now();
    try {
        flow_->wait_staging();  // the previous start's copies read the staging caches
        if (staging_voice_ != r.voice) {
            const std::vector<float> emb = model_.voice_embedding(r.voice);
            staging_voice_ = -1;
            staging_rows_ = model_.voice_frames(r.voice);
            staging_.prefill_embeddings(emb.data(), staging_rows_, 0);
            staging_voice_ = r.voice;
        }
        const int rows = staging_rows_ + (int)c.tokens.size();
        if (rows + c.frame_budget > flow_->capacity()) {
            throw std::runtime_error("phonon: sequence exceeds the KV capacity");
        }
        staging_.prefill_tokens(c.tokens, staging_rows_);
        flow_->start(r.slot, staging_, rows);
        r.pos0 = rows;
    } catch (...) {
        r.error = std::current_exception();
        return false;
    }
    r.submitted = 0;
    r.collected = 0;
    r.eos = EosPolicy{c.frames_after_eos};
    r.snaps.clear();
    r.needs_start = false;
    r.chunk_done = false;
    r.st.text_tokens += (int)c.tokens.size();
    r.st.prep_ms += ms_since(t);
    {
        std::lock_guard<std::mutex> lk(mu_);
        r.codec_q.push_back({kChunkStart, {}});
    }
    codec_cv_.notify_one();
    return true;
}

void
Scheduler::release_slot(Request& r) {
    // mu_ held.
    if (--r.slot_refs == 0) {
        free_slots_.push_back(r.slot);
        step_cv_.notify_all();
    }
}

// The stream is done stepping (all chunks, cancelled or failed) and has no step in flight.
void
Scheduler::finish_flow(Request& r) {
    active_.erase(std::find(active_.begin(), active_.end(), &r));
    {
        std::lock_guard<std::mutex> lk(mu_);
        r.codec_q.push_back({kEnd, {}});
        release_slot(r);
    }
    codec_cv_.notify_one();
}

void
Scheduler::thread_exit(std::exception_ptr e) {
    std::lock_guard<std::mutex> lk(mu_);
    if (e && !broken_) broken_ = e;
    stop_ = true;
    step_cv_.notify_all();
    codec_cv_.notify_all();
    if (--running_ > 0) return;
    // Both threads are gone: fail every request still waiting or in progress.
    std::exception_ptr err =
        broken_ ? broken_ : std::make_exception_ptr(std::runtime_error("phonon: the scheduler stopped"));
    auto fail = [&](Request* r) {
        if (!r->error) r->error = err;
        r->finished = true;
        r->out_cv.notify_all();
    };
    for (Request* r : waiting_) fail(r);
    for (Request* r : codec_streams_) fail(r);
    waiting_.clear();
    codec_streams_.clear();
}

void
Scheduler::stepper_loop() {
    const Hparams& h = model_.hparams();
    const int ldim = h.ldim;
    std::vector<int> b_slot, b_pos;
    std::vector<float> b_noise, lat, eos;
    std::vector<Request*> batch;
    std::exception_ptr err;
    try {
        for (;;) {
            // Admit waiting requests into free slots.
            {
                std::unique_lock<std::mutex> lk(mu_);
                step_cv_.wait(lk, [&] {
                    return stop_ || !active_.empty() || !in_flight_.empty() ||
                           (!waiting_.empty() && !free_slots_.empty());
                });
                if (stop_) break;
                while (!waiting_.empty() && !free_slots_.empty()) {
                    Request* r = waiting_.front();
                    waiting_.pop_front();
                    r->slot = free_slots_.back();
                    free_slots_.pop_back();
                    r->slot_refs = 2;
                    r->st.queue_ms = ms_since(r->t0);
                    codec_streams_.push_back(r);
                    active_.push_back(r);
                }
            }
            // Start chunks of streams with no step in flight.
            for (size_t i = 0; i < active_.size();) {
                Request* r = active_[i];
                if (r->needs_start && r->in_flight == 0 && !start_chunk(*r)) {
                    finish_flow(*r);
                    continue;
                }
                ++i;
            }
            // Queue one step for every stream that can take one.
            bool submitted = false;
            if (flow_->pending() < flow_->pipeline_depth()) {
                batch.clear();
                b_slot.clear();
                b_pos.clear();
                b_noise.resize((size_t)active_.size() * ldim);
                for (Request* r : active_) {
                    const ChunkPlan& c = (*r->chunks)[r->chunk];
                    if (r->needs_start || r->chunk_done || r->submitted >= c.frame_budget) continue;
                    float* noise = b_noise.data() + batch.size() * ldim;
                    if (r->replay) {
                        for (int i = 0; i < ldim; ++i) noise[i] = (*r->replay)[r->replay_index++ % r->replay->size()];
                    } else {
                        r->rng.fill(noise, (size_t)ldim);
                    }
                    r->snaps.emplace_back(r->rng, r->replay_index);
                    b_slot.push_back(r->slot);
                    b_pos.push_back(r->pos0 + r->submitted);
                    ++r->submitted;
                    ++r->in_flight;
                    batch.push_back(r);
                }
                if (!batch.empty()) {
                    const auto t = Clock::now();
                    flow_->submit((int)batch.size(), b_slot.data(), b_pos.data(), b_noise.data());
                    const double share = ms_since(t) / batch.size();
                    for (Request* r : batch) r->st.flow_ms += share;
                    in_flight_.push_back(batch);
                    submitted = true;
                }
            }
            // Collect the oldest step once the pipeline is full or nothing more can be queued.
            if (!in_flight_.empty() && (!submitted || flow_->pending() >= flow_->pipeline_depth())) {
                std::vector<Request*> step = std::move(in_flight_.front());
                in_flight_.pop_front();
                lat.resize(step.size() * ldim);
                eos.resize(step.size());
                const auto t = Clock::now();
                flow_->collect(lat.data(), eos.data());
                const double share = ms_since(t) / step.size();
                std::vector<std::pair<Request*, std::vector<float>>> out;
                for (size_t b = 0; b < step.size(); ++b) {
                    Request& r = *step[b];
                    --r.in_flight;
                    r.st.flow_ms += share;
                    if (r.chunk_done) continue;  // speculative step past the stop: dropped
                    const float* latent = lat.data() + b * ldim;
                    const auto after = r.snaps.front();
                    r.snaps.pop_front();
                    if (r.on_frame) (*r.on_frame)((int)r.chunk, r.collected, latent, eos[b]);
                    out.emplace_back(&r, std::vector<float>(latent, latent + ldim));
                    ++r.collected;
                    ++r.st.frames;
                    bool stop = r.cancelled.load();
                    if (r.eos.should_stop(eos[b] > h.eos_threshold)) {
                        // As a solo run: the RNG continues from just after the last kept frame.
                        stop = true;
                        r.rng = after.first;
                        r.replay_index = after.second;
                    }
                    if (r.collected >= (*r.chunks)[r.chunk].frame_budget) stop = true;
                    if (stop) {
                        r.chunk_done = true;
                        ++r.st.chunks;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    for (auto& [r, l] : out) r->codec_q.push_back({kLatent, std::move(l)});
                }
                codec_cv_.notify_one();
            }
            // Streams whose chunk is over and drained: next chunk, or done.
            for (size_t i = 0; i < active_.size();) {
                Request* r = active_[i];
                if (r->chunk_done && r->in_flight == 0) {
                    if (r->cancelled.load() || r->chunk + 1 >= r->chunks->size()) {
                        finish_flow(*r);
                        continue;
                    }
                    ++r->chunk;
                    r->chunk_done = false;
                    r->needs_start = true;
                }
                ++i;
            }
        }
    } catch (...) {
        err = std::current_exception();
    }
    thread_exit(err);
}

void
Scheduler::codec_loop() {
    const Hparams& h = model_.hparams();
    const int ldim = h.ldim;
    const size_t fs = (size_t)h.frame_samples();
    const size_t min_batch = (size_t)cfg_.codec_min_batch;
    std::vector<int> slots;
    std::vector<float> lat, pcm;
    std::vector<Request*> batch;
    std::exception_ptr err;
    // Latents at the front of a stream's queue (before any marker).
    auto avail = [](const Request* r) {
        size_t n = 0;
        while (n < r->codec_q.size() && r->codec_q[n].kind == kLatent) ++n;
        return n;
    };
    // A stream can decode: its first audio is pending, enough frames are queued, or a marker (chunk
    // end) follows them.
    auto ready = [&](const Request* r) {
        const size_t n = avail(r);
        if (n == 0) return false;
        if (r->cancelled.load()) return true;
        return !r->first_audio || n >= min_batch || n < r->codec_q.size();
    };
    auto has_work = [&] {
        for (const Request* r : codec_streams_) {
            if (!r->codec_q.empty() && (r->codec_q.front().kind != kLatent || ready(r))) return true;
        }
        return false;
    };
    try {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            codec_cv_.wait(lk, [&] { return stop_ || has_work(); });
            if (stop_) break;
            // Markers at the front of each queue.
            for (size_t i = 0; i < codec_streams_.size();) {
                Request* r = codec_streams_[i];
                bool ended = false;
                while (!r->codec_q.empty() && r->codec_q.front().kind != kLatent) {
                    const int kind = r->codec_q.front().kind;
                    r->codec_q.pop_front();
                    if (kind == kChunkStart) {
                        mimi_->reset(r->slot);
                    } else {
                        ended = true;
                        break;
                    }
                }
                if (ended) {
                    codec_streams_.erase(codec_streams_.begin() + i);
                    release_slot(*r);
                    r->finished = true;
                    r->out_cv.notify_all();
                    continue;
                }
                ++i;
            }
            // One decode: streams waiting for their first audio go alone (one frame each);
            // otherwise the largest power-of-two frame count some ready stream has, for every
            // ready stream with at least that many. Cancelled streams' latents are dropped.
            batch.clear();
            size_t frames = 0;
            for (Request* r : codec_streams_) {
                if (r->cancelled.load()) {
                    while (!r->codec_q.empty() && r->codec_q.front().kind == kLatent) r->codec_q.pop_front();
                }
            }
            for (Request* r : codec_streams_) {
                if (ready(r) && !r->first_audio) batch.push_back(r);
            }
            if (!batch.empty()) {
                frames = 1;
            } else {
                size_t most = 0;
                for (Request* r : codec_streams_) {
                    if (ready(r)) most = std::max(most, avail(r));
                }
                if (most == 0) continue;
                frames = 1;
                while (frames * 2 <= std::min(most, (size_t)MimiDecoder::kMaxStreamFrames)) frames *= 2;
                for (Request* r : codec_streams_) {
                    if (ready(r) && avail(r) >= frames) batch.push_back(r);
                }
            }
            slots.clear();
            lat.resize(batch.size() * frames * ldim);
            for (size_t b = 0; b < batch.size(); ++b) {
                Request* r = batch[b];
                slots.push_back(r->slot);
                for (size_t f = 0; f < frames; ++f) {
                    const std::vector<float>& l = r->codec_q.front().latent;
                    std::copy(l.begin(), l.end(), lat.begin() + (b * frames + f) * ldim);
                    r->codec_q.pop_front();
                }
            }
            lk.unlock();
            pcm.resize(batch.size() * frames * fs);
            const auto t = Clock::now();
            mimi_->decode((int)batch.size(), slots.data(), lat.data(), (int)frames, pcm.data());
            const double share = ms_since(t) / batch.size();
            lk.lock();
            for (size_t b = 0; b < batch.size(); ++b) {
                Request* r = batch[b];
                const float* p = pcm.data() + b * frames * fs;
                r->pcm.emplace_back(p, p + frames * fs);
                r->first_audio = true;
                r->st.samples += frames * fs;
                r->st.codec_ms += share;
                r->out_cv.notify_one();
            }
        }
    } catch (...) {
        err = std::current_exception();
    }
    thread_exit(err);
}

}  // namespace nemo_speech::tts::phonon
