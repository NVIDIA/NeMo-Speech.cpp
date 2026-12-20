// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "phonon/batch_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "batching/scheduler.h"
#include "batching/stream_stage.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "phonon/model.h"
#include "phonon/rng.h"
#include "phonon/text.h"

namespace nemo_speech::tts::phonon {

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* kEngineFailed =
    "phonon: the batching engine stopped after a fatal error; restart the runtime";

double
ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// A step row. Prefill (a chunk's start): the chunk and voice. Decode: the frame's noise.
struct RowInput {
    int step = 0;              // frame of the chunk (its KV row = the chunk's first + step)
    std::vector<float> noise;  // [ldim]
    PhononSynthesisStats* stats = nullptr;  // the request's (flow time share)
    // prefill
    int voice = 0;
    const ChunkPlan* chunk = nullptr;
    std::exception_ptr* error = nullptr;  // why the prefill failed
};

struct RowOutput {
    std::vector<float> latent;  // [ldim]
    float eos = 0.0f;           // raw EOS logit
};

struct Traits {
    using RowInput = phonon::RowInput;
    using RowOutput = phonon::RowOutput;
    static const char* name() { return "phonon"; }
};

// The flow LM over FlowBatch slots: batched prefill of every starting stream (from a cached voice
// prefix), pipelined steps.
class FlowBackend final : public batching::IBackend<Traits> {
   public:
    // `failed`: set once a device failure leaves the flow step unusable (the engine's health).
    FlowBackend(
        const Model& model, FlowLm& staging, FlowBatch& flow, const BatchEngineConfig& cfg,
        std::atomic<bool>& failed)
        : model_(model), staging_(staging), flow_(flow), failed_(failed),
          pos0_(static_cast<size_t>(flow.n_slots()), 0) {
        fused_ = cfg.fused_prefill && flow_.can_prefill();
        if (fused_) {
            // The CUDA step picks its prefill overlap mode on its first prefill: an empty one
            // fixes it now, so prefillsAsync() never changes once the scheduler reads it.
            flow_.prefill(0, nullptr, nullptr, nullptr, nullptr);
            async_ = flow_.prefill_skip_mode();
        }
        if (cfg.verbose)
            std::fprintf(stderr, "phonon: fused batched prefill %s\n", fused_ ? "on" : "off");
        // Voice-table checkpoints have no voice prefix to cache: a stream starts from BOS and its
        // voice's input bias alone.
        if (fused_ && cfg.voice_cache && model_.voice_prompt())
            buildVoiceCache(cfg.verbose);
    }
    ~FlowBackend() override { retireCopies(); }  // before the voice cache they read is freed

    bool batchesPrefill() const override { return true; }
    // A prefill seeds the slot; the chunk's first frame joins the next step.
    bool prefillSteps() const override { return false; }
    // The CUDA flow step's skip mode: streams join steps once their fused prefill completed.
    bool prefillsAsync() const override { return async_; }

    void prefillBatch(
        const std::vector<int>& slots, const std::vector<const RowInput*>& rows,
        std::vector<RowOutput>& out, std::vector<char>& ok) override {
        out.assign(rows.size(), RowOutput{});
        ok.assign(rows.size(), 0);
        if (!fused_) {
            for (size_t i = 0; i < rows.size(); ++i) ok[i] = startChunk(slots[i], *rows[i]) ? 1 : 0;
            return;
        }
        startChunks(slots, rows, ok);
    }

    void collectPrefills(
        std::vector<int>& slots, std::vector<RowOutput>& out, std::vector<char>& ok,
        bool wait) override {
        slots.clear();
        out.clear();
        ok.clear();
        while (!pending_.empty()) {
            Pending& p = pending_.front();
            if (!flow_.prefill_done(p.ticket)) {
                if (!wait)
                    return;
                flow_.prefill_wait(p.ticket);  // nothing else to do: block, don't spin
            }
            slots.insert(slots.end(), p.slots.begin(), p.slots.end());
            pending_.pop_front();
            wait = false;
        }
        out.assign(slots.size(), RowOutput{});
        ok.assign(slots.size(), 1);
    }

    int pipelineDepth() const override { return flow_.pipeline_depth(); }

    bool submitDecode(
        const std::vector<int>& slots, const std::vector<const RowInput*>& rows) override {
        const int ldim = model_.hparams().ldim;
        const size_t n = rows.size();
        b_slot_.resize(n);
        b_pos_.resize(n);
        b_noise_.resize(n * static_cast<size_t>(ldim));
        std::vector<PhononSynthesisStats*> stats(n);
        for (size_t b = 0; b < n; ++b) {
            b_slot_[b] = slots[b];
            b_pos_[b] = pos0_[static_cast<size_t>(slots[b])] + rows[b]->step;
            std::copy(rows[b]->noise.begin(), rows[b]->noise.end(), b_noise_.begin() + b * ldim);
            stats[b] = rows[b]->stats;
        }
        // The step's record exists before the device takes the step (an allocation failure
        // after it would leave a step no record collects).
        in_flight_.push_back(std::move(stats));
        try {
            const auto t = Clock::now();
            flow_.submit(static_cast<int>(n), b_slot_.data(), b_pos_.data(), b_noise_.data());
            addShare(in_flight_.back(), ms_since(t));
        }
        catch (const std::exception& e) {
            in_flight_.pop_back();
            std::fprintf(stderr, "phonon: flow step failed: %s\n", e.what());
            noteFailure();
            return false;
        }
        return true;
    }

    bool collectDecode(std::vector<RowOutput>& out) override {
        if (in_flight_.empty())
            return false;
        const int ldim = model_.hparams().ldim;
        const size_t n = in_flight_.front().size();
        // Buffers first: the record retires only together with the device step.
        lat_.resize(n * static_cast<size_t>(ldim));
        eos_.resize(n);
        std::vector<PhononSynthesisStats*> stats = std::move(in_flight_.front());
        in_flight_.pop_front();
        try {
            const auto t = Clock::now();
            flow_.collect(lat_.data(), eos_.data());
            addShare(stats, ms_since(t));
        }
        catch (const std::exception& e) {
            std::fprintf(stderr, "phonon: flow step failed: %s\n", e.what());
            noteFailure();
            return false;
        }
        out.resize(n);
        for (size_t b = 0; b < n; ++b) {
            out[b].latent.assign(lat_.begin() + b * ldim, lat_.begin() + (b + 1) * ldim);
            out[b].eos = eos_[b];
        }
        return true;
    }

    bool decode(
        const std::vector<int>& slots, const std::vector<const RowInput*>& rows,
        std::vector<RowOutput>& out) override {
        return submitDecode(slots, rows) && collectDecode(out);
    }

    void release(int slot) override { (void)slot; }

    // After every scheduler iteration: wake the codec for the latents the requests pushed.
    void afterIteration() override {
        if (after_iteration_)
            after_iteration_();
    }
    void setAfterIteration(std::function<void()> fn) { after_iteration_ = std::move(fn); }

   private:
    struct Pending {
        uint64_t ticket = 0;
        std::vector<int> slots;
    };

    // After a failed flow call: a device failure (the step refuses all work from now on) fails
    // the engine; a rejected call (e.g. a sequence over the KV capacity) fails only its requests.
    void noteFailure() {
        if (flow_.unusable() && !failed_.exchange(true)) {
            std::fprintf(
                stderr,
                "phonon: the flow step is unusable after a device failure; the batching "
                "engine stops\n");
        }
    }

    static void addShare(const std::vector<PhononSynthesisStats*>& stats, double ms) {
        const double share = stats.empty() ? 0.0 : ms / static_cast<double>(stats.size());
        for (PhononSynthesisStats* st : stats)
            if (st)
                st->flow_ms += share;
    }

    // Unfused prefill: the chunk on the single-stream staging FlowLm, then its KV rows copied into
    // the slot.
    bool startChunk(int slot, const RowInput& row) {
        const ChunkPlan& c = *row.chunk;
        try {
            flow_.wait_staging();  // the previous start's copies read the staging caches
            if (staging_voice_ != row.voice) {
                const std::vector<float> emb = model_.voice_embedding(row.voice);
                staging_voice_ = -1;
                staging_rows_ = model_.voice_frames(row.voice);
                staging_.prefill_embeddings(emb.data(), staging_rows_, 0);
                staging_voice_ = row.voice;
            }
            const int rows = staging_rows_ + static_cast<int>(c.tokens.size());
            if (rows + c.frame_budget > flow_.capacity()) {
                throw std::runtime_error("phonon: sequence exceeds the KV capacity");
            }
            staging_.prefill_tokens(c.tokens, staging_rows_);
            flow_.start(slot, staging_, rows, row.voice);
            pos0_[static_cast<size_t>(slot)] = rows;
        }
        catch (...) {
            if (row.error)
                *row.error = std::current_exception();
            noteFailure();
            return false;
        }
        return true;
    }

    // Fused prefill: voice-prefix copies (cached, or from the staging sequence), then one prefill
    // of every stream's text, written straight into the slots.
    void startChunks(
        const std::vector<int>& slots, const std::vector<const RowInput*>& rows,
        std::vector<char>& ok) {
        // Group by voice: the staging FlowLm holds one voice prefix at a time.
        std::vector<size_t> order(rows.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return rows[a]->voice < rows[b]->voice;
        });
        std::vector<int> slot, pos0, ntok;
        std::vector<const int32_t*> toks;
        std::vector<size_t> started;
        for (size_t i : order) {
            const RowInput& r = *rows[i];
            const ChunkPlan& c = *r.chunk;
            int voice_rows = 0;
            try {
                const bool cached = r.voice >= 0 && r.voice < static_cast<int>(voice_rows_.size());
                if (!cached && staging_voice_ != r.voice) {
                    flow_.wait_staging();  // earlier copies read the old prefix
                    const std::vector<float> emb = model_.voice_embedding(r.voice);
                    staging_voice_ = -1;
                    staging_rows_ = model_.voice_frames(r.voice);
                    staging_.prefill_embeddings(emb.data(), staging_rows_, 0);
                    staging_voice_ = r.voice;
                }
                voice_rows = cached ? voice_rows_[static_cast<size_t>(r.voice)] : staging_rows_;
                const int total = voice_rows + static_cast<int>(c.tokens.size());
                if (total + c.frame_budget > flow_.capacity()) {
                    throw std::runtime_error("phonon: sequence exceeds the KV capacity");
                }
                if (cached)  // voice prefix (cached) + BOS
                    flow_.start(
                        slots[i], voice_k_[static_cast<size_t>(r.voice)],
                        voice_v_[static_cast<size_t>(r.voice)], voice_rows, r.voice);
                else  // voice prefix (none for a voice-table checkpoint) + BOS
                    flow_.start(slots[i], staging_, staging_rows_, r.voice);
                pos0_[static_cast<size_t>(slots[i])] = total;
            }
            catch (...) {
                if (r.error)
                    *r.error = std::current_exception();
                noteFailure();
                continue;
            }
            slot.push_back(slots[i]);
            pos0.push_back(voice_rows);
            ntok.push_back(static_cast<int>(c.tokens.size()));
            toks.push_back(c.tokens.data());
            started.push_back(i);
        }
        if (started.empty())
            return;
        uint64_t ticket = 0;
        try {
            ticket = flow_.prefill(
                static_cast<int>(started.size()), slot.data(), pos0.data(), ntok.data(),
                toks.data());
        }
        catch (...) {
            const std::exception_ptr e = std::current_exception();
            // Launches this call already queued still write these slots' KV rows: wait for them
            // before the failed requests can return their slots (an empty prefill returns the
            // ticket of the last queued launch).
            try {
                flow_.prefill_wait(flow_.prefill(0, nullptr, nullptr, nullptr, nullptr));
            }
            catch (const std::exception& w) {
                std::fprintf(stderr, "phonon: waiting for a failed prefill failed: %s\n", w.what());
            }
            for (size_t i : started)
                if (rows[i]->error)
                    *rows[i]->error = e;
            noteFailure();
            return;
        }
        for (size_t i : started) ok[i] = 1;
        if (async_) {
            pending_.push_back({ticket, slot});
        }
    }

    // Every voice's prefix KV rows, computed once at startup, so a stream starts from its voice
    // without re-prefilling the staging sequence (which stalls the steps on every voice switch).
    void buildVoiceCache(bool verbose) {
        const Hparams& h = model_.hparams();
        const int n_voices = static_cast<int>(model_.voice_names().size());
        const int L = static_cast<int>(staging_.k_cache().size()), H = h.n_heads, hd = h.head_dim();
        const ggml_type kt = staging_.k_cache()[0]->type;
        ggml_init_params ip{
            ggml_tensor_overhead() * static_cast<size_t>(2 * L * n_voices + 8), nullptr, true};
        voice_ctx_.reset(ggml_init(ip));
        if (!voice_ctx_)
            throw std::runtime_error("phonon: cannot create the voice-prefix cache context");
        voice_k_.assign(static_cast<size_t>(n_voices), {});
        voice_v_.assign(static_cast<size_t>(n_voices), {});
        voice_rows_.assign(static_cast<size_t>(n_voices), 0);
        for (int vo = 0; vo < n_voices; ++vo) {
            voice_rows_[static_cast<size_t>(vo)] = model_.voice_frames(vo);
            for (int l = 0; l < L; ++l) {
                voice_k_[static_cast<size_t>(vo)].push_back(ggml_new_tensor_3d(
                    voice_ctx_.get(), kt, hd, voice_rows_[static_cast<size_t>(vo)], H));
                voice_v_[static_cast<size_t>(vo)].push_back(ggml_new_tensor_3d(
                    voice_ctx_.get(), kt, hd, voice_rows_[static_cast<size_t>(vo)], H));
            }
        }
        voice_buf_.reset(ggml_backend_alloc_ctx_tensors(voice_ctx_.get(), model_.flow_backend()));
        if (!voice_buf_)
            throw std::runtime_error("phonon: cannot allocate the voice-prefix cache");
        try {
            fillVoiceCache(n_voices, L, H);
        }
        catch (...) {
            retireCopies();  // a warmup start's copies may still read the cache
            throw;
        }
        if (verbose) {
            std::fprintf(
                stderr, "phonon: voice-prefix cache: %d voices, %.1f MiB\n", n_voices,
                ggml_backend_buffer_get_size(voice_buf_.get()) / 1048576.0);
        }
    }

    void fillVoiceCache(int n_voices, int L, int H) {
        // Prefill each voice on the staging sequence (the same graph as a request's prefill, so the
        // rows are bit-identical to the uncached path) and copy its rows out, head by head.
        std::vector<uint8_t> buf;
        for (int vo = 0; vo < n_voices; ++vo) {
            const std::vector<float> emb = model_.voice_embedding(vo);
            flow_.wait_staging();
            staging_.prefill_embeddings(emb.data(), voice_rows_[static_cast<size_t>(vo)], 0);
            ggml_backend_synchronize(model_.flow_backend());
            for (int l = 0; l < L; ++l) {
                for (int kv = 0; kv < 2; ++kv) {
                    const ggml_tensor* src = kv ? staging_.v_cache()[static_cast<size_t>(l)]
                                                : staging_.k_cache()[static_cast<size_t>(l)];
                    ggml_tensor* dst =
                        kv ? voice_v_[static_cast<size_t>(vo)][static_cast<size_t>(l)]
                           : voice_k_[static_cast<size_t>(vo)][static_cast<size_t>(l)];
                    const size_t n =
                        static_cast<size_t>(voice_rows_[static_cast<size_t>(vo)]) * src->nb[1];
                    buf.resize(n);
                    for (int hh = 0; hh < H; ++hh) {
                        ggml_backend_tensor_get(
                            src, buf.data(), static_cast<size_t>(hh) * src->nb[2], n);
                        ggml_backend_tensor_set(
                            dst, buf.data(), static_cast<size_t>(hh) * dst->nb[2], n);
                    }
                }
            }
            // Build and run this voice's start graph once (slot 0; overwritten by its first
            // stream).
            flow_.start(
                0, voice_k_[static_cast<size_t>(vo)], voice_v_[static_cast<size_t>(vo)],
                voice_rows_[static_cast<size_t>(vo)], vo);
        }
        flow_.wait_staging();
        staging_voice_ = n_voices - 1;  // the staging sequence now holds the last voice's prefix
        staging_rows_ = voice_rows_[static_cast<size_t>(n_voices - 1)];
    }

    // Waits for the last slot start's copies (best effort: on a failed device it cannot).
    void retireCopies() noexcept {
        if (!voice_buf_)
            return;
        try {
            flow_.wait_staging();
        }
        catch (const std::exception& e) {
            std::fprintf(stderr, "phonon: waiting for slot copies failed: %s\n", e.what());
        }
    }

    const Model& model_;
    FlowLm& staging_;
    FlowBatch& flow_;
    std::atomic<bool>& failed_;
    bool fused_ = false;
    bool async_ = false;           // fused prefill in skip mode (prefillsAsync)
    std::vector<int> pos0_;        // per slot: KV row of its chunk's first frame
    std::deque<Pending> pending_;  // asynchronous (skip mode) prefills
    std::deque<std::vector<PhononSynthesisStats*>> in_flight_;  // per queued step: its rows' stats
    int staging_voice_ = -1;
    int staging_rows_ = 0;
    std::vector<std::vector<ggml_tensor*>> voice_k_, voice_v_;  // [voice][layer]
    std::vector<int> voice_rows_;
    ggml_context_ptr voice_ctx_;
    ggml_backend_buffer_ptr voice_buf_;  // after its context: freed first
    std::vector<int> b_slot_, b_pos_;
    std::vector<float> b_noise_, lat_, eos_;
    std::function<void()> after_iteration_;
};

// The batched Mimi decoder as the codec of a stream stage.
class MimiCodec final : public batching::ICodecBackend {
   public:
    MimiCodec(const Model& model, MimiDecoder& mimi) : model_(model), mimi_(mimi) {}
    int frameDim() const override { return model_.hparams().ldim; }
    int frameSamples() const override { return model_.hparams().frame_samples(); }
    int maxFrames() const override { return MimiDecoder::kMaxStreamFrames; }
    void reset(int slot) override { mimi_.reset(slot); }
    void decode(int n, const int* slots, const float* in, int frames, float* out) override {
        mimi_.decode(n, slots, in, frames, out);
    }

   private:
    const Model& model_;
    MimiDecoder& mimi_;
};

// One synthesis request: its chunks are the segments. Its own thread drains the PCM the stream
// stage hands it (output / ended run on the stage's thread).
class Request final : public batching::IRequest<Traits>, public batching::StreamSink {
   public:
    // `outbox`: the latents of a scheduler iteration, handed to the stage under one lock
    // (scheduler thread).
    Request(
        const Hparams& h, batching::StreamStage& stage,
        std::vector<batching::StreamStage::Frame>& outbox, const std::vector<ChunkPlan>& chunks,
        int voice, float temperature, uint64_t seed, const std::vector<float>* replay,
        const PhononRuntime::FrameCallback* on_frame)
        : h_(h), stage_(stage), outbox_(outbox), chunks_(chunks), voice_(voice),
          rng_(temperature, seed), replay_(replay), on_frame_(on_frame), t0_(Clock::now()) {}

    // scheduler thread
    bool start(int slot) override {
        st_.queue_ms = ms_since(t0_);
        try {
            stream_ = stage_.open(slot, this);
        }
        catch (...) {
            error_ = std::current_exception();
            return false;
        }
        return true;
    }

    bool beginSegment() override {
        if (chunk_ >= chunks_.size())
            return false;
        const ChunkPlan& c = chunks_[chunk_];
        submitted_ = 0;
        collected_ = 0;
        eos_ = EosPolicy{c.frames_after_eos};
        snaps_.clear();
        prefill_pending_ = true;
        st_.text_tokens += static_cast<int>(c.tokens.size());
        stage_.beginSegment(*stream_);  // the stream's Mimi state restarts with this chunk
        return true;
    }

    Status prepareStep(RowInput& row) override {
        const ChunkPlan& c = chunks_[chunk_];
        if (prefill_pending_) {
            prefill_pending_ = false;
            row.voice = voice_;
            row.chunk = &c;
            row.error = &error_;
            return Status::Continue;
        }
        if (cancelled_.load() || submitted_ >= c.frame_budget) {
            return collected_ < submitted_ ? Status::Hold : Status::EndSegment;
        }
        const int ldim = h_.ldim;
        row.noise.resize(static_cast<size_t>(ldim));
        if (replay_) {
            for (int i = 0; i < ldim; ++i)
                row.noise[static_cast<size_t>(i)] = (*replay_)[replay_index_++ % replay_->size()];
        } else {
            rng_.fill(row.noise.data(), static_cast<size_t>(ldim));
        }
        snaps_.emplace_back(rng_, replay_index_);  // RNG state after this step's draw
        row.step = submitted_++;
        row.stats = &st_;
        return Status::Continue;
    }

    Status applyStep(const RowOutput& out) override {
        const auto after = snaps_.front();
        snaps_.pop_front();
        if (on_frame_)
            (*on_frame_)(static_cast<int>(chunk_), collected_, out.latent.data(), out.eos);
        outbox_.push_back({stream_, out.latent});
        ++collected_;
        ++st_.frames;
        bool stop = cancelled_.load();
        if (eos_.should_stop(out.eos > h_.eos_threshold)) {
            // As a solo run: the RNG continues from just after the last kept frame.
            stop = true;
            rng_ = after.first;
            replay_index_ = after.second;
        }
        if (collected_ >= chunks_[chunk_].frame_budget)
            stop = true;
        if (stop) {
            ++st_.chunks;
            return Status::EndSegment;  // its steps still in flight are dropped
        }
        return Status::Continue;
    }

    bool endSegment(bool& more) override {
        stage_.push(
            outbox_);  // the segment's frames go before its end (or the next segment's start)
        ++chunk_;
        more = !cancelled_.load() && chunk_ < chunks_.size();
        return true;
    }

    void afterIteration() override {}

    // finishing thread: the stream's last audio is decoded and delivered before it returns
    bool finish() override {
        closeStream(false);
        std::lock_guard<std::mutex> lock(mu_);
        return !stage_error_;
    }
    void abort() override { closeStream(true); }

    // stream stage thread
    void output(std::vector<float>&& out, int frames, double decode_ms) override {
        (void)frames;
        {
            std::lock_guard<std::mutex> lock(mu_);
            st_.samples += out.size();
            st_.codec_ms += decode_ms;
            pcm_.push_back(std::move(out));
        }
        cv_.notify_all();
    }
    void ended(std::exception_ptr error) override {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stage_error_ = error;
            ended_ = true;
        }
        cv_.notify_all();
    }

    // caller thread
    void setDone(bool ok) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            done_ = true;
            ok_ = ok;
        }
        cv_.notify_all();
    }
    void cancel() { cancelled_ = true; }
    bool cancelled() const { return cancelled_.load(); }
    // The next PCM chunk; false once the request is done and every chunk was taken.
    bool nextPcm(std::vector<float>& out) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return !pcm_.empty() || done_; });
        if (pcm_.empty())
            return false;
        out = std::move(pcm_.front());
        pcm_.pop_front();
        return true;
    }
    // After nextPcm returned false.
    bool ok() const { return ok_; }
    std::exception_ptr error() const { return stage_error_ ? stage_error_ : error_; }
    // The stream stage (Mimi) failed: it serves no stream again.
    bool stageFailed() const { return stage_error_ != nullptr; }
    const PhononSynthesisStats& stats() const { return st_; }
    Clock::time_point t0() const { return t0_; }

   private:
    void closeStream(bool cancel) {
        if (!stream_)
            return;
        stage_.close(*stream_, cancel);
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return ended_; });
    }

    const Hparams& h_;
    batching::StreamStage& stage_;
    std::vector<batching::StreamStage::Frame>& outbox_;
    const std::vector<ChunkPlan>& chunks_;
    const int voice_;
    NormalRng rng_;
    const std::vector<float>* replay_;
    size_t replay_index_ = 0;
    const PhononRuntime::FrameCallback* on_frame_;
    const Clock::time_point t0_;
    std::atomic<bool> cancelled_{false};
    std::shared_ptr<batching::StreamStage::Stream> stream_;

    // scheduler thread
    size_t chunk_ = 0;
    int submitted_ = 0;
    int collected_ = 0;
    EosPolicy eos_{1};
    std::deque<std::pair<NormalRng, size_t>> snaps_;  // RNG state after each queued step's draw
    bool prefill_pending_ = false;
    std::exception_ptr error_;  // a failed admission or prefill

    // output (mu_)
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::vector<float>> pcm_;
    bool ended_ = false;
    bool done_ = false;
    bool ok_ = false;
    std::exception_ptr stage_error_;
    PhononSynthesisStats st_;  // flow fields: scheduler thread; codec fields: stage thread (mu_)
};

}  // namespace

struct BatchEngine::Impl {
    Impl(
        const Model& model_, FlowLm& staging, std::unique_ptr<FlowBatch> flow_,
        std::unique_ptr<MimiDecoder> mimi_, const BatchEngineConfig& cfg)
        : model(model_), flow(std::move(flow_)), mimi(std::move(mimi_)) {
        if (!flow || !mimi || mimi->n_slots() < flow->n_slots()) {
            throw std::invalid_argument("phonon: the batching engine needs flow and Mimi slots");
        }
        backend = std::make_unique<FlowBackend>(model, staging, *flow, cfg, failed);
        codec = std::make_unique<MimiCodec>(model, *mimi);
        batching::StreamStageConfig sc;
        sc.min_batch = cfg.codec_min_batch;
        sc.first_frames = cfg.codec_first_frames;
        sc.ramp_frames = cfg.codec_ramp_frames;
        sc.pad_residues = cfg.codec_pad_residues;
        stage = std::make_unique<batching::StreamStage>(*codec, sc);
        // after every scheduler iteration: the latents its steps produced go to the codec at once
        backend->setAfterIteration([this] { stage->push(outbox); });
        batching::SchedulerConfig sched;
        sched.max_slots = flow->n_slots();
        // every stream that starts a chunk is prefilled at once, in one batch, before the step
        sched.max_prefills_per_iter = flow->n_slots();
        sched.max_decode_steps_before_prefill = 0;
        // max_queue is enforced by run() (requests beyond the stream slots): the scheduler's
        // queue also counts requests about to take an idle slot.
        sched.max_queue_depth = std::numeric_limits<size_t>::max();
        max_requests = cfg.max_queue > 0 ? int64_t{flow->n_slots()} + int64_t{cfg.max_queue} : 0;
        // a stream's Mimi state lives in its slot's index until its audio drained
        sched.hold_slot_until_finished = true;
        scheduler = std::make_unique<batching::Scheduler<Traits>>(*backend, sched);
        scheduler->start();
    }
    ~Impl() {
        scheduler->stop();
        scheduler.reset();
        stage.reset();
    }

    const Model& model;
    std::unique_ptr<FlowBatch> flow;
    std::unique_ptr<MimiDecoder> mimi;
    std::unique_ptr<FlowBackend> backend;
    std::unique_ptr<MimiCodec> codec;
    std::unique_ptr<batching::StreamStage> stage;
    std::vector<batching::StreamStage::Frame> outbox;  // scheduler thread
    std::unique_ptr<batching::Scheduler<Traits>> scheduler;
    int64_t max_requests = 0;      // admitted and not yet completed (0 = unlimited)
    std::atomic<int> requests{0};  // admitted, until the scheduler completed them
    // the scheduler, the flow step or the stream stage stopped on a fault
    std::atomic<bool> failed{false};
};

BatchEngine::BatchEngine(
    const Model& model, FlowLm& staging, std::unique_ptr<FlowBatch> flow,
    std::unique_ptr<MimiDecoder> mimi, const BatchEngineConfig& config)
    : impl_(std::make_unique<Impl>(model, staging, std::move(flow), std::move(mimi), config)) {}

BatchEngine::~BatchEngine() = default;

int
BatchEngine::max_streams() const {
    return impl_->flow->n_slots();
}

bool
BatchEngine::healthy() const {
    return !impl_->failed.load();
}

PhononSynthesisStats
BatchEngine::run(
    const std::vector<ChunkPlan>& chunks, int voice, const PhononSynthesisOptions& opts,
    const PhononRuntime::PcmCallback& on_pcm, const PhononRuntime::FrameCallback& on_frame) {
    if (chunks.empty())
        throw std::invalid_argument("nothing to synthesize: the text is empty");
    const Hparams& h = impl_->model.hparams();
    const float temperature = opts.temperature < 0.0f ? h.default_temperature : opts.temperature;
    const std::vector<float>* replay =
        opts.replay_noise && !opts.replay_noise->empty() ? opts.replay_noise : nullptr;
    if (impl_->failed.load())
        throw std::runtime_error(kEngineFailed);
    // Admission: every stream slot plus max_queue waiting requests. A request counts until the
    // scheduler completed it (its slot is free again), not until its PCM drained through on_pcm
    // here, so slow consumers do not hold capacity of idle slots. If it is never submitted, it
    // stops counting when this returns.
    struct Admission {
        explicit Admission(std::atomic<int>& count) : n(count) {}
        ~Admission() { release(); }
        void release() noexcept {
            if (held.exchange(false))
                --n;
        }
        std::atomic<int>& n;
        std::atomic<bool> held{false};
    };
    const auto admission = std::make_shared<Admission>(impl_->requests);  // before it counts
    int n = impl_->requests.load();
    do {
        if (impl_->max_requests > 0 && int64_t{n} >= impl_->max_requests)
            throw std::runtime_error("phonon: too many requests waiting for a stream slot");
    } while (!impl_->requests.compare_exchange_weak(n, n + 1));
    admission->held = true;
    auto r = std::make_shared<Request>(
        h, *impl_->stage, impl_->outbox, chunks, voice, temperature, opts.seed, replay,
        on_frame ? &on_frame : nullptr);
    batching::SubmitRejection rejection = batching::SubmitRejection::QueueFull;
    const int64_t id = impl_->scheduler->submit(
        r,
        [r, admission](bool ok) {
            admission->release();  // before run() can return
            r->setDone(ok);
        },
        &rejection);
    if (id < 0) {
        if (rejection == batching::SubmitRejection::Stopped) {
            impl_->failed = true;  // the scheduler failed (it stops only so, or when destroyed)
            throw std::runtime_error(kEngineFailed);
        }
        throw std::runtime_error("phonon: too many requests waiting for a stream slot");
    }
    // Deliver PCM on this thread until the request is done. The request borrows `chunks`,
    // `on_frame` and the replay noise, so this returns only once the scheduler completed it, also
    // when on_pcm stops it (returns false or throws).
    double ttfa = 0.0;
    std::vector<float> chunk;
    std::exception_ptr callback_error;
    while (r->nextPcm(chunk)) {
        if (r->cancelled())
            continue;
        if (ttfa == 0.0)
            ttfa = ms_since(r->t0());
        bool keep = true;
        try {
            keep = !on_pcm || on_pcm(chunk.data(), chunk.size());
        }
        catch (...) {
            callback_error = std::current_exception();
            keep = false;
        }
        if (!keep) {
            r->cancel();
            impl_->scheduler->cancel(id);
        }
    }
    if (r->stageFailed())
        impl_->failed = true;
    if (callback_error)
        std::rethrow_exception(callback_error);
    if (std::exception_ptr e = r->error())
        std::rethrow_exception(e);
    if (!r->ok() && !r->cancelled())
        throw std::runtime_error(impl_->failed.load() ? kEngineFailed : "phonon: synthesis failed");
    PhononSynthesisStats st = r->stats();
    st.ttfa_ms = ttfa;
    st.total_ms = ms_since(r->t0());
    st.cancelled = r->cancelled();
    st.audio_seconds = static_cast<double>(st.samples) / h.sample_rate;
    return st;
}

}  // namespace nemo_speech::tts::phonon
