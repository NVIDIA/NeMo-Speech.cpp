// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "phonon/scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "ggml-backend.h"
#include "ggml.h"
#include "phonon/model.h"
#include "phonon/rng.h"
#include "phonon/text.h"

// NVTX ranges for phase profiling under nsys (no-ops when no tool is attached).
#ifdef PHONON_CUDA_STEP
#include <nvtx3/nvToolsExt.h>
namespace {
struct NvtxRange {
    template <typename... A>
    explicit NvtxRange(const char* fmt, A... a) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), fmt, a...);
        nvtxRangePushA(buf);
    }
    ~NvtxRange() { nvtxRangePop(); }
};
}  // namespace
#define PHN_NVTX(...) NvtxRange phn_nvtx_range_(__VA_ARGS__)
#else
#define PHN_NVTX(...)
#endif

namespace nemo_speech::tts::phonon {

namespace {

using Clock = std::chrono::steady_clock;

double
ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

enum ItemKind { kLatent = 0, kChunkStart = 1, kEnd = 2 };

const char*
icl_trace_path() {
    static const char* p = std::getenv("PHONON_ICL_TRACE");
    return p && *p ? p : nullptr;
}
std::mutex g_trace_mu;
FILE* g_trace = nullptr;
std::atomic<int> g_trace_id{0};
const Clock::time_point g_trace_t0 = Clock::now();
double
us(Clock::time_point t) {
    return std::chrono::duration<double, std::micro>(t - g_trace_t0).count();
}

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
    // ICL trace: slot admission and the first chunk's prefill (stepper thread).
    Clock::time_point t_admit{}, t_pf_start{}, t_pf_end{};
    std::atomic<bool> cancelled{false};

    // Stepper thread.
    int slot = -1;
    size_t chunk = 0;
    int pos0 = 0;  // KV row of the chunk's first frame
    int submitted = 0;
    int collected = 0;
    EosPolicy eos{1};
    std::deque<std::pair<NormalRng, size_t>> snaps;  // RNG state after each queued step's draw
    bool needs_start = true;      // the current chunk still needs its prefill and slot copy
    uint64_t prefill_ticket = 0;  // skip mode: fused prefill not yet known complete
    bool chunk_done = false;      // stopped; speculative steps may still be in flight
    int in_flight = 0;

    // Shared (Scheduler::mu_).
    struct Item {
        int kind = kLatent;
        std::vector<float> latent;
        Clock::time_point t{};  // ICL trace: when the flow collected this frame
        int chunk = 0;
        int step_n = 0;  // streams in the flow step that produced it
    };
    // ICL trace (PHONON_ICL_TRACE): one record per Mimi decode of this stream, in delivery order.
    struct Dec {
        Clock::time_point ready_first, ready_last, start, end, deliver;
        int chunk, frames, nbatch, step_n_max;
        bool first;
    };
    std::vector<Dec> decs;  // codec thread appends under the output lock; deliver set by the
                            // request thread
    size_t delivered = 0;
    std::deque<Item> codec_q;
    bool first_audio = false;  // codec: the stream's first decode is done
    int ndec = 0;              // codec: decodes done (the startup ramp keys on it)
    int slot_refs = 0;         // flow + codec
    // Output, under the output lock: mu_, or out_mu with split_lock_ (lock order mu_ -> out_mu).
    // The thread that sets `finished` notifies while still holding the lock: the request thread
    // may destroy this Request as soon as it sees `finished`.
    std::mutex out_mu;
    std::deque<std::vector<float>> pcm;
    bool finished = false;
    std::exception_ptr error;
    std::condition_variable out_cv;

    // Stats: flow fields by the stepper, codec fields by the codec thread; read after finished.
    PhononSynthesisStats st;
};

Scheduler::Scheduler(
    const Model& model, FlowLm& staging, std::unique_ptr<FlowBatch> flow,
    std::unique_ptr<MimiDecoder> mimi, const SchedulerConfig& cfg)
    : model_(model), staging_(staging), flow_(std::move(flow)), mimi_(std::move(mimi)), cfg_(cfg) {
    if (!flow_ || !mimi_ || mimi_->n_slots() < flow_->n_slots()) {
        throw std::invalid_argument("phonon: scheduler needs flow and Mimi slots");
    }
    cfg_.codec_min_batch = std::clamp(cfg_.codec_min_batch, 1, MimiDecoder::kMaxStreamFrames);
    for (int s = flow_->n_slots() - 1; s >= 0; --s) free_slots_.push_back(s);
    {
        const char* e = std::getenv("PHONON_FUSED_PREFILL");  // evaluation toggle; default on
        fused_prefill_ = flow_->can_prefill() && !(e && std::atoi(e) == 0);
        if (cfg_.verbose)
            std::fprintf(
                stderr, "phonon: fused batched prefill %s\n", fused_prefill_ ? "on" : "off");
        const char* c =
            std::getenv("PHONON_CODEC_RESIDUE");  // evaluation toggle: off | pad | first
        const std::string cs = c ? c : "off";
        codec_residue_ = cs == "pad" ? 1 : cs == "first" ? 2 : 0;
        // Startup ramp (PHONON_CODEC_RAMP = frames of a stream's second decode, default 2; 0 =
        // off): the first decode is one frame (80 ms of audio), so the second must land within
        // 80 ms of it; waiting for a full codec_min_batch of frames there set the run's worst
        // slack (headroom -3 ms at 512 streams on H100, +19 ms with the ramp).
        const char* cr = std::getenv("PHONON_CODEC_RAMP");
        codec_ramp_ = std::clamp(cr ? std::atoi(cr) : 2, 0, cfg_.codec_min_batch);
        // First audio (PHONON_CODEC_FIRST = frames of a stream's first decode, default 1): more
        // frames raise TTFA by about one per-stream step interval each and add 80 ms of audio to
        // the first delivery, which is what the next delivery has to beat (headroom).
        const char* cf = std::getenv("PHONON_CODEC_FIRST");
        codec_first_ = std::clamp(cf ? std::atoi(cf) : 1, 1, MimiDecoder::kMaxStreamFrames);
        const char* sl = std::getenv("PHONON_SCHED_SPLIT_LOCK");  // evaluation toggle
        split_lock_ = sl && std::atoi(sl) != 0;
        if (cfg_.verbose)
            std::fprintf(stderr, "phonon: split scheduler lock %s\n", split_lock_ ? "on" : "off");
    }
    build_voice_cache();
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
    if (stepper_.joinable())
        stepper_.join();
    if (codec_.joinable())
        codec_.join();
    if (voice_buf_)
        ggml_backend_buffer_free(voice_buf_);
    if (voice_ctx_)
        ggml_free(voice_ctx_);
}

void
Scheduler::build_voice_cache() {
    const char* e = std::getenv("PHONON_VOICE_CACHE");
    if (!fused_prefill_ || (e && std::atoi(e) == 0))
        return;
    const Hparams& h = model_.hparams();
    const int n_voices = (int)model_.voice_names().size();
    const int L = (int)staging_.k_cache().size(), H = h.n_heads, hd = h.head_dim();
    const ggml_type kt = staging_.k_cache()[0]->type;
    ggml_init_params ip{ggml_tensor_overhead() * (size_t)(2 * L * n_voices + 8), nullptr, true};
    voice_ctx_ = ggml_init(ip);
    voice_k_.assign(n_voices, {});
    voice_v_.assign(n_voices, {});
    voice_rows_.assign(n_voices, 0);
    for (int vo = 0; vo < n_voices; ++vo) {
        voice_rows_[vo] = model_.voice_frames(vo);
        for (int l = 0; l < L; ++l) {
            voice_k_[vo].push_back(ggml_new_tensor_3d(voice_ctx_, kt, hd, voice_rows_[vo], H));
            voice_v_[vo].push_back(ggml_new_tensor_3d(voice_ctx_, kt, hd, voice_rows_[vo], H));
        }
    }
    voice_buf_ = ggml_backend_alloc_ctx_tensors(voice_ctx_, model_.flow_backend());
    if (!voice_buf_)
        throw std::runtime_error("phonon: cannot allocate the voice-prefix cache");
    // Prefill each voice on the staging sequence (the same graph as a request's prefill, so the
    // rows are bit-identical to the uncached path) and copy its rows out, head by head.
    std::vector<uint8_t> buf;
    for (int vo = 0; vo < n_voices; ++vo) {
        const std::vector<float> emb = model_.voice_embedding(vo);
        flow_->wait_staging();
        staging_.prefill_embeddings(emb.data(), voice_rows_[vo], 0);
        ggml_backend_synchronize(model_.flow_backend());
        for (int l = 0; l < L; ++l) {
            for (int kv = 0; kv < 2; ++kv) {
                const ggml_tensor* src = kv ? staging_.v_cache()[l] : staging_.k_cache()[l];
                ggml_tensor* dst = kv ? voice_v_[vo][l] : voice_k_[vo][l];
                const size_t n = (size_t)voice_rows_[vo] * src->nb[1];
                buf.resize(n);
                for (int hh = 0; hh < H; ++hh) {
                    ggml_backend_tensor_get(src, buf.data(), (size_t)hh * src->nb[2], n);
                    ggml_backend_tensor_set(dst, buf.data(), (size_t)hh * dst->nb[2], n);
                }
            }
        }
        // Build and run this voice's start graph once (slot 0; overwritten by its first stream).
        flow_->start(0, voice_k_[vo], voice_v_[vo], voice_rows_[vo]);
    }
    flow_->wait_staging();
    staging_voice_ = n_voices - 1;  // the staging sequence now holds the last voice's prefix
    staging_rows_ = voice_rows_[n_voices - 1];
    if (cfg_.verbose) {
        std::fprintf(
            stderr, "phonon: voice-prefix cache: %d voices, %.1f MiB\n", n_voices,
            ggml_backend_buffer_get_size(voice_buf_) / 1048576.0);
    }
}

int
Scheduler::max_streams() const {
    return flow_->n_slots();
}

PhononSynthesisStats
Scheduler::run(
    const std::vector<ChunkPlan>& chunks, int voice, const PhononSynthesisOptions& opts,
    const PhononRuntime::PcmCallback& on_pcm, const PhononRuntime::FrameCallback& on_frame) {
    if (chunks.empty())
        throw std::invalid_argument("nothing to synthesize: the text is empty");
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
        if (broken_)
            std::rethrow_exception(broken_);
        if (stop_)
            throw std::runtime_error("phonon: the scheduler is shutting down");
        if (cfg_.max_queue > 0 && free_slots_.empty() && (int)waiting_.size() >= cfg_.max_queue) {
            throw std::runtime_error("phonon: too many requests waiting for a stream slot");
        }
        waiting_.push_back(&r);
    }
    // Only the stepper waits on step_cv_.
    if (split_lock_)
        step_cv_.notify_one();
    else
        step_cv_.notify_all();

    // Deliver PCM on this thread until the scheduler is done with the request.
    double ttfa = 0.0;
    std::unique_lock<std::mutex> lk(split_lock_ ? r.out_mu : mu_);
    for (;;) {
        r.out_cv.wait(lk, [&] { return !r.pcm.empty() || r.finished; });
        if (r.pcm.empty())
            break;
        std::vector<float> chunk = std::move(r.pcm.front());
        r.pcm.pop_front();
        if (icl_trace_path() && r.delivered < r.decs.size())
            r.decs[r.delivered++].deliver = Clock::now();
        lk.unlock();
        if (!r.cancelled.load()) {
            if (ttfa == 0.0)
                ttfa = ms_since(r.t0);
            if (on_pcm && !on_pcm(chunk.data(), chunk.size()))
                r.cancelled = true;
        }
        lk.lock();
    }
    lk.unlock();
    if (icl_trace_path() && !r.decs.empty()) {
        std::lock_guard<std::mutex> tl(g_trace_mu);
        if (!g_trace) {
            g_trace = std::fopen(icl_trace_path(), "w");
            if (g_trace)
                std::fprintf(
                    g_trace,
                    "req,idx,chunk,first,frames,nbatch,step_n,ready_first,ready_last,start,end,"
                    "deliver,t0,admit,pf_start,pf_end\n");
        }
        const int id = g_trace_id++;
        for (size_t i = 0; g_trace && i < r.delivered; ++i) {
            const Request::Dec& d = r.decs[i];
            std::fprintf(
                g_trace, "%d,%zu,%d,%d,%d,%d,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f\n", id,
                i, d.chunk, d.first, d.frames, d.nbatch, d.step_n_max, us(d.ready_first),
                us(d.ready_last), us(d.start), us(d.end), us(d.deliver), us(r.t0), us(r.t_admit),
                us(r.t_pf_start), us(r.t_pf_end));
        }
        if (g_trace)
            std::fflush(g_trace);
    }
    if (r.error)
        std::rethrow_exception(r.error);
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
    }
    catch (...) {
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
    if (r.chunk == 0) {
        r.t_pf_start = t;
        r.t_pf_end = Clock::now();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        r.codec_q.push_back({kChunkStart, {}});
    }
    codec_cv_.notify_one();
    return true;
}

void
Scheduler::start_chunks(std::vector<Request*>& rs) {
    const auto t = Clock::now();
    // Group by voice: the staging FlowLm holds one voice prefix at a time.
    std::stable_sort(rs.begin(), rs.end(), [](const Request* a, const Request* b) {
        return a->voice < b->voice;
    });
    std::vector<int> slot, pos0, ntok;
    std::vector<const int32_t*> toks;
    std::vector<Request*> ok;
    for (Request* r : rs) {
        const ChunkPlan& c = (*r->chunks)[r->chunk];
        int voice_rows = 0;
        try {
            const bool cached = r->voice >= 0 && r->voice < (int)voice_rows_.size();
            if (!cached && staging_voice_ != r->voice) {
                flow_->wait_staging();  // earlier copies read the old prefix
                const std::vector<float> emb = model_.voice_embedding(r->voice);
                staging_voice_ = -1;
                staging_rows_ = model_.voice_frames(r->voice);
                staging_.prefill_embeddings(emb.data(), staging_rows_, 0);
                staging_voice_ = r->voice;
            }
            voice_rows = cached ? voice_rows_[r->voice] : staging_rows_;
            const int rows = voice_rows + (int)c.tokens.size();
            if (rows + c.frame_budget > flow_->capacity()) {
                throw std::runtime_error("phonon: sequence exceeds the KV capacity");
            }
            if (cached)  // voice prefix (cached) + BOS
                flow_->start(r->slot, voice_k_[r->voice], voice_v_[r->voice], voice_rows);
            else
                flow_->start(r->slot, staging_, staging_rows_);  // voice prefix + BOS
            r->pos0 = rows;
        }
        catch (...) {
            r->error = std::current_exception();
            finish_flow(*r);
            continue;
        }
        slot.push_back(r->slot);
        pos0.push_back(voice_rows);
        ntok.push_back((int)c.tokens.size());
        toks.push_back(c.tokens.data());
        ok.push_back(r);
    }
    if (ok.empty())
        return;
    uint64_t ticket = 0;
    try {
        ticket = flow_->prefill((int)ok.size(), slot.data(), pos0.data(), ntok.data(), toks.data());
    }
    catch (...) {
        const std::exception_ptr e = std::current_exception();
        for (Request* r : ok) {
            r->error = e;
            finish_flow(*r);
        }
        return;
    }
    const double share = ms_since(t) / ok.size();
    for (Request* r : ok) {
        const ChunkPlan& c = (*r->chunks)[r->chunk];
        r->submitted = 0;
        r->collected = 0;
        r->eos = EosPolicy{c.frames_after_eos};
        r->snaps.clear();
        r->needs_start = false;
        r->chunk_done = false;
        r->prefill_ticket = flow_->prefill_skip_mode() ? ticket : 0;
        r->st.text_tokens += (int)c.tokens.size();
        r->st.prep_ms += share;
        if (r->chunk == 0) {
            r->t_pf_start = t;
            r->t_pf_end = Clock::now();  // submitted; fused prefill may still run on the GPU
        }
        if (!split_lock_) {
            std::lock_guard<std::mutex> lk(mu_);
            r->codec_q.push_back({kChunkStart, {}});
        }
    }
    if (split_lock_) {  // one lock for the whole batch
        std::lock_guard<std::mutex> lk(mu_);
        for (Request* r : ok) r->codec_q.push_back({kChunkStart, {}});
    }
    codec_cv_.notify_one();
}

void
Scheduler::release_slot(Request& r) {
    // mu_ held.
    if (--r.slot_refs == 0) {
        free_slots_.push_back(r.slot);
        if (split_lock_)
            step_cv_.notify_one();
        else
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
    if (e && !broken_)
        broken_ = e;
    stop_ = true;
    step_cv_.notify_all();
    codec_cv_.notify_all();
    if (--running_ > 0)
        return;
    // Both threads are gone: fail every request still waiting or in progress.
    std::exception_ptr err =
        broken_ ? broken_
                : std::make_exception_ptr(std::runtime_error("phonon: the scheduler stopped"));
    auto fail = [&](Request* r) {
        std::unique_lock<std::mutex> ol(r->out_mu, std::defer_lock);
        if (split_lock_)
            ol.lock();
        if (!r->error)
            r->error = err;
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
                if (stop_)
                    break;
                while (!waiting_.empty() && !free_slots_.empty()) {
                    Request* r = waiting_.front();
                    waiting_.pop_front();
                    r->slot = free_slots_.back();
                    free_slots_.pop_back();
                    r->slot_refs = 2;
                    r->st.queue_ms = ms_since(r->t0);
                    r->t_admit = Clock::now();
                    codec_streams_.push_back(r);
                    active_.push_back(r);
                }
            }
            // Start chunks of streams with no step in flight.
            if (fused_prefill_) {
                std::vector<Request*> starts;
                for (Request* r : active_) {
                    if (r->needs_start && r->in_flight == 0)
                        starts.push_back(r);
                }
                if (!starts.empty()) {
                    int toks = 0;
                    for (Request* r : starts) toks += (int)(*r->chunks)[r->chunk].tokens.size();
                    PHN_NVTX("prefill n=%d tokens=%d", (int)starts.size(), toks);
                    start_chunks(starts);
                }
            }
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
                uint64_t oldest_pending = 0;
                for (Request* r : active_) {
                    const ChunkPlan& c = (*r->chunks)[r->chunk];
                    if (r->needs_start || r->chunk_done || r->submitted >= c.frame_budget)
                        continue;
                    if (r->prefill_ticket) {  // skip mode: join steps once its prefill is complete
                        if (!flow_->prefill_done(r->prefill_ticket)) {
                            if (!oldest_pending || r->prefill_ticket < oldest_pending)
                                oldest_pending = r->prefill_ticket;
                            continue;
                        }
                        r->prefill_ticket = 0;
                    }
                    float* noise = b_noise.data() + batch.size() * ldim;
                    if (r->replay) {
                        for (int i = 0; i < ldim; ++i)
                            noise[i] = (*r->replay)[r->replay_index++ % r->replay->size()];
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
                if (batch.empty() && oldest_pending && in_flight_.empty()) {
                    flow_->prefill_wait(oldest_pending);  // nothing else to do: block, don't spin
                }
                if (!batch.empty()) {
                    const auto t = Clock::now();
                    PHN_NVTX("step_submit n=%d", (int)batch.size());
                    flow_->submit((int)batch.size(), b_slot.data(), b_pos.data(), b_noise.data());
                    const double share = ms_since(t) / batch.size();
                    for (Request* r : batch) r->st.flow_ms += share;
                    in_flight_.push_back(batch);
                    submitted = true;
                }
            }
            // Collect the oldest step once the pipeline is full or nothing more can be queued.
            if (!in_flight_.empty() &&
                (!submitted || flow_->pending() >= flow_->pipeline_depth())) {
                std::vector<Request*> step = std::move(in_flight_.front());
                in_flight_.pop_front();
                lat.resize(step.size() * ldim);
                eos.resize(step.size());
                const auto t = Clock::now();
                {
                    PHN_NVTX("step_collect n=%d", (int)step.size());
                    flow_->collect(lat.data(), eos.data());
                }
                const double share = ms_since(t) / step.size();
                std::vector<std::pair<Request*, std::vector<float>>> out;
                std::vector<int> out_chunk;
                for (size_t b = 0; b < step.size(); ++b) {
                    Request& r = *step[b];
                    --r.in_flight;
                    r.st.flow_ms += share;
                    if (r.chunk_done)
                        continue;  // speculative step past the stop: dropped
                    const float* latent = lat.data() + b * ldim;
                    const auto after = r.snaps.front();
                    r.snaps.pop_front();
                    if (r.on_frame)
                        (*r.on_frame)((int)r.chunk, r.collected, latent, eos[b]);
                    out.emplace_back(&r, std::vector<float>(latent, latent + ldim));
                    out_chunk.push_back((int)r.chunk);
                    ++r.collected;
                    ++r.st.frames;
                    bool stop = r.cancelled.load();
                    if (r.eos.should_stop(eos[b] > h.eos_threshold)) {
                        // As a solo run: the RNG continues from just after the last kept frame.
                        stop = true;
                        r.rng = after.first;
                        r.replay_index = after.second;
                    }
                    if (r.collected >= (*r.chunks)[r.chunk].frame_budget)
                        stop = true;
                    if (stop) {
                        r.chunk_done = true;
                        ++r.st.chunks;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    const auto tc = Clock::now();
                    for (size_t o = 0; o < out.size(); ++o) {
                        out[o].first->codec_q.push_back(
                            {kLatent, std::move(out[o].second), tc, out_chunk[o],
                             (int)step.size()});
                    }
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
    }
    catch (...) {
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
        if (n == 0)
            return false;
        if (r->cancelled.load())
            return true;
        const size_t need = r->ndec == 1 && codec_ramp_ > 0 ? (size_t)codec_ramp_ : min_batch;
        if (!r->first_audio)  // a short chunk (marker behind) goes with what it has
            return n >= (size_t)codec_first_ || n < r->codec_q.size();
        return n >= need || n < r->codec_q.size();
    };
    // In the ramp: first audio delivered, second decode pending, its ramp frames queued.
    auto ramping = [&](const Request* r) {
        return codec_ramp_ > 0 && r->first_audio && r->ndec == 1 && avail(r) >= (size_t)codec_ramp_;
    };
    auto has_work = [&] {
        for (const Request* r : codec_streams_) {
            if (!r->codec_q.empty() && (r->codec_q.front().kind != kLatent || ready(r)))
                return true;
        }
        return false;
    };
    try {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            codec_cv_.wait(lk, [&] { return stop_ || has_work(); });
            if (stop_)
                break;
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
                    std::unique_lock<std::mutex> ol(r->out_mu, std::defer_lock);
                    if (split_lock_)
                        ol.lock();
                    r->finished = true;
                    r->out_cv.notify_all();  // under the output lock: r may be gone after it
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
                    while (!r->codec_q.empty() && r->codec_q.front().kind == kLatent)
                        r->codec_q.pop_front();
                }
            }
            // A residue: the chunk's last latents (fewer than a full decode), a marker behind them.
            auto residue = [&](const Request* r) {
                const size_t n = avail(r);
                return n > 0 && n < r->codec_q.size() && n < min_batch && r->first_audio;
            };
            std::vector<int> take;  // latents taken per batch entry (< frames: padded, PCM trimmed)
            for (Request* r : codec_streams_) {
                if (ready(r) && !r->first_audio)
                    batch.push_back(r);
            }
            if (!batch.empty()) {
                // First audio: codec_first_ frames (a stream short of them has a marker behind
                // its latents: padded, PCM trimmed, and the Mimi state is reset at the marker).
                frames = (size_t)codec_first_;
            } else if (std::any_of(codec_streams_.begin(), codec_streams_.end(), ramping)) {
                // Second decodes next, codec_ramp_ frames each (as first audio: ahead of the
                // steady-state decodes, which a stream with fewer frames could not join).
                frames = (size_t)codec_ramp_;
                for (Request* r : codec_streams_) {
                    if (ramping(r))
                        batch.push_back(r);
                }
            } else if (
                codec_residue_ == 2 &&
                std::any_of(codec_streams_.begin(), codec_streams_.end(), residue)) {
                // Residues first: every residue stream, with the largest power of two all of them
                // have.
                size_t least = MimiDecoder::kMaxStreamFrames;
                for (Request* r : codec_streams_) {
                    if (residue(r))
                        least = std::min(least, avail(r));
                }
                frames = 1;
                while (frames * 2 <= least) frames *= 2;
                for (Request* r : codec_streams_) {
                    if (residue(r))
                        batch.push_back(r);
                }
            } else {
                size_t most = 0;
                for (Request* r : codec_streams_) {
                    if (ready(r))
                        most = std::max(most, avail(r));
                }
                if (most == 0)
                    continue;
                frames = 1;
                while (frames * 2 <= std::min(most, (size_t)MimiDecoder::kMaxStreamFrames))
                    frames *= 2;
                for (Request* r : codec_streams_) {
                    if (ready(r) && avail(r) >= frames)
                        batch.push_back(r);
                }
                if (codec_residue_ == 1) {
                    // Pad residues into this decode: the Mimi state is reset at the marker, and
                    // decoding is causal, so the padding frames only produce PCM that is dropped.
                    for (Request* r : codec_streams_) {
                        if (ready(r) && avail(r) < frames && residue(r))
                            batch.push_back(r);
                    }
                }
            }
            take.clear();
            for (Request* r : batch) take.push_back((int)std::min(frames, avail(r)));
            slots.clear();
            lat.resize(batch.size() * frames * ldim);
            const bool tracing = icl_trace_path() != nullptr;
            const bool first_dec = !batch.empty() && !batch[0]->first_audio;
            for (size_t b = 0; b < batch.size(); ++b) {
                Request* r = batch[b];
                slots.push_back(r->slot);
                if (tracing) {
                    Request::Dec d{};
                    d.ready_first = r->codec_q.front().t;
                    d.chunk = r->codec_q.front().chunk;
                    d.frames = (int)frames;
                    d.nbatch = (int)batch.size();
                    d.first = first_dec;
                    d.frames = take[b];
                    for (size_t f = 0; f < (size_t)take[b]; ++f) {
                        d.ready_last = std::max(d.ready_last, r->codec_q[f].t);
                        d.step_n_max = std::max(d.step_n_max, r->codec_q[f].step_n);
                    }
                    std::unique_lock<std::mutex> ol(r->out_mu, std::defer_lock);
                    if (split_lock_)
                        ol.lock();
                    r->decs.push_back(d);
                }
                for (size_t f = 0; f < frames; ++f) {
                    if ((int)f >= take[b]) {  // padding: repeat the last real latent
                        std::copy_n(
                            lat.begin() + (b * frames + f - 1) * ldim, ldim,
                            lat.begin() + (b * frames + f) * ldim);
                        continue;
                    }
                    const std::vector<float>& l = r->codec_q.front().latent;
                    std::copy(l.begin(), l.end(), lat.begin() + (b * frames + f) * ldim);
                    r->codec_q.pop_front();
                }
            }
            lk.unlock();
            pcm.resize(batch.size() * frames * fs);
            const auto t = Clock::now();
            {
                PHN_NVTX(
                    "mimi_decode n=%d frames=%d first=%d", (int)batch.size(), (int)frames,
                    (int)first_dec);
                mimi_->decode((int)batch.size(), slots.data(), lat.data(), (int)frames, pcm.data());
            }
            const auto t_end = Clock::now();
            const double share = ms_since(t) / batch.size();
            if (split_lock_) {
                // Copy each stream's PCM outside every lock, then hand it over under the stream's
                // own lock only; mu_ is retaken just to wait for the next round. Every request in
                // the batch is still unfinished (only this thread sets `finished`).
                for (size_t b = 0; b < batch.size(); ++b) {
                    Request* r = batch[b];
                    const float* p = pcm.data() + b * frames * fs;
                    std::vector<float> chunk(p, p + take[b] * fs);
                    r->first_audio = true;
                    ++r->ndec;
                    r->st.samples += take[b] * fs;
                    r->st.codec_ms += share;
                    {
                        std::lock_guard<std::mutex> ol(r->out_mu);
                        if (tracing) {
                            r->decs.back().start = t;
                            r->decs.back().end = t_end;
                        }
                        r->pcm.push_back(std::move(chunk));
                    }
                    r->out_cv.notify_one();
                }
                lk.lock();
                continue;
            }
            lk.lock();
            if (tracing) {
                for (Request* r : batch) {
                    r->decs.back().start = t;
                    r->decs.back().end = t_end;
                }
            }
            for (size_t b = 0; b < batch.size(); ++b) {
                Request* r = batch[b];
                const float* p = pcm.data() + b * frames * fs;
                r->pcm.emplace_back(p, p + take[b] * fs);
                r->first_audio = true;
                ++r->ndec;
                r->st.samples += take[b] * fs;
                r->st.codec_ms += share;
                r->out_cv.notify_one();
            }
        }
    }
    catch (...) {
        err = std::current_exception();
    }
    thread_exit(err);
}

}  // namespace nemo_speech::tts::phonon
