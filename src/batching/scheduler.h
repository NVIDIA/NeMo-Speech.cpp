// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// In-flight (continuous) batching scheduler for autoregressive decoders. Model-agnostic: the
// MagpieTTS and Canary (AED) engines instantiate it with their own step rows.
//
// One scheduler thread owns the model. Each iteration it admits queued requests into free slots,
// runs a bounded amount of prefill (whatever a model does before its first decoder step, plus
// that step) and decodes one step for every request in the decode phase as one batched step. A
// request that ends, fails or is cancelled leaves the batch in that iteration; its slot is reused
// from the next one. A request may consist of several segments (MagpieTTS text chunks, Canary
// audio segments): each segment is prefilled again on the request's slot. Finishing a request
// (e.g. draining its audio) runs off the scheduler thread.
//
// The scheduler only sees IRequest and IBackend, so it is tested with fakes.
//
// Traits supplies:
//   using RowInput = ...;    // what a request feeds into one step (default-constructible)
//   using RowOutput = ...;   // what a step produced for a request
//   static const char* name();  // label for logs and NVTX ranges
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "nvtx_utils.h"
#include "slot_pool.h"

namespace nemo_speech::batching {

enum class StepStatus { Continue, EndSegment, Failed };

// The per-request side driven by the scheduler (all calls on the scheduler thread except
// finish()/abort(), which run on a finishing thread).
template <class Traits>
class IRequest {
   public:
    using RowInput = typename Traits::RowInput;
    using RowOutput = typename Traits::RowOutput;
    using Status = StepStatus;

    virtual ~IRequest() = default;
    // Admission (a slot was assigned). False = failed.
    virtual bool start() = 0;
    // Prepare the next segment. False = failed.
    virtual bool beginSegment() = 0;
    // Before every step: fill the row (prefill fields included on a segment's first step).
    // EndSegment when the segment's step budget is used up, Failed when the request broke.
    virtual Status prepareStep(RowInput& row) = 0;
    // Apply the step's output; EndSegment when the segment ended with this step.
    virtual Status applyStep(const RowOutput& out) = 0;
    // Close the current segment; more = another segment follows. False = failed.
    virtual bool endSegment(bool& more) = 0;
    // Complete the request (drain outputs); returns overall success.
    virtual bool finish() = 0;
    // Stop the request after a failure or cancellation.
    virtual void abort() = 0;
};

// The model side: per-slot prefill, batched decode steps.
template <class Traits>
class IBackend {
   public:
    using RowInput = typename Traits::RowInput;
    using RowOutput = typename Traits::RowOutput;

    virtual ~IBackend() = default;
    // Prefill `row`'s segment into `slot` and run its first step.
    virtual bool prefill(int slot, const RowInput& row, RowOutput& out) = 0;
    // Whether prefill runs the segment's first step. When false, prefill only seeds the slot (its
    // output is ignored) and the first step runs in the next decode step with the other rows: the
    // runners call prepareStep again for it, so prepareStep must not advance the request.
    virtual bool prefillSteps() const { return true; }
    // Whether prefillBatch batches. When false the runners prepare and prefill one request at a
    // time (prepareStep, prefill, applyStep), so a row may point at state the next request's
    // beginSegment overwrites (MagpieTTS's shared text encoder output). When true every prefilled
    // row of an iteration must own its inputs until prefillBatch returns.
    virtual bool batchesPrefill() const { return false; }
    // Prefill several slots; ok[i] reports row i. The default prefills them one by one; models
    // whose prefill batches (e.g. an encoder pass) override it and batchesPrefill().
    virtual void prefillBatch(
        const std::vector<int>& slots, const std::vector<const RowInput*>& rows,
        std::vector<RowOutput>& out, std::vector<char>& ok) {
        out.assign(rows.size(), RowOutput{});
        ok.assign(rows.size(), 0);
        for (size_t i = 0; i < rows.size(); ++i) {
            ok[i] = prefill(slots[i], *rows[i], out[i]) ? 1 : 0;
        }
    }
    // Whether prefillBatch only starts the prefill (e.g. an encoder pass on another thread and
    // stream). The runners then let decode steps go on and take each row's result from
    // collectPrefills; a slot stays reserved until its prefill was collected. Implies
    // batchesPrefill().
    virtual bool prefillsAsync() const { return false; }
    // Finished asynchronous prefills: slots[i] with out[i] and ok[i]. With wait, blocks until one
    // finishes (or none is outstanding).
    virtual void collectPrefills(
        std::vector<int>& slots, std::vector<RowOutput>& out, std::vector<char>& ok, bool wait) {
        (void)wait;
        slots.clear();
        out.clear();
        ok.clear();
    }
    // One step for every (slot, row) pair, in one batched step.
    virtual bool decode(
        const std::vector<int>& slots, const std::vector<const RowInput*>& rows,
        std::vector<RowOutput>& out) = 0;
    // The slot's request left the batch.
    virtual void release(int slot) = 0;
    // The slot's segment ended and another follows (prefilled later on the same slot).
    virtual void segmentEnded(int slot) { (void)slot; }
};

struct SchedulerConfig {
    // Requests admitted together (slots of the K/V arenas).
    int max_slots = 8;
    // Rows of one decode step; 0 = max_slots. Fewer than max_slots prefills requests ahead: they
    // wait, prefilled, for a decode row (admission order), and prefill runs at once whenever a
    // decode row would otherwise stay empty.
    int max_decode_rows = 0;
    // Prefills the scheduler runs between two decode steps, and how many decode steps may run
    // back to back while requests wait for prefill.
    int max_prefills_per_iter = 2;
    int max_decode_steps_before_prefill = 1;
    // When > 0, prefill also runs (after at least one decode step) as soon as this many requests
    // wait for it, so max_decode_steps_before_prefill can be large without leaving a full batch
    // of free slots idle. Models whose prefill batches (an encoder pass) use it to gather freed
    // slots into one prefill instead of one per decode step.
    // With asynchronous prefill (IBackend::prefillsAsync) one prefill runs at a time, alongside
    // the decode steps; the next starts once it finished and prefill_batch_min requests wait, or
    // at once when a decode row would stay empty.
    int prefill_batch_min = 0;
    // Requests waiting for a slot; submissions beyond it are rejected.
    size_t max_queue_depth = 256;
};

struct Stats {
    uint64_t submitted = 0;
    uint64_t completed = 0;
    uint64_t failed = 0;
    uint64_t cancelled = 0;
    uint64_t rejected = 0;
    uint64_t decode_steps = 0;
    uint64_t decode_rows = 0;  // sum of rows over decode steps (mean batch = rows / steps)
    uint64_t prefills = 0;
    double prefill_ms = 0.0;  // scheduler time in prefill
    double decode_ms = 0.0;   // scheduler time in batched decode steps (incl. request updates)
    int max_active = 0;
    int queued = 0;
    int active = 0;
};

template <class Traits>
class Scheduler {
   public:
    using Request = IRequest<Traits>;
    using Backend = IBackend<Traits>;
    using RowInput = typename Traits::RowInput;
    using RowOutput = typename Traits::RowOutput;
    using RequestPtr = std::shared_ptr<Request>;
    // Called once per request, from the finishing thread or the scheduler thread.
    using Done = std::function<void(bool ok)>;

    Scheduler(Backend& backend, const SchedulerConfig& config)
        : backend_(backend), config_(config), pool_(config.max_slots),
          slot_owner_(static_cast<size_t>(std::max(0, config.max_slots)), 0),
          prefill_range_(std::string(Traits::name()) + "_batch_prefill"),
          decode_range_(std::string(Traits::name()) + "_batch_decode_step") {
        config_.max_prefills_per_iter = std::max(1, config_.max_prefills_per_iter);
        config_.max_decode_steps_before_prefill = std::max(0, config_.max_decode_steps_before_prefill);
    }
    ~Scheduler() { stop(); }

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    // Run the loop on an internal thread. Without start(), the caller drives it with runOnce().
    void start() {
        if (thread_.joinable() || stopping_) {
            return;
        }
        thread_ = std::thread(&Scheduler::loop, this);
    }

    // Fails queued requests, aborts active ones and joins every thread.
    void stop() {
        if (stopping_.exchange(true)) {
            return;
        }
        wake_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
        // Never-admitted requests just report failure, admitted ones are aborted.
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (EntryPtr& e : incoming_) waiting_.push_back(e);
            incoming_.clear();
        }
        for (EntryPtr& e : waiting_) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                --stats_.queued;
                ++stats_.failed;
            }
            e->done(false);
        }
        waiting_.clear();
        while (prefilling_ > 0 && collectPrefills(true)) {
        }
        const std::vector<EntryPtr> active = active_;
        for (const EntryPtr& e : active) fail(e);
        reapFinishers(true);
    }

    // Queue a request; returns its id, or -1 when the queue is full or the scheduler stopped
    // (done is not called then).
    int64_t submit(RequestPtr request, Done done) {
        if (!request) {
            return -1;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_ || static_cast<size_t>(std::max(0, stats_.queued)) >= config_.max_queue_depth) {
            ++stats_.rejected;
            return -1;
        }
        auto e = std::make_shared<Entry>();
        e->id = next_id_++;
        e->request = std::move(request);
        e->done = std::move(done);
        incoming_.push_back(e);
        ++stats_.submitted;
        ++stats_.queued;
        wake_.notify_all();
        return e->id;
    }

    // Cancel a queued or active request (its done(false) follows). False for unknown ids.
    bool cancel(int64_t id) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (id <= 0 || id >= next_id_) {
            return false;
        }
        cancel_ids_.push_back(id);
        wake_.notify_all();
        return true;
    }

    // One scheduler iteration; false when there was nothing to do.
    bool runOnce() {
        reapFinishers(false);
        ingest();
        dropCancelled();
        admit();
        bool did = collectPrefills(false);
        did = runPrefills() || did;
        did = runDecode() || did;
        if (!did && prefilling_ > 0) {
            did = collectPrefills(true);  // nothing to decode: wait for the running prefill
        }
        if (!did) {
            idle_.notify_all();
        }
        return did;
    }

    // Wait until no request is queued, active or finishing (manual mode helper for tests).
    void waitIdle() {
        for (;;) {
            if (thread_.joinable()) {
                std::unique_lock<std::mutex> lock(mutex_);
                idle_.wait_for(lock, std::chrono::milliseconds(20));
                if (incoming_.empty() && stats_.queued == 0 && stats_.active == 0 && finishing_ == 0)
                    return;
                continue;
            }
            const bool did = runOnce();
            if (!did && waiting_.empty() && active_.empty()) {
                std::unique_lock<std::mutex> lock(mutex_);
                if (!incoming_.empty() || !cancel_ids_.empty())
                    continue;
                if (finishing_ == 0)
                    break;
                idle_.wait_for(lock, std::chrono::milliseconds(20));
            }
        }
        if (!thread_.joinable()) {
            reapFinishers(true);
        }
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return stats_;
    }

    // Slot of an active request (-1 otherwise); for tests.
    int slotOf(int64_t id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t s = 0; s < slot_owner_.size(); ++s) {
            if (slot_owner_[s] == id) {
                return static_cast<int>(s);
            }
        }
        return -1;
    }

   private:
    // Prefilling: an asynchronous prefill runs for the request's segment.
    enum class Phase { Queued, Prefill, Prefilling, Decode };
    struct Entry {
        int64_t id = 0;
        RequestPtr request;
        Done done;
        Phase phase = Phase::Queued;
        int slot = -1;
        bool cancel = false;
        bool ended_ok = false;  // left the batch after its last segment (vs failed/cancelled)
        bool stepping = false;  // decoded a step of its current segment: keeps its decode row
        RowInput row;
    };
    using EntryPtr = std::shared_ptr<Entry>;

    // Adds the scope's duration to a stats_ field.
    struct AddTime {
        Scheduler* s;
        double Stats::*field;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~AddTime() {
            std::lock_guard<std::mutex> lock(s->mutex_);
            s->stats_.*field +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    };

    void loop() {
        while (!stopping_) {
            if (runOnce()) {
                continue;
            }
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait_for(lock, std::chrono::milliseconds(50), [&] {
                return stopping_ || !incoming_.empty() || !cancel_ids_.empty();
            });
        }
    }

    void ingest() {
        std::vector<int64_t> cancels;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (EntryPtr& e : incoming_) waiting_.push_back(std::move(e));
            incoming_.clear();
            cancels.swap(cancel_ids_);
        }
        for (int64_t id : cancels) {
            for (EntryPtr& e : waiting_)
                if (e->id == id)
                    e->cancel = true;
            for (EntryPtr& e : active_)
                if (e->id == id)
                    e->cancel = true;
        }
    }

    void dropCancelled() {
        for (auto it = waiting_.begin(); it != waiting_.end();) {
            if ((*it)->cancel) {
                EntryPtr e = *it;
                it = waiting_.erase(it);
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    --stats_.queued;
                    ++stats_.cancelled;
                }
                e->done(false);
            } else {
                ++it;
            }
        }
        const std::vector<EntryPtr> active = active_;
        for (const EntryPtr& e : active) {
            if (e->cancel && e->phase != Phase::Prefilling) {  // a running prefill: once collected
                fail(e);
            }
        }
    }

    void admit() {
        while (!waiting_.empty() && pool_.available() > 0) {
            EntryPtr e = waiting_.front();
            waiting_.pop_front();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                --stats_.queued;
            }
            e->slot = pool_.acquire();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                slot_owner_[static_cast<size_t>(e->slot)] = e->id;
            }
            e->phase = Phase::Prefill;
            active_.push_back(e);
            if (!e->request->start()) {
                fail(e);
            }
        }
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.active = static_cast<int>(active_.size());
        stats_.max_active = std::max(stats_.max_active, stats_.active);
    }

    void removeActive(const EntryPtr& e) {
        active_.erase(std::remove(active_.begin(), active_.end(), e), active_.end());
        if (e->slot >= 0) {
            backend_.release(e->slot);
            pool_.release(e->slot);
            std::lock_guard<std::mutex> lock(mutex_);
            slot_owner_[static_cast<size_t>(e->slot)] = 0;
            e->slot = -1;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.active = static_cast<int>(active_.size());
    }

    void fail(const EntryPtr& e) {
        if (std::find(active_.begin(), active_.end(), e) == active_.end()) {
            return;
        }
        removeActive(e);
        e->ended_ok = false;
        finishAsync(e);
    }

    void endSegment(const EntryPtr& e) {
        bool more = false;
        if (!e->request->endSegment(more)) {
            fail(e);
            return;
        }
        if (more) {
            e->phase = Phase::Prefill;  // keeps its slot; the next prefill reseeds it
            e->stepping = false;
            backend_.segmentEnded(e->slot);
            return;
        }
        removeActive(e);
        e->ended_ok = true;
        finishAsync(e);
    }

    void finishAsync(const EntryPtr& e) {
        const bool ok_path = e->ended_ok && !e->cancel;
        auto flag = std::make_shared<std::atomic<bool>>(false);
        ++finishing_;
        Finisher f;
        f.done = flag;
        f.thread = std::thread([this, e, ok_path, flag]() {
            bool ok = false;
            if (ok_path) {
                ok = e->request->finish();
            } else {
                e->request->abort();
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (ok)
                    ++stats_.completed;
                else if (e->cancel)
                    ++stats_.cancelled;
                else
                    ++stats_.failed;
            }
            e->done(ok);
            flag->store(true);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                --finishing_;
            }
            idle_.notify_all();
            wake_.notify_all();
        });
        finishers_.push_back(std::move(f));
    }

    void reapFinishers(bool all) {
        for (auto it = finishers_.begin(); it != finishers_.end();) {
            if (all || it->done->load()) {
                it->thread.join();
                it = finishers_.erase(it);
            } else {
                ++it;
            }
        }
    }

    // Applies a prefill's output: the request decodes next, ends its segment or failed.
    void applyOutput(const EntryPtr& e, const RowOutput& out) {
        if (!backend_.prefillSteps()) {
            e->phase = Phase::Decode;  // its first step joins a decode step
            return;
        }
        const StepStatus st = e->request->applyStep(out);
        if (st == StepStatus::Failed) {
            fail(e);
        } else if (st == StepStatus::EndSegment) {
            endSegment(e);
        } else {
            e->phase = Phase::Decode;
            e->stepping = true;
        }
    }

    bool runPrefills() {
        std::vector<EntryPtr> pending;
        int n_decoding = 0;
        for (const EntryPtr& e : active_) {
            if (e->phase == Phase::Prefill)
                pending.push_back(e);
            else if (e->phase == Phase::Decode)
                ++n_decoding;
        }
        const bool decoding = n_decoding > 0;
        if (pending.empty()) {
            return false;
        }
        const bool async = backend_.prefillsAsync();
        if (async) {
            // One prefill at a time; the requests that wait meanwhile gather into the next.
            if (prefilling_ > 0) {
                return false;
            }
            const bool gathered = static_cast<int>(pending.size()) >= std::max(1, config_.prefill_batch_min);
            if (decoding && !gathered && n_decoding >= decodeRows()) {
                return false;
            }
        } else if (decoding && decode_steps_since_prefill_ < config_.max_decode_steps_before_prefill) {
            // Prefill takes priority over decoding, but at most every max_decode_steps_before_prefill
            // decode steps while other requests are decoding, so it cannot stall them for long; or
            // sooner once prefill_batch_min requests wait.
            const bool gathered = config_.prefill_batch_min > 0 && decode_steps_since_prefill_ >= 1 &&
                                  static_cast<int>(pending.size()) >= config_.prefill_batch_min;
            const bool ahead = decodeRows() < config_.max_slots;
            if (!gathered && !(ahead && n_decoding < decodeRows())) {
                return false;
            }
        }
        decode_steps_since_prefill_ = 0;
        AddTime add_time{this, &Stats::prefill_ms};
        const ggml_nvtx::range nvtx_range(prefill_range_.c_str());
        const int budget = std::min<int>(config_.max_prefills_per_iter, static_cast<int>(pending.size()));
        const bool batched = backend_.batchesPrefill();
        std::vector<EntryPtr> batch;
        for (int i = 0; i < budget; ++i) {
            const EntryPtr& e = pending[static_cast<size_t>(i)];
            if (!e->request->beginSegment()) {
                fail(e);
                continue;
            }
            e->row = RowInput{};
            const StepStatus st = e->request->prepareStep(e->row);
            if (st == StepStatus::Failed) {
                fail(e);
            } else if (st == StepStatus::EndSegment) {
                endSegment(e);
            } else if (batched) {
                batch.push_back(e);
            } else {
                RowOutput out;
                if (!backend_.prefill(e->slot, e->row, out)) {
                    fail(e);
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    ++stats_.prefills;
                }
                applyOutput(e, out);
            }
        }
        if (batch.empty()) {
            return true;
        }
        std::vector<int> slots;
        std::vector<const RowInput*> rows;
        for (const EntryPtr& e : batch) {
            slots.push_back(e->slot);
            rows.push_back(&e->row);
        }
        std::vector<RowOutput> outs;
        std::vector<char> ok;
        backend_.prefillBatch(slots, rows, outs, ok);
        for (size_t i = 0; i < batch.size(); ++i) {
            const EntryPtr& e = batch[i];
            if (i >= ok.size() || i >= outs.size() || !ok[i]) {
                fail(e);
                continue;
            }
            if (async) {
                e->phase = Phase::Prefilling;  // collectPrefills completes it
                ++prefilling_;
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++stats_.prefills;
            }
            applyOutput(e, outs[i]);
        }
        return true;
    }

    // Completes the asynchronous prefills that finished (with wait: at least one, unless none
    // runs). True when one completed.
    bool collectPrefills(bool wait) {
        if (prefilling_ == 0) {
            return false;
        }
        std::vector<int> slots;
        std::vector<RowOutput> outs;
        std::vector<char> ok;
        {
            AddTime add_time{this, &Stats::prefill_ms};
            backend_.collectPrefills(slots, outs, ok, wait);
        }
        bool any = false;
        for (size_t i = 0; i < slots.size(); ++i) {
            EntryPtr e;
            for (const EntryPtr& a : active_)
                if (a->slot == slots[i] && a->phase == Phase::Prefilling)
                    e = a;
            if (!e) {
                continue;
            }
            any = true;
            --prefilling_;
            e->phase = Phase::Prefill;
            if (i >= ok.size() || i >= outs.size() || !ok[i] || e->cancel) {
                fail(e);
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++stats_.prefills;
            }
            applyOutput(e, outs[i]);
        }
        return any;
    }

    bool runDecode() {
        AddTime add_time{this, &Stats::decode_ms};
        std::vector<EntryPtr> batch;
        // Rows already decoding keep their place; the others take free rows in admission order.
        std::vector<EntryPtr> active;
        for (const EntryPtr& e : active_)
            if (e->phase == Phase::Decode && e->stepping)
                active.push_back(e);
        for (const EntryPtr& e : active_)
            if (e->phase == Phase::Decode && !e->stepping)
                active.push_back(e);
        for (const EntryPtr& e : active) {
            if (static_cast<int>(batch.size()) >= decodeRows()) {
                break;  // the rest wait for a row
            }
            e->row = RowInput{};
            const StepStatus st = e->request->prepareStep(e->row);
            if (st == StepStatus::Failed) {
                fail(e);
            } else if (st == StepStatus::EndSegment) {
                endSegment(e);
            } else {
                batch.push_back(e);
            }
        }
        if (batch.empty()) {
            return false;
        }
        const ggml_nvtx::range nvtx_range(decode_range_.c_str());
        std::vector<int> slots;
        std::vector<const RowInput*> rows;
        for (const EntryPtr& e : batch) {
            slots.push_back(e->slot);
            rows.push_back(&e->row);
        }
        std::vector<RowOutput> outs;
        if (!backend_.decode(slots, rows, outs) || outs.size() != batch.size()) {
            fprintf(stderr, "%s batch: decode step failed for %zu requests\n", Traits::name(), batch.size());
            for (const EntryPtr& e : batch) fail(e);
            return true;
        }
        ++decode_steps_since_prefill_;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++stats_.decode_steps;
            stats_.decode_rows += batch.size();
        }
        for (size_t i = 0; i < batch.size(); ++i) {
            const EntryPtr& e = batch[i];
            e->stepping = true;
            const StepStatus st = e->request->applyStep(outs[i]);
            if (st == StepStatus::Failed) {
                fail(e);
            } else if (st == StepStatus::EndSegment) {
                endSegment(e);
            }
        }
        return true;
    }

    int decodeRows() const {
        return config_.max_decode_rows > 0 ? std::min(config_.max_decode_rows, config_.max_slots) : config_.max_slots;
    }

    Backend& backend_;
    SchedulerConfig config_;
    SlotPool pool_;

    mutable std::mutex mutex_;  // guards incoming_, cancel_ids_, stats_, the id maps
    std::condition_variable wake_;
    std::condition_variable idle_;
    std::deque<EntryPtr> incoming_;
    std::vector<int64_t> cancel_ids_;
    std::atomic<bool> stopping_{false};
    std::thread thread_;
    int64_t next_id_ = 1;
    Stats stats_;

    // scheduler-thread state
    std::deque<EntryPtr> waiting_;
    std::vector<EntryPtr> active_;  // admitted (prefill or decode), in admission order
    int decode_steps_since_prefill_ = 0;
    int prefilling_ = 0;  // requests in Phase::Prefilling
    struct Finisher {
        std::thread thread;
        std::shared_ptr<std::atomic<bool>> done;
    };
    std::vector<Finisher> finishers_;
    std::atomic<int> finishing_{0};
    std::vector<int64_t> slot_owner_;  // slot -> request id (or 0), read by slotOf
    std::string prefill_range_;
    std::string decode_range_;
};

}  // namespace nemo_speech::batching
