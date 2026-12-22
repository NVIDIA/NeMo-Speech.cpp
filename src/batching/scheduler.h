// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// In-flight (continuous) batching scheduler for autoregressive decoders. Model-agnostic: a model
// implements IRequest / IBackend (interfaces.h) for its Traits.
//
// One scheduler thread owns the model. Each iteration it admits queued requests into free slots,
// runs a bounded amount of prefill (whatever a model does before its first decoder step, plus
// that step) and decodes one step for every request in the decode phase as one batched step. A
// request that ends, fails or is cancelled leaves the batch in that iteration; its slot is reused
// from the next one. A request may consist of several segments: each segment is prefilled again
// on the request's slot. Finishing a request (e.g. draining its audio) runs on a FinisherPool
// worker, off the scheduler thread.
//
// The scheduler only sees IRequest and IBackend, so it is tested with fakes.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "finisher_pool.h"
#include "interfaces.h"
#include "nvtx_utils.h"
#include "request_driver.h"
#include "slot_pool.h"

namespace nemo_speech::batching {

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
    // Burst admission: when at least this many requests wait for prefill, up to this many prefill
    // in one iteration (0 = off). Batched prefill amortizes a burst (e.g. many requests arriving
    // together) while a steady trickle keeps the small per-iteration prefill and its latency.
    int burst_prefills_per_iter = 0;
    // When > 0, prefill also runs (after at least one decode step) as soon as this many requests
    // wait for it, so max_decode_steps_before_prefill can be large without leaving a full batch
    // of free slots idle. Models whose prefill batches (an encoder pass) use it to gather freed
    // slots into one prefill instead of one per decode step.
    // With asynchronous prefill (IBackend::prefillsAsync) one prefill runs at a time, alongside
    // the decode steps; the next starts once it finished and prefill_batch_min requests wait, or
    // at once when a decode row would stay empty.
    int prefill_batch_min = 0;
    // Gather window of a batched prefill: when > 0 and fewer than max_prefills_per_iter requests
    // wait for prefill, the prefill waits up to this long for more to join (decode steps go on),
    // as long as more can (a slot is free or a request is queued).
    int prefill_wait_ms = 0;
    // Static batching (a reference mode): a batch is admitted only once no request is active, when
    // max_slots requests wait or the first has waited static_batch_wait_ms, and runs to completion.
    bool static_batching = false;
    int static_batch_wait_ms = 50;
    // Keep a request's slot reserved until its finish() / abort() returned, for a backend whose
    // per-slot state outlives the decoder steps (e.g. a streaming codec on the same slot index).
    bool hold_slot_until_finished = false;
    // Admitted requests, including those draining or running their completion callback.
    // 0 = unlimited. A free decoder slot may be reused while there is room under this limit.
    size_t max_live_requests = 0;
    // Requests waiting for a slot; submissions beyond it are rejected.
    size_t max_queue_depth = 256;
};

enum class CompletionStatus { Succeeded, Failed, Cancelled };

enum class SubmitRejection { InvalidRequest, QueueFull, Stopped };

template <class Traits>
class Scheduler {
   public:
    using Request = IRequest<Traits>;
    using Backend = IBackend<Traits>;
    using RowInput = typename Traits::RowInput;
    using RowOutput = typename Traits::RowOutput;
    using RequestPtr = std::shared_ptr<Request>;
    // Called once per request, from a finishing thread or the scheduler thread.
    using Done = std::function<void(bool ok)>;
    using DoneWithStatus = std::function<void(CompletionStatus)>;

    Scheduler(Backend& backend, const SchedulerConfig& config)
        : backend_(backend), config_(config), pool_(config.max_slots),
          slot_owner_(static_cast<size_t>(std::max(0, config.max_slots)), 0),
          prefill_range_(std::string(Traits::name()) + "_batch_prefill"),
          decode_range_(std::string(Traits::name()) + "_batch_decode_step"),
          finishers_(config.max_live_requests) {
        config_.max_prefills_per_iter = std::max(1, config_.max_prefills_per_iter);
        config_.max_decode_steps_before_prefill =
            std::max(0, config_.max_decode_steps_before_prefill);
        if (config_.hold_slot_until_finished) {
            finished_slots_.reserve(slot_owner_.size());
        }
    }
    ~Scheduler() { stop(); }

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    // Run the loop on an internal thread. Without start(), the caller drives it with runOnce().
    void start() {
        if (thread_.joinable() || stopping_ || failed_) {
            return;
        }
        thread_ = std::thread(&Scheduler::loop, this);
    }

    // Fails queued requests, aborts active ones and waits for every completion.
    void stop() {
        if (stopping_.exchange(true)) {
            return;
        }
        wake_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
        drainRequests();
    }

    // Queue a request; returns its id, or -1 when the queue is full or the scheduler stopped
    // (done is not called then). If supplied, rejection is set only on failure.
    int64_t submit(RequestPtr request, Done done, SubmitRejection* rejection = nullptr) {
        return submitWithStatus(
            std::move(request),
            [done = std::move(done)](CompletionStatus s) {
                done(s == CompletionStatus::Succeeded);
            },
            rejection);
    }

    int64_t submitWithStatus(
        RequestPtr request, DoneWithStatus done, SubmitRejection* rejection = nullptr) {
        if (!request) {
            if (rejection)
                *rejection = SubmitRejection::InvalidRequest;
            return -1;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        const bool stopped = stopping_ || failed_;
        if (stopped || static_cast<size_t>(std::max(0, stats_.queued)) >= config_.max_queue_depth) {
            ++stats_.rejected;
            if (rejection)
                *rejection = stopped ? SubmitRejection::Stopped : SubmitRejection::QueueFull;
            return -1;
        }
        auto e = std::make_shared<Entry>();
        e->t_submit = traceNow();
        e->id = next_id_++;
        e->request = std::move(request);
        e->done = std::move(done);
        cancellable_.emplace(e->id, e);
        try {
            incoming_.push_back(e);
        }
        catch (...) {
            cancellable_.erase(e->id);
            throw;
        }
        ++stats_.submitted;
        ++stats_.queued;
        wake_.notify_all();
        return e->id;
    }

    // Cancel a queued or active request (its done(false) follows). False for unknown ids.
    bool cancel(int64_t id) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = cancellable_.find(id);
        if (stopping_ || failed_ || it == cancellable_.end()) {
            return false;
        }
        it->second->cancel = true;
        cancellation_pending_ = true;
        wake_.notify_all();
        return true;
    }

    // One scheduler iteration; false when there was nothing to do.
    bool runOnce() {
        if (failed_ || stopping_) {
            return false;
        }
        bool did = false;
        if (!call("scheduler iteration", [&] { did = iterate(); }) || failed_) {
            failed_ = true;
            drainRequests();
            return false;
        }
        return did;
    }

    // Wait until no request is queued, active or finishing (manual mode helper for tests).
    void waitIdle() {
        for (;;) {
            if (thread_.joinable()) {
                std::unique_lock<std::mutex> lock(mutex_);
                idle_.wait_for(lock, std::chrono::milliseconds(20));
                if (incoming_.empty() && stats_.queued == 0 && stats_.active == 0 &&
                    finishing_ == 0)
                    return;
                continue;
            }
            const bool did = runOnce();
            if (!did && active_.empty() && waiting_for_admission_) {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] {
                    return admissionAvailable() || stopping_ || failed_ || cancellation_pending_;
                });
            }
            if (!did && waiting_.empty() && active_.empty()) {
                finishers_.drain();  // a completion may submit more work
                std::lock_guard<std::mutex> lock(mutex_);
                if (incoming_.empty() && !cancellation_pending_)
                    break;
            }
        }
    }

    Stats stats(bool reset_decode_peak = false) const {
        std::lock_guard<std::mutex> lock(mutex_);
        const Stats snapshot = stats_;
        if (reset_decode_peak)
            stats_.max_decode_rows = 0;
        return snapshot;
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
    using Driver = detail::RequestDriver<Traits>;
    using Next = detail::Next;

    template <class Call, class Value = bool>
    static Value call(const char* operation, Call&& fn, Value failure = {}) {
        return detail::guarded_call(Traits::name(), operation, fn, failure);
    }

    // Prefilling: an asynchronous prefill runs for the request's segment.
    enum class Phase { Queued, Prefill, Prefilling, Decode };
    struct Entry {
        int64_t id = 0;
        RequestPtr request;
        DoneWithStatus done;
        Phase phase = Phase::Queued;
        int slot = -1;
        std::atomic<bool> cancel{false};
        bool stepping = false;  // decoded a step of its current segment: keeps its decode row
        RowInput row;
        // Pipelined decode: steps queued and not yet collected, and what the request needs once
        // they are (its segment ended or it failed while they ran; their outputs are dropped).
        int in_flight = 0;
        bool stopped = false;
        Next after_steps = Next::Decode;
        // NEMO_SPEECH_BATCH_TRACE: per-request timeline (microseconds, steady clock)
        int64_t t_submit = 0, t_admit = 0, t_prefill_start = 0;
        int prefill_rows = 0, prefill_pending = 0, decoding_at_prefill = 0;
    };

    static int64_t traceNow() {
        return std::chrono::duration_cast<std::chrono::microseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    static bool traceEnabled() {
        static const bool on = std::getenv("NEMO_SPEECH_BATCH_TRACE") != nullptr;
        return on;
    }
    using EntryPtr = std::shared_ptr<Entry>;

    // Adds the scope's duration to a stats_ field.
    struct AddTime {
        Scheduler* s;
        double Stats::*field;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~AddTime() {
            std::lock_guard<std::mutex> lock(s->mutex_);
            s->stats_.*field +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                    .count();
        }
    };

    bool iterate() {
        waiting_for_output_ = false;
        ingest();
        dropCancelled();
        admit();
        if (failed_)
            return false;
        bool did = collectPrefills(false);
        if (!failed_)
            did = runPrefills() || did;
        if (!failed_)
            did = runDecode() || did;
        if (!failed_ && !did && prefilling_ > 0) {
            did = collectPrefills(true);  // nothing to decode: wait for the running prefill
        }
        if (did && !failed_) {
            afterIteration();
        } else {
            idle_.notify_all();
        }
        return did;
    }

    void loop() {
        if (!call("scheduler worker", [&] {
                while (!stopping_ && !failed_) {
                    if (runOnce()) {
                        continue;
                    }
                    // Recheck gathering batches and blocked output consumers soon.
                    const bool check_soon = (config_.static_batching && !waiting_.empty()) ||
                                            window_open_ || waiting_for_output_;
                    std::unique_lock<std::mutex> lock(mutex_);
                    wake_.wait_for(lock, std::chrono::milliseconds(check_soon ? 2 : 50), [&] {
                        return stopping_ || failed_ || !incoming_.empty() ||
                               cancellation_pending_ ||
                               (waiting_for_admission_ && admissionAvailable());
                    });
                }
            })) {
            failed_ = true;
            drainRequests();
        }
    }

    void drainRequests() {
        // Reject new submissions before removing the queue. Keep active slots until their
        // asynchronous work has returned, including during shutdown after an exception.
        {
            std::lock_guard<std::mutex> lock(mutex_);
            cancellation_pending_ = false;
        }
        for (;;) {
            EntryPtr e;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto& queue = waiting_.empty() ? incoming_ : waiting_;
                if (queue.empty()) {
                    break;
                }
                e = std::move(queue.front());
                queue.pop_front();
                --stats_.queued;
                cancellable_.erase(e->id);
                if (e->cancel)
                    ++stats_.cancelled;
                else
                    ++stats_.failed;
                ++finishing_;
            }
            reportDone(e, false);
        }
        while (prefilling_ > 0 && collectPrefills(true)) {
        }
        while (!steps_.empty()) {
            std::vector<RowOutput> outs;
            call("collect decode", [&] { return backend_.collectDecode(outs); });
            for (const EntryPtr& e : steps_.front()) --e->in_flight;
            steps_.pop_front();
        }
        while (!active_.empty()) {
            const EntryPtr e = active_.back();
            fail(e);
        }
        finishers_.drain();
        std::lock_guard<std::mutex> lock(mutex_);
        recycleFinishedSlots();
    }

    void afterIteration() {
        std::vector<EntryPtr> failures;
        for (const EntryPtr& e : active_) {
            if (e->phase == Phase::Decode &&
                !call("request iteration hook", [&] { e->request->afterIteration(); })) {
                failures.push_back(e);
            }
        }
        for (const EntryPtr& e : failures) fail(e);
        backend_.afterIteration();
    }

    // Whether a batched prefill of `pending` requests runs now (SchedulerConfig::prefill_wait_ms).
    bool prefillWindowClosed(int pending) {
        if (config_.prefill_wait_ms <= 0) {
            return true;
        }
        const auto now = std::chrono::steady_clock::now();
        if (!window_open_) {
            window_open_ = true;
            window_start_ = now;
        }
        const bool can_grow = pool_.available() > 0 || !waiting_.empty();
        if (pending < config_.max_prefills_per_iter && can_grow &&
            now - window_start_ < std::chrono::milliseconds(config_.prefill_wait_ms)) {
            return false;
        }
        window_open_ = false;
        return true;
    }

    // Static batching: whether the waiting requests are admitted now.
    bool staticBatchReady() {
        if (!active_.empty() || waiting_.empty()) {
            batch_forming_ = false;
            return false;
        }
        const auto now = std::chrono::steady_clock::now();
        if (!batch_forming_) {
            batch_forming_ = true;
            batch_wait_start_ = now;
        }
        if (static_cast<int>(waiting_.size()) < pool_.capacity() &&
            now - batch_wait_start_ < std::chrono::milliseconds(config_.static_batch_wait_ms)) {
            return false;
        }
        batch_forming_ = false;
        return true;
    }

    void ingest() {
        std::lock_guard<std::mutex> lock(mutex_);
        while (!incoming_.empty()) {
            waiting_.push_back(incoming_.front());
            incoming_.pop_front();
        }
        cancellation_pending_ = false;
        recycleFinishedSlots();
    }

    // The mutex is held. Reserved slots become available once their completion finished.
    void recycleFinishedSlots() {
        for (int slot : finished_slots_) {
            slot_owner_[static_cast<size_t>(slot)] = 0;
            pool_.release(slot);
        }
        finished_slots_.clear();
    }

    void dropCancelled() {
        for (auto it = waiting_.begin(); it != waiting_.end();) {
            if ((*it)->cancel) {
                EntryPtr e = *it;
                it = waiting_.erase(it);
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    --stats_.queued;
                    cancellable_.erase(e->id);
                    ++stats_.cancelled;
                    ++finishing_;
                }
                reportDone(e, false);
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

    // The mutex is held.
    bool admissionAvailable() const {
        return config_.max_live_requests == 0 ||
               static_cast<size_t>(stats_.active) + static_cast<size_t>(finishing_) <
                   config_.max_live_requests;
    }

    void admit() {
        waiting_for_admission_ = false;
        if (config_.static_batching && !staticBatchReady()) {
            return;
        }
        while (!failed_ && !waiting_.empty() && pool_.available() > 0) {
            EntryPtr e;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!admissionAvailable()) {
                    waiting_for_admission_ = true;
                    break;
                }
                e = waiting_.front();
                active_.push_back(e);
                waiting_.pop_front();
                e->slot = pool_.acquire();
                e->phase = Phase::Prefill;
                e->t_admit = traceNow();
                // Move from queued to active under the same lock.
                --stats_.queued;
                stats_.active = static_cast<int>(active_.size());
                slot_owner_[static_cast<size_t>(e->slot)] = e->id;
            }
            if (!call("start request", [&] { return e->request->start(e->slot); })) {
                fail(e);
            }
        }
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.active = static_cast<int>(active_.size());
        stats_.max_active = std::max(stats_.max_active, stats_.active);
    }

    // Removes the request from the batch; returns its slot when the pool takes it back only once
    // the request finished (hold_slot_until_finished), else -1.
    int removeActive(const EntryPtr& e) {
        active_.erase(std::remove(active_.begin(), active_.end(), e), active_.end());
        int held = -1;
        if (e->slot >= 0) {
            if (!call("release slot", [&] { backend_.release(e->slot); })) {
                failed_ = true;  // a failed release leaves the model's slot state uncertain
            }
            if (config_.hold_slot_until_finished) {
                held = e->slot;
            } else {
                pool_.release(e->slot);
                std::lock_guard<std::mutex> lock(mutex_);
                slot_owner_[static_cast<size_t>(e->slot)] = 0;
            }
            e->slot = -1;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.active = static_cast<int>(active_.size());
        ++finishing_;  // until its done() returned (complete's finisher task)
        return held;
    }

    // Calls done() for a request counted in finishing_, then releases that count.
    void reportDone(const EntryPtr& e, bool ok) {
        const auto status = e->cancel ? CompletionStatus::Cancelled
                            : ok      ? CompletionStatus::Succeeded
                                      : CompletionStatus::Failed;
        call("done callback", [&] { e->done(status); });
        {
            std::lock_guard<std::mutex> lock(mutex_);
            --finishing_;
        }
        idle_.notify_all();
    }

    // The request left the batch: complete it on a finisher.
    void complete(const EntryPtr& e, bool ended_ok) {
        const int held = removeActive(e);
        const bool ok_path = ended_ok && !e->cancel && !failed_;
        auto finish = [this, e, ok_path, held]() {
            bool ok = false;
            if (!ok_path || e->cancel ||
                !call("finish request", [&] { ok = e->request->finish(); })) {
                call("abort request", [&] { e->request->abort(); });
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                cancellable_.erase(e->id);
                ok = ok && !e->cancel;
                if (ok)
                    ++stats_.completed;
                else if (e->cancel)
                    ++stats_.cancelled;
                else
                    ++stats_.failed;
                if (held >= 0) {
                    finished_slots_.push_back(held);  // back to the pool at the next ingest
                }
            }
            reportDone(e, ok);
            wake_.notify_all();
        };
        if (!call("schedule completion", [&] { finishers_.post(finish); })) {
            finish();  // the pool did not accept the task
        }
    }

    void fail(const EntryPtr& e) {
        if (e->in_flight > 0) {
            stopAfterSteps(e, Next::Failed);  // its steps in flight still use the slot
            return;
        }
        if (std::find(active_.begin(), active_.end(), e) != active_.end()) {
            complete(e, false);
        }
    }

    // Pipelined decode: the request takes no more steps; `next` applies once its steps in flight
    // were collected (a failure wins over an ended segment).
    void stopAfterSteps(const EntryPtr& e, Next next) {
        if (!e->stopped || next == Next::Failed) {
            e->after_steps = next;
        }
        e->stopped = true;
    }

    // Acts on what the request needs next (anything but Ready).
    void handle(const EntryPtr& e, Next next) {
        switch (next) {
            case Next::Decode:
                e->phase = Phase::Decode;
                break;
            case Next::NextSegment:
                if (call("release segment", [&] { backend_.segmentEnded(e->slot); })) {
                    e->phase = Phase::Prefill;  // keeps its slot; the next prefill reseeds it
                    e->stepping = false;
                } else {
                    fail(e);
                }
                break;
            case Next::Finished:
                complete(e, true);
                break;
            case Next::Failed:
            case Next::Ready:
            case Next::Hold:  // only pipelined decode holds a step
                fail(e);
                break;
        }
    }

    // Applies a prefill's output: the request decodes next, ends its segment or failed.
    void applyPrefill(const EntryPtr& e, const RowOutput& out) {
        if (traceEnabled()) {
            fprintf(
                stderr,
                "BTRACE prefill req=%p submit=%lld admit=%lld pstart=%lld pend=%lld rows=%d "
                "pending=%d decoding=%d\n",
                static_cast<void*>(e->request.get()), (long long)e->t_submit, (long long)e->t_admit,
                (long long)e->t_prefill_start, (long long)traceNow(), e->prefill_rows,
                e->prefill_pending, e->decoding_at_prefill);
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++stats_.prefills;
        }
        const bool prefill_steps = backend_.prefillSteps();
        const Next next = call(
            "apply prefill", [&] { return Driver::applyPrefill(*e->request, out, prefill_steps); },
            Next::Failed);
        if (next == Next::Decode) {
            e->stepping = prefill_steps;  // it already ran its first step
        }
        handle(e, next);
    }

    // Whether prefill runs this iteration, given the requests waiting for it.
    bool prefillDue(int n_pending, int n_decoding, bool async) const {
        if (n_decoding == 0) {
            return !async || prefilling_ == 0;
        }
        if (async) {
            // One prefill at a time; the requests that wait meanwhile gather into the next.
            if (prefilling_ > 0) {
                return false;
            }
            const bool gathered = n_pending >= std::max(1, config_.prefill_batch_min);
            return gathered || n_decoding < decodeRows();
        }
        if (decode_steps_since_prefill_ >= config_.max_decode_steps_before_prefill) {
            return true;
        }
        // Prefill takes priority over decoding, but at most every max_decode_steps_before_prefill
        // decode steps while other requests are decoding, so it cannot stall them for long; or
        // sooner once prefill_batch_min requests wait, or when a decode row would stay empty.
        const bool gathered = config_.prefill_batch_min > 0 && decode_steps_since_prefill_ >= 1 &&
                              n_pending >= config_.prefill_batch_min;
        const bool ahead = decodeRows() < config_.max_slots;
        return gathered || (ahead && n_decoding < decodeRows());
    }

    Next readiness(const EntryPtr& e) {
        const Next next = call(
            "check request readiness",
            [&] { return e->request->readyToStep() ? Next::Ready : Next::Hold; }, Next::Failed);
        waiting_for_output_ = waiting_for_output_ || next == Next::Hold;
        return next;
    }

    bool runPrefills() {
        std::vector<EntryPtr> pending;
        std::vector<EntryPtr> failures;
        for (const EntryPtr& e : active_) {
            if (e->phase != Phase::Prefill)
                continue;
            const Next next = readiness(e);
            if (next == Next::Ready)
                pending.push_back(e);
            else if (next == Next::Failed)
                failures.push_back(e);
        }
        int n_decoding = 0;
        if (!pending.empty()) {
            for (const EntryPtr& e : active_) {
                if (e->phase != Phase::Decode)
                    continue;
                const Next next = readiness(e);
                if (next == Next::Ready)
                    ++n_decoding;
                else if (next == Next::Failed)
                    failures.push_back(e);
            }
        }
        for (const EntryPtr& e : failures) fail(e);
        if (failed_ || pending.empty())
            return !failures.empty();

        const bool async = backend_.prefillsAsync();
        if (!prefillDue(static_cast<int>(pending.size()), n_decoding, async) ||
            !prefillWindowClosed(static_cast<int>(pending.size()))) {
            return !failures.empty();
        }
        decode_steps_since_prefill_ = 0;
        AddTime add_time{this, &Stats::prefill_ms};
        const ggml_nvtx::range nvtx_range(prefill_range_.c_str());
        const int64_t t_prefill = traceNow();
        for (const EntryPtr& e : pending) {
            e->t_prefill_start = t_prefill;
            e->prefill_pending = static_cast<int>(pending.size());
            e->decoding_at_prefill = n_decoding;
        }
        const int budget = std::min<int>(
            config_.burst_prefills_per_iter > config_.max_prefills_per_iter &&
                    static_cast<int>(pending.size()) >= config_.burst_prefills_per_iter
                ? config_.burst_prefills_per_iter
                : config_.max_prefills_per_iter,
            static_cast<int>(pending.size()));
        const bool batched = backend_.prefillsInBatches();
        std::vector<EntryPtr> batch;
        for (int i = 0; !failed_ && i < budget; ++i) {
            const EntryPtr& e = pending[static_cast<size_t>(i)];
            const Next next = call(
                "begin segment", [&] { return Driver::beginSegment(*e->request, e->row); },
                Next::Failed);
            if (next != Next::Ready) {
                handle(e, next);
            } else if (batched) {
                batch.push_back(e);
            } else {
                RowOutput out;
                if (call("prefill", [&] { return backend_.prefill(e->slot, e->row, out); })) {
                    applyPrefill(e, out);
                } else {
                    fail(e);
                }
            }
        }
        if (failed_ || batch.empty()) {
            return true;
        }
        std::vector<int> slots;
        std::vector<const RowInput*> rows;
        for (const EntryPtr& e : batch) {
            slots.push_back(e->slot);
            rows.push_back(&e->row);
        }
        for (const EntryPtr& e : batch) e->prefill_rows = static_cast<int>(batch.size());
        std::vector<RowOutput> outs;
        std::vector<char> ok;
        const bool started =
            call("prefill batch", [&] { backend_.prefillBatch(slots, rows, outs, ok); });
        for (size_t i = 0; i < batch.size(); ++i) {
            const EntryPtr& e = batch[i];
            if (!started || i >= ok.size() || i >= outs.size() || !ok[i]) {
                fail(e);
            } else if (async) {
                e->phase = Phase::Prefilling;  // collectPrefills completes it
                ++prefilling_;
            } else {
                applyPrefill(e, outs[i]);
            }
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
            AddTime add_time{this, wait ? &Stats::prefill_wait_ms : &Stats::prefill_ms};
            if (!call(
                    "collect prefills", [&] { backend_.collectPrefills(slots, outs, ok, wait); }) ||
                (wait && slots.empty())) {
                // A failed collect retires the outstanding prefill. An empty waiting collect
                // likewise means the backend has no work left for these slots.
                for (size_t i = active_.size(); i > 0; --i) {
                    const EntryPtr e = active_[i - 1];
                    if (e->phase == Phase::Prefilling) {
                        --prefilling_;
                        e->phase = Phase::Prefill;
                        fail(e);
                    }
                }
                return true;
            }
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
            if (i >= ok.size() || i >= outs.size() || !ok[i] || e->cancel || stopping_ || failed_) {
                fail(e);
            } else {
                applyPrefill(e, outs[i]);
            }
        }
        return any;
    }

    bool runDecode() {
        const int depth = backend_.pipelineDepth();
        if (depth > 1) {
            return runPipelinedDecode(depth);
        }
        AddTime add_time{this, &Stats::decode_ms};
        std::vector<EntryPtr> batch;
        // Rows already decoding keep their place; the others take free rows in admission order.
        std::vector<EntryPtr> candidates;
        for (const EntryPtr& e : active_)
            if (e->phase == Phase::Decode && e->stepping)
                candidates.push_back(e);
        for (const EntryPtr& e : active_)
            if (e->phase == Phase::Decode && !e->stepping)
                candidates.push_back(e);
        for (const EntryPtr& e : candidates) {
            if (static_cast<int>(batch.size()) >= decodeRows()) {
                break;  // the rest wait for a row
            }
            const Next ready = readiness(e);
            if (ready == Next::Failed)
                fail(e);
            if (ready != Next::Ready)
                continue;
            const Next next = call(
                "prepare decode", [&] { return Driver::prepare(*e->request, e->row); },
                Next::Failed);
            if (next == Next::Ready) {
                batch.push_back(e);
            } else {
                handle(e, next);
            }
        }
        if (failed_ || batch.empty()) {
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
        const int64_t t_step = traceEnabled() ? traceNow() : 0;
        const bool decoded = call("decode", [&] { return backend_.decode(slots, rows, outs); });
        if (traceEnabled()) {
            int prefilling = 0;
            for (const EntryPtr& e : active_)
                prefilling += e->phase == Phase::Prefill || e->phase == Phase::Prefilling;
            fprintf(
                stderr, "BTRACE step t=%lld dur=%lld rows=%zu candidates=%zu prefill_wait=%d\n",
                (long long)t_step, (long long)(traceNow() - t_step), batch.size(),
                candidates.size(), prefilling);
        }
        if (!decoded || outs.size() != batch.size()) {
            fprintf(
                stderr, "%s batch: decode step failed for %zu requests\n", Traits::name(),
                batch.size());
            for (const EntryPtr& e : batch) fail(e);
            return true;
        }
        ++decode_steps_since_prefill_;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            recordDecode(batch.size());
        }
        for (size_t i = 0; i < batch.size(); ++i) {
            const EntryPtr& e = batch[i];
            e->stepping = true;
            const Next next = call(
                "apply decode", [&] { return Driver::apply(*e->request, outs[i]); }, Next::Failed);
            if (next != Next::Decode) {
                handle(e, next);
            }
        }
        return true;
    }

    // Pipelined decode (IBackend::pipelineDepth() > 1): queue a step for every request that can
    // take one while fewer than pipelineDepth() steps are in flight, and collect the oldest step
    // once the pipeline is full or nothing more could be queued.
    bool runPipelinedDecode(int depth) {
        AddTime add_time{this, &Stats::decode_ms};
        bool did = false;
        bool submitted = false;
        if (static_cast<int>(steps_.size()) < depth) {
            std::vector<EntryPtr> candidates;
            for (const EntryPtr& e : active_)
                if (e->phase == Phase::Decode && !e->stopped && e->stepping)
                    candidates.push_back(e);
            for (const EntryPtr& e : active_)
                if (e->phase == Phase::Decode && !e->stopped && !e->stepping)
                    candidates.push_back(e);
            std::vector<EntryPtr> batch;
            for (const EntryPtr& e : candidates) {
                if (static_cast<int>(batch.size()) >= decodeRows()) {
                    break;
                }
                const Next ready = readiness(e);
                if (ready == Next::Failed)
                    stopAfterSteps(e, Next::Failed);
                if (ready != Next::Ready)
                    continue;
                const Next next = call(
                    "prepare decode", [&] { return Driver::prepare(*e->request, e->row); },
                    Next::Failed);
                if (next == Next::Ready) {
                    batch.push_back(e);
                } else if (next != Next::Hold) {
                    stopAfterSteps(e, next);
                }
            }
            if (!batch.empty()) {
                const ggml_nvtx::range nvtx_range(decode_range_.c_str());
                std::vector<int> slots;
                std::vector<const RowInput*> rows;
                for (const EntryPtr& e : batch) {
                    slots.push_back(e->slot);
                    rows.push_back(&e->row);
                }
                did = true;
                // Reserve the scheduler's record before the backend takes ownership of the step.
                steps_.push_back(batch);
                if (call("submit decode", [&] { return backend_.submitDecode(slots, rows); })) {
                    for (const EntryPtr& e : batch) {
                        ++e->in_flight;
                        e->stepping = true;
                    }
                    submitted = true;
                    ++decode_steps_since_prefill_;
                } else {
                    steps_.pop_back();
                    fprintf(
                        stderr, "%s batch: decode step failed for %zu requests\n", Traits::name(),
                        batch.size());
                    for (const EntryPtr& e : batch) stopAfterSteps(e, Next::Failed);
                }
            }
        }
        if (!steps_.empty() && (!submitted || static_cast<int>(steps_.size()) >= depth)) {
            std::vector<EntryPtr> step = std::move(steps_.front());
            steps_.pop_front();
            std::vector<RowOutput> outs;
            const bool ok = call("collect decode", [&] { return backend_.collectDecode(outs); }) &&
                            outs.size() == step.size();
            if (!ok) {
                fprintf(
                    stderr, "%s batch: decode step failed for %zu requests\n", Traits::name(),
                    step.size());
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                recordDecode(step.size());
            }
            for (size_t i = 0; i < step.size(); ++i) {
                const EntryPtr& e = step[i];
                --e->in_flight;
                if (e->stopped) {
                    continue;  // a step past the segment's end (or a failure): dropped
                }
                const Next next =
                    ok ? call(
                             "apply decode", [&] { return Driver::apply(*e->request, outs[i]); },
                             Next::Failed)
                       : Next::Failed;
                if (next != Next::Decode) {
                    stopAfterSteps(e, next);
                }
            }
            did = true;
        }
        // Requests whose last step in flight was collected act on how their segment ended.
        const std::vector<EntryPtr> active = active_;
        for (const EntryPtr& e : active) {
            if (e->stopped && e->in_flight == 0) {
                e->stopped = false;
                handle(e, e->after_steps);
                did = true;
            }
        }
        return did;
    }

    // mutex_ is held.
    void recordDecode(size_t rows) {
        ++stats_.decode_steps;
        stats_.decode_rows += rows;
        stats_.singleton_steps += rows == 1;
        stats_.max_decode_rows = std::max(stats_.max_decode_rows, static_cast<int>(rows));
    }

    int decodeRows() const {
        return config_.max_decode_rows > 0 ? std::min(config_.max_decode_rows, config_.max_slots)
                                           : config_.max_slots;
    }

    Backend& backend_;
    SchedulerConfig config_;
    SlotPool pool_;

    mutable std::mutex mutex_;  // guards incoming_, cancellable_, stats_, slot_owner_
    std::condition_variable wake_;
    std::condition_variable idle_;
    std::deque<EntryPtr> incoming_;
    std::unordered_map<int64_t, EntryPtr> cancellable_;
    bool cancellation_pending_ = false;
    std::atomic<bool> stopping_{false};
    std::atomic<bool> failed_{false};  // an exception left scheduler or backend state uncertain
    std::thread thread_;
    int64_t next_id_ = 1;
    mutable Stats stats_;
    // Requests that left stats_.queued / stats_.active whose done() has not returned yet. Raised
    // in the same critical section that lowers those counts, so waitIdle never sees a gap.
    int finishing_ = 0;

    // scheduler-thread state
    std::deque<EntryPtr> waiting_;
    std::vector<EntryPtr> active_;  // admitted (prefill or decode), in admission order
    int decode_steps_since_prefill_ = 0;
    int prefilling_ = 0;               // requests in Phase::Prefilling
    std::vector<int64_t> slot_owner_;  // slot -> request id (or 0), read by slotOf
    bool window_open_ = false;         // a batched prefill gathers requests (prefill_wait_ms)
    bool waiting_for_output_ = false;
    bool waiting_for_admission_ = false;
    std::chrono::steady_clock::time_point window_start_{};
    bool batch_forming_ = false;  // static batching: a batch gathers requests
    std::chrono::steady_clock::time_point batch_wait_start_{};
    std::deque<std::vector<EntryPtr>>
        steps_;                        // pipelined decode: the steps in flight, oldest first
    std::vector<int> finished_slots_;  // hold_slot_until_finished: back to the pool (mutex_)
    std::string prefill_range_;
    std::string decode_range_;
    // Declared last: destroyed first, so no completion outlives the members it touches.
    FinisherPool finishers_;
};

}  // namespace nemo_speech::batching
