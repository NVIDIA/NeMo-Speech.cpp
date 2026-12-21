// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The shared in-flight batching Scheduler with a fake backend and scripted requests (no model):
// admission order, the slot bound, eviction and slot reuse, the prefill budget, multi-segment
// re-prefill on the same slot, batched, encode-only and asynchronous prefill, cancellation,
// queue-depth rejection and failure handling.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "batching/scheduler.h"

namespace batching = nemo_speech::batching;
using Status = batching::StepStatus;

namespace {

int failures = 0;

void
expect(bool cond, const std::string& what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

struct FakeRowInput {
    int frame_index = 0;
};
struct FakeRowOutput {
    std::vector<int32_t> codes;
};
struct FakeTraits {
    using RowInput = FakeRowInput;
    using RowOutput = FakeRowOutput;
    static const char* name() { return "fake"; }
};
using Scheduler = batching::Scheduler<FakeTraits>;

struct Log {
    std::mutex mutex;
    std::vector<std::string> events;
    void add(const std::string& e) {
        std::lock_guard<std::mutex> lock(mutex);
        events.push_back(e);
    }
};

class FakeBackend final : public batching::IBackend<FakeTraits> {
   public:
    explicit FakeBackend(int max_slots) : max_slots_(max_slots) {}
    bool prefill(int slot, const FakeRowInput& row, FakeRowOutput& out) override {
        ++prefills;
        prefill_slots.push_back(slot);
        if (fail_prefill_slot == slot)
            return false;
        out.codes.assign(1, row.frame_index);
        return true;
    }
    bool decode(
        const std::vector<int>& slots, const std::vector<const FakeRowInput*>& rows,
        std::vector<FakeRowOutput>& out) override {
        ++decodes;
        max_rows = std::max(max_rows, static_cast<int>(slots.size()));
        std::set<int> distinct(slots.begin(), slots.end());
        if (distinct.size() != slots.size())
            duplicate_slots = true;
        for (int s : slots)
            if (s < 0 || s >= max_slots_)
                bad_slot = true;
        decode_sizes.push_back(static_cast<int>(slots.size()));
        decode_slots.push_back(slots);
        lifecycle.emplace_back('D', slots);
        if (fail_next_decode) {
            fail_next_decode = false;
            return false;
        }
        if (std::exchange(throw_decode, false))
            throw std::runtime_error("decode exception");
        out.resize(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) out[i].codes.assign(1, rows[i]->frame_index);
        return true;
    }
    void release(int slot) override {
        if (std::exchange(throw_release, false))
            throw std::runtime_error("slot release exception");
        released.push_back(slot);
        lifecycle.emplace_back('R', std::vector<int>{slot});
    }
    bool prefillSteps() const override { return prefill_steps; }
    void segmentEnded(int slot) override {
        segments_ended.push_back(slot);
        lifecycle.emplace_back('S', std::vector<int>{slot});
    }
    void afterIteration() override { ++iterations; }
    // Asynchronous prefill: prefillBatch only records the slots; collectPrefills completes them
    // (unless held, which a waiting collect overrides). batchesPrefill() stays false: the runners
    // batch an asynchronous backend's prefills regardless.
    bool prefillsAsync() const override { return async; }
    void prefillBatch(
        const std::vector<int>& slots, const std::vector<const FakeRowInput*>& rows,
        std::vector<FakeRowOutput>& out, std::vector<char>& ok) override {
        if (!async) {
            batching::IBackend<FakeTraits>::prefillBatch(slots, rows, out, ok);
            return;
        }
        ++prefill_batches;
        prefills += static_cast<int>(slots.size());
        in_flight.insert(in_flight.end(), slots.begin(), slots.end());
        out.assign(rows.size(), FakeRowOutput{});
        ok.assign(rows.size(), 1);
    }
    void collectPrefills(
        std::vector<int>& slots, std::vector<FakeRowOutput>& out, std::vector<char>& ok,
        bool wait) override {
        slots.clear();
        if (hold && !wait) {
            out.clear();
            ok.clear();
            return;
        }
        slots.swap(in_flight);
        if (std::exchange(throw_collect, false))
            throw std::runtime_error("prefill collect exception");
        out.assign(slots.size(), FakeRowOutput{});
        ok.assign(slots.size(), 1);
        if (wait)
            ++waits;
    }

    bool prefill_steps = true;
    bool async = false, hold = false;
    int prefill_batches = 0, waits = 0, iterations = 0;
    std::vector<int> in_flight;
    int max_slots_;
    int prefills = 0, decodes = 0, max_rows = 0;
    bool duplicate_slots = false, bad_slot = false, fail_next_decode = false;
    bool throw_decode = false, throw_collect = false, throw_release = false;
    int fail_prefill_slot = -2;
    std::vector<int> prefill_slots, released, decode_sizes, segments_ended;
    std::vector<std::vector<int>> decode_slots;
    std::vector<std::pair<char, std::vector<int>>> lifecycle;
};

// A request with scripted segments of `frames[i]` steps each (the last step of a segment ends
// it, like an EOS).
class FakeRequest final : public batching::IRequest<FakeTraits> {
   public:
    FakeRequest(std::string name, std::vector<int> frames, Log& log)
        : name_(std::move(name)), frames_(std::move(frames)), log_(log) {}
    bool start(int) override {
        log_.add("start " + name_);
        started = true;
        return !fail_start;
    }
    bool beginSegment() override {
        step_ = 0;
        ++chunks_begun;
        return true;
    }
    Status prepareStep(FakeRowInput& row) override {
        row.frame_index = frame_++;
        return Status::Continue;
    }
    Status applyStep(const FakeRowOutput& out) override {
        if (out.codes.size() != 1)
            return Status::Failed;
        ++frames_done;
        ++step_;
        return step_ >= frames_[static_cast<size_t>(chunk_)] ? Status::EndSegment
                                                             : Status::Continue;
    }
    bool endSegment(bool& more) override {
        if (throw_end)
            throw std::out_of_range("end segment exception");
        ++chunk_;
        more = chunk_ < static_cast<int>(frames_.size());
        return true;
    }
    bool finish() override {
        if (completion_gate.valid())
            completion_gate.wait();
        log_.add("finish " + name_);
        if (throw_finish)
            throw std::runtime_error("finish exception");
        finished = true;
        return true;
    }
    void abort() override {
        if (completion_gate.valid())
            completion_gate.wait();
        log_.add("abort " + name_);
        aborted = true;
        if (throw_abort)
            throw 1;
    }
    void afterIteration() override { ++after_iterations; }

    std::string name_;
    std::vector<int> frames_;
    Log& log_;
    int chunk_ = 0, step_ = 0, frame_ = 0;
    std::atomic<int> frames_done{0};
    int chunks_begun = 0, after_iterations = 0;
    bool started = false, fail_start = false;
    bool throw_end = false, throw_finish = false, throw_abort = false;
    std::shared_future<void> completion_gate;
    std::atomic<bool> finished{false}, aborted{false};
};

// Pipelined decode: steps queue up to `depth` deep; a request steps ahead of its outputs (like
// Phonon's noise draws) up to its budget, then holds.
class PipeBackend final : public batching::IBackend<FakeTraits> {
   public:
    explicit PipeBackend(int depth) : depth_(depth) {}
    bool prefill(int, const FakeRowInput&, FakeRowOutput&) override { return true; }
    bool prefillSteps() const override { return false; }
    int pipelineDepth() const override { return depth_; }
    bool submitDecode(
        const std::vector<int>& slots, const std::vector<const FakeRowInput*>& rows) override {
        std::vector<FakeRowOutput> outs(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) outs[i].codes.assign(1, rows[i]->frame_index);
        queued.push_back(std::move(outs));
        max_queued = std::max(max_queued, static_cast<int>(queued.size()));
        for (int s : slots) used_slots.push_back(s);
        return true;
    }
    bool collectDecode(std::vector<FakeRowOutput>& out) override {
        if (queued.empty())
            return false;
        out = std::move(queued.front());
        queued.pop_front();
        if (std::exchange(throw_collect, false))
            throw std::runtime_error("decode collect exception");
        return true;
    }
    bool decode(
        const std::vector<int>&, const std::vector<const FakeRowInput*>&,
        std::vector<FakeRowOutput>&) override {
        return false;  // never called with pipelineDepth() > 1
    }
    void release(int slot) override { released.push_back(slot); }
    std::deque<std::vector<FakeRowOutput>> queued;
    bool throw_collect = false;
    int max_queued = 0;
    std::vector<int> used_slots, released;

   private:
    int depth_;
};

// Steps ahead until `budget` steps are queued; its segment ends at output `stop_at` (an EOS):
// the outputs of its later steps must be dropped.
class PipeRequest final : public batching::IRequest<FakeTraits> {
   public:
    PipeRequest(int budget, int stop_at, int segments = 1)
        : budget_(budget), stop_at_(stop_at), segments_(segments) {}
    bool start(int slot) override {
        slot_ = slot;
        return true;
    }
    bool beginSegment() override {
        submitted_ = applied_ = 0;
        prefilled_ = false;
        return true;
    }
    Status prepareStep(FakeRowInput& row) override {
        if (!prefilled_) {
            prefilled_ = true;
            return Status::Continue;
        }
        if (submitted_ >= budget_)
            return applied_ < submitted_ ? Status::Hold : Status::EndSegment;
        row.frame_index = submitted_++;
        return Status::Continue;
    }
    Status applyStep(const FakeRowOutput& out) override {
        if (out.codes.size() != 1 || out.codes[0] != applied_)
            order_ok = false;  // outputs in submission order
        ++applied_;
        ++total_applied;
        return applied_ >= stop_at_ ? Status::EndSegment : Status::Continue;
    }
    bool endSegment(bool& more) override {
        more = ++segment_ < segments_;
        return true;
    }
    bool finish() override { return true; }
    void abort() override {}
    int slot_ = -1, total_applied = 0;
    bool order_ok = true;

   private:
    int budget_, stop_at_, segments_, segment_ = 0;
    int submitted_ = 0, applied_ = 0;
    bool prefilled_ = false;
};

struct Result {
    std::atomic<int> calls{0};
    std::atomic<bool> ok{false};
};

Scheduler::Done
done_into(Result& r) {
    return [&r](bool ok) {
        r.ok = ok;
        ++r.calls;
    };
}

void
check_admission_with_draining_requests() {
    Log log;
    FakeBackend backend(1);
    batching::SchedulerConfig config;
    config.max_slots = 1;
    config.max_live_requests = 2;
    std::promise<void> release_first, release_second, next_done;
    auto next_completion = next_done.get_future();
    Result first_result, second_result, next_result, cancelled_result;
    auto first = std::make_shared<FakeRequest>("first", std::vector<int>{1}, log);
    auto second = std::make_shared<FakeRequest>("second", std::vector<int>{8}, log);
    auto next = std::make_shared<FakeRequest>("next", std::vector<int>{1}, log);
    auto cancelled = std::make_shared<FakeRequest>("cancelled", std::vector<int>{1}, log);
    first->completion_gate = release_first.get_future().share();
    second->completion_gate = release_second.get_future().share();

    Scheduler sched(backend, config);
    sched.submit(first, done_into(first_result));
    const auto second_id = sched.submit(second, done_into(second_result));
    sched.submit(next, [&, done = done_into(next_result)](bool ok) {
        done(ok);
        next_done.set_value();
    });
    const auto cancelled_id = sched.submit(cancelled, done_into(cancelled_result));

    sched.runOnce();
    sched.runOnce();
    expect(sched.slotOf(second_id) == 0, "the second request reuses the first request's slot");
    expect(sched.cancel(second_id), "an active request can be cancelled while another drains");
    sched.runOnce();
    expect(
        first->started && second->started && backend.released.size() == 2,
        "draining and aborting requests release their decoder slot");
    expect(
        !next->started && sched.stats().queued == 2,
        "a free decoder slot cannot admit another request at the live request limit");
    expect(sched.cancel(cancelled_id), "queued request can be cancelled at the live request limit");
    sched.runOnce();
    expect(
        !cancelled->started && cancelled_result.calls == 1 && !cancelled_result.ok,
        "cancellation retires queued work without reserving live capacity");

    sched.start();
    release_first.set_value();
    expect(
        next_completion.wait_for(std::chrono::seconds(5)) == std::future_status::ready &&
            next_result.ok && second_result.calls == 0,
        "one completion resumes admission while the other request is still aborting");
    release_second.set_value();
    sched.waitIdle();
    expect(
        first_result.calls == 1 && first_result.ok && second_result.calls == 1 &&
            !second_result.ok && next_result.calls == 1,
        "all admitted requests complete exactly once");
}

void
check_threaded_exceptions() {
    Log log;
    FakeBackend backend(2);
    batching::SchedulerConfig cfg;
    cfg.max_slots = 2;
    cfg.hold_slot_until_finished = true;
    Scheduler sched(backend, cfg);
    auto ending = std::make_shared<FakeRequest>("end", std::vector<int>{2}, log);
    ending->throw_end = true;
    ending->throw_abort = true;
    auto finishing = std::make_shared<FakeRequest>("finish", std::vector<int>{1}, log);
    finishing->throw_finish = true;
    auto callback = std::make_shared<FakeRequest>("callback", std::vector<int>{2}, log);
    auto healthy = std::make_shared<FakeRequest>("healthy", std::vector<int>{2}, log);
    Result ended, finished, called, good;
    sched.submit(ending, done_into(ended));
    sched.submit(finishing, done_into(finished));
    sched.submit(callback, [done = done_into(called)](bool ok) {
        done(ok);
        throw std::runtime_error("done callback exception");
    });
    sched.submit(healthy, done_into(good));
    sched.start();
    sched.waitIdle();
    const auto stats = sched.stats();
    expect(ended.calls == 1 && !ended.ok && ending->aborted, "a thrown segment end fails once");
    expect(
        finished.calls == 1 && !finished.ok && finishing->aborted,
        "a thrown finish aborts and reports failure once");
    expect(called.calls == 1 && called.ok, "a throwing done callback is called once");
    expect(good.calls == 1 && good.ok, "a request succeeds after the failed slots are recycled");
    expect(
        stats.failed == 2 && stats.completed == 2 && stats.queued == 0 && stats.active == 0,
        "threaded exceptions leave the scheduler idle");
    sched.stop();
}

void
check_backend_exceptions() {
    for (bool async : {false, true}) {
        Log log;
        FakeBackend backend(1);
        backend.async = async;
        backend.prefill_steps = !async;
        backend.throw_collect = async;
        backend.throw_decode = !async;
        batching::SchedulerConfig cfg;
        cfg.max_slots = 1;
        Scheduler sched(backend, cfg);
        auto bad = std::make_shared<FakeRequest>("bad", std::vector<int>{2}, log);
        auto good = std::make_shared<FakeRequest>("good", std::vector<int>{2}, log);
        Result failure, success;
        sched.submit(bad, done_into(failure));
        sched.submit(good, done_into(success));
        sched.waitIdle();
        expect(failure.calls == 1 && !failure.ok, "backend exception fails the affected request");
        expect(success.calls == 1 && success.ok, "backend exception leaves the slot reusable");
    }
}

void
check_pipelined_exception() {
    PipeBackend backend(3);
    backend.throw_collect = true;
    batching::SchedulerConfig cfg;
    cfg.max_slots = 1;
    Scheduler sched(backend, cfg);
    auto first = std::make_shared<PipeRequest>(4, 4);
    auto second = std::make_shared<PipeRequest>(4, 4);
    Result failed, ok;
    sched.submit(first, done_into(failed));
    sched.submit(second, done_into(ok));
    sched.waitIdle();
    expect(failed.calls == 1 && !failed.ok, "a thrown decode collect fails its step's requests");
    expect(ok.calls == 1 && ok.ok && second->order_ok, "later steps use the correct outputs");
    expect(backend.queued.empty() && backend.released.size() == 2, "all pipelined slots retire");
}

void
check_failed_release() {
    Log log;
    FakeBackend backend(1);
    backend.throw_release = true;
    batching::SchedulerConfig cfg;
    cfg.max_slots = 1;
    Scheduler sched(backend, cfg);
    auto active = std::make_shared<FakeRequest>("active", std::vector<int>{1}, log);
    auto queued = std::make_shared<FakeRequest>("queued", std::vector<int>{1}, log);
    Result first, second;
    sched.submit(active, done_into(first));
    sched.submit(queued, done_into(second));
    sched.start();
    sched.waitIdle();
    expect(
        first.calls == 1 && !first.ok && active->aborted, "failed slot release aborts its request");
    expect(
        second.calls == 1 && !second.ok && !queued->started,
        "failed slot release drains the queue");
    auto rejection = batching::SubmitRejection::InvalidRequest;
    expect(
        sched.submit(queued, done_into(second), &rejection) < 0 &&
            rejection == batching::SubmitRejection::Stopped,
        "a scheduler whose backend could not release a slot rejects new work");
    sched.stop();
}

}  // namespace

int
main() {
    {
        Log log;
        FakeBackend backend(1);
        batching::SchedulerConfig config;
        config.max_slots = 1;
        Result result;
        Scheduler scheduler(backend, config);
        const auto id = scheduler.submit(
            std::make_shared<FakeRequest>("complete", std::vector<int>{1}, log), done_into(result));
        scheduler.waitIdle();
        expect(result.calls == 1 && result.ok, "request completed successfully");
        expect(!scheduler.cancel(id), "completed request cannot be cancelled");
    }

    // 1. Admission order, slot bound, eviction and reuse.
    {
        Log log;
        FakeBackend backend(2);
        batching::SchedulerConfig cfg;
        cfg.max_slots = 2;
        cfg.max_decode_steps_before_prefill = 0;
        Scheduler sched(backend, cfg);
        std::vector<std::shared_ptr<FakeRequest>> reqs;
        std::vector<std::unique_ptr<Result>> results;
        const int lengths[5] = {3, 8, 2, 5, 4};
        for (int i = 0; i < 5; ++i) {
            reqs.push_back(
                std::make_shared<FakeRequest>(
                    "r" + std::to_string(i), std::vector<int>{lengths[i]}, log));
            results.push_back(std::make_unique<Result>());
            expect(sched.submit(reqs.back(), done_into(*results.back())) > 0, "submit");
        }
        sched.runOnce();
        expect(sched.stats().active == 2, "two requests admitted into two slots");
        expect(!reqs[2]->started, "third request waits for a slot");
        sched.waitIdle();
        std::vector<std::string> starts;
        for (const auto& e : log.events)
            if (e.rfind("start ", 0) == 0)
                starts.push_back(e.substr(6));
        expect(
            starts == std::vector<std::string>({"r0", "r1", "r2", "r3", "r4"}),
            "FCFS admission order");
        for (int i = 0; i < 5; ++i) {
            expect(
                results[i]->calls == 1 && results[i]->ok,
                "request " + std::to_string(i) + " completed once");
            expect(
                reqs[i]->frames_done == lengths[i],
                "request " + std::to_string(i) + " frame count");
        }
        expect(
            backend.max_rows <= 2 && !backend.duplicate_slots && !backend.bad_slot, "slot bound");
        expect(backend.released.size() == 5, "every slot released once per request");
        const batching::Stats st = sched.stats();
        expect(
            st.completed == 5 && st.active == 0 && st.queued == 0 && st.max_active == 2,
            "stats after drain");
        // r0 (3 frames) ends first: r2 must take its slot while r1 is still decoding
        expect(
            backend.prefill_slots.size() == 5 &&
                backend.prefill_slots[2] == backend.prefill_slots[0],
            "a freed slot is reused by the next request");
    }

    // 2. Prefill budget: at most max_prefills_per_iter prefills per iteration, and decoding never
    //    runs more than max_decode_steps_before_prefill steps while a prefill waits.
    {
        Log log;
        FakeBackend backend(8);
        batching::SchedulerConfig cfg;
        cfg.max_slots = 8;
        cfg.max_prefills_per_iter = 1;
        cfg.max_decode_steps_before_prefill = 3;
        Scheduler sched(backend, cfg);
        std::vector<std::shared_ptr<FakeRequest>> reqs;
        std::vector<std::unique_ptr<Result>> results;
        for (int i = 0; i < 4; ++i) {
            reqs.push_back(
                std::make_shared<FakeRequest>("p" + std::to_string(i), std::vector<int>{20}, log));
            results.push_back(std::make_unique<Result>());
            sched.submit(reqs.back(), done_into(*results.back()));
        }
        int decodes_before = 0;
        std::vector<int> decodes_between_prefills;
        int last_prefills = 0;
        for (int iter = 0; iter < 40 && backend.prefills < 4; ++iter) {
            const int p0 = backend.prefills;
            sched.runOnce();
            expect(backend.prefills - p0 <= 1, "one prefill per iteration");
            if (backend.prefills != last_prefills) {
                decodes_between_prefills.push_back(backend.decodes - decodes_before);
                decodes_before = backend.decodes;
                last_prefills = backend.prefills;
            }
        }
        expect(backend.prefills == 4, "all prefills ran");
        for (size_t i = 1; i < decodes_between_prefills.size(); ++i)
            expect(
                decodes_between_prefills[i] <= 3 + 1, "prefill waited at most the decode budget");
        sched.waitIdle();
        for (auto& r : results) expect(r->ok, "budgeted requests completed");
    }

    // 2b. prefill_batch_min: while others decode, one waiting prefill holds off (up to the decode
    //     budget) until enough requests wait, then they prefill together.
    {
        Log log;
        FakeBackend backend(4);
        batching::SchedulerConfig cfg;
        cfg.max_slots = 4;
        cfg.max_prefills_per_iter = 4;
        cfg.max_decode_steps_before_prefill = 100;
        cfg.prefill_batch_min = 2;
        Scheduler sched(backend, cfg);
        std::vector<std::shared_ptr<FakeRequest>> reqs;
        std::vector<std::unique_ptr<Result>> results;
        auto add = [&](int frames) {
            reqs.push_back(
                std::make_shared<FakeRequest>(
                    "g" + std::to_string(reqs.size()), std::vector<int>{frames}, log));
            results.push_back(std::make_unique<Result>());
            sched.submit(reqs.back(), done_into(*results.back()));
        };
        add(60);
        sched.runOnce();
        expect(backend.prefills == 1, "an idle scheduler prefills at once");
        add(10);
        for (int i = 0; i < 5; ++i) sched.runOnce();
        expect(backend.prefills == 1, "a lone prefill waits while others decode");
        add(10);
        sched.runOnce();
        expect(backend.prefills == 3, "two waiting requests prefill together");
        sched.waitIdle();
        for (auto& r : results) expect(r->ok, "gathered requests completed");
    }

    // 3. Multi-segment: a request with three segments re-prefills on its own slot.
    {
        Log log;
        FakeBackend backend(2);
        batching::SchedulerConfig cfg;
        cfg.max_slots = 2;
        Scheduler sched(backend, cfg);
        auto longform = std::make_shared<FakeRequest>("long", std::vector<int>{4, 6, 3}, log);
        auto other = std::make_shared<FakeRequest>("other", std::vector<int>{10}, log);
        Result r1, r2;
        sched.submit(longform, done_into(r1));
        sched.submit(other, done_into(r2));
        sched.waitIdle();
        expect(r1.ok && r2.ok, "longform and its neighbour completed");
        expect(
            longform->chunks_begun == 3 && longform->frames_done == 13, "three chunks, 13 frames");
        std::vector<int> long_slots;
        for (size_t i = 0; i < backend.prefill_slots.size(); ++i)
            long_slots.push_back(backend.prefill_slots[i]);
        expect(backend.prefills == 4, "three chunk prefills plus the neighbour's");
        int first = backend.prefill_slots[0];
        int same = 0;
        for (int s : backend.prefill_slots) same += s == first ? 1 : 0;
        expect(same == 3, "every chunk of the longform request prefilled into the same slot");
        expect(backend.released.size() == 2, "slots released once per request, not per chunk");
    }

    // 4. Cancellation (queued and active), queue depth and failures.
    {
        Log log;
        FakeBackend backend(1);
        batching::SchedulerConfig cfg;
        cfg.max_slots = 1;
        cfg.max_queue_depth = 3;
        Scheduler sched(backend, cfg);
        auto a = std::make_shared<FakeRequest>("a", std::vector<int>{50}, log);
        auto b = std::make_shared<FakeRequest>("b", std::vector<int>{5}, log);
        auto c = std::make_shared<FakeRequest>("c", std::vector<int>{5}, log);
        auto d = std::make_shared<FakeRequest>("d", std::vector<int>{5}, log);
        Result ra, rb, rc, rd;
        const int64_t ia = sched.submit(a, done_into(ra));
        const int64_t ib = sched.submit(b, done_into(rb));
        sched.submit(c, done_into(rc));
        batching::SubmitRejection rejection = batching::SubmitRejection::InvalidRequest;
        expect(
            sched.submit(d, done_into(rd), &rejection) == -1 &&
                rejection == batching::SubmitRejection::QueueFull,
            "queue depth rejects the fourth request");
        expect(sched.stats().rejected == 1, "rejection counted");
        sched.runOnce();
        sched.runOnce();
        expect(sched.slotOf(ia) == 0, "a is active");
        expect(sched.cancel(ib), "cancel queued b");
        expect(sched.cancel(ia), "cancel active a");
        sched.waitIdle();
        expect(ra.calls == 1 && !ra.ok && a->aborted && !a->finished, "active cancel aborts");
        expect(rb.calls == 1 && !rb.ok && !b->started, "queued cancel never starts");
        expect(rc.calls == 1 && rc.ok, "c ran after the cancellations");
        expect(sched.stats().cancelled == 2, "two cancellations counted");
        expect(!sched.cancel(999), "unknown id");
        sched.stop();
        expect(
            sched.submit(d, done_into(rd), &rejection) == -1 &&
                rejection == batching::SubmitRejection::Stopped && rd.calls == 0,
            "stopped scheduler rejects without invoking the callback");
    }
    {
        Log log;
        FakeBackend backend(2);
        batching::SchedulerConfig cfg;
        cfg.max_slots = 2;
        Scheduler sched(backend, cfg);
        auto bad_start = std::make_shared<FakeRequest>("bad", std::vector<int>{3}, log);
        bad_start->fail_start = true;
        auto x = std::make_shared<FakeRequest>("x", std::vector<int>{6}, log);
        auto y = std::make_shared<FakeRequest>("y", std::vector<int>{6}, log);
        Result r0, rx, ry;
        sched.submit(bad_start, done_into(r0));
        sched.runOnce();
        expect(r0.calls == 0 || !r0.ok, "failed start reports failure");
        sched.submit(x, done_into(rx));
        sched.submit(y, done_into(ry));
        sched.runOnce();  // prefills x, y
        backend.fail_next_decode = true;
        sched.runOnce();  // the batched step fails: both rows fail
        sched.waitIdle();
        expect(
            r0.calls == 1 && rx.calls == 1 && ry.calls == 1 && !r0.ok && !rx.ok && !ry.ok,
            "each accepted failed request reports failure exactly once");
        expect(x->aborted && y->aborted, "failed requests are aborted");
        expect(sched.stats().active == 0, "no request left active");
    }
    // 5. Batched prefill: the iteration's prefills reach the backend as one prefillBatch call
    //    (within the budget); a row whose prefill fails fails alone.
    {
        class BatchPrefillBackend final : public batching::IBackend<FakeTraits> {
           public:
            bool batchesPrefill() const override { return true; }
            bool prefill(int, const FakeRowInput&, FakeRowOutput&) override {
                single = true;
                return false;
            }
            void prefillBatch(
                const std::vector<int>& slots, const std::vector<const FakeRowInput*>& rows,
                std::vector<FakeRowOutput>& out, std::vector<char>& ok) override {
                batch_sizes.push_back(static_cast<int>(slots.size()));
                out.assign(rows.size(), FakeRowOutput{});
                ok.assign(rows.size(), 1);
                for (size_t i = 0; i < rows.size(); ++i) {
                    out[i].codes.assign(1, rows[i]->frame_index);
                    if (slots[i] == fail_slot)
                        ok[i] = 0;
                }
            }
            bool decode(
                const std::vector<int>&, const std::vector<const FakeRowInput*>& rows,
                std::vector<FakeRowOutput>& out) override {
                out.resize(rows.size());
                for (size_t i = 0; i < rows.size(); ++i)
                    out[i].codes.assign(1, rows[i]->frame_index);
                return true;
            }
            void release(int) override {}
            bool single = false;
            int fail_slot = 1;
            std::vector<int> batch_sizes;
        };
        Log log;
        BatchPrefillBackend backend;
        batching::SchedulerConfig cfg;
        cfg.max_slots = 4;
        cfg.max_prefills_per_iter = 3;
        Scheduler sched(backend, cfg);
        std::vector<std::shared_ptr<FakeRequest>> reqs;
        std::vector<std::unique_ptr<Result>> results;
        for (int i = 0; i < 4; ++i) {
            reqs.push_back(
                std::make_shared<FakeRequest>("b" + std::to_string(i), std::vector<int>{4}, log));
            results.push_back(std::make_unique<Result>());
            sched.submit(reqs.back(), done_into(*results.back()));
        }
        sched.runOnce();
        expect(!backend.single, "prefill goes through prefillBatch");
        expect(
            backend.batch_sizes.size() == 1 && backend.batch_sizes[0] == 3,
            "three prefills in one batch");
        sched.waitIdle();
        expect(
            results[0]->ok && !results[1]->ok && results[2]->ok && results[3]->ok,
            "only the row whose prefill failed fails");
        expect(reqs[1]->aborted, "the failed row is aborted");
    }
    // 5b. Encode-only prefill (prefillSteps() false): the prefill output is ignored and every
    //     step of a segment, the first included, runs in a decode step with the other rows.
    {
        Log log;
        FakeBackend backend(2);
        backend.prefill_steps = false;
        batching::SchedulerConfig cfg;
        cfg.max_slots = 2;
        Scheduler sched(backend, cfg);
        auto a = std::make_shared<FakeRequest>("a", std::vector<int>{5, 2}, log);
        auto b = std::make_shared<FakeRequest>("b", std::vector<int>{3}, log);
        Result ra, rb;
        sched.submit(a, done_into(ra));
        sched.submit(b, done_into(rb));
        sched.runOnce();
        expect(
            backend.prefills == 2 && backend.decode_sizes == std::vector<int>({2}),
            "prefilled rows take their first step in the same iteration's decode");
        sched.waitIdle();
        expect(ra.ok && rb.ok, "encode-only prefill requests completed");
        expect(a->frames_done == 7 && b->frames_done == 3, "no step lost or doubled");
        int rows = 0;
        for (int n : backend.decode_sizes) rows += n;
        expect(rows == 10 && backend.prefills == 3, "every step decoded, one prefill per segment");
    }

    // 5c. Prefill ahead (max_decode_rows < max_slots): decode steps never exceed the row cap, a
    //     row that decodes keeps its place until its segment ends, waiting prefilled requests
    //     fill freed rows, and a multi-segment request reports each segment end.
    {
        Log log;
        FakeBackend backend(4);
        backend.prefill_steps = false;
        batching::SchedulerConfig cfg;
        cfg.max_slots = 4;
        cfg.max_decode_rows = 2;
        cfg.max_prefills_per_iter = 4;
        Scheduler sched(backend, cfg);
        std::vector<std::shared_ptr<FakeRequest>> reqs;
        std::vector<std::unique_ptr<Result>> results;
        const std::vector<std::vector<int>> frames = {{4}, {6, 3}, {2}, {5}, {3}, {1}};
        for (size_t i = 0; i < frames.size(); ++i) {
            reqs.push_back(std::make_shared<FakeRequest>("a" + std::to_string(i), frames[i], log));
            results.push_back(std::make_unique<Result>());
            sched.submit(reqs.back(), done_into(*results.back()));
        }
        sched.runOnce();
        expect(backend.prefills == 4, "every slot prefilled ahead in the first iteration");
        sched.waitIdle();
        for (auto& r : results) expect(r->ok, "prefilled-ahead requests completed");
        int rows = 0;
        for (int n : backend.decode_sizes) {
            expect(n <= 2, "decode steps within the row cap");
            rows += n;
        }
        expect(rows == 24, "every frame decoded once");
        expect(!backend.duplicate_slots && !backend.bad_slot, "distinct valid slots per step");
        expect(
            backend.segments_ended.size() == 1,
            "one segment end reported (the two-segment request)");
        // Releases and segment ends only excuse a missing row after they happen.
        std::set<int> decoding;
        bool kept = true;
        for (const auto& [event, slots] : backend.lifecycle) {
            if (event == 'D') {
                const std::set<int> current(slots.begin(), slots.end());
                kept =
                    kept &&
                    std::includes(current.begin(), current.end(), decoding.begin(), decoding.end());
                decoding = current;
            } else {
                decoding.erase(slots.front());
            }
        }
        expect(kept, "decoding rows keep their place");
    }

    // 5d. Asynchronous prefill: one prefill runs at a time while the other rows keep decoding; a
    //     request cancelled during its prefill leaves once the prefill completes (its slot is not
    //     reused before); stop() collects a running prefill before aborting.
    {
        Log log;
        FakeBackend backend(4);
        backend.async = true;
        backend.prefill_steps = false;
        batching::SchedulerConfig cfg;
        cfg.max_slots = 4;
        cfg.max_decode_rows = 2;
        cfg.max_prefills_per_iter = 4;
        cfg.prefill_batch_min = 2;
        Scheduler sched(backend, cfg);
        auto a0 = std::make_shared<FakeRequest>("a0", std::vector<int>{6}, log);
        auto a1 = std::make_shared<FakeRequest>("a1", std::vector<int>{6}, log);
        Result r0, r1, r2, r3;
        sched.submit(a0, done_into(r0));
        sched.submit(a1, done_into(r1));
        sched.runOnce();
        expect(
            backend.prefill_batches == 1 && backend.in_flight.size() == 2 && backend.decodes == 0,
            "async: the first prefill starts, nothing decodes yet");
        sched.runOnce();
        expect(
            backend.in_flight.empty() && backend.decode_sizes == std::vector<int>({2}),
            "async: collected rows decode");
        backend.hold = true;
        auto a2 = std::make_shared<FakeRequest>("a2", std::vector<int>{3}, log);
        auto a3 = std::make_shared<FakeRequest>("a3", std::vector<int>{3}, log);
        const int64_t id2 = sched.submit(a2, done_into(r2));
        sched.submit(a3, done_into(r3));
        sched.runOnce();
        expect(
            backend.prefill_batches == 2 && backend.in_flight.size() == 2 && backend.decodes == 2,
            "async: decoding goes on while the prefill runs");
        const int slot2 = sched.slotOf(id2);
        sched.cancel(id2);
        sched.runOnce();
        sched.runOnce();
        expect(
            backend.prefill_batches == 2 && backend.decodes == 4, "async: one prefill at a time");
        expect(
            std::count(backend.released.begin(), backend.released.end(), slot2) == 0,
            "async: a cancelled request keeps its slot while its prefill runs");
        backend.hold = false;
        sched.waitIdle();
        expect(
            r0.ok && r1.ok && r3.ok && r2.calls == 1 && !r2.ok, "async: completed, cancelled once");
        expect(
            std::count(backend.released.begin(), backend.released.end(), slot2) == 1,
            "async: the cancelled request's slot released after its prefill");
        expect(
            a0->frames_done == 6 && a3->frames_done == 3 && a2->frames_done == 0, "async: steps");
        for (int n : backend.decode_sizes) expect(n <= 2, "async: decode steps within the row cap");

        auto a4 = std::make_shared<FakeRequest>("a4", std::vector<int>{2}, log);
        Result r4;
        backend.hold = true;
        sched.submit(a4, done_into(r4));
        sched.runOnce();
        expect(backend.in_flight.size() == 1, "async: a prefill runs at stop()");
        sched.stop();
        expect(
            backend.in_flight.empty() && r4.calls == 1 && !r4.ok,
            "async: stop() collects, then aborts");
    }

    // 7. Batched prefill gather window: a prefill waits for more requests (decode steps go on)
    //    until max_prefills_per_iter wait, the window ends, or no more can join; static batching
    //    admits a batch only when nothing is active; afterIteration hooks run per productive
    //    iteration.
    {
        Log log;
        FakeBackend backend(4);
        batching::SchedulerConfig cfg;
        cfg.max_slots = 4;
        cfg.max_prefills_per_iter = 3;
        cfg.max_decode_steps_before_prefill = 0;
        cfg.prefill_wait_ms = 60000;  // only the batch size or a full house closes it
        Scheduler sched(backend, cfg);
        auto a = std::make_shared<FakeRequest>("w0", std::vector<int>{4}, log);
        auto b = std::make_shared<FakeRequest>("w1", std::vector<int>{4}, log);
        Result ra, rb;
        sched.submit(a, done_into(ra));
        sched.runOnce();
        expect(backend.prefills == 0, "window: one waiting request does not prefill yet");
        sched.submit(b, done_into(rb));
        sched.runOnce();
        expect(backend.prefills == 0, "window: two of three still gather");
        std::vector<std::shared_ptr<FakeRequest>> more;
        std::vector<std::unique_ptr<Result>> mr;
        for (int i = 0; i < 2; ++i) {
            more.push_back(
                std::make_shared<FakeRequest>(
                    "w" + std::to_string(2 + i), std::vector<int>{4}, log));
            mr.push_back(std::make_unique<Result>());
            sched.submit(more.back(), done_into(*mr.back()));
        }
        sched.runOnce();
        expect(
            backend.prefills == 3, "window: the batch size closes it (three prefilled together)");
        expect(
            a->after_iterations == 1 && backend.iterations == 1,
            "hooks: after the prefill iteration");
        sched.runOnce();
        expect(backend.prefills == 4, "window: the last request prefills once no more can join");
        sched.waitIdle();
        expect(ra.ok && rb.ok && mr[0]->ok && mr[1]->ok, "window: all completed");
        // 4 frames in 3 iterations (the prefill shares the first with a decode step); the last
        // ends it before the hooks run
        expect(a->after_iterations == 2, "hooks: once per iteration while it decodes");
    }
    {
        Log log;
        FakeBackend backend(2);
        batching::SchedulerConfig cfg;
        cfg.max_slots = 2;
        cfg.static_batching = true;
        cfg.static_batch_wait_ms = 20;  // the last request runs alone once it waited
        Scheduler sched(backend, cfg);
        auto s0 = std::make_shared<FakeRequest>("s0", std::vector<int>{2}, log);
        auto s1 = std::make_shared<FakeRequest>("s1", std::vector<int>{5}, log);
        auto s2 = std::make_shared<FakeRequest>("s2", std::vector<int>{2}, log);
        Result r0, r1, r2;
        sched.submit(s0, done_into(r0));
        sched.runOnce();
        expect(!s0->started, "static: a partial batch waits");
        sched.submit(s1, done_into(r1));
        sched.submit(s2, done_into(r2));
        sched.runOnce();
        expect(s0->started && s1->started && !s2->started, "static: a full batch is admitted");
        for (int i = 0; i < 4; ++i) sched.runOnce();
        expect(!s2->started, "static: a freed slot is not refilled while the batch runs");
        sched.waitIdle();
        expect(r0.ok && r1.ok && r2.ok && s2->started, "static: the next batch runs after");
    }

    // 8. Pipelined decode: up to depth steps in flight, outputs applied in order, a request's steps
    //    past its segment's end dropped before the next segment (re-prefilled on its slot), and
    //    hold_slot_until_finished keeps the slot until the request finished.
    {
        PipeBackend backend(3);
        batching::SchedulerConfig cfg;
        cfg.max_slots = 2;
        cfg.max_decode_steps_before_prefill = 0;
        cfg.hold_slot_until_finished = true;
        Scheduler sched(backend, cfg);
        auto a = std::make_shared<PipeRequest>(10, 4, 2);  // EOS at its 4th output, two segments
        auto b = std::make_shared<PipeRequest>(5, 100);    // runs to its budget of 5
        auto c = std::make_shared<PipeRequest>(2, 100);    // waits for a slot
        Result ra, rb, rc;
        sched.submit(a, done_into(ra));
        sched.submit(b, done_into(rb));
        sched.submit(c, done_into(rc));
        sched.waitIdle();
        expect(ra.ok && rb.ok && rc.ok, "pipelined: all completed");
        expect(backend.max_queued == 3, "pipelined: three steps in flight");
        expect(a->order_ok && b->order_ok && c->order_ok, "pipelined: outputs applied in order");
        expect(a->total_applied == 8, "pipelined: steps past an EOS are dropped (4 per segment)");
        expect(b->total_applied == 5 && c->total_applied == 2, "pipelined: budgets respected");
        expect(
            c->slot_ == a->slot_ || c->slot_ == b->slot_,
            "held slot: reused once its request finished");
        expect(backend.queued.empty(), "pipelined: nothing left in flight");
    }

    // 6. Threaded mode: many requests through the scheduler thread.
    {
        Log log;
        FakeBackend backend(4);
        batching::SchedulerConfig cfg;
        cfg.max_slots = 4;
        Scheduler sched(backend, cfg);
        sched.start();
        std::vector<std::shared_ptr<FakeRequest>> reqs;
        std::vector<std::unique_ptr<Result>> results;
        for (int i = 0; i < 40; ++i) {
            reqs.push_back(
                std::make_shared<FakeRequest>(
                    "t" + std::to_string(i), std::vector<int>{1 + (i * 7) % 13, 1 + i % 3}, log));
            results.push_back(std::make_unique<Result>());
            sched.submit(reqs.back(), done_into(*results.back()));
        }
        sched.waitIdle();
        int ok = 0;
        for (auto& r : results) ok += (r->calls == 1 && r->ok) ? 1 : 0;
        expect(ok == 40, "threaded: all 40 requests completed exactly once");
        expect(backend.max_rows <= 4 && !backend.duplicate_slots, "threaded: slot bound");
        sched.stop();
    }

    check_admission_with_draining_requests();
    check_threaded_exceptions();
    check_backend_exceptions();
    check_pipelined_exception();
    check_failed_release();

    if (failures) {
        std::fprintf(stderr, "%d scheduler check(s) failed\n", failures);
        return 1;
    }
    std::printf("batch scheduler OK\n");
    return 0;
}
