// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// StaticBatchRunner with a fake backend and scripted requests (no model): fixed groups, lockstep
// decode steps that shrink as rows finish, batched prefill, multi-segment re-prefill on the same
// slot, failures and per-request results, and asynchronous prefill pipelined with the previous
// group's decoding.
#include <algorithm>
#include <cstdio>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "batching/static_runner.h"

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

struct RowIn {
    int step = 0;
};
struct RowOut {
    int value = -1;
};
struct Traits {
    using RowInput = RowIn;
    using RowOutput = RowOut;
    static const char* name() { return "fake"; }
};

class Backend final : public batching::IBackend<Traits> {
   public:
    bool batchesPrefill() const override { return !async; }  // an async backend batches regardless
    bool prefillsAsync() const override { return async; }
    bool prefill(int, const RowIn&, RowOut&) override { return false; }
    void prefillBatch(
        const std::vector<int>& slots, const std::vector<const RowIn*>& rows,
        std::vector<RowOut>& out, std::vector<char>& ok) override {
        prefill_sizes.push_back(static_cast<int>(slots.size()));
        prefill_slots.insert(prefill_slots.end(), slots.begin(), slots.end());
        events.push_back("P" + join(slots));
        if (async) {
            for (size_t i = 0; i < slots.size(); ++i)
                in_flight.push_back({slots[i], rows[i]->step});
            out.assign(rows.size(), RowOut{});
            ok.assign(rows.size(), 1);
            return;
        }
        out.assign(rows.size(), RowOut{});
        ok.assign(rows.size(), 1);
        for (size_t i = 0; i < rows.size(); ++i) {
            out[i].value = rows[i]->step;
            ok[i] = fail_prefill_once && slots[i] == 0 ? (fail_prefill_once = false, 0) : 1;
        }
    }
    void collectPrefills(
        std::vector<int>& slots, std::vector<RowOut>& out, std::vector<char>& ok, bool) override {
        slots.clear();
        out.clear();
        ok.clear();
        const size_t count = std::min(in_flight.size(), collect_limit);
        for (size_t i = 0; i < count; ++i) {
            const auto [slot, step] = in_flight[i];
            slots.push_back(slot);
            out.push_back(RowOut{step});
            ok.push_back(1);
        }
        in_flight.erase(in_flight.begin(), in_flight.begin() + static_cast<std::ptrdiff_t>(count));
    }
    bool decode(
        const std::vector<int>& slots, const std::vector<const RowIn*>& rows,
        std::vector<RowOut>& out) override {
        if (throw_decode)
            throw std::runtime_error("decode failed");
        decode_sizes.push_back(static_cast<int>(slots.size()));
        if (events.empty() || events.back()[0] != 'D' || events.back() != "D" + join(slots))
            events.push_back("D" + join(slots));
        if (std::set<int>(slots.begin(), slots.end()).size() != slots.size())
            duplicate = true;
        out.resize(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) out[i].value = rows[i]->step;
        return true;
    }
    void release(int slot) override { released.push_back(slot); }
    bool prefillSteps() const override { return prefill_steps; }

    static std::string join(const std::vector<int>& v) {
        std::string s;
        for (int x : v) s += (s.empty() ? "" : ",") + std::to_string(x);
        return "[" + s + "]";
    }

    bool prefill_steps = true;
    bool async = false;
    bool throw_decode = false;
    size_t collect_limit = static_cast<size_t>(-1);
    bool fail_prefill_once = false, duplicate = false;
    std::vector<int> prefill_sizes, decode_sizes, prefill_slots, released;
    std::vector<std::pair<int, int>> in_flight;  // asynchronous prefills: (slot, step)
    std::vector<std::string>
        events;  // P[slots] per prefill, D[slots] per run of equal decode steps
};

// Segments of steps[i] steps; records the values it saw.
class Request final : public batching::IRequest<Traits> {
   public:
    explicit Request(std::vector<int> steps) : steps_(std::move(steps)) {}
    bool start(int) override { return !fail_start; }
    bool beginSegment() override {
        step_ = 0;
        ++segments;
        return true;
    }
    Status prepareStep(RowIn& row) override {
        row.step = total_;
        return Status::Continue;
    }
    Status applyStep(const RowOut& out) override {
        if (out.value != total_)
            return Status::Failed;
        ++total_;
        ++step_;
        return step_ >= steps_[static_cast<size_t>(seg_)] ? Status::EndSegment : Status::Continue;
    }
    bool endSegment(bool& more) override {
        ++seg_;
        more = seg_ < static_cast<int>(steps_.size());
        return true;
    }
    bool finish() override {
        finished = true;
        return true;
    }
    void abort() override { aborted = true; }

    std::vector<int> steps_;
    int seg_ = 0, step_ = 0, total_ = 0, segments = 0;
    bool fail_start = false, finished = false, aborted = false;
};

}  // namespace

int
main() {
    // 1. Groups of 3 over 7 requests: lockstep steps shrink as rows end; slots 0..2 per group.
    {
        Backend backend;
        batching::StaticBatchRunner<Traits> runner(backend, 3);
        const std::vector<int> lengths = {4, 2, 6, 3, 3, 1, 5};
        std::vector<std::shared_ptr<batching::IRequest<Traits>>> reqs;
        std::vector<Request*> raw;
        for (int n : lengths) {
            auto r = std::make_shared<Request>(std::vector<int>{n});
            raw.push_back(r.get());
            reqs.push_back(r);
        }
        const std::vector<char> ok = runner.run(reqs);
        for (size_t i = 0; i < reqs.size(); ++i) {
            expect(
                ok[i] && raw[i]->finished && raw[i]->total_ == lengths[i],
                "request " + std::to_string(i));
        }
        expect(
            backend.prefill_sizes == std::vector<int>({3, 3, 1}), "one batched prefill per group");
        // groups (4,2,6), (3,3,1), (5): the prefill runs each row's first step
        const std::vector<int> want = {3, 2, 2, 1, 1, 2, 2, 1, 1, 1, 1};
        expect(backend.decode_sizes == want, "lockstep decode sizes");
        expect(!backend.duplicate, "distinct slots per step");
        for (int s : backend.prefill_slots) expect(s >= 0 && s < 3, "slots within the group");
        expect(backend.released.size() == 7, "a slot release per request");
        expect(runner.decodeSteps() == want.size(), "decode step count");
    }
    // 1b. Encode-only prefill (prefillSteps() false): every step, the first included, is a
    //     lockstep decode step.
    {
        Backend backend;
        backend.prefill_steps = false;
        batching::StaticBatchRunner<Traits> runner(backend, 3);
        const std::vector<int> lengths = {4, 2, 6};
        std::vector<std::shared_ptr<batching::IRequest<Traits>>> reqs;
        std::vector<Request*> raw;
        for (int n : lengths) {
            auto r = std::make_shared<Request>(std::vector<int>{n});
            raw.push_back(r.get());
            reqs.push_back(r);
        }
        const std::vector<char> ok = runner.run(reqs);
        for (size_t i = 0; i < reqs.size(); ++i) {
            expect(
                ok[i] && raw[i]->finished && raw[i]->total_ == lengths[i],
                "encode-only request " + std::to_string(i));
        }
        expect(backend.prefill_sizes == std::vector<int>({3}), "encode-only: one batched prefill");
        expect(
            backend.decode_sizes == std::vector<int>({3, 3, 2, 2, 1, 1}),
            "encode-only: lockstep decode sizes");
    }
    // 2. Multi-segment re-prefill on the same slot, alongside a single-segment row.
    {
        Backend backend;
        batching::StaticBatchRunner<Traits> runner(backend, 2);
        auto a = std::make_shared<Request>(std::vector<int>{2, 3, 1});
        auto b = std::make_shared<Request>(std::vector<int>{5});
        const std::vector<char> ok = runner.run({a, b});
        expect(ok[0] && ok[1], "both complete");
        expect(a->segments == 3 && a->total_ == 6, "three segments, six steps");
        expect(
            backend.prefill_slots == std::vector<int>({0, 1, 0, 0}), "segments re-prefill slot 0");
    }
    // 3. A failed start and a failed prefill fail alone.
    {
        Backend backend;
        backend.fail_prefill_once = true;
        batching::StaticBatchRunner<Traits> runner(backend, 3);
        auto a = std::make_shared<Request>(std::vector<int>{3});
        auto b = std::make_shared<Request>(std::vector<int>{3});
        auto c = std::make_shared<Request>(std::vector<int>{3});
        c->fail_start = true;
        const std::vector<char> ok = runner.run({a, b, c});
        expect(!ok[0] && a->aborted, "failed prefill aborts the row");
        expect(ok[1] && b->finished && b->total_ == 3, "neighbour unaffected");
        expect(!ok[2] && c->aborted, "failed start aborts the row");
    }
    // 4. Asynchronous prefill with slots for two groups: the next group's prefill starts (on the
    //    other half of the slots) right after the current group's, before the current group
    //    decodes; a multi-segment row re-prefills mid-group.
    {
        Backend backend;
        backend.async = true;
        backend.prefill_steps = false;
        batching::StaticBatchRunner<Traits> runner(backend, 2, 4);
        const std::vector<std::vector<int>> steps = {{3}, {2, 2}, {2}, {1}, {2}};
        std::vector<std::shared_ptr<batching::IRequest<Traits>>> reqs;
        std::vector<Request*> raw;
        for (const auto& s : steps) {
            auto r = std::make_shared<Request>(s);
            raw.push_back(r.get());
            reqs.push_back(r);
        }
        const std::vector<char> ok = runner.run(reqs);
        for (size_t i = 0; i < reqs.size(); ++i) {
            int total = 0;
            for (int n : steps[i]) total += n;
            expect(
                ok[i] && raw[i]->finished && raw[i]->total_ == total,
                "async request " + std::to_string(i));
        }
        const std::vector<std::string> want = {"P[0,1]", "P[2,3]", "D[0,1]", "P[1]", "D[0,1]",
                                               "D[1]",   "P[0]",   "D[2,3]", "D[2]", "D[0]"};
        expect(backend.events == want, "pipelined prefills and decode steps");
        if (backend.events != want) {
            for (const auto& e : backend.events) std::fprintf(stderr, "  %s\n", e.c_str());
        }
        expect(backend.in_flight.empty(), "every prefill collected");
    }
    {
        Backend backend;
        backend.async = true;
        backend.throw_decode = true;
        backend.collect_limit = 1;
        batching::StaticBatchRunner<Traits> runner(backend, 1, 2);
        auto first = std::make_shared<Request>(std::vector<int>{3});
        auto second = std::make_shared<Request>(std::vector<int>{3});
        bool threw = false;
        try {
            runner.run({first, second});
        }
        catch (const std::runtime_error&) {
            threw = true;
        }
        expect(
            threw && backend.prefill_sizes.size() == 2, "decode failed with two prefills started");
        expect(backend.in_flight.empty(), "exception retires the next group's prefill");
        expect(
            backend.released.size() == 2 && first->aborted && second->aborted,
            "exception releases and aborts both groups");
    }
    if (failures) {
        std::fprintf(stderr, "%d static runner check(s) failed\n", failures);
        return 1;
    }
    std::printf("static runner OK\n");
    return 0;
}
