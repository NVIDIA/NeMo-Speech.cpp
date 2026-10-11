// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// StaticBatchRunner with a fake backend and scripted requests (no model): fixed groups, lockstep
// decode steps that shrink as rows finish, batched prefill, multi-segment re-prefill on the same
// slot, failures and per-request results.
#include <algorithm>
#include <cstdio>
#include <memory>
#include <set>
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
    bool batchesPrefill() const override { return true; }
    bool prefill(int, const RowIn&, RowOut&) override { return false; }
    void prefillBatch(
        const std::vector<int>& slots, const std::vector<const RowIn*>& rows, std::vector<RowOut>& out,
        std::vector<char>& ok) override {
        prefill_sizes.push_back(static_cast<int>(slots.size()));
        prefill_slots.insert(prefill_slots.end(), slots.begin(), slots.end());
        out.assign(rows.size(), RowOut{});
        ok.assign(rows.size(), 1);
        for (size_t i = 0; i < rows.size(); ++i) {
            out[i].value = rows[i]->step;
            ok[i] = fail_prefill_once && slots[i] == 0 ? (fail_prefill_once = false, 0) : 1;
        }
    }
    bool decode(const std::vector<int>& slots, const std::vector<const RowIn*>& rows, std::vector<RowOut>& out) override {
        decode_sizes.push_back(static_cast<int>(slots.size()));
        if (std::set<int>(slots.begin(), slots.end()).size() != slots.size())
            duplicate = true;
        out.resize(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) out[i].value = rows[i]->step;
        return true;
    }
    void release(int slot) override { released.push_back(slot); }
    bool prefillSteps() const override { return prefill_steps; }

    bool prefill_steps = true;
    bool fail_prefill_once = false, duplicate = false;
    std::vector<int> prefill_sizes, decode_sizes, prefill_slots, released;
};

// Segments of steps[i] steps; records the values it saw.
class Request final : public batching::IRequest<Traits> {
   public:
    explicit Request(std::vector<int> steps) : steps_(std::move(steps)) {}
    bool start() override { return !fail_start; }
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
            expect(ok[i] && raw[i]->finished && raw[i]->total_ == lengths[i], "request " + std::to_string(i));
        }
        expect(backend.prefill_sizes == std::vector<int>({3, 3, 1}), "one batched prefill per group");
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
            expect(ok[i] && raw[i]->finished && raw[i]->total_ == lengths[i], "encode-only request " + std::to_string(i));
        }
        expect(backend.prefill_sizes == std::vector<int>({3}), "encode-only: one batched prefill");
        expect(backend.decode_sizes == std::vector<int>({3, 3, 2, 2, 1, 1}), "encode-only: lockstep decode sizes");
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
        expect(backend.prefill_slots == std::vector<int>({0, 1, 0, 0}), "segments re-prefill slot 0");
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
    if (failures) {
        std::fprintf(stderr, "%d static runner check(s) failed\n", failures);
        return 1;
    }
    std::printf("static runner OK\n");
    return 0;
}
