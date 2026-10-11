// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Static batching over the same request/backend interfaces as the in-flight Scheduler: the
// requests run in groups of up to `batch`; a group is prefilled together and decoded in lockstep
// until its last request ends (rows drop out as they finish, nothing joins mid-group). Runs on the
// calling thread; finish()/abort() run inline.
#pragma once

#include <algorithm>
#include <cstdio>
#include <memory>
#include <vector>

#include "scheduler.h"

namespace nemo_speech::batching {

template <class Traits>
class StaticBatchRunner {
   public:
    using Request = IRequest<Traits>;
    using Backend = IBackend<Traits>;
    using RowInput = typename Traits::RowInput;
    using RowOutput = typename Traits::RowOutput;
    using RequestPtr = std::shared_ptr<Request>;

    // `batch` rows per group; the backend's arenas must hold that many slots.
    StaticBatchRunner(Backend& backend, int batch) : backend_(backend), batch_(std::max(1, batch)) {}

    // Runs every request; ok[i] reports request i.
    std::vector<char> run(const std::vector<RequestPtr>& requests) {
        std::vector<char> ok(requests.size(), 0);
        for (size_t first = 0; first < requests.size(); first += static_cast<size_t>(batch_)) {
            const size_t end = std::min(requests.size(), first + static_cast<size_t>(batch_));
            runGroup(requests, first, end, ok);
        }
        return ok;
    }

    uint64_t decodeSteps() const { return decode_steps_; }
    uint64_t decodeRows() const { return decode_rows_; }

   private:
    enum class Phase { Prefill, Decode, Done };
    struct Row {
        RequestPtr request;
        size_t index = 0;
        int slot = -1;
        Phase phase = Phase::Prefill;
        bool ok = false;
        RowInput input;
    };

    void finish(Row& r, bool ok) {
        if (r.slot >= 0) {
            backend_.release(r.slot);
        }
        r.phase = Phase::Done;
        r.ok = ok ? r.request->finish() : (r.request->abort(), false);
    }

    void endSegment(Row& r) {
        bool more = false;
        if (!r.request->endSegment(more)) {
            finish(r, false);
        } else if (more) {
            r.phase = Phase::Prefill;
            backend_.segmentEnded(r.slot);
        } else {
            finish(r, true);
        }
    }

    void apply(Row& r, const RowOutput& out) {
        if (!backend_.prefillSteps()) {
            r.phase = Phase::Decode;  // the first step runs in the next lockstep decode step
            return;
        }
        const StepStatus st = r.request->applyStep(out);
        if (st == StepStatus::Failed) {
            finish(r, false);
        } else if (st == StepStatus::EndSegment) {
            endSegment(r);
        } else {
            r.phase = Phase::Decode;
        }
    }

    void runGroup(const std::vector<RequestPtr>& requests, size_t first, size_t end, std::vector<char>& ok) {
        std::vector<Row> rows;
        for (size_t i = first; i < end; ++i) {
            Row r;
            r.request = requests[i];
            r.index = i;
            r.slot = static_cast<int>(i - first);
            rows.push_back(std::move(r));
        }
        for (Row& r : rows) {
            if (!r.request || !r.request->start()) {
                r.phase = Phase::Done;
                if (r.request)
                    r.request->abort();
                r.slot = -1;
            }
        }
        for (;;) {
            // prefill every row whose segment starts (together when the backend batches prefill)
            const bool batched = backend_.batchesPrefill();
            std::vector<Row*> pre;
            bool prefilled = false;
            for (Row& r : rows) {
                if (r.phase != Phase::Prefill)
                    continue;
                if (!r.request->beginSegment()) {
                    finish(r, false);
                    continue;
                }
                r.input = RowInput{};
                const StepStatus st = r.request->prepareStep(r.input);
                if (st == StepStatus::Failed) {
                    finish(r, false);
                } else if (st == StepStatus::EndSegment) {
                    endSegment(r);
                } else if (batched) {
                    pre.push_back(&r);
                } else {
                    RowOutput out;
                    prefilled = true;
                    if (backend_.prefill(r.slot, r.input, out))
                        apply(r, out);
                    else
                        finish(r, false);
                }
            }
            if (prefilled && pre.empty()) {
                continue;  // re-check for rows that need prefill before decoding
            }
            if (!pre.empty()) {
                std::vector<int> slots;
                std::vector<const RowInput*> inputs;
                for (Row* r : pre) {
                    slots.push_back(r->slot);
                    inputs.push_back(&r->input);
                }
                std::vector<RowOutput> outs;
                std::vector<char> pre_ok;
                backend_.prefillBatch(slots, inputs, outs, pre_ok);
                for (size_t i = 0; i < pre.size(); ++i) {
                    if (i < pre_ok.size() && pre_ok[i] && i < outs.size())
                        apply(*pre[i], outs[i]);
                    else
                        finish(*pre[i], false);
                }
                continue;  // re-check for rows that need prefill before decoding
            }
            // one lockstep decode step over every decoding row
            std::vector<Row*> dec;
            for (Row& r : rows) {
                if (r.phase != Phase::Decode)
                    continue;
                r.input = RowInput{};
                const StepStatus st = r.request->prepareStep(r.input);
                if (st == StepStatus::Failed)
                    finish(r, false);
                else if (st == StepStatus::EndSegment)
                    endSegment(r);
                else
                    dec.push_back(&r);
            }
            if (dec.empty()) {
                bool pending = false;
                for (const Row& r : rows) pending = pending || r.phase != Phase::Done;
                if (!pending)
                    break;
                continue;
            }
            std::vector<int> slots;
            std::vector<const RowInput*> inputs;
            for (Row* r : dec) {
                slots.push_back(r->slot);
                inputs.push_back(&r->input);
            }
            std::vector<RowOutput> outs;
            if (!backend_.decode(slots, inputs, outs) || outs.size() != dec.size()) {
                fprintf(stderr, "%s static batch: decode step failed for %zu rows\n", Traits::name(), dec.size());
                for (Row* r : dec) finish(*r, false);
                continue;
            }
            ++decode_steps_;
            decode_rows_ += dec.size();
            for (size_t i = 0; i < dec.size(); ++i) {
                const StepStatus st = dec[i]->request->applyStep(outs[i]);
                if (st == StepStatus::Failed)
                    finish(*dec[i], false);
                else if (st == StepStatus::EndSegment)
                    endSegment(*dec[i]);
            }
        }
        for (const Row& r : rows) ok[r.index] = r.ok ? 1 : 0;
    }

    Backend& backend_;
    int batch_;
    uint64_t decode_steps_ = 0;
    uint64_t decode_rows_ = 0;
};

}  // namespace nemo_speech::batching
