// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Static batching over the same request/backend interfaces as the in-flight Scheduler: the
// requests run in groups of up to `batch`; a group is prefilled together and decoded in lockstep
// until its last request ends (rows drop out as they finish, nothing joins mid-group). Runs on the
// calling thread; finish()/abort() run inline. Serial decoding is a runner of batch 1.
//
// With asynchronous prefill (IBackend::prefillsAsync) and slots for two groups, the next group's
// prefill starts as soon as the current group's did, on the other half of the slots, so it runs
// while the current group decodes.
#pragma once

#include <algorithm>
#include <cstdio>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "exception_guard.h"
#include "interfaces.h"
#include "request_driver.h"

namespace nemo_speech::batching {

template <class Traits>
class StaticBatchRunner {
   public:
    using Request = IRequest<Traits>;
    using Backend = IBackend<Traits>;
    using RowInput = typename Traits::RowInput;
    using RowOutput = typename Traits::RowOutput;
    using RequestPtr = std::shared_ptr<Request>;

    // `batch` rows per group; the backend's arenas hold `slots` slots (at least `batch`).
    StaticBatchRunner(Backend& backend, int batch, int slots = 0)
        : backend_(backend), batch_(std::max(1, batch)), slots_(std::max(batch_, slots)) {}

    // Runs every request; ok[i] reports request i.
    std::vector<char> run(const std::vector<RequestPtr>& requests) {
        std::vector<char> ok(requests.size(), 0);
        const bool async = backend_.prefillsAsync();
        const bool pipeline = async && batch_ <= slots_ / 2;
        const size_t B = static_cast<size_t>(batch_);
        std::vector<Row> cur, next;
        try {
            int bank = 0;
            for (size_t first = 0; first < requests.size(); first += B) {
                if (cur.empty()) {
                    startGroup(cur, requests, first, std::min(requests.size(), first + B), 0);
                }
                prefill(cur);
                const size_t next_first = first + B;
                if (pipeline && next_first < requests.size()) {
                    bank = bank == 0 ? batch_ : 0;
                    startGroup(
                        next, requests, next_first, std::min(requests.size(), next_first + B),
                        bank);
                    prefill(next);  // runs while `cur` decodes
                }
                runGroup(cur);
                for (const Row& r : cur) ok[r.index] = r.ok ? 1 : 0;
                cur.clear();
                cur.swap(next);
            }
        }
        catch (...) {
            if (async) {
                detail::guarded_call(Traits::name(), "drain static prefills", [&] {
                    std::vector<int> slots;
                    std::vector<RowOutput> out;
                    std::vector<char> pre_ok;
                    do {
                        backend_.collectPrefills(slots, out, pre_ok, true);
                    } while (!slots.empty());
                });
            }
            collected_.clear();
            abortGroup(cur);
            abortGroup(next);
            throw;
        }
        return ok;
    }

    uint64_t decodeSteps() const { return decode_steps_; }
    uint64_t decodeRows() const { return decode_rows_; }

   private:
    using Driver = detail::RequestDriver<Traits>;
    using Next = detail::Next;

    // Prefilling: an asynchronous prefill runs for the row's segment.
    enum class Phase { Prefill, Prefilling, Decode, Done };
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
            backend_.release(std::exchange(r.slot, -1));
        }
        if (ok) {
            r.ok = r.request->finish();
        } else {
            r.phase = Phase::Done;
            r.request->abort();
        }
        r.phase = Phase::Done;
    }

    void abortGroup(std::vector<Row>& rows) {
        for (Row& row : rows) {
            if (row.phase == Phase::Done)
                continue;
            if (row.slot >= 0) {
                detail::guarded_call(Traits::name(), "release static slot", [&] {
                    backend_.release(std::exchange(row.slot, -1));
                });
            }
            detail::guarded_call(
                Traits::name(), "abort static request", [&] { row.request->abort(); });
            row.phase = Phase::Done;
        }
    }

    // Acts on what the row's request needs next (anything but Ready).
    void handle(Row& r, Next next) {
        switch (next) {
            case Next::Decode:
                r.phase = Phase::Decode;
                break;
            case Next::NextSegment:
                r.phase = Phase::Prefill;
                backend_.segmentEnded(r.slot);
                break;
            case Next::Finished:
                finish(r, true);
                break;
            case Next::Failed:
            case Next::Ready:
            case Next::Hold:  // only pipelined decode holds a step
                finish(r, false);
                break;
        }
    }

    // Rows of requests [first, end) on slots bank, bank + 1, ..., started.
    void startGroup(
        std::vector<Row>& rows, const std::vector<RequestPtr>& requests, size_t first, size_t end,
        int bank) {
        rows.reserve(end - first);
        for (size_t i = first; i < end; ++i) {
            Row r;
            r.request = requests[i];
            r.index = i;
            r.slot = bank + static_cast<int>(i - first);
            rows.push_back(std::move(r));
            Row& row = rows.back();
            if (!row.request || !row.request->start(row.slot)) {
                row.phase = Phase::Done;
                row.slot = -1;
                if (row.request)
                    row.request->abort();
            }
        }
    }

    // Prefills every row whose segment starts (together when the backend batches prefill; only
    // started when it is asynchronous). False when no row needed one.
    bool prefill(std::vector<Row>& rows) {
        const bool batched = backend_.prefillsInBatches();
        std::vector<Row*> pre;
        bool prefilled = false;
        for (Row& r : rows) {
            if (r.phase != Phase::Prefill)
                continue;
            const Next next = Driver::beginSegment(*r.request, r.input);
            if (next != Next::Ready) {
                handle(r, next);
            } else if (batched) {
                pre.push_back(&r);
            } else {
                RowOutput out;
                prefilled = true;
                if (backend_.prefill(r.slot, r.input, out))
                    handle(r, Driver::applyPrefill(*r.request, out, backend_.prefillSteps()));
                else
                    finish(r, false);
            }
        }
        if (pre.empty()) {
            return prefilled;
        }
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
            if (i >= pre_ok.size() || !pre_ok[i] || i >= outs.size())
                finish(*pre[i], false);
            else if (backend_.prefillsAsync())
                pre[i]->phase = Phase::Prefilling;
            else
                handle(
                    *pre[i],
                    Driver::applyPrefill(*pre[i]->request, outs[i], backend_.prefillSteps()));
        }
        return true;
    }

    // Waits for the rows' asynchronous prefills (results of other rows are kept for later).
    void awaitPrefills(std::vector<Row>& rows) {
        for (;;) {
            bool waiting = false;
            for (Row& r : rows) {
                if (r.phase != Phase::Prefilling)
                    continue;
                auto it = collected_.find(r.slot);
                if (it == collected_.end()) {
                    waiting = true;
                    continue;
                }
                r.phase = Phase::Prefill;
                if (it->second.second)
                    handle(
                        r, Driver::applyPrefill(
                               *r.request, it->second.first, backend_.prefillSteps()));
                else
                    finish(r, false);
                collected_.erase(it);
            }
            if (!waiting) {
                return;
            }
            std::vector<int> slots;
            std::vector<RowOutput> outs;
            std::vector<char> pre_ok;
            backend_.collectPrefills(slots, outs, pre_ok, true);
            if (slots.empty()) {
                for (Row& r : rows)
                    if (r.phase == Phase::Prefilling)
                        finish(r, false);  // nothing outstanding: lost
                return;
            }
            for (size_t i = 0; i < slots.size(); ++i) {
                collected_[slots[i]] = {
                    i < outs.size() ? outs[i] : RowOutput{}, i < pre_ok.size() && pre_ok[i]};
            }
        }
    }

    void runGroup(std::vector<Row>& rows) {
        for (;;) {
            if (prefill(rows) && !backend_.prefillsAsync()) {
                continue;  // re-check for rows that need prefill before decoding
            }
            awaitPrefills(rows);
            bool again = false;
            for (const Row& r : rows) again = again || r.phase == Phase::Prefill;
            if (again) {
                continue;  // a prefilled segment ended at once; the next one needs prefill
            }
            // one lockstep decode step over every decoding row
            std::vector<Row*> dec;
            for (Row& r : rows) {
                if (r.phase != Phase::Decode)
                    continue;
                const Next next = Driver::prepare(*r.request, r.input);
                if (next == Next::Ready)
                    dec.push_back(&r);
                else
                    handle(r, next);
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
                fprintf(
                    stderr, "%s static batch: decode step failed for %zu rows\n", Traits::name(),
                    dec.size());
                for (Row* r : dec) finish(*r, false);
                continue;
            }
            ++decode_steps_;
            decode_rows_ += dec.size();
            for (size_t i = 0; i < dec.size(); ++i) {
                const Next next = Driver::apply(*dec[i]->request, outs[i]);
                if (next != Next::Decode)
                    handle(*dec[i], next);
            }
        }
    }

    Backend& backend_;
    int batch_;
    int slots_;
    std::map<int, std::pair<RowOutput, bool>> collected_;  // slot -> finished asynchronous prefill
    uint64_t decode_steps_ = 0;
    uint64_t decode_rows_ = 0;
};

}  // namespace nemo_speech::batching
