// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The two interfaces a model implements to run under the batching runners (the in-flight
// Scheduler and the StaticBatchRunner), and the statistics they report.
//
// Traits supplies a model's step rows:
//   using RowInput = ...;    // what a request feeds into one step (default-constructible)
//   using RowOutput = ...;   // what a step produced for a request
//   static const char* name();  // label for logs and NVTX ranges
#pragma once

#include <cstdint>
#include <vector>

namespace nemo_speech::batching {

// Continue: the step is prepared / the segment goes on. EndSegment: the segment ended (or its step
// budget is used up). Failed: the request broke. Hold (prepareStep only, pipelined decode): no
// step now; the request waits for the outputs of its steps in flight.
enum class StepStatus { Continue, EndSegment, Failed, Hold };

// The per-request side. All calls run on the runner's thread except finish()/abort(), which run on
// a finishing thread under the in-flight Scheduler.
//
// A request is a sequence of segments (MagpieTTS text chunks, Canary audio segments). Each segment
// is prefilled on the request's slot and then decoded step by step.
template <class Traits>
class IRequest {
   public:
    using RowInput = typename Traits::RowInput;
    using RowOutput = typename Traits::RowOutput;
    using Status = StepStatus;

    virtual ~IRequest() = default;
    // Admission into `slot` (a model may key per-request state on it, e.g. a codec stream).
    // False = failed.
    virtual bool start(int slot) = 0;
    // The in-flight scheduler checks this before prefilling or decoding. Return false
    // while the request's output consumer has no room for another step.
    virtual bool readyToStep() { return true; }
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
    // After an in-flight scheduler iteration that ran a prefill or a decode step, for every
    // request decoding (e.g. hand the audio its steps completed to a batched codec).
    virtual void afterIteration() {}
};

// The model side: per-slot prefill and batched decode steps.
//
// A backend overrides either prefill() (one segment at a time) or batchesPrefill() and
// prefillBatch() (several segments in one pass, e.g. an encoder batch). An asynchronous backend
// (prefillsAsync()) batches: the runners never call prefill() on it.
template <class Traits>
class IBackend {
   public:
    using RowInput = typename Traits::RowInput;
    using RowOutput = typename Traits::RowOutput;

    virtual ~IBackend() = default;

    // Prefill `row`'s segment into `slot` and run its first step. The default runs a one-row
    // prefillBatch (synchronous backends only).
    virtual bool prefill(int slot, const RowInput& row, RowOutput& out) {
        if (prefillsAsync()) {
            return false;
        }
        std::vector<RowOutput> outs;
        std::vector<char> ok;
        prefillBatch({slot}, {&row}, outs, ok);
        if (ok.empty() || !ok[0] || outs.empty()) {
            return false;
        }
        out = std::move(outs[0]);
        return true;
    }
    // Whether prefill runs the segment's first step. When false, prefill only seeds the slot (its
    // output is ignored) and the first step runs in the next decode step with the other rows: the
    // runners call prepareStep again for it, so prepareStep must not advance the request.
    virtual bool prefillSteps() const { return true; }
    // Whether prefillBatch batches. When false the runners prepare and prefill one request at a
    // time (prepareStep, prefill, applyStep), so a row may point at state the next request's
    // beginSegment overwrites (MagpieTTS's shared text encoder output). When true every prefilled
    // row of an iteration must own its inputs until prefillBatch returns.
    virtual bool batchesPrefill() const { return false; }
    // Prefill several slots; ok[i] reports row i. The default prefills them one by one.
    // An asynchronous submission that throws has accepted no work from this call.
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
    // collectPrefills; a slot stays reserved until its prefill was collected. The runners treat an
    // asynchronous backend as batching (batchesPrefill() is then not consulted).
    virtual bool prefillsAsync() const { return false; }
    // Finished asynchronous prefills: slots[i] with out[i] and ok[i]. With wait, blocks until one
    // finishes (or none is outstanding). An exception means the outstanding prefills have
    // stopped accessing their slots and inputs, so the caller can fail all of them.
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
    // Pipelined decode: with pipelineDepth() > 1 the runner keeps up to that many steps in flight
    // through submitDecode (queues a step; the rows are consumed before it returns) and
    // collectDecode (the oldest step's outputs, in its row order) instead of decode. A failed
    // submission queues no step. A failed collect (including an exception) retires the oldest
    // step and no longer uses its slots. A request may
    // then be prepared again before its previous step's output was applied (its prepareStep must
    // not depend on it, or return Hold); once one of its outputs ends its segment, the outputs of
    // its later steps are dropped.
    virtual int pipelineDepth() const { return 1; }
    virtual bool submitDecode(
        const std::vector<int>& slots, const std::vector<const RowInput*>& rows) {
        (void)slots;
        (void)rows;
        return false;
    }
    virtual bool collectDecode(std::vector<RowOutput>& out) {
        (void)out;
        return false;
    }
    // The slot's request left the batch.
    virtual void release(int slot) = 0;
    // The slot's segment ended and another follows (prefilled later on the same slot).
    virtual void segmentEnded(int slot) { (void)slot; }
    // After the requests' afterIteration (e.g. commit the batched codec work they staged).
    virtual void afterIteration() {}

    // How the runners prefill: several rows per call (batched or asynchronous) or one at a time.
    bool prefillsInBatches() const { return batchesPrefill() || prefillsAsync(); }
};

struct Stats {
    uint64_t submitted = 0;
    uint64_t completed = 0;
    uint64_t failed = 0;
    uint64_t cancelled = 0;
    uint64_t rejected = 0;
    uint64_t decode_steps = 0;
    uint64_t singleton_steps = 0;
    int max_decode_rows = 0;   // since the last reset of the decode peak
    uint64_t decode_rows = 0;  // sum of rows over decode steps (mean batch = rows / steps)
    uint64_t prefills = 0;
    double prefill_ms = 0.0;  // runner time spent prefilling (starting async prefills included)
    double prefill_wait_ms =
        0.0;                 // runner time blocked on a running async prefill (nothing to decode)
    double decode_ms = 0.0;  // runner time in batched decode steps (incl. request updates)
    int max_active = 0;
    int queued = 0;
    int active = 0;
};

}  // namespace nemo_speech::batching
