// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The per-request segment state machine shared by the in-flight Scheduler and the
// StaticBatchRunner: both runners call these helpers, so a request sees the same sequence of
// IRequest calls under either, and the runners only decide what to do with the outcome (fail,
// re-prefill on the same slot, or finish).
#pragma once

#include "interfaces.h"

namespace nemo_speech::batching::detail {

// What a request needs next after one of its calls.
enum class Next {
    Ready,        // its row is prepared: prefill or decode it
    Decode,       // it decodes its next step
    NextSegment,  // its segment ended and another follows (re-prefilled on the same slot)
    Finished,     // its last segment ended
    Failed,       // it failed
    Hold,         // no step now: it waits for its steps in flight (pipelined decode)
};

template <class Traits>
struct RequestDriver {
    using Request = IRequest<Traits>;
    using RowInput = typename Traits::RowInput;
    using RowOutput = typename Traits::RowOutput;

    // Close the current segment.
    static Next endSegment(Request& r) {
        bool more = false;
        if (!r.endSegment(more)) {
            return Next::Failed;
        }
        return more ? Next::NextSegment : Next::Finished;
    }

    // Fill `row` for the next step: Ready, or the segment's end / a failure.
    static Next prepare(Request& r, RowInput& row) {
        row = RowInput{};
        switch (r.prepareStep(row)) {
            case StepStatus::Continue:
                return Next::Ready;
            case StepStatus::EndSegment:
                return endSegment(r);
            case StepStatus::Hold:
                return Next::Hold;
            case StepStatus::Failed:
            default:
                return Next::Failed;
        }
    }

    // Start a segment and prepare its first (prefill) row.
    static Next beginSegment(Request& r, RowInput& row) {
        if (!r.beginSegment()) {
            return Next::Failed;
        }
        return prepare(r, row);
    }

    // Apply a step's output.
    static Next apply(Request& r, const RowOutput& out) {
        switch (r.applyStep(out)) {
            case StepStatus::Continue:
                return Next::Decode;
            case StepStatus::EndSegment:
                return endSegment(r);
            case StepStatus::Failed:
            default:
                return Next::Failed;
        }
    }

    // Apply a prefill's output. A backend whose prefill only seeds the slot (prefillSteps() false)
    // ignores it: the segment's first step joins the next decode step.
    static Next applyPrefill(Request& r, const RowOutput& out, bool prefill_steps) {
        return prefill_steps ? apply(r, out) : Next::Decode;
    }
};

}  // namespace nemo_speech::batching::detail
