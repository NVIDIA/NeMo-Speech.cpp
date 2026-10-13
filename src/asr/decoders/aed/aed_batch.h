// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Canary requests and model backend for the shared batching library (src/batching): the same
// request/backend pair runs serial decoding (a static runner of batch 1), static batches and
// in-flight batching, so all three produce the same tokens.
//
// A request is one or more audio segments. Each segment's prefill encodes its audio into the
// request's slot; the prompt tokens are then forced through ordinary decode steps (batched with
// other requests, the first one included), then decoding is greedy until EOS or NeMo's length cap
// min(max_seq, encoder frames + max_generation_delta).
#pragma once

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "aed_network.h"
#include "aed_tokenizer.h"
#include "batching/scheduler.h"
#include "fe.h"

namespace nemo_speech::asr {

struct AedRowInput {
    int token = 0;             // input token at the slot's next position
    bool want_logits = false;  // return the step's logits (teacher forcing / diagnostics)
    // Prefill (a segment's first step): the segment's audio.
    const float* pcm = nullptr;
    size_t n_samples = 0;
};

struct AedRowOutput {
    int32_t id = -1;            // argmax of the step
    std::vector<float> logits;  // when asked for
    int n_enc = 0;              // the slot's encoder frames
};

struct AedTraits {
    using RowInput = AedRowInput;
    using RowOutput = AedRowOutput;
    static const char* name() { return "canary"; }
};

using AedScheduler = batching::Scheduler<AedTraits>;

// With an encoder stream (AedNetwork::encoderStream()), prefill is asynchronous: prefillBatch
// hands the segments to an encoder thread (CPU mel, then the encoder on its own stream) and
// returns, decode steps go on meanwhile, and collectPrefills publishes the encoded slots on the
// scheduler thread.
class AedBatchBackend final : public batching::IBackend<AedTraits> {
   public:
    AedBatchBackend(AedNetwork& net, MelSpectrogramExtractor& fe) : net_(net), fe_(fe) {}
    ~AedBatchBackend() override;

    bool batchesPrefill() const override { return true; }
    bool prefillSteps() const override { return false; }
    bool prefillsAsync() const override { return net_.encoderStream(); }
    bool prefill(int slot, const AedRowInput& row, AedRowOutput& out) override;
    void prefillBatch(
        const std::vector<int>& slots, const std::vector<const AedRowInput*>& rows,
        std::vector<AedRowOutput>& out, std::vector<char>& ok) override;
    void collectPrefills(
        std::vector<int>& slots, std::vector<AedRowOutput>& out, std::vector<char>& ok, bool wait) override;
    bool decode(
        const std::vector<int>& slots, const std::vector<const AedRowInput*>& rows,
        std::vector<AedRowOutput>& out) override;
    void release(int slot) override { net_.releaseSlot(slot); }
    void segmentEnded(int slot) override { net_.releaseSeat(slot); }

   private:
    struct Job {
        std::vector<int> slots;
        std::vector<const float*> pcm;
        std::vector<size_t> n_samples;
    };
    // Mel and encoder pass of a job; n_enc[i] = 0 for a failed segment.
    void encode(const Job& job, std::vector<int>& n_enc);
    void worker();

    AedNetwork& net_;
    MelSpectrogramExtractor& fe_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    std::vector<std::pair<int, int>> encoded_;  // (slot, encoder frames) awaiting collectPrefills
    bool busy_ = false;  // the worker runs a job
    bool stopping_ = false;
    std::thread thread_;
};

// One audio segment of a request: samples [begin, end) of the request's audio.
struct AedSegment {
    size_t begin = 0;
    size_t end = 0;
};

struct AedResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    std::vector<int32_t> ids;  // every segment's output ids, concatenated
    std::string text;
    std::vector<AedWord> words;
    int segments = 0;
    std::vector<std::vector<float>> logits;  // teacher-forced log-probs (forced requests)
};

struct AedDecodeLimits {
    int max_seq = 0;
    int max_generation_delta = 0;
    int eos_id = 0;
    int pad_id = 0;
    double frame_sec = 0.08;  // encoder frame duration (timestamps)
    int sample_rate = 16000;
};

class AedRequest final : public batching::IRequest<AedTraits> {
   public:
    // audio must outlive the request. With `forced_targets`, the request feeds those tokens
    // after the prompt instead of its own predictions and records each step's logits.
    AedRequest(
        const float* audio, std::vector<AedSegment> segments, std::vector<int32_t> prompt,
        const AedDecodeLimits& limits, const AedTokenizer& tokenizer, bool timestamps,
        const std::vector<int32_t>* forced_targets = nullptr);

    bool start() override { return true; }
    bool beginSegment() override;
    Status prepareStep(AedRowInput& row) override;
    Status applyStep(const AedRowOutput& out) override;
    bool endSegment(bool& more) override;
    bool finish() override;
    void abort() override;

    // Samples of the first segment (static batching groups requests of similar length).
    size_t firstSegmentSamples() const { return segments_.empty() ? 0 : segments_[0].end - segments_[0].begin; }
    // Valid once the request completed (or failed / was cancelled).
    const AedResult& result() const { return result_; }
    AedResult& result() { return result_; }

   private:
    const float* audio_;
    std::vector<AedSegment> segments_;
    std::vector<int32_t> prompt_;
    AedDecodeLimits limits_;
    const AedTokenizer& tokenizer_;
    bool timestamps_;
    std::vector<int32_t> forced_;
    bool forcing_ = false;

    int segment_ = -1;
    int position_ = 0;  // next position to feed
    int max_len_ = 0;
    std::vector<int32_t> history_;    // prompt + fed tokens of the current segment
    std::vector<int32_t> generated_;  // current segment's output
    std::vector<std::string> texts_;
    AedResult result_;
};

}  // namespace nemo_speech::asr
