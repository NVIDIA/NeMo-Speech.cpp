// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "aed_batch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <thread>

#include "nvtx_utils.h"

namespace nemo_speech::asr {

AedBatchBackend::~AedBatchBackend() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stopping_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}

bool
AedBatchBackend::prefill(int slot, const AedRowInput& row, AedRowOutput& out) {
    std::vector<AedRowOutput> outs;
    std::vector<char> ok;
    prefillBatch({slot}, {&row}, outs, ok);
    if (prefillsAsync()) {
        std::vector<int> slots;
        while (slots.empty()) collectPrefills(slots, outs, ok, true);
    }
    if (ok.empty() || !ok[0])
        return false;
    out = std::move(outs[0]);
    return true;
}

void
AedBatchBackend::encode(const Job& job, std::vector<int>& n_enc) {
    const ggml_nvtx::range nvtx_range("canary_prefill");
    const size_t n = job.slots.size();
    n_enc.assign(n, 0);
    std::vector<std::vector<float>> mels(n);
    std::vector<int> n_frames(n, 0);
    auto mel = [&](size_t i) {
        if (job.pcm[i] && job.n_samples[i] > 0) {
            fe_.compute(job.pcm[i], job.n_samples[i], mels[i], n_frames[i]);
        }
    };
    {
        // the CPU mel (a few ms per segment) of each row on its own thread
        std::vector<std::thread> workers;
        for (size_t i = 1; i < n; ++i) workers.emplace_back(mel, i);
        if (n > 0) {
            mel(0);
        }
        for (auto& w : workers) w.join();
    }
    std::vector<size_t> index;
    std::vector<int> slots, frames, enc;
    std::vector<const float*> ptrs;
    for (size_t i = 0; i < n; ++i) {
        if (n_frames[i] > 0) {
            index.push_back(i);
            slots.push_back(job.slots[i]);
            ptrs.push_back(mels[i].data());
            frames.push_back(n_frames[i]);
        }
    }
    // With FP32 math (or without exact batching), several segments are encoded as one padded,
    // masked batch (the masks keep each row equal to its unpadded run up to rounding); otherwise
    // each runs unpadded.
    net_.encodeSlots(slots, ptrs, frames, enc);
    for (size_t k = 0; k < index.size(); ++k) n_enc[index[k]] = enc[k];
}

void
AedBatchBackend::prefillBatch(
    const std::vector<int>& slots, const std::vector<const AedRowInput*>& rows,
    std::vector<AedRowOutput>& out, std::vector<char>& ok) {
    Job job;
    job.slots = slots;
    for (const AedRowInput* r : rows) {
        job.pcm.push_back(r->pcm);
        job.n_samples.push_back(r->n_samples);
    }
    out.assign(rows.size(), AedRowOutput{});
    ok.assign(rows.size(), 0);
    if (prefillsAsync()) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (!thread_.joinable()) {
                thread_ = std::thread(&AedBatchBackend::worker, this);
            }
            jobs_.push_back(std::move(job));
        }
        cv_.notify_all();
        ok.assign(rows.size(), 1);  // started; collectPrefills reports each row
        return;
    }
    std::vector<int> n_enc;
    encode(job, n_enc);
    // The first step joins the next decode step (prefillSteps() is false).
    for (size_t i = 0; i < rows.size(); ++i) {
        if (n_enc[i] > 0) {
            net_.commitEncoded(slots[i], n_enc[i]);
        }
        out[i].n_enc = n_enc[i];
        ok[i] = n_enc[i] > 0 ? 1 : 0;
    }
}

void
AedBatchBackend::worker() {
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
            if (jobs_.empty()) {
                return;
            }
            job = std::move(jobs_.front());
            jobs_.pop_front();
            busy_ = true;
        }
        std::vector<int> n_enc;
        try {
            encode(job, n_enc);
        }
        catch (const std::exception& e) {
            fprintf(stderr, "Canary encoder failed: %s\n", e.what());
            n_enc.assign(job.slots.size(), 0);
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (size_t i = 0; i < job.slots.size(); ++i) encoded_.emplace_back(job.slots[i], n_enc[i]);
            busy_ = false;
        }
        cv_.notify_all();
    }
}

void
AedBatchBackend::collectPrefills(
    std::vector<int>& slots, std::vector<AedRowOutput>& out, std::vector<char>& ok, bool wait) {
    std::vector<std::pair<int, int>> done;
    {
        std::unique_lock<std::mutex> lock(mu_);
        if (wait) {
            cv_.wait(lock, [&] { return !encoded_.empty() || (jobs_.empty() && !busy_); });
        }
        done.swap(encoded_);
    }
    slots.clear();
    out.assign(done.size(), AedRowOutput{});
    ok.assign(done.size(), 0);
    for (size_t i = 0; i < done.size(); ++i) {
        const auto [slot, frames] = done[i];
        slots.push_back(slot);
        if (frames > 0) {
            net_.commitEncoded(slot, frames);
        }
        out[i].n_enc = frames;
        ok[i] = frames > 0 ? 1 : 0;
    }
}

bool
AedBatchBackend::decode(
    const std::vector<int>& slots, const std::vector<const AedRowInput*>& rows,
    std::vector<AedRowOutput>& out) {
    std::vector<AedNetwork::StepRow> step_rows(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        step_rows[i] = {slots[i], rows[i]->token, rows[i]->want_logits};
    }
    std::vector<int32_t> ids;
    std::vector<std::vector<float>> logits;
    if (!net_.step(step_rows, ids, &logits)) {
        return false;
    }
    out.assign(rows.size(), AedRowOutput{});
    for (size_t i = 0; i < rows.size(); ++i) {
        out[i].id = ids[i];
        out[i].logits = std::move(logits[i]);
        out[i].n_enc = net_.slotEncoderFrames(slots[i]);
    }
    return true;
}

AedRequest::AedRequest(
    const float* audio, std::vector<AedSegment> segments, std::vector<int32_t> prompt,
    const AedDecodeLimits& limits, const AedTokenizer& tokenizer, bool timestamps,
    const std::vector<int32_t>* forced_targets)
    : audio_(audio), segments_(std::move(segments)), prompt_(std::move(prompt)), limits_(limits),
      tokenizer_(tokenizer), timestamps_(timestamps) {
    if (forced_targets) {
        forced_ = *forced_targets;
        forcing_ = true;
    }
}

bool
AedRequest::beginSegment() {
    ++segment_;
    if (segment_ >= static_cast<int>(segments_.size()) || prompt_.empty()) {
        return false;
    }
    position_ = 0;
    max_len_ = 0;
    history_ = prompt_;
    generated_.clear();
    return true;
}

AedRequest::Status
AedRequest::prepareStep(AedRowInput& row) {
    const int P = static_cast<int>(prompt_.size());
    if (position_ == 0) {
        const AedSegment& s = segments_[static_cast<size_t>(segment_)];
        row.pcm = audio_ + s.begin;
        row.n_samples = s.end - s.begin;
    }
    if (position_ >= static_cast<int>(history_.size())) {
        return Status::Failed;
    }
    row.token = history_[static_cast<size_t>(position_)];
    row.want_logits = forcing_ && position_ >= P - 1;
    return Status::Continue;
}

AedRequest::Status
AedRequest::applyStep(const AedRowOutput& out) {
    const int P = static_cast<int>(prompt_.size());
    if (position_ == 0) {
        if (out.n_enc <= 0) {
            return Status::Failed;
        }
        max_len_ = std::min(limits_.max_seq, out.n_enc + limits_.max_generation_delta);
    }
    const int fed = position_++;
    if (fed < P - 1) {
        return Status::Continue;  // a prompt token's prediction
    }
    if (forcing_) {
        // teacher forcing: log-probs of this step, then the next target as input
        std::vector<float> lp = out.logits;
        if (!lp.empty()) {
            const float mx = *std::max_element(lp.begin(), lp.end());
            double sum = 0.0;
            for (float v : lp) sum += std::exp(static_cast<double>(v) - mx);
            const float lse = mx + static_cast<float>(std::log(sum));
            for (float& v : lp) v -= lse;
        }
        result_.logits.push_back(std::move(lp));
        const size_t k = static_cast<size_t>(fed - (P - 1));
        if (k + 1 >= forced_.size()) {
            return Status::EndSegment;
        }
        history_.push_back(forced_[k]);
        return Status::Continue;
    }
    const int32_t token = out.id;
    if (token == limits_.eos_id || token == limits_.pad_id) {
        return Status::EndSegment;
    }
    generated_.push_back(token);
    history_.push_back(token);
    if (fed + 1 >= max_len_) {
        return Status::EndSegment;  // NeMo's length cap: no position left to feed
    }
    return Status::Continue;
}

bool
AedRequest::endSegment(bool& more) {
    const AedSegment& s = segments_[static_cast<size_t>(segment_)];
    const double offset = static_cast<double>(s.begin) / limits_.sample_rate;
    std::vector<AedWord> words;
    const std::string text = timestamps_
                                 ? tokenizer_.text_with_timestamps(generated_, limits_.frame_sec, offset, words)
                                 : tokenizer_.text(generated_);
    result_.ids.insert(result_.ids.end(), generated_.begin(), generated_.end());
    result_.words.insert(result_.words.end(), words.begin(), words.end());
    if (!text.empty()) {
        texts_.push_back(text);
    }
    ++result_.segments;
    more = segment_ + 1 < static_cast<int>(segments_.size());
    return true;
}

bool
AedRequest::finish() {
    result_.text.clear();
    for (const std::string& t : texts_) {
        if (!result_.text.empty())
            result_.text += ' ';
        result_.text += t;
    }
    result_.ok = true;
    return true;
}

void
AedRequest::abort() {
    result_.ok = false;
}

}  // namespace nemo_speech::asr
