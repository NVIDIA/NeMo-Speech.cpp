// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "aed_batch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <thread>

#include "nvtx_utils.h"

namespace nemo_speech::asr {

bool
AedBatchBackend::prefill(int slot, const AedRowInput& row, AedRowOutput& out) {
    std::vector<AedRowOutput> outs;
    std::vector<char> ok;
    prefillBatch({slot}, {&row}, outs, ok);
    if (ok.empty() || !ok[0])
        return false;
    out = std::move(outs[0]);
    return true;
}

void
AedBatchBackend::prefillBatch(
    const std::vector<int>& slots, const std::vector<const AedRowInput*>& rows,
    std::vector<AedRowOutput>& out, std::vector<char>& ok) {
    const ggml_nvtx::range nvtx_range("canary_prefill");
    out.assign(rows.size(), AedRowOutput{});
    ok.assign(rows.size(), 0);
    // With FP32 math, several segments are encoded as one padded, masked batch (the masks keep
    // each row equal to its unpadded run up to rounding); otherwise each runs unpadded.
    std::vector<std::vector<float>> mels(rows.size());
    std::vector<int> n_frames(rows.size(), 0);
    auto mel = [&](size_t i) {
        const AedRowInput& r = *rows[i];
        if (r.pcm && r.n_samples > 0) {
            fe_.compute(r.pcm, r.n_samples, mels[i], n_frames[i]);
        }
    };
    {
        // the CPU mel (a few ms per segment) of each row on its own thread
        std::vector<std::thread> workers;
        for (size_t i = 1; i < rows.size(); ++i) workers.emplace_back(mel, i);
        if (!rows.empty()) {
            mel(0);
        }
        for (auto& w : workers) w.join();
    }
    std::vector<size_t> enc_index;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (n_frames[i] > 0) {
            enc_index.push_back(i);
        }
    }
    std::vector<int> n_enc(rows.size(), 0);
    if (enc_index.size() > 1 && net_.batchesEncoder()) {
        std::vector<int> enc_slots;
        std::vector<const float*> enc_mels;
        std::vector<int> enc_frames, enc_out;
        for (size_t i : enc_index) {
            enc_slots.push_back(slots[i]);
            enc_mels.push_back(mels[i].data());
            enc_frames.push_back(n_frames[i]);
        }
        if (net_.encodeBatchIntoSlots(enc_slots, enc_mels, enc_frames, enc_out)) {
            for (size_t k = 0; k < enc_index.size(); ++k) n_enc[enc_index[k]] = enc_out[k];
            enc_index.clear();
        }
    }
    for (size_t i : enc_index) {  // one segment, or a batch with a segment too long
        n_enc[i] = net_.encodeIntoSlot(slots[i], mels[i].data(), n_frames[i], nullptr);
    }
    std::vector<AedNetwork::StepRow> step_rows;
    std::vector<size_t> step_index;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (n_enc[i] <= 0) {
            continue;
        }
        out[i].n_enc = n_enc[i];
        step_rows.push_back({slots[i], rows[i]->token, rows[i]->want_logits});
        step_index.push_back(i);
    }
    if (step_rows.empty()) {
        return;
    }
    std::vector<int32_t> ids;
    std::vector<std::vector<float>> logits;
    if (!net_.step(step_rows, ids, &logits)) {
        return;
    }
    for (size_t k = 0; k < step_rows.size(); ++k) {
        const size_t i = step_index[k];
        out[i].id = ids[k];
        out[i].logits = std::move(logits[k]);
        ok[i] = 1;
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
