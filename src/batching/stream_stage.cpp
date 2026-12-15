// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "stream_stage.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

#include "exception_guard.h"
#include "nvtx_utils.h"

namespace nemo_speech::batching {

namespace {
enum ItemKind { kFrame = 0, kSegment = 1, kEnd = 2 };
}  // namespace

struct StreamStage::Item {
    int kind = kFrame;
    std::vector<float> frame;
};

class StreamStage::Stream {
   public:
    Stream(int slot, StreamSink* sink) : slot(slot), sink(sink) {}
    const int slot;
    StreamSink* const sink;
    std::deque<Item> q;  // StreamStage::mutex_
    // stage thread only
    bool first_out = false;  // its first decode is done
    int decodes = 0;
    std::atomic<bool> cancelled{false};
};

StreamStage::StreamStage(ICodecBackend& codec, const StreamStageConfig& config)
    : codec_(codec), config_(config) {
    config_.min_batch = std::clamp(config_.min_batch, 1, codec_.maxFrames());
    config_.first_frames = std::clamp(config_.first_frames, 1, codec_.maxFrames());
    config_.ramp_frames = std::clamp(config_.ramp_frames, 0, config_.min_batch);
    thread_ = std::thread(&StreamStage::loop, this);
}

StreamStage::~StreamStage() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}

std::shared_ptr<StreamStage::Stream>
StreamStage::open(int slot, StreamSink* sink) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (broken_) {
        std::rethrow_exception(broken_);
    }
    if (stop_) {
        throw std::runtime_error("the stream stage stopped");
    }
    auto s = std::make_shared<Stream>(slot, sink);
    streams_.push_back(s);
    return s;
}

void
StreamStage::beginSegment(Stream& s) {
    std::lock_guard<std::mutex> lock(mutex_);
    s.q.push_back({kSegment, {}});  // the segment's frames (and notify()) follow
}

void
StreamStage::push(Stream& s, const float* frame) {
    const int dim = codec_.frameDim();
    std::lock_guard<std::mutex> lock(mutex_);
    s.q.push_back({kFrame, std::vector<float>(frame, frame + dim)});
}

void
StreamStage::push(std::vector<Frame>& frames) {
    if (frames.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (Frame& f : frames) f.stream->q.push_back({kFrame, std::move(f.data)});
    }
    frames.clear();
    cv_.notify_one();
}

void
StreamStage::close(Stream& s, bool cancel) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (cancel) {
            s.cancelled = true;
        }
        s.q.push_back({kEnd, {}});
    }
    cv_.notify_one();
}

void
StreamStage::notify() {
    cv_.notify_one();
}

void
StreamStage::failAll(std::exception_ptr e) {
    std::vector<std::shared_ptr<Stream>> streams;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!broken_) {
            broken_ = e;
        }
        streams.swap(streams_);
    }
    for (const auto& s : streams) {
        detail::guarded_call("stream stage", "notify stream end", [&] { s->sink->ended(e); });
    }
}

void
StreamStage::loop() {
    std::vector<int> slots, take, resets;
    std::vector<float> in, out;
    std::vector<std::shared_ptr<Stream>> batch, ended;
    try {
        const int dim = codec_.frameDim();
        const size_t fs = static_cast<size_t>(codec_.frameSamples());
        const size_t max_frames = static_cast<size_t>(codec_.maxFrames());
        const size_t min_batch = static_cast<size_t>(config_.min_batch);
        // Frames at the front of a stream's queue (before any marker).
        auto avail = [](const Stream& s) {
            size_t n = 0;
            while (n < s.q.size() && s.q[n].kind == kFrame) ++n;
            return n;
        };
        // A stream can decode: its first output is pending, enough frames are queued, or a marker
        // (segment end) follows them.
        auto ready = [&](const Stream& s) {
            const size_t n = avail(s);
            if (n == 0)
                return false;
            if (s.cancelled.load())
                return true;
            if (!s.first_out)  // a short segment (marker behind) goes with what it has
                return n >= static_cast<size_t>(config_.first_frames) || n < s.q.size();
            const size_t need = s.decodes == 1 && config_.ramp_frames > 0
                                    ? static_cast<size_t>(config_.ramp_frames)
                                    : min_batch;
            return n >= need || n < s.q.size();
        };
        // In the ramp: first output delivered, second decode pending, its ramp frames queued.
        auto ramping = [&](const Stream& s) {
            return config_.ramp_frames > 0 && s.first_out && s.decodes == 1 &&
                   avail(s) >= static_cast<size_t>(config_.ramp_frames);
        };
        // A residue: a segment's last frames (fewer than a full decode, a marker behind them).
        auto residue = [&](const Stream& s) {
            const size_t n = avail(s);
            return n > 0 && n < s.q.size() && n < min_batch && s.first_out;
        };
        auto has_work = [&] {
            for (const auto& s : streams_) {
                if (!s->q.empty() && (s->q.front().kind != kFrame || ready(*s)))
                    return true;
            }
            return false;
        };
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            cv_.wait(lock, [&] { return stop_ || has_work(); });
            if (stop_) {
                throw std::runtime_error("the stream stage stopped");
            }
            // Markers at the front of each queue.
            resets.clear();
            ended.clear();
            for (size_t i = 0; i < streams_.size();) {
                Stream& s = *streams_[i];
                bool end = false;
                while (!s.q.empty() && s.q.front().kind != kFrame) {
                    const int kind = s.q.front().kind;
                    s.q.pop_front();
                    if (kind == kSegment) {
                        resets.push_back(s.slot);
                    } else {
                        end = true;
                        break;
                    }
                }
                if (end) {
                    ended.push_back(streams_[i]);
                    streams_.erase(streams_.begin() + static_cast<std::ptrdiff_t>(i));
                    continue;
                }
                ++i;
            }
            for (const auto& s : streams_) {
                if (s->cancelled.load()) {  // a cancelled stream's frames are dropped
                    while (!s->q.empty() && s->q.front().kind == kFrame) s->q.pop_front();
                }
            }
            // One decode (see the header for the policy).
            batch.clear();
            size_t frames = 0;
            for (const auto& s : streams_) {
                if (ready(*s) && !s->first_out)
                    batch.push_back(s);
            }
            if (!batch.empty()) {
                frames = static_cast<size_t>(config_.first_frames);
            } else if (std::any_of(streams_.begin(), streams_.end(), [&](const auto& s) {
                           return ramping(*s);
                       })) {
                frames = static_cast<size_t>(config_.ramp_frames);
                for (const auto& s : streams_) {
                    if (ramping(*s))
                        batch.push_back(s);
                }
            } else {
                size_t most = 0;
                for (const auto& s : streams_) {
                    if (ready(*s))
                        most = std::max(most, avail(*s));
                }
                if (most > 0) {
                    frames = 1;
                    while (frames * 2 <= std::min(most, max_frames)) frames *= 2;
                    for (const auto& s : streams_) {
                        if (ready(*s) && avail(*s) >= frames)
                            batch.push_back(s);
                    }
                    if (config_.pad_residues) {
                        // Residues join this decode, padded: the codec state is reset at the
                        // marker behind them and decoding is causal, so the padding frames only
                        // produce output that is dropped.
                        for (const auto& s : streams_) {
                            if (ready(*s) && avail(*s) < frames && residue(*s))
                                batch.push_back(s);
                        }
                    }
                }
            }
            take.clear();
            slots.clear();
            in.resize(batch.size() * frames * static_cast<size_t>(dim));
            for (size_t b = 0; b < batch.size(); ++b) {
                Stream& s = *batch[b];
                take.push_back(static_cast<int>(std::min(frames, avail(s))));
                slots.push_back(s.slot);
                for (size_t f = 0; f < frames; ++f) {
                    float* dst = in.data() + (b * frames + f) * static_cast<size_t>(dim);
                    if (static_cast<int>(f) >= take[b]) {  // padding: repeat the last real frame
                        std::copy_n(dst - dim, dim, dst);
                        continue;
                    }
                    const std::vector<float>& src = s.q.front().frame;
                    std::copy(src.begin(), src.end(), dst);
                    s.q.pop_front();
                }
            }
            lock.unlock();
            for (int slot : resets) codec_.reset(slot);
            for (const auto& s : ended) {
                detail::guarded_call(
                    "stream stage", "notify stream end", [&] { s->sink->ended(nullptr); });
            }
            ended.clear();
            if (!batch.empty()) {
                out.resize(batch.size() * frames * fs);
                const auto t0 = std::chrono::steady_clock::now();
                {
                    const ggml_nvtx::range nvtx_range("stream_stage_decode");
                    codec_.decode(
                        static_cast<int>(batch.size()), slots.data(), in.data(),
                        static_cast<int>(frames), out.data());
                }
                const double share =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count() /
                    static_cast<double>(batch.size());
                for (size_t b = 0; b < batch.size(); ++b) {
                    Stream& s = *batch[b];
                    const float* p = out.data() + b * frames * fs;
                    s.first_out = true;
                    ++s.decodes;
                    s.sink->output(
                        std::vector<float>(p, p + static_cast<size_t>(take[b]) * fs), take[b],
                        share);
                }
            }
            lock.lock();
        }
    }
    catch (...) {
        const auto error = std::current_exception();
        failAll(error);
        for (const auto& s : ended) {
            detail::guarded_call(
                "stream stage", "notify stream end", [&] { s->sink->ended(error); });
        }
    }
}

}  // namespace nemo_speech::batching
