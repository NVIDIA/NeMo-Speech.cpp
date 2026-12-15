// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The batched streaming stage (a codec after the decoder steps) with a fake codec: every stream's
// output in order, its first decode of first_frames frames, codec state reset at each segment
// start before the segment's frames, end after the last output, and cancellation dropping frames.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "batching/stream_stage.h"

namespace batching = nemo_speech::batching;

namespace {

int failures = 0;

void
expect(bool cond, const std::string& what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// Output = input (one sample per frame); records resets and each call's frame count per slot.
class EchoCodec final : public batching::ICodecBackend {
   public:
    int frameDim() const override { return 1; }
    int frameSamples() const override { return 1; }
    int maxFrames() const override { return 4; }
    void reset(int slot) override {
        if (throw_reset)
            throw std::runtime_error("reset failed");
        std::lock_guard<std::mutex> lock(mu);
        log[slot].push_back(-1);  // marker
    }
    void decode(int n, const int* slots, const float* in, int frames, float* out) override {
        std::lock_guard<std::mutex> lock(mu);
        for (int b = 0; b < n; ++b) {
            calls[slots[b]].push_back(frames);
            for (int f = 0; f < frames; ++f) {
                out[b * frames + f] = in[b * frames + f];
                log[slots[b]].push_back(static_cast<int>(in[b * frames + f]));
            }
        }
    }
    bool throw_reset = false;
    std::mutex mu;
    std::map<int, std::vector<int>> log, calls;
};

class Sink final : public batching::StreamSink {
   public:
    void output(std::vector<float>&& out, int frames, double) override {
        std::lock_guard<std::mutex> lock(mu);
        if (done)
            late = true;
        for (int f = 0; f < frames; ++f)
            got.push_back(static_cast<int>(out[static_cast<size_t>(f)]));
    }
    void ended(std::exception_ptr e) override {
        std::lock_guard<std::mutex> lock(mu);
        done = true;
        error = e != nullptr;
        end_thread = std::this_thread::get_id();
        cv.notify_all();
        if (throw_ended)
            throw std::runtime_error("sink failed");
    }
    bool wait() {
        std::unique_lock<std::mutex> lock(mu);
        return cv.wait_for(lock, std::chrono::seconds(10), [&] { return done; });
    }
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int> got;
    bool done = false, late = false, error = false;
    bool throw_ended = false;
    std::thread::id end_thread;
};

}  // namespace

int
main() {
    EchoCodec codec;
    batching::StreamStageConfig cfg;
    cfg.min_batch = 4;
    cfg.first_frames = 1;
    cfg.ramp_frames = 2;
    cfg.pad_residues = true;
    {
        Sink a, b, c;
        batching::StreamStage stage(codec, cfg);
        auto sa = stage.open(0, &a);
        auto sb = stage.open(1, &b);
        auto sc = stage.open(2, &c);
        // a: two segments (0..6, then 100..102); b: 0..9; c: cancelled after a few frames.
        stage.beginSegment(*sa);
        stage.beginSegment(*sb);
        stage.beginSegment(*sc);
        std::vector<batching::StreamStage::Frame> frames;
        for (int i = 0; i < 10; ++i) {
            if (i < 7)
                frames.push_back({sa, {static_cast<float>(i)}});
            frames.push_back({sb, {static_cast<float>(i)}});
            if (i < 3)
                frames.push_back({sc, {static_cast<float>(i)}});
            if (i % 3 == 2)
                stage.push(frames);
        }
        stage.push(frames);
        stage.beginSegment(*sa);
        for (int i = 100; i < 103; ++i) {
            const float f = static_cast<float>(i);
            stage.push(*sa, &f);
        }
        stage.notify();
        stage.close(*sa);
        stage.close(*sb);
        stage.close(*sc, true);
        if (!a.wait() || !b.wait() || !c.wait()) {
            std::fprintf(stderr, "FAIL: timed out waiting for a stream to finish\n");
            return 1;
        }
        std::vector<int> want_a = {0, 1, 2, 3, 4, 5, 6, 100, 101, 102}, want_b;
        for (int i = 0; i < 10; ++i) want_b.push_back(i);
        expect(a.done && b.done && c.done && !a.error, "every stream ends");
        expect(a.got == want_a, "stream a: every frame once, in order, across segments");
        expect(b.got == want_b, "stream b: every frame once, in order");
        expect(!a.late && !b.late, "no output after the end");
        std::lock_guard<std::mutex> lock(codec.mu);
        expect(
            !codec.calls[0].empty() && codec.calls[0][0] == 1, "first decode: first_frames frames");
        const std::vector<int>& la = codec.log[0];
        const auto second = la.empty() ? la.end() : std::find(la.begin() + 1, la.end(), -1);
        expect(
            !la.empty() && la[0] == -1 && second != la.end() && second + 1 != la.end() &&
                *(second + 1) == 100,
            "codec state reset before each segment's frames");
        for (const auto& [slot, sizes] : codec.calls)
            for (int f : sizes) expect(f == 1 || f == 2 || f == 4, "power-of-two decodes");
    }
    {
        EchoCodec broken;
        broken.throw_reset = true;
        Sink a, b, closed;
        a.throw_ended = true;
        batching::StreamStage stage(broken, cfg);
        auto sa = stage.open(0, &a);
        auto sb = stage.open(1, &b);
        auto sc = stage.open(2, &closed);
        stage.beginSegment(*sc);
        stage.close(*sc);
        if (!a.wait() || !b.wait() || !closed.wait()) {
            std::fprintf(stderr, "FAIL: reset failure did not notify every sink\n");
            return 1;
        }
        expect(a.error && b.error && closed.error, "even detached streams get the reset error");
    }
    {
        Sink sink;
        {
            batching::StreamStage stage(codec, cfg);
            auto stream = stage.open(0, &sink);
        }
        expect(
            sink.done && sink.error && sink.end_thread != std::this_thread::get_id(),
            "shutdown reports terminal failure on the stage thread");
    }
    if (failures) {
        std::fprintf(stderr, "%d stream stage check(s) failed\n", failures);
        return 1;
    }
    std::printf("stream stage OK\n");
    return 0;
}
