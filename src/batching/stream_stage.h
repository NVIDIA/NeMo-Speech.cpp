// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A batched streaming stage after the decoder steps, e.g. the audio codec of a TTS model: streams
// push the frames their steps produce (latents, codes), and one thread decodes the frames of many
// streams per call into each stream's output (PCM), which it hands to the stream's sink.
//
// Readiness policy (per call, one frame count for every stream of the call):
//   1. streams without output yet: `first_frames` frames each (time to first audio);
//   2. else streams due their second decode: `ramp_frames` frames (its output must arrive before
//      the first one has played out);
//   3. else the largest power of two (<= the codec's max frames) that a ready stream has queued,
//      for every ready stream with at least that many; a stream is ready with `min_batch` frames
//      queued, or with fewer when its segment ended behind them (a residue). With pad_residues
//      the residues join that call, padded (their padded output is dropped).
// A stream's segment markers reset its codec state (slot) before its next frames.
//
// Thread safety: open / beginSegment / push / close / notify may be called from any thread; the
// sink is called on the stage's thread, outside the stage's lock.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace nemo_speech::batching {

// The model side of a stream stage.
class ICodecBackend {
   public:
    virtual ~ICodecBackend() = default;
    virtual int frameDim() const = 0;      // floats per input frame
    virtual int frameSamples() const = 0;  // output floats per frame
    virtual int maxFrames() const = 0;     // frames per stream in one decode
    // A segment starts on `slot`: clear its streaming state.
    virtual void reset(int slot) = 0;
    // Decode `frames` frames of n streams: in [n][frames][frameDim], out [n][frames *
    // frameSamples].
    virtual void decode(int n, const int* slots, const float* in, int frames, float* out) = 0;
};

// Where a stream's output goes (called on the stage's thread).
class StreamSink {
   public:
    virtual ~StreamSink() = default;
    // `out` holds the output of `frames` frames; `decode_ms` is this stream's share of the call.
    virtual void output(std::vector<float>&& out, int frames, double decode_ms) = 0;
    // The stream ended after its last output; `error` when the stage failed.
    virtual void ended(std::exception_ptr error) = 0;
};

struct StreamStageConfig {
    int min_batch = 4;     // frames per decode once a stream's output started
    int first_frames = 1;  // frames of a stream's first decode
    int ramp_frames = 2;   // frames of its second decode (0 = min_batch)
    // A segment's last frames (fewer than min_batch, its end behind them): false = decoded with
    // what they have once ready, true = padded into the current decode.
    bool pad_residues = true;
};

class StreamStage {
   public:
    class Stream;

    StreamStage(ICodecBackend& codec, const StreamStageConfig& config);
    ~StreamStage();
    StreamStage(const StreamStage&) = delete;
    StreamStage& operator=(const StreamStage&) = delete;

    // A stream whose codec state lives in `slot` (exclusive until it ended). Throws the stage's
    // error once it failed.
    std::shared_ptr<Stream> open(int slot, StreamSink* sink);
    // A segment starts: the codec state is reset before the stream's next frames (no wake-up: the
    // frames' notify() covers it).
    void beginSegment(Stream& s);
    // One frame of the stream (frameDim floats, copied). Call notify() once a batch was pushed.
    void push(Stream& s, const float* frame);
    // Frames of several streams under one lock (each stream's in order), then notify.
    struct Frame {
        std::shared_ptr<Stream> stream;  // kept alive until pushed (its request may be gone)
        std::vector<float> data;         // frameDim floats
    };
    void push(std::vector<Frame>& frames);
    // No more frames: the sink's ended() follows the stream's last output. With cancel, the frames
    // still queued are dropped.
    void close(Stream& s, bool cancel = false);
    // Wake the stage after frames were pushed.
    void notify();

   private:
    struct Item;
    void loop();
    void failAll(std::exception_ptr e);

    ICodecBackend& codec_;
    StreamStageConfig config_;
    std::mutex mutex_;  // guards the streams and their queues
    std::condition_variable cv_;
    std::vector<std::shared_ptr<Stream>> streams_;
    bool stop_ = false;
    std::exception_ptr broken_;
    std::thread thread_;
};

}  // namespace nemo_speech::batching
