// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ggml-backend.h"

namespace nemo_speech::tts::nanocodec {

struct NanoCodecHParams {
    int32_t sample_rate = 22050;
    int32_t samples_per_frame = 1024;
    int32_t num_codebooks = 8;
    int32_t codebook_size = 2016;
    int32_t latent_dim = 32;
    int32_t group_dim = 4;

    std::vector<int32_t> levels = {8, 7, 6, 6};
    std::vector<int32_t> base = {1, 8, 56, 336};
    std::vector<int32_t> scale = {4, 3, 3, 3};
    std::vector<int32_t> offset = {4, 3, 3, 3};
    std::vector<int32_t> up_rates = {8, 8, 4, 2, 2};
    std::vector<int32_t> res_kernels = {3, 7, 11};
    std::vector<int32_t> res_dilations = {1, 3, 5};
};

using NanoCodecFrame = std::array<int32_t, 8>;
using NanoCodecFrames = std::vector<NanoCodecFrame>;

class NanoCodecDecoder;

class NanoCodecModel {
   public:
    NanoCodecModel();
    ~NanoCodecModel();

    NanoCodecModel(NanoCodecModel&& other) noexcept;
    NanoCodecModel& operator=(NanoCodecModel&& other) noexcept;

    NanoCodecModel(const NanoCodecModel&) = delete;
    NanoCodecModel& operator=(const NanoCodecModel&) = delete;

    bool load(const std::string& path, bool force_cpu = false, bool verbose = false);
    void reset();
    bool loaded() const;
    // Whether the decoder runs on an accelerator backend (not the CPU).
    bool onAccelerator() const;
    // A new compute backend on the model's accelerator (its own stream) that can run this model's
    // decode graphs alongside the default one; nullptr on the CPU. The caller frees it.
    ggml_backend_t createComputeBackend() const;

    const NanoCodecHParams& hparams() const;
    int sampleRate() const;
    int samplesPerFrame() const;
    int numCodebooks() const;
    int codebookSize() const;
    int decoderLeftContextFrames() const;
    int64_t decoderLeftContextSamples() const;

   private:
    friend class NanoCodecDecoder;
    friend class NanoCodecBatchDecoder;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Streaming decode of many streams in batched calls (CUDA). Each stream owns a slot of the
// decoder's state (acquire / release). decode() blocks until the decoder's thread has decoded
// that chunk: it takes every chunk waiting at that moment, groups them by frame count and runs
// each group as one batched graph (the batch padded to a power of two with spare slots). A
// stream's audio is the same as NanoCodecDecoder::decodeStream's on its own state with the
// original convolution kernel (NEMO_SPEECH_CONV1D_IMPL=1); by default batched calls pick other
// kernels for the residual layers, which round differently (test_nanocodec_batch_stream).
class NanoCodecBatchDecoder {
   public:
    // streams: slots for concurrent streams; max_batch: streams per batched call.
    NanoCodecBatchDecoder(const NanoCodecModel& model, int streams, int max_batch);
    ~NanoCodecBatchDecoder();
    NanoCodecBatchDecoder(const NanoCodecBatchDecoder&) = delete;
    NanoCodecBatchDecoder& operator=(const NanoCodecBatchDecoder&) = delete;

    bool ok() const;
    // A free slot with cleared state, or -1 when all are taken.
    int acquire();
    void release(int slot);
    bool decode(int slot, const NanoCodecFrames& frames, std::vector<float>& audio);

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class NanoCodecStreamState {
   public:
    NanoCodecStreamState();
    ~NanoCodecStreamState();

    NanoCodecStreamState(NanoCodecStreamState&& other) noexcept;
    NanoCodecStreamState& operator=(NanoCodecStreamState&& other) noexcept;

    NanoCodecStreamState(const NanoCodecStreamState&) = delete;
    NanoCodecStreamState& operator=(const NanoCodecStreamState&) = delete;

    void clear();

   private:
    friend class NanoCodecDecoder;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class NanoCodecStreamGraph {
   public:
    NanoCodecStreamGraph();
    ~NanoCodecStreamGraph();

    NanoCodecStreamGraph(NanoCodecStreamGraph&& other) noexcept;
    NanoCodecStreamGraph& operator=(NanoCodecStreamGraph&& other) noexcept;

    NanoCodecStreamGraph(const NanoCodecStreamGraph&) = delete;
    NanoCodecStreamGraph& operator=(const NanoCodecStreamGraph&) = delete;

    void reset();
    bool initialized() const;
    int chunkFrames() const;

   private:
    friend class NanoCodecDecoder;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class NanoCodecDecoder {
   public:
    explicit NanoCodecDecoder(const NanoCodecModel& model);

    // An optional backend from NanoCodecModel::createComputeBackend lets decodes run in parallel.
    bool decode(
        const NanoCodecFrames& frames, int threads, std::vector<float>& audio,
        ggml_backend_t backend = nullptr) const;
    bool initStreamGraph(
        NanoCodecStreamState& state, int chunk_frames, NanoCodecStreamGraph& graph) const;
    // `backend` (optional, from NanoCodecModel::createComputeBackend) computes the chunk instead
    // of the model's default backend, so decodes on different backends can overlap.
    bool decodeStream(
        NanoCodecStreamState& state, NanoCodecStreamGraph& graph, const NanoCodecFrames& frames,
        int threads, std::vector<float>& audio, ggml_backend_t backend = nullptr) const;
    bool decodeStreamAll(
        const NanoCodecFrames& frames, int chunk_frames, int threads,
        std::vector<float>& audio) const;

   private:
    const NanoCodecModel* model_;
};

// True when every sample is finite (no NaN or infinity).
bool is_finite_audio(const std::vector<float>& audio);

// Codec/decoder GPU fence. MagpieTTS's batched decoder competes with the codec for the GPU: its
// fused kernels are persistent (one block per SM with almost all of its shared memory, so a
// codec kernel cannot share an SM with them and runs only in the gaps between their launches,
// once per kernel of the chunk), and its ggml graphs keep the GPU busy back to back. With the
// fence on, every streamed CUDA decode records an event once its graph is enqueued, and the
// decoder makes its stream wait for those events before each step's GPU work, so queued codec
// chunks run as one burst first. Set by the runtime (tts.codec-fence);
// until then NEMO_SPEECH_TTS_CODEC_FENCE=1 turns it on. Audio is unchanged either way.
void set_codec_fence(bool on);
bool codec_fence_enabled();
// Make `cuda_stream` (a cudaStream_t) wait for every codec decode enqueued so far.
void codec_fence_wait(void* cuda_stream);
// Publish the work enqueued on `cuda_stream` so far to the fence (other side streams, such as
// MagpieTTS's asynchronous prefill, use this too). No effect while the fence is off.
void codec_fence_record(void* cuda_stream);

// Codec hold: while held (MagpieTTS holds it for a prefill pass), streamed codec decodes wait
// before enqueuing new GPU work, so the prefill's long chain of small kernels gets the SMs
// instead of queueing behind dozens of concurrent codec graphs. Work already enqueued runs on.
// Holds nest (a counter). Off unless NEMO_SPEECH_TTS_PREFILL_HOLD_CODEC=1 (no net gain measured).
void codec_hold_begin();
void codec_hold_end();
void codec_hold_wait();  // codec side: returns once no hold is active
struct codec_hold_scope {
    codec_hold_scope() { codec_hold_begin(); }
    ~codec_hold_scope() { codec_hold_end(); }
    codec_hold_scope(const codec_hold_scope&) = delete;
    codec_hold_scope& operator=(const codec_hold_scope&) = delete;
};

}  // namespace nemo_speech::tts::nanocodec
