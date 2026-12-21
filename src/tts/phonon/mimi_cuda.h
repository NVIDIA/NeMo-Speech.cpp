// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Batched Mimi SEANet decoder in raw CUDA.
//
// SEANet decoder (fp16 activations, fp32 accumulation): every causal conv is one tensor-core GEMM
// that reads each stream's [history | input] window in place (no concat), with bias, ELU and the
// residual add fused into its epilogue; the transposed convs are a GEMM plus one overlap-add
// pass; the last conv (one output channel) is a direct kernel. Each output sample is computed by
// the same code in the same order whatever the batch.
//
// The Mimi transformer runs as a ggml graph: run() takes its output, and fill_mask() builds that
// graph's attention mask when it does not use the windowed attention op.
#pragma once

#include <cstdint>
#include <memory>

namespace nemo_speech::tts::phonon {

class Model;

class MimiSeanetCuda {
   public:
    virtual ~MimiSeanetCuda() = default;
    // nullptr if the model's decoder layout is not supported.
    static std::unique_ptr<MimiSeanetCuda> create(const Model& model, int n_slots, int max_steps);
    virtual void reset(int slot) = 0;
    virtual void reset_all() = 0;
    // x: device F32 [C, n * steps] transformer output (stream-major); writes n * steps * stride
    // PCM samples (stream-major) to pcm (host).
    virtual void run(int n, const int* slots, const float* x, int steps, float* pcm) = 0;
    // Window mask F16 [ring, steps, 1, B] (device): stream b has done[b] steps before this call and
    // writes the next `steps` into ring slots (done + t) % ring; query q sees key steps in
    // [q - ctx, q]. Synchronous.
    virtual void fill_mask(
        void* mask, int ring, int steps, int B, const int64_t* done, int ctx) = 0;
    virtual size_t device_bytes() const = 0;
};

}  // namespace nemo_speech::tts::phonon
