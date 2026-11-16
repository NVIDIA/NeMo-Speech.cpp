// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Batched Mimi decoder in raw CUDA.
//
// SEANet decoder (fp16 activations, fp32 accumulation): every causal conv is one tensor-core GEMM
// that reads each stream's [history | input] window in place (no concat), with bias, ELU and the
// residual add fused into its epilogue; the transposed convs are a GEMM plus one overlap-add
// pass; the last conv (one output channel) is a direct kernel. Each output sample is computed by
// the same code in the same order whatever the batch.
//
// Transformer (optional, see create()): input projection and upsample, then per layer LayerNorm,
// TF32 cuBLAS GEMMs (layer scales folded into the output and FF2 weights, which accumulate into
// the residual stream), RoPE fused with the write of K/V into a per-slot F16 ring, and a windowed
// tensor-core attention kernel that reads each stream's ring in place. Without it, run() takes
// the ggml transformer's output, and fill_mask() builds that graph's attention mask.
#pragma once

#include <cstdint>
#include <memory>

namespace nemo_speech::tts::phonon {

class Model;

class MimiSeanetCuda {
   public:
    virtual ~MimiSeanetCuda() = default;
    // nullptr if the model's decoder layout is not supported.
    // With `transformer`, the Mimi transformer (input projection, upsample, windowed attention
    // over a per-slot F16 KV ring) also runs here: see decode().
    static std::unique_ptr<MimiSeanetCuda> create(
        const Model& model, int n_slots, int max_steps, bool transformer);
    virtual void reset(int slot) = 0;
    virtual void reset_all() = 0;
    // x: device F32 [C, n * steps] transformer output (stream-major); writes n * steps * stride
    // PCM samples (stream-major) to pcm (host).
    virtual void run(int n, const int* slots, const float* x, int steps, float* pcm) = 0;
    // True when created with the transformer: decode() then runs the whole Mimi decoder.
    virtual bool has_transformer() const = 0;
    // latents: host [n, frames, ldim] (stream-major); done[b]: steps stream b decoded before this
    // call (0 after reset). Writes n * frames * frame_samples PCM samples (host), stream-major.
    virtual void decode(
        int n, const int* slots, const float* latents, int frames, const int64_t* done,
        float* pcm) = 0;
    // Window mask F16 [ring, steps, 1, B] (device): stream b has done[b] steps before this call and
    // writes the next `steps` into ring slots (done + t) % ring; query q sees key steps in
    // [q - ctx, q]. Synchronous.
    virtual void fill_mask(
        void* mask, int ring, int steps, int B, const int64_t* done, int ctx) = 0;
    virtual size_t device_bytes() const = 0;
};

}  // namespace nemo_speech::tts::phonon
