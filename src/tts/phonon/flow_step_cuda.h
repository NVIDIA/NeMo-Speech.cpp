// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// CUDA fast path for the Phonon flow-LM sampling step. The ggml step graph is ~180 small kernels
// per frame (layer norms, GEMVs with activation quantization, broadcasts); this replaces it with
// ~8 fused kernels per transformer layer plus the flow head, captured once into a CUDA graph:
// GEMVs read q8_0/f16/f32 weights straight from the ggml buffers with layer-norm/modulate
// prologues and bias/residual/activation/gate epilogues, and a per-head attention kernel applies
// RoPE, appends this frame's K/V to the same f16 cache the ggml prefill fills, and attends over
// rows [0, pos]. Per step: one graph launch, one synchronization.
#pragma once

#include <ggml.h>

#include <memory>
#include <vector>

namespace nemo_speech::tts::phonon {

class Model;

class CudaFlowStep {
   public:
    virtual ~CudaFlowStep() = default;
    // Same contract as FlowLm::step: KV holds rows [0, pos); writes latent [ldim] and returns the
    // raw EOS logit. The previous latent lives in `prev` (shared with the ggml path).
    virtual float step(int pos, const float* noise, float* latent) = 0;
    // Pipelined form: queue a step (conditioned on the latent of the previous queued step, which
    // stays on the device) and later collect results in submission order. At most slots() steps
    // may be outstanding.
    virtual int slots() const = 0;
    virtual void submit(int pos, const float* noise) = 0;
    virtual float collect(float* latent) = 0;
};

// nullptr when CUDA is unavailable, the model is not on a CUDA backend, or a weight/cache type is
// not supported by the fused kernels.
std::unique_ptr<CudaFlowStep> make_cuda_flow_step(
    const Model& model, ggml_tensor* prev, const std::vector<ggml_tensor*>& k,
    const std::vector<ggml_tensor*>& v, int capacity);

}  // namespace nemo_speech::tts::phonon
