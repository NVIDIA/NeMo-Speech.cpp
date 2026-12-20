// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// CUDA fast path for the Phonon flow-LM sampling step. The ggml step graph is ~180 small kernels
// per frame (layer norms, GEMVs with activation quantization, broadcasts); this replaces it with
// ~8 fused kernels per transformer layer plus the flow head, captured once into a CUDA graph:
// GEMVs read q8_0/f16/f32 weights straight from the ggml buffers with layer-norm/modulate
// prologues and bias/residual/activation/gate epilogues, and a per-head attention kernel applies
// RoPE, appends this frame's K/V to the same f16 cache the ggml prefill fills, and attends over
// rows [0, pos]. Per step: one graph launch, one synchronization. One step can serve many
// independent streams (in-flight batching), each with its own KV slot and position.
#pragma once

#include <ggml.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace nemo_speech::tts::phonon {

class Model;

class CudaFlowStep {
   public:
    virtual ~CudaFlowStep() = default;
    // Steps that may be queued ahead of collection, and streams per step.
    virtual int slots() const = 0;
    virtual int max_batch() const = 0;
    virtual int pending() const = 0;
    // Queue one step for n streams: stream b samples KV row pos[b] of cache slot slot[b] (the
    // slot holds rows [0, pos[b])) with the already scaled noise[b * ldim ...], conditioned on the
    // slot's previous latent, which stays on the device. Slots must be distinct within a step.
    virtual void submit(int n, const int* slot, const int* pos, const float* noise) = 0;
    // Results of the oldest queued step, in its stream order: latents [n * ldim] and raw EOS
    // logits [n]. Returns n.
    virtual int collect(float* latents, float* eos) = 0;
    // Start `slot` on a new sequence: KV rows [0, rows) of every layer come from a single-sequence
    // f16 cache (k/v [head_dim, cap, heads] on the same device) and its next step is conditioned
    // on the BOS latent. No queued step may still use `slot`. The copies run right away on a side
    // stream; steps submitted later are ordered after them. rows may be 0 (a checkpoint without a
    // voice prompt). With a per-slot condition tensor (voice-table checkpoints), the slot's input
    // bias becomes voice `voice`'s.
    virtual void start_slot(
        int slot, const std::vector<ggml_tensor*>& k, const std::vector<ggml_tensor*>& v, int rows,
        int voice) = 0;
    // Batched text prefill straight into KV slots (evaluation prototype): sequence s writes KV rows
    // [pos0[s], pos0[s] + n_tok[s]) of slot[s] from tokens[s], attending to the slot's rows
    // [0, pos0[s]) (the voice prefix, already copied by start_slot) and its own earlier rows.
    // Queued on the step stream, so later steps see it. A sequence's KV does not depend on the
    // others.
    virtual bool can_prefill() const { return false; }
    // Runs on its own stream, overlapping queued steps. Returns a ticket. By default steps
    // submitted after the call wait for it on the GPU; in skip mode (PHONON_PF_OVERLAP=skip) they
    // do not, and the caller must leave these streams out of steps until prefill_done(ticket).
    virtual uint64_t prefill(
        int n_seq, const int* slot, const int* pos0, const int* n_tok,
        const int32_t* const* tokens) = 0;
    virtual bool prefill_skip_mode() const { return false; }
    virtual bool prefill_done(uint64_t ticket) {
        (void)ticket;
        return true;
    }
    virtual void prefill_wait(uint64_t ticket) { (void)ticket; }
    // Wait for the last start_slot copies (before overwriting their source).
    virtual void wait_copies() = 0;
    virtual void synchronize() = 0;
    // True once a device failure left the step unusable: every later submit, start_slot and
    // prefill throws (request-local rejections, such as a bad batch size, never set it).
    virtual bool unusable() const { return false; }
    // Testing hook: makes the step unusable as a failed step wait does. Call it only while no
    // other thread uses the step.
    virtual void simulate_failure() {}

    // Single-stream forms (slot 0), the contract of FlowLm::step / submit / collect.
    float step(int pos, const float* noise, float* latent) {
        submit(pos, noise);
        return collect(latent);
    }
    void submit(int pos, const float* noise) {
        const int slot = 0;
        submit(1, &slot, &pos, noise);
    }
    float collect(float* latent) {
        float eos = 0.0f;
        collect(latent, &eos);
        return eos;
    }
};

// nullptr when CUDA is unavailable, the model is not on a CUDA backend, or a weight/cache type is
// not supported by the fused kernels. k/v: per layer [head_dim, capacity, heads, n_slots] f16;
// prev: [ldim, n_slots] f32; cond: [d_model, n_slots] f32 per-slot input bias, or null (the
// model's input bias, for checkpoints with a voice prompt).
std::unique_ptr<CudaFlowStep> make_cuda_flow_step(
    const Model& model, ggml_tensor* prev, ggml_tensor* cond, const std::vector<ggml_tensor*>& k,
    const std::vector<ggml_tensor*>& v, int capacity, int n_slots = 1, int max_batch = 1);

}  // namespace nemo_speech::tts::phonon
