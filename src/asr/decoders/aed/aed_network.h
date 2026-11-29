// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Canary (attention encoder-decoder) network: the FastConformer encoder and the Transformer
// decoder over per-slot K/V ring caches (src/batching/slot_ring_cache.h), in two Sessions. The
// encoder Session holds the encoder, the projection and every decoder layer's cross-attention K/V
// projections, and writes a segment's cross K/V into the decoder Session's cross arena (imported);
// the decoder Session holds the rest. With encoder_stream the encoder Session runs on its own GPU
// backend (stream), so a thread can encode while another runs decoder steps.
//
// A slot holds a request's encoder memory (cross arena); a decode seat holds a decoding row's
// self-attention cache. There may be fewer seats than slots: a segment is then encoded ahead into
// its slot while it waits, and takes a free seat at its first step.
//
// Graphs:
//   encode   one segment's mel -> encoder -> each decoder layer's cross-attention K/V, written
//            into the segment's slot (its rows of the cross arena). Optionally returns the encoder
//            output (debug / parity).
//   step     one decoder step for up to step_lanes rows, each on its own slot: token + position
//            embedding, pre-LN self-attention over the slot's ring cache (the new K/V appended in
//            place), cross-attention over the slot's encoder memory, FFN, final LayerNorm, the
//            output projection and argmax. The logits variant also returns [vocab, lanes].
//   batch    a padded batch of mels through the encoder only (masks keep every row equal to its
//            unpadded run; diagnostics).
//
// A step always runs step_lanes lanes (padding lanes use the reserved dummy slot) so a row's
// arithmetic never depends on which or how many other rows share the step: serial, static and
// in-flight batching produce the same tokens. Networks of different lane counts pick different
// matmul kernels and may differ by rounding.
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "batching/slot_pool.h"
#include "batching/slot_ring_cache.h"
#include "fastconformer.h"
#include "runtime.h"

namespace nemo_speech::asr {

struct AedConfig {
    std::string prompt_format;  // "canary" | "canary2"
    int vocab_size = 0;
    int bos_id = 0;
    int eos_id = 0;
    int pad_id = 0;
    int nospeech_id = 0;
    int max_generation_delta = 50;
    bool proj_linear = false;
    std::vector<std::string> languages;
    int n_layers = 0;
    int hidden = 0;
    int inner = 0;
    int n_heads = 0;
    int max_seq = 0;
    // tokenizer
    std::vector<std::string> tok_langs;
    std::vector<int32_t> tok_offsets;
};

AedConfig load_aed_config(const ggml_runtime::GGUFLoader& loader);

class AedNetwork {
   public:
    struct Options {
        int slots = 1;  // request slots (each holds a segment's encoder memory)
        // Rows decoding at once (self-attention caches); 0 = slots. With fewer seats than slots,
        // segments are encoded ahead into their slots and take a seat at their first step.
        int decode_seats = 0;
        int step_lanes = 8;      // lanes of every step graph
        int max_enc_frames = 0;  // encoder frames a segment may have (cross capacity - 1)
        int threads = 4;
        // Full-FP32 products (no TF32 tensor cores) for every F32-weight matmul: the f32
        // (parity) models.
        bool fp32_math = false;
        // Encode several segments as one padded batch. Their tokens equal per-segment encoding
        // only with fp32_math (other products pick kernels by batch shape).
        bool batch_encoder = false;
        // Run the encoder Session on its own GPU backend (CUDA stream); ignored on CPU.
        bool encoder_stream = false;
        // Segments per batched encoder pass (0 = all of a prefill in one pass).
        int max_encode_batch = 0;
    };

    AedNetwork(
        ggml_runtime::BackendManager& bm, ggml_runtime::GGUFLoader* loader,
        const EncoderConfig& enc, const AedConfig& cfg, const Options& options);
    ~AedNetwork();

    AedNetwork(const AedNetwork&) = delete;
    AedNetwork& operator=(const AedNetwork&) = delete;

    int slots() const { return options_.slots; }
    int decodeSeats() const { return options_.decode_seats; }
    int stepLanes() const { return options_.step_lanes; }
    int maxEncFrames() const { return options_.max_enc_frames; }
    const AedConfig& config() const { return cfg_; }

    // Encode one segment (mel frame-major [n_frames][feat_in]) into `slot`'s cross memory and
    // reset the slot's self-attention cache. Returns the encoder frame count (0 on failure: too
    // long for the cross capacity). enc_out (optional) receives the encoder output [T][d_model].
    int encodeIntoSlot(int slot, const float* mel, int n_frames, std::vector<float>* enc_out);

    // Encoder only, one segment of any length (diagnostics). Returns the frame count.
    int encode(const float* mel, int n_frames, std::vector<float>& enc_out);
    // Whether prefill encodes several segments with encodeBatchIntoSlots.
    bool batchesEncoder() const { return options_.batch_encoder; }
    // Whether the encoder runs on its own stream (encodeSlots may then overlap step()).
    bool encoderStream() const { return enc_bm_ != nullptr; }
    // Encode segments into their slots' cross memory (batched when batchesEncoder(), in passes of
    // at most max_encode_batch segments; else one at a time) and wait for the GPU, without touching
    // any slot bookkeeping: with encoderStream() it may run on another thread than step(), one call
    // at a time. n_enc[i] receives segment i's encoder frames (0 = too long). commitEncoded() then
    // publishes each slot on the step thread.
    void encodeSlots(
        const std::vector<int>& slots, const std::vector<const float*>& mels,
        const std::vector<int>& n_frames, std::vector<int>& n_enc);
    // The slot holds a freshly encoded segment of `frames` encoder frames (step thread).
    void commitEncoded(int slot, int frames);
    // Encode several segments as one padded batch into their slots (encodeIntoSlot for each,
    // batched). n_enc receives each segment's encoder frames; false when one does not fit.
    bool encodeBatchIntoSlots(
        const std::vector<int>& slots, const std::vector<const float*>& mels,
        const std::vector<int>& n_frames, std::vector<int>& n_enc);
    // Encoder only, on a padded batch of segments (frame-major mels). enc_out[i] is [T_i][d_model].
    void encodeBatch(
        const std::vector<const float*>& mels, const std::vector<int>& n_frames,
        std::vector<std::vector<float>>& enc_out);

    struct StepRow {
        int slot = -1;
        int token = 0;
        bool logits = false;
    };
    // One decoder step for `rows` (distinct slots), run step_lanes rows per graph. ids[i] is row
    // i's argmax; logits (optional) gets [vocab] per row that asked for it. False on failure.
    bool step(
        const std::vector<StepRow>& rows, std::vector<int32_t>& ids,
        std::vector<std::vector<float>>* logits);

    // Decoder rows the slot has seen (its next position).
    int slotPosition(int slot) const;
    // Encoder frames in the slot's cross memory (0 before its segment is encoded).
    int slotEncoderFrames(int slot) const;
    void releaseSlot(int slot);
    // Free the slot's decode seat (its segment ended); its encoder memory stays.
    void releaseSeat(int slot);

    std::vector<ggml_runtime::Session*> sessions() const;

   private:
    class Root;
    enum class Part { Encoder, Decoder };
    // The encoder graphs without slot bookkeeping (encodeIntoSlot / encodeBatchIntoSlots commit).
    int runEncodeIntoSlot(int slot, const float* mel, int n_frames, std::vector<float>* enc_out);
    bool runEncodeBatchIntoSlots(
        const std::vector<int>& slots, const std::vector<const float*>& mels,
        const std::vector<int>& n_frames, std::vector<int>& n_enc);
    void syncEncoder();
    // Host inputs of a padded, masked encoder batch.
    struct BatchInputs {
        int B = 0, Tm = 0, T1 = 0, T2 = 0, T3 = 0;
        std::vector<float> feats, m1, m2, attn, valid;
        std::vector<int> t_out;
        std::vector<ggml_runtime::Session::Input> inputs(
            const char* features_name, int feat_in) const;
    };
    BatchInputs batchInputs(
        const std::vector<const float*>& mels, const std::vector<int>& n_frames) const;
    bool stepChunk(
        const StepRow* rows, int n, int32_t* ids, std::vector<std::vector<float>>* logits,
        size_t logit_base);
    // The slot's decode seat, taking a free one at its first step (-1 when none is free).
    int seatFor(int slot);

    ggml_runtime::BackendManager& bm_;
    EncoderConfig enc_cfg_;
    AedConfig cfg_;
    Options options_;
    int cross_capacity_ = 0;
    std::unique_ptr<batching::SlotRingCache> self_;  // self-attention, per decode seat
    // Encoder memory, per slot: the encoder graph writes a segment's cross K/V in place
    // (SlotRingCache::setFilled), and the steps read it with the same cached-attention op.
    std::unique_ptr<batching::SlotRingCache> cross_;
    std::vector<int> seat_of_;  // slot -> seat (-1 = none)
    batching::SlotPool seats_{0};
    std::unique_ptr<FastConformerEncoder> encoder_;
    std::unique_ptr<Root> dec_root_, enc_root_;
    std::unique_ptr<ggml_runtime::Session> session_;        // decoder
    std::unique_ptr<ggml_runtime::BackendManager> enc_bm_;  // the encoder's own backend (stream)
    std::unique_ptr<ggml_runtime::Session> enc_session_;
    // host staging
    std::vector<int32_t> tokens_, positions_, lane_slots_, cross_lanes_, self_meta_, cross_meta_;
    std::vector<float> cross_mask_, logits_;
};

}  // namespace nemo_speech::asr
