// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Per-slot K/V arenas of a batched autoregressive decoder (in-flight and static batching).
//
// Self-attention: one circular cache per lane and layer, a [row_dim * cache_len, lanes, 2] F32
// tensor (plane 0 = K, plane 1 = V), the layout ggml_fused_attn_cached reads and appends to.
// Logical row j of a lane lives at physical (ring_head + j) % cache_len, oldest first; a seeded
// prefill of n rows occupies the last n physical rows with ring_head 0.
// Cross-attention: a slot's encoder memory (MagpieTTS text, Canary audio frames), one
// [cross_dim * cross_capacity, layers, slots] F32 tensor each for K and V; a slot's rows of every
// layer are one block, gathered per step with ggml_get_rows.
//
// Requests join and leave without moving K/V: a step's rows reach their cache through the
// lane_slots / cache_meta / cross_slots inputs built here.
#pragma once

#include <string>
#include <vector>

#include "runtime/ggml/runtime.h"
#include "slot_pool.h"

namespace nemo_speech::batching {

struct SlotKvArenaConfig {
    std::string prefix;      // tensor name prefix, e.g. "magpietts.batch"
    int n_layers = 0;
    int64_t row_dim = 0;     // self-attention K/V row width (heads * head_dim)
    int cache_len = 0;       // self-attention rows per lane
    int64_t cross_dim = 0;   // cross-attention K/V row width (0 = no cross arena)
    int cross_capacity = 0;  // cross rows per slot
    LaneLayout layout;       // arena_slots includes the dummy slot
};

class SlotKvArena {
   public:
    struct SlotState {
        int n_tokens = 0;   // decoder rows so far: the position of the next step
        int ring_head = 0;  // physical row the next step appends at
        int valid = 0;      // cached rows the next step attends
        int cross_len = 0;  // real cross rows
    };

    explicit SlotKvArena(SlotKvArenaConfig config);

    const SlotKvArenaConfig& config() const { return config_; }
    const LaneLayout& layout() const { return config_.layout; }
    int dummySlot() const { return config_.layout.arena_slots - 1; }

    // Declare the arena tensors (from a Module's define_tensors).
    void defineTensors(ggml_runtime::TensorContainer* tc) const;
    // Resolve the allocated tensors (after Session::setup) and reset every slot.
    void bind(ggml_runtime::TensorContainer* tc);
    // Zero the arena tensors (from a Module's set_data).
    void clear(ggml_runtime::TensorContainer* tc) const;

    std::string selfName(int layer) const;
    std::string crossKName() const { return config_.prefix + ".cross_k"; }
    std::string crossVName() const { return config_.prefix + ".cross_v"; }
    ggml_tensor* selfArena(int layer) const { return self_[static_cast<size_t>(layer)]; }
    ggml_tensor* crossK() const { return cross_k_; }
    ggml_tensor* crossV() const { return cross_v_; }

    // Copy n rows of K and V (rows of row_dim floats starting at byte offset src_offset of each
    // source tensor) into the last n physical rows of `lane`'s cache of `layer`.
    void seedLane(int lane, int layer, ggml_tensor* k_src, ggml_tensor* v_src, size_t src_offset, int n);
    // After seeding every layer and lane of a slot: its next step is position n.
    void setSeeded(int slot, int n);
    // Copy len cross rows of `layer` (cross_dim floats each, from byte offset src_offset).
    void copyCross(int slot, int layer, ggml_tensor* k_src, ggml_tensor* v_src, size_t src_offset, int len);
    void setCrossLen(int slot, int len) { state(slot).cross_len = len; }

    SlotState& state(int slot) { return slots_.at(static_cast<size_t>(slot)); }
    const SlotState& state(int slot) const { return slots_.at(static_cast<size_t>(slot)); }
    void release(int slot);
    // One step appended a row to every lane of the slot.
    void advance(int slot);

    // Step inputs for `slots` padded to `bucket` rows with the dummy slot: lane_slots [L],
    // cache_meta [L, 2] (ring heads, then valid lengths) and cross_slots [bucket], L = bucket *
    // lanes per slot, planar by lane kind.
    void stepInputs(
        const std::vector<int>& slots, int bucket, std::vector<int32_t>& lane_slots,
        std::vector<int32_t>& cache_meta, std::vector<int32_t>& cross_slots) const;

    // Graph helper: the cross rows of `layer` for each step row, [cross_dim * capacity, B].
    static ggml_tensor* gatherCross(
        ggml_context* ctx, ggml_tensor* plane, int layer, int64_t row_floats, int arena_slots,
        ggml_tensor* cross_slots);

   private:
    SlotKvArenaConfig config_;
    std::vector<SlotState> slots_;
    std::vector<ggml_tensor*> self_;
    ggml_tensor* cross_k_ = nullptr;
    ggml_tensor* cross_v_ = nullptr;
};

}  // namespace nemo_speech::batching
