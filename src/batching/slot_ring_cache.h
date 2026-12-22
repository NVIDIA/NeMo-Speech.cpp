// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Per-lane circular K/V caches of a batched autoregressive decoder (in-flight and static
// batching), in the layout fused_attn_cached reads and appends to: one
// [row_dim * cache_len, lanes, 2] F32 tensor per layer (plane 0 = K, plane 1 = V).
//
// Logical row j of a lane lives at physical (ring_head + j) % cache_len, oldest first. A seeded
// prefill of n rows occupies the last n physical rows with ring_head 0; rows written in place by a
// graph (setFilled) occupy physical rows [0, n) with ring_head n.
//
// Requests join and leave without moving K/V: a step's rows reach their lanes through the
// lane_slots / cache_meta inputs built here. The last arena slot is the dummy slot that pads a step
// to its bucket (one valid zero row).
#pragma once

#include <string>
#include <vector>

#include "runtime/ggml/runtime.h"
#include "slot_pool.h"

namespace nemo_speech::batching {

struct SlotRingCacheConfig {
    std::string prefix;  // tensor name prefix, e.g. "aed.self"
    int n_layers = 0;
    int64_t row_dim = 0;  // K/V row width (heads * head_dim)
    int cache_len = 0;    // rows per lane
    LaneLayout layout;    // arena_slots includes the dummy slot
    // When set, seeding copies are queued on this backend's stream instead of blocking: the
    // caller's later work on that stream (decode steps, the next prefill) is ordered after them.
    ggml_backend_t copy_backend = nullptr;
    // Storage type of the arenas (F32, or F16 to halve the attention reads). Seeding converts
    // from the source caches' type on copy_backend.
    ggml_type type = GGML_TYPE_F32;
};

class SlotRingCache {
   public:
    struct SlotState {
        int n_tokens = 0;   // rows the slot has seen: the position of its next step
        int ring_head = 0;  // physical row the next step appends at
        int valid = 0;      // cached rows the next step attends
    };

    explicit SlotRingCache(SlotRingCacheConfig config);

    const SlotRingCacheConfig& config() const { return config_; }
    void setCopyBackend(ggml_backend_t backend) { config_.copy_backend = backend; }
    const LaneLayout& layout() const { return config_.layout; }
    int cacheLen() const { return config_.cache_len; }
    int dummySlot() const { return config_.layout.arena_slots - 1; }

    // Declare the tensors (from a Module's define_tensors).
    void defineTensors(ggml_runtime::TensorContainer* tc) const;
    // Resolve the allocated tensors (after Session::setup) and reset every slot; the dummy slot
    // then pads steps with one valid (zero) row.
    void bind(ggml_runtime::TensorContainer* tc);
    // Zero the tensors (from a Module's set_data).
    void clear(ggml_runtime::TensorContainer* tc) const;

    std::string name(int layer) const;
    ggml_tensor* arena(int layer) const { return arenas_[static_cast<size_t>(layer)]; }

    // Copy n rows of K and V (rows of row_dim floats starting at byte offset src_offset of each
    // source tensor) into the last n physical rows of `lane`'s cache of `layer`.
    void seedLane(
        int lane, int layer, ggml_tensor* k_src, ggml_tensor* v_src, size_t src_offset, int n);
    // After seeding every layer and lane of a slot: its next step is position n.
    void setSeeded(int slot, int n);
    // A graph wrote rows [0, n) of every lane of the slot in place (e.g. an encoder's memory): the
    // next step attends all n, and the row an attention op appends lands at physical row n, past
    // the attended ones.
    void setFilled(int slot, int n);

    const SlotState& state(int slot) const { return slots_.at(static_cast<size_t>(slot)); }
    // The slot's request left; its lanes hold nothing.
    void release(int slot);
    // One step appended a row to every lane of the slot.
    void advance(int slot);

    // Step inputs for `slots` padded to `bucket` rows with the dummy slot: lane_slots [L] and
    // cache_meta [L, 2] (ring heads, then valid lengths), L = bucket * lanes per slot, planar by
    // lane kind.
    void stepInputs(
        const std::vector<int>& slots, int bucket, std::vector<int32_t>& lane_slots,
        std::vector<int32_t>& cache_meta) const;

   private:
    SlotState& mutableState(int slot) { return slots_.at(static_cast<size_t>(slot)); }

    SlotRingCacheConfig config_;
    std::vector<SlotState> slots_;
    std::vector<ggml_tensor*> arenas_;
};

// Copy `floats` elements between two backend tensors at byte offsets (through views). With a
// backend, the copy is queued on its stream (asynchronous); without one it completes before
// returning. Tensors of different types convert (a ggml_cpy on `backend`, which is then required).
void copy_tensor_floats(
    ggml_tensor* src_base, size_t src_offset, ggml_tensor* dst_base, size_t dst_offset,
    int64_t floats, ggml_backend_t backend = nullptr);

}  // namespace nemo_speech::batching
