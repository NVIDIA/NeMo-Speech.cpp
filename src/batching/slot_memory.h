// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Per-slot cross-attention memory of a batched decoder (e.g. MagpieTTS's encoded text): one
// [row_dim * capacity, layers, slots] F32 tensor each for K and V, so a slot's rows of every layer
// are one block. A step gathers its rows' blocks with ggml_get_rows on the slot ids (cross_slots);
// rows past a slot's length are masked by the model. The last slot pads steps (one zero row).
#pragma once

#include <string>
#include <vector>

#include "runtime/ggml/runtime.h"

namespace nemo_speech::batching {

struct SlotMemoryConfig {
    std::string prefix;  // tensor name prefix, e.g. "magpietts.batch"
    int n_layers = 0;
    int64_t row_dim = 0;  // K/V row width
    int capacity = 0;     // rows per slot
    int arena_slots = 0;  // includes the dummy slot
    // When set, copies are queued on this backend's stream (see SlotRingCacheConfig).
    ggml_backend_t copy_backend = nullptr;
};

class SlotMemory {
   public:
    explicit SlotMemory(SlotMemoryConfig config);

    const SlotMemoryConfig& config() const { return config_; }
    void setCopyBackend(ggml_backend_t backend) { config_.copy_backend = backend; }
    int dummySlot() const { return config_.arena_slots - 1; }

    void defineTensors(ggml_runtime::TensorContainer* tc) const;
    // Resolve the allocated tensors and reset every slot (the dummy slot holds one row).
    void bind(ggml_runtime::TensorContainer* tc);
    void clear(ggml_runtime::TensorContainer* tc) const;

    std::string kName() const { return config_.prefix + ".cross_k"; }
    std::string vName() const { return config_.prefix + ".cross_v"; }
    ggml_tensor* k() const { return k_; }
    ggml_tensor* v() const { return v_; }

    // Copy len rows of `layer` (row_dim floats each, from byte offset src_offset of each source).
    void copy(
        int slot, int layer, ggml_tensor* k_src, ggml_tensor* v_src, size_t src_offset, int len);
    void setLength(int slot, int len);
    int length(int slot) const { return lengths_.at(static_cast<size_t>(slot)); }
    void release(int slot);

    // The step's slot ids padded to `bucket` with the dummy slot.
    void stepInputs(
        const std::vector<int>& slots, int bucket, std::vector<int32_t>& cross_slots) const;

    // Graph helper: the rows of `layer` for each step row, [row_dim * capacity, B].
    static ggml_tensor* gather(
        ggml_context* ctx, ggml_tensor* plane, int layer, int64_t row_floats, int arena_slots,
        ggml_tensor* cross_slots);

   private:
    SlotMemoryConfig config_;
    std::vector<int> lengths_;
    ggml_tensor* k_ = nullptr;
    ggml_tensor* v_ = nullptr;
};

}  // namespace nemo_speech::batching
