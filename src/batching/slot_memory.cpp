// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "slot_memory.h"

#include <algorithm>
#include <stdexcept>

#include "slot_ring_cache.h"  // copy_tensor_floats

namespace nemo_speech::batching {

SlotMemory::SlotMemory(SlotMemoryConfig config)
    : config_(std::move(config)),
      lengths_(static_cast<size_t>(std::max(0, config_.arena_slots)), 0) {}

void
SlotMemory::defineTensors(ggml_runtime::TensorContainer* tc) const {
    for (const std::string& name : {kName(), vName()}) {
        tc->create_tensor_3d(
            name, GGML_TYPE_F32, config_.row_dim * config_.capacity, config_.n_layers,
            config_.arena_slots);
    }
}

void
SlotMemory::clear(ggml_runtime::TensorContainer* tc) const {
    for (const std::string& name : {kName(), vName()}) {
        ggml_tensor* t = tc->get_tensor_by_name(name).tensor;
        ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
    }
}

void
SlotMemory::bind(ggml_runtime::TensorContainer* tc) {
    k_ = tc->get_tensor_by_name(kName()).tensor;
    v_ = tc->get_tensor_by_name(vName()).tensor;
    std::fill(lengths_.begin(), lengths_.end(), 0);
    if (!lengths_.empty()) {
        lengths_.back() = 1;  // the dummy slot
    }
}

void
SlotMemory::copy(
    int slot, int layer, ggml_tensor* k_src, ggml_tensor* v_src, size_t src_offset, int len) {
    if (len <= 0 || len > config_.capacity) {
        throw std::runtime_error("SlotMemory: length out of range");
    }
    const int64_t floats = config_.row_dim * len;
    const size_t dst =
        static_cast<size_t>(slot) * k_->nb[2] + static_cast<size_t>(layer) * k_->nb[1];
    copy_tensor_floats(k_src, src_offset, k_, dst, floats, config_.copy_backend);
    copy_tensor_floats(v_src, src_offset, v_, dst, floats, config_.copy_backend);
}

void
SlotMemory::setLength(int slot, int len) {
    lengths_.at(static_cast<size_t>(slot)) = len;
}

void
SlotMemory::release(int slot) {
    if (slot >= 0 && slot < dummySlot()) {
        lengths_[static_cast<size_t>(slot)] = 0;
    }
}

void
SlotMemory::stepInputs(
    const std::vector<int>& slots, int bucket, std::vector<int32_t>& cross_slots) const {
    cross_slots.assign(static_cast<size_t>(bucket), dummySlot());
    for (int b = 0; b < bucket && b < static_cast<int>(slots.size()); ++b) {
        cross_slots[static_cast<size_t>(b)] = slots[static_cast<size_t>(b)];
    }
}

ggml_tensor*
SlotMemory::gather(
    ggml_context* ctx, ggml_tensor* plane, int layer, int64_t row_floats, int arena_slots,
    ggml_tensor* cross_slots) {
    ggml_tensor* layer_rows = ggml_view_2d(
        ctx, plane, row_floats, arena_slots, plane->nb[2],
        static_cast<size_t>(layer) * plane->nb[1]);
    return ggml_get_rows(ctx, layer_rows, cross_slots);
}

}  // namespace nemo_speech::batching
