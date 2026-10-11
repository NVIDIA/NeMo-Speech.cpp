// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "slot_kv_arena.h"

#include <algorithm>
#include <stdexcept>

namespace nemo_speech::batching {

namespace {

// Copy `floats` floats between two backend tensors at byte offsets, through views.
void
copy_rows(ggml_tensor* src_base, size_t src_offset, ggml_tensor* dst_base, size_t dst_offset, int64_t floats) {
    ggml_init_params params = {ggml_tensor_overhead() * 4, nullptr, true};
    ggml_context* ctx = ggml_init(params);
    ggml_tensor* src = ggml_view_1d(ctx, src_base, floats, src_offset);
    ggml_tensor* dst = ggml_view_1d(ctx, dst_base, floats, dst_offset);
    ggml_backend_view_init(src);
    ggml_backend_view_init(dst);
    ggml_backend_tensor_copy(src, dst);
    ggml_free(ctx);
}

}  // namespace

SlotKvArena::SlotKvArena(SlotKvArenaConfig config)
    : config_(std::move(config)), slots_(static_cast<size_t>(std::max(0, config_.layout.arena_slots))) {}

std::string
SlotKvArena::selfName(int layer) const {
    return config_.prefix + ".kv." + std::to_string(layer);
}

void
SlotKvArena::defineTensors(ggml_runtime::TensorContainer* tc) const {
    for (int layer = 0; layer < config_.n_layers; ++layer) {
        tc->create_tensor_3d(
            selfName(layer), GGML_TYPE_F32, config_.row_dim * config_.cache_len,
            config_.layout.arenaLanes(), 2);
    }
    if (config_.cross_dim > 0) {
        for (const std::string& name : {crossKName(), crossVName()}) {
            tc->create_tensor_3d(
                name, GGML_TYPE_F32, config_.cross_dim * config_.cross_capacity, config_.n_layers,
                config_.layout.arena_slots);
        }
    }
}

void
SlotKvArena::clear(ggml_runtime::TensorContainer* tc) const {
    for (int layer = 0; layer < config_.n_layers; ++layer) {
        ggml_tensor* t = tc->get_tensor_by_name(selfName(layer)).tensor;
        ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
    }
    if (config_.cross_dim > 0) {
        for (const std::string& name : {crossKName(), crossVName()}) {
            ggml_tensor* t = tc->get_tensor_by_name(name).tensor;
            ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        }
    }
}

void
SlotKvArena::bind(ggml_runtime::TensorContainer* tc) {
    self_.clear();
    for (int layer = 0; layer < config_.n_layers; ++layer) {
        self_.push_back(tc->get_tensor_by_name(selfName(layer)).tensor);
    }
    if (config_.cross_dim > 0) {
        cross_k_ = tc->get_tensor_by_name(crossKName()).tensor;
        cross_v_ = tc->get_tensor_by_name(crossVName()).tensor;
    }
    std::fill(slots_.begin(), slots_.end(), SlotState{});
}

void
SlotKvArena::seedLane(int lane, int layer, ggml_tensor* k_src, ggml_tensor* v_src, size_t src_offset, int n) {
    if (n <= 0 || n > config_.cache_len) {
        throw std::runtime_error("SlotKvArena: seed length out of range");
    }
    ggml_tensor* arena = self_.at(static_cast<size_t>(layer));
    const int64_t floats = static_cast<int64_t>(n) * config_.row_dim;
    const size_t dst_row0 = static_cast<size_t>(config_.cache_len - n) * config_.row_dim * sizeof(float);
    ggml_tensor* sources[2] = {k_src, v_src};
    for (int plane = 0; plane < 2; ++plane) {
        copy_rows(
            sources[plane], src_offset, arena,
            plane * arena->nb[2] + static_cast<size_t>(lane) * arena->nb[1] + dst_row0, floats);
    }
}

void
SlotKvArena::setSeeded(int slot, int n) {
    SlotState& s = state(slot);
    s.n_tokens = n;
    s.valid = n;
    s.ring_head = 0;
}

void
SlotKvArena::copyCross(int slot, int layer, ggml_tensor* k_src, ggml_tensor* v_src, size_t src_offset, int len) {
    if (len <= 0 || len > config_.cross_capacity) {
        throw std::runtime_error("SlotKvArena: cross length out of range");
    }
    const int64_t floats = config_.cross_dim * len;
    const size_t dst = static_cast<size_t>(slot) * cross_k_->nb[2] + static_cast<size_t>(layer) * cross_k_->nb[1];
    copy_rows(k_src, src_offset, cross_k_, dst, floats);
    copy_rows(v_src, src_offset, cross_v_, dst, floats);
}

void
SlotKvArena::release(int slot) {
    if (slot >= 0 && slot < dummySlot()) {
        slots_[static_cast<size_t>(slot)] = SlotState{};
    }
}

void
SlotKvArena::advance(int slot) {
    SlotState& s = state(slot);
    ++s.n_tokens;
    s.valid = std::min(config_.cache_len, s.valid + 1);
    s.ring_head = (s.ring_head + 1) % config_.cache_len;
}

void
SlotKvArena::stepInputs(
    const std::vector<int>& slots, int bucket, std::vector<int32_t>& lane_slots,
    std::vector<int32_t>& cache_meta, std::vector<int32_t>& cross_slots) const {
    const LaneLayout& layout = config_.layout;
    const int lanes_per = layout.lanesPerSlot();
    const int L = bucket * lanes_per;
    lane_slots.assign(static_cast<size_t>(L), 0);
    cache_meta.assign(static_cast<size_t>(L) * 2, 0);
    cross_slots.assign(static_cast<size_t>(bucket), dummySlot());
    for (int b = 0; b < bucket; ++b) {
        const int slot = b < static_cast<int>(slots.size()) ? slots[static_cast<size_t>(b)] : dummySlot();
        const SlotState& s = state(slot);
        cross_slots[static_cast<size_t>(b)] = slot;
        for (int kind = 0; kind < lanes_per; ++kind) {
            const int col = kind * bucket + b;
            lane_slots[static_cast<size_t>(col)] = layout.lane(slot, kind);
            cache_meta[static_cast<size_t>(col)] = s.ring_head;
            cache_meta[static_cast<size_t>(L + col)] = s.valid;
        }
    }
}

ggml_tensor*
SlotKvArena::gatherCross(
    ggml_context* ctx, ggml_tensor* plane, int layer, int64_t row_floats, int arena_slots,
    ggml_tensor* cross_slots) {
    ggml_tensor* layer_rows = ggml_view_2d(
        ctx, plane, row_floats, arena_slots, plane->nb[2], static_cast<size_t>(layer) * plane->nb[1]);
    return ggml_get_rows(ctx, layer_rows, cross_slots);
}

}  // namespace nemo_speech::batching
