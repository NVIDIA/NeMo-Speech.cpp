// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "slot_ring_cache.h"

#include <algorithm>
#include <stdexcept>

namespace nemo_speech::batching {

void
copy_tensor_floats(
    ggml_tensor* src_base, size_t src_offset, ggml_tensor* dst_base, size_t dst_offset,
    int64_t floats, ggml_backend_t backend) {
    if (src_base->type != dst_base->type) {
        // convert: one CPY node over the two views, queued on backend's stream
        if (!backend) {
            throw std::runtime_error("copy_tensor_floats: converting copy needs a backend");
        }
        ggml_init_params params = {
            ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(8, false), nullptr, true};
        ggml_context* ctx = ggml_init(params);
        ggml_tensor* src = ggml_view_1d(ctx, src_base, floats, src_offset);
        ggml_tensor* dst = ggml_view_1d(ctx, dst_base, floats, dst_offset);
        ggml_backend_view_init(src);
        ggml_backend_view_init(dst);
        ggml_tensor* cpy = ggml_cpy(ctx, src, dst);
        ggml_backend_view_init(cpy);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 8, false);
        ggml_build_forward_expand(gf, cpy);
        const ggml_status status = ggml_backend_graph_compute_async(backend, gf);
        ggml_free(ctx);
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("copy_tensor_floats: converting copy failed");
        }
        return;
    }
    ggml_init_params params = {ggml_tensor_overhead() * 4, nullptr, true};
    ggml_context* ctx = ggml_init(params);
    ggml_tensor* src = ggml_view_1d(ctx, src_base, floats, src_offset);
    ggml_tensor* dst = ggml_view_1d(ctx, dst_base, floats, dst_offset);
    ggml_backend_view_init(src);
    ggml_backend_view_init(dst);
    if (backend) {
        ggml_backend_tensor_copy_async(backend, backend, src, dst);
    } else {
        ggml_backend_tensor_copy(src, dst);
    }
    ggml_free(ctx);
}

SlotRingCache::SlotRingCache(SlotRingCacheConfig config)
    : config_(std::move(config)),
      slots_(static_cast<size_t>(std::max(0, config_.layout.arena_slots))) {}

std::string
SlotRingCache::name(int layer) const {
    return config_.prefix + ".kv." + std::to_string(layer);
}

void
SlotRingCache::defineTensors(ggml_runtime::TensorContainer* tc) const {
    for (int layer = 0; layer < config_.n_layers; ++layer) {
        tc->create_tensor_3d(
            name(layer), config_.type, config_.row_dim * config_.cache_len,
            config_.layout.arenaLanes(), 2);
    }
}

void
SlotRingCache::clear(ggml_runtime::TensorContainer* tc) const {
    for (int layer = 0; layer < config_.n_layers; ++layer) {
        ggml_tensor* t = tc->get_tensor_by_name(name(layer)).tensor;
        ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
    }
}

void
SlotRingCache::bind(ggml_runtime::TensorContainer* tc) {
    arenas_.clear();
    for (int layer = 0; layer < config_.n_layers; ++layer) {
        arenas_.push_back(tc->get_tensor_by_name(name(layer)).tensor);
    }
    std::fill(slots_.begin(), slots_.end(), SlotState{});
    if (!slots_.empty()) {
        slots_.back() = {1, 0, 1};  // the dummy slot: one valid (zero) row
    }
}

void
SlotRingCache::seedLane(
    int lane, int layer, ggml_tensor* k_src, ggml_tensor* v_src, size_t src_offset, int n) {
    if (n <= 0 || n > config_.cache_len) {
        throw std::runtime_error("SlotRingCache: seed length out of range");
    }
    ggml_tensor* t = arena(layer);
    const int64_t floats = static_cast<int64_t>(n) * config_.row_dim;
    const size_t dst_row0 =
        static_cast<size_t>(config_.cache_len - n) * config_.row_dim * ggml_type_size(config_.type);
    ggml_tensor* sources[2] = {k_src, v_src};
    for (int plane = 0; plane < 2; ++plane) {
        copy_tensor_floats(
            sources[plane], src_offset, t,
            plane * t->nb[2] + static_cast<size_t>(lane) * t->nb[1] + dst_row0, floats,
            config_.copy_backend);
    }
}

void
SlotRingCache::setSeeded(int slot, int n) {
    mutableState(slot) = {n, 0, n};
}

void
SlotRingCache::setFilled(int slot, int n) {
    if (n < 0 || n >= config_.cache_len) {
        throw std::runtime_error("SlotRingCache: filled length out of range");
    }
    mutableState(slot) = {n, n, n};
}

void
SlotRingCache::release(int slot) {
    if (slot >= 0 && slot < dummySlot()) {
        slots_[static_cast<size_t>(slot)] = SlotState{};
    }
}

void
SlotRingCache::advance(int slot) {
    SlotState& s = mutableState(slot);
    ++s.n_tokens;
    s.valid = std::min(config_.cache_len, s.valid + 1);
    s.ring_head = (s.ring_head + 1) % config_.cache_len;
}

void
SlotRingCache::stepInputs(
    const std::vector<int>& slots, int bucket, std::vector<int32_t>& lane_slots,
    std::vector<int32_t>& cache_meta) const {
    const LaneLayout& layout = config_.layout;
    const int lanes_per = layout.lanesPerSlot();
    const int L = bucket * lanes_per;
    lane_slots.assign(static_cast<size_t>(L), 0);
    cache_meta.assign(static_cast<size_t>(L) * 2, 0);
    for (int b = 0; b < bucket; ++b) {
        const int slot =
            b < static_cast<int>(slots.size()) ? slots[static_cast<size_t>(b)] : dummySlot();
        const SlotState& s = state(slot);
        for (int kind = 0; kind < lanes_per; ++kind) {
            const int col = kind * bucket + b;
            lane_slots[static_cast<size_t>(col)] = layout.lane(slot, kind);
            cache_meta[static_cast<size_t>(col)] = s.ring_head;
            cache_meta[static_cast<size_t>(L + col)] = s.valid;
        }
    }
}

}  // namespace nemo_speech::batching
