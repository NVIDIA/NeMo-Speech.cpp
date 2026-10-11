// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Slots of the in-flight batching K/V arenas and the lane layout of a batched decoder step.
// Model-agnostic: shared by the MagpieTTS and Canary (AED) batching engines.
#pragma once

#include <algorithm>
#include <vector>

namespace nemo_speech::batching {

// Hands out the slots [0, max_slots) of the batching arenas. Slot max_slots is reserved for the
// rows that pad a step up to its bucket and is never handed out.
class SlotPool {
   public:
    explicit SlotPool(int max_slots) : held_(static_cast<size_t>(std::max(0, max_slots))) {}

    int capacity() const { return static_cast<int>(held_.size()); }
    int dummySlot() const { return capacity(); }
    // Arena rows including the dummy slot.
    int arenaSlots() const { return capacity() + 1; }
    int inUse() const { return in_use_; }
    int available() const { return capacity() - in_use_; }

    // The lowest free slot, or -1 when every slot is held.
    int acquire() {
        for (size_t i = 0; i < held_.size(); ++i) {
            if (!held_[i]) {
                held_[i] = true;
                ++in_use_;
                return static_cast<int>(i);
            }
        }
        return -1;
    }
    // False (and no change) for a slot that is not held: out of range, the dummy slot or a
    // double release.
    bool release(int slot) {
        if (!held(slot)) {
            return false;
        }
        held_[static_cast<size_t>(slot)] = false;
        --in_use_;
        return true;
    }
    bool held(int slot) const {
        return slot >= 0 && slot < capacity() && held_[static_cast<size_t>(slot)];
    }

   private:
    std::vector<bool> held_;
    int in_use_ = 0;
};

// Lanes of a slot arena. A slot may own several lanes (e.g. MagpieTTS's conditional and
// unconditional CFG lanes). Lanes are planar: every slot's lane 0 first, then every slot's
// lane 1, ..., so a step's rows of one lane kind are one contiguous block.
struct LaneLayout {
    int arena_slots = 0;
    int lanes_per_slot = 1;

    int lanesPerSlot() const { return lanes_per_slot; }
    int arenaLanes() const { return arena_slots * lanes_per_slot; }
    int lane(int slot, int kind) const { return kind * arena_slots + slot; }
};

// The smallest bucket >= rows, or -1 when rows exceeds every bucket (or is < 1).
inline int
bucket_for(const std::vector<int>& buckets, int rows) {
    if (rows < 1) {
        return -1;
    }
    int best = -1;
    for (int bucket : buckets) {
        if (bucket >= rows && (best < 0 || bucket < best)) {
            best = bucket;
        }
    }
    return best;
}

// Sorted, de-duplicated positive buckets whose largest is >= max_slots (max_slots is appended
// otherwise).
inline std::vector<int>
normalize_buckets(std::vector<int> buckets, int max_slots) {
    std::sort(buckets.begin(), buckets.end());
    buckets.erase(std::remove_if(buckets.begin(), buckets.end(), [](int b) { return b < 1; }),
                  buckets.end());
    buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());
    if (buckets.empty() || buckets.back() < max_slots) {
        buckets.push_back(max_slots);
    }
    return buckets;
}

}  // namespace nemo_speech::batching
