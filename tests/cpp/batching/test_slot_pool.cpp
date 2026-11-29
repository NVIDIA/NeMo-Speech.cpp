// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Slot pool, planar lane layout and bucket selection of the shared batching library.
#include <cstdio>
#include <vector>

#include "batching/slot_pool.h"

namespace batching = nemo_speech::batching;

namespace {

int failures = 0;

void
expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

}  // namespace

int
main() {
    batching::SlotPool pool(4);
    expect(pool.capacity() == 4 && pool.dummySlot() == 4 && pool.arenaSlots() == 5, "geometry");
    expect(pool.acquire() == 0 && pool.acquire() == 1 && pool.acquire() == 2, "lowest-free order");
    expect(pool.inUse() == 3 && pool.available() == 1, "counts after three acquires");
    expect(pool.release(1), "release held slot");
    expect(!pool.release(1), "double release is rejected");
    expect(!pool.release(4), "the dummy slot is never held");
    expect(!pool.release(-1) && !pool.release(7), "out-of-range release is rejected");
    expect(pool.acquire() == 1, "a released slot is reused first");
    expect(pool.acquire() == 3, "last free slot");
    expect(pool.acquire() == -1, "exhaustion returns -1");
    for (int s = 0; s < 4; ++s) expect(pool.held(s), "all slots held");
    expect(!pool.held(4), "dummy slot not held");
    for (int s = 0; s < 4; ++s) expect(pool.release(s), "release all");
    expect(pool.inUse() == 0 && pool.available() == 4, "empty after releasing all");

    batching::LaneLayout two{5, 2};
    expect(two.lanesPerSlot() == 2 && two.arenaLanes() == 10, "two-lane count");
    expect(two.lane(3, 0) == 3 && two.lane(3, 1) == 8, "planar lanes");
    batching::LaneLayout one{5, 1};
    expect(
        one.lanesPerSlot() == 1 && one.arenaLanes() == 5 && one.lane(4, 0) == 4,
        "one lane per slot");

    const std::vector<int> buckets = {1, 2, 4, 8, 16};
    expect(batching::bucket_for(buckets, 1) == 1, "bucket 1");
    expect(batching::bucket_for(buckets, 3) == 4, "bucket 3 -> 4");
    expect(batching::bucket_for(buckets, 8) == 8, "bucket 8");
    expect(batching::bucket_for(buckets, 9) == 16, "bucket 9 -> 16");
    expect(batching::bucket_for(buckets, 17) == -1, "too many rows");
    expect(batching::bucket_for(buckets, 0) == -1, "no rows");
    expect(batching::bucket_for({8, 2, 4}, 3) == 4, "unsorted buckets");

    const std::vector<int> norm = batching::normalize_buckets({8, 0, 2, 2, 4}, 6);
    expect(norm == std::vector<int>({2, 4, 8}), "normalized buckets");
    expect(
        batching::normalize_buckets({1, 2}, 6) == std::vector<int>({1, 2, 6}),
        "max_slots bucket appended");

    if (failures) {
        std::fprintf(stderr, "%d slot-pool check(s) failed\n", failures);
        return 1;
    }
    std::printf("slot pool OK\n");
    return 0;
}
