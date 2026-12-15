// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Regression test for Recognizer::recognize() offline-vs-streaming route policy.
// Long CTC recordings (> pos_emb_max_len, ~400s for Parakeet-CTC-1.1B) must stay
// on OfflineRunner (quiet-point segmentation) rather than falling back to the
// sliding-window BufferedStreamRunner (~25x redundant encoder work).

#include <cstdio>
#include <cstdlib>

#include "runner.h"

namespace {

int g_failures = 0;

void
check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

}  // namespace

int
main() {
    using nemo_speech::asr::HeadKind;
    using nemo_speech::asr::should_use_streaming_for_offline_recognize;

    // CTC has only sliding-window BufferedStreamRunner (no cache-aware streaming).
    // Offline recognize() stays on OfflineRunner (which segments past
    // pos_emb_max_len), regardless of duration or backend, unless VAD feature
    // masking is active on over-limit audio (OfflineRunner has no VAD masker).
    for (bool exceeds : {false, true}) {
        for (bool vulkan : {false, true}) {
            CHECK(!should_use_streaming_for_offline_recognize(
                HeadKind::Ctc, /*supports_cache_streaming=*/false, exceeds, vulkan,
                /*vad_masking_enabled=*/false));
            CHECK(!should_use_streaming_for_offline_recognize(
                HeadKind::Ctc, /*supports_cache_streaming=*/true, exceeds, vulkan,
                /*vad_masking_enabled=*/false));
            CHECK(
                should_use_streaming_for_offline_recognize(
                    HeadKind::Ctc, /*supports_cache_streaming=*/false, exceeds, vulkan,
                    /*vad_masking_enabled=*/true) == exceeds);
            CHECK(
                should_use_streaming_for_offline_recognize(
                    HeadKind::Ctc, /*supports_cache_streaming=*/true, exceeds, vulkan,
                    /*vad_masking_enabled=*/true) == exceeds);
        }
    }

    // Offline-only transducers (e.g. Parakeet-TDT-0.6B-V3) must always use
    // OfflineRunner (which segments past pos_emb_max_len).
    for (HeadKind head : {HeadKind::Rnnt, HeadKind::Tdt}) {
        for (bool exceeds : {false, true}) {
            for (bool vulkan : {false, true}) {
                CHECK(!should_use_streaming_for_offline_recognize(
                    head, /*supports_cache_streaming=*/false, exceeds, vulkan));
            }
        }
    }

    // Cache-aware streaming transducers stream long audio in O(T) and keep the
    // validated Vulkan cache-aware route; short non-Vulkan audio stays offline.
    for (HeadKind head : {HeadKind::Rnnt, HeadKind::Tdt}) {
        CHECK(!should_use_streaming_for_offline_recognize(
            head, /*supports_cache_streaming=*/true, /*exceeds_offline_limit=*/false,
            /*is_vulkan=*/false));
        CHECK(should_use_streaming_for_offline_recognize(
            head, /*supports_cache_streaming=*/true, /*exceeds_offline_limit=*/true,
            /*is_vulkan=*/false));
        CHECK(should_use_streaming_for_offline_recognize(
            head, /*supports_cache_streaming=*/true, /*exceeds_offline_limit=*/false,
            /*is_vulkan=*/true));
        CHECK(should_use_streaming_for_offline_recognize(
            head, /*supports_cache_streaming=*/true, /*exceeds_offline_limit=*/true,
            /*is_vulkan=*/true));
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "%d assertion(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
