// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Regression test for Recognizer::recognize() offline-vs-streaming route policy.
// Long CTC recordings (> pos_emb_max_len, ~400s for Parakeet-CTC-1.1B) must stay
// on OfflineRunner (quiet-point segmentation) rather than falling back to the
// sliding-window BufferedStreamRunner (~25x redundant encoder work).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "greedy_ctc_decoder.h"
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

    // Regression for r4940888513 / r4929829931: OfflineRunner's segmented path
    // must align cuts to encoder-frame boundaries and exclude each non-final
    // segment's extra padded boundary frame so word timings do not drift with
    // the number of cuts (both for GreedyCtcDecoder/transducers using
    // frame_offset and for FlashlightDecoder's continuous frame counter).
    {
        using nemo_speech::asr::CtcConfig;
        using nemo_speech::asr::GreedyCtcDecoder;
        using nemo_speech::asr::OfflineSegmentPlan;
        using nemo_speech::asr::plan_offline_segments;

        constexpr int kSampleRate = 16000;
        constexpr int kHop = 160;
        constexpr int kSub = 8;
        constexpr size_t kEncFrameSamples = kHop * kSub;  // 1280 samples (80 ms)

        // Single segment: keep_frames == 0 (unsegmented path unchanged).
        std::vector<float> short_audio(kSampleRate * 10, 0.0f);
        const auto single = plan_offline_segments(
            short_audio.data(), short_audio.size(), /*max_segment_samples=*/kSampleRate * 400,
            kSampleRate, kEncFrameSamples);
        CHECK(single.size() == 1);
        CHECK(single[0].offset == 0);
        CHECK(single[0].length == short_audio.size());
        CHECK(single[0].frame_offset == 0);
        CHECK(single[0].keep_frames == 0);

        // Multi-cut audio (10 cuts): verify segment tiling, alignment, and zero
        // cumulative drift on GreedyCtcDecoder vs unsegmented decoding.
        constexpr size_t kMaxSegSamples = 160000;         // 10 s -> 125 encoder frames
        constexpr size_t kTotalSamples = 1600000 + 3700;  // >100 s, non-multiple of 1280
        std::vector<float> long_audio(kTotalSamples, 0.0f);
        const auto segs = plan_offline_segments(
            long_audio.data(), long_audio.size(), kMaxSegSamples, kSampleRate, kEncFrameSamples);
        CHECK(segs.size() >= 10);

        size_t expected_off = 0;
        int64_t cumulative_frames = 0;
        for (size_t i = 0; i < segs.size(); ++i) {
            const OfflineSegmentPlan& s = segs[i];
            CHECK(s.offset == expected_off);
            CHECK(s.length > 0);
            CHECK(s.length <= kMaxSegSamples);
            CHECK(s.frame_offset == static_cast<int64_t>(s.offset / kEncFrameSamples));
            CHECK(s.frame_offset == cumulative_frames);
            if (i + 1 < segs.size()) {
                CHECK(s.length % kEncFrameSamples == 0);
                CHECK(s.keep_frames == static_cast<int64_t>(s.length / kEncFrameSamples));
                cumulative_frames += s.keep_frames;
            } else {
                CHECK(s.keep_frames == 0);
            }
            expected_off += s.length;
        }
        CHECK(expected_off == long_audio.size());

        // Compare unsegmented vs segmented GreedyCtcDecoder word timings when
        // every segment's encoder outputs T = floor(len / 1280) + 1 frames
        // (matching center-padded mel + 8x subsampling's extra boundary frame).
        const int64_t total_enc_frames =
            static_cast<int64_t>(long_audio.size() / kEncFrameSamples) + 1;
        CtcConfig ctc_cfg;
        ctc_cfg.num_classes = 2;
        ctc_cfg.blank_id = 2;
        const std::vector<std::string> vocab = {"\xE2\x96\x81hello", "\xE2\x96\x81world", "<blk>"};

        std::vector<int32_t> full_ids(static_cast<size_t>(total_enc_frames), ctc_cfg.blank_id);
        std::vector<float> full_probs(static_cast<size_t>(total_enc_frames), 0.99f);
        // Place one word near the middle of each segment.
        for (size_t i = 0; i < segs.size(); ++i) {
            const int64_t f =
                segs[i].frame_offset + static_cast<int64_t>(segs[i].length / kEncFrameSamples) / 2;
            if (f >= 0 && f < total_enc_frames)
                full_ids[static_cast<size_t>(f)] = static_cast<int32_t>(i % 2);
        }

        GreedyCtcDecoder unseg(ctc_cfg, vocab);
        unseg.set_compute_timestamps(true);
        unseg.step_compact(
            full_ids.data(), full_probs.data(), static_cast<int>(total_enc_frames), 0);
        unseg.finalize();
        const auto& ref_words = unseg.word_timings();
        CHECK(ref_words.size() == segs.size());

        GreedyCtcDecoder seg_dec(ctc_cfg, vocab);
        seg_dec.set_compute_timestamps(true);
        for (const auto& s : segs) {
            // Model OfflineRunner: encoder outputs T = len/1280 + 1 frames,
            // including the extra padded trailing boundary frame.
            const int T = static_cast<int>(s.length / kEncFrameSamples) + 1;
            const int T_decode =
                s.keep_frames > 0 ? std::min<int>(T, static_cast<int>(s.keep_frames)) : T;
            std::vector<int32_t> seg_ids(static_cast<size_t>(T), ctc_cfg.blank_id);
            std::vector<float> seg_probs(static_cast<size_t>(T), 0.99f);
            for (int t = 0; t < T; ++t) {
                const int64_t gf = s.frame_offset + t;
                if (gf < total_enc_frames) {
                    seg_ids[static_cast<size_t>(t)] = full_ids[static_cast<size_t>(gf)];
                    seg_probs[static_cast<size_t>(t)] = full_probs[static_cast<size_t>(gf)];
                }
            }
            seg_dec.step_compact(seg_ids.data(), seg_probs.data(), T_decode, s.frame_offset);
        }
        seg_dec.finalize();
        const auto& seg_words = seg_dec.word_timings();
        CHECK(seg_words.size() == ref_words.size());
        for (size_t i = 0; i < std::min(seg_words.size(), ref_words.size()); ++i) {
            CHECK(seg_words[i].word == ref_words[i].word);
            CHECK(seg_words[i].start_frame == ref_words[i].start_frame);
            CHECK(seg_words[i].end_frame == ref_words[i].end_frame);
        }
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "%d assertion(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
