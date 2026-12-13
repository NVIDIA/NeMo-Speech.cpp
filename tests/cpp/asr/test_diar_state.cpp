// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include "aosc_state.h"
#include "diar_pipeline.h"
#include "numeric_parity.h"

using namespace nemo_speech::asr;

namespace {

bool
near(float a, float b) {
    return std::fabs(a - b) < 1e-6f;
}

bool
test_channel_birth_gate() {
    ChannelBirthGate gate(4);
    std::vector<float> timeline;

    gate.append(
        {0.99f, 0.01f, 0.01f, 0.01f, 0.99f, 0.01f, 0.01f, 0.01f, 0.99f, 0.01f, 0.01f, 0.01f, 0.99f,
         0.01f, 0.01f, 0.01f},
        timeline);
    if (!gate.is_established(0))
        return false;

    std::vector<float> redraw;
    for (int i = 0; i < 20; i++) redraw.insert(redraw.end(), {0.4f, 0.01f, 0.01f, 0.8f});
    const size_t redraw_offset = timeline.size();
    gate.append(redraw, timeline);
    if (gate.is_established(3))
        return false;
    for (size_t i = redraw_offset; i < timeline.size(); i += 4)
        if (!near(timeline[i], 0.8f) || !near(timeline[i + 3], 0.0f))
            return false;

    gate.append({0.01f, 0.99f, 0.01f, 0.01f, 0.01f, 0.99f, 0.01f, 0.01f}, timeline);
    const size_t handoff_offset = timeline.size() - 8;
    gate.append({0.01f, 0.99f, 0.01f, 0.01f, 0.01f, 0.99f, 0.01f, 0.01f}, timeline);
    if (!gate.is_established(1))
        return false;
    for (size_t i = handoff_offset; i < timeline.size(); i += 4)
        if (!near(timeline[i + 1], 0.99f))
            return false;

    const size_t revision_offset = timeline.size();
    gate.append({0.01f, 0.01f, 0.99f, 0.01f, 0.01f, 0.01f, 0.99f, 0.01f}, timeline);
    if (gate.is_established(2))
        return false;
    gate.append({0.01f, 0.01f, 0.99f, 0.01f, 0.01f, 0.01f, 0.99f, 0.01f}, timeline);
    if (!gate.is_established(2))
        return false;
    for (size_t i = revision_offset; i < timeline.size(); i += 4)
        if (!near(timeline[i + 2], 0.99f))
            return false;

    gate.append(
        {0.01f, 0.01f, 0.01f, 0.99f, 0.01f, 0.01f, 0.01f, 0.99f, 0.01f, 0.01f, 0.01f, 0.99f, 0.01f,
         0.01f, 0.01f, 0.99f},
        timeline);
    if (!gate.is_established(3))
        return false;
    return true;
}

void
require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

std::vector<float>
repeat_frame(int count, const std::vector<float>& frame) {
    std::vector<float> out;
    for (int i = 0; i < count; i++) out.insert(out.end(), frame.begin(), frame.end());
    return out;
}

void
test_birth_gate_settled_frames() {
    ChannelBirthGate gate(4);
    std::vector<float> timeline;
    gate.append(repeat_frame(4, {0.99f, 0.01f, 0.01f, 0.01f}), timeline);
    require(gate.settled_frames() == 4, "gate: established speech settles immediately");
    gate.append(repeat_frame(10, {0.02f, 0.01f, 0.25f, 0.01f}), timeline);
    require(gate.settled_frames() == 4, "gate: a weak unborn winner holds the frontier");
    gate.append(repeat_frame(2, {0.30f, 0.01f, 0.01f, 0.80f}), timeline);
    require(
        !gate.is_established(3) && gate.settled_frames() == 4,
        "gate: an unborn winning channel holds the frontier");
    gate.append(repeat_frame(20, {0.99f, 0.01f, 0.01f, 0.01f}), timeline);
    require(gate.settled_frames() == 4, "gate: the frontier waits for the revision window");
    gate.append(
        repeat_frame(ChannelBirthGate::revision_frames, {0.99f, 0.01f, 0.01f, 0.01f}), timeline);
    require(
        gate.settled_frames() == 36 + ChannelBirthGate::revision_frames,
        "gate: the frontier advances once the revision window passes");
}

void
test_geometry_and_word_cadence() {
    DiarConfig config;
    nemo_speech::common::ParameterParser parser;
    parser.Register("diar", config);
    auto resolve = [&](bool v3) { return config.resolved_geometry().resolved(v3); };
    auto g = resolve(false);
    require(g.chunk_len == 20 && g.spkcache_len == 160 && g.fifo_len == 80, "V2 defaults");
    g = resolve(true);
    require(g.chunk_len == 13 && g.spkcache_len == 264 && g.chunk_left_context == 0, "V3 defaults");
    for (int chunk : {20, 9}) {
        bool consumed = false;
        const auto value = std::to_string(chunk);
        require(
            parser.ParseCliArg("--diar-chunk", value.c_str(), &consumed) && consumed,
            "parse chunk");
        g = resolve(true);
        require(g.chunk_len == chunk, "explicit chunk must survive resolution");
        require(
            g.spkcache_len == 264 && g.fifo_len == 80 && g.spkcache_update_period == 40 &&
                g.chunk_left_context == 0 && g.chunk_right_context == 1,
            "inherit V3 fields");
    }
    bool consumed = false;
    require(parser.ParseCliArg("--diar-lc", "0", &consumed), "parse zero left context");
    require(parser.ParseCliArg("--diar-rc", "0", &consumed), "parse zero right context");
    require(parser.ParseCliArg("--diar-fifo", "0", &consumed), "parse zero fifo");
    g = resolve(true);
    require(
        g.chunk_left_context == 0 && g.chunk_right_context == 0 && g.fifo_len == 0,
        "explicit zeros");
    config.preset = "streaming";
    g = resolve(true);
    require(g.chunk_len == 20 && g.fifo_len == 80, "explicit preset replaces individual keys");
    require(g.resolved(true).chunk_len == 20, "resolution is idempotent");
    auto direct = DiarGeometry{};
    direct.chunk_len = 20;
    require(
        direct.resolved(true).chunk_len == 20 && direct.resolved(true).fifo_len == 80,
        "direct overrides");
    SortformerModelConfig model;
    require(model.word_anchor_frames() == 2, "V2 word anchor must remain two frames");
    model.output_subsampling_factor = 1;
    require(model.word_anchor_frames() == 16, "V3 word anchor must be sixteen frames");
}

void
test_finite_parity() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    require(finite_max_abs_diff({1.0f}, {0.5f}) == 0.5f, "finite comparison");
    for (float bad : {nan, inf, -inf}) {
        require(std::isinf(finite_max_abs_diff({bad}, {0.0f})), "reject invalid actual");
        require(std::isinf(finite_max_abs_diff({0.0f}, {bad})), "reject invalid reference");
        require(std::isinf(finite_max_abs_diff({bad}, {bad})), "reject matching invalid values");
        require(std::isinf(finite_max_abs_diff({bad}, {0.0f}, 1)), "reject invalid prefix");
    }
    for (int which = 0; which < 3; ++which) {
        bool mismatch = false;
        try {
            if (which == 0)
                finite_max_abs_diff({}, {0.0f});
            else if (which == 1)
                finite_max_abs_diff({}, {0.0f}, 1);
            else
                finite_max_abs_diff({0.0f}, {}, 1);
        }
        catch (const std::runtime_error&) {
            mismatch = true;
        }
        require(mismatch, "reject mismatched shapes");
    }
}

void
test_invalid_rotary_geometry() {
    for (int which = 0; which < 4; ++which) {
        RopeTransformerConfig cfg;
        if (which == 0)
            cfg.n_heads = 0;
        if (which == 1)
            cfg.rotary_fraction = std::numeric_limits<float>::quiet_NaN();
        if (which == 2)
            cfg.rotary_fraction = 2.0f;
        if (which == 3)
            cfg.n_layers = -1;
        bool rejected = false;
        try {
            RopeTransformerEncoder encoder("invalid", cfg);
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "reject invalid rotary geometry before allocation");
    }
}

bool
test_learned_silence_embedding() {
    DiarGeometry geo{8, 0, 1, 1, 0, 0};
    DiarScoringConfig scoring;
    const std::vector<float> learned{2.0f, -3.0f};
    AoscState state(geo, scoring, 2, 2, learned);
    const float embs[] = {10.0f, 20.0f};
    const float preds[] = {0.0f, 0.0f};
    state.update(embs, 1, preds, 0, 0);
    return state.n_sil_frames() == 0 && state.mean_sil_emb() == learned;
}

// Replays DiarStream's buffer trim: `pushed` samples arrive `push` at a time,
// each chunk consumes `chunk` and keeps `lookback` before the next one. Every
// sample stores its global index, so a wrong base shows up as a wrong value.
// Returns the samples moved by erases; `peak` gets the largest buffer seen.
size_t
replay_trim(size_t pushed, size_t push, size_t chunk, size_t lookback, size_t& peak) {
    std::vector<int> buf;
    size_t base = 0, produced = 0, consumed = 0, moved = 0;
    peak = 0;
    while (consumed + chunk <= pushed) {
        while (produced < consumed + chunk) {
            const size_t n = std::min(push, pushed - produced);
            for (size_t i = 0; i < n; i++) buf.push_back(static_cast<int>(produced + i));
            produced += n;
        }
        peak = std::max(peak, buf.size());
        require(
            buf.size() == produced - base && buf[consumed - base] == static_cast<int>(consumed),
            "compaction: the buffer holds [base, produced)");
        consumed += chunk;
        const size_t keep = consumed > lookback ? consumed - lookback : 0;
        if (keep > base && compact_front(buf, keep - base)) {
            moved += buf.size();
            base = keep;
        }
    }
    return moved;
}

void
test_segment_history() {
    constexpr double step = .01;
    DiarSegmentHistory history(2, step);
    std::vector<float> full, tail;
    auto add = [&](int count, float a, float b) {
        for (int i = 0; i < count; ++i) {
            full.insert(full.end(), {a, b});
            tail.insert(tail.end(), {a, b});
        }
    };
    auto compare = [&] {
        const auto all = diar_segments_from_probs(full.data(), full.size() / 2, 2, step, {});
        const auto actual = history.segments(tail.data(), tail.size() / 2, {});
        require(all.size() == actual.size(), "compaction changed segment count");
        for (size_t i = 0; i < all.size(); ++i)
            require(
                all[i].speaker == actual[i].speaker && all[i].t0 == actual[i].t0 &&
                    all[i].t1 == actual[i].t1,
                "compaction changed speaker or time");
    };
    // No silence during an entire half hour. A word hold keeps its raw
    // evidence. Releasing the hold permits compaction immediately.
    add(180000, 1.f, 0.f);
    history.compact(tail, 0, 60000);
    require(history.frames() == 0, "dropped frames held for word tagging");
    history.compact(tail, 180000, 60000);
    require(history.frames() == 120000 && tail.size() == 120000, "continuous speech retained");
    compare();
    add(40, 0.f, 1.f);
    history.compact(tail, 180040, 5);
    add(80, 1.f, 0.f);
    compare();  // a short gap straddles the cut
    add(150, 0.f, 0.f);
    history.compact(tail, 180260, 10);
    add(100, .60f, 0.f);
    compare();
    DiarSegmentationCfg custom;
    custom.onset = .57f;
    auto segments = history.segments(tail.data(), tail.size() / 2, custom);
    require(
        segments.size() == 3 && segments.back().t0 > 1800,
        "custom query lost frozen prefix or ignored retained tail");
    compare();  // custom query did not mutate the history
}

void
test_buffer_compaction() {
    std::vector<int> buf{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    require(!compact_front(buf, 4) && buf.size() == 10, "compaction: a short dead prefix stays");
    require(
        compact_front(buf, 5) && buf == std::vector<int>({5, 6, 7, 8, 9}),
        "compaction: a dead prefix as long as the live tail is erased");

    // A whole 10 minute file pushed at once: erasing after every 160 ms chunk
    // would move about 1.8e10 samples; the lazy rule must stay linear.
    const size_t file = 600 * 16000, chunk = 2560, lookback = 16000;
    size_t peak = 0;
    require(
        replay_trim(file, file, chunk, lookback, peak) <= file,
        "compaction: a whole-file push moves each sample at most once on average");

    // Live audio pushed 160 ms at a time: the buffer must stay bounded.
    replay_trim(file, chunk, chunk, lookback, peak);
    require(peak <= 2 * (lookback + 2 * chunk), "compaction: a live stream's buffer stays bounded");
}

}  // namespace

int
main() {
    if (!test_channel_birth_gate()) {
        std::fprintf(stderr, "[FAIL] transient speaker channel was established\n");
        return 1;
    }
    test_birth_gate_settled_frames();
    test_geometry_and_word_cadence();
    test_finite_parity();
    test_invalid_rotary_geometry();
    test_buffer_compaction();
    test_segment_history();
    if (!test_learned_silence_embedding()) {
        std::fprintf(stderr, "[FAIL] learned silence embedding was not retained\n");
        return 1;
    }
    std::printf("[PASS] channel state, silence, geometry, word cadence, and finite parity\n");
    return 0;
}
