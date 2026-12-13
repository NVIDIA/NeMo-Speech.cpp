// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>

#include "recognizer.h"

using namespace nemo_speech::asr;

static void
require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

static void
check_geometry() {
    const auto invalid = [](float chunk, float left, float right) {
        try {
            ctc_window_geometry({chunk, left, right}, 16000, 160, 8);
        }
        catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("invalid geometry accepted");
    };
    for (float bad :
         {0.f, 1.e-8f, .04f, .12f, std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::max()})
        invalid(bad, 0, 0);
    invalid(.16f, .12f, 0);
    invalid(.16f, 0, -.01f);
    auto g = ctc_window_geometry({.08f, 0.f, 0.f}, 16000, 160, 8);
    require(g.chunk_frames == 1 && g.chunk_samples == 1280, "single-frame chunk");
    g = ctc_window_geometry({.16f, 1.92f, .017f}, 16000, 80, 8);
    require(
        g.chunk_frames == 4 && g.left_samples == 30720 && g.right_samples == 272,
        "nonstandard mel hop or fractional right context");
}

static void
check_streams(const char* path) {
    RecognizerConfig cfg;
    cfg.backend.gpu = -1;
    cfg.model.path = path;
    cfg.streaming = {.16f, .32f, .16f};
    Recognizer recognizer(cfg);
    require(recognizer.model()->head_kind() == HeadKind::Ctc, "expected CTC model");
    std::vector<float> audio;
    int rate = 0;
    require(
        read_wav_mono_16k(NEMO_SPEECH_TEST_FILES_DIR "/asr/wav/test/jfk.wav", audio, rate) &&
            rate == recognizer.sample_rate(),
        "expected 16 kHz JFK sample");
    auto runner = recognizer.make_runner();
    AsrRequestOptions opts;
    opts.enable_word_time_offsets = true;
    runner->set_request_options(opts);
    std::mt19937 rng(77);
    std::vector<int> reference;
    StreamingUpdate expected;
    for (int pass = 0; pass < 3; ++pass) {
        runner->reset();
        std::vector<int> tokens;
        for (size_t pos = 0; pos < audio.size();) {
            const size_t packet = pass == 0 ? audio.size() : pass == 1 ? 2560 : 1 + rng() % 4000;
            const size_t n = std::min(packet, audio.size() - pos);
            runner->feed_audio(audio.data() + pos, n);
            pos += n;
            auto u = runner->step();
            tokens.insert(tokens.end(), u.new_token_ids.begin(), u.new_token_ids.end());
        }
        auto u = runner->finalize();
        tokens.insert(tokens.end(), u.new_token_ids.begin(), u.new_token_ids.end());
        if (!pass) {
            require(!tokens.empty() && !u.words.empty(), "expected CTC tokens and words");
            reference = tokens;
            expected = u;
        } else {
            require(
                tokens == reference && u.transcript_so_far == expected.transcript_so_far,
                "packet boundaries changed CTC text");
            require(u.words.size() == expected.words.size(), "packet boundaries changed words");
            for (size_t i = 0; i < u.words.size(); ++i)
                require(
                    u.words[i].start_frame == expected.words[i].start_frame &&
                        u.words[i].end_frame == expected.words[i].end_frame,
                    "packet boundaries changed timestamps");
        }
    }
    runner->reset();
    runner->feed_audio(audio.data(), audio.size());
    runner->force_eou();
    const auto forced = runner->step();
    const auto g = ctc_window_geometry(cfg.streaming, *recognizer.model());
    const size_t ready = audio.size() - g.right_samples - recognizer.model()->fe().n_fft() / 2;
    const float decoded = static_cast<float>(ready / g.chunk_samples * g.chunk_samples) / rate;
    require(
        forced.is_final && !forced.transcript_so_far.empty() &&
            std::abs(forced.audio_processed_sec - decoded) < .0001f,
        "force must drain every complete window");
    require(!runner->step().is_final, "forced more than once");
}

int
main(int argc, char** argv) {
    try {
        check_geometry();
        if (argc > 1)
            check_streams(argv[1]);
        return 0;
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
