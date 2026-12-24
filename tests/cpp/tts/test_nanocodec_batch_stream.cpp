// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Batched streaming NanoCodec decoding (NanoCodecBatchDecoder) against single-stream streaming
// decoding (NanoCodecDecoder::decodeStream): concurrent streams with different lengths, chunked as
// the TTS engine chunks them (a short first chunk, then fixed-size chunks and a shorter last one),
// must each produce the single-stream audio. A second round reuses the released slots (their
// histories must start cleared). Exact with the original convolution kernel for every shape
// (NEMO_SPEECH_CONV1D_IMPL=1); by default batched calls pick other kernels for the residual
// layers than single streams do, so --tolerance bounds the difference instead. Needs CUDA and the
// codec model (NEMO_SPEECH_TEST_CODEC_MODEL or --codec); skipped (77) otherwise.
//
// Usage: test_nanocodec_batch_stream [--codec PATH] [--streams N] [--max-batch B] [--seed S]
//                                    [--tolerance MAX_ABS_DIFF (default 0: bit-identical)]
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "tts/nanocodec/model.h"

namespace nc = nemo_speech::tts::nanocodec;

namespace {

constexpr int kCodebookSize = 2016;

std::vector<nc::NanoCodecFrames>
make_chunks(std::mt19937& rng, int total_frames, int first, int chunk) {
    std::uniform_int_distribution<int32_t> token(0, kCodebookSize - 1);
    std::vector<nc::NanoCodecFrames> chunks;
    int done = 0;
    while (done < total_frames) {
        const int n = std::min(done == 0 ? first : chunk, total_frames - done);
        nc::NanoCodecFrames frames((size_t)n);
        for (auto& f : frames)
            for (auto& t : f) t = token(rng);
        chunks.push_back(std::move(frames));
        done += n;
    }
    return chunks;
}

bool
decode_single(
    const nc::NanoCodecModel& model, const std::vector<nc::NanoCodecFrames>& chunks,
    std::vector<float>& audio) {
    nc::NanoCodecDecoder decoder(model);
    nc::NanoCodecStreamState state;
    nc::NanoCodecStreamGraph graph;
    audio.clear();
    for (const auto& frames : chunks) {
        if (!graph.initialized() || graph.chunkFrames() != (int)frames.size()) {
            if (!decoder.initStreamGraph(state, (int)frames.size(), graph))
                return false;
        }
        std::vector<float> part;
        if (!decoder.decodeStream(state, graph, frames, 1, part))
            return false;
        audio.insert(audio.end(), part.begin(), part.end());
    }
    return true;
}

// Every stream on its own thread, all decoding at once so their chunks share batched calls.
bool
decode_batched(
    nc::NanoCodecBatchDecoder& decoder,
    const std::vector<std::vector<nc::NanoCodecFrames>>& streams,
    std::vector<std::vector<float>>& audio) {
    audio.assign(streams.size(), {});
    std::atomic<int> ready{0};
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    for (size_t s = 0; s < streams.size(); ++s) {
        threads.emplace_back([&, s] {
            const int slot = decoder.acquire();
            ++ready;
            while (ready.load() < (int)streams.size()) std::this_thread::yield();
            if (slot < 0) {
                ok = false;
                return;
            }
            for (const auto& frames : streams[s]) {
                std::vector<float> part;
                if (!decoder.decode(slot, frames, part)) {
                    ok = false;
                    break;
                }
                audio[s].insert(audio[s].end(), part.begin(), part.end());
            }
            decoder.release(slot);
        });
    }
    for (auto& t : threads) t.join();
    return ok.load();
}

}  // namespace

int
main(int argc, char** argv) {
    const char* env = std::getenv("NEMO_SPEECH_TEST_CODEC_MODEL");
    std::string codec_path = env ? env : "";
    int n_streams = 12, max_batch = 8;
    unsigned seed = 1234;
    double tolerance = 0.0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--codec" && i + 1 < argc)
            codec_path = argv[++i];
        else if (a == "--streams" && i + 1 < argc)
            n_streams = std::atoi(argv[++i]);
        else if (a == "--max-batch" && i + 1 < argc)
            max_batch = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc)
            seed = (unsigned)std::atoi(argv[++i]);
        else if (a == "--tolerance" && i + 1 < argc)
            tolerance = std::atof(argv[++i]);
    }
    if (codec_path.empty()) {
        std::fprintf(stderr, "skipped: set NEMO_SPEECH_TEST_CODEC_MODEL or pass --codec\n");
        return 77;
    }
    nc::NanoCodecModel model;
    if (!model.load(codec_path)) {
        std::fprintf(stderr, "failed to load %s\n", codec_path.c_str());
        return 1;
    }
    if (!model.onAccelerator()) {
        std::fprintf(stderr, "skipped: the batched decoder needs a CUDA device\n");
        return 77;
    }
    nc::NanoCodecBatchDecoder batched(model, n_streams, max_batch);
    if (!batched.ok()) {
        std::fprintf(stderr, "skipped: no batched decoder on this build or device\n");
        return 77;
    }

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> length(9, 41);
    int failures = 0;
    for (int round = 0; round < 2; ++round) {
        std::vector<std::vector<nc::NanoCodecFrames>> streams((size_t)n_streams);
        for (auto& s : streams) s = make_chunks(rng, length(rng), 2, 4);
        std::vector<std::vector<float>> got;
        if (!decode_batched(batched, streams, got)) {
            std::fprintf(stderr, "round %d: batched decode failed\n", round);
            return 1;
        }
        for (size_t s = 0; s < streams.size(); ++s) {
            std::vector<float> want;
            if (!decode_single(model, streams[s], want)) {
                std::fprintf(
                    stderr, "round %d stream %zu: single-stream decode failed\n", round, s);
                return 1;
            }
            double max_diff = 0.0;
            const bool same_size = want.size() == got[s].size();
            if (same_size)
                for (size_t i = 0; i < want.size(); ++i)
                    max_diff = std::max(max_diff, (double)std::fabs(want[i] - got[s][i]));
            const bool same =
                same_size &&
                (tolerance > 0.0
                     ? max_diff <= tolerance
                     : std::memcmp(want.data(), got[s].data(), want.size() * sizeof(float)) == 0);
            if (!same) {
                std::fprintf(
                    stderr, "round %d stream %zu (%zu chunks): %zu vs %zu samples, max |diff| %g\n",
                    round, s, streams[s].size(), got[s].size(), want.size(), max_diff);
                ++failures;
            }
        }
    }
    if (failures) {
        std::fprintf(stderr, "FAIL: %d stream(s) differ from single-stream decoding\n", failures);
        return 1;
    }
    std::printf(
        "ok: %d streams x 2 rounds %s single-stream decoding\n", n_streams,
        tolerance > 0.0 ? "within tolerance of" : "identical to");
    return 0;
}
