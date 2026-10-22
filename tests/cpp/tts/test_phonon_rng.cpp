// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Dumps the Phonon NormalRng stream for bitwise comparison against the Rust reference
// (ptts::flow_lm::NormalRng, rand 0.9.4 StdRng + rand_distr 0.5.1 Normal<f32>).
//
// Usage: test_phonon_rng <seed> <temperature> <count> [mode]
//   mode (default "normal"):
//     normal   one sample per line, f32 bit pattern as 8 hex digits
//     chunk:N  same stream as "normal", drawn with fill() in chunks of N; before each chunk the
//              generator is snapshotted, a speculative chunk is drawn, and the snapshot restored
//              (the runtime's rewind pattern); the redrawn chunk must equal the speculative one
//     u32      raw StdRng::next_u32 words (8 hex digits); temperature ignored
//     u64      raw StdRng::next_u64 words (16 hex digits); temperature ignored
//     mixed    i-th draw is next_u32 if i % 3 == 0 else next_u64 (5 words per 3 draws, so it
//              hits the next_u64 refill-straddle case); 8 or 16 hex digits; temperature ignored
//     probe    draws <count> samples silently, then prints the underlying StdRng's next
//              next_u64 (16 hex digits): checks RNG consumption even when temperature == 0
//
// Build: g++ -std=c++17 -O2 -I src src/tts/phonon/rng.cpp tests/cpp/tts/test_phonon_rng.cpp

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "tts/phonon/rng.h"

using nemo_speech::tts::phonon::NormalRng;
using nemo_speech::tts::phonon::StdRng;

namespace {

uint32_t
f32_bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

void
print_samples(const float* v, size_t n) {
    for (size_t k = 0; k < n; ++k) {
        std::printf("%08" PRIx32 "\n", f32_bits(v[k]));
    }
}

}  // namespace

int
main(int argc, char** argv) {
    if (argc < 4 || argc > 5) {
        std::fprintf(
            stderr, "usage: %s <seed> <temperature> <count> [normal|chunk:N|u32|u64|mixed|probe]\n",
            argv[0]);
        return 2;
    }
    const uint64_t seed = std::strtoull(argv[1], nullptr, 10);
    const float temperature = std::strtof(argv[2], nullptr);
    const size_t count = static_cast<size_t>(std::strtoull(argv[3], nullptr, 10));
    const std::string mode = argc == 5 ? argv[4] : "normal";

    if (mode == "u32" || mode == "u64" || mode == "mixed") {
        StdRng rng(seed);
        for (size_t i = 0; i < count; ++i) {
            const bool use_u32 = mode == "u32" || (mode == "mixed" && i % 3 == 0);
            if (use_u32) {
                std::printf("%08" PRIx32 "\n", rng.next_u32());
            } else {
                std::printf("%016" PRIx64 "\n", rng.next_u64());
            }
        }
        return 0;
    }

    NormalRng rng(temperature, seed);
    if (mode == "normal") {
        for (size_t i = 0; i < count; ++i) {
            std::printf("%08" PRIx32 "\n", f32_bits(rng.sample()));
        }
        return 0;
    }
    if (mode == "probe") {
        for (size_t i = 0; i < count; ++i) {
            rng.sample();
        }
        StdRng inner = rng.rng();
        std::printf("%016" PRIx64 "\n", inner.next_u64());
        return 0;
    }
    if (mode.rfind("chunk:", 0) == 0) {
        const size_t chunk = static_cast<size_t>(std::strtoull(mode.c_str() + 6, nullptr, 10));
        if (chunk == 0) {
            std::fprintf(stderr, "chunk size must be > 0\n");
            return 2;
        }
        std::vector<float> speculative(chunk);
        std::vector<float> real(chunk);
        for (size_t done = 0; done < count;) {
            const size_t n = std::min(chunk, count - done);
            const NormalRng snapshot = rng;  // copy = full state snapshot
            rng.fill(speculative.data(), n);
            rng = snapshot;  // rewind
            rng.fill(real.data(), n);
            if (std::memcmp(speculative.data(), real.data(), n * sizeof(float)) != 0) {
                std::fprintf(stderr, "snapshot/restore mismatch at sample %zu\n", done);
                return 1;
            }
            print_samples(real.data(), n);
            done += n;
        }
        return 0;
    }
    std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 2;
}
