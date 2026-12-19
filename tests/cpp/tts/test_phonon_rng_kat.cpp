// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Known-answer test for the Phonon noise source (rand 0.9.4 StdRng + rand_distr 0.5.1
// Normal<f32>, see src/tts/phonon/rng.h). The vectors in data/phonon/rng_kat.txt were produced by
// the Rust reference dumper (phonon-tools/rng_dump, which wraps ptts::flow_lm::NormalRng); the
// test itself has no Rust dependency.
//
// Usage: test_phonon_rng_kat <rng_kat.txt>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tts/phonon/rng.h"

namespace {

using nemo_speech::tts::phonon::NormalRng;
using nemo_speech::tts::phonon::StdRng;

int failures = 0;
int checks = 0;

void
fail(const std::string& what) {
    if (++failures <= 20) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

uint32_t
f32_bits(float v) {
    uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

std::string
hex(uint64_t v, int width) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%0*" PRIx64, width, v);
    return buf;
}

void
check_line(const std::string& line, int lineno) {
    std::istringstream in(line);
    std::string kind;
    in >> kind;
    const std::string where = "line " + std::to_string(lineno) + " (" + kind + ")";
    if (kind == "normal") {
        uint64_t seed = 0;
        std::string temp;
        size_t first = 0;
        in >> seed >> temp >> first;
        NormalRng rng(std::strtof(temp.c_str(), nullptr), seed);
        for (size_t i = 0; i < first; ++i) {
            rng.sample();
        }
        std::string want;
        for (size_t i = first; in >> want; ++i) {
            const uint32_t got = f32_bits(rng.sample());
            ++checks;
            if (hex(got, 8) != want) {
                fail(
                    where + " seed " + std::to_string(seed) + " T " + temp + " sample " +
                    std::to_string(i) + ": got " + hex(got, 8) + " want " + want);
            }
        }
    } else if (kind == "u32" || kind == "u64" || kind == "mixed") {
        uint64_t seed = 0;
        size_t first = 0;
        in >> seed >> first;
        StdRng rng(seed);
        // `first` is the absolute index of the first listed word: skip the draws before it.
        auto draw = [&](size_t i) {
            const bool use_u32 = kind == "u32" || (kind == "mixed" && i % 3 == 0);
            return use_u32 ? hex(rng.next_u32(), 8) : hex(rng.next_u64(), 16);
        };
        for (size_t i = 0; i < first; ++i) {
            draw(i);
        }
        std::string want;
        for (size_t i = first; in >> want; ++i) {
            const std::string got = draw(i);
            ++checks;
            if (got != want) {
                fail(
                    where + " seed " + std::to_string(seed) + " word " + std::to_string(i) +
                    ": got " + got + " want " + want);
            }
        }
    } else if (kind == "probe") {
        uint64_t seed = 0;
        std::string temp;
        size_t drawn = 0;
        std::string want;
        in >> seed >> temp >> drawn >> want;
        NormalRng rng(std::strtof(temp.c_str(), nullptr), seed);
        for (size_t i = 0; i < drawn; ++i) {
            rng.sample();
        }
        StdRng inner = rng.rng();
        const std::string got = hex(inner.next_u64(), 16);
        ++checks;
        if (got != want) {
            fail(
                where + " seed " + std::to_string(seed) + " T " + temp + " after " +
                std::to_string(drawn) + " samples: got " + got + " want " + want);
        }
    } else {
        fail(where + ": unknown record");
    }
}

// The runtime snapshots the generator (a plain copy), draws speculatively, and rewinds by
// assigning the copy back; the redraw must be bit-identical and continue the same stream.
void
check_copy_rewind() {
    for (float temperature : {0.3f, 1.0f, 0.0f}) {
        NormalRng reference(temperature, 4242424242424242ULL);
        std::vector<float> stream(500);
        reference.fill(stream.data(), stream.size());

        NormalRng rng(temperature, 4242424242424242ULL);
        std::vector<float> speculative(37), redrawn(37);
        size_t done = 0;
        while (done < stream.size()) {
            const size_t n = std::min(speculative.size(), stream.size() - done);
            const NormalRng snapshot = rng;
            rng.fill(speculative.data(), n);
            rng = snapshot;
            rng.fill(redrawn.data(), n);
            ++checks;
            if (std::memcmp(speculative.data(), redrawn.data(), n * sizeof(float)) != 0 ||
                std::memcmp(redrawn.data(), stream.data() + done, n * sizeof(float)) != 0) {
                fail(
                    "copy/rewind at T " + std::to_string(temperature) + " sample " +
                    std::to_string(done));
            }
            done += n;
        }
        // A copy is independent of the original.
        NormalRng a(temperature, 7);
        NormalRng b = a;
        const float first = a.sample();
        ++checks;
        if (f32_bits(b.sample()) != f32_bits(first)) {
            fail("copy is not independent at T " + std::to_string(temperature));
        }
    }
}

void
check_parameters() {
    NormalRng rng(0.25f, 1);
    ++checks;
    if (rng.mean() != 0.0f || rng.std_dev() != 0.5f) {
        fail("Normal(0, sqrt(0.25)) parameters");
    }
    for (float bad : {-1.0f, std::nanf(""), INFINITY}) {
        ++checks;
        bool threw = false;
        try {
            NormalRng r(bad, 1);
            (void)r;
        }
        catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) {
            fail("NormalRng accepted temperature " + std::to_string(bad));
        }
    }
}

}  // namespace

int
main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <rng_kat.txt>\n", argv[0]);
        return 2;
    }
    std::ifstream file(argv[1]);
    if (!file) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    std::string line;
    int lineno = 0;
    int records = 0;
    while (std::getline(file, line)) {
        ++lineno;
        if (line.empty() || line[0] == '#') {
            continue;
        }
        ++records;
        check_line(line, lineno);
    }
    if (records == 0) {
        std::fprintf(stderr, "no records in %s\n", argv[1]);
        return 1;
    }
    check_copy_rewind();
    check_parameters();
    std::printf("%d records, %d checks, %d failures\n", records, checks, failures);
    return failures == 0 ? 0 : 1;
}
