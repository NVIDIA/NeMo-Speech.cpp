// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Bit-exact port of rand 0.9.4 StdRng (rand_core 0.9.5 seed_from_u64 + BlockRng, rand_chacha
// 0.9.0 ChaCha12) and rand_distr 0.5.1 Normal<f32> (MIT OR Apache-2.0, The Rand Project
// Developers).
//
// This reproduces the Phonon TTS reference noise source (ptts::flow_lm::NormalRng):
//
//     let distr = rand_distr::Normal::new(0f32, temperature.sqrt());
//     let inner = rand::rngs::StdRng::seed_from_u64(seed);
//     sample() = inner.sample(distr)
//
// Both classes hold their whole state as plain members (no heap, no pointers), so a copy is a
// full snapshot: copy-assigning an earlier copy back rewinds the stream exactly.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace nemo_speech::tts::phonon {

// rand::rngs::StdRng == rand_chacha::ChaCha12Rng == rand_core::block::BlockRng<ChaCha12Core>.
//
// The core produces 4 ChaCha12 blocks (64 u32 words) per refill; the block counter is the
// 64-bit little-endian value in state words 12..13 and the stream id (nonce, words 14..15) is
// always 0 for seed_from_u64. Words are consumed in buffer order; next_u64 takes the low half
// first and may straddle a refill (last word of the old buffer + first word of the new one).
class StdRng {
   public:
    using Seed = std::array<uint8_t, 32>;

    // rand_core SeedableRng::seed_from_u64: PCG32 expansion of `seed` into the 32-byte key.
    explicit StdRng(uint64_t seed);

    // SeedableRng::from_seed: the raw 32-byte ChaCha key, nonce 0, block counter 0.
    static StdRng from_seed(const Seed& seed);

    uint32_t next_u32();
    uint64_t next_u64();

    // rand StandardUniform for f64: (next_u64() >> 11) * 2^-53, in [0, 1).
    double random_f64();
    // rand Open01 for f64: (next_u64() >> 12) as mantissa of [1, 2), minus (1 - EPSILON/2).
    double open01_f64();

   private:
    StdRng() = default;
    void refill();  // ChaCha12Core::generate: 4 blocks into results_, advance counter by 4.

    static constexpr size_t kResultsLen = 64;

    std::array<uint32_t, 8> key_{};
    uint64_t block_pos_ = 0;  // counter of the first block of the next refill
    std::array<uint32_t, kResultsLen> results_{};
    size_t index_ = kResultsLen;  // BlockRng::new starts "empty" so the first draw refills
};

// rand_distr::StandardNormal sample for f64 (ziggurat with ZIG_NORM_X / ZIG_NORM_F). The f32
// StandardNormal in rand_distr 0.5 is exactly this value cast to f32.
double standard_normal_f64(StdRng& rng);

// ptts::flow_lm::NormalRng: Normal<f32>(0, sqrt(temperature)) drawn from StdRng(seed).
class NormalRng {
   public:
    // Throws std::invalid_argument when sqrt(temperature) is not finite (negative, NaN or inf
    // temperature), matching rand_distr's Normal::new BadVariance error. temperature == 0 is
    // valid: every sample is 0.0f but RNG draws are still consumed exactly as in Rust.
    NormalRng(float temperature, uint64_t seed);

    float sample();
    void fill(float* out, size_t n);

    float mean() const { return mean_; }
    float std_dev() const { return std_dev_; }
    const StdRng& rng() const { return rng_; }

   private:
    StdRng rng_;
    float mean_ = 0.0f;
    float std_dev_ = 0.0f;
};

}  // namespace nemo_speech::tts::phonon
