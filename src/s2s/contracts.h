// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>

namespace nemo_speech::s2s {

// EarTTS reserves two template sequences and two sequences per conversation.
int voicechat_stream_limit();
void validate_stream_count(int count);

struct VoiceChatDimensions {
    int perception_width, llm_width, aux_width;
    int llm_vocab, aux_vocab, function_vocab;
    int tts_width, side_width, subword_rows;
    int prompt_width, prompt_quantizers;
    int side_quantizers, codec_quantizers;
    int side_codebook, codec_codebook;

    void validate(std::array<int, 5> markers) const {
        if (llm_width <= 0 || perception_width != llm_width || aux_width != llm_width)
            throw std::invalid_argument("S2S perception, LLM and auxiliary widths disagree");
        if (llm_vocab <= 0 || llm_vocab != aux_vocab || function_vocab <= 0 ||
            function_vocab > llm_vocab || subword_rows < llm_vocab)
            throw std::invalid_argument("S2S LLM, auxiliary and EarTTS vocabularies disagree");
        std::sort(markers.begin(), markers.end());
        if (markers.front() < 0 || markers.back() >= function_vocab ||
            std::adjacent_find(markers.begin(), markers.end()) != markers.end())
            throw std::invalid_argument("S2S special token IDs are invalid or ambiguous");
        if (tts_width <= 0 || tts_width != side_width ||
            (prompt_width != 0 && prompt_width != tts_width))
            throw std::invalid_argument("S2S EarTTS backbone, side and prompt widths disagree");
        if (side_quantizers <= 0 || side_quantizers != prompt_quantizers ||
            side_quantizers != codec_quantizers || side_codebook <= 0 ||
            side_codebook != codec_codebook)
            throw std::invalid_argument("S2S EarTTS prompt, sampler and codec codebooks disagree");
    }
};

// Two copies of the formatted prompt, each including BOS and EOS. Leave
// enough context for at least one full input chunk, including the first reply.
inline int
prompt_positions(size_t body_tokens, int capacity, int steps_per_call) {
    if (capacity < 4 + steps_per_call ||
        body_tokens > static_cast<size_t>((capacity - steps_per_call) / 2 - 2))
        throw std::invalid_argument("S2S instructions exceed the available LLM context");
    return 2 * (static_cast<int>(body_tokens) + 2);
}

}  // namespace nemo_speech::s2s
