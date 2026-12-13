// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "s2s/voicechat.h"

using namespace nemo_speech::s2s;

namespace {

void
require(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(what);
}

template <class Fn>
void
invalid(Fn fn) {
    try {
        fn();
    }
    catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid input accepted");
}

void
override_streams(const char* value) {
#ifdef _WIN32
    _putenv_s("S2S_MAX_STREAMS", value ? value : "");
#else
    if (value)
        setenv("S2S_MAX_STREAMS", value, 1);
    else
        unsetenv("S2S_MAX_STREAMS");
#endif
}

void
check_configuration() {
    override_streams(nullptr);
    const int limit = voicechat_stream_limit();
    validate_stream_count(limit);
    invalid([&] { validate_stream_count(limit + 1); });
    invalid([] { validate_stream_count(0); });
    override_streams("2");
    require(
        voicechat_config_from_model_dir("model", -1, 1).pipeline.max_streams == 2,
        "stream override ignored");
    override_streams("2x");
    invalid([] { voicechat_config_from_model_dir("model", -1, 1); });
    override_streams("999999999999999999");
    invalid([] { voicechat_config_from_model_dir("model", -1, 1); });
    override_streams(nullptr);

    require(prompt_positions(1000, 5120, 2) == 2004, "duplicated prompt size");
    require(prompt_positions(2557, 5120, 2) == 5118, "last complete step");
    invalid([] { prompt_positions(2558, 5120, 2); });
    invalid([] { prompt_positions(SIZE_MAX, 5120, 2); });

    const VoiceChatDimensions valid{4480,   4480, 4480, 131072, 131072, 131072, 1152, 1152,
                                    131073, 1152, 31,   31,     31,     1024,   1024};
    const std::array<int, 5> markers{1, 2, 12, 20, 21};
    valid.validate(markers);
    invalid([&] { valid.validate({1, 2, 12, 20, 20}); });
    invalid([&] { valid.validate({1, 2, 12, 20, 131072}); });
    for (auto member :
         {&VoiceChatDimensions::perception_width, &VoiceChatDimensions::aux_width,
          &VoiceChatDimensions::llm_vocab, &VoiceChatDimensions::side_width,
          &VoiceChatDimensions::prompt_width, &VoiceChatDimensions::prompt_quantizers,
          &VoiceChatDimensions::codec_quantizers, &VoiceChatDimensions::codec_codebook}) {
        auto bad = valid;
        --(bad.*member);
        invalid([&] { bad.validate(markers); });
    }
}

}  // namespace

int
main() {
    try {
        check_configuration();
        std::cout << "VoiceChat checks passed\n";
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
