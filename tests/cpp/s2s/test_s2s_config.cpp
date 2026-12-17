// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// VoiceChat configuration checks.
//
//   test_s2s_config             -> step geometry validation, the perception rows each model
//                                  step reads, whole characters in the agent text, and device
//                                  selection (no model)
//   test_s2s_config MODEL_DIR   -> also: tuning keys the caller sets win over the model's values,
//                                  over the environment, and the model's frame geometry; warmup
//                                  within a short step budget
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "parameter_parser.h"
#include "pipeline.h"
#include "runtime.h"
#include "utf8_text.h"
#include "voicechat.h"

namespace s2s = nemo_speech::s2s;

namespace {

int failures = 0;

void
check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// The std::invalid_argument message of `f`, or "" when it does not throw one.
std::string
rejection(const std::function<void()>& f) {
    try {
        f();
    }
    catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

std::string
validate_with(const std::function<void(s2s::S2SPipelineConfig&)>& edit) {
    s2s::S2SPipelineConfig c;
    edit(c);
    return rejection([&] { c.validate(); });
}

void
check_geometry() {
    check(validate_with([](auto&) {}).empty(), "the defaults are valid");
    check(
        validate_with([](auto& c) {
            c.max_chunks_for_inference = 70;  // 89600 samples, the longest perception window
        }).empty(),
        "a window of exactly the longest perception bucket is valid");
    check(
        validate_with([](auto& c) {
            c.max_chunks_for_inference = 71;
        }).find("max_chunks_for_inference") != std::string::npos,
        "a window longer than the perception buckets (71 x 1280) is refused");
    check(
        !validate_with([](auto& c) { c.max_chunks_for_inference = INT_MAX; }).empty(),
        "an overflowing window is refused");
    check(
        !validate_with([](auto& c) { c.steps_per_call = 0; }).empty(),
        "steps_per_call 0 is refused");
    check(
        !validate_with([](auto& c) {
             c.steps_per_call = 4;
             c.max_chunks_for_inference = 3;
         }).empty(),
        "a window shorter than one output is refused");
    check(!validate_with([](auto& c) { c.max_steps = 0; }).empty(), "max_steps 0 is refused");
    check(
        !validate_with([](auto& c) { c.guidance_scale = INFINITY; }).empty(),
        "a non-finite guidance_scale is refused");

    // The step length is the model's frame, not a tuning key.
    s2s::S2SPipelineConfig keys;
    nemo_speech::common::ParameterParser parser;
    parser.Register("s2s", keys);
    check(
        !rejection([&] { parser.Set("s2s.samples_per_chunk", "1280"); }).empty(),
        "s2s.samples_per_chunk is not a key");

    // The shared configuration path of the C ABI and serve checks before anything is loaded.
    s2s::S2SPipelineConfig tuning;
    tuning.steps_per_call = 0;
    check(
        !rejection([&] {
             s2s::voicechat_config_from_model_dir("/nonexistent", 0, 1, tuning);
         }).empty(),
        "voicechat_config_from_model_dir validates the tuning");

    // The backbones reserve llama.cpp sequences per stream; more streams than their contexts
    // hold are refused before anything loads, also from the stream count argument (the C ABI's
    // typed field, serve's --s2s-max-streams) and the s2s.max_streams key.
    const int most = s2s::S2SPipelineConfig::max_streams_limit();
    check(most >= s2s::S2SPipelineConfig::kDefaultMaxStreams, "the default stream count fits");
    check(
        validate_with([&](auto& c) { c.max_streams = most; }).empty(),
        "the most streams the backbones hold are valid");
    check(
        validate_with([&](auto& c) { c.max_streams = most + 1; }).find("max_streams") !=
            std::string::npos,
        "more streams than the backbones hold are refused");
    check(!validate_with([](auto& c) { c.max_streams = 0; }).empty(), "max_streams 0 is refused");
    check(
        rejection([&] {
            s2s::voicechat_config_from_model_dir("/nonexistent", 0, most + 1);
        }).find("max_streams") != std::string::npos,
        "voicechat_config_from_model_dir validates the stream count");
    s2s::VoiceChatServerConfig server;
    nemo_speech::common::ParameterParser server_keys;
    server_keys.Register("s2s", server);
    check(
        !rejection([&] { server_keys.Set("s2s.max_streams", std::to_string(most + 1)); }).empty(),
        "s2s.max_streams has the same limit");
}

// process_chunk() runs once step + steps_per_call frames of audio are buffered, gives perception
// the newest window_frames(step) of them, and runs model step step + k on window_row(step, k). Each
// step must read its own frame, also where the window starts rolling partway through a call
// (steps_per_call does not divide max_chunks_for_inference) and after a tool call advanced the
// decoder by single steps.
void
check_window_rows() {
    constexpr int kLongest =
        s2s::S2SPipelineConfig::kMaxWindowSamples / s2s::S2SPipelineConfig::kSamplesPerChunk;
    for (int steps = 1; steps <= kLongest; ++steps)
        for (int window = steps; window <= kLongest; ++window) {
            s2s::S2SPipelineConfig c;
            c.steps_per_call = steps;
            c.max_chunks_for_inference = window;
            bool ok = true;
            for (int step = 0; ok && step < 3 * window + steps; ++step) {
                const int frames = c.window_frames(step);
                ok = frames == std::min(step + steps, window);
                const int first = step + steps - frames;  // the frame on row 0
                for (int k = 0; ok && k < steps; ++k) {
                    const int row = c.window_row(step, k);
                    ok = row >= 0 && row < frames && first + row == step + k;
                }
            }
            check(
                ok, "steps_per_call " + std::to_string(steps) + ", max_chunks_for_inference " +
                        std::to_string(window) + ": every model step reads its own frame");
        }
}

// The agent's text is token pieces of a byte-level vocabulary, which can end inside a character
// (with steps_per_call 1 an output carries one token). Each output has whole characters, and the
// outputs add up to the text wherever the pieces split it; an incomplete last character is
// dropped and invalid bytes become U+FFFD (utf8_finish).
void
check_output_text() {
    using nemo_speech::common::utf8_finish;
    using nemo_speech::common::utf8_lossy;
    using nemo_speech::common::Utf8Stream;
    const auto valid = [](const std::string& s) { return utf8_lossy(s) == s; };
    const std::string texts[] = {
        "caf\xC3\xA9 \xE2\x82\xAC"
        "5",                                         // 2- and 3-byte characters
        "\xE6\x97\xA5\xE6\x9C\xAC\xF0\x9F\x98\x80",  // CJK and a 4-byte emoji
        "a\xFF"
        "b\xE2\x82"
        "c\xC3",  // an invalid byte, a truncated character, an incomplete end
    };
    check(
        utf8_finish(texts[2]) ==
            "a\xEF\xBF\xBD"
            "b\xEF\xBF\xBD"
            "c",
        "invalid bytes are replaced and an incomplete end is dropped");
    for (size_t t = 0; t < std::size(texts); ++t) {
        const std::string_view text = texts[t];
        const std::string whole = utf8_finish(text);
        const std::string name = "agent text " + std::to_string(t);
        Utf8Stream bytes;
        std::string joined;
        bool ok = true;
        for (size_t i = 0; i < text.size(); ++i) {
            const std::string piece = bytes.push(text.substr(i, 1));
            ok = ok && valid(piece);
            joined += piece;
        }
        check(ok && joined == whole, name + " in one-byte pieces");
        for (size_t at = 0; at <= text.size(); ++at) {
            Utf8Stream two;
            const std::string first = two.push(text.substr(0, at));
            const std::string second = two.push(text.substr(at));
            check(
                valid(first) && valid(second) && first + second == whole,
                name + " split at byte " + std::to_string(at));
        }
    }
}

// require_cuda_device() selects GPUs by the ordinal BackendManager uses (discrete and integrated
// GPUs in registry order) and accepts exactly the CUDA ones.
void
check_devices() {
    ggml_backend_load_all();
    check(!rejection([] { s2s::require_cuda_device(-1); }).empty(), "the CPU is refused");
    int gpus = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU)
            continue;
        const int ordinal = gpus++;
        check(ggml_runtime::gpu_device(ordinal) == dev, "GPU ordinals follow the registry");
        const bool cuda =
            std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0;
        check(
            rejection([&] { s2s::require_cuda_device(ordinal); }).empty() == cuda,
            "GPU " + std::to_string(ordinal) + " is accepted exactly when it is a CUDA device");
    }
    check(ggml_runtime::gpu_device(gpus) == nullptr, "no GPU past the last one");
    check(
        rejection([&] { s2s::require_cuda_device(gpus); }).find("no GPU") != std::string::npos,
        "a missing GPU is refused");
}

void
set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// Channel weights and guidance the caller sets are kept; unset ones come from the model. The
// environment does not override the caller's settings. Warmup stays within max_steps.
void
check_model_values(const char* model_dir) {
    set_env("LLM_TEMPERATURE", "0.9");
    set_env("MAX_TOOL_TOKENS", "7");
    set_env("S2S_MAX_STREAMS", "3");
    s2s::S2SPipelineConfig tuning;
    tuning.guidance_scale = 0.375f;
    tuning.user_channel_weight = 0.75f;
    tuning.max_steps = 7;  // not a whole number of outputs
    s2s::VoiceChat vc(s2s::voicechat_config_from_model_dir(model_dir, 0, 1, tuning));
    const auto& c = vc.config();
    check(c.guidance_scale == 0.375f, "a set guidance_scale is kept");
    check(c.user_channel_weight == 0.75f, "a set user_channel_weight is kept");
    check(
        std::isfinite(c.text_channel_weight) && std::isfinite(c.function_channel_weight),
        "unset channel weights take the model's values");
    check(
        c.temperature == tuning.temperature && c.max_tool_tokens == tuning.max_tool_tokens &&
            c.max_streams == 1,
        "the environment does not override the caller's settings");
    check(
        vc.samples_per_step() == c.steps_per_call * s2s::S2SPipelineConfig::kSamplesPerChunk,
        "a step is steps_per_call model frames");

    // The warmup conversation ends at the step budget and releases its stream (max_streams 1).
    try {
        vc.warmup();
    }
    catch (const std::exception& e) {
        check(false, std::string("warmup within max_steps: ") + e.what());
    }
    const auto stream = vc.create_stream();
    const std::vector<float> silence(static_cast<size_t>(vc.samples_per_step()), 0.0f);
    int outputs = 0;
    try {
        for (; outputs < 10; ++outputs)
            vc.process_chunk(*stream, silence.data(), static_cast<int>(silence.size()));
    }
    catch (const std::runtime_error&) {
    }
    vc.end_stream(*stream);
    check(
        outputs == (c.max_steps + c.steps_per_call - 1) / c.steps_per_call,
        "a conversation gets max_steps steps");
}

}  // namespace

int
main(int argc, char** argv) {
    check_geometry();
    check_window_rows();
    check_output_text();
    check_devices();
    if (argc > 1 && *argv[1])
        check_model_values(argv[1]);
    if (failures) {
        std::fprintf(stderr, "test_s2s_config: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_s2s_config: OK%s\n", argc > 1 && *argv[1] ? "" : " (no model)");
    return 0;
}
