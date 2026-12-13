// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <iostream>
#include <stdexcept>
#include <string>

#if defined(NEMO_SPEECH_REGISTRY_ASR)
#include "asr_realtime.h"
#endif
#include "engine_registry.h"
#include "http_server.h"

#if defined(NEMO_SPEECH_REGISTRY_ASR)
static void
check_asr_session() {
    using namespace nemo_speech;
    asr::AsrRequestOptions opts;
    int rate = 16000;
    http::update_asr_session(
        json::Value::parse(R"({"sample_rate":32000,"word_timestamps":true})"), true, rate, opts);
    for (const char* message :
         {R"({"sample_rate":1.5})", R"({"sample_rate":16000.5})", R"({"sample_rate":1e50})",
          R"({"sample_rate":"16000"})",
          R"({"sample_rate":8000,"word_timestamps":false,"speech_contexts":{}})",
          R"({"sample_rate":8000,"endpointing_ms":1e60})",
          R"({"word_timestamps":false,"max_speaker_count":1e40})",
          R"({"speaker_diarization":true})"}) {
        bool rejected = false;
        try {
            http::update_asr_session(json::Value::parse(message), false, rate, opts);
        }
        catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected || rate != 32000 || !opts.enable_word_time_offsets ||
            opts.enable_speaker_diarization)
            throw std::runtime_error("failed update corrupted ASR session");
    }
    http::RealtimeTranscript state;
    asr::Result result;
    auto& text = result.alternatives.emplace_back().transcript;
    result.is_final = false;
    text = "I";
    state.event(result, "1", false);
    text = "I know";
    auto event = state.event(result, "2", false);
    if (event.bool_or("replace", true) || event.string_or("delta") != " know")
        throw std::runtime_error("prefix extension lost");
    text = "We know";
    event = state.event(result, "3", false);
    if (!event.bool_or("replace") || event.string_or("delta") != text)
        throw std::runtime_error("non-prefix revision appended");
    result.is_final = true;
    state.event(result, "4", false);
    result.late_punctuation = "?";
    text.clear();
    event = state.event(result, "5", false);
    if (event.string_or("late_punctuation_target") != "4" ||
        event.string_or("late_punctuation") != "?")
        throw std::runtime_error("late punctuation lost at EOS");
}
#endif

int
main() {
#if defined(NEMO_SPEECH_REGISTRY_ASR)
    check_asr_session();
#endif
    nemo_speech::EngineRegistry engines;
    nemo_speech::http::ServerConfig config;
    config.threads = 1;
    config.preempt_tts = true;

    bool rejected = false;
    try {
        nemo_speech::http::Server server(engines, config);
    }
    catch (const std::invalid_argument& error) {
        if (std::string(error.what()).find("http.threads >= 2") != std::string::npos) {
            rejected = true;
        } else {
            std::cerr << "FAIL: unexpected validation error: " << error.what() << '\n';
            return 1;
        }
    }
    if (!rejected) {
        std::cerr << "FAIL: single-worker TTS preemption was accepted\n";
        return 1;
    }

    config.threads = 2;
    try {
        nemo_speech::http::Server server(engines, config);
    }
    catch (const std::exception& error) {
        std::cerr << "FAIL: two-worker TTS preemption was rejected: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
