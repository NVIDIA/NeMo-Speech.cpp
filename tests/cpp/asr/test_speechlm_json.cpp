// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Speech-LLM details as the C ABI returns them (nemo_speech_asr_result_details_json). The HTTP
// transcription object, which writes a subset with the same writers, is checked by
// test_chat_api.
#include <cstdio>
#include <string>

#include "speechlm_json.h"

namespace asr = nemo_speech::asr;

namespace {

int failures = 0;

void
check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

asr::SpeechLmWord
word(const char* text, int index, double start, double end) {
    asr::SpeechLmWord w;
    w.word = text;
    w.word_index = index;
    w.start = start;
    w.end = end;
    return w;
}

}  // namespace

int
main() {
    asr::SpeechLmDetails d;
    d.text = "<spk:0>你好 world.";
    d.language = "zh";
    d.task = "translate";
    d.duration_seconds = 2.0;
    d.timestamps_requested = true;
    d.alignment_status = "aligned";
    d.alignment_model = "ctc";
    d.frame_stride_seconds = 0.04;
    auto ni = word("你", 0, 0.42, 0.6);
    ni.speaker = 0;
    ni.speaker_slot = 1;
    ni.speaker_confidence = 0.5f;
    auto hao = word("好", 1, 0.6, 0.81);
    hao.joins_previous = true;
    auto world = word("world", 2, 0.82, 1.31);
    world.display = "world.";
    d.words = {ni, hao, world};
    d.unaligned_words = 1;
    d.speaker_words["spk:0"] = {ni};
    d.diarization = {{1, 0.4, 1.3}};
    d.warnings = {"one speaker"};
    d.prompt_tokens = 10;
    d.audio_tokens = 4;
    d.completion_tokens = 3;

    const std::string expected =
        R"({"schema_version":"1","task":"translate","transcript_origin":"llm","language":"zh",)"
        R"("duration":2.0,"text":"<spk:0>你好 world.","words":[)"
        R"({"word":"你","word_index":0,"start":0.42,"end":0.6,"speaker":"spk:0","speaker_slot":1,)"
        R"("speaker_confidence":0.5},)"
        R"({"word":"好","word_index":1,"start":0.6,"end":0.81,"joins_previous":true},)"
        R"({"word":"world","word_index":2,"start":0.82,"end":1.31,"display":"world."}],)"
        R"("word_timestamp_alignment":{"requested":true,"status":"aligned","model":"ctc",)"
        R"("canonical_word_version":"nemo-ctc-sot-v1","frame_stride_seconds":0.04,)"
        R"("failure_reason":null},"unaligned_words":1,)"
        R"("diarization_timestamps":[{"speaker":1,"start":0.4,"end":1.3}],)"
        R"("speaker_word_timestamps":{"spk:0":[{"word":"你","word_index":0,"start":0.42,)"
        R"("end":0.6,"speaker":"spk:0","speaker_slot":1,"speaker_confidence":0.5}]},)"
        R"("warnings":["one speaker"],)"
        R"("usage":{"prompt_tokens":10,"audio_tokens":4,"completion_tokens":3,"total_tokens":13}})";
    const std::string got = asr::speechlm_details_json(d);
    check(got == expected, "details JSON:\n  got      " + got + "\n  expected " + expected);

    // Without an alignment: status unavailable, unknown values null or left out.
    asr::SpeechLmDetails empty;
    empty.failure_reason = "empty_transcript";
    const std::string none = asr::speechlm_details_json(empty);
    check(
        none.find(R"("word_timestamp_alignment":{"requested":false,"status":"unavailable",)"
                  R"("model":null,"canonical_word_version":"nemo-ctc-sot-v1",)"
                  R"("failure_reason":"empty_transcript"})") != std::string::npos &&
            none.find("frame_stride_seconds") == std::string::npos &&
            none.find("diarization_frame_seconds") == std::string::npos,
        "unaligned details: " + none);

    if (failures)
        return 1;
    std::printf("speechlm_json: OK\n");
    return 0;
}
