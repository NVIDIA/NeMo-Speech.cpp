// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "speechlm_json.h"

namespace nemo_speech::asr {

void
write_speechlm_summary(json::Writer& json, const SpeechLmDetails& details, std::string_view task) {
    json.key("schema_version").string("1");
    json.key("task").string(task);
    json.key("transcript_origin")
        .string(details.transcript_origin.empty() ? "llm" : details.transcript_origin);
    json.key("language").string(details.language);
    json.key("duration").number(details.duration_seconds);
    json.key("text").string(details.text);
}

void
write_speechlm_word(json::Writer& json, const SpeechLmWord& word, bool display) {
    json.begin_object();
    json.key("word").string(word.word);
    json.key("word_index").integer(word.word_index);
    json.key("start").number(word.start);
    json.key("end").number(word.end);
    if (word.speaker >= 0)
        json.key("speaker").string("spk:" + std::to_string(word.speaker));
    if (word.speaker_slot >= 0)
        json.key("speaker_slot").integer(word.speaker_slot);
    if (word.speaker_confidence >= 0.0f)
        json.key("speaker_confidence").number(word.speaker_confidence);
    if (display && !word.display.empty())
        json.key("display").string(word.display);
    if (display && word.joins_previous)
        json.key("joins_previous").boolean(true);
    json.end_object();
}

void
write_speechlm_alignment_fields(json::Writer& json, const SpeechLmDetails& details) {
    json.key("model");
    details.alignment_model.empty() ? json.null() : json.string(details.alignment_model);
    json.key("canonical_word_version").string(kSpeechLmCanonicalWordVersion);
    if (details.frame_stride_seconds > 0.0)
        json.key("frame_stride_seconds").number(details.frame_stride_seconds);
    json.key("failure_reason");
    details.failure_reason.empty() ? json.null() : json.string(details.failure_reason);
}

void
write_speechlm_speakers(json::Writer& json, const SpeechLmDetails& details, bool display) {
    json.key("diarization_timestamps").begin_array();
    for (const auto& segment : details.diarization) {
        json.begin_object();
        json.key("speaker").integer(segment.speaker);
        json.key("start").number(segment.start);
        json.key("end").number(segment.end);
        json.end_object();
    }
    json.end_array();
    if (details.diarization_frame_seconds > 0.0)
        json.key("diarization_frame_seconds").number(details.diarization_frame_seconds);
    json.key("speaker_word_timestamps").begin_object();
    for (const auto& [label, words] : details.speaker_words) {  // std::map: labels in byte order
        json.key(label).begin_array();
        for (const auto& word : words) write_speechlm_word(json, word, display);
        json.end_array();
    }
    json.end_object();
}

std::string
speechlm_details_json(const SpeechLmDetails& details) {
    json::Writer json;
    json.begin_object();
    write_speechlm_summary(json, details, details.task);
    json.key("words").begin_array();
    for (const auto& word : details.words) write_speechlm_word(json, word, true);
    json.end_array();
    json.key("word_timestamp_alignment").begin_object();
    json.key("requested").boolean(details.timestamps_requested);
    json.key("status").string(details.alignment_status == "aligned" ? "aligned" : "unavailable");
    write_speechlm_alignment_fields(json, details);
    json.end_object();
    json.key("unaligned_words").integer(details.unaligned_words);
    write_speechlm_speakers(json, details, true);
    json.key("warnings").begin_array();
    for (const auto& warning : details.warnings) json.string(warning);
    json.end_array();
    json.key("usage").begin_object();
    json.key("prompt_tokens").integer(details.prompt_tokens);
    json.key("audio_tokens").integer(details.audio_tokens);
    json.key("completion_tokens").integer(details.completion_tokens);
    json.key("total_tokens").integer(details.prompt_tokens + details.completion_tokens);
    json.end_object();
    json.end_object();
    return json.take();
}

}  // namespace nemo_speech::asr
