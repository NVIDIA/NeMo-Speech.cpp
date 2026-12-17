// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// JSON of speech-LLM result details, shared by the C ABI (nemo_speech_asr_result_details_json)
// and the HTTP chat API, whose transcription object selects a subset of the fields.
#pragma once

#include <string>
#include <string_view>

#include "json_writer.h"
#include "types.h"

namespace nemo_speech::asr {

// Version of the canonical word segmentation the word timestamps follow.
inline constexpr const char* kSpeechLmCanonicalWordVersion = "nemo-ctc-sot-v1";

// schema_version, task, transcript_origin, language, duration and text.
void write_speechlm_summary(
    json::Writer& json, const SpeechLmDetails& details, std::string_view task);

// One word object: word, word_index, start and end (s), then speaker ("spk:N"), speaker_slot
// and speaker_confidence when set; `display` adds display and joins_previous when set.
void write_speechlm_word(json::Writer& json, const SpeechLmWord& word, bool display);

// The word_timestamp_alignment fields after its status: model, canonical_word_version,
// frame_stride_seconds (when known) and failure_reason.
void write_speechlm_alignment_fields(json::Writer& json, const SpeechLmDetails& details);

// diarization_timestamps, diarization_frame_seconds (when known) and speaker_word_timestamps
// (words as write_speechlm_word writes them).
void write_speechlm_speakers(json::Writer& json, const SpeechLmDetails& details, bool display);

// Every detail field as one object: the summary, words, word_timestamp_alignment (requested,
// status and the alignment fields), unaligned_words, the speaker fields, warnings and usage.
std::string speechlm_details_json(const SpeechLmDetails& details);

}  // namespace nemo_speech::asr
