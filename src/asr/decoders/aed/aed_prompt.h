// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Canary decoder prompts (NeMo's "canary" and "canary2" prompt formats).
//
//   canary   (canary-1b):       <|startoftranscript|> <|src|> <|transcribe|>|<|translate|> <|tgt|>
//                               <|pnc|>|<|nopnc|>
//   canary2  (canary-1b-flash): <|startofcontext|> <|startoftranscript|> <|emo:undefined|> <|src|>
//                               <|tgt|> <|pnc|>|<|nopnc|> <|noitn|> <|timestamp|>|<|notimestamp|>
//                               <|nodiarize|>
#pragma once

#include <string>
#include <vector>

#include "aed_tokenizer.h"

namespace nemo_speech::asr {

// What a request asks Canary to do: ASR when target == source, speech translation otherwise.
struct AedTask {
    std::string source_lang;  // "en", "de", ...; region suffixes ("en-US") are accepted
    std::string target_lang;  // empty = source_lang
    bool pnc = true;          // punctuation and capitalization
    bool timestamps = false;  // word timestamps (canary2 only)
};

// Base language code: "en-US" -> "en", "EN" -> "en".
std::string aed_base_language(const std::string& code);

// Base-language pair accepted by Canary, assuming both languages are in the model's vocabulary.
bool aed_supports_pair(const std::string& source, const std::string& target);

// Prompt ids for `task`; throws std::invalid_argument for unsupported languages, formats or a
// timestamp request on a format without timestamps.
std::vector<int32_t> aed_build_prompt(
    const std::string& prompt_format, const AedTokenizer& tokenizer,
    const std::vector<std::string>& languages, const AedTask& task);

}  // namespace nemo_speech::asr
