// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "aed_prompt.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace nemo_speech::asr {

std::string
aed_base_language(const std::string& code) {
    std::string out;
    for (char c : code) {
        if (c == '-' || c == '_')
            break;
        out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

bool
aed_supports_pair(const std::string& source, const std::string& target) {
    return source == target || source == "en" || target == "en";
}

std::vector<int32_t>
aed_build_prompt(
    const std::string& prompt_format, const AedTokenizer& tokenizer,
    const std::vector<std::string>& languages, const AedTask& task) {
    const std::string src = aed_base_language(task.source_lang);
    const std::string tgt = task.target_lang.empty() ? src : aed_base_language(task.target_lang);
    auto supported = [&](const std::string& lang) {
        return std::find(languages.begin(), languages.end(), lang) != languages.end();
    };
    if (!supported(src)) {
        throw std::invalid_argument(
            "Canary does not support source language '" + task.source_lang + "'");
    }
    if (!supported(tgt)) {
        throw std::invalid_argument(
            "Canary does not support target language '" + task.target_lang + "'");
    }
    if (!aed_supports_pair(src, tgt)) {
        throw std::invalid_argument(
            "Canary only translates between English and another supported language");
    }
    auto id = [&](const std::string& piece) {
        const int v = tokenizer.special(piece);
        if (v < 0)
            throw std::invalid_argument("Canary tokenizer has no " + piece + " token");
        return static_cast<int32_t>(v);
    };
    if (prompt_format == "canary") {
        if (task.timestamps) {
            throw std::invalid_argument("this Canary model does not predict timestamps");
        }
        return {
            id("<|startoftranscript|>"), id("<|" + src + "|>"),
            id(src == tgt ? "<|transcribe|>" : "<|translate|>"), id("<|" + tgt + "|>"),
            id(task.pnc ? "<|pnc|>" : "<|nopnc|>")};
    }
    if (prompt_format == "canary2") {
        return {id("<|startofcontext|>"), id("<|startoftranscript|>"),
                id("<|emo:undefined|>"),  id("<|" + src + "|>"),
                id("<|" + tgt + "|>"),    id(task.pnc ? "<|pnc|>" : "<|nopnc|>"),
                id("<|noitn|>"),          id(task.timestamps ? "<|timestamp|>" : "<|notimestamp|>"),
                id("<|nodiarize|>")};
    }
    throw std::invalid_argument("unknown Canary prompt format '" + prompt_format + "'");
}

}  // namespace nemo_speech::asr
