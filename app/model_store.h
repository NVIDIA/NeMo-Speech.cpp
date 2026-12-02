// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <string>
#include <vector>

struct PulledModelArtifact {
    std::string repo;
    std::string role;
    std::filesystem::path path;
    bool cached = false;
};

// with_encoder: resolving an indexed speech-LLM decoder (role "asr") also fetches the encoder file
// it names; false for a caller that sets its own encoder.
std::filesystem::path resolve_indexed_model_file(
    const std::string& reference, const std::string& role, const std::string& description,
    bool with_encoder = true);
std::filesystem::path resolve_indexed_model_directory(
    const std::string& reference, const std::string& role, const std::string& description);

std::vector<PulledModelArtifact> pull_indexed_model(const std::string& repo);
// The repository ID and aliases of the index entry `reference` names, or of the index's default
// model for `role` when `reference` is empty; none when it names no entry (a local path) or there
// is no index.
std::vector<std::string> indexed_model_names(const std::string& reference, const std::string& role);
std::string indexed_models_json();
std::string indexed_models_text();
std::filesystem::path model_downloader_executable();
