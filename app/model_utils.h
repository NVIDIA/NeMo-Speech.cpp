// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <functional>
#include <string>

std::filesystem::path require_model_file(const std::string& path, const std::string& description);
std::filesystem::path require_model_directory(
    const std::string& path, const std::string& description);

std::filesystem::path resolve_model_file(
    const std::string& reference, const std::string& role, const std::string& description);
std::filesystem::path resolve_model_directory(
    const std::string& reference, const std::string& role, const std::string& description);
// asr.salm.resolve_draft for the apps: a local file, or an indexed draft model (downloaded on use).
std::function<std::string(const std::string&)> draft_model_resolver();

std::string inspect_gguf_json(const std::filesystem::path& path);
