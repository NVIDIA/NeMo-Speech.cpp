// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// The pinned model index (models/index.json, installed as share/nemo-speech/model-index.json) and
// the model cache that the nemo-speech CLI and the Python package share: index validation, model
// and role selection, and installing artifacts into the cache (lock, partial download, size and
// SHA-256 verification, tokenizer extraction). The caller downloads: the CLI with curl, the Python
// package through huggingface_hub.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nemo_speech::model_store {

// A reference names no local path, index entry or cached artifact (the CLI's missing_model error).
class MissingModelError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

// The model index is malformed or fails validation.
class InvalidIndexError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

// The artifact roles of the index. asr_encoder: a speech-LLM decoder's encoder file, installed next
// to it; draft: a speech-LLM draft model (asr.salm.dflash_path); tokenizer: a directory extracted
// from an archive. The others are model files.
inline constexpr const char* kRoles[] = {"asr", "asr_encoder", "draft",    "diarization",
                                         "tts", "codec",       "tokenizer"};
inline bool
is_directory_role(const std::string& role) {
    return role == "tokenizer";
}

struct ByteRange {
    uint64_t start = 0;
    uint64_t end = 0;  // inclusive
};

// One download: `filename` of Hugging Face repository `repo` at commit `revision`, or its `ranges`
// concatenated in order, written to `output`. A whole-file download may continue the bytes `output`
// holds. `size` is the size of the complete `output`.
struct FetchRequest {
    std::string repo;
    std::string revision;
    std::string filename;
    std::vector<ByteRange> ranges;
    uint64_t size = 0;
    std::filesystem::path output;
};
using Fetch = std::function<void(const FetchRequest&)>;

struct Options {
    std::filesystem::path index;  // model-index.json (index_path()); empty: missing
    Fetch fetch;                  // downloads a missing artifact; empty: cached artifacts only
    bool notices = true;          // download, license and verification notices on stderr
    bool verbose = false;         // also report cache hits
};

struct InstalledArtifact {
    std::string repo;
    std::string role;
    std::string revision;
    std::filesystem::path path;
    bool cached = false;  // installed before; nothing was downloaded
};

// NEMO_SPEECH_MODEL_INDEX, else share/nemo-speech/model-index.json under the installation `prefix`
// when it exists; empty when neither is there.
std::filesystem::path index_path(const std::filesystem::path& prefix);
// NEMO_SPEECH_MODEL_DIR, else the platform's user cache directory.
std::filesystem::path cache_root();

// An existing local file (directory) `reference`, as an absolute path. Otherwise the artifact for
// `role` of the index entry that `reference` names (repository ID or alias), or of the index
// default for `role` when `reference` is empty, installed into the cache; with_encoder: a
// speech-LLM decoder (role "asr") also installs the encoder file it loads from its directory.
// nullopt when `reference` names neither a local path nor an index entry.
std::optional<std::filesystem::path> resolve(
    const std::string& reference, const std::string& role, bool directory, bool with_encoder,
    const std::string& description, const Options& options);
// The error for a reference that resolve() found neither locally nor in the index.
MissingModelError unknown_reference(
    const std::string& reference, const std::string& description, bool directory);

// Every artifact of the index entry `reference` names and of its companions, installed.
std::vector<InstalledArtifact> pull(const std::string& reference, const Options& options);

// The repository ID and aliases of the index entry `reference` names, or of the index default for
// `role` when `reference` is empty; none when it names a local file or no entry, or there is no
// index.
std::vector<std::string> model_names(
    const std::string& reference, const std::string& role, const std::filesystem::path& index);
// The index for `nemo-speech model list`: as JSON, and as text.
std::string models_json(const std::filesystem::path& index);
std::string models_text(const std::filesystem::path& index);

}  // namespace nemo_speech::model_store
