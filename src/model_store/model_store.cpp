// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "model_store.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "json.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace nemo_speech::model_store {
namespace {
namespace fs = std::filesystem;
using nemo_speech::json::Value;

struct ArchiveMember {
    std::string name;
    std::string sha256;
    uint64_t size = 0;
};

struct ArchiveRange {
    uint64_t start = 0;
    uint64_t end = 0;
    std::string stop_before;
};

struct Artifact {
    std::string role;
    std::string type;
    std::string filename;
    std::string revision;
    std::string directory;
    std::string sha256;
    uint64_t size = 0;
    uint64_t range_end = 0;
    std::string stop_before;
    std::vector<ArchiveMember> members;
    std::vector<ArchiveRange> ranges;
};

struct Model {
    std::string repo;
    std::vector<std::string> aliases;
    std::string revision;
    std::string license;
    std::string license_url;
    std::vector<std::string> companions;
    std::vector<Artifact> artifacts;
};

struct Index {
    std::map<std::string, std::string> defaults;
    std::vector<Model> models;
};

std::string
path_utf8(const fs::path& path) {
    return path.u8string();
}

uint32_t
rotate_right(uint32_t value, uint32_t count) {
    return (value >> count) | (value << (32 - count));
}

class Sha256 {
   public:
    void update(const unsigned char* data, size_t size) {
        total_size_ += size;
        while (size > 0) {
            const size_t count = std::min(size, block_.size() - block_size_);
            std::memcpy(block_.data() + block_size_, data, count);
            block_size_ += count;
            data += count;
            size -= count;
            if (block_size_ == block_.size()) {
                transform(block_.data());
                block_size_ = 0;
            }
        }
    }

    std::string finish() {
        const uint64_t bits = total_size_ * 8;
        block_[block_size_++] = 0x80;
        if (block_size_ > 56) {
            std::fill(block_.begin() + static_cast<ptrdiff_t>(block_size_), block_.end(), 0);
            transform(block_.data());
            block_size_ = 0;
        }
        std::fill(block_.begin() + static_cast<ptrdiff_t>(block_size_), block_.begin() + 56, 0);
        for (size_t i = 0; i < 8; ++i) block_[63 - i] = static_cast<unsigned char>(bits >> (i * 8));
        transform(block_.data());
        std::ostringstream output;
        output << std::hex << std::setfill('0');
        for (const uint32_t value : state_) output << std::setw(8) << value;
        return output.str();
    }

   private:
    void transform(const unsigned char* block) {
        static constexpr std::array<uint32_t, 64> constants = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2};
        std::array<uint32_t, 64> words{};
        for (size_t i = 0; i < 16; ++i) {
            words[i] = static_cast<uint32_t>(block[i * 4]) << 24 |
                       static_cast<uint32_t>(block[i * 4 + 1]) << 16 |
                       static_cast<uint32_t>(block[i * 4 + 2]) << 8 |
                       static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (size_t i = 16; i < words.size(); ++i) {
            const uint32_t s0 = rotate_right(words[i - 15], 7) ^ rotate_right(words[i - 15], 18) ^
                                (words[i - 15] >> 3);
            const uint32_t s1 = rotate_right(words[i - 2], 17) ^ rotate_right(words[i - 2], 19) ^
                                (words[i - 2] >> 10);
            words[i] = words[i - 16] + s0 + words[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (size_t i = 0; i < words.size(); ++i) {
            const uint32_t s1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
            const uint32_t choice = (e & f) ^ (~e & g);
            const uint32_t t1 = h + s1 + choice + constants[i] + words[i];
            const uint32_t s0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
            const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8> state_ = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<unsigned char, 64> block_{};
    size_t block_size_ = 0;
    uint64_t total_size_ = 0;
};

std::string
sha256_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("cannot read downloaded artifact " + path_utf8(path));
    Sha256 digest;
    std::vector<unsigned char> buffer(1024 * 1024);
    while (input) {
        input.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
        const auto count = input.gcount();
        if (count > 0)
            digest.update(buffer.data(), static_cast<size_t>(count));
    }
    if (!input.eof())
        throw std::runtime_error("failed while reading downloaded artifact " + path_utf8(path));
    return digest.finish();
}

std::string
read_index_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::ostringstream output;
    if (!input || !(output << input.rdbuf()))
        throw std::runtime_error("cannot read the model index " + path_utf8(path));
    return output.str();
}

uint64_t
integer(const Value& object, const std::string& key) {
    const double value = object.at(key).number();
    if (value < 0 || value > static_cast<double>(UINT64_MAX) || value != std::floor(value))
        throw InvalidIndexError("invalid model index integer: " + key);
    return static_cast<uint64_t>(value);
}

void
validate_component(const std::string& value, const std::string& field) {
    if (value.empty() || value == "." || value == ".." ||
        value.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") !=
            std::string::npos)
        throw InvalidIndexError("unsafe " + field + " in model index: " + value);
}

void
validate_repo(const std::string& repo) {
    const size_t slash = repo.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 == repo.size() ||
        repo.find('/', slash + 1) != std::string::npos)
        throw InvalidIndexError("invalid repository in model index: " + repo);
    validate_component(repo.substr(0, slash), "repository owner");
    validate_component(repo.substr(slash + 1), "repository name");
}

void
validate_revision(const std::string& revision, const std::string& description) {
    if (revision.size() != 40 ||
        revision.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw InvalidIndexError("model index revision must be a full commit SHA: " + description);
}

bool
looks_like_repo(const std::string& reference) {
    try {
        validate_repo(reference);
        return true;
    }
    catch (const std::exception&) {
        return false;
    }
}

// The first entry whose repository ID or alias is `name`; nullptr when none.
const Model*
lookup_model(const Index& index, const std::string& name) {
    for (const auto& model : index.models) {
        if (model.repo == name ||
            std::find(model.aliases.begin(), model.aliases.end(), name) != model.aliases.end())
            return &model;
    }
    return nullptr;
}

const Model&
find_model(const Index& index, const std::string& repo) {
    if (const Model* model = lookup_model(index, repo))
        return *model;
    throw MissingModelError(
        "unknown model repository: " + repo + " (run 'nemo-speech model list')");
}

Index
parse_index(const Value& root) {
    if (integer(root, "schema_version") != 1)
        throw InvalidIndexError("unsupported model index schema");
    Index index;
    for (const auto& item : root.at("defaults").object())
        index.defaults.emplace(item.first, item.second.string());
    for (const auto& model_value : root.at("models").array()) {
        Model model;
        model.repo = model_value.at("repo").string();
        model.revision = model_value.at("revision").string();
        model.license = model_value.at("license").string();
        model.license_url = model_value.at("license_url").string();
        validate_repo(model.repo);
        if (model.license.empty() || model.license_url.rfind("https://", 0) != 0)
            throw InvalidIndexError("invalid license metadata in model index: " + model.repo);
        if (const Value* aliases = model_value.find("aliases")) {
            for (const auto& alias : aliases->array()) {
                validate_component(alias.string(), "model alias");
                model.aliases.push_back(alias.string());
            }
        }
        validate_revision(model.revision, model.repo);
        if (const Value* companions = model_value.find("companions")) {
            for (const auto& companion : companions->array()) {
                validate_repo(companion.string());
                model.companions.push_back(companion.string());
            }
        }
        std::set<std::string> artifact_roles;
        for (const auto& artifact_value : model_value.at("artifacts").array()) {
            Artifact artifact;
            artifact.role = artifact_value.at("role").string();
            artifact.type = artifact_value.at("type").string();
            artifact.filename = artifact_value.at("filename").string();
            artifact.revision = artifact_value.string_or("revision");
            artifact.directory = artifact_value.string_or("directory");
            artifact.sha256 = artifact_value.at("sha256").string();
            artifact.size = integer(artifact_value, "size");
            artifact.range_end =
                artifact_value.find("range_end") ? integer(artifact_value, "range_end") : 0;
            artifact.stop_before = artifact_value.string_or("stop_before");
            if (std::find(std::begin(kRoles), std::end(kRoles), artifact.role) == std::end(kRoles))
                throw InvalidIndexError("unsupported artifact role in model index");
            if (!artifact.revision.empty())
                validate_revision(artifact.revision, model.repo + "/" + artifact.role);
            if (!artifact_roles.insert(artifact.role).second)
                throw InvalidIndexError(
                    "duplicate artifact role in model index: " + model.repo + "/" + artifact.role);
            validate_component(artifact.filename, "artifact filename");
            if (!artifact.directory.empty())
                validate_component(artifact.directory, "artifact directory");
            if (artifact.sha256.size() != 64 ||
                artifact.sha256.find_first_not_of("0123456789abcdef") != std::string::npos)
                throw InvalidIndexError("invalid SHA-256 in model index");
            if (const Value* members = artifact_value.find("members")) {
                for (const auto& member_value : members->array()) {
                    ArchiveMember member;
                    member.name = member_value.at("name").string();
                    member.size = integer(member_value, "size");
                    member.sha256 = member_value.at("sha256").string();
                    validate_component(member.name, "archive member");
                    if (member.sha256.size() != 64 ||
                        member.sha256.find_first_not_of("0123456789abcdef") != std::string::npos)
                        throw InvalidIndexError("invalid archive member SHA-256 in model index");
                    artifact.members.push_back(std::move(member));
                }
            }
            if (const Value* ranges = artifact_value.find("ranges")) {
                for (const auto& range_value : ranges->array()) {
                    ArchiveRange range;
                    range.start = integer(range_value, "start");
                    range.end = integer(range_value, "end");
                    range.stop_before = range_value.string_or("stop_before");
                    if (!range.stop_before.empty())
                        validate_component(range.stop_before, "archive stop member");
                    artifact.ranges.push_back(std::move(range));
                }
            }
            if (artifact.type != "file" && artifact.type != "tar-prefix" &&
                artifact.type != "tar-ranges")
                throw InvalidIndexError("unsupported artifact type in model index");
            if (artifact.size == 0)
                throw InvalidIndexError("model index artifact size must be positive");
            if (artifact.type == "file" &&
                (!artifact.directory.empty() || !artifact.stop_before.empty() ||
                 !artifact.members.empty() || !artifact.ranges.empty()))
                throw InvalidIndexError("regular model artifact contains archive-only fields");
            if (artifact.type == "tar-prefix" &&
                (artifact.directory.empty() || artifact.stop_before.empty() ||
                 artifact.members.empty() || !artifact.ranges.empty() ||
                 artifact.range_end != artifact.size - 1))
                throw InvalidIndexError("invalid tokenizer archive metadata in model index");
            if (artifact.type == "tar-ranges") {
                if (artifact.directory.empty() || !artifact.stop_before.empty() ||
                    artifact.members.empty() || artifact.ranges.empty() || artifact.range_end != 0)
                    throw InvalidIndexError(
                        "invalid ranged tokenizer archive metadata in model index");
                uint64_t total_size = 0;
                uint64_t previous_end = 0;
                for (size_t i = 0; i < artifact.ranges.size(); ++i) {
                    const auto& range = artifact.ranges[i];
                    if (range.end < range.start || range.end == UINT64_MAX ||
                        range.start % 512 != 0 || (range.end + 1) % 512 != 0 ||
                        (i > 0 && range.start <= previous_end))
                        throw InvalidIndexError("invalid tokenizer archive range in model index");
                    const uint64_t range_size = range.end - range.start + 1;
                    if (range_size > UINT64_MAX - total_size)
                        throw InvalidIndexError(
                            "tokenizer archive range size overflows in model index");
                    total_size += range_size;
                    previous_end = range.end;
                }
                if (total_size != artifact.size)
                    throw InvalidIndexError(
                        "tokenizer archive ranges do not match artifact size in model index");
            }
            model.artifacts.push_back(std::move(artifact));
        }
        if (model.artifacts.empty())
            throw InvalidIndexError("model has no artifacts in model index: " + model.repo);
        index.models.push_back(std::move(model));
    }
    // Entries may share a repository (the decoders of one GGUF repository): its ID selects the
    // first entry, and each later one is selected by aliases of its own.
    std::set<std::string> identifiers;
    std::set<std::string> repos;
    for (const auto& model : index.models) {
        if (repos.insert(model.repo).second ? !identifiers.insert(model.repo).second
                                            : model.aliases.empty())
            throw InvalidIndexError("duplicate repository in model index: " + model.repo);
        for (const auto& alias : model.aliases)
            if (!identifiers.insert(alias).second)
                throw InvalidIndexError("duplicate alias in model index: " + alias);
    }
    for (const auto& item : index.defaults) {
        if (identifiers.find(item.second) == identifiers.end())
            throw InvalidIndexError(
                "model index default references an unknown model: " + item.second);
        const Model* model = &find_model(index, item.second);
        const bool provides_role = std::any_of(
            model->artifacts.begin(), model->artifacts.end(),
            [&](const Artifact& artifact) { return artifact.role == item.first; });
        if (!provides_role)
            throw InvalidIndexError("model index default does not provide role: " + item.first);
    }
    for (const auto& model : index.models)
        for (const auto& companion : model.companions)
            if (identifiers.find(companion) == identifiers.end())
                throw InvalidIndexError(
                    "model index companion references an unknown model: " + companion);
    return index;
}

Index
load_index(const fs::path& path) {
    if (path.empty())
        throw std::runtime_error(
            "model index is missing; reinstall NeMo-Speech.cpp or set NEMO_SPEECH_MODEL_INDEX");
    const std::string text = read_index_file(path);
    try {
        return parse_index(Value::parse(text));
    }
    catch (const InvalidIndexError&) {
        throw;
    }
    catch (const std::exception& error) {
        throw InvalidIndexError("invalid model index " + path_utf8(path) + ": " + error.what());
    }
}

const Artifact&
find_artifact(const Model& model, const std::string& role, bool directory) {
    for (const auto& artifact : model.artifacts) {
        if (artifact.role == role && (artifact.type != "file") == directory)
            return artifact;
    }
    std::string provided;
    for (const auto& artifact : model.artifacts)
        provided += (provided.empty() ? "" : ", ") + artifact.role;
    throw MissingModelError(
        model.repo + " does not provide the indexed " + role +
        (directory ? " directory" : " model") + " (it provides: " + provided + ")");
}

std::vector<std::string>
commands_for(const Model& model) {
    std::vector<std::string> result;
    auto add = [&](const std::string& command) {
        if (std::find(result.begin(), result.end(), command) == result.end())
            result.push_back(command);
    };
    for (const auto& artifact : model.artifacts) {
        if (artifact.role == "asr") {
            add("transcribe");
            add("bench");
            add("serve");
        } else if (artifact.role == "draft") {
            add("transcribe --asr.salm.dflash_path");
            add("bench --asr.salm.dflash_path");
            add("serve --asr.salm.dflash_path");
        } else if (artifact.role == "diarization") {
            add("diarize");
            add("transcribe --diarize");
            add("serve");
        } else if (
            artifact.role == "tts" || artifact.role == "tokenizer" || artifact.role == "codec") {
            add("synthesize");
            add("serve");
        }
    }
    return result;
}

std::vector<std::string>
defaults_for(const Index& index, const Model& model) {
    std::vector<std::string> result;
    // the entry a default resolves to (the first of its repository), not every entry sharing it
    for (const auto& item : index.defaults)
        if (&find_model(index, item.second) == &model)
            result.push_back(item.first);
    return result;
}

fs::path
model_directory(const Model& model) {
    const size_t slash = model.repo.find('/');
    return cache_root() / model.repo.substr(0, slash) / model.repo.substr(slash + 1) /
           model.revision;
}

class ArtifactLock {
   public:
    explicit ArtifactLock(const fs::path& path) {
        fs::create_directories(path.parent_path());
#if defined(_WIN32)
        for (;;) {
            handle_ = CreateFileW(
                path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                FILE_ATTRIBUTE_NORMAL, nullptr);
            if (handle_ != INVALID_HANDLE_VALUE)
                break;
            if (GetLastError() != ERROR_SHARING_VIOLATION)
                throw std::runtime_error("cannot lock model cache " + path_utf8(path));
            Sleep(100);
        }
#else
        descriptor_ = open(path.c_str(), O_CREAT | O_RDWR, 0600);
        if (descriptor_ < 0 || flock(descriptor_, LOCK_EX) != 0) {
            if (descriptor_ >= 0)
                close(descriptor_);
            throw std::runtime_error("cannot lock model cache " + path_utf8(path));
        }
#endif
    }

    ~ArtifactLock() {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE)
            CloseHandle(handle_);
#else
        if (descriptor_ >= 0) {
            flock(descriptor_, LOCK_UN);
            close(descriptor_);
        }
#endif
    }

    ArtifactLock(const ArtifactLock&) = delete;
    ArtifactLock& operator=(const ArtifactLock&) = delete;

   private:
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int descriptor_ = -1;
#endif
};

std::string
artifact_revision(const Model& model, const Artifact& artifact) {
    return artifact.revision.empty() ? model.revision : artifact.revision;
}

struct FileState {
    uint64_t size;
    fs::file_time_type modified;
};

bool
file_state(const fs::path& path, uint64_t expected_size, FileState& state) {
    std::error_code error;
    if (!fs::is_regular_file(path, error) || error)
        return false;
    const uintmax_t size = fs::file_size(path, error);
    if (error || size != expected_size)
        return false;
    const fs::file_time_type modified = fs::last_write_time(path, error);
    if (error)
        return false;
    state = {static_cast<uint64_t>(size), modified};
    return true;
}

fs::path
verification_marker_path(const fs::path& path) {
    fs::path marker = path;
    marker += ".verified";
    return marker;
}

fs::path
partial_revision_path(const fs::path& path) {
    fs::path marker = path;
    marker += ".revision";
    return marker;
}

bool
partial_revision_matches(const fs::path& path, const std::string& revision) {
    const fs::path marker = partial_revision_path(path);
    std::error_code error;
    if (!fs::is_regular_file(marker, error) || error || fs::file_size(marker, error) > 64 || error)
        return false;
    std::ifstream input(marker, std::ios::binary);
    std::string stored_revision;
    if (!std::getline(input, stored_revision))
        return false;
    std::string extra;
    return !std::getline(input, extra) && stored_revision == revision;
}

void
write_partial_revision(const fs::path& path, const std::string& revision) {
    const fs::path marker = partial_revision_path(path);
    fs::path temporary = marker;
    temporary += ".tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        output << revision << '\n';
        if (!output) {
            std::error_code error;
            fs::remove(temporary, error);
            throw std::runtime_error("cannot write partial-download revision marker");
        }
    }
    std::error_code error;
    fs::remove(marker, error);
    error.clear();
    fs::rename(temporary, marker, error);
    if (error) {
        fs::remove(temporary, error);
        throw std::runtime_error("cannot install partial-download revision marker");
    }
}

void
discard_partial_download(const fs::path& path) {
    std::error_code error;
    fs::remove(path, error);
    if (error)
        throw std::runtime_error("cannot discard stale partial download: " + error.message());
    fs::remove(partial_revision_path(path), error);
    if (error)
        throw std::runtime_error(
            "cannot discard stale partial-download revision marker: " + error.message());
}

std::string
file_time_string(fs::file_time_type value) {
    const auto nanoseconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(value.time_since_epoch());
    return std::to_string(nanoseconds.count());
}

bool
verification_marker_matches(
    const fs::path& path, const Artifact& artifact, const FileState& state) {
    const fs::path marker = verification_marker_path(path);
    std::error_code error;
    if (!fs::is_regular_file(marker, error) || error || fs::file_size(marker, error) > 256 || error)
        return false;
    std::ifstream input(marker, std::ios::binary);
    std::array<std::string, 3> lines;
    for (auto& line : lines)
        if (!std::getline(input, line))
            return false;
    std::string extra;
    if (std::getline(input, extra))
        return false;
    return lines[0] == "sha256=" + artifact.sha256 &&
           lines[1] == "size=" + std::to_string(state.size) &&
           lines[2] == "mtime=" + file_time_string(state.modified);
}

void
write_verification_marker(const fs::path& path, const Artifact& artifact, const FileState& state) {
    const fs::path marker = verification_marker_path(path);
    fs::path temporary = marker;
    temporary += ".tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        output << "sha256=" << artifact.sha256 << '\n'
               << "size=" << state.size << '\n'
               << "mtime=" << file_time_string(state.modified) << '\n';
        if (!output) {
            std::error_code error;
            fs::remove(temporary, error);
            return;
        }
    }
    std::error_code error;
    fs::remove(marker, error);
    error.clear();
    fs::rename(temporary, marker, error);
    if (error)
        fs::remove(temporary, error);
}

bool
valid_file(const fs::path& path, const Artifact& artifact, bool cache_hit = false) {
    constexpr int max_attempts = 4;
    // Shared caches can expose a finishing writer or delayed filesystem metadata here.
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        FileState before{};
        if (!file_state(path, artifact.size, before))
            return false;
        if (cache_hit && verification_marker_matches(path, artifact, before))
            return true;

        const std::string actual_sha256 = sha256_file(path);
        FileState after{};
        const bool stable = file_state(path, artifact.size, after) && before.size == after.size &&
                            before.modified == after.modified;
        if (stable) {
            if (actual_sha256 != artifact.sha256)
                return false;
            if (cache_hit)
                write_verification_marker(path, artifact, after);
            return true;
        }

        if (attempt + 1 < max_attempts)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

bool
valid_member(const fs::path& path, const ArchiveMember& member) {
    std::error_code error;
    return fs::is_regular_file(path, error) && !error &&
           fs::file_size(path, error) == member.size && !error &&
           sha256_file(path) == member.sha256;
}

uint64_t
tar_octal(const char* value, size_t size) {
    uint64_t result = 0;
    size_t index = 0;
    while (index < size && (value[index] == ' ' || value[index] == '\0')) ++index;
    for (; index < size && value[index] != '\0' && value[index] != ' '; ++index) {
        if (value[index] < '0' || value[index] > '7')
            throw std::runtime_error("invalid TAR numeric field in tokenizer artifact");
        result = result * 8 + static_cast<unsigned>(value[index] - '0');
    }
    return result;
}

std::string
tar_string(const char* value, size_t size) {
    size_t length = 0;
    while (length < size && value[length] != '\0') ++length;
    return std::string(value, length);
}

void
validate_pax_metadata(const std::string& data) {
    size_t offset = 0;
    while (offset < data.size()) {
        const size_t space = data.find(' ', offset);
        if (space == std::string::npos || space == offset)
            throw std::runtime_error("invalid PAX metadata in tokenizer artifact");
        size_t length = 0;
        for (size_t i = offset; i < space; ++i) {
            if (data[i] < '0' || data[i] > '9')
                throw std::runtime_error("invalid PAX metadata in tokenizer artifact");
            length = length * 10 + static_cast<size_t>(data[i] - '0');
        }
        if (length == 0 || length > data.size() - offset || data[offset + length - 1] != '\n')
            throw std::runtime_error("invalid PAX metadata in tokenizer artifact");
        const size_t equals = data.find('=', space + 1);
        if (equals == std::string::npos || equals >= offset + length)
            throw std::runtime_error("invalid PAX metadata in tokenizer artifact");
        const std::string key = data.substr(space + 1, equals - space - 1);
        if (key != "mtime" && key != "atime" && key != "ctime")
            throw std::runtime_error("unsupported PAX field in tokenizer artifact: " + key);
        offset += length;
    }
}

void
extract_tar_segment(
    std::ifstream& input, const fs::path& destination, uint64_t segment_size,
    const std::string& stop_before) {
    std::array<char, 512> header{};
    uint64_t segment_remaining = segment_size;
    bool reached_stop = false;
    bool reached_end = false;
    auto read = [&](char* output, size_t size) {
        if (size > segment_remaining || !input.read(output, static_cast<std::streamsize>(size)))
            throw std::runtime_error("truncated tokenizer artifact");
        segment_remaining -= size;
    };
    auto skip = [&](uint64_t size) {
        if (size > segment_remaining)
            throw std::runtime_error("truncated tokenizer artifact");
        input.seekg(static_cast<std::streamoff>(size), std::ios::cur);
        if (!input)
            throw std::runtime_error("truncated tokenizer artifact");
        segment_remaining -= size;
    };
    while (segment_remaining >= header.size()) {
        read(header.data(), header.size());
        if (std::all_of(header.begin(), header.end(), [](char c) { return c == '\0'; })) {
            reached_end = true;
            break;
        }
        uint64_t checksum = 0;
        for (size_t i = 0; i < header.size(); ++i)
            checksum += static_cast<unsigned char>(i >= 148 && i < 156 ? ' ' : header[i]);
        if (checksum != tar_octal(header.data() + 148, 8))
            throw std::runtime_error("invalid TAR checksum in tokenizer artifact");
        std::string name = tar_string(header.data(), 100);
        const std::string prefix = tar_string(header.data() + 345, 155);
        if (!prefix.empty())
            name = prefix + "/" + name;
        const fs::path relative(name);
        if (relative.empty() || relative.is_absolute())
            throw std::runtime_error("unsafe path in tokenizer artifact");
        for (const auto& component : relative)
            if (component == "..")
                throw std::runtime_error("unsafe path in tokenizer artifact");
        if (!stop_before.empty() && relative.filename() == stop_before) {
            reached_stop = true;
            break;
        }
        const uint64_t size = tar_octal(header.data() + 124, 12);
        const char type = header[156];
        const fs::path output = destination / relative;
        if (type == '5') {
            fs::create_directories(output);
        } else if (type == '\0' || type == '0') {
            fs::create_directories(output.parent_path());
            std::ofstream file(output, std::ios::binary | std::ios::trunc);
            if (!file)
                throw std::runtime_error("cannot extract " + path_utf8(output));
            uint64_t remaining = size;
            std::array<char, 64 * 1024> buffer{};
            while (remaining > 0) {
                const size_t count =
                    static_cast<size_t>(std::min<uint64_t>(remaining, buffer.size()));
                read(buffer.data(), count);
                file.write(buffer.data(), static_cast<std::streamsize>(count));
                remaining -= count;
            }
            if (!file)
                throw std::runtime_error("cannot extract " + path_utf8(output));
        } else if ((type == 'x' || type == 'g') && size <= 64 * 1024) {
            std::string metadata(static_cast<size_t>(size), '\0');
            read(metadata.data(), metadata.size());
            validate_pax_metadata(metadata);
        } else {
            throw std::runtime_error("unsupported TAR entry in tokenizer artifact");
        }
        const uint64_t padding = (512 - (size % 512)) % 512;
        if (type == '5') {
            if (size != 0)
                skip(size + padding);
        } else if (padding != 0) {
            skip(padding);
        }
    }
    if (!stop_before.empty() && !reached_stop)
        throw std::runtime_error("tokenizer archive range did not reach the expected stop member");
    if (stop_before.empty() && !reached_end && segment_remaining != 0)
        throw std::runtime_error("tokenizer archive range ends inside a TAR header");
    skip(segment_remaining);
}

void
extract_tar_artifact(
    const fs::path& archive, const fs::path& destination, const Artifact& artifact) {
    std::ifstream input(archive, std::ios::binary);
    if (!input)
        throw std::runtime_error("cannot read tokenizer archive " + path_utf8(archive));
    fs::create_directories(destination);
    if (artifact.type == "tar-prefix") {
        extract_tar_segment(input, destination, artifact.size, artifact.stop_before);
    } else {
        for (const auto& range : artifact.ranges) {
            extract_tar_segment(input, destination, range.end - range.start + 1, range.stop_before);
        }
    }
    for (const auto& member : artifact.members) {
        if (!valid_member(destination / member.name, member))
            throw std::runtime_error(
                "tokenizer artifact member failed verification: " + member.name);
    }
}


bool
installed(const fs::path& destination, const Artifact& artifact) {
    if (artifact.type == "file")
        return valid_file(destination, artifact, true);
    std::error_code error;
    if (!fs::is_directory(destination, error) || error)
        return false;
    return std::all_of(
        artifact.members.begin(), artifact.members.end(), [&](const ArchiveMember& member) {
            return valid_member(destination / member.name, member);
        });
}

InstalledArtifact
materialize(const Model& model, const Artifact& artifact, const Options& options) {
    const fs::path directory = model_directory(model);
    const std::string revision = artifact_revision(model, artifact);
    const fs::path destination =
        artifact.type == "file" ? directory / artifact.filename : directory / artifact.directory;
    auto cached = [&] {
        if (options.verbose)
            std::fprintf(stderr, "[model] cached: %s\n", path_utf8(destination).c_str());
        return InstalledArtifact{model.repo, artifact.role, revision, destination, true};
    };
    // Checked once without the lock: a cache hit needs no write access (a read-only cache) and
    // does not wait for another process's download.
    if (installed(destination, artifact))
        return cached();
    if (!options.fetch)
        throw MissingModelError(
            model.repo + " (" + artifact.role + ") has no verified copy in the model cache " +
            path_utf8(directory) + ", and downloads are off; pull it while online ('nemo-speech " +
            "pull " + model.repo + "')");
    fs::create_directories(directory);
    fs::path lock_path = destination;
    lock_path += ".lock";
    ArtifactLock lock(lock_path);
    if (installed(destination, artifact))  // another process installed it meanwhile
        return cached();

    if (options.notices) {
        std::fprintf(
            stderr,
            "[model] downloading %s@%.12s (%s, %.1f MiB)\n"
            "[model] license: %s — %s\n",
            model.repo.c_str(), revision.c_str(), artifact.role.c_str(), artifact.size / 1048576.0,
            model.license.c_str(), model.license_url.c_str());
    }
    const fs::path partial = directory / (artifact.filename + ".partial");
    std::error_code partial_error;
    if (fs::exists(partial, partial_error) && !partial_error) {
        if (!partial_revision_matches(partial, revision))
            discard_partial_download(partial);
    } else {
        fs::remove(partial_revision_path(partial), partial_error);
    }
    if (!valid_file(partial, artifact)) {
        if (artifact.type != "file") {
            discard_partial_download(partial);
        } else {
            std::error_code error;
            if (fs::is_regular_file(partial, error) &&
                fs::file_size(partial, error) > artifact.size)
                discard_partial_download(partial);
        }
        write_partial_revision(partial, revision);
        FetchRequest request{model.repo, revision, artifact.filename, {}, artifact.size, partial};
        if (artifact.type == "tar-prefix")
            request.ranges.push_back({0, artifact.range_end});
        for (const auto& range : artifact.ranges)
            request.ranges.push_back({range.start, range.end});
        options.fetch(request);
    }
    if (options.notices)
        std::fprintf(stderr, "[model] verifying size and SHA-256...\n");
    if (!valid_file(partial, artifact)) {
        std::string actual_size = "unavailable";
        std::string actual_sha256 = "unavailable";
        std::error_code diagnostic_error;
        if (fs::is_regular_file(partial, diagnostic_error) && !diagnostic_error) {
            const uintmax_t size = fs::file_size(partial, diagnostic_error);
            if (!diagnostic_error)
                actual_size = std::to_string(size);
            try {
                actual_sha256 = sha256_file(partial);
            }
            catch (const std::exception&) {
            }
        }
        std::error_code error;
        fs::remove(partial, error);
        fs::remove(partial_revision_path(partial), error);
        throw std::runtime_error(
            "downloaded artifact failed size or SHA-256 verification: " + model.repo + "/" +
            artifact.filename + " (revision " + revision + ", expected size " +
            std::to_string(artifact.size) + ", actual size " + actual_size + ", expected SHA-256 " +
            artifact.sha256 + ", actual SHA-256 " + actual_sha256 + ")");
    }

    std::error_code error;
    if (artifact.type == "file") {
        fs::remove(destination, error);
        error.clear();
        fs::rename(partial, destination, error);
        if (error)
            throw std::runtime_error("cannot install model artifact: " + error.message());
        fs::remove(partial_revision_path(partial), error);
        FileState state{};
        if (file_state(destination, artifact.size, state))
            write_verification_marker(destination, artifact, state);
    } else {
        const fs::path extracting = directory / (artifact.directory + ".extracting");
        fs::remove_all(extracting, error);
        try {
            extract_tar_artifact(partial, extracting, artifact);
        }
        catch (...) {
            fs::remove_all(extracting, error);
            throw;
        }
        fs::remove_all(destination, error);
        error.clear();
        fs::rename(extracting, destination, error);
        if (error) {
            fs::remove_all(extracting);
            throw std::runtime_error("cannot install tokenizer artifact: " + error.message());
        }
        fs::remove(partial, error);
        fs::remove(partial_revision_path(partial), error);
    }
    if (options.notices)
        std::fprintf(stderr, "[model] ready: %s\n", path_utf8(destination).c_str());
    return {model.repo, artifact.role, revision, destination, false};
}

}  // namespace

fs::path
index_path(const fs::path& prefix) {
#if defined(_WIN32)
    if (const wchar_t* override_path = _wgetenv(L"NEMO_SPEECH_MODEL_INDEX")) {
        if (*override_path)
            return override_path;
    }
#else
    if (const char* override_path = std::getenv("NEMO_SPEECH_MODEL_INDEX")) {
        if (*override_path)
            return override_path;
    }
#endif
    const fs::path installed = prefix / "share" / "nemo-speech" / "model-index.json";
    std::error_code error;
    return !prefix.empty() && fs::is_regular_file(installed, error) ? installed : fs::path{};
}

fs::path
cache_root() {
#if defined(_WIN32)
    if (const wchar_t* override_path = _wgetenv(L"NEMO_SPEECH_MODEL_DIR")) {
        if (*override_path)
            return fs::path(override_path);
    }
#else
    if (const char* override_path = std::getenv("NEMO_SPEECH_MODEL_DIR")) {
        if (*override_path)
            return override_path;
    }
#endif
#if defined(_WIN32)
    if (const wchar_t* local = _wgetenv(L"LOCALAPPDATA"))
        return fs::path(local) / "NeMoSpeech" / "models";
#elif defined(__APPLE__)
    if (const char* home = std::getenv("HOME"))
        return fs::path(home) / "Library" / "Caches" / "NeMoSpeech" / "models";
#else
    if (const char* cache = std::getenv("XDG_CACHE_HOME"))
        return fs::path(cache) / "nemo-speech" / "models";
    if (const char* home = std::getenv("HOME"))
        return fs::path(home) / ".cache" / "nemo-speech" / "models";
#endif
    throw std::runtime_error(
        "cannot determine the model cache directory; set NEMO_SPEECH_MODEL_DIR");
}

std::optional<fs::path>
resolve(
    const std::string& reference, const std::string& role, bool directory, bool with_encoder,
    const std::string& description, const Options& options) {
    std::error_code error;
    if (!reference.empty()) {
        const fs::path local(reference);
        const bool exists =
            directory ? fs::is_directory(local, error) : fs::is_regular_file(local, error);
        if (exists && !error)
            return fs::absolute(local);
    }
    const Index index = load_index(options.index);
    std::string name = reference;
    if (name.empty()) {
        const auto found = index.defaults.find(role);
        if (found == index.defaults.end())
            throw MissingModelError(description + " path is required");
        name = found->second;
    }
    const Model* model = lookup_model(index, name);
    if (!model)
        return std::nullopt;
    const Artifact& artifact = find_artifact(*model, role, directory);
    // A speech-LLM decoder loads the encoder file it names from its own directory, unless the
    // caller sets another encoder.
    if (role == "asr" && with_encoder)
        for (const auto& encoder : model->artifacts)
            if (encoder.role == "asr_encoder")
                materialize(*model, encoder, options);
    return materialize(*model, artifact, options).path;
}

MissingModelError
unknown_reference(const std::string& reference, const std::string& description, bool directory) {
    if (reference.empty() || looks_like_repo(reference))
        return MissingModelError(
            "unknown " + description + " repository: " + reference +
            " (run 'nemo-speech model list')");
    return MissingModelError(
        description + (directory ? " directory does not exist: " : " file does not exist: ") +
        reference);
}

std::vector<std::string>
model_names(const std::string& reference, const std::string& role, const fs::path& index_file) {
    try {
        // a local file comes before the index (resolve), and then carries none of its names
        std::error_code error;
        if (!reference.empty() && fs::is_regular_file(fs::path(reference), error))
            return {};
        const Index index = load_index(index_file);
        std::string repo = reference;
        if (repo.empty()) {
            const auto found = index.defaults.find(role);
            if (found == index.defaults.end())
                return {};
            repo = found->second;
        }
        const Model& model = find_model(index, repo);
        std::vector<std::string> names{model.repo};
        names.insert(names.end(), model.aliases.begin(), model.aliases.end());
        return names;
    }
    catch (const std::exception&) {
        return {};
    }
}

std::vector<InstalledArtifact>
pull(const std::string& reference, const Options& options) {
    const Index index = load_index(options.index);
    std::vector<InstalledArtifact> result;
    std::set<const Model*> visited;
    std::function<void(const std::string&)> pull_model = [&](const std::string& name) {
        const Model& model = find_model(index, name);
        if (!visited.insert(&model).second)
            return;
        for (const auto& artifact : model.artifacts)
            result.push_back(materialize(model, artifact, options));
        for (const auto& companion : model.companions) pull_model(companion);
    };
    pull_model(reference);
    return result;
}

std::string
models_json(const fs::path& index_file) {
    const Index index = load_index(index_file);
    Value output(Value::Object{});
    Value::Object defaults;
    for (const auto& item : index.defaults) defaults.emplace(item.first, item.second);
    output["defaults"] = std::move(defaults);
    Value::Array models;
    for (const auto& model : index.models) {
        Value item(Value::Object{});
        item["repo"] = model.repo;
        Value::Array aliases;
        for (const auto& alias : model.aliases) aliases.emplace_back(alias);
        item["aliases"] = std::move(aliases);
        item["revision"] = model.revision;
        item["license"] = model.license;
        item["license_url"] = model.license_url;
        Value::Array companions;
        for (const auto& companion : model.companions) companions.emplace_back(companion);
        item["companions"] = std::move(companions);
        Value::Array roles;
        for (const auto& artifact : model.artifacts) roles.emplace_back(artifact.role);
        item["roles"] = std::move(roles);
        Value::Array commands;
        for (const auto& command : commands_for(model)) commands.emplace_back(command);
        item["commands"] = std::move(commands);
        Value::Array default_roles;
        for (const auto& role : defaults_for(index, model)) default_roles.emplace_back(role);
        item["default_for"] = std::move(default_roles);
        models.emplace_back(std::move(item));
    }
    output["models"] = std::move(models);
    return output.dump(2) + "\n";
}

std::string
models_text(const fs::path& index_file) {
    const Index index = load_index(index_file);
    std::ostringstream output;
    auto has_role = [](const Model& model, const std::string& role) {
        return std::any_of(
            model.artifacts.begin(), model.artifacts.end(),
            [&](const Artifact& artifact) { return artifact.role == role; });
    };
    auto is_default = [&](const Model& model) { return !defaults_for(index, model).empty(); };
    auto print_model = [&](const Model& model, const std::string& components) {
        const std::string name = model.aliases.empty() ? model.repo : model.aliases.front();
        output << "  " << (is_default(model) ? "* " : "  ") << name;
        if (!components.empty())
            output << " (" << components << ')';
        output << "\n      repo: " << model.repo << '\n';
        if (model.aliases.size() > 1) {
            output << "      also: ";
            for (size_t i = 1; i < model.aliases.size(); ++i) {
                if (i > 1)
                    output << ", ";
                output << model.aliases[i];
            }
            output << '\n';
        }
        if (!model.companions.empty()) {
            output << "      pulls: ";
            for (size_t i = 0; i < model.companions.size(); ++i) {
                if (i)
                    output << ", ";
                const Model& companion = find_model(index, model.companions[i]);
                output << (companion.aliases.empty() ? companion.repo : companion.aliases.front());
            }
            output << '\n';
        }
    };

    output << "Available models (* = command default)\n\n"
           << "ASR — transcribe, bench, serve\n";
    for (const auto& model : index.models)
        if (has_role(model, "asr"))
            print_model(model, has_role(model, "asr_encoder") ? "decoder + encoder" : "");

    bool drafts = false;
    for (const auto& model : index.models)
        if (has_role(model, "draft")) {
            if (!drafts)
                output << "\nSpeech-LLM draft models — --asr.salm.dflash_path\n";
            drafts = true;
            print_model(model, "");
        }

    output << "\nDiarization — diarize, transcribe --diarize, serve\n";
    for (const auto& model : index.models)
        if (has_role(model, "diarization"))
            print_model(model, "");

    output << "\nTTS — synthesize, serve\n";
    for (const auto& model : index.models) {
        const bool tts = has_role(model, "tts");
        const bool tokenizer = has_role(model, "tokenizer");
        const bool codec = has_role(model, "codec");
        if (tts || tokenizer || codec) {
            std::string components;
            if (tts)
                components = "speech model";
            if (tokenizer)
                components += (components.empty() ? "" : " + ") + std::string("tokenizer");
            if (codec)
                components += (components.empty() ? "" : " + ") + std::string("codec");
            print_model(model, components);
        }
    }
    output << "\nUse a short name or full repository ID wherever MODEL is accepted.\n"
           << "Download ahead of time with: nemo-speech pull <name>\n";
    return output.str();
}

}  // namespace nemo_speech::model_store
