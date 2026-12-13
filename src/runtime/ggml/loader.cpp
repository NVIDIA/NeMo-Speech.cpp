// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from parakeet.cpp:
// Copyright (c) 2025 Jason Ni
// Licensed under the MIT License. See THIRD_PARTY_NOTICES.md.
#include <algorithm>

#include "llama-mmap.h"
#include "runtime.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef PATH_MAX
#define PATH_MAX MAX_PATH
#endif
#include <io.h>
#endif

// llama_file/llama_mmap are llama.cpp's own (vendored), reused as-is
// instead of reimplemented.

namespace ggml_runtime {

GGUFLoader::~GGUFLoader() = default;

GGUFLoader::GGUFLoader(const std::string& path) {
    m_path = path;
    struct ggml_context* ctx = NULL;
    struct gguf_init_params params = {
        true,
        &ctx,
    };
    m_context.reset(gguf_init_from_file(path.c_str(), params));
    if (!m_context) {
        throw std::runtime_error("Failed to load GGML file: " + path);
    }

    ggml_context_ptr metadata(ctx);
    // Tensor metadata is owned by ctx, so capture dimensionality before freeing it.
    if (ctx != nullptr) {
        for (struct ggml_tensor* t = ggml_get_first_tensor(ctx); t != nullptr;
             t = ggml_get_next_tensor(ctx, t)) {
            m_tensor_n_dims[t->name] = ggml_n_dims(t);
            m_tensor_ne[t->name] = std::vector<int64_t>(t->ne, t->ne + ggml_n_dims(t));
        }
        metadata.reset();
    }

    m_file = std::make_unique<llama_file>(path.c_str(), "rb");
    GGMLF_LOG_INFO("GGUF file size: %ld\n", (long)m_file->size());

    auto n_tensors = gguf_get_n_tensors(m_context.get());
    GGMLF_LOG_INFO("GGUF has %d tensors\n", n_tensors);

    const uint64_t data_offset = gguf_get_data_offset(m_context.get());
    // Grow the buffered-read scratch space only when a tensor is actually read.
    for (int64_t i = 0; i < n_tensors; ++i) {
        const std::string name = gguf_get_tensor_name(m_context.get(), i);
        const uint64_t offset = gguf_get_tensor_offset(m_context.get(), i);
        if (offset > UINT64_MAX - data_offset)
            throw std::runtime_error("Tensor offset out of range: " + name);
        m_tensor_infos.emplace(
            name, std::make_tuple(
                      gguf_get_tensor_type(m_context.get(), i), data_offset + offset,
                      gguf_get_tensor_size(m_context.get(), i)));
    }

    // Lazily-faulted mmap (prefetch=0): clean, evictable pages instead of a
    // malloc'd copy. llama_mmap throws on failure (e.g. ENODEV); a null
    // m_mapping selects the fread path.
    if (llama_mmap::SUPPORTED) {
        try {
            m_mapping = std::make_shared<llama_mmap>(m_file.get(), /*prefetch=*/0, /*numa=*/false);
        }
        catch (const std::exception& e) {
            GGMLF_LOG_WARN(
                "mmap of %s failed (%s); falling back to buffered reads\n", path.c_str(), e.what());
        }
    }
}

void
GGUFLoader::release_file_resources() {
    // m_mapping is kept: zero-copy tensors point into it for the model's
    // lifetime. Closing the fd here is safe independent of that.
    m_file.reset();
    std::vector<char>().swap(m_tensor_buffer);
}

bool
GGUFLoader::is_mmapped() const {
    return m_mapping != nullptr;
}

uint64_t
GGUFLoader::get_tensor_offset(const std::string& tensor_name) const {
    auto it = m_tensor_infos.find(tensor_name);
    if (it == m_tensor_infos.end()) {
        throw std::runtime_error("Tensor not found: " + tensor_name);
    }
    return std::get<1>(it->second);
}

void*
GGUFLoader::mapped_tensor_ptr(const std::string& tensor_name, size_t size) const {
    if (!m_mapping) {
        throw std::logic_error("mapped_tensor_ptr() called without an active mmap mapping");
    }
    const uint64_t offset = get_tensor_offset(tensor_name);
    // Same bound as get_tensor_file_data(); a truncated file must fail here, not fault later.
    if (size > std::get<2>(m_tensor_infos.at(tensor_name)) || offset > m_mapping->size() ||
        size > m_mapping->size() - offset) {
        throw std::runtime_error("Tensor data out of range: " + tensor_name);
    }
    return static_cast<char*>(m_mapping->addr()) + offset;
}

std::shared_ptr<void>
GGUFLoader::mapping_handle() const {
    return m_mapping;
}

void*
GGUFLoader::mapped_base() const {
    return m_mapping ? m_mapping->addr() : nullptr;
}

const char*
GGUFLoader::get_tensor_file_data(const std::string& tensor_name, size_t size) {
    if (!m_file) {
        m_file = std::make_unique<llama_file>(m_path.c_str(), "rb");
    }
    auto it = m_tensor_infos.find(tensor_name);
    if (it == m_tensor_infos.end()) {
        throw std::runtime_error("Tensor not found: " + tensor_name);
    }
    auto tensor_info = it->second;
    auto tensor_offset = std::get<1>(tensor_info);

    if (size > std::get<2>(tensor_info) || tensor_offset > m_file->size() ||
        size > m_file->size() - tensor_offset) {
        throw std::runtime_error("Tensor data out of range: " + tensor_name);
    }
    if (size > m_tensor_buffer.size()) {
        m_tensor_buffer.resize(size);
    }
    m_file->seek(tensor_offset, SEEK_SET);
    m_file->read_raw(m_tensor_buffer.data(), size);
    return m_tensor_buffer.data();
}

ggml_type
GGUFLoader::get_tensor_type(const std::string& tensor_name) {
    auto it = m_tensor_infos.find(tensor_name);
    if (it == m_tensor_infos.end()) {
        throw std::runtime_error("Tensor not found: " + tensor_name);
    }
    auto tensor_info = it->second;
    return std::get<0>(tensor_info);
}

void
GGUFLoader::require_tensor(
    const std::string& name, ggml_type type, std::vector<int64_t> shape) const {
    // A broadcast bias may insert unit axes and older pointwise convolutions
    // retain a unit kernel axis. These preserve the order of all actual values.
    auto stored = get_tensor_ne(name);
    for (auto* dims : {&shape, &stored})
        dims->erase(std::remove(dims->begin(), dims->end(), 1), dims->end());
    auto it = m_tensor_infos.find(name);
    if (it == m_tensor_infos.end() || std::get<0>(it->second) != type || stored != shape)
        throw std::runtime_error("Unexpected tensor type or shape: " + name);
}

bool
GGUFLoader::has_tensor(const std::string& tensor_name) const {
    return m_tensor_infos.find(tensor_name) != m_tensor_infos.end();
}

int
GGUFLoader::get_tensor_n_dims(const std::string& tensor_name) const {
    auto it = m_tensor_n_dims.find(tensor_name);
    return it == m_tensor_n_dims.end() ? 0 : it->second;
}

std::vector<int64_t>
GGUFLoader::get_tensor_ne(const std::string& tensor_name) const {
    auto it = m_tensor_ne.find(tensor_name);
    return it == m_tensor_ne.end() ? std::vector<int64_t>{} : it->second;
}

bool
GGUFLoader::has_key(const std::string& key) const {
    return gguf_find_key(m_context.get(), key.c_str()) >= 0;
}

uint32_t
GGUFLoader::get_u32(const std::string& key, uint32_t def) const {
    const int id = gguf_find_key(m_context.get(), key.c_str());
    if (id < 0)
        return def;
    if (gguf_get_kv_type(m_context.get(), id) != GGUF_TYPE_UINT32)
        throw std::runtime_error("Expected UINT32 metadata for " + key);
    return gguf_get_val_u32(m_context.get(), id);
}

int32_t
GGUFLoader::get_i32(const std::string& key, int32_t def) const {
    const int id = gguf_find_key(m_context.get(), key.c_str());
    if (id < 0)
        return def;
    if (gguf_get_kv_type(m_context.get(), id) != GGUF_TYPE_INT32)
        throw std::runtime_error("Expected INT32 metadata for " + key);
    return gguf_get_val_i32(m_context.get(), id);
}

float
GGUFLoader::get_f32(const std::string& key, float def) const {
    const int id = gguf_find_key(m_context.get(), key.c_str());
    if (id < 0)
        return def;
    if (gguf_get_kv_type(m_context.get(), id) != GGUF_TYPE_FLOAT32)
        throw std::runtime_error("Expected FLOAT32 metadata for " + key);
    return gguf_get_val_f32(m_context.get(), id);
}

bool
GGUFLoader::get_bool(const std::string& key, bool def) const {
    const int id = gguf_find_key(m_context.get(), key.c_str());
    if (id < 0)
        return def;
    if (gguf_get_kv_type(m_context.get(), id) != GGUF_TYPE_BOOL)
        throw std::runtime_error("Expected BOOL metadata for " + key);
    return gguf_get_val_bool(m_context.get(), id);
}

std::string
GGUFLoader::get_str(const std::string& key, const std::string& def) const {
    const int id = gguf_find_key(m_context.get(), key.c_str());
    if (id < 0)
        return def;
    if (gguf_get_kv_type(m_context.get(), id) != GGUF_TYPE_STRING)
        throw std::runtime_error("Expected STRING metadata for " + key);
    return std::string(gguf_get_val_str(m_context.get(), id));
}

bool
gguf_holds(const GGUFLoader& loader, const std::string& arch) {
    if (loader.get_str("general.architecture") == arch)
        return true;
    const auto components = loader.get_str_array("nemo_speech.components");
    return std::find(components.begin(), components.end(), arch) != components.end();
}

std::vector<std::string>
GGUFLoader::get_str_array(const std::string& key) const {
    std::vector<std::string> out;
    const int id = gguf_find_key(m_context.get(), key.c_str());
    if (id < 0)
        return out;
    if (gguf_get_kv_type(m_context.get(), id) != GGUF_TYPE_ARRAY)
        return out;
    if (gguf_get_arr_type(m_context.get(), id) != GGUF_TYPE_STRING)
        return out;
    const int n = gguf_get_arr_n(m_context.get(), id);
    out.reserve(n);
    for (int i = 0; i < n; i++) {
        out.emplace_back(gguf_get_arr_str(m_context.get(), id, i));
    }
    return out;
}

std::vector<int32_t>
GGUFLoader::get_i32_array(const std::string& key) const {
    std::vector<int32_t> out;
    const int id = gguf_find_key(m_context.get(), key.c_str());
    if (id < 0 || gguf_get_kv_type(m_context.get(), id) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(m_context.get(), id) != GGUF_TYPE_INT32) {
        return out;
    }
    const size_t n = gguf_get_arr_n(m_context.get(), id);
    const auto* data = static_cast<const int32_t*>(gguf_get_arr_data(m_context.get(), id));
    out.assign(data, data + n);
    return out;
}


}  // namespace ggml_runtime
