// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// GGUF metadata without the runtime: header-only, it needs ggml-base alone (the Python extension
// uses it too).

#include <gguf.h>

#include <cstdint>
#include <string>
#include <string_view>

namespace ggml_runtime {

// The keys of a GGUF's header alone: no tensor data is read and no buffer is sized for it (as
// GGUFLoader does). Empty when the file is not a readable GGUF.
class GgufHeader {
   public:
    explicit GgufHeader(const std::string& path) {
        gguf_init_params params{};
        params.no_alloc = true;
        params.ctx = nullptr;
        ctx_ = gguf_init_from_file(path.c_str(), params);
    }
    ~GgufHeader() {
        if (ctx_)
            gguf_free(ctx_);
    }
    GgufHeader(const GgufHeader&) = delete;
    GgufHeader& operator=(const GgufHeader&) = delete;

    explicit operator bool() const { return ctx_ != nullptr; }
    std::string str(const char* key) const {
        const int64_t id = ctx_ ? gguf_find_key(ctx_, key) : -1;
        return id >= 0 && gguf_get_kv_type(ctx_, id) == GGUF_TYPE_STRING
                   ? gguf_get_val_str(ctx_, id)
                   : "";
    }
    // Whether the string array `key` holds `value`.
    bool lists(const char* key, std::string_view value) const {
        const int64_t id = ctx_ ? gguf_find_key(ctx_, key) : -1;
        if (id < 0 || gguf_get_kv_type(ctx_, id) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(ctx_, id) != GGUF_TYPE_STRING)
            return false;
        for (size_t i = 0; i < gguf_get_arr_n(ctx_, id); ++i)
            if (value == gguf_get_arr_str(ctx_, id, i))
                return true;
        return false;
    }

   private:
    gguf_context* ctx_ = nullptr;
};

// The encoder file a speech-LLM (SALM) decoder GGUF names (nemo_speech.speech_model, written by
// conversion/salm.py), relative to the decoder's directory; empty for any other file.
inline std::string
salm_encoder_file(const GgufHeader& decoder) {
    return decoder.str("nemo_speech.speech_model");
}

}  // namespace ggml_runtime
