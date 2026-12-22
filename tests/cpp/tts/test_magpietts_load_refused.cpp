// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A Magpie GGUF without one of its tensors is refused before the load changes the process-wide
// unified-memory setting, which ggml reads once at its first CUDA allocation. The GGUFs are written
// here (no transformer layers), so the test needs no model and no GPU.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "ggml.h"
#include "gguf.h"
#include "tts/magpietts/model.h"

namespace tts = nemo_speech::tts;
namespace fs = std::filesystem;

namespace {

constexpr const char* kUnifiedMemory = "GGML_CUDA_ENABLE_UNIFIED_MEMORY";
constexpr int kTextVocab = 2362;  // tokenizer profile v2602, with a frame stacking factor of 1

const std::vector<std::string> kTensors = {
    "text_embedding.weight",
    "baked_context_embedding.weight",
    "final_proj.weight",
    "final_proj.bias",
    "local_transformer_in_projection.weight",
    "local_transformer_in_projection.bias",
    "audio_embeddings.0.weight",
    "encoder.norm_out.weight",
    "encoder.position_embeddings.weight",
    "decoder.norm_out.weight",
    "decoder.position_embeddings.weight",
    "local_transformer.position_embeddings.weight",
    "local_transformer_out_projections.0.weight",
    "local_transformer_out_projections.0.bias",
};

void
set_unified_memory(bool on) {
#if defined(_WIN32)
    _putenv_s(kUnifiedMemory, on ? "1" : "");
#else
    if (on)
        setenv(kUnifiedMemory, "1", 1);
    else
        unsetenv(kUnifiedMemory);
#endif
}

// A Magpie GGUF with every tensor in kTensors except `missing`.
bool
write_gguf(const fs::path& path, const std::string& missing) {
    ggml_init_params params = {
        /*.mem_size =*/1024 * 1024, /*.mem_buffer =*/nullptr,
        /*.no_alloc =*/false};
    ggml_context* ctx = ggml_init(params);
    gguf_context* gguf = gguf_init_empty();
    gguf_set_val_i32(gguf, "magpietts.text_vocab_size", kTextVocab);
    gguf_set_val_i32(gguf, "magpietts.frame_stacking_factor", 1);
    gguf_set_val_i32(gguf, "magpietts.audio_codebooks", 1);
    gguf_set_val_i32(gguf, "magpietts.encoder.layers", 0);
    gguf_set_val_i32(gguf, "magpietts.decoder.layers", 0);
    gguf_set_val_i32(gguf, "magpietts.local_transformer.layers", 0);
    for (const std::string& name : kTensors) {
        if (name == missing)
            continue;
        const int64_t rows = name == "text_embedding.weight" ? kTextVocab : 1;
        ggml_tensor* tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, rows);
        ggml_set_zero(tensor);
        ggml_set_name(tensor, name.c_str());
        gguf_add_tensor(gguf, tensor);
    }
    const bool written = gguf_write_to_file(gguf, path.string().c_str(), /*only_meta=*/false);
    gguf_free(gguf);
    ggml_free(ctx);
    return written;
}

}  // namespace

int
main() {
    const fs::path path = fs::temp_directory_path() / "nemo_speech_magpietts_load_refused.gguf";
    int failures = 0;
    const auto check = [&](bool ok, const std::string& what) {
        if (!ok) {
            std::fprintf(stderr, "FAILED: %s\n", what.c_str());
            ++failures;
        }
    };

    // The complete file loads, so a refusal below comes from the missing tensor.
    check(write_gguf(path, ""), "writing the complete GGUF");
    {
        tts::MagpieModel model;
        check(
            model.load(path.string(), tts::MAGPIETTS_UMA_AUTO, /*force_cpu=*/true),
            "the complete GGUF loads");
    }

    for (const std::string& missing : kTensors) {
        check(write_gguf(path, missing), "writing the GGUF without " + missing);
        for (const bool on : {true, false}) {
            const std::string with = std::string(on ? " (uma on)" : " (uma off)");
            set_unified_memory(!on);  // the opposite of what the load asks for
            tts::MagpieModel model;
            check(
                !model.load(path.string(), on ? tts::MAGPIETTS_UMA_ON : tts::MAGPIETTS_UMA_OFF),
                "refused without " + missing + with);
            check(
                (std::getenv(kUnifiedMemory) != nullptr) == !on,
                "unified-memory setting unchanged without " + missing + with);
        }
    }

    std::error_code ignored;
    fs::remove(path, ignored);
    if (failures == 0)
        std::printf("magpietts load refused: ok\n");
    return failures == 0 ? 0 : 1;
}
