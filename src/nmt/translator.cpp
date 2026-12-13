// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "translator.h"

#include <algorithm>
#include <cctype>
#include <condition_variable>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>

#include "generation.h"
#include "ggml_device.h"
#include "langpairs.h"
#include "llama.h"
#include "model_logging.h"

namespace nemo_speech::nmt {

namespace {

void
configure_llama_logging(bool verbose) {
    common::ensure_ggml_logging(verbose);
    llama_log_set(common::model_log_callback, nullptr);
}

void
ensure_backend() {
    static std::once_flag once;
    std::call_once(once, [] { llama_backend_init(); });
}

std::string
path_stem(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    const std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    const std::size_t dot = base.find_last_of('.');
    return (dot == std::string::npos) ? base : base.substr(0, dot);
}

std::string
ltrim(std::string s) {
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), [](unsigned char c) {
                return !std::isspace(c);
            }));
    return s;
}

// RAII holders for the llama handles. If construction throws after some are
// allocated, the Impl members are destroyed during unwinding and free them
// (contexts/samplers before the model, by reverse declaration order), so the
// Translator destructor has nothing to do.
struct model_deleter {
    void operator()(llama_model* m) const noexcept { llama_model_free(m); }
};
struct context_deleter {
    void operator()(llama_context* c) const noexcept { llama_free(c); }
};
struct sampler_deleter {
    void operator()(llama_sampler* s) const noexcept { llama_sampler_free(s); }
};
using model_ptr = std::unique_ptr<llama_model, model_deleter>;
using context_ptr = std::unique_ptr<llama_context, context_deleter>;
using sampler_ptr = std::unique_ptr<llama_sampler, sampler_deleter>;

}  // namespace

struct Translator::Impl {
    struct Slot {
        context_ptr ctx;
        sampler_ptr smpl;
    };

    TranslatorConfig cfg;
    std::string model_name;
    ggml_backend_dev_t devices[2]{};  // Null-terminated, lives as long as the model.
    model_ptr model;
    const llama_vocab* vocab = nullptr;
    std::vector<Slot> slots;

    std::mutex mu;
    std::condition_variable cv;
    std::vector<int> free_slots;

    int acquire() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !free_slots.empty(); });
        const int idx = free_slots.back();
        free_slots.pop_back();
        return idx;
    }

    void release(int idx) {
        {
            std::lock_guard<std::mutex> lk(mu);
            free_slots.push_back(idx);
        }
        cv.notify_one();
    }

    std::string detok(llama_token tok) {
        char buf[256];
        int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
        if (n >= 0)
            return std::string(buf, n);
        std::string big(-n, '\0');
        n = llama_token_to_piece(vocab, tok, big.data(), static_cast<int>(big.size()), 0, false);
        return std::string(big.data(), std::max(n, 0));
    }

    std::string run_one(const Slot& slot, const std::string& tag, const std::string& text) {
        const std::string prompt = langpairs::build_prompt(tag, text);

        if (prompt.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
            throw std::invalid_argument("nmt: prompt is too large to tokenize");
        const auto bytes = static_cast<int32_t>(prompt.size());
        const int32_t count = llama_tokenize(vocab, prompt.c_str(), bytes, nullptr, 0, false, true);
        if (count >= 0 || count == std::numeric_limits<int32_t>::min())
            throw std::invalid_argument("nmt: cannot tokenize prompt");
        const int n = -count;
        const int limit = generation_limit(
            n, std::min(cfg.model.n_ctx, static_cast<int>(llama_n_ctx(slot.ctx.get()))),
            cfg.generation.max_new_tokens);
        std::vector<llama_token> tokens(n);
        if (llama_tokenize(vocab, prompt.c_str(), bytes, tokens.data(), n, false, true) != n)
            throw std::runtime_error("nmt: inconsistent prompt token count");

        llama_memory_clear(llama_get_memory(slot.ctx.get()), true);
        // Prefill in batches: n_batch caps a single llama_decode, so a prompt
        // longer than it must be fed in chunks. Positions continue across the
        // calls (the memory is not cleared between them), as in the loop below.
        const int n_batch = static_cast<int>(llama_n_batch(slot.ctx.get()));
        for (int off = 0; off < n; off += n_batch) {
            const int cur = std::min(n_batch, n - off);
            if (llama_decode(slot.ctx.get(), llama_batch_get_one(tokens.data() + off, cur)) != 0)
                throw std::runtime_error("nmt: prefill decode failed");
        }

        std::string out;
        for (int i = 0; i < limit; ++i) {
            const llama_token tok = llama_sampler_sample(slot.smpl.get(), slot.ctx.get(), -1);
            if (llama_vocab_is_eog(vocab, tok))
                break;
            out += detok(tok);
            if (i + 1 == limit)
                break;  // No subsequent sample can consume another set of logits.
            llama_token next = tok;
            if (llama_decode(slot.ctx.get(), llama_batch_get_one(&next, 1)) != 0)
                throw std::runtime_error("nmt: decode failed");
        }
        return ltrim(std::move(out));
    }
};

Translator::Translator(TranslatorConfig cfg) : impl_(std::make_unique<Impl>()) {
    if (cfg.model.n_ctx <= 0 || cfg.generation.max_new_tokens <= 0)
        throw std::invalid_argument("nmt: context length and generation limit must be positive");
    configure_llama_logging(cfg.verbose);
    ensure_backend();
    impl_->cfg = std::move(cfg);
    impl_->model_name = path_stem(impl_->cfg.model.path);

    llama_model_params mp = llama_model_default_params();
    const int gpu = impl_->cfg.backend.gpu;
    if (gpu == BackendConfig::automatic) {
        impl_->devices[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!impl_->devices[0])
            impl_->devices[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    } else if (gpu != -1) {
        impl_->devices[0] = common::gpu_device(gpu);
    }
    mp.devices = impl_->devices;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.main_gpu = 0;  // Relative to our one-device list (empty on CPU).
    mp.n_gpu_layers = impl_->devices[0] ? 999 : 0;

    impl_->model.reset(llama_model_load_from_file(impl_->cfg.model.path.c_str(), mp));
    if (!impl_->model)
        throw std::runtime_error("nmt: failed to load model: " + impl_->cfg.model.path);
    impl_->vocab = llama_model_get_vocab(impl_->model.get());

    const int n = std::max(impl_->cfg.pool.contexts, 1);
    impl_->slots.resize(n);
    impl_->free_slots.reserve(n);
    for (int i = 0; i < n; ++i) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = impl_->cfg.model.n_ctx;
        // Small prefill batch sized for the bs=1 common case; run_one chunks any
        // longer prompt to this size, so a big n_batch buffer is not needed.
        cp.n_batch = std::min(impl_->cfg.model.n_ctx, 512);
        impl_->slots[i].ctx.reset(llama_init_from_model(impl_->model.get(), cp));
        if (!impl_->slots[i].ctx)
            throw std::runtime_error("nmt: failed to create decode context");
        impl_->slots[i].smpl.reset(llama_sampler_init_greedy());
        impl_->free_slots.push_back(i);
    }
}

// The llama handles are owned by RAII members of Impl, so destruction is just
// impl_ going away (which frees contexts/samplers before the model).
Translator::~Translator() = default;

std::vector<Translation>
Translator::translate(
    const std::vector<std::string>& texts, const std::string& source_language,
    const std::string& target_language) {
    const std::string tag = langpairs::resolve_tag(source_language, target_language);
    if (tag.empty())
        throw std::invalid_argument(
            "nmt: unsupported language pair: " + source_language + " -> " + target_language);
    // Report the language actually decoded (the tag's target side), which can
    // differ from the raw target_language when a ready tag was passed in.
    const std::string out_language = langpairs::split_tag(tag).second;

    std::vector<Translation> out;
    out.reserve(texts.size());
    for (const auto& text : texts) {
        const int idx = impl_->acquire();
        std::string translated;
        try {
            translated = impl_->run_one(impl_->slots[idx], tag, text);
        }
        catch (...) {
            impl_->release(idx);
            throw;
        }
        impl_->release(idx);
        out.push_back(Translation{std::move(translated), out_language});
    }
    return out;
}

const std::string&
Translator::model_name() const {
    return impl_->model_name;
}

}  // namespace nemo_speech::nmt
