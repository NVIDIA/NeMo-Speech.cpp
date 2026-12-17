// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Text translation (include/nemo_speech/nmt.h).
#include "nemo_speech/nmt.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <optional>
#include <utility>

#include "common.h"

namespace nemo_speech_py {

namespace {

class Translator {
   public:
    Translator(
        const std::optional<std::string>& model_path, int gpu, int n_ctx, int max_new_tokens,
        int contexts, const std::optional<std::string>& config_file,
        const std::vector<std::string>& overrides)
        : engine_("translator", nemo_speech_nmt_last_error) {
        nemo_speech_nmt_backend_config backend{};
        backend.size = sizeof(backend);
        backend.gpu = gpu;
        nemo_speech_nmt_model_config model{};
        model.size = sizeof(model);
        model.path = model_path ? model_path->c_str() : nullptr;
        model.n_ctx = n_ctx;
        nemo_speech_nmt_generation_config generation{};
        generation.size = sizeof(generation);
        generation.max_new_tokens = max_new_tokens;
        nemo_speech_nmt_pool_config pool{};
        pool.size = sizeof(pool);
        pool.contexts = contexts;
        std::vector<const char*> override_ptrs;
        for (const auto& o : overrides) override_ptrs.push_back(o.c_str());
        nemo_speech_nmt_translator_config cfg{};
        cfg.size = sizeof(cfg);
        cfg.backend = &backend;
        cfg.model = &model;
        cfg.generation = &generation;
        cfg.pool = &pool;
        cfg.config_file = config_file ? config_file->c_str() : nullptr;
        cfg.overrides = override_ptrs.data();
        cfg.override_count = override_ptrs.size();
        engine_.create(
            [&](nemo_speech_nmt_translator** out) { return nemo_speech_nmt_create(&cfg, out); },
            nemo_speech_nmt_destroy);
    }

    std::string model_name() const { return nemo_speech_nmt_model_name(engine_.use().get()); }

    // One translation per input, in order.
    std::vector<std::string> translate(
        const std::vector<std::string>& texts, const std::string& source,
        const std::string& target) {
        std::vector<const char*> ptrs;
        for (const auto& t : texts) ptrs.push_back(t.c_str());
        std::vector<std::string> out;
        engine_.run([&](nemo_speech_nmt_translator* h) {
            nemo_speech_nmt_result* r = nullptr;
            const auto status = nemo_speech_nmt_translate(
                h, ptrs.data(), ptrs.size(), source.c_str(), target.c_str(), &r);
            if (status != NEMO_SPEECH_NMT_OK)
                return status;
            const Owned<nemo_speech_nmt_result> owned(r, nemo_speech_nmt_result_destroy);
            for (size_t i = 0, n = nemo_speech_nmt_result_count(r); i < n; ++i)
                out.push_back(str_or_empty(nemo_speech_nmt_result_text(r, i)));
            return status;
        });
        return out;
    }
    void close() { engine_.close(); }
    bool closed() const { return engine_.closed(); }

   private:
    Engine<nemo_speech_nmt_translator> engine_;
};

}  // namespace

void
bind_nmt(nb::module_& m) {
    nb::class_<Translator> translator(m, "Translator");
    translator
        .def(
            nb::init<
                const std::optional<std::string>&, int, int, int, int,
                const std::optional<std::string>&, const std::vector<std::string>&>(),
            nb::arg("model_path").none(), nb::arg("gpu") = 0, nb::arg("n_ctx") = 0,
            nb::arg("max_new_tokens") = 0, nb::arg("contexts") = 0,
            nb::arg("config_file").none() = nb::none(),
            nb::arg("overrides") = std::vector<std::string>{})
        .def_prop_ro("model_name", &Translator::model_name)
        .def(
            "translate", &Translator::translate, nb::arg("texts"), nb::arg("source_language"),
            nb::arg("target_language"))
        .def_static(
            "language_pairs",
            [] {
                std::vector<std::pair<std::string, std::string>> pairs;
                for (size_t i = 0, n = nemo_speech_nmt_language_pair_count(); i < n; ++i)
                    pairs.emplace_back(
                        nemo_speech_nmt_language_pair_source(i),
                        nemo_speech_nmt_language_pair_target(i));
                return pairs;
            },
            "Supported (source, target) language pairs.")
        .def_static(
            "config_help", [] { return std::string(nemo_speech_nmt_config_help()); },
            "Every configuration key with its description.");
    bind_closing(
        translator, "Free the model and its device memory now, after the calls in flight.");
}

}  // namespace nemo_speech_py
