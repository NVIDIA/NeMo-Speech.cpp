// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Speech synthesis (include/nemo_speech/tts.h).
#include "nemo_speech/tts.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <optional>

#include "common.h"

namespace nemo_speech_py {

namespace {

// The synthesis options: the library defaults with the keyword options applied (None keeps
// the default). `voice` is a voice name or a speaker index. Built with the GIL.
class COptions {
   public:
    explicit COptions(const nb::kwargs& options) : o_(nemo_speech_tts_synthesis_options_default()) {
        for (auto [key, value] : options) {
            if (value.is_none())
                continue;
            const std::string name = nb::cast<std::string>(key);
            if (name == "language") {
                language_ = option_value<std::string>(value, name);
                o_.language_code = language_.c_str();
            } else if (name == "voice") {
                if (nb::isinstance<nb::int_>(value)) {
                    o_.speaker = option_value<int32_t>(value, name);
                } else {
                    voice_ = option_value<std::string>(value, name);
                    o_.voice_name = voice_.c_str();
                }
            } else if (name == "seed") {
                o_.seed = option_value<int32_t>(value, name);
            } else if (name == "steps") {
                o_.steps = option_value<int32_t>(value, name);
            } else if (name == "top_k") {
                o_.top_k = option_value<int32_t>(value, name);
            } else if (name == "temperature") {
                o_.temperature = option_value<float>(value, name);
                o_.override_temperature = true;
            } else if (name == "cfg_scale") {
                o_.cfg_scale = option_value<float>(value, name);
                o_.override_cfg_scale = true;
            } else if (name == "sample_rate") {
                o_.output_sample_rate = option_value<int32_t>(value, name);
            } else {
                throw nb::type_error(("unexpected option '" + name + "'").c_str());
            }
        }
    }
    COptions(const COptions&) = delete;
    COptions& operator=(const COptions&) = delete;
    const nemo_speech_tts_synthesis_options* get() const { return &o_; }

   private:
    nemo_speech_tts_synthesis_options o_;
    std::string language_, voice_;
};

nb::dict
stats_dict(const nemo_speech_tts_synthesis_stats& s) {
    nb::dict d;
    d["sample_rate"] = s.sample_rate;
    d["generated_frames"] = s.generated_frames;
    d["chunks"] = s.chunks;
    d["samples"] = s.samples_written;
    d["audio_s"] = s.audio_s;
    d["elapsed_s"] = s.elapsed_s;
    d["rtf"] = s.rtf;
    d["rtfx"] = s.rtfx;
    d["ttfa_ms"] = s.ttfa_ms;
    d["tokenizer_ms"] = s.tokenizer_ms;
    d["encoder_ms"] = s.encoder_ms;
    d["decoder_rtfx"] = s.decoder_rtfx;
    d["decoder_ttft_ms"] = s.decoder_ttft_ms;
    d["decoder_itl_avg_ms"] = s.decoder_itl_avg_ms;
    d["decoder_itl_p95_ms"] = s.decoder_itl_p95_ms;
    d["codec_rtfx"] = s.codec_rtfx;
    d["codec_ttfa_ms"] = s.codec_ttfa_ms;
    d["e2e_ttfa_ms"] = s.e2e_ttfa_ms;
    d["e2e_icl_avg_ms"] = s.e2e_icl_avg_ms;
    d["e2e_icl_p95_ms"] = s.e2e_icl_p95_ms;
    d["e2e_rtfx"] = s.e2e_rtfx;
    return d;
}

// PCM sink: collects audio, or forwards each chunk to a Python callable (with the GIL) that
// may return False to cancel. A Python exception cancels and is re-raised afterwards.
struct Sink {
    std::string pcm;
    nb::object callback;
    std::unique_ptr<nb::python_error> error;
    const Lifetime* synthesizer = nullptr;
};

bool
pcm_trampoline(const uint8_t* pcm, size_t n_bytes, void* user_data) {
    auto* sink = static_cast<Sink*>(user_data);
    if (!sink->callback.is_valid() || sink->callback.is_none()) {
        sink->pcm.append(reinterpret_cast<const char*>(pcm), n_bytes);
        return true;
    }
    nb::gil_scoped_acquire gil;
    const CallbackScope scope(sink->synthesizer);
    try {
        nb::object keep_going = sink->callback(nb::bytes(pcm, n_bytes));
        return keep_going.is_none() || nb::cast<bool>(keep_going);
    }
    catch (nb::python_error& e) {
        sink->error = std::make_unique<nb::python_error>(std::move(e));
        return false;
    }
}

// Plain data: it holds no pointer into its synthesizer, so it stays readable after the
// synthesizer is closed (synthesizing it then raises the synthesizer's closed error).
class Prepared {
   public:
    explicit Prepared(Owned<nemo_speech_tts_prepared> h) : h_(std::move(h)) {}
    const nemo_speech_tts_prepared* handle() const { return h_.get(); }
    std::string text() const { return nemo_speech_tts_prepared_text(h_.get()); }
    std::string processed_text() const { return nemo_speech_tts_prepared_processed_text(h_.get()); }
    std::string language() const { return nemo_speech_tts_prepared_language_code(h_.get()); }
    std::string tokenizer() const { return nemo_speech_tts_prepared_tokenizer_name(h_.get()); }
    int speaker() const { return nemo_speech_tts_prepared_speaker(h_.get()); }
    size_t chunk_count() const { return nemo_speech_tts_prepared_chunk_count(h_.get()); }
    nb::ndarray<nb::numpy, int32_t> tokens() const {
        const size_t n = nemo_speech_tts_prepared_token_count(h_.get());
        const int32_t* t = nemo_speech_tts_prepared_tokens(h_.get());
        return to_numpy(std::vector<int32_t>(t, t + n), {n});
    }

   private:
    Owned<nemo_speech_tts_prepared> h_;
};

class Synthesizer {
   public:
    Synthesizer(
        const std::string& magpie_model, const std::string& codec_model,
        const std::optional<std::string>& tokenizer_dir,
        const std::optional<std::string>& text_normalizer_dir,
        const std::optional<std::string>& default_language,
        const std::optional<std::string>& default_voice,
        const std::optional<std::string>& config_file, const std::vector<std::string>& overrides)
        : engine_("synthesizer", nemo_speech_tts_last_error) {
        nemo_speech_tts_model_config model{};
        model.size = sizeof(model);
        model.magpie_model = magpie_model.c_str();
        model.codec_model = codec_model.c_str();
        model.tokenizer_model_dir = tokenizer_dir ? tokenizer_dir->c_str() : nullptr;
        model.text_normalizer_model_dir =
            text_normalizer_dir ? text_normalizer_dir->c_str() : nullptr;
        std::vector<const char*> override_ptrs;
        for (const auto& o : overrides) override_ptrs.push_back(o.c_str());
        nemo_speech_tts_synthesizer_config cfg{};
        cfg.size = sizeof(cfg);
        cfg.model = &model;
        cfg.runtime = nullptr;  // defaults, the config file and overrides decide
        cfg.default_language_code = default_language ? default_language->c_str() : nullptr;
        cfg.default_voice_name = default_voice ? default_voice->c_str() : nullptr;
        cfg.config_file = config_file ? config_file->c_str() : nullptr;
        cfg.overrides = override_ptrs.data();
        cfg.override_count = override_ptrs.size();
        engine_.create(
            [&](nemo_speech_tts_synthesizer** out) { return nemo_speech_tts_create(&cfg, out); },
            nemo_speech_tts_destroy);
    }

    int sample_rate() const { return nemo_speech_tts_sample_rate(engine_.use().get()); }
    std::vector<std::string> speakers() const {
        const auto use = engine_.use();
        std::vector<std::string> out;
        for (int32_t i = 0, n = nemo_speech_tts_speaker_count(use.get()); i < n; ++i)
            out.emplace_back(nemo_speech_tts_speaker_name(use.get(), static_cast<size_t>(i)));
        return out;
    }
    std::vector<std::string> languages() const {
        const auto use = engine_.use();
        std::vector<std::string> out;
        for (size_t i = 0, n = nemo_speech_tts_language_count(use.get()); i < n; ++i)
            out.emplace_back(nemo_speech_tts_language(use.get(), i));
        return out;
    }
    std::string model_name() const { return nemo_speech_tts_model_name(engine_.use().get()); }
    std::string default_language() const {
        return nemo_speech_tts_default_language_code(engine_.use().get());
    }
    int default_speaker() const { return nemo_speech_tts_default_speaker(engine_.use().get()); }
    bool text_normalization() const {
        return nemo_speech_tts_text_normalization_enabled(engine_.use().get());
    }

    void warmup(const std::optional<std::string>& text) {
        engine_.run([&](nemo_speech_tts_synthesizer* h) {
            return nemo_speech_tts_warmup(h, text ? text->c_str() : nullptr);
        });
    }

    std::unique_ptr<Prepared> prepare(const std::string& text, const nb::kwargs& options) {
        COptions o(options);
        const auto use = engine_.use();
        auto p = open_handle(
            [&](nemo_speech_tts_prepared** out) {
                return nemo_speech_tts_prepare_text(use.get(), o.get(), text.c_str(), out);
            },
            nemo_speech_tts_prepared_destroy, nemo_speech_tts_last_error);
        return std::make_unique<Prepared>(std::move(p));
    }

    // Returns (int16 samples or None when streaming to a callback, stats).
    nb::tuple synthesize(const std::string& text, nb::object callback, const nb::kwargs& options) {
        COptions o(options);
        return synthesize_with(
            callback, [&](nemo_speech_tts_synthesizer* h, Sink* sink,
                          nemo_speech_tts_synthesis_stats* stats) {
                return nemo_speech_tts_synthesize_text(
                    h, o.get(), text.c_str(), pcm_trampoline, sink, stats);
            });
    }
    nb::tuple synthesize_prepared(const Prepared& prepared, nb::object callback) {
        return synthesize_with(
            callback, [&](nemo_speech_tts_synthesizer* h, Sink* sink,
                          nemo_speech_tts_synthesis_stats* stats) {
                return nemo_speech_tts_synthesize_prepared(
                    h, prepared.handle(), pcm_trampoline, sink, stats);
            });
    }
    nb::tuple synthesize_tokens(
        const std::vector<int32_t>& tokens, nb::object callback, const nb::kwargs& options) {
        COptions o(options);
        return synthesize_with(
            callback, [&](nemo_speech_tts_synthesizer* h, Sink* sink,
                          nemo_speech_tts_synthesis_stats* stats) {
                return nemo_speech_tts_synthesize_tokens(
                    h, o.get(), tokens.data(), tokens.size(), pcm_trampoline, sink, stats);
            });
    }
    void close() { engine_.close(); }
    bool closed() const { return engine_.closed(); }

   private:
    template <class F>
    nb::tuple synthesize_with(nb::object callback, F&& f) {
        Sink sink;
        sink.callback = callback;
        sink.synthesizer = engine_.lifetime();
        auto stats = nemo_speech_tts_synthesis_stats_default();
        const Outcome outcome =
            engine_.call([&](nemo_speech_tts_synthesizer* h) { return f(h, &sink, &stats); });
        if (sink.error) {
            nb::python_error e = std::move(*sink.error);
            sink.error.reset();
            throw e;
        }
        outcome.raise_if_failed();
        nb::object audio = nb::none();
        if (callback.is_none()) {
            std::vector<int16_t> samples(sink.pcm.size() / 2);
            std::memcpy(samples.data(), sink.pcm.data(), samples.size() * 2);
            const size_t n = samples.size();
            audio = nb::cast(to_numpy(std::move(samples), {n}));
        }
        return nb::make_tuple(audio, stats_dict(stats));
    }

    Engine<nemo_speech_tts_synthesizer> engine_;
};

}  // namespace

void
bind_tts(nb::module_& m) {
    nb::class_<Prepared>(m, "PreparedSynthesis", "Text normalized and tokenized for synthesis.")
        .def_prop_ro("text", &Prepared::text)
        .def_prop_ro("processed_text", &Prepared::processed_text, "After text normalization.")
        .def_prop_ro("language", &Prepared::language)
        .def_prop_ro("tokenizer", &Prepared::tokenizer)
        .def_prop_ro("speaker", &Prepared::speaker)
        .def_prop_ro("chunk_count", &Prepared::chunk_count)
        .def_prop_ro("tokens", &Prepared::tokens, nb::rv_policy::move);

    nb::class_<Synthesizer> synthesizer(m, "Synthesizer");
    synthesizer
        .def(
            nb::init<
                const std::string&, const std::string&, const std::optional<std::string>&,
                const std::optional<std::string>&, const std::optional<std::string>&,
                const std::optional<std::string>&, const std::optional<std::string>&,
                const std::vector<std::string>&>(),
            nb::arg("magpie_model"), nb::arg("codec_model"),
            nb::arg("tokenizer_dir").none() = nb::none(),
            nb::arg("text_normalizer_dir").none() = nb::none(),
            nb::arg("default_language").none() = nb::none(),
            nb::arg("default_voice").none() = nb::none(),
            nb::arg("config_file").none() = nb::none(),
            nb::arg("overrides") = std::vector<std::string>{})
        .def_prop_ro("sample_rate", &Synthesizer::sample_rate)
        .def_prop_ro("speakers", &Synthesizer::speakers)
        .def_prop_ro("languages", &Synthesizer::languages)
        .def_prop_ro("model_name", &Synthesizer::model_name)
        .def_prop_ro("default_language", &Synthesizer::default_language)
        .def_prop_ro("default_speaker", &Synthesizer::default_speaker)
        .def_prop_ro("text_normalization", &Synthesizer::text_normalization)
        .def("warmup", &Synthesizer::warmup, nb::arg("text").none() = nb::none())
        .def("prepare", &Synthesizer::prepare, nb::arg("text"), nb::arg("options"))
        .def(
            "synthesize", &Synthesizer::synthesize, nb::arg("text"),
            nb::arg("callback").none() = nb::none(), nb::arg("options"))
        .def(
            "synthesize_prepared", &Synthesizer::synthesize_prepared, nb::arg("prepared"),
            nb::arg("callback").none() = nb::none())
        .def(
            "synthesize_tokens", &Synthesizer::synthesize_tokens, nb::arg("tokens"),
            nb::arg("callback").none() = nb::none(), nb::arg("options"))
        .def_static(
            "config_help", [] { return std::string(nemo_speech_tts_config_help()); },
            "Every configuration key with its description.");
    bind_closing(
        synthesizer,
        "Free the models and their device memory now, after the calls in flight. Prepared "
        "requests stay readable.");
}

}  // namespace nemo_speech_py
