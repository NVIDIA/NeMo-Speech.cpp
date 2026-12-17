// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Speech recognition (include/nemo_speech/asr.h).
#include "nemo_speech/asr.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <deque>
#include <optional>
#include <utility>

#include "common.h"

namespace nemo_speech_py {

namespace {

// ---- Values ----

struct Word {
    std::string text;
    std::string display;   // running-text form; equals text unless the model gives one
    std::string language;  // "" unless language detection tagged it
    int start_ms = 0;
    int end_ms = 0;
    float confidence = 0.0f;
    int speaker = 0;  // 1-based; 0 = untagged
    bool joins_previous = false;
};

struct ResultDeleter {
    void operator()(nemo_speech_asr_result* r) const noexcept { nemo_speech_asr_result_destroy(r); }
};
using ResultHandle = std::unique_ptr<nemo_speech_asr_result, ResultDeleter>;

class Result {
   public:
    explicit Result(ResultHandle h) : h_(std::move(h)) {}
    nemo_speech_asr_result* handle() { return h_.get(); }
    const nemo_speech_asr_result* handle() const { return h_.get(); }

    bool is_final() const { return nemo_speech_asr_result_is_final(h_.get()); }
    float audio_processed() const { return nemo_speech_asr_result_audio_processed(h_.get()); }
    int channel_tag() const { return nemo_speech_asr_result_channel_tag(h_.get()); }
    float stability() const { return nemo_speech_asr_result_stability(h_.get()); }
    std::string late_punctuation() const {
        return nemo_speech_asr_result_late_punctuation(h_.get());
    }
    size_t alternative_count() const { return nemo_speech_asr_result_alternative_count(h_.get()); }
    std::string transcript(size_t alt) const {
        return nemo_speech_asr_result_transcript(h_.get(), alt);
    }
    float confidence(size_t alt) const { return nemo_speech_asr_result_confidence(h_.get(), alt); }
    std::vector<std::string> languages(size_t alt) const {
        std::vector<std::string> out;
        const size_t n = nemo_speech_asr_result_language_count(h_.get(), alt);
        for (size_t i = 0; i < n; ++i)
            out.emplace_back(nemo_speech_asr_result_language_code(h_.get(), alt, i));
        return out;
    }
    std::vector<Word> words(size_t alt) const {
        size_t n = 0;
        check(
            nemo_speech_asr_result_words(
                h_.get(), alt, nullptr, 0, sizeof(nemo_speech_asr_word), &n),
            nemo_speech_asr_last_error);
        std::vector<nemo_speech_asr_word> raw(n);
        if (n)
            check(
                nemo_speech_asr_result_words(
                    h_.get(), alt, raw.data(), raw.size(), sizeof(nemo_speech_asr_word), &n),
                nemo_speech_asr_last_error);
        std::vector<Word> out;
        out.reserve(n);
        for (const auto& w : raw)
            out.push_back(
                {w.text, w.display, w.language_code, w.start_time, w.end_time, w.confidence,
                 w.speaker_tag, w.joins_previous});
        return out;
    }
    std::optional<std::string> details_json() const {
        const char* j = nemo_speech_asr_result_details_json(h_.get());
        if (!j || !*j)
            return std::nullopt;
        return std::string(j);
    }

   private:
    ResultHandle h_;
};

class CancelToken {
   public:
    CancelToken() { check(nemo_speech_asr_cancel_token_create(&h_), nemo_speech_asr_last_error); }
    ~CancelToken() { nemo_speech_asr_cancel_token_destroy(h_); }
    CancelToken(const CancelToken&) = delete;
    CancelToken& operator=(const CancelToken&) = delete;
    void cancel() { nemo_speech_asr_cancel_token_cancel(h_); }
    bool cancelled() const { return nemo_speech_asr_cancel_token_is_cancelled(h_); }
    const nemo_speech_asr_cancel_token* handle() const { return h_; }

   private:
    nemo_speech_asr_cancel_token* h_ = nullptr;
};

// Speech-LLM text pieces arrive on a decoder thread; a Python exception raised by the callback
// is kept and re-raised once the request returns.
struct TextCallback {
    nb::object fn;
    std::unique_ptr<nb::python_error> error;
    const Lifetime* recognizer = nullptr;
};

void
on_text_trampoline(const char* text, size_t length, void* user_data) {
    auto* state = static_cast<TextCallback*>(user_data);
    nb::gil_scoped_acquire gil;
    if (state->error)
        return;
    const CallbackScope scope(state->recognizer);
    try {
        state->fn(nb::str(text, length));
    }
    catch (nb::python_error& e) {
        state->error = std::make_unique<nb::python_error>(std::move(e));
    }
}

nemo_speech_asr_task
task_of(const std::string& name) {
    if (name == "transcribe")
        return NEMO_SPEECH_ASR_TASK_TRANSCRIBE;
    if (name == "translate")
        return NEMO_SPEECH_ASR_TASK_TRANSLATE;
    raise_status(kInvalidArgument, "task must be 'transcribe' or 'translate'");
}

// The request options: the library defaults with the keyword options applied (None keeps the
// default), and storage for everything the C struct points at. Built with the GIL; a stream
// keeps it while the C stream can call on_text.
class COptions {
   public:
    COptions(const nb::kwargs& options, const Lifetime* recognizer) {
        text_.recognizer = recognizer;
        check(
            nemo_speech_asr_recognition_options_init(&o_, sizeof(o_)), nemo_speech_asr_last_error);
        for (auto [key, value] : options) {
            if (value.is_none())
                continue;
            const std::string name = nb::cast<std::string>(key);
            if (name == "language")
                o_.language_code = keep(value, name);
            else if (name == "word_timestamps")
                o_.enable_word_time_offsets = truthy(value);
            else if (name == "punctuation")
                o_.enable_automatic_punctuation = truthy(value);
            else if (name == "verbatim")
                o_.verbatim_transcripts = truthy(value);
            else if (name == "profanity_filter")
                o_.profanity_filter = truthy(value);
            else if (name == "max_alternatives")
                o_.max_alternatives = option_value<int32_t>(value, name);
            else if (name == "endpoint_silence_ms")
                o_.stop_history_eou_ms = option_value<int32_t>(value, name);
            else if (name == "diarize")
                o_.enable_speaker_diarization = truthy(value);
            else if (name == "boost")
                set_boost(option_value<Boost>(value, name));
            else if (name == "interim_results")
                o_.interim_results = truthy(value);
            else if (name == "interim_words")
                o_.interim_words = truthy(value);
            else if (name == "task")
                o_.task = task_of(option_value<std::string>(value, name));
            else if (name == "target_language")
                o_.target_language = keep(value, name);
            else if (name == "instructions")
                o_.instructions = keep(value, name);
            else if (name == "temperature")
                o_.temperature = option_value<float>(value, name);
            else if (name == "seed") {
                o_.seed = option_value<uint64_t>(value, name);
                o_.has_seed = true;
            } else if (name == "on_text") {
                text_.fn = nb::borrow(value);
                o_.on_text = on_text_trampoline;
                o_.on_text_user_data = &text_;
            } else if (name == "cancel") {
                o_.cancel_token = option_value<CancelToken*>(value, name)->handle();
                cancel_ = nb::borrow(value);  // keeps the token alive for the request
            } else {
                throw nb::type_error(("unexpected option '" + name + "'").c_str());
            }
        }
    }
    COptions(const COptions&) = delete;
    COptions& operator=(const COptions&) = delete;

    const nemo_speech_asr_recognition_options* get() const { return &o_; }
    // Re-raise a callback's exception; call with the GIL held.
    void rethrow_callback_error() {
        if (text_.error) {
            nb::python_error e = std::move(*text_.error);
            text_.error.reset();
            throw e;
        }
    }

   private:
    // Phrase lists with their boost.
    using Boost = std::vector<std::pair<std::vector<std::string>, float>>;

    const char* keep(nb::handle value, const std::string& name) {
        return strings_.emplace_back(option_value<std::string>(value, name)).c_str();
    }
    void set_boost(Boost boost) {
        boost_ = std::move(boost);
        phrase_ptrs_.clear();
        contexts_.clear();
        for (const auto& [phrases, weight] : boost_) {
            auto& ptrs = phrase_ptrs_.emplace_back();
            for (const auto& p : phrases) ptrs.push_back(p.c_str());
            nemo_speech_asr_speech_context c{};
            c.size = sizeof(c);
            c.phrases = ptrs.data();
            c.phrase_count = ptrs.size();
            c.boost = weight;
            contexts_.push_back(c);
        }
        o_.speech_contexts = contexts_.data();
        o_.speech_context_count = contexts_.size();
    }

    nemo_speech_asr_recognition_options o_{};
    std::deque<std::string> strings_;  // stable addresses
    Boost boost_;
    std::deque<std::vector<const char*>> phrase_ptrs_;
    std::vector<nemo_speech_asr_speech_context> contexts_;
    TextCallback text_;
    nb::object cancel_;
};

// ---- Recognizer and stream ----

class Stream {
   public:
    Stream(
        Owned<nemo_speech_asr_stream> h, std::unique_ptr<COptions> options,
        const EngineCall& opened_by)
        : options_(std::move(options)),
          h_(std::move(h), nemo_speech_asr_last_error, "stream is closed", opened_by) {}

    void push(const AudioArray& samples, int sample_rate) {
        run([&](nemo_speech_asr_stream* s) {
            return nemo_speech_asr_stream_push_f32(
                s, samples.data(), samples.shape(0), sample_rate);
        });
    }
    void force_endpoint() { run(nemo_speech_asr_stream_force_endpoint); }
    void finish() { run(nemo_speech_asr_stream_finish); }
    std::unique_ptr<Result> next() {
        nemo_speech_asr_result* r = nullptr;
        run([&](nemo_speech_asr_stream* s) { return nemo_speech_asr_stream_next(s, &r); });
        ResultHandle owned(r);
        return owned ? std::make_unique<Result>(std::move(owned)) : nullptr;
    }
    double stable_speaker_time() {
        double t = 0.0;
        run([&](nemo_speech_asr_stream* s) {
            return nemo_speech_asr_stream_stable_speaker_time(s, &t);
        });
        return t;
    }
    void refresh_speakers(Result& result) {
        run([&](nemo_speech_asr_stream* s) {
            return nemo_speech_asr_stream_refresh_speakers(s, result.handle());
        });
    }
    void close() { h_.close(); }
    bool closed() const { return h_.closed(); }

   private:
    // A callback's exception surfaces from the call it ran in.
    template <class F>
    void run(F&& f) {
        try {
            h_.run(std::forward<F>(f));
        }
        catch (...) {
            options_->rethrow_callback_error();
            throw;
        }
        options_->rethrow_callback_error();
    }

    std::unique_ptr<COptions> options_;  // outlives the C stream, which can call on_text
    Exclusive<nemo_speech_asr_stream> h_;
};

class Recognizer {
   public:
    Recognizer(
        const std::optional<std::string>& model_path, int gpu,
        const std::optional<std::string>& config_file, const std::vector<std::string>& overrides)
        : engine_("recognizer", nemo_speech_asr_last_error) {
        nemo_speech_asr_backend_config backend{};
        backend.size = sizeof(backend);
        backend.gpu = gpu;
        nemo_speech_asr_model_config model{};
        model.size = sizeof(model);
        model.path = model_path ? model_path->c_str() : nullptr;
        std::vector<const char*> override_ptrs;
        for (const auto& o : overrides) override_ptrs.push_back(o.c_str());
        nemo_speech_asr_recognizer_config cfg{};
        cfg.size = sizeof(cfg);
        cfg.backend = &backend;
        cfg.model = &model;
        cfg.config_file = config_file ? config_file->c_str() : nullptr;
        cfg.overrides = override_ptrs.data();
        cfg.override_count = override_ptrs.size();
        engine_.create(
            [&](nemo_speech_asr_recognizer** out) { return nemo_speech_asr_create(&cfg, out); },
            nemo_speech_asr_destroy);
        info_.size = sizeof(info_);
        check(nemo_speech_asr_get_info(engine_.use().get(), &info_), nemo_speech_asr_last_error);
    }

    // Raises once closed, as every other call.
    const nemo_speech_asr_recognizer_info& info() const {
        engine_.use();
        return info_;
    }
    std::string model_name() const { return nemo_speech_asr_model_name(engine_.use().get()); }
    std::vector<std::string> languages() const {
        const auto use = engine_.use();
        std::vector<std::string> out;
        for (size_t i = 0, n = nemo_speech_asr_language_count(use.get()); i < n; ++i)
            out.emplace_back(nemo_speech_asr_language(use.get(), i));
        return out;
    }
    std::vector<std::string> translation_languages() const {
        const auto use = engine_.use();
        std::vector<std::string> out;
        for (size_t i = 0, n = nemo_speech_asr_translation_language_count(use.get()); i < n; ++i)
            out.emplace_back(nemo_speech_asr_translation_language(use.get(), i));
        return out;
    }
    void warmup() { engine_.run(nemo_speech_asr_warmup); }
    std::unique_ptr<Result> recognize(
        const AudioArray& samples, int sample_rate, const nb::kwargs& options) {
        COptions o(options, engine_.lifetime());
        nemo_speech_asr_result* r = nullptr;
        const Outcome outcome = engine_.call([&](nemo_speech_asr_recognizer* h) {
            return nemo_speech_asr_recognize_f32(
                h, o.get(), samples.data(), samples.shape(0), sample_rate, &r);
        });
        ResultHandle owned(r);  // released if a callback error or the status raises
        o.rethrow_callback_error();
        outcome.raise_if_failed();
        return std::make_unique<Result>(std::move(owned));
    }
    std::unique_ptr<Stream> stream(const nb::kwargs& options) {
        auto o = std::make_unique<COptions>(options, engine_.lifetime());
        const auto use = engine_.use();
        auto s = open_handle(
            [&](nemo_speech_asr_stream** out) {
                return nemo_speech_asr_streaming_recognize(use.get(), o->get(), out);
            },
            nemo_speech_asr_stream_close, nemo_speech_asr_last_error);
        return std::make_unique<Stream>(std::move(s), std::move(o), use);
    }
    void close() { engine_.close(); }
    bool closed() const { return engine_.closed(); }

   private:
    Engine<nemo_speech_asr_recognizer> engine_;
    nemo_speech_asr_recognizer_info info_{};
};

nemo_speech_asr_render_format
render_format(const std::string& name) {
    if (name == "srt")
        return NEMO_SPEECH_ASR_RENDER_SRT;
    if (name == "vtt")
        return NEMO_SPEECH_ASR_RENDER_VTT;
    if (name == "turns" || name == "speaker_turns" || name == "text")
        return NEMO_SPEECH_ASR_RENDER_SPEAKER_TURNS;
    raise_status(kInvalidArgument, "format must be 'srt', 'vtt' or 'turns'");
}

std::string
render(
    const std::vector<Word>& words, const std::string& format, const std::string& fallback_text,
    int audio_ms) {
    const auto f = render_format(format);
    std::vector<nemo_speech_asr_word> raw(words.size());
    for (size_t i = 0; i < words.size(); ++i) {
        const auto& w = words[i];
        raw[i].text = w.text.c_str();
        raw[i].display = w.display.empty() ? w.text.c_str() : w.display.c_str();
        raw[i].language_code = w.language.c_str();
        raw[i].start_time = w.start_ms;
        raw[i].end_time = w.end_ms;
        raw[i].confidence = w.confidence;
        raw[i].speaker_tag = w.speaker;
        raw[i].joins_previous = w.joins_previous;
    }
    size_t length = 0;
    check(
        nemo_speech_asr_render(
            raw.data(), raw.size(), sizeof(nemo_speech_asr_word), f, fallback_text.c_str(),
            audio_ms, nullptr, 0, &length),
        nemo_speech_asr_last_error);
    std::vector<char> buffer(length + 1);
    check(
        nemo_speech_asr_render(
            raw.data(), raw.size(), sizeof(nemo_speech_asr_word), f, fallback_text.c_str(),
            audio_ms, buffer.data(), buffer.size(), &length),
        nemo_speech_asr_last_error);
    return std::string(buffer.data(), length);
}

}  // namespace

void
bind_asr(nb::module_& m) {
    nb::class_<Word>(m, "Word", "A recognized word. Times are milliseconds from the audio start.")
        .def(
            "__init__",
            [](Word* w, std::string text, int start_ms, int end_ms, float confidence, int speaker,
               std::string display, bool joins_previous, std::string language) {
                new (w) Word{std::move(text),
                             std::move(display),
                             std::move(language),
                             start_ms,
                             end_ms,
                             confidence,
                             speaker,
                             joins_previous};
            },
            nb::arg("text"), nb::arg("start_ms") = 0, nb::arg("end_ms") = 0,
            nb::arg("confidence") = 0.0f, nb::arg("speaker") = 0, nb::arg("display") = "",
            nb::arg("joins_previous") = false, nb::arg("language") = "")
        .def_rw("text", &Word::text)
        .def_rw(
            "display", &Word::display, "Running-text form (CJK/Thai keep adjacent punctuation).")
        .def_rw("language", &Word::language)
        .def_rw("start_ms", &Word::start_ms)
        .def_rw("end_ms", &Word::end_ms)
        .def_rw("confidence", &Word::confidence)
        .def_rw("speaker", &Word::speaker, "1-based speaker tag; 0 = untagged.")
        .def_rw(
            "joins_previous", &Word::joins_previous, "Follows the previous word without a space.")
        .def_prop_ro(
            "start", [](const Word& w) { return w.start_ms / 1000.0; }, "Seconds.")
        .def_prop_ro(
            "end", [](const Word& w) { return w.end_ms / 1000.0; }, "Seconds.")
        .def("__repr__", [](const Word& w) {
            std::string r = "Word(";
            r += nb::repr(nb::str(w.text.c_str(), w.text.size())).c_str();
            r += ", " + std::to_string(w.start_ms) + "-" + std::to_string(w.end_ms) + " ms";
            if (w.speaker)
                r += ", speaker=" + std::to_string(w.speaker);
            return r + ")";
        });

    nb::class_<Result>(m, "Result", "One recognition result: a final or an interim hypothesis.")
        .def_prop_ro("is_final", &Result::is_final)
        .def_prop_ro("audio_processed", &Result::audio_processed, "Seconds of audio decoded.")
        .def_prop_ro("channel_tag", &Result::channel_tag)
        .def_prop_ro("stability", &Result::stability)
        .def_prop_ro(
            "late_punctuation", &Result::late_punctuation,
            "Punctuation that closes the previous final; not part of this transcript.")
        .def_prop_ro("alternative_count", &Result::alternative_count)
        .def("transcript", &Result::transcript, nb::arg("alt") = 0)
        .def("confidence", &Result::confidence, nb::arg("alt") = 0)
        .def("words", &Result::words, nb::arg("alt") = 0)
        .def("languages", &Result::languages, nb::arg("alt") = 0)
        .def_prop_ro(
            "details_json", &Result::details_json,
            "Speech-LLM details as a JSON string; None for other models.")
        .def_prop_ro("text", [](const Result& r) { return r.transcript(0); }, "Top transcript.");

    nb::class_<CancelToken>(m, "CancelToken", "Cancels the requests and streams that use it.")
        .def(nb::init<>())
        .def("cancel", &CancelToken::cancel)
        .def_prop_ro("cancelled", &CancelToken::cancelled);

    nb::class_<Stream> stream(
        m, "Stream", "A streaming recognition, driven from one thread at a time.");
    stream.def("push", &Stream::push, nb::arg("samples").noconvert(), nb::arg("sample_rate") = 0)
        .def("force_endpoint", &Stream::force_endpoint)
        .def("finish", &Stream::finish)
        .def("next", &Stream::next, "The next available result, or None when more audio is needed.")
        .def_prop_ro("stable_speaker_time", &Stream::stable_speaker_time)
        .def("refresh_speakers", &Stream::refresh_speakers, nb::arg("result"));
    bind_closing(stream, "Close the stream; closing its recognizer closes it too.");

    nb::class_<Recognizer> recognizer(m, "Recognizer");
    recognizer
        .def(
            nb::init<
                const std::optional<std::string>&, int, const std::optional<std::string>&,
                const std::vector<std::string>&>(),
            nb::arg("model_path").none(), nb::arg("gpu") = 0,
            nb::arg("config_file").none() = nb::none(),
            nb::arg("overrides") = std::vector<std::string>{})
        .def_prop_ro("model_name", &Recognizer::model_name)
        .def_prop_ro("sample_rate", [](const Recognizer& r) { return r.info().sample_rate; })
        .def_prop_ro(
            "supports_streaming", [](const Recognizer& r) { return r.info().supports_streaming; })
        .def_prop_ro(
            "supports_word_timestamps",
            [](const Recognizer& r) { return r.info().supports_word_timestamps; })
        .def_prop_ro(
            "supports_diarization",
            [](const Recognizer& r) { return r.info().supports_speaker_diarization; })
        .def_prop_ro(
            "supports_translation",
            [](const Recognizer& r) { return r.info().supports_translation; })
        .def_prop_ro(
            "supports_instructions",
            [](const Recognizer& r) { return r.info().supports_instructions; })
        .def_prop_ro("languages", &Recognizer::languages)
        .def_prop_ro("translation_languages", &Recognizer::translation_languages)
        .def("warmup", &Recognizer::warmup)
        .def(
            "recognize", &Recognizer::recognize, nb::arg("samples").noconvert(),
            nb::arg("sample_rate"), nb::arg("options"))
        .def("stream", &Recognizer::stream, nb::arg("options"), nb::keep_alive<0, 1>())
        .def_static(
            "config_help", [] { return std::string(nemo_speech_asr_config_help()); },
            "Every configuration key with its description.");
    bind_closing(
        recognizer,
        "Free the model and its device memory now, after the calls in flight and with the "
        "streams it opened.");

    m.def(
        "render", &render, nb::arg("words"), nb::arg("format"), nb::arg("fallback_text") = "",
        nb::arg("audio_ms") = 0,
        "Render words as 'srt', 'vtt' or speaker 'turns' text, as the CLI does.");
}

}  // namespace nemo_speech_py
