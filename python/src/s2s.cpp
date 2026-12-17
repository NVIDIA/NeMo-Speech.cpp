// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// VoiceChat, full-duplex speech-to-speech (include/nemo_speech/s2s.h).
#include "nemo_speech/s2s.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <optional>
#include <vector>

#include "common.h"

namespace nemo_speech_py {

namespace {

// One output (samples_per_step input samples); the audio array owns its copy.
struct Output {
    bool skipped = true;
    std::string text;
    std::string asr_text;
    std::string function_text;
    nb::ndarray<nb::numpy, float> audio;
};

struct OutputDeleter {
    void operator()(nemo_speech_s2s_output* o) const noexcept { nemo_speech_s2s_output_destroy(o); }
};
using OutputHandle = std::unique_ptr<nemo_speech_s2s_output, OutputDeleter>;

Output
copy_output(const nemo_speech_s2s_output* o) {
    Output out;
    out.skipped = nemo_speech_s2s_output_skipped(o);
    out.text = nemo_speech_s2s_output_text(o);
    out.asr_text = nemo_speech_s2s_output_asr_text(o);
    out.function_text = nemo_speech_s2s_output_function_text(o);
    const float* a = nemo_speech_s2s_output_audio(o);
    const size_t n = nemo_speech_s2s_output_audio_count(o);
    std::vector<float> samples(a, a + n);
    out.audio = to_numpy(std::move(samples), {n});
    return out;
}

class Conversation {
   public:
    Conversation(Owned<nemo_speech_s2s_conversation> h, const EngineCall& opened_by)
        : h_(std::move(h), nemo_speech_s2s_last_error, "conversation is closed", opened_by) {}

    void push(const AudioArray& samples, int sample_rate) {
        h_.run([&](nemo_speech_s2s_conversation* c) {
            return nemo_speech_s2s_push_f32(c, samples.data(), samples.shape(0), sample_rate);
        });
    }
    void function_response(const std::string& json) {
        h_.run([&](nemo_speech_s2s_conversation* c) {
            return nemo_speech_s2s_function_response(c, json.c_str());
        });
    }
    void finish() { h_.run(nemo_speech_s2s_finish); }
    // Every output now available. When a step fails, the error carries the outputs produced
    // before it as its `outputs` attribute.
    std::vector<Output> drain() {
        std::vector<OutputHandle> outputs;
        auto copy = [&] {
            std::vector<Output> out;
            out.reserve(outputs.size());
            for (const auto& o : outputs) out.push_back(copy_output(o.get()));
            return out;
        };
        try {
            h_.run([&](nemo_speech_s2s_conversation* c) {
                while (true) {
                    nemo_speech_s2s_output* o = nullptr;
                    const auto status = nemo_speech_s2s_next(c, &o);
                    OutputHandle owned(o);
                    if (status != NEMO_SPEECH_S2S_OK || !owned)
                        return status;
                    outputs.push_back(std::move(owned));
                }
            });
        }
        catch (nb::python_error& e) {
            nb::setattr(e.value(), "outputs", nb::cast(copy()));
            throw;
        }
        return copy();
    }
    void close() { h_.close(); }
    bool closed() const { return h_.closed(); }

   private:
    Exclusive<nemo_speech_s2s_conversation> h_;
};

class VoiceChat {
   public:
    VoiceChat(
        const std::string& model_dir, int gpu, int max_streams,
        const std::optional<std::string>& config_file, const std::vector<std::string>& overrides)
        : engine_("VoiceChat", nemo_speech_s2s_last_error) {
        std::vector<const char*> override_ptrs;
        for (const auto& o : overrides) override_ptrs.push_back(o.c_str());
        nemo_speech_s2s_config cfg{};
        cfg.size = sizeof(cfg);
        cfg.model_dir = model_dir.c_str();
        cfg.gpu = gpu;
        cfg.max_streams = max_streams;
        cfg.config_file = config_file ? config_file->c_str() : nullptr;
        cfg.overrides = override_ptrs.data();
        cfg.override_count = override_ptrs.size();
        engine_.create(
            [&](nemo_speech_s2s_voicechat** out) { return nemo_speech_s2s_create(&cfg, out); },
            nemo_speech_s2s_destroy);
    }

    int output_sample_rate() const {
        return nemo_speech_s2s_output_sample_rate(engine_.use().get());
    }
    int input_sample_rate() const { return nemo_speech_s2s_input_sample_rate(engine_.use().get()); }
    int samples_per_step() const { return nemo_speech_s2s_samples_per_step(engine_.use().get()); }

    void warmup() { engine_.run(nemo_speech_s2s_warmup); }

    std::unique_ptr<Conversation> conversation(const std::optional<std::string>& system_prompt) {
        const auto use = engine_.use();
        auto c = open_handle(
            [&](nemo_speech_s2s_conversation** out) {
                return nemo_speech_s2s_conversation_open(
                    use.get(), system_prompt ? system_prompt->c_str() : nullptr, out);
            },
            nemo_speech_s2s_conversation_close, nemo_speech_s2s_last_error);
        return std::make_unique<Conversation>(std::move(c), use);
    }
    void close() { engine_.close(); }
    bool closed() const { return engine_.closed(); }

   private:
    Engine<nemo_speech_s2s_voicechat> engine_;
};

}  // namespace

void
bind_s2s(nb::module_& m) {
    nb::class_<Output>(
        m, "VoiceChatOutput",
        "One output of a conversation: VoiceChat.samples_per_step input samples (160 ms by "
        "default, two 80 ms model steps).")
        .def_ro("skipped", &Output::skipped)
        .def_ro("text", &Output::text, "Agent text delta.")
        .def_ro("asr_text", &Output::asr_text, "User transcript delta.")
        .def_ro("function_text", &Output::function_text, "Completed tool call as JSON, or ''.")
        .def_prop_ro(
            "audio", [](const Output& o) { return o.audio; }, nb::rv_policy::move,
            "Agent speech, float32 at the output sample rate.");

    nb::class_<Conversation> conversation(m, "VoiceChatConversation");
    conversation
        .def(
            "push", &Conversation::push, nb::arg("samples").noconvert(), nb::arg("sample_rate") = 0)
        .def("function_response", &Conversation::function_response, nb::arg("json"))
        .def("finish", &Conversation::finish)
        .def(
            "drain", &Conversation::drain,
            "Every output now available. A failed step raises with the outputs produced before "
            "it as the error's `outputs`.");
    bind_closing(conversation, "End the conversation; closing its VoiceChat closes it too.");

    nb::class_<VoiceChat> voicechat(m, "VoiceChat");
    voicechat
        .def(
            nb::init<
                const std::string&, int, int, const std::optional<std::string>&,
                const std::vector<std::string>&>(),
            nb::arg("model_dir"), nb::arg("gpu") = 0, nb::arg("max_streams") = 0,
            nb::arg("config_file").none() = nb::none(),
            nb::arg("overrides") = std::vector<std::string>{})
        .def_prop_ro("output_sample_rate", &VoiceChat::output_sample_rate)
        .def_prop_ro("input_sample_rate", &VoiceChat::input_sample_rate)
        .def_prop_ro("samples_per_step", &VoiceChat::samples_per_step)
        .def("warmup", &VoiceChat::warmup)
        .def(
            "conversation", &VoiceChat::conversation, nb::arg("system_prompt").none() = nb::none(),
            nb::keep_alive<0, 1>())
        .def_static(
            "config_help", [] { return std::string(nemo_speech_s2s_config_help()); },
            "Every configuration key with its description.");
    bind_closing(
        voicechat,
        "Free the model and its GPU memory now, after the calls in flight and with the "
        "conversations it opened.");
}

}  // namespace nemo_speech_py
