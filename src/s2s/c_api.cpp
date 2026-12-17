// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Maps the nemo_speech_s2s_* C ABI onto s2s::VoiceChat. A conversation buffers user audio into
// model steps as the realtime server does (s2s::ConversationInput).
#include <cstddef>
#include <cstring>
#include <deque>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include "audio_resampler.h"
#include "c_abi.h"
#include "conversation_input.h"
#include "errors.h"
#include "ggml-backend.h"
#include "nemo_speech/s2s.h"
#include "parameter_parser.h"
#include "voicechat.h"

namespace s2s = nemo_speech::s2s;
namespace common = nemo_speech::common;

struct nemo_speech_s2s_voicechat {
    std::unique_ptr<s2s::VoiceChat> impl;
};

struct nemo_speech_s2s_conversation {
    // Input at the model rate until the first push sets the caller's rate.
    explicit nemo_speech_s2s_conversation(nemo_speech_s2s_voicechat* owner)
        : voicechat(owner), input(*owner->impl, owner->impl->input_sample_rate()) {}
    // Ends the stream, also of an open that failed after create_stream(): its LLM slot, TTS
    // slots and conversation count are released.
    ~nemo_speech_s2s_conversation() {
        if (!stream)
            return;
        try {
            voicechat->impl->end_stream(*stream);
        }
        catch (...) {
        }
    }

    nemo_speech_s2s_voicechat* voicechat = nullptr;
    std::unique_ptr<s2s::S2SStream> stream;
    s2s::ConversationInput input;
    std::deque<s2s::S2SChunkResult> ready;  // outputs of finish(), returned by next()
    bool finished = false;
};

struct nemo_speech_s2s_output {
    s2s::S2SChunkResult value;
};

namespace {

thread_local std::string g_last_error;

template <class F>
nemo_speech_s2s_status
guard(F&& f) {
    try {
        return f();
    }
    catch (const std::bad_alloc&) {
        g_last_error = "out of memory";
        return NEMO_SPEECH_S2S_ERROR_OUT_OF_MEMORY;
    }
    catch (const std::invalid_argument& e) {
        g_last_error = e.what();
        return NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT;
    }
    catch (const nemo_speech::asr::ResourceExhausted& e) {
        g_last_error = e.what();
        return NEMO_SPEECH_S2S_ERROR_RESOURCE_EXHAUSTED;
    }
    catch (const std::exception& e) {
        g_last_error = e.what();
        return NEMO_SPEECH_S2S_ERROR_RUNTIME;
    }
    catch (...) {
        g_last_error = "unknown error";
        return NEMO_SPEECH_S2S_ERROR_RUNTIME;
    }
}

// The s2s: section as nemo-speech serve reads it, so its YAML files load unchanged: the runtime
// keys, and the server's engine switch and realtime WebSocket limits, validated and ignored.
void
register_config(common::ParameterParser& parser, s2s::VoiceChatServerConfig& cfg) {
    parser.Register("s2s", cfg);
    common::RegisterIgnoredEngineSwitch(parser, "s2s");
    for (const char* key : {"s2s.max_session_seconds", "s2s.max_pending_function_responses"})
        parser.Register(
            key, [key](const std::string& v) { (void)common::detail::to_int(key, v); },
            "Realtime WebSocket server limit; ignored by the library");
    parser.Register(
        "s2s.output_text_events",
        [](const std::string& v) { (void)common::detail::to_bool("s2s.output_text_events", v); },
        "Realtime WebSocket server events; ignored by the library", {}, true);
}

}  // namespace

extern "C" {

nemo_speech_s2s_status
nemo_speech_s2s_create(const nemo_speech_s2s_config* cfg, nemo_speech_s2s_voicechat** out) {
    if (!out)
        return NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT;
    *out = nullptr;
    return guard([&] {
        // Library defaults, then config_file's s2s: section, then the typed fields, then
        // overrides.
        s2s::VoiceChatServerConfig vc;
        common::ParameterParser parser;
        register_config(parser, vc);
        if (HAS_FIELD(cfg, nemo_speech_s2s_config, config_file) && cfg->config_file &&
            *cfg->config_file)
            parser.ApplyYaml(cfg->config_file, {"s2s"});
        if (HAS_FIELD(cfg, nemo_speech_s2s_config, model_dir) && cfg->model_dir && *cfg->model_dir)
            vc.model_dir = cfg->model_dir;
        if (HAS_FIELD(cfg, nemo_speech_s2s_config, gpu))
            vc.gpu = cfg->gpu;
        if (HAS_FIELD(cfg, nemo_speech_s2s_config, max_streams) && cfg->max_streams > 0)
            vc.tuning.max_streams = cfg->max_streams;
        if (HAS_FIELD(cfg, nemo_speech_s2s_config, override_count))
            parser.ApplyOverrides("s2s", cfg->overrides, cfg->override_count);
        if (vc.model_dir.empty())
            throw std::invalid_argument(
                "nemo_speech_s2s_config.model_dir (or s2s.model_dir) is required");
        auto config = s2s::voicechat_config_from_model_dir(
            vc.model_dir, vc.gpu, vc.tuning.max_streams, vc.tuning);
        config.verbose = vc.verbose;
        // The VoiceChat graphs use operations only the CUDA backend implements; refuse here
        // rather than abort in the scheduler on the first step.
        ggml_runtime::load_dynamic_backends();
        s2s::require_cuda_device(vc.gpu);
        auto h = std::make_unique<nemo_speech_s2s_voicechat>();
        h->impl = std::make_unique<s2s::VoiceChat>(std::move(config));
        *out = h.release();
        return NEMO_SPEECH_S2S_OK;
    });
}

void
nemo_speech_s2s_destroy(nemo_speech_s2s_voicechat* voicechat) {
    delete voicechat;
}

nemo_speech_s2s_status
nemo_speech_s2s_warmup(nemo_speech_s2s_voicechat* voicechat) {
    if (!voicechat)
        return NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT;
    return guard([&] {
        voicechat->impl->warmup();
        return NEMO_SPEECH_S2S_OK;
    });
}

int32_t
nemo_speech_s2s_output_sample_rate(const nemo_speech_s2s_voicechat* voicechat) {
    return voicechat ? voicechat->impl->output_sample_rate() : 0;
}

int32_t
nemo_speech_s2s_input_sample_rate(const nemo_speech_s2s_voicechat* voicechat) {
    return voicechat ? voicechat->impl->input_sample_rate() : 0;
}

int32_t
nemo_speech_s2s_samples_per_step(const nemo_speech_s2s_voicechat* voicechat) {
    return voicechat ? voicechat->impl->samples_per_step() : 0;
}

const char*
nemo_speech_s2s_config_help(void) {
    static const std::string help = [] {
        s2s::VoiceChatServerConfig vc;
        common::ParameterParser parser;
        register_config(parser, vc);
        return parser.Help();
    }();
    return help.c_str();
}

nemo_speech_s2s_status
nemo_speech_s2s_conversation_open(
    nemo_speech_s2s_voicechat* voicechat, const char* system_prompt,
    nemo_speech_s2s_conversation** out) {
    if (!voicechat || !out)
        return NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT;
    *out = nullptr;
    return guard([&] {
        auto c = std::make_unique<nemo_speech_s2s_conversation>(voicechat);
        c->stream = voicechat->impl->create_stream();
        if (system_prompt && *system_prompt)
            voicechat->impl->prefill_system_prompt(*c->stream, system_prompt);
        *out = c.release();
        return NEMO_SPEECH_S2S_OK;
    });
}

nemo_speech_s2s_status
nemo_speech_s2s_push_f32(
    nemo_speech_s2s_conversation* c, const float* samples, size_t n_samples, int32_t sample_rate) {
    if (!c)
        return NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT;
    return guard([&] {
        if (!samples && n_samples)
            throw std::invalid_argument("samples must not be NULL");
        if (c->finished || c->input.finished())
            throw std::invalid_argument("the conversation is finished");
        if (!n_samples)
            return NEMO_SPEECH_S2S_OK;
        const int rate = sample_rate > 0 ? sample_rate : c->voicechat->impl->input_sample_rate();
        if (!nemo_speech::audio::supported_input_sample_rate(rate))
            throw std::invalid_argument("sample_rate must be 0 or 8000-96000 Hz");
        if (!c->input.started())
            c->input.set_input_rate(rate);
        else if (rate != c->input.input_rate())
            throw std::invalid_argument("the sample rate cannot change within a conversation");
        c->input.push(samples, n_samples);
        return NEMO_SPEECH_S2S_OK;
    });
}

nemo_speech_s2s_status
nemo_speech_s2s_function_response(nemo_speech_s2s_conversation* c, const char* response_json) {
    if (!c || !response_json)
        return NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT;
    return guard([&] {
        c->input.add_function_response(response_json);
        return NEMO_SPEECH_S2S_OK;
    });
}

nemo_speech_s2s_status
nemo_speech_s2s_next(nemo_speech_s2s_conversation* c, nemo_speech_s2s_output** out) {
    if (!c || !out)
        return NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT;
    *out = nullptr;
    return guard([&] {
        auto o = std::make_unique<nemo_speech_s2s_output>();
        if (!c->ready.empty()) {
            o->value = std::move(c->ready.front());
            c->ready.pop_front();
        } else {
            if (c->finished || !c->input.step_ready())
                return NEMO_SPEECH_S2S_OK;  // need more audio
            o->value = c->input.step(*c->stream);
        }
        *out = o.release();
        return NEMO_SPEECH_S2S_OK;
    });
}

nemo_speech_s2s_status
nemo_speech_s2s_finish(nemo_speech_s2s_conversation* c) {
    if (!c)
        return NEMO_SPEECH_S2S_ERROR_INVALID_ARGUMENT;
    return guard([&] {
        if (c->finished)
            return NEMO_SPEECH_S2S_OK;
        c->input.finish();  // pads the last partial step with silence
        while (c->input.step_ready()) c->ready.push_back(c->input.step(*c->stream));
        c->ready.push_back(c->voicechat->impl->finish_stream(*c->stream));
        c->finished = true;
        return NEMO_SPEECH_S2S_OK;
    });
}

void
nemo_speech_s2s_conversation_close(nemo_speech_s2s_conversation* c) {
    delete c;
}

bool
nemo_speech_s2s_output_skipped(const nemo_speech_s2s_output* output) {
    return output ? output->value.skipped : true;
}
const char*
nemo_speech_s2s_output_text(const nemo_speech_s2s_output* output) {
    return output ? output->value.text.c_str() : "";
}
const char*
nemo_speech_s2s_output_asr_text(const nemo_speech_s2s_output* output) {
    return output ? output->value.asr_text.c_str() : "";
}
const char*
nemo_speech_s2s_output_function_text(const nemo_speech_s2s_output* output) {
    return output ? output->value.function_text.c_str() : "";
}
const float*
nemo_speech_s2s_output_audio(const nemo_speech_s2s_output* output) {
    return output ? output->value.audio.data() : nullptr;
}
size_t
nemo_speech_s2s_output_audio_count(const nemo_speech_s2s_output* output) {
    return output ? output->value.audio.size() : 0;
}
void
nemo_speech_s2s_output_destroy(nemo_speech_s2s_output* output) {
    delete output;
}

const char*
nemo_speech_s2s_last_error(void) {
    return g_last_error.c_str();
}

}  // extern "C"
