// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Maps the nemo_speech_asr_* C ABI onto the C++ recognizer. Exceptions become status
// codes and thread-local errors; no C++ types cross the boundary.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "audio_ingest.h"
#include "c_abi.h"
#include "diar/diarizer.h"
#include "errors.h"
#include "nemo_speech/asr.h"
#include "nemo_speech/audio.h"
#include "nemo_speech/diar.h"
#include "parameter_parser.h"
#include "recognizer.h"
#include "speechlm_json.h"
#include "subtitles.h"
#include "types.h"
#if defined(NEMO_SPEECH_C_API_SALM)
#include "salm_recognizer.h"
#endif

namespace asr_core = nemo_speech::asr;

using CancelFlag = std::shared_ptr<std::atomic<bool>>;

struct nemo_speech_asr_recognizer {
    std::unique_ptr<asr_core::Recognizer> impl;
    // Fixed for the recognizer's life; cached so the returned strings stay valid.
    std::vector<std::string> languages;
    std::vector<std::string> translation_languages;
};
struct nemo_speech_asr_stream {
    std::unique_ptr<asr_core::RecognitionStream> impl;
    bool finished = false;
    std::optional<asr_core::Result> pending_final;
    bool interim_results = true;
    // Late punctuation of interims skipped because interim_results is off; sent with the next
    // returned result.
    std::string carried_punctuation;
    CancelFlag cancel;  // null = never cancelled
};
struct nemo_speech_asr_result {
    asr_core::Result value;
    std::string details_json;  // speech-LLM details; empty for other backends
};
struct nemo_speech_asr_cancel_token {
    CancelFlag flag = std::make_shared<std::atomic<bool>>(false);
};
struct nemo_speech_audio {
    nemo_speech::audio::DecodedAudio value;
};
struct nemo_speech_diar_model {
    std::shared_ptr<asr_core::Diarizer> impl;
};
// One diarization job: a live stream (impl set) or a finished offline result
// (offline set). Core stream state retains the model resources it needs.
struct nemo_speech_diar_stream {
    std::unique_ptr<asr_core::DiarizationStream> impl;
    std::optional<asr_core::DiarizationResult> offline;
};

namespace {

thread_local std::string g_last_error;
void
set_last_error(const std::string& m) {
    g_last_error = m;
}

std::string
str_or_empty(const char* s) {
    return s ? std::string(s) : std::string();
}

// Assigns a C string when the caller set one, so a NULL field keeps the config_file value.
void
assign_if_set(std::string& field, const char* value) {
    if (value)
        field = value;
}

asr_core::BatchingConfig
to_batching(const nemo_speech_asr_batching_config* b, asr_core::BatchingConfig cfg = {}) {
    if (!b)
        return cfg;
    if (HAS_FIELD(b, nemo_speech_asr_batching_config, enable))
        cfg.enabled = b->enable;
    if (HAS_FIELD(b, nemo_speech_asr_batching_config, max_batch_size) && b->max_batch_size > 0)
        cfg.max_batch_size = b->max_batch_size;
    if (HAS_FIELD(b, nemo_speech_asr_batching_config, max_queue_delay_us) &&
        b->max_queue_delay_us >= 0)
        cfg.max_queue_delay_us = b->max_queue_delay_us;
    if (HAS_FIELD(b, nemo_speech_asr_batching_config, max_queue_depth) && b->max_queue_depth > 0)
        cfg.max_queue_depth = b->max_queue_depth;
    if (HAS_FIELD(b, nemo_speech_asr_batching_config, ingress_cohort_delay_us) &&
        b->ingress_cohort_delay_us >= 0)
        cfg.ingress_cohort_delay_us = b->ingress_cohort_delay_us;
    if (HAS_FIELD(b, nemo_speech_asr_batching_config, state_arena_slots) &&
        b->state_arena_slots > 0)
        cfg.state_arena_slots = b->state_arena_slots;
    return cfg;
}

// The asr: section as the CLI and servers register it, so their YAML files load unchanged.
void
register_config(nemo_speech::common::ParameterParser& parser, asr_core::RecognizerConfig& cfg) {
    parser.Register("asr", cfg);
    nemo_speech::common::RegisterIgnoredEngineSwitch(parser, "asr");
}

// nemo_speech_asr_backend_config as the headers up to SOVERSION 2 declare it. Fields added
// since start past its sizeof, so HAS_FIELD never reads a released caller's padding.
struct backend_config_v2 {
    size_t size;
    int32_t gpu;
};
static_assert(
    offsetof(nemo_speech_asr_backend_config, threads) >= sizeof(backend_config_v2),
    "new backend fields start past the released struct");

asr_core::RecognizerConfig
to_config(const nemo_speech_asr_recognizer_config* c) {
    asr_core::RecognizerConfig cfg;  // library defaults
    if (!c)
        return cfg;
    nemo_speech::common::ParameterParser parser;
    register_config(parser, cfg);
    if (HAS_FIELD(c, nemo_speech_asr_recognizer_config, config_file) && c->config_file &&
        *c->config_file)
        parser.ApplyYaml(c->config_file, {"asr"});
    if (HAS_FIELD(c, nemo_speech_asr_recognizer_config, backend) && c->backend) {
        const auto* b = c->backend;
        if (HAS_FIELD(b, nemo_speech_asr_backend_config, gpu))
            cfg.backend.gpu = b->gpu;
        if (HAS_FIELD(b, nemo_speech_asr_backend_config, threads) && b->threads > 0)
            cfg.backend.threads = b->threads;
    }
    if (HAS_FIELD(c, nemo_speech_asr_recognizer_config, model) && c->model) {
        const auto* m = c->model;
        if (HAS_FIELD(m, nemo_speech_asr_model_config, path))
            assign_if_set(cfg.model.path, m->path);
        if (HAS_FIELD(m, nemo_speech_asr_model_config, name))
            assign_if_set(cfg.model.name, m->name);
    }
    if (HAS_FIELD(c, nemo_speech_asr_recognizer_config, streaming) && c->streaming) {
        const auto* e = c->streaming;
        if (HAS_FIELD(e, nemo_speech_asr_streaming_config, chunk_size))
            cfg.streaming.chunk_size = e->chunk_size;
        if (HAS_FIELD(e, nemo_speech_asr_streaming_config, ctc_left_padding))
            cfg.streaming.ctc_left_padding = e->ctc_left_padding;
        if (HAS_FIELD(e, nemo_speech_asr_streaming_config, ctc_right_padding))
            cfg.streaming.ctc_right_padding = e->ctc_right_padding;
        if (HAS_FIELD(e, nemo_speech_asr_streaming_config, rnnt_right_context))
            cfg.streaming.rnnt_right_context = e->rnnt_right_context;
    }
    if (HAS_FIELD(c, nemo_speech_asr_recognizer_config, decoder) && c->decoder) {
        const auto* d = c->decoder;
        if (HAS_FIELD(d, nemo_speech_asr_decoder_config, kind))
            cfg.decoder.kind = (d->kind == NEMO_SPEECH_ASR_DECODER_FLASHLIGHT)
                                   ? asr_core::DecoderConfig::Kind::Flashlight
                                   : asr_core::DecoderConfig::Kind::Greedy;
        if (HAS_FIELD(d, nemo_speech_asr_decoder_config, flashlight_lm))
            assign_if_set(cfg.decoder.lm_path, d->flashlight_lm);
        if (HAS_FIELD(d, nemo_speech_asr_decoder_config, flashlight_lexicon))
            assign_if_set(cfg.decoder.lexicon_path, d->flashlight_lexicon);
        if (HAS_FIELD(d, nemo_speech_asr_decoder_config, flashlight_tokenizer))
            assign_if_set(cfg.decoder.tokenizer_path, d->flashlight_tokenizer);
        if (HAS_FIELD(d, nemo_speech_asr_decoder_config, beam_size) && d->beam_size > 0)
            cfg.decoder.beam_size = d->beam_size;
        if (HAS_FIELD(d, nemo_speech_asr_decoder_config, beam_size_token) && d->beam_size_token > 0)
            cfg.decoder.beam_size_token = d->beam_size_token;
        if (HAS_FIELD(d, nemo_speech_asr_decoder_config, beam_threshold) && d->beam_threshold > 0)
            cfg.decoder.beam_threshold = d->beam_threshold;
        if (HAS_FIELD(d, nemo_speech_asr_decoder_config, lm_weight))
            cfg.decoder.lm_weight = d->lm_weight;
        if (HAS_FIELD(d, nemo_speech_asr_decoder_config, word_insertion_score))
            cfg.decoder.word_insertion_score = d->word_insertion_score;
        if (HAS_FIELD(d, nemo_speech_asr_decoder_config, max_boost) && d->max_boost > 0)
            cfg.decoder.max_boost = d->max_boost;
    }
    if (HAS_FIELD(c, nemo_speech_asr_recognizer_config, vad) && c->vad) {
        const auto* v = c->vad;
        if (HAS_FIELD(v, nemo_speech_asr_vad_config, model_path))
            assign_if_set(cfg.vad.model_path, v->model_path);
        if (HAS_FIELD(v, nemo_speech_asr_vad_config, enable_masking))
            cfg.vad.masker.mask_enable = v->enable_masking;
        if (HAS_FIELD(v, nemo_speech_asr_vad_config, onset) && v->onset > 0)
            cfg.vad.masker.onset = v->onset;
        if (HAS_FIELD(v, nemo_speech_asr_vad_config, offset) && v->offset > 0)
            cfg.vad.masker.offset = v->offset;
    }
    if (HAS_FIELD(c, nemo_speech_asr_recognizer_config, endpointing) && c->endpointing) {
        const auto* e = c->endpointing;
        if (HAS_FIELD(e, nemo_speech_asr_endpointing_config, enable))
            cfg.endpointing.enable = e->enable;
        if (HAS_FIELD(e, nemo_speech_asr_endpointing_config, vad_based))
            cfg.endpointing.vad_based = e->vad_based;
        if (HAS_FIELD(e, nemo_speech_asr_endpointing_config, stop_history_eou_ms) &&
            e->stop_history_eou_ms > 0)
            cfg.endpointing.stop_history_eou_ms = e->stop_history_eou_ms;
    }
    if (HAS_FIELD(c, nemo_speech_asr_recognizer_config, postproc) && c->postproc) {
        const auto* p = c->postproc;
        if (HAS_FIELD(p, nemo_speech_asr_postproc_config, profanity_list_path))
            assign_if_set(cfg.postproc.profanity_list_path, p->profanity_list_path);
        if (HAS_FIELD(p, nemo_speech_asr_postproc_config, itn_model_dir))
            assign_if_set(cfg.postproc.itn_model_dir, p->itn_model_dir);
        if (HAS_FIELD(p, nemo_speech_asr_postproc_config, pnc_model_path))
            assign_if_set(cfg.postproc.pnc_model_path, p->pnc_model_path);
    }
    if (HAS_FIELD(c, nemo_speech_asr_recognizer_config, diar) && c->diar) {
        const auto* d = c->diar;
        if (HAS_FIELD(d, nemo_speech_asr_diar_config, model_path))
            assign_if_set(cfg.diar.model_path, d->model_path);
        // As in diar.h: the preset seeds the geometry and the frame fields refine it. (The
        // core's own preset key replaces the geometry instead, so resolve it here.)
        if (HAS_FIELD(d, nemo_speech_asr_diar_config, preset) && d->preset && *d->preset) {
            cfg.diar.geometry = asr_core::DiarGeometry::preset(d->preset);
            cfg.diar.preset.clear();
        }
        auto& geo = cfg.diar.geometry;
        if (HAS_FIELD(d, nemo_speech_asr_diar_config, chunk_frames) && d->chunk_frames > 0)
            geo.chunk_len = d->chunk_frames;
        if (HAS_FIELD(d, nemo_speech_asr_diar_config, right_context_frames) &&
            d->right_context_frames > 0)
            geo.chunk_right_context = d->right_context_frames;
        if (HAS_FIELD(d, nemo_speech_asr_diar_config, left_context_frames) &&
            d->left_context_frames >= 0)
            geo.chunk_left_context = d->left_context_frames;
        if (HAS_FIELD(d, nemo_speech_asr_diar_config, fifo_frames) && d->fifo_frames > 0)
            geo.fifo_len = d->fifo_frames;
        if (HAS_FIELD(d, nemo_speech_asr_diar_config, spkcache_frames) && d->spkcache_frames > 0)
            geo.spkcache_len = d->spkcache_frames;
        if (HAS_FIELD(d, nemo_speech_asr_diar_config, update_period_frames) &&
            d->update_period_frames > 0)
            geo.spkcache_update_period = d->update_period_frames;
    }
    if (HAS_FIELD(c, nemo_speech_asr_recognizer_config, batching) && c->batching)
        cfg.batching = to_batching(c->batching, cfg.batching);
    if (HAS_FIELD(c, nemo_speech_asr_recognizer_config, salm) && c->salm) {
        const auto* s = c->salm;
        if (HAS_FIELD(s, nemo_speech_asr_salm_config, encoder_path))
            assign_if_set(cfg.salm.encoder_path, s->encoder_path);
        if (HAS_FIELD(s, nemo_speech_asr_salm_config, max_sequences) && s->max_sequences > 0)
            cfg.salm.max_sequences = s->max_sequences;
        if (HAS_FIELD(s, nemo_speech_asr_salm_config, mtp_draft) && s->mtp_draft >= 0)
            cfg.salm.mtp_draft = s->mtp_draft;
        if (HAS_FIELD(s, nemo_speech_asr_salm_config, n_cpu_moe) && s->n_cpu_moe > 0)
            cfg.salm.n_cpu_moe = s->n_cpu_moe;
        if (HAS_FIELD(s, nemo_speech_asr_salm_config, batched) && s->batched >= 0)
            cfg.salm.batched = s->batched != 0;
    }
    if (HAS_FIELD(c, nemo_speech_asr_recognizer_config, override_count))
        parser.ApplyOverrides("asr", c->overrides, c->override_count);
    // A language model always selects the flashlight decoder, however it was set.
    if (!cfg.decoder.lm_path.empty())
        cfg.decoder.kind = asr_core::DecoderConfig::Kind::Flashlight;
    return cfg;
}

// nemo_speech_asr_recognition_options as the headers up to SOVERSION 2 declare it (through
// max_speaker_count): what nemo_speech_asr_recognition_options_default() returns. It returns
// by value, so a binary built against those headers sets aside only this much for the result,
// and on Windows the DLL it loads has the same name whatever the struct's size.
struct recognition_options_v2 {
    size_t size;
    const char* request_id;
    const char* language_code;
    bool interim_results;
    bool enable_word_time_offsets;
    bool enable_automatic_punctuation;
    bool verbatim_transcripts;
    bool profanity_filter;
    int32_t stop_history_eou_ms;
    const nemo_speech_asr_speech_context* speech_contexts;
    size_t speech_context_count;
    int32_t max_alternatives;
    bool enable_speaker_diarization;
    int32_t max_speaker_count;
};
static_assert(
    offsetof(recognition_options_v2, max_speaker_count) ==
        offsetof(nemo_speech_asr_recognition_options, max_speaker_count),
    "the released fields keep their offsets");

// A struct from a header that has interim_words: the released layout and the one that only added
// target_language end before it, and their callers always got interim results.
bool
is_extended_options(const nemo_speech_asr_recognition_options* o) {
    return HAS_FIELD(o, nemo_speech_asr_recognition_options, interim_words);
}

// The request's own reference to its cancel token's state. Each request reads the token once, when
// it starts, and only this reference afterwards (asr.h: when the caller may destroy the token).
CancelFlag
cancel_flag_of(const nemo_speech_asr_recognition_options* o) {
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, cancel_token) && o->cancel_token)
        return o->cancel_token->flag;
    return nullptr;
}

// `cancel` is the request's flag from cancel_flag_of; the token itself is not read again.
asr_core::AsrRequestOptions
to_options(const nemo_speech_asr_recognition_options* o, const CancelFlag& cancel) {
    asr_core::AsrRequestOptions opts;
    if (cancel)
        opts.cancelled = [cancel] { return cancel->load(std::memory_order_relaxed); };
    if (!o)
        return opts;
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, max_alternatives) &&
        o->max_alternatives > 1)
        opts.max_alternatives = o->max_alternatives;
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, enable_word_time_offsets))
        opts.enable_word_time_offsets = o->enable_word_time_offsets;
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, enable_automatic_punctuation))
        opts.enable_automatic_punctuation = o->enable_automatic_punctuation;
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, verbatim_transcripts))
        opts.verbatim_transcripts = o->verbatim_transcripts;
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, profanity_filter))
        opts.profanity_filter = o->profanity_filter;
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, stop_history_eou_ms) &&
        o->stop_history_eou_ms > 0)
        opts.stop_history_eou_ms = static_cast<float>(o->stop_history_eou_ms);
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, enable_speaker_diarization))
        opts.enable_speaker_diarization = o->enable_speaker_diarization;
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, max_speaker_count) &&
        o->max_speaker_count > 0)
        opts.max_speaker_count = o->max_speaker_count;
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, target_language))
        opts.target_language = str_or_empty(o->target_language);
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, speech_context_count) &&
        o->speech_contexts) {
        for (size_t i = 0; i < o->speech_context_count; ++i) {
            const nemo_speech_asr_speech_context& sc = o->speech_contexts[i];
            asr_core::AsrRequestOptions::Boost b;
            b.boost = sc.boost;
            if (sc.phrases) {
                for (size_t j = 0; j < sc.phrase_count; ++j)
                    b.phrases.push_back(str_or_empty(sc.phrases[j]));
            }
            opts.speech_contexts.push_back(std::move(b));
        }
    }

    auto& lm = opts.speechlm;
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, task) &&
        o->task == NEMO_SPEECH_ASR_TASK_TRANSLATE)
        lm.task = "translate";
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, target_language))
        lm.target_language = str_or_empty(o->target_language);
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, instructions))
        lm.instructions = str_or_empty(o->instructions);
    // As given (0, the struct's default, is greedy): the speech-LLM backend rejects values outside
    // [0, 1], NaN included.
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, temperature))
        lm.temperature = o->temperature;
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, seed) && o->has_seed) {
        lm.has_seed = true;
        lm.seed = o->seed;
    }
    if (HAS_FIELD(o, nemo_speech_asr_recognition_options, on_text_user_data) && o->on_text) {
        const auto callback = o->on_text;
        void* const user_data = o->on_text_user_data;
        lm.on_text = [callback, user_data](std::string_view text) {
            callback(text.data(), text.size(), user_data);
        };
    }
    return opts;
}

// The releases up to SOVERSION 2 ignored interim_results and always streamed interims; a caller
// built against their header keeps getting them.
bool
interim_results_of(const nemo_speech_asr_recognition_options* o) {
    return is_extended_options(o) ? o->interim_results : true;
}

bool
interim_words_of(const nemo_speech_asr_recognition_options* o) {
    return is_extended_options(o) && o->interim_words;
}

bool
is_cancelled(const CancelFlag& flag) {
    return flag && flag->load(std::memory_order_relaxed);
}

std::unique_ptr<nemo_speech_asr_result>
make_result(asr_core::Result value) {
    auto r = std::make_unique<nemo_speech_asr_result>();
    if (value.speechlm)
        r->details_json = asr_core::speechlm_details_json(*value.speechlm);
    r->value = std::move(value);
    return r;
}

std::string
lang_of(const nemo_speech_asr_recognition_options* o) {
    return (HAS_FIELD(o, nemo_speech_asr_recognition_options, language_code))
               ? str_or_empty(o->language_code)
               : std::string();
}

// Converts exceptions to status codes and last-error text.
template <class F>
nemo_speech_asr_status
guard(F&& f) {
    try {
        return f();
    }
    catch (const std::bad_alloc&) {
        set_last_error("out of memory");
        return NEMO_SPEECH_ASR_ERROR_OUT_OF_MEMORY;
    }
    catch (const std::invalid_argument& e) {
        set_last_error(e.what());
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    }
    catch (const asr_core::ResourceExhausted& e) {
        set_last_error(e.what());
        return NEMO_SPEECH_ASR_ERROR_RESOURCE_EXHAUSTED;
    }
    catch (const asr_core::Unavailable& e) {
        set_last_error(e.what());
        return NEMO_SPEECH_ASR_ERROR_UNAVAILABLE;
    }
    catch (const asr_core::Cancelled& e) {
        set_last_error(e.what());
        return NEMO_SPEECH_ASR_ERROR_CANCELLED;
    }
    catch (const std::exception& e) {
        set_last_error(e.what());
        return NEMO_SPEECH_ASR_ERROR_RUNTIME;
    }
    catch (...) {
        set_last_error("unknown error");
        return NEMO_SPEECH_ASR_ERROR_RUNTIME;
    }
}

// The library's default recognition options in the caller's first `size` bytes.
void
write_default_options(void* out, size_t size) {
    nemo_speech_asr_recognition_options o;
    std::memset(&o, 0, sizeof(o));
    o.size = size;
    o.max_alternatives = 1;    // 1-best
    o.interim_results = true;  // as Riva's library and clients
    std::memset(out, 0, size);
    std::memcpy(out, &o, std::min(size, sizeof(o)));
}

}  // namespace

extern "C" {

nemo_speech_asr_status
nemo_speech_asr_recognition_options_init(
    nemo_speech_asr_recognition_options* options, size_t size) {
    if (!options || size < sizeof(size_t)) {
        set_last_error("recognition options: NULL options or size below sizeof(size_t)");
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    }
    write_default_options(options, size);
    return NEMO_SPEECH_ASR_OK;
}

// No longer declared in asr.h (see nemo_speech_asr_recognition_options_init); exported for
// binaries built against earlier headers.
NEMO_SPEECH_ASR_API recognition_options_v2
nemo_speech_asr_recognition_options_default(void) {
    recognition_options_v2 o;
    write_default_options(&o, sizeof(o));
    return o;
}

nemo_speech_asr_salm_config
nemo_speech_asr_salm_config_default(void) {
    nemo_speech_asr_salm_config c;
    std::memset(&c, 0, sizeof(c));
    c.size = sizeof(c);
    c.mtp_draft = -1;  // library default
    c.batched = -1;
    return c;
}

nemo_speech_asr_status
nemo_speech_asr_create(
    const nemo_speech_asr_recognizer_config* cfg, nemo_speech_asr_recognizer** out) {
    if (!out)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    *out = nullptr;
    return guard([&] {
        asr_core::RecognizerConfig rc = to_config(cfg);
        asr_core::resolve_salm_encoder(rc);
        auto h = std::make_unique<nemo_speech_asr_recognizer>();
        if (!rc.salm.encoder_path.empty()) {
#if defined(NEMO_SPEECH_C_API_SALM)
            // model.path is the LLM GGUF; the backend reports a missing one like every entrypoint.
            auto backend = nemo_speech::speechlm::make_salm_backend(rc);
            h->impl = std::make_unique<asr_core::Recognizer>(std::move(rc), std::move(backend));
#else
            set_last_error(
                "recognizer config: salm.encoder_path requires a library built with "
                "NEMO_SPEECH_BUILD_SPEECHLM");
            return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
#endif
        } else {
            if (rc.model.path.empty()) {
                set_last_error("recognizer config: model.path is required");
                return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
            }
            h->impl = std::make_unique<asr_core::Recognizer>(std::move(rc));
        }
        h->languages = h->impl->supported_languages();
        h->translation_languages = h->impl->translation_languages();
        *out = h.release();
        return NEMO_SPEECH_ASR_OK;
    });
}

void
nemo_speech_asr_destroy(nemo_speech_asr_recognizer* recognizer) {
    delete recognizer;
}

nemo_speech_asr_status
nemo_speech_asr_recognize_f32(
    nemo_speech_asr_recognizer* recognizer, const nemo_speech_asr_recognition_options* options,
    const float* samples, size_t n_samples, int32_t sample_rate, nemo_speech_asr_result** out) {
    if (!recognizer || !out)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    *out = nullptr;
    return guard([&] {
        const CancelFlag cancel = cancel_flag_of(options);
        if (!samples || n_samples == 0) {
            set_last_error("empty audio");
            return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
        }
        if (is_cancelled(cancel)) {
            set_last_error("request cancelled");
            return NEMO_SPEECH_ASR_ERROR_CANCELLED;
        }
        *out = make_result(recognizer->impl->recognize(
                               samples, n_samples, to_options(options, cancel), lang_of(options),
                               sample_rate))
                   .release();
        return NEMO_SPEECH_ASR_OK;
    });
}

nemo_speech_asr_status
nemo_speech_asr_streaming_recognize(
    nemo_speech_asr_recognizer* recognizer, const nemo_speech_asr_recognition_options* options,
    nemo_speech_asr_stream** out) {
    if (!recognizer || !out)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    *out = nullptr;
    return guard([&] {
        auto h = std::make_unique<nemo_speech_asr_stream>();
        h->cancel = cancel_flag_of(options);
        h->impl =
            recognizer->impl->streaming_recognize(to_options(options, h->cancel), lang_of(options));
        h->impl->set_interim_words(interim_words_of(options));
        h->interim_results = interim_results_of(options);
        *out = h.release();
        return NEMO_SPEECH_ASR_OK;
    });
}

nemo_speech_asr_status
nemo_speech_asr_stream_push_f32(
    nemo_speech_asr_stream* stream, const float* samples, size_t n_samples, int32_t sample_rate) {
    if (!stream)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    return guard([&] {
        if (samples == nullptr && n_samples > 0) {
            set_last_error("audio samples must not be null when n_samples is nonzero");
            return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
        }
        if (is_cancelled(stream->cancel))
            throw asr_core::Cancelled("stream cancelled");
        if (samples && n_samples)
            stream->impl->push(samples, n_samples, sample_rate);
        return NEMO_SPEECH_ASR_OK;
    });
}

nemo_speech_asr_status
nemo_speech_asr_stream_force_endpoint(nemo_speech_asr_stream* stream) {
    if (!stream)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    return guard([&] {
        if (is_cancelled(stream->cancel))
            throw asr_core::Cancelled("stream cancelled");
        stream->impl->force_endpoint();
        return NEMO_SPEECH_ASR_OK;
    });
}

nemo_speech_asr_status
nemo_speech_asr_stream_finish(nemo_speech_asr_stream* stream) {
    if (!stream)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    return guard([&] {
        if (is_cancelled(stream->cancel))
            throw asr_core::Cancelled("stream cancelled");
        stream->pending_final = stream->impl->finish();
        stream->finished = true;
        return NEMO_SPEECH_ASR_OK;
    });
}

nemo_speech_asr_status
nemo_speech_asr_stream_next(nemo_speech_asr_stream* stream, nemo_speech_asr_result** out) {
    if (!stream || !out)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    *out = nullptr;
    return guard([&] {
        if (is_cancelled(stream->cancel))
            throw asr_core::Cancelled("stream cancelled");
        std::optional<asr_core::Result> r;
        if (stream->finished) {
            r = std::move(stream->pending_final);
            stream->pending_final.reset();
        } else {
            r = stream->impl->next();
            // Finals only: skip interims, keeping the late punctuation they carry.
            while (r && !r->is_final && !stream->interim_results) {
                stream->carried_punctuation += r->late_punctuation;
                r = stream->impl->next();
            }
        }
        if (r) {
            r->late_punctuation =
                std::exchange(stream->carried_punctuation, {}) + r->late_punctuation;
            *out = make_result(std::move(*r)).release();
        }
        return NEMO_SPEECH_ASR_OK;
    });
}

void
nemo_speech_asr_stream_close(nemo_speech_asr_stream* stream) {
    delete stream;
}

namespace {
// Returns alternative `alt` (best-first), or nullptr when out of range.
const asr_core::Alternative*
alt_at(const nemo_speech_asr_result* r, size_t alt) {
    return (r && alt < r->value.alternatives.size()) ? &r->value.alternatives[alt] : nullptr;
}
}  // namespace

bool
nemo_speech_asr_result_is_final(const nemo_speech_asr_result* result) {
    return result ? result->value.is_final : false;
}
float
nemo_speech_asr_result_audio_processed(const nemo_speech_asr_result* result) {
    return result ? result->value.audio_processed : 0.0f;
}
int32_t
nemo_speech_asr_result_channel_tag(const nemo_speech_asr_result* result) {
    return result ? result->value.channel_tag : 0;
}
size_t
nemo_speech_asr_result_alternative_count(const nemo_speech_asr_result* result) {
    return result ? result->value.alternatives.size() : 0;
}
const char*
nemo_speech_asr_result_transcript(const nemo_speech_asr_result* result, size_t alt) {
    const auto* a = alt_at(result, alt);
    return a ? a->transcript.c_str() : "";
}
float
nemo_speech_asr_result_confidence(const nemo_speech_asr_result* result, size_t alt) {
    const auto* a = alt_at(result, alt);
    return a ? a->confidence : 0.0f;
}
size_t
nemo_speech_asr_result_word_count(const nemo_speech_asr_result* result, size_t alt) {
    const auto* a = alt_at(result, alt);
    return a ? a->words.size() : 0;
}
const char*
nemo_speech_asr_result_word_text(const nemo_speech_asr_result* result, size_t alt, size_t i) {
    const auto* a = alt_at(result, alt);
    return (a && i < a->words.size()) ? a->words[i].word.c_str() : "";
}
int32_t
nemo_speech_asr_result_word_speaker_tag(
    const nemo_speech_asr_result* result, size_t alt, size_t i) {
    const auto* a = alt_at(result, alt);
    return (a && i < a->words.size()) ? a->words[i].speaker_tag : 0;
}
int32_t
nemo_speech_asr_result_word_start_time(const nemo_speech_asr_result* result, size_t alt, size_t i) {
    const auto* a = alt_at(result, alt);
    return (a && i < a->words.size()) ? a->words[i].start_time : 0;
}
int32_t
nemo_speech_asr_result_word_end_time(const nemo_speech_asr_result* result, size_t alt, size_t i) {
    const auto* a = alt_at(result, alt);
    return (a && i < a->words.size()) ? a->words[i].end_time : 0;
}
float
nemo_speech_asr_result_word_confidence(const nemo_speech_asr_result* result, size_t alt, size_t i) {
    const auto* a = alt_at(result, alt);
    return (a && i < a->words.size()) ? a->words[i].confidence : 0.0f;
}
size_t
nemo_speech_asr_result_language_count(const nemo_speech_asr_result* result, size_t alt) {
    const auto* a = alt_at(result, alt);
    return a ? a->language_codes.size() : 0;
}
const char*
nemo_speech_asr_result_language_code(const nemo_speech_asr_result* result, size_t alt, size_t i) {
    const auto* a = alt_at(result, alt);
    return (a && i < a->language_codes.size()) ? a->language_codes[i].c_str() : "";
}
void
nemo_speech_asr_result_destroy(nemo_speech_asr_result* result) {
    delete result;
}

// ---- Introspection ----

nemo_speech_asr_status
nemo_speech_asr_get_info(
    const nemo_speech_asr_recognizer* recognizer, nemo_speech_asr_recognizer_info* info) {
    if (!recognizer || !info || info->size == 0)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    return guard([&] {
        const auto& r = *recognizer->impl;
        nemo_speech_asr_recognizer_info v{};
        v.size = sizeof(v);
        v.sample_rate = r.sample_rate();
        v.supports_streaming = r.supports_streaming();
        v.supports_word_timestamps = r.supports_word_timestamps();
        v.supports_speaker_diarization = r.supports_speaker_diarization();
        v.supports_translation = r.supports_translation();
        v.supports_instructions = r.supports_instructions();
        const size_t caller_size = info->size;
        std::memcpy(info, &v, std::min(caller_size, sizeof(v)));
        info->size = caller_size;
        return NEMO_SPEECH_ASR_OK;
    });
}

const char*
nemo_speech_asr_model_name(const nemo_speech_asr_recognizer* recognizer) {
    return recognizer ? recognizer->impl->model_name().c_str() : "";
}
size_t
nemo_speech_asr_language_count(const nemo_speech_asr_recognizer* recognizer) {
    return recognizer ? recognizer->languages.size() : 0;
}
const char*
nemo_speech_asr_language(const nemo_speech_asr_recognizer* recognizer, size_t i) {
    return (recognizer && i < recognizer->languages.size()) ? recognizer->languages[i].c_str() : "";
}
size_t
nemo_speech_asr_translation_language_count(const nemo_speech_asr_recognizer* recognizer) {
    return recognizer ? recognizer->translation_languages.size() : 0;
}
const char*
nemo_speech_asr_translation_language(const nemo_speech_asr_recognizer* recognizer, size_t i) {
    return (recognizer && i < recognizer->translation_languages.size())
               ? recognizer->translation_languages[i].c_str()
               : "";
}

nemo_speech_asr_status
nemo_speech_asr_warmup(nemo_speech_asr_recognizer* recognizer) {
    if (!recognizer)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    return guard([&] {
        recognizer->impl->warmup();
        return NEMO_SPEECH_ASR_OK;
    });
}

const char*
nemo_speech_asr_config_help(void) {
    static const std::string help = [] {
        asr_core::RecognizerConfig cfg;
        nemo_speech::common::ParameterParser parser;
        register_config(parser, cfg);
        return parser.Help();
    }();
    return help.c_str();
}

// ---- Cancellation ----

nemo_speech_asr_status
nemo_speech_asr_cancel_token_create(nemo_speech_asr_cancel_token** out) {
    if (!out)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    *out = nullptr;
    return guard([&] {
        *out = new nemo_speech_asr_cancel_token();
        return NEMO_SPEECH_ASR_OK;
    });
}
void
nemo_speech_asr_cancel_token_cancel(nemo_speech_asr_cancel_token* token) {
    if (token)
        token->flag->store(true, std::memory_order_relaxed);
}
bool
nemo_speech_asr_cancel_token_is_cancelled(const nemo_speech_asr_cancel_token* token) {
    return token && token->flag->load(std::memory_order_relaxed);
}
void
nemo_speech_asr_cancel_token_destroy(nemo_speech_asr_cancel_token* token) {
    delete token;
}

// ---- More result accessors ----

float
nemo_speech_asr_result_stability(const nemo_speech_asr_result* result) {
    return result ? result->value.stability : 0.0f;
}
const char*
nemo_speech_asr_result_late_punctuation(const nemo_speech_asr_result* result) {
    return result ? result->value.late_punctuation.c_str() : "";
}

nemo_speech_asr_status
nemo_speech_asr_result_words(
    const nemo_speech_asr_result* result, size_t alt, nemo_speech_asr_word* out, size_t capacity,
    size_t word_size, size_t* count) {
    return guard([&] {
        if (!result || !count)
            throw std::invalid_argument("result and count must not be NULL");
        const auto* a = alt_at(result, alt);
        const size_t n = a ? a->words.size() : 0;
        *count = n;
        if (!out)
            return NEMO_SPEECH_ASR_OK;  // size query
        if (word_size == 0)
            throw std::invalid_argument("word_size must be sizeof(nemo_speech_asr_word)");
        if (capacity < n)
            throw std::invalid_argument("capacity too small (need " + std::to_string(n) + ")");
        auto* base = reinterpret_cast<unsigned char*>(out);
        for (size_t i = 0; i < n; ++i) {
            const auto& w = a->words[i];
            nemo_speech_asr_word v{};
            v.text = w.word.c_str();
            v.display = w.display.empty() ? w.word.c_str() : w.display.c_str();
            v.language_code = w.language_code.c_str();
            v.start_time = w.start_time;
            v.end_time = w.end_time;
            v.confidence = w.confidence;
            v.speaker_tag = w.speaker_tag;
            v.joins_previous = w.joins_previous;
            std::memcpy(base + i * word_size, &v, std::min(word_size, sizeof(v)));
        }
        return NEMO_SPEECH_ASR_OK;
    });
}

const char*
nemo_speech_asr_result_details_json(const nemo_speech_asr_result* result) {
    return result ? result->details_json.c_str() : "";
}

// ---- Live diarization ----

nemo_speech_asr_status
nemo_speech_asr_stream_stable_speaker_time(const nemo_speech_asr_stream* stream, double* seconds) {
    if (!stream || !seconds)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    return guard([&] {
        *seconds = stream->impl->stable_speaker_time();
        return NEMO_SPEECH_ASR_OK;
    });
}

nemo_speech_asr_status
nemo_speech_asr_stream_refresh_speakers(
    const nemo_speech_asr_stream* stream, nemo_speech_asr_result* result) {
    if (!stream || !result)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    return guard([&] {
        stream->impl->refresh_speaker_tags(result->value);
        return NEMO_SPEECH_ASR_OK;
    });
}

// ---- Rendering ----

nemo_speech_asr_status
nemo_speech_asr_render(
    const nemo_speech_asr_word* words, size_t word_count, size_t word_size,
    nemo_speech_asr_render_format format, const char* fallback_text, int32_t audio_ms, char* out,
    size_t capacity, size_t* length) {
    return guard([&] {
        namespace subtitle = nemo_speech::subtitle;
        if (!length)
            throw std::invalid_argument("length must not be NULL");
        if (word_count > 0 && (!words || word_size == 0))
            throw std::invalid_argument("words must not be NULL and word_size nonzero");
        std::vector<subtitle::Word> converted;
        converted.reserve(word_count);
        const auto* base = reinterpret_cast<const unsigned char*>(words);
        for (size_t i = 0; i < word_count; ++i) {
            nemo_speech_asr_word w{};
            std::memcpy(&w, base + i * word_size, std::min(word_size, sizeof(w)));
            const std::string text = str_or_empty(w.text);
            const std::string display =
                (w.display && text != w.display) ? std::string(w.display) : std::string();
            converted.push_back(
                {text, w.start_time, w.end_time, w.confidence, w.speaker_tag, display,
                 w.joins_previous});
        }
        std::string rendered;
        switch (format) {
            case NEMO_SPEECH_ASR_RENDER_SPEAKER_TURNS:
                rendered = subtitle::render_speaker_turns(subtitle::make_speaker_turns(converted));
                break;
            case NEMO_SPEECH_ASR_RENDER_SRT:
            case NEMO_SPEECH_ASR_RENDER_VTT:
                rendered = subtitle::render_cues(
                    subtitle::make_cues(converted, str_or_empty(fallback_text), audio_ms),
                    format == NEMO_SPEECH_ASR_RENDER_VTT);
                break;
            default:
                throw std::invalid_argument("unknown render format");
        }
        *length = rendered.size();
        if (out && capacity > rendered.size())
            std::memcpy(out, rendered.c_str(), rendered.size() + 1);
        return NEMO_SPEECH_ASR_OK;
    });
}

// ---- Audio decoding ----

extern "C++" {
namespace {
nemo_speech::audio::IngestOptions
ingest_options(const nemo_speech_audio_decode_options* o) {
    auto options = nemo_speech::audio::IngestOptions::local_file();
    if (HAS_FIELD(o, nemo_speech_audio_decode_options, max_duration_seconds) &&
        o->max_duration_seconds > 0)
        options.max_duration_seconds = o->max_duration_seconds;
    return options;
}

template <class Decode>
nemo_speech_asr_status
decode_into(nemo_speech_audio** out, Decode&& decode) {
    if (!out)
        return NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT;
    *out = nullptr;
    return guard([&] {
        auto h = std::make_unique<nemo_speech_audio>();
        h->value = decode();
        *out = h.release();
        return NEMO_SPEECH_ASR_OK;
    });
}
}  // namespace
}  // extern "C++"

nemo_speech_asr_status
nemo_speech_audio_decode_file(
    const char* path, const nemo_speech_audio_decode_options* options, nemo_speech_audio** out) {
    return decode_into(out, [&] {
        if (!path || !*path)
            throw std::invalid_argument("path must not be empty");
        return nemo_speech::audio::decode_file(path, ingest_options(options));
    });
}

nemo_speech_asr_status
nemo_speech_audio_decode_memory(
    const void* data, size_t size, const nemo_speech_audio_decode_options* options,
    nemo_speech_audio** out) {
    return decode_into(out, [&] {
        if (!data && size > 0)
            throw std::invalid_argument("data must not be NULL");
        return nemo_speech::audio::decode_any(data, size, {}, ingest_options(options));
    });
}

nemo_speech_asr_status
nemo_speech_audio_decode_raw(
    const void* data, size_t size, nemo_speech_audio_raw_encoding encoding, int32_t sample_rate,
    int32_t channels, const nemo_speech_audio_decode_options* options, nemo_speech_audio** out) {
    return decode_into(out, [&] {
        if (!data && size > 0)
            throw std::invalid_argument("data must not be NULL");
        nemo_speech::audio::RawEncoding e;
        switch (encoding) {
            case NEMO_SPEECH_AUDIO_RAW_PCM16:
                e = nemo_speech::audio::RawEncoding::Pcm16;
                break;
            case NEMO_SPEECH_AUDIO_RAW_MULAW:
                e = nemo_speech::audio::RawEncoding::Mulaw;
                break;
            case NEMO_SPEECH_AUDIO_RAW_ALAW:
                e = nemo_speech::audio::RawEncoding::Alaw;
                break;
            default:
                throw std::invalid_argument("unknown raw audio encoding");
        }
        if (sample_rate <= 0 || channels <= 0)
            throw std::invalid_argument("sample_rate and channels must be positive");
        return nemo_speech::audio::decode_raw(
            data, size, e, sample_rate, channels, ingest_options(options));
    });
}

const float*
nemo_speech_audio_samples(const nemo_speech_audio* audio) {
    return audio ? audio->value.samples.data() : nullptr;
}
size_t
nemo_speech_audio_sample_count(const nemo_speech_audio* audio) {
    return audio ? audio->value.samples.size() : 0;
}
int32_t
nemo_speech_audio_sample_rate(const nemo_speech_audio* audio) {
    return audio ? static_cast<int32_t>(nemo_speech::audio::kTargetRate) : 0;
}
void
nemo_speech_audio_destroy(nemo_speech_audio* audio) {
    delete audio;
}

const char*
nemo_speech_asr_last_error(void) {
    return g_last_error.c_str();
}

// Standalone diarization shares ASR status and error handling.

nemo_speech_asr_status
nemo_speech_diar_create(const nemo_speech_diar_model_config* cfg, nemo_speech_diar_model** out) {
    return guard([&] {
        if (!out)
            throw std::invalid_argument("out must not be NULL");
        *out = nullptr;
        if (!cfg || !HAS_FIELD(cfg, nemo_speech_diar_model_config, model_path) ||
            !cfg->model_path || !*cfg->model_path)
            throw std::invalid_argument("nemo_speech_diar_model_config.model_path is required");

        asr_core::DiarGeometry geo;
        if (HAS_FIELD(cfg, nemo_speech_diar_model_config, preset) && cfg->preset && *cfg->preset)
            geo = asr_core::DiarGeometry::preset(cfg->preset);
        if (HAS_FIELD(cfg, nemo_speech_diar_model_config, chunk_frames) && cfg->chunk_frames > 0)
            geo.chunk_len = cfg->chunk_frames;
        if (HAS_FIELD(cfg, nemo_speech_diar_model_config, right_context_frames) &&
            cfg->right_context_frames > 0)
            geo.chunk_right_context = cfg->right_context_frames;
        if (HAS_FIELD(cfg, nemo_speech_diar_model_config, left_context_frames) &&
            cfg->left_context_frames >= 0)
            geo.chunk_left_context = cfg->left_context_frames;
        if (HAS_FIELD(cfg, nemo_speech_diar_model_config, fifo_frames) && cfg->fifo_frames > 0)
            geo.fifo_len = cfg->fifo_frames;
        if (HAS_FIELD(cfg, nemo_speech_diar_model_config, spkcache_frames) &&
            cfg->spkcache_frames > 0)
            geo.spkcache_len = cfg->spkcache_frames;
        if (HAS_FIELD(cfg, nemo_speech_diar_model_config, update_period_frames) &&
            cfg->update_period_frames > 0)
            geo.spkcache_update_period = cfg->update_period_frames;

        const int gpu = HAS_FIELD(cfg, nemo_speech_diar_model_config, gpu) ? cfg->gpu : 0;
        const asr_core::BatchingConfig batching =
            HAS_FIELD(cfg, nemo_speech_diar_model_config, batching) ? to_batching(cfg->batching)
                                                                    : asr_core::BatchingConfig{};
        auto handle = std::make_unique<nemo_speech_diar_model>();
        handle->impl = asr_core::Diarizer::load(gpu, cfg->model_path, geo, batching);
        *out = handle.release();
        return NEMO_SPEECH_ASR_OK;
    });
}

void
nemo_speech_diar_destroy(nemo_speech_diar_model* model) {
    delete model;
}

int32_t
nemo_speech_diar_num_speakers(const nemo_speech_diar_model* model) {
    return model ? model->impl->num_speakers() : 0;
}

double
nemo_speech_diar_seconds_per_frame(const nemo_speech_diar_model* model) {
    if (!model)
        return 0.0;
    return model->impl->seconds_per_frame();
}

nemo_speech_asr_status
nemo_speech_diar_stream_open(nemo_speech_diar_model* model, nemo_speech_diar_stream** out) {
    return guard([&] {
        if (!model || !out)
            throw std::invalid_argument("model and out must not be NULL");
        *out = nullptr;  // never leave a stale pointer on failure
        auto s = std::make_unique<nemo_speech_diar_stream>();
        s->impl = model->impl->streaming_diarize();
        *out = s.release();
        return NEMO_SPEECH_ASR_OK;
    });
}

nemo_speech_asr_status
nemo_speech_diar_stream_push_f32(
    nemo_speech_diar_stream* stream, const float* samples, size_t n_samples, int32_t sample_rate) {
    return guard([&] {
        if (!stream || !stream->impl)
            throw std::invalid_argument("not a live diarization stream");
        if (!samples && n_samples > 0)
            throw std::invalid_argument("samples must not be NULL");
        stream->impl->push(samples, n_samples, sample_rate);
        return NEMO_SPEECH_ASR_OK;
    });
}

nemo_speech_asr_status
nemo_speech_diar_stream_finish(nemo_speech_diar_stream* stream) {
    return guard([&] {
        if (!stream || !stream->impl)
            throw std::invalid_argument("not a live diarization stream");
        stream->impl->finish();
        return NEMO_SPEECH_ASR_OK;
    });
}

void
nemo_speech_diar_stream_close(nemo_speech_diar_stream* stream) {
    delete stream;
}

nemo_speech_asr_status
nemo_speech_diar_offline_f32(
    nemo_speech_diar_model* model, const float* samples, size_t n_samples, int32_t sample_rate,
    nemo_speech_diar_stream** out) {
    return guard([&] {
        if (!model || !out)
            throw std::invalid_argument("model and out must not be NULL");
        *out = nullptr;  // never leave a stale pointer on failure
        if (!samples && n_samples > 0)
            throw std::invalid_argument("samples must not be NULL");
        auto s = std::make_unique<nemo_speech_diar_stream>();
        s->offline = model->impl->diarize(
            samples, n_samples, sample_rate, asr_core::DiarizationMode::Offline);
        *out = s.release();
        return NEMO_SPEECH_ASR_OK;
    });
}

namespace {
// Unify the two job flavors for the result accessors. `probs` covers frames
// [base, n_frames): long-lived streams compact old raw probabilities into
// frozen segments, so base can be > 0 there (offline jobs always have base 0).
struct DiarResultView {
    const float* probs;
    int64_t base;
    int64_t n_frames;
    int n_spk;
    double sec_per_frame;
};
DiarResultView
diar_view(const nemo_speech_diar_stream* s) {
    if (s->impl)
        return {
            s->impl->frame_probabilities().data(), s->impl->frame_probs_start(),
            s->impl->frame_count(), s->impl->num_speakers(), s->impl->seconds_per_frame()};
    const auto& offline = *s->offline;
    return {
        offline.frame_probabilities.data(), offline.frame_probs_start, offline.frame_count,
        offline.num_speakers, offline.seconds_per_frame};
}
}  // namespace

int64_t
nemo_speech_diar_frame_count(const nemo_speech_diar_stream* stream) {
    return stream ? diar_view(stream).n_frames : 0;
}

int64_t
nemo_speech_diar_frame_probs_start(const nemo_speech_diar_stream* stream) {
    return stream ? diar_view(stream).base : 0;
}

nemo_speech_asr_status
nemo_speech_diar_frame_probs(
    const nemo_speech_diar_stream* stream, float* out, size_t capacity_floats) {
    return guard([&] {
        if (!stream || !out)
            throw std::invalid_argument("stream and out must not be NULL");
        const auto v = diar_view(stream);
        const size_t need = static_cast<size_t>(v.n_frames - v.base) * v.n_spk;
        if (capacity_floats < need)
            throw std::invalid_argument(
                "capacity_floats too small (need " + std::to_string(need) + ")");
        std::memcpy(out, v.probs, need * sizeof(float));
        return NEMO_SPEECH_ASR_OK;
    });
}

nemo_speech_asr_status
nemo_speech_diar_segments(
    const nemo_speech_diar_stream* stream, const nemo_speech_diar_segmentation_config* cfg,
    nemo_speech_diar_segment* out, size_t capacity, size_t* count) {
    return guard([&] {
        if (!stream || !count)
            throw std::invalid_argument("stream and count must not be NULL");
        asr_core::DiarSegmentationCfg sc;  // library defaults
        if (cfg) {
            if (HAS_FIELD(cfg, nemo_speech_diar_segmentation_config, onset) && cfg->onset > 0)
                sc.onset = cfg->onset;
            if (HAS_FIELD(cfg, nemo_speech_diar_segmentation_config, offset) && cfg->offset > 0)
                sc.offset = cfg->offset;
            if (HAS_FIELD(cfg, nemo_speech_diar_segmentation_config, pad_onset_sec) &&
                cfg->pad_onset_sec > 0)
                sc.pad_onset = cfg->pad_onset_sec;
            if (HAS_FIELD(cfg, nemo_speech_diar_segmentation_config, pad_offset_sec) &&
                cfg->pad_offset_sec > 0)
                sc.pad_offset = cfg->pad_offset_sec;
            if (HAS_FIELD(cfg, nemo_speech_diar_segmentation_config, min_gap_sec) &&
                cfg->min_gap_sec > 0)
                sc.min_duration_off = cfg->min_gap_sec;
            if (HAS_FIELD(cfg, nemo_speech_diar_segmentation_config, min_duration_sec) &&
                cfg->min_duration_sec > 0)
                sc.min_duration_on = cfg->min_duration_sec;
        }
        // Live streams go through the core stream so compacted prefixes
        // (frozen segments) are included; offline jobs segment the full probs.
        const auto v = diar_view(stream);
        const auto segs = stream->impl ? stream->impl->segments(sc)
                                       : asr_core::diar_segments_from_probs(
                                             v.probs, v.n_frames, v.n_spk, v.sec_per_frame, sc);
        *count = segs.size();
        if (!out)
            return NEMO_SPEECH_ASR_OK;  // size query
        if (capacity < segs.size())
            throw std::invalid_argument(
                "capacity too small (need " + std::to_string(segs.size()) + ")");
        for (size_t i = 0; i < segs.size(); i++) {
            out[i].start_time = segs[i].t0;
            out[i].end_time = segs[i].t1;
            out[i].speaker = segs[i].speaker + 1;  // 1-based, like WordInfo.speaker_tag
        }
        return NEMO_SPEECH_ASR_OK;
    });
}
#ifndef NEMO_SPEECH_VERSION_STR
#define NEMO_SPEECH_VERSION_STR "0.0.0"  // overridden by the build from ./VERSION
#endif
const char*
nemo_speech_asr_version(void) {
    return "nemo-speech-asr " NEMO_SPEECH_VERSION_STR;
}

}  // extern "C"
