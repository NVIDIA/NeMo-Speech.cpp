// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "synthesizer.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "audio_resampler.h"
#include "phonon/runtime.h"
#include "phonon/text.h"
#include "tts/preproc/text_normalizer.h"

namespace nemo_speech::tts {
namespace {

std::string
lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

template <typename T>
std::string
join(const std::vector<T>& values, const char* separator) {
    std::ostringstream out;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0)
            out << separator;
        out << values[i];
    }
    return out.str();
}

void
add_preparation_timing(MagpieSynthesisStats& stats, const PreparedSynthesis& request) {
    stats.tokenizer_ms = request.tokenizer_ms;
    const double preparation_ms = request.normalizer_ms + request.tokenizer_ms;
    stats.elapsed_s += preparation_ms / 1000.0;
    stats.rtf = stats.audio_s > 0.0 ? stats.elapsed_s / stats.audio_s : 0.0;
    stats.rtfx = stats.elapsed_s > 0.0 ? stats.audio_s / stats.elapsed_s : 0.0;
    stats.e2e_ttfa_ms += preparation_ms;
    stats.ttfa_ms = stats.e2e_ttfa_ms;
    stats.e2e_rtfx = stats.rtfx;
}

// "en-US" -> "en": Phonon normalizes per language, not per locale.
std::string
phonon_language(const std::string& code) {
    std::string lang = lower_ascii(code);
    const size_t cut = lang.find_first_of("-_");
    if (cut != std::string::npos)
        lang.resize(cut);
    return lang.empty() ? "en" : lang;
}

phonon::PhononRuntimeConfig
phonon_config(const MagpieRuntimeConfig& runtime) {
    phonon::PhononRuntimeConfig config;
    config.model_path = runtime.magpie_model;
    config.use_gpu = !runtime.magpie_cpu;
    config.flow_threads = runtime.threads;
    config.codec_threads = runtime.codec_threads;
    config.max_streams = runtime.max_streams;
    config.max_queue = runtime.max_queue;
    config.verbose = runtime.verbose;
    return config;
}

std::string
to_pcm16(const float* pcm, size_t n) {
    std::string out(n * 2, '\0');
    for (size_t i = 0; i < n; ++i) {
        const int16_t v = static_cast<int16_t>(std::clamp(pcm[i], -1.0f, 1.0f) * 32767.0f);
        std::memcpy(&out[i * 2], &v, 2);
    }
    return out;
}

}  // namespace

bool
is_phonon_model(const std::string& path) {
    return !path.empty() && phonon::is_phonon_gguf(path);
}

struct Synthesizer::Impl {
    explicit Impl(SynthesizerConfig config)
        : default_language_code(
              config.default_language_code.empty() ? "en-US"
                                                   : std::move(config.default_language_code)),
          default_voice_name(std::move(config.default_voice_name)),
          default_speaker(config.runtime.speaker),
          text_normalizer(std::move(config.text_normalizer_model_dir)) {
        if (is_phonon_model(config.runtime.magpie_model)) {
            phonon = std::make_unique<phonon::PhononRuntime>(phonon_config(config.runtime));
            // tts.speaker defaults to 0; any other value is an explicit choice to keep.
            if (config.runtime.speaker == 0)
                default_speaker = std::max(0, phonon->find_voice(phonon->default_voice()));
            if (config.runtime.phonon_normalizer == "nemo") {
                if (!text_normalizer.enabled()) {
                    throw std::invalid_argument(
                        "tts.phonon-normalizer=nemo needs a TN grammar (tts.tn-model-dir) in a "
                        "build with NEMO_SPEECH_WITH_NORM=ON");
                }
                phonon_nemo_tn = true;
            } else if (config.runtime.phonon_normalizer != "phonon") {
                throw std::invalid_argument(
                    "tts.phonon-normalizer must be 'phonon' or 'nemo', not '" +
                    config.runtime.phonon_normalizer + "'");
            } else if (text_normalizer.enabled()) {
                std::fprintf(
                    stderr,
                    "[tts] Phonon uses its own text normalizer; the TN grammar is not used "
                    "(set tts.phonon-normalizer=nemo to use it)\n");
            }
            default_seed = config.runtime.seed;
            override_temperature = config.runtime.override_temperature;
            default_temperature = config.runtime.temperature;
            return;
        }
        runtime = std::make_unique<MagpieTtsRuntime>(std::move(config.runtime));
        if (!config.tokenizer_model_dir.empty()) {
            tokenizer = std::make_unique<MagpieNativeTokenizer>(
                std::move(config.tokenizer_model_dir), config.tokenizer);
            if (tokenizer->profile_id() != runtime->tokenizer_profile() ||
                tokenizer->text_vocab_size() != runtime->text_vocab_size()) {
                throw std::invalid_argument(
                    "Magpie model/tokenizer mismatch: GGUF requires tokenizer profile '" +
                    runtime->tokenizer_profile() + "' with text vocabulary " +
                    std::to_string(runtime->text_vocab_size()) + ", but tokenizer directory is '" +
                    tokenizer->profile_id() + "' with text vocabulary " +
                    std::to_string(tokenizer->text_vocab_size()));
            }
        }
    }

    std::string default_language_code;
    std::string default_voice_name;
    int default_speaker = 0;
    // Phonon sampling defaults from the runtime config (tts.seed, tts.temperature); request
    // options override them. A negative seed keeps Phonon's fixed default seed.
    int default_seed = -1;
    bool override_temperature = false;
    float default_temperature = 0.0f;
    std::unique_ptr<MagpieTtsRuntime> runtime;
    std::unique_ptr<phonon::PhononRuntime> phonon;
    bool phonon_nemo_tn = false;  // tts.phonon-normalizer=nemo
    std::unique_ptr<MagpieNativeTokenizer> tokenizer;
    preproc::TextNormalizer text_normalizer;
};

Synthesizer::Synthesizer(SynthesizerConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {
    if (!impl_->default_voice_name.empty())
        impl_->default_speaker = resolve_speaker(impl_->default_voice_name);
    if (impl_->default_speaker < 0 || impl_->default_speaker >= speaker_count()) {
        throw std::invalid_argument(
            "default speaker " + std::to_string(impl_->default_speaker) + " must be in [0, " +
            std::to_string(speaker_count() - 1) + "]");
    }
}

Synthesizer::~Synthesizer() = default;

int
Synthesizer::resolve_speaker(const std::string& voice_name) const {
    if (voice_name.empty())
        return impl_->default_speaker;

    size_t consumed = 0;
    try {
        const int value = std::stoi(voice_name, &consumed);
        if (consumed == voice_name.size()) {
            if (value >= 0 && value < speaker_count())
                return value;
            throw std::invalid_argument("voice speaker index is outside the model speaker range");
        }
    }
    catch (const std::invalid_argument&) {
        if (consumed == voice_name.size())
            throw;
    }
    catch (const std::out_of_range&) {
        throw std::invalid_argument("voice speaker index is outside the model speaker range");
    }

    if (impl_->phonon) {
        // Riva advertises voices as "<model>.<voice>".
        std::string wanted = voice_name;
        const std::string model_prefix = lower_ascii(model_name()) + ".";
        if (lower_ascii(wanted).rfind(model_prefix, 0) == 0)
            wanted.erase(0, model_prefix.size());
        const int voice = impl_->phonon->find_voice(wanted);
        if (voice >= 0)
            return voice;
        throw std::invalid_argument(
            "unknown voice_name '" + voice_name +
            "'; known voices: " + join(speaker_names(), ", "));
    }
    std::string wanted = lower_ascii(voice_name);
    const std::string model_prefix = lower_ascii(impl_->runtime->model_name()) + ".";
    if (wanted.rfind(model_prefix, 0) == 0)
        wanted.erase(0, model_prefix.size());
    const auto& names = impl_->runtime->speaker_names();
    for (size_t i = 0; i < names.size(); ++i) {
        if (lower_ascii(names[i]) == wanted)
            return static_cast<int>(i);
    }
    throw std::invalid_argument("unknown voice_name '" + voice_name + "'");
}

PreparedSynthesis
Synthesizer::prepare(const SynthesisRequest& request) const {
    if (request.text.empty())
        throw std::invalid_argument("text is required");
    if (!impl_->tokenizer && !impl_->phonon) {
        throw std::invalid_argument("text synthesis requires a tokenizer model directory");
    }
    const int output_rate =
        request.output_sample_rate == 0 ? sample_rate() : request.output_sample_rate;
    if (output_rate < 8000 || output_rate > sample_rate()) {
        throw std::invalid_argument(
            "output sample rate must be between 8000 and the model rate (" +
            std::to_string(sample_rate()) + ") Hz, or be 0 (auto)");
    }

    PreparedSynthesis prepared;
    prepared.metadata.original_text = request.text;
    prepared.metadata.language_code =
        request.language_code.empty() ? impl_->default_language_code : request.language_code;
    prepared.metadata.sample_rate = output_rate;
    prepared.options = request.options;
    if (prepared.options.speaker < 0) {
        prepared.options.speaker = resolve_speaker(
            request.voice_name.empty() ? impl_->default_voice_name : request.voice_name);
    }
    if (prepared.options.speaker < 0 || prepared.options.speaker >= speaker_count())
        throw std::invalid_argument("speaker is outside the model speaker range");
    prepared.metadata.speaker = prepared.options.speaker;

    if (impl_->phonon) {
        const auto start = std::chrono::steady_clock::now();
        const std::string lang = phonon_language(prepared.metadata.language_code);
        // With tts.phonon-normalizer=nemo, NeMo (Sparrowhawk) TN verbalizes the text first;
        // Phonon's own normalizer still runs inside plan() and only tidies the spoken form.
        std::string text = request.text;
        if (impl_->phonon_nemo_tn) {
            const auto normalizer_start = std::chrono::steady_clock::now();
            text = impl_->text_normalizer.normalize(text, prepared.metadata.language_code);
            prepared.normalizer_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - normalizer_start)
                                         .count();
        }
        const auto chunks = impl_->phonon->plan(text, lang);
        std::vector<std::string> texts;
        for (const auto& chunk : chunks) {
            prepared.token_chunks.push_back(chunk.tokens);
            prepared.text_chunks.push_back(chunk.text);
            prepared.tokens.insert(prepared.tokens.end(), chunk.tokens.begin(), chunk.tokens.end());
        }
        prepared.tokenizer_ms = std::max(
            0.0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                         .count() -
                     prepared.normalizer_ms);
        prepared.metadata.language_code = lang;
        prepared.metadata.tokenizer_name = "phonon-unigram";
        prepared.metadata.processed_text = join(prepared.text_chunks, " ");
        prepared.metadata.token_count = prepared.tokens.size();
        prepared.metadata.chunk_count = prepared.token_chunks.size();
        return prepared;
    }

    const auto tokenizer_start = std::chrono::steady_clock::now();
    const auto tokenized = impl_->tokenizer->tokenize(
        request.text, prepared.metadata.language_code,
        [&](const std::string& chunk, bool is_final) {
            const auto normalizer_start = std::chrono::steady_clock::now();
            std::string normalized =
                impl_->text_normalizer.normalize(chunk, prepared.metadata.language_code);
            prepared.normalizer_ms += std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - normalizer_start)
                                          .count();
            if (is_final) {
                normalized =
                    ensure_terminal_punctuation(normalized, prepared.metadata.language_code);
            }
            return normalized;
        });
    const double total_preparation_ms = std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - tokenizer_start)
                                            .count();
    prepared.tokenizer_ms = std::max(0.0, total_preparation_ms - prepared.normalizer_ms);
    prepared.metadata.language_code = tokenized.language;
    prepared.metadata.tokenizer_name = tokenized.tokenizer_name;
    prepared.tokens = tokenized.tokens;
    prepared.token_chunks.reserve(tokenized.chunks.size());
    std::vector<std::string> processed_chunks;
    processed_chunks.reserve(tokenized.chunks.size());
    for (const auto& chunk : tokenized.chunks) {
        prepared.token_chunks.push_back(chunk.tokens);
        processed_chunks.push_back(chunk.text);
    }
    prepared.metadata.processed_text = join(processed_chunks, " ");
    if (processed_chunks.empty() && !prepared.tokens.empty())
        prepared.metadata.processed_text = join(prepared.tokens, " ");
    if (prepared.token_chunks.empty() && !prepared.tokens.empty())
        prepared.token_chunks.push_back(prepared.tokens);
    if (prepared.token_chunks.empty())
        throw std::invalid_argument("tokenizer produced no text tokens");
    prepared.metadata.token_count = prepared.tokens.size();
    prepared.metadata.chunk_count = prepared.token_chunks.size();
    return prepared;
}

MagpieSynthesisStats
Synthesizer::synthesize_phonon(
    const PreparedSynthesis& request, const std::function<bool(const std::string&)>& process) {
    std::vector<phonon::ChunkPlan> chunks;
    for (size_t i = 0; i < request.token_chunks.size(); ++i) {
        phonon::ChunkPlan chunk;
        chunk.text = i < request.text_chunks.size() ? request.text_chunks[i] : std::string();
        chunk.tokens = request.token_chunks[i];
        chunk.frames_after_eos = phonon::prepare_text_prompt(chunk.text).second;
        chunk.frame_budget = phonon::frame_budget(chunk.tokens.size(), impl_->phonon->frame_rate());
        chunks.push_back(std::move(chunk));
    }
    phonon::PhononSynthesisOptions options;
    options.voice = speaker_names().at(request.options.speaker);
    options.language = request.metadata.language_code;
    const int seed = request.options.seed >= 0 ? request.options.seed : impl_->default_seed;
    if (seed >= 0)
        options.seed = static_cast<uint64_t>(seed);
    if (request.options.override_temperature)
        options.temperature = request.options.temperature;
    else if (impl_->override_temperature)
        options.temperature = impl_->default_temperature;
    const auto st = impl_->phonon->synthesize_chunks(
        chunks, options, [&](const float* pcm, size_t n) { return process(to_pcm16(pcm, n)); });
    MagpieSynthesisStats stats;
    stats.sample_rate = sample_rate();
    stats.generated_frames = st.frames;
    stats.chunks = st.chunks;
    stats.e2e_chunks = st.chunks;
    stats.samples_written = st.samples;
    stats.audio_s = st.audio_seconds;
    stats.elapsed_s = st.total_ms / 1000.0;
    stats.ttfa_ms = st.ttfa_ms;
    stats.e2e_ttfa_ms = st.ttfa_ms;
    stats.decoder_audio_s = st.audio_seconds;
    stats.decoder_elapsed_s = st.flow_ms / 1000.0;
    stats.decoder_rtfx = st.flow_ms > 0.0 ? st.audio_seconds / (st.flow_ms / 1000.0) : 0.0;
    stats.codec_audio_s = st.audio_seconds;
    stats.codec_elapsed_s = st.codec_ms / 1000.0;
    stats.codec_rtfx = st.codec_ms > 0.0 ? st.audio_seconds / (st.codec_ms / 1000.0) : 0.0;
    return stats;
}

SynthesisResult
Synthesizer::synthesize(const PreparedSynthesis& request, const PcmCallback& callback) {
    SynthesisResult result;
    result.metadata = request.metadata;
    const int output_rate = request.metadata.sample_rate;
    const bool resample = output_rate != sample_rate();
    std::unique_ptr<audio::Pcm16Resampler> resampler;
    if (resample)
        resampler = std::make_unique<audio::Pcm16Resampler>(sample_rate(), output_rate);

    auto emit = [&](const std::string& pcm) {
        result.output_samples += pcm.size() / 2;
        if (pcm.empty() || !callback)
            return true;
        if (!callback(result.metadata, pcm)) {
            result.cancelled = true;
            return false;
        }
        return true;
    };
    auto process = [&](const std::string& pcm) {
        if (!resampler)
            return emit(pcm);
        std::vector<uint8_t> converted;
        resampler->process(reinterpret_cast<const uint8_t*>(pcm.data()), pcm.size(), &converted);
        if (converted.empty())
            return true;
        return emit(std::string(reinterpret_cast<const char*>(converted.data()), converted.size()));
    };

    if (impl_->phonon) {
        result.stats = synthesize_phonon(request, process);
    } else {
        result.stats = impl_->runtime->synthesize(request.token_chunks, request.options, process);
    }
    if (!result.cancelled && resampler) {
        std::vector<uint8_t> tail;
        resampler->finish(&tail);
        if (!tail.empty()) {
            emit(std::string(reinterpret_cast<const char*>(tail.data()), tail.size()));
        }
    }
    add_preparation_timing(result.stats, request);
    result.stats.sample_rate = output_rate;
    result.stats.samples_written = result.output_samples;
    result.stats.audio_s =
        output_rate > 0 ? static_cast<double>(result.output_samples) / output_rate : 0.0;
    result.stats.rtf =
        result.stats.audio_s > 0.0 ? result.stats.elapsed_s / result.stats.audio_s : 0.0;
    result.stats.rtfx =
        result.stats.elapsed_s > 0.0 ? result.stats.audio_s / result.stats.elapsed_s : 0.0;
    result.stats.e2e_rtfx = result.stats.rtfx;
    return result;
}

SynthesisResult
Synthesizer::synthesize(const SynthesisRequest& request, const PcmCallback& callback) {
    return synthesize(prepare(request), callback);
}

SynthesisResult
Synthesizer::synthesize_tokens(
    const std::vector<int32_t>& tokens, const MagpieSynthesisOptions& options,
    int output_sample_rate, const PcmCallback& callback, const std::string& voice_name) {
    if (tokens.empty())
        throw std::invalid_argument("text token list is empty");
    if (impl_->phonon)
        throw std::invalid_argument("Phonon models synthesize text, not pre-tokenized input");
    const int output_rate = output_sample_rate == 0 ? sample_rate() : output_sample_rate;
    if (output_rate < 8000 || output_rate > sample_rate()) {
        throw std::invalid_argument(
            "output sample rate must be between 8000 and the model rate (" +
            std::to_string(sample_rate()) + ") Hz, or be 0 (auto)");
    }
    PreparedSynthesis prepared;
    prepared.tokens = tokens;
    prepared.token_chunks.push_back(tokens);
    prepared.options = options;
    // Same rule as prepare(): an empty name resolves to the default speaker.
    if (prepared.options.speaker < 0)
        prepared.options.speaker = resolve_speaker(voice_name);
    if (prepared.options.speaker < 0 || prepared.options.speaker >= speaker_count())
        throw std::invalid_argument("speaker is outside the model speaker range");
    prepared.metadata.processed_text = join(tokens, " ");
    prepared.metadata.tokenizer_name = "pretokenized";
    prepared.metadata.speaker = prepared.options.speaker;
    prepared.metadata.sample_rate = output_rate;
    prepared.metadata.token_count = tokens.size();
    prepared.metadata.chunk_count = 1;
    return synthesize(prepared, callback);
}

SynthesisResult
Synthesizer::warmup(const std::string& text, int steps) {
    if (text.empty())
        return {};
    SynthesisRequest request;
    request.text = text;
    request.language_code = impl_->default_language_code;
    request.options.speaker = impl_->default_speaker;
    request.options.steps = steps;
    return synthesize(request);
}

int
Synthesizer::sample_rate() const {
    return impl_->phonon ? impl_->phonon->sample_rate() : impl_->runtime->sample_rate();
}

int
Synthesizer::speaker_count() const {
    return impl_->phonon ? static_cast<int>(impl_->phonon->voice_names().size())
                         : impl_->runtime->speaker_count();
}

const std::vector<std::string>&
Synthesizer::speaker_names() const {
    return impl_->phonon ? impl_->phonon->voice_names() : impl_->runtime->speaker_names();
}

std::vector<std::string>
Synthesizer::supported_language_codes() const {
    if (impl_->phonon)
        return impl_->phonon->languages();
    return impl_->tokenizer ? impl_->tokenizer->supported_language_codes()
                            : std::vector<std::string>{};
}

const std::string&
Synthesizer::model_name() const {
    return impl_->phonon ? impl_->phonon->model_name() : impl_->runtime->model_name();
}

const std::string&
Synthesizer::default_language_code() const {
    return impl_->default_language_code;
}

int
Synthesizer::default_speaker() const {
    return impl_->default_speaker;
}

bool
Synthesizer::text_normalization_enabled() const {
    return impl_->text_normalizer.enabled();
}

bool
Synthesizer::healthy() const {
    return !impl_->phonon || impl_->phonon->healthy();
}

}  // namespace nemo_speech::tts
