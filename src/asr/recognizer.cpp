// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "recognizer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "aed_model.h"
#include "gguf.h"
#include "model.h"
#include "silero_vad.h"
#ifdef NEMO_SPEECH_WITH_FLASHLIGHT
#include "flashlight_decoder.h"
#endif

namespace nemo_speech::asr {

namespace {

const char*
head_name(HeadKind head) {
    switch (head) {
        case HeadKind::Ctc:
            return "ctc";
        case HeadKind::Rnnt:
            return "rnnt";
        case HeadKind::Tdt:
            return "tdt";
        case HeadKind::Aed:
            return "aed";
    }
    return "unknown";
}

std::unique_ptr<ggml_runtime::BackendManager>
make_backend(const BackendConfig& backend) {
    ggml_runtime::Params p;
    p.use_gpu = (backend.gpu >= 0);
    p.gpu_device_idx = std::max(backend.gpu, 0);
    p.pe_bin_path = const_cast<char*>("");
    p.fe_backend = backend.fe_backend;
    p.gpu_fft = backend.gpu_fft;
    if (backend.threads > 0) {
        p.n_threads = backend.threads;
    } else {
        // More busy-waiting CPU workers than hardware threads slows the graph down.
        const unsigned hw = std::thread::hardware_concurrency();
        p.n_threads = hw > 0 ? std::min(8, static_cast<int>(hw)) : 8;
    }
    return std::make_unique<ggml_runtime::BackendManager>(p);
}

// The model self-punctuates if its vocab carries sentence-terminator tokens
// (a plain-text CTC vocab is lowercase letters + space, no '.'/'?'). Used to
// skip the PnC BERT, which would double the model's own punctuation.
bool
vocab_self_punctuates(const std::vector<std::string>& vocab) {
    static constexpr std::string_view kSentencePiecePrefix = "\xE2\x96\x81";
    static constexpr std::array<std::string_view, 5> kTerminators = {
        ".", "?", "!", "\xE0\xA5\xA4", "\xE0\xA5\xA5"};
    for (const auto& p : vocab) {
        std::string_view token = p;
        if (token.substr(0, kSentencePiecePrefix.size()) == kSentencePiecePrefix)
            token.remove_prefix(kSentencePiecePrefix.size());
        if (std::find(kTerminators.begin(), kTerminators.end(), token) != kTerminators.end())
            return true;
    }
    return false;
}

}  // namespace

bool
exceeds_offline_position_limit(const AsrModel& model, size_t n_samples, int input_sample_rate) {
    if (n_samples == 0)
        return false;
    const int rate = input_sample_rate > 0 ? input_sample_rate : model.sample_rate();
    if (rate <= 0)
        return false;

    const auto& enc = model.encoder_config();
    const long double model_samples = std::ceil(
        static_cast<long double>(n_samples) * model.sample_rate() / static_cast<long double>(rate));
    long double frames =
        std::floor((model_samples + 1.0L) / static_cast<long double>(model.fe().hop_length())) +
        1.0L;
    const int stages = static_cast<int>(std::log2(enc.subsampling_factor));
    for (int i = 0; i < stages; ++i) {
        frames = enc.conv_context == ConvContext::Causal ? std::floor(frames / 2.0L) + 1.0L
                                                         : std::floor((frames + 1.0L) / 2.0L);
    }
    return frames > enc.pos_emb_max_len;
}

namespace {

using ggml_runtime::GgufHeader;

}  // namespace

void
resolve_salm_encoder(RecognizerConfig& cfg) {
    if (cfg.model.path.empty())
        return;
    const GgufHeader decoder(cfg.model.path);
    if (!decoder)
        return;
    const std::string named = decoder.str("nemo_speech.speech_model");  // the encoder file
    if (cfg.salm.encoder_path.empty() && !named.empty()) {
        const auto path = std::filesystem::path(cfg.model.path).parent_path() / named;
        if (!std::filesystem::exists(path))
            throw std::invalid_argument(
                cfg.model.path + " needs its encoder file " + named +
                " in the same directory (or asr.salm.encoder_path, --salm-encoder)");
        cfg.salm.encoder_path = path.string();
    }
    if (cfg.salm.encoder_path.empty())
        return;
    const GgufHeader encoder(cfg.salm.encoder_path);
    if (!encoder)
        return;
    // the CTC timestamp head (word timestamps, speakers) is part of the encoder file
    cfg.salm.ctc_path =
        encoder.lists("nemo_speech.components", "ctc_timestamp") ? cfg.salm.encoder_path : "";
    const std::string want = decoder.str("nemo_speech.checkpoint_id");
    const std::string have = encoder.str("nemo_speech.checkpoint_id");
    if (!want.empty() && !have.empty() && want != have)
        throw std::invalid_argument(
            cfg.salm.encoder_path + " and " + cfg.model.path +
            " come from different checkpoints (nemo_speech.checkpoint_id " + have + " and " + want +
            ")");
}

Recognizer::Recognizer(RecognizerConfig cfg)
    : bm_(make_backend(cfg.backend)), cfg_(std::move(cfg)),
      streaming_ingress_batches_(cfg_.batching), offline_ingress_batches_(cfg_.batching) {
    if (cfg_.streaming.chunk_size <= 0.0f || cfg_.streaming.ctc_left_padding < 0.0f ||
        cfg_.streaming.ctc_right_padding < 0.0f)
        throw std::invalid_argument(
            "invalid streaming geometry: chunk_size must be > 0 and paddings must be >= 0");
    if (!cfg_.salm.encoder_path.empty())
        throw std::invalid_argument("SALM must be loaded through EngineRegistry::load_asr");
    model_ = AsrModel::load(*bm_, cfg_.model.path, cfg_.batching);
    model_name_ = cfg_.model.name.empty() ? model_->model_name() : cfg_.model.name;
    // Self-punctuating models must bypass the separate PnC model.
    postproc_ = std::make_unique<postproc::Postprocessor>(
        cfg_.postproc, bm_.get(), vocab_self_punctuates(model_->vocab()), cfg_.batching);
    const bool need_vad =
        !cfg_.vad.model_path.empty() &&
        (cfg_.vad.masker.mask_enable || (cfg_.endpointing.enable && cfg_.endpointing.vad_based));
    if (need_vad) {
        vad_model_ = std::make_shared<SileroVadModel>(*bm_, cfg_.vad.model_path, cfg_.batching);
        GGMLF_LOG_INFO("[recognizer] VAD weights/session loaded once and shared across streams\n");
    }
#ifdef NEMO_SPEECH_WITH_FLASHLIGHT
    // Share the loaded language model and lexicon trie across streams.
    if (model_->head_kind() == HeadKind::Ctc &&
        cfg_.decoder.kind == DecoderConfig::Kind::Flashlight) {
        const auto* ctc =
            static_cast<const CtcModel*>(model_.get());  // head_kind() guarantees CtcModel
        FlashlightCtcCfg fcfg;
        fcfg.lm_path = cfg_.decoder.lm_path;
        fcfg.lexicon_path = cfg_.decoder.lexicon_path;
        fcfg.tokenizer_path = cfg_.decoder.tokenizer_path;
        fcfg.embedded_spm = ctc->embedded_tokenizer();
        flashlight_resources_ =
            std::make_shared<const FlashlightResources>(ctc->ctc_config(), ctc->vocab(), fcfg);
        GGMLF_LOG_INFO("[recognizer] flashlight resources loaded (lm + lexicon trie, shared)\n");
    }
#endif

    if (!cfg_.diar.model_path.empty()) {
        diar_model_ = std::make_unique<DiarModel>(*bm_, cfg_.diar.model_path, cfg_.batching);
        const DiarGeometry geo = diar_model_->resolved_geometry(cfg_.diar.resolved_geometry());
        const auto& diar_cfg = diar_model_->cfg();
        GGMLF_LOG_INFO(
            "[recognizer] diarizer loaded: %s (%s, speakers=%d, output=%.0fms, "
            "spkcache=%d fifo=%d chunk=%d lc=%d rc=%d)\n",
            cfg_.diar.model_path.c_str(), diar_cfg.is_v3() ? "v3" : "v2", diar_cfg.num_speakers,
            diar_cfg.seconds_per_output_frame() * 1000.0, geo.spkcache_len, geo.fifo_len,
            geo.chunk_len, geo.chunk_left_context, geo.chunk_right_context);
    }
    log_model_status();
}

Recognizer::~Recognizer() = default;

void
Recognizer::log_model_status() const {
    if (!cfg_.log_status)
        return;
    const ggml_backend_t gpu = bm_->gpu_backend_handle();
    std::string summary = "[asr] model=" + model_name_ + " head=" + head_name(model_->head_kind()) +
                          " backend=" + (gpu != nullptr ? ggml_backend_name(gpu) : "CPU");
    if (vad_model_)
        summary += " vad=on";
    if (diar_model_)
        summary += " diarization=on";
#ifdef NEMO_SPEECH_WITH_FLASHLIGHT
    if (flashlight_resources_)
        summary += " decoder=flashlight";
#endif
    std::fprintf(stderr, "%s\n", summary.c_str());
}

void
Recognizer::log_execution_status(bool streaming) const {
    if (!cfg_.log_status)
        return;
    auto emit = [this, streaming] {
        const HeadKind head = model_->head_kind();
        if (!streaming) {
            const auto& enc = model_->encoder_config();
            if (enc.offline_left_ctx < 0 && enc.offline_right_ctx < 0) {
                std::fprintf(
                    stderr, "[asr] mode=offline head=%s attention=full-context\n", head_name(head));
            } else {
                std::fprintf(
                    stderr,
                    "[asr] mode=offline head=%s attention-left=%d "
                    "attention-right=%d encoder-frames\n",
                    head_name(head), enc.offline_left_ctx, enc.offline_right_ctx);
            }
            return;
        }
        if (model_->decodes_whole_requests()) {
            std::fprintf(
                stderr, "[asr] mode=streaming head=%s buffered: one final result per stream\n",
                head_name(head));
            return;
        }
        if (head == HeadKind::Ctc) {
            const float window = cfg_.streaming.ctc_left_padding + cfg_.streaming.chunk_size +
                                 cfg_.streaming.ctc_right_padding;
            std::fprintf(
                stderr,
                "[asr] mode=streaming head=ctc chunk=%.2fs left=%.2fs right=%.2fs window=%.2fs\n",
                cfg_.streaming.chunk_size, cfg_.streaming.ctc_left_padding,
                cfg_.streaming.ctc_right_padding, window);
            return;
        }
        const EncoderConfig enc = make_cache_aware_config(
            model_->encoder_config(),
            cfg_.streaming.resolved_rnnt_right_context(model_->is_multitalker()));
        const int center = enc.cache_chunk_frames - enc.cache_right_ctx;
        const double step_ms = enc.cache_chunk_frames * model_->ms_per_enc_frame();
        std::fprintf(
            stderr,
            "[asr] mode=streaming head=%s left=%d center=%d right=%d attention=%d "
            "encoder-frames step=%.0fms\n",
            head_name(head), enc.cache_left_ctx, center, enc.cache_right_ctx,
            enc.cache_left_ctx + enc.cache_chunk_frames, step_ms);
    };
    std::call_once(streaming ? streaming_status_once_ : offline_status_once_, std::move(emit));
}

Recognizer::Recognizer(RecognizerConfig cfg, std::unique_ptr<OfflineRecognitionBackend> backend)
    : offline_backend_(std::move(backend)),
      model_name_(cfg.model.name.empty() ? "salm" : cfg.model.name), cfg_(std::move(cfg)),
      streaming_ingress_batches_(cfg_.batching), offline_ingress_batches_(cfg_.batching) {
    if (!offline_backend_)
        throw std::invalid_argument("offline recognition backend is null");
    if (cfg_.log_status)
        GGMLF_LOG_INFO("[recognizer] SALM complete-audio backend loaded\n");
}

std::vector<std::pair<std::string, BatchMetrics>>
Recognizer::batch_metrics() const {
    if (offline_backend_)
        return {{"salm", offline_backend_->batch_metrics()}};
    if (model_->head_kind() == HeadKind::Aed) {
        const auto& canary = static_cast<const AedModel&>(*model_);
        return {{"frontend", canary.offline_frontend_batch_metrics()}};
    }
    std::vector<std::pair<std::string, BatchMetrics>> out{
        {"frontend", model_->fe().batch_metrics()}};
    if (model_->head_kind() == HeadKind::Ctc) {
        out.emplace_back("encoder", static_cast<const CtcModel*>(model_.get())->batch_metrics());
    } else {
        const auto* rnnt = static_cast<const RnntModel*>(model_.get());
        out.emplace_back("encoder", rnnt->encoder_batch_metrics());
        out.emplace_back("predictor", rnnt->predictor_batch_metrics());
        out.emplace_back("joint", rnnt->joint_batch_metrics());
    }
    return out;
}

BatchMetrics
Recognizer::vad_batch_metrics() const {
    return vad_model_ ? vad_model_->batch_metrics() : BatchMetrics{};
}

BatchMetrics
Recognizer::pnc_batch_metrics() const {
    return postproc_ ? postproc_->pnc_batch_metrics() : BatchMetrics{};
}

std::unique_ptr<AsrRunner>
Recognizer::make_runner() const {
    if (offline_backend_)
        throw std::invalid_argument(
            "SALM supports complete audio only; streaming recognition is unavailable");
    // head_kind() is the authoritative runner discriminator.
    if (auto runner = model_->make_request_runner()) {
        return runner;
    }
    if (model_->head_kind() != HeadKind::Ctc) {
        auto* transducer = static_cast<RnntModel*>(model_.get());
        if (!transducer->supports_cache_streaming())
            throw std::runtime_error(
                "this transducer encoder is offline-only and cannot serve StreamingRecognize");
        if (transducer->is_multitalker())
            return std::make_unique<MultiTalkerStreamRunner>(
                transducer, cfg_, diar_model_.get(), vad_model_);
        return std::make_unique<CacheStreamRunner>(transducer, cfg_, vad_model_);
    }
    return std::make_unique<BufferedStreamRunner>(
        static_cast<CtcModel*>(model_.get()), cfg_, flashlight_resources_, vad_model_);
}

void
Recognizer::warmup() {
    if (offline_backend_) {
        offline_backend_->warmup();
        return;
    }
    if (model_->decodes_whole_requests()) {
        // One second of silence builds the encoder and decoder-step graphs (and starts the
        // batching engine when batching is enabled).
        auto runner = make_runner();
        AsrRequestOptions opts;
        opts.language_code = supported_languages().front();
        opts.enable_automatic_punctuation = true;
        runner->set_request_options(opts);
        std::vector<float> silence(static_cast<size_t>(model_->sample_rate()), 0.0f);
        runner->feed_audio(silence.data(), silence.size());
        runner->finalize();
        return;
    }
    // Push ~4 s of silence through a real runner so the lazy per-shape graph
    // build (and, for RNNT, the cache-aware Session setup) happens now. 0.1 s
    // chunks: enough for the buffered runner to emit one full window and the
    // cache-aware runner to advance several chunks; finalize() flushes the tail.
    const bool supports_streaming =
        model_->head_kind() == HeadKind::Ctc ||
        static_cast<RnntModel*>(model_.get())->supports_cache_streaming();
    std::unique_ptr<AsrRunner> runner;
    if (!supports_streaming)
        runner = std::make_unique<OfflineRunner>(model_.get(), cfg_, flashlight_resources_);
    else
        runner = make_runner();
    if (model_->has_prompt()) {
        runner->set_prompt_index(model_->prompt_index_for_lang("auto"));
    }
    const int sr = model_->sample_rate();
    const float warmup_sec = std::max(
        4.0f, cfg_.streaming.ctc_left_padding + cfg_.streaming.chunk_size +
                  cfg_.streaming.ctc_right_padding);
    const int iters = std::max(1, static_cast<int>(warmup_sec * 10.0f + 0.999f));
    const size_t chunk_samples = std::max<size_t>(1, static_cast<size_t>(sr) / 10);
    std::vector<float> chunk(chunk_samples, 0.0f);
    for (int i = 0; i < iters; ++i) {
        runner->feed_audio(chunk.data(), chunk.size());
        runner->step();
    }
    runner->finalize();
    runner.reset();

    // The scalar pass cannot populate CUDA graphs for production microbatch
    // shapes. Without this pass, the first wide-concurrency request wave pays
    // graph construction/capture and grows shared scheduler pools while its
    // latency is already being measured. Warm the configured physical maximum
    // twice: pass one grows all shared pools, pass two rebuilds stable graph
    // placements after that growth. CPU deployments retain the lightweight
    // scalar warmup.
    const int warmup_batch =
        std::min(cfg_.batching.max_batch_size, cfg_.batching.state_arena_slots);
    if (supports_streaming && model_->backend_manager().get_params().use_gpu &&
        cfg_.batching.enabled && warmup_batch > 1) {
        auto run_batch_warmup = [&] {
            std::vector<std::unique_ptr<AsrRunner>> runners;
            runners.reserve(static_cast<size_t>(warmup_batch));
            for (int b = 0; b < warmup_batch; ++b) {
                auto batched_runner = make_runner();
                if (model_->has_prompt())
                    batched_runner->set_prompt_index(model_->prompt_index_for_lang("auto"));
                runners.push_back(std::move(batched_runner));
            }

            std::atomic<int> ready{0};
            std::atomic<bool> start{false};
            std::vector<std::exception_ptr> errors(static_cast<size_t>(warmup_batch));
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(warmup_batch));
            for (int b = 0; b < warmup_batch; ++b) {
                threads.emplace_back([&, b, batched_runner = std::move(runners[b])]() mutable {
                    try {
                        const ScopedBatchCohort cohort(warmup_batch);
                        ready.fetch_add(1, std::memory_order_release);
                        while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
                        for (int i = 0; i < iters; ++i) {
                            batched_runner->feed_audio(chunk.data(), chunk.size());
                            batched_runner->step();
                        }
                        batched_runner->finalize();
                    }
                    catch (...) {
                        errors[static_cast<size_t>(b)] = std::current_exception();
                    }
                });
            }
            while (ready.load(std::memory_order_acquire) != warmup_batch) std::this_thread::yield();
            start.store(true, std::memory_order_release);
            for (auto& thread : threads) thread.join();
            for (const auto& error : errors)
                if (error)
                    std::rethrow_exception(error);
        };

        run_batch_warmup();
        run_batch_warmup();
        GGMLF_LOG_INFO("[recognizer] warmed streaming batch shape B=%d\n", warmup_batch);
    }

    // Warm the diarizer Session's graph shapes too: the streaming warmup
    // ladder (growing fifo), the first spkcache compression (~19 s in), and
    // the steady-state fifo cycle all key distinct cached graphs.
    if (diar_model_) {
        DiarStream ds(*diar_model_, cfg_.diar.resolved_geometry());
        std::vector<float> dchunk(static_cast<size_t>(sr), 0.0f);  // 1 s of silence
        for (int i = 0; i < 24; ++i) ds.feed_audio(dchunk.data(), dchunk.size());
        ds.finish();
    }
}

RecognitionStream::RecognitionStream(
    Recognizer* recognizer, std::unique_ptr<AsrRunner> runner, AsrRequestOptions opts,
    bool coordinate_ingress)
    : recognizer_(recognizer), runner_(std::move(runner)), opts_(std::move(opts)),
      coordinate_ingress_(coordinate_ingress) {
    runner_->set_request_options(opts_);
    if (opts_.enable_speaker_diarization) {
        if (recognizer_->diar_model() == nullptr) {
            throw std::invalid_argument(
                "speaker diarization requested but no diarizer model is loaded "
                "(start the server with --diar-model)");
        }
        // Multitalker runners drive their own raw-prob DiarStream and natively
        // emit speaker-tagged words, so skip the post-hoc DiarStream retagging.
        if (!runner_->emits_speaker_tags()) {
            diar_ = std::make_unique<DiarStream>(
                *recognizer_->diar_model(), recognizer_->config().diar.resolved_geometry());
            // Words are tagged when their final is built, which for a stream
            // without endpointing is at finish(). Keep their frames until then.
            diar_->hold_frames_from(0);
            diar_shift_sec_ = recognizer_->enc_frame_center_offset_ms() / 1000.0;
        }
    }
    if (coordinate_ingress_)
        recognizer_->register_streaming_ingress();
}

RecognitionStream::~RecognitionStream() {
    if (coordinate_ingress_)
        recognizer_->unregister_streaming_ingress();
}

void
RecognitionStream::push(const float* samples, size_t n, int sample_rate) {
    if (n == 0)
        return;
    if (samples == nullptr)
        throw std::invalid_argument("audio samples must not be null");
    if (sample_rate < 0)
        throw std::invalid_argument("input sample rate must be 0 or positive");
    const int rate = sample_rate > 0 ? sample_rate : recognizer_->sample_rate();
    if (!audio::supported_input_sample_rate(rate))
        throw std::invalid_argument("input sample rate must be between 8000 and 96000 Hz");
    if (input_sample_rate_ == 0) {
        input_sample_rate_ = rate;
        if (rate != recognizer_->sample_rate())
            resampler_ = std::make_unique<audio::AudioResampler>(rate, recognizer_->sample_rate());
    } else if (rate != input_sample_rate_) {
        throw std::invalid_argument("input sample rate cannot change within a stream");
    }
    input_samples_ += n;
    if (coordinate_ingress_)
        pending_cohort_target_ = recognizer_->arrive_streaming_ingress();
    // The diarizer consumes the same model-rate audio the runner does, so it
    // is fed after resampling, mirroring both paths below.
    if (!resampler_) {
        runner_->feed_audio(samples, n);
        if (diar_)
            diar_->feed_audio(samples, n);
        return;
    }
    resampled_audio_.clear();
    resampler_->process(samples, n, &resampled_audio_);
    if (!resampled_audio_.empty()) {
        runner_->feed_audio(resampled_audio_.data(), resampled_audio_.size());
        if (diar_)
            diar_->feed_audio(resampled_audio_.data(), resampled_audio_.size());
    }
}

void
RecognitionStream::force_endpoint() {
    runner_->force_eou();
}

Result
RecognitionStream::build_result_(const StreamingUpdate& u, bool is_final) const {
    Result r;
    r.is_final = is_final;
    r.stability = is_final ? 1.0f : 0.0f;
    r.channel_tag = 1;
    r.audio_processed = u.audio_processed_sec;

    if (!is_final && !interim_words_) {
        // Interim results contain only the raw top hypothesis.
        Alternative alt;
        alt.transcript = u.transcript_so_far;
        alt.confidence = 0.0f;
        r.alternatives.push_back(std::move(alt));
        return r;
    }

    // Detected languages are per-stream (shared by every alternative).
    const auto langs = runner_->detected_languages();
    const bool want_off = opts_.needs_word_timings();
    const std::string lang0 = langs.empty() ? std::string() : langs.front();
    std::string postproc_language =
        opts_.target_language.empty() ? opts_.language_code : opts_.target_language;
    std::string normalized_requested = postproc_language;
    std::transform(
        normalized_requested.begin(), normalized_requested.end(), normalized_requested.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if ((normalized_requested.empty() || normalized_requested == "auto") && !lang0.empty())
        postproc_language = lang0;

    // The prompt-conditioned multilingual model emits a "<lang>" token (e.g.
    // <en-US>). The runner strips it from the transcript text and records it in
    // detected_languages(), but the decoder's per-word list still carries it as
    // a word - drop those entries so the language id can't leak into word time
    // offsets. Empty for non-multilingual models (no-op).
    std::vector<std::string> tag_words;
    tag_words.reserve(langs.size());
    for (const auto& l : langs) tag_words.push_back("<" + l + ">");

    if (!is_final) {
        // Raw interim text plus decoder word timings. Speaker tags only once
        // the model-specific attribution window covers the word onset.
        Alternative alt;
        alt.transcript = u.transcript_so_far;
        alt.confidence = 0.0f;
        alt.language_codes.assign(langs.begin(), langs.end());
        if (want_off) {
            for (const auto& w : u.words) {
                if (std::find(tag_words.begin(), tag_words.end(), w.word) != tag_words.end())
                    continue;
                Word ww;
                ww.word = w.word;
                set_word_time_(ww, w);
                ww.confidence = w.confidence;
                ww.language_code = lang0;
                ww.speaker_tag = w.speaker_tag;
                alt.words.push_back(std::move(ww));
            }
        }
        r.alternatives.push_back(std::move(alt));
        refresh_speaker_tags(r);
        return r;
    }

    // Build one Alternative from a decoder hypothesis. Postproc (PnC/ITN/
    // profanity) may remap word spans, so it runs before frame->ms conversion;
    // word offsets are produced only when requested. Speaker tags are 1-based;
    // only the top alternative is tagged.
    auto make_alt = [&](const std::string& transcript, float confidence,
                        const std::vector<WordTiming>& words_in, bool tag_speakers) {
        Alternative alt;
        std::vector<WordTiming> words;
        words.reserve(words_in.size());
        for (const auto& w : words_in)
            if (std::find(tag_words.begin(), tag_words.end(), w.word) == tag_words.end())
                words.push_back(w);
        alt.transcript = recognizer_->postproc().apply(
            transcript, opts_,
            (want_off || (tag_speakers && runner_->emits_speaker_tags())) ? &words : nullptr,
            postproc_language);
        alt.confidence = confidence;
        alt.language_codes.assign(langs.begin(), langs.end());
        if (want_off) {
            for (const auto& w : words) {
                Word ww;
                ww.word = w.word;
                set_word_time_(ww, w);
                ww.confidence = w.confidence;
                ww.language_code = lang0;
                ww.speaker_tag = w.speaker_tag;
                if (tag_speakers && diar_) {
                    // Transducer punctuation can extend a word timestamp into
                    // the next turn. Anchor attribution to the word onset and
                    // average two diar frames to reject single-frame noise.
                    const int spk = word_speaker_(ww.start_time, ww.end_time);
                    ww.speaker_tag = spk >= 0 ? spk + 1 : 0;
                }
                alt.words.push_back(std::move(ww));
            }
        }
        return alt;
    };

    // The scalar update fields carry the top hypothesis; append the N-best tail.
    const int cap = std::max(1, opts_.max_alternatives);
    r.alternatives.push_back(
        make_alt(u.transcript_so_far, u.confidence, u.words, /*tag_speakers=*/true));
    for (const auto& h : u.extra_alternatives) {
        if (static_cast<int>(r.alternatives.size()) >= cap)
            break;
        r.alternatives.push_back(make_alt(h.transcript, h.confidence, h.words, false));
    }
    return r;
}

int64_t
RecognitionStream::input_ms_() const {
    return input_sample_rate_ > 0
               ? static_cast<int64_t>(
                     input_samples_ * 1000 / static_cast<uint64_t>(input_sample_rate_))
               : 0;
}

void
RecognitionStream::set_word_time_(Word& word, const WordTiming& timing) const {
    // The runner bounds frames to the real audio, but the last encoder frame
    // can extend past the end of the input. Bound milliseconds by the input at
    // its original sample rate as well.
    const double ms = recognizer_->ms_per_enc_frame();
    int64_t start = static_cast<int64_t>(timing.start_frame * ms + 0.5);
    int64_t end = static_cast<int64_t>(timing.end_frame * ms + 0.5);
    if (input_sample_rate_ > 0) {
        end = std::min(end, input_ms_());
        // A nonempty frame span stays nonempty; ITN's zero-width spans stay so.
        start = std::max<int64_t>(
            0, std::min(start, timing.end_frame > timing.start_frame ? end - 1 : end));
    }
    word.start_time = static_cast<int32_t>(start);
    word.end_time = static_cast<int32_t>(end);
}

void
RecognitionStream::flush_diar_deficit_(const StreamingUpdate& u) {
    if (!diar_ || u.words.empty())
        return;
    const double end_sec =
        diar_time_(u.words.back().end_frame * recognizer_->ms_per_enc_frame() / 1000.0);
    const auto target = static_cast<int64_t>(std::ceil(end_sec / diar_->seconds_per_frame()));
    if (target > diar_->n_frames()) {
        const int64_t before = diar_->n_frames();
        diar_->flush_available(target);
        if (std::getenv("NEMO_SPEECH_TIMING")) {
            std::cerr << "[diar] on-demand flush at final: frontier " << before << " -> "
                      << diar_->n_frames() << " frames (target " << target << ")\n";
        }
    }
}

std::optional<Result>
RecognitionStream::next() {
    // Inherit an enclosing cohort (e.g. Recognizer::recognize's ingress
    // result) when this stream has none of its own.
    const ScopedBatchCohort cohort_scope(
        pending_cohort_target_ > 0 ? pending_cohort_target_ : current_batch_cohort_target());
    auto u = runner_->step();
    late_punctuation_ += u.late_punctuation;
    speaker_punctuation_.insert(
        speaker_punctuation_.end(), std::make_move_iterator(u.speaker_punctuation.begin()),
        std::make_move_iterator(u.speaker_punctuation.end()));
    if (u.is_final) {
        flush_diar_deficit_(u);
        last_processed_sec_ = std::max(last_processed_sec_, u.audio_processed_sec);
        auto result = build_result_(u, /*is_final=*/true);
        if (diar_ && !u.words.empty()) {
            // This final's words are tagged and later words start at or after
            // its last one.
            const double last_start_sec =
                diar_time_(u.words.back().start_frame * recognizer_->ms_per_enc_frame() / 1000.0);
            diar_->hold_frames_from(
                static_cast<int64_t>(last_start_sec / diar_->seconds_per_frame()));
        }
        result.late_punctuation = std::exchange(late_punctuation_, {});
        result.speaker_punctuation = std::exchange(speaker_punctuation_, {});
        return result;
    }
    // Deliver an interim only when this step advanced the audio cursor (decoded
    // at least one new window). Once the buffered audio is consumed the cursor
    // stops, next() returns nullopt, and a `while (next())` drain terminates -
    // honoring the contract that nullopt means "need more audio". Interim dedup
    // (suppressing unchanged transcripts on the wire) stays in the transport.
    const bool advanced = u.audio_processed_sec > last_processed_sec_;
    last_processed_sec_ = std::max(last_processed_sec_, u.audio_processed_sec);
    if (advanced && !u.transcript_so_far.empty()) {
        pending_cohort_target_ = 0;
        auto result = build_result_(u, /*is_final=*/false);
        result.late_punctuation = std::exchange(late_punctuation_, {});
        result.speaker_punctuation = std::exchange(speaker_punctuation_, {});
        return result;
    }
    pending_cohort_target_ = 0;
    return std::nullopt;
}

Result
RecognitionStream::finish() {
    const ScopedBatchCohort cohort_scope(
        pending_cohort_target_ > 0 ? pending_cohort_target_ : current_batch_cohort_target());
    pending_cohort_target_ = 0;

    // Canary emits garbage on utterances shorter than 160 ms. Check the original input
    // duration before finalizing so resampling cannot round a short clip up to the cutoff.
    if (input_sample_rate_ > 0 && input_ms_() < 160 &&
        recognizer_->model_->head_kind() == HeadKind::Aed) {
        Result result;
        result.stability = 1.0f;
        result.audio_processed =
            static_cast<float>(static_cast<double>(input_samples_) / input_sample_rate_);
        result.alternatives.emplace_back();
        return result;
    }

    if (resampler_ && !resampler_flushed_) {
        resampled_audio_.clear();
        resampler_->finish(&resampled_audio_);
        if (!resampled_audio_.empty()) {
            runner_->feed_audio(resampled_audio_.data(), resampled_audio_.size());
            if (diar_)
                diar_->feed_audio(resampled_audio_.data(), resampled_audio_.size());
        }
        resampler_flushed_ = true;
    }
    if (diar_)
        diar_->finish();  // flush the diarizer tail before tagging final words
    auto u = runner_->finalize();
    auto result = build_result_(u, /*is_final=*/true);
    // All input is decoded: report its duration at the original rate, which
    // resampling can round by a fraction of a model-rate sample.
    if (input_sample_rate_ > 0)
        result.audio_processed =
            static_cast<float>(static_cast<double>(input_samples_) / input_sample_rate_);
    result.late_punctuation = std::exchange(late_punctuation_, {}) + u.late_punctuation;
    result.speaker_punctuation = std::exchange(speaker_punctuation_, {});
    result.speaker_punctuation.insert(
        result.speaker_punctuation.end(), std::make_move_iterator(u.speaker_punctuation.begin()),
        std::make_move_iterator(u.speaker_punctuation.end()));
    return result;
}

double
RecognitionStream::stable_speaker_time() const {
    if (diar_)
        return diar_->stable_frames() * diar_->seconds_per_frame();
    if (runner_ && runner_->emits_speaker_tags())
        return std::numeric_limits<double>::infinity();
    return 0.0;
}

void
RecognitionStream::refresh_speaker_tags(Result& result) const {
    if (!diar_ || result.alternatives.empty())
        return;
    for (auto& word : result.alternatives.front().words) {
        const int speaker = word_speaker_(word.start_time, word.end_time);
        word.speaker_tag = speaker >= 0 ? speaker + 1 : 0;
    }
}

int
RecognitionStream::word_speaker_(int32_t start_ms, int32_t end_ms) const {
    return diar_->speaker_for_word_time(diar_time_(start_ms / 1000.0), diar_time_(end_ms / 1000.0));
}

std::unique_ptr<RecognitionStream>
Recognizer::streaming_recognize(
    AsrRequestOptions opts, const std::string& language_code, bool coordinate_ingress) {
    auto runner = make_runner();  // rejects offline-only (SALM) backends, which have no model_
    validate_request_languages(language_code, opts.target_language);
    opts.language_code = language_code;
    opts.preserve_model_formatting = model_->decodes_whole_requests();
    log_execution_status(/*streaming=*/true);
    if (model_->has_prompt())
        runner->set_prompt_index(model_->prompt_index_for_lang(language_code));
    return std::make_unique<RecognitionStream>(
        this, std::move(runner), std::move(opts), coordinate_ingress);
}

void
Recognizer::validate_source_language(const std::string& language_code) const {
    if (model_ && model_->head_kind() == HeadKind::Aed) {
        const std::string source = aed_base_language(language_code);
        if (source.empty() || source == "auto")
            throw std::invalid_argument("Canary requires an explicit source language");
        if (!static_cast<const AedModel&>(*model_).supports_language(source))
            throw std::invalid_argument(
                "Canary does not support source language '" + language_code + "'");
    }
}

void
Recognizer::validate_request_languages(
    const std::string& language_code, const std::string& target_language) const {
    validate_source_language(language_code);
    if (target_language.empty() ||
        aed_base_language(target_language) == aed_base_language(language_code))
        return;
    if (!translates_natively(language_code, target_language))
        throw std::invalid_argument(
            "this ASR model cannot translate speech from '" + language_code + "' into '" +
            target_language + "'; load a translation model instead");
}

Result
Recognizer::recognize(
    const float* samples, size_t n, AsrRequestOptions opts, const std::string& language_code,
    int sample_rate) {
    if (offline_backend_) {
        // Speech-LLM backends keep the model's own punctuation and casing on every transport;
        // enable_automatic_punctuation selects classic models' PnC. ITN and profanity stay opt-in.
        opts.enable_automatic_punctuation = true;
        return offline_backend_->recognize(samples, n, std::move(opts), language_code, sample_rate);
    }
    validate_request_languages(language_code, opts.target_language);
    // A lone in-flight request skips the ingress gather wait entirely.
    const ScopedActiveCount active(active_offline_requests_);
    const ScopedBatchCohort cohort_scope(offline_ingress_batches_.arrive(active.count()));
    const ggml_backend_t gpu = bm_->gpu_backend_handle();
    const bool vulkan =
        gpu != nullptr && std::string(ggml_backend_name(gpu)).rfind("Vulkan", 0) == 0;
    const bool aed = model_->decodes_whole_requests();
    const bool exceeds_offline_limit =
        !aed && exceeds_offline_position_limit(*model_, n, sample_rate);
    const bool supports_streaming =
        !aed && (model_->head_kind() == HeadKind::Ctc ||
                 static_cast<RnntModel*>(model_.get())->supports_cache_streaming());
    // Vulkan RNNT support was originally validated on the cache-aware graph.
    // Keep that compatibility route until the offline graph has Vulkan parity
    // coverage; CTC and offline-only TDT remain offline.
    const bool use_streaming = (model_->is_multitalker() || exceeds_offline_limit ||
                                (vulkan && model_->head_kind() != HeadKind::Ctc)) &&
                               supports_streaming;
    std::unique_ptr<AsrRunner> runner;
    if (aed) {
        // A whole-request decoder segments long audio itself.
        runner = make_runner();
    } else if (use_streaming) {
        runner = make_runner();
    } else {
        // Past the positional-encoding limit OfflineRunner splits the audio at
        // quiet points and decodes segment by segment.
        runner = std::make_unique<OfflineRunner>(model_.get(), cfg_, flashlight_resources_);
    }
    log_execution_status(use_streaming);
    if (model_->has_prompt())
        runner->set_prompt_index(model_->prompt_index_for_lang(language_code));
    opts.language_code = language_code;
    opts.preserve_model_formatting = aed;
    auto stream = std::make_unique<RecognitionStream>(
        this, std::move(runner), std::move(opts), /*coordinate_ingress=*/false);
    stream->push(samples, n, sample_rate);
    return stream->finish();
}

bool
Recognizer::supports_streaming() const {
    return !offline_backend_ &&
           (model_->head_kind() == HeadKind::Ctc || model_->decodes_whole_requests() ||
            static_cast<RnntModel*>(model_.get())->supports_cache_streaming());
}

bool
Recognizer::supports_word_timestamps() const {
    if (offline_backend_)
        return offline_backend_->supports_word_timestamps();
    return model_->head_kind() != HeadKind::Aed ||
           static_cast<const AedModel&>(*model_).supports_timestamps();
}

bool
Recognizer::supports_translation() const {
    return offline_backend_ && offline_backend_->supports_translation();
}

bool
Recognizer::supports_native_translation() const {
    return model_ && model_->head_kind() == HeadKind::Aed;
}

bool
Recognizer::supports_instructions() const {
    return offline_backend_ && offline_backend_->supports_instructions();
}

std::vector<std::string>
Recognizer::translation_languages() const {
    return offline_backend_ ? offline_backend_->translation_languages()
                            : std::vector<std::string>{};
}

bool
Recognizer::supports_offline_diarization() const {
    return offline_backend_ && offline_backend_->supports_offline_diarization();
}

std::vector<SpeechLmSegment>
Recognizer::diarize(const float* samples, size_t n, int sample_rate) const {
    if (!supports_offline_diarization())
        throw std::runtime_error("diarization is not loaded");
    return offline_backend_->diarize(samples, n, sample_rate);
}

bool
Recognizer::supports_speaker_diarization() const {
    return offline_backend_ ? offline_backend_->supports_speaker_diarization()
                            : diar_model_ != nullptr;
}

int
Recognizer::sample_rate() const {
    return offline_backend_ ? offline_backend_->sample_rate() : model_->sample_rate();
}

std::vector<std::string>
Recognizer::supported_languages() const {
    if (offline_backend_)
        return offline_backend_->supported_languages();
    auto languages = model_->prompt_languages();
    if (languages.empty())
        languages.push_back("en-US");
    return languages;
}

bool
Recognizer::translates_natively(const std::string& source, const std::string& target) const {
    return model_ && model_->translates(source, target);
}

bool
Recognizer::decoder_batch_stats(uint64_t& steps, uint64_t& rows) const {
    if (!model_)
        return false;
    int max_active = 0;
    return model_->decode_batch_stats(steps, rows, max_active);
}

double
Recognizer::ms_per_enc_frame() const {
    return offline_backend_ ? 80.0 : model_->ms_per_enc_frame();
}

double
Recognizer::enc_frame_center_offset_ms() const {
    return offline_backend_ ? 0.0 : model_->enc_frame_center_offset_ms();
}

}  // namespace nemo_speech::asr
