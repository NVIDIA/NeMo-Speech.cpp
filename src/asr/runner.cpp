// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "runner.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <stdexcept>

#include "diar/diar_pipeline.h"
#include "greedy_ctc_decoder.h"
#include "recognizer.h"
#ifdef NEMO_SPEECH_WITH_FLASHLIGHT
#include "flashlight_decoder.h"
#endif

namespace nemo_speech::asr {

namespace {
// Removes <lang> tags and returns their language codes.
std::vector<std::string>
extract_lang_tags(std::string& text) {
    static const std::regex tag_re(R"(<([A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,4})?)>)");
    std::vector<std::string> langs;
    for (std::sregex_iterator it(text.begin(), text.end(), tag_re), end; it != end; ++it) {
        const std::string code = (*it)[1].str();
        std::string lower_code = code;
        for (char& c : lower_code) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (lower_code == "unk") {
            continue;
        }
        if (std::find(langs.begin(), langs.end(), code) == langs.end())
            langs.push_back(code);
    }
    if (!langs.empty()) {
        for (const auto& lang : langs) {
            const std::string lang_tag = "<" + lang + ">";
            size_t pos = 0;
            while ((pos = text.find(lang_tag, pos)) != std::string::npos) {
                text.erase(pos, lang_tag.length());
            }
        }
        text = std::regex_replace(text, std::regex(R"( {2,})"), " ");
        const size_t a = text.find_first_not_of(' ');
        const size_t b = text.find_last_not_of(' ');
        text = (a == std::string::npos) ? std::string() : text.substr(a, b - a + 1);
    }
    return langs;
}

void
extract_appended_lang_tags(
    std::string& text, size_t old_size, std::vector<std::string>& detected_languages) {
    constexpr size_t kMaxLanguageTagBytes = 10;
    const size_t scan_from = old_size > kMaxLanguageTagBytes ? old_size - kMaxLanguageTagBytes : 0;
    std::string appended = text.substr(scan_from);
    if (extract_lang_tags(appended).empty())
        return;

    for (auto& code : extract_lang_tags(text)) {
        if (std::find(detected_languages.begin(), detected_languages.end(), code) ==
            detected_languages.end()) {
            detected_languages.push_back(std::move(code));
        }
    }
}

// NeMo per_feature normalization (per mel bin across frames). Bit-identical
// to MelSpectrogramExtractor's internal normalize=true path (fe.cpp), so a
// no-mask window matches the non-VAD infer_ctc output exactly. Used by the
// VAD path, which computes raw log-mel (normalize=false), masks silence
// frames, then normalizes here before the encoder.
void
normalize_per_feature(std::vector<float>& feats, int n_mels, int n_frames, double stddev_floor) {
    if (n_frames <= 0)
        return;
    for (int m = 0; m < n_mels; m++) {
        double sum = 0.0;
        for (int f = 0; f < n_frames; f++)
            sum += feats[static_cast<size_t>(m) + static_cast<size_t>(f) * n_mels];
        const double mean = sum / n_frames;
        double var = 0.0;
        for (int f = 0; f < n_frames; f++) {
            const double d = feats[static_cast<size_t>(m) + static_cast<size_t>(f) * n_mels] - mean;
            var += d * d;
        }
        var /= n_frames;
        const double inv_std = 1.0 / (std::sqrt(var) + stddev_floor);
        for (int f = 0; f < n_frames; f++) {
            const size_t idx = static_cast<size_t>(m) + static_cast<size_t>(f) * n_mels;
            feats[idx] = static_cast<float>((feats[idx] - mean) * inv_std);
        }
    }
}

// Shared mid-stream EOU fire for both runners. Order is load-bearing:
// finalize() commits a beam head's in-flight hypothesis and word timings, so
// it precedes the transcript/words capture; the per-utterance clears come
// last. Only per-utterance output is reset; model context belongs to the stream.
void
fire_eou(
    Decoder* head, const AsrRequestOptions& opts, std::vector<int>& all_tokens,
    std::string& transcript, StreamingUpdate& update) {
    update.is_final = true;
    // Runner-owned transcript first (greedy heads return no final_transcript);
    // a beam head's committed-best hypothesis then overrides it.
    update.transcript_so_far = transcript;
    if (head) {
        head->finalize();
        const std::string ft = head->final_transcript();
        if (!ft.empty())
            update.transcript_so_far = ft;
        if (opts.needs_word_timings())
            update.words = head->word_timings();
        update.confidence = head->confidence();
        if (opts.max_alternatives > 1)
            update.extra_alternatives = head->additional_hypotheses(opts.max_alternatives);
    }
    all_tokens.clear();
    transcript.clear();
    if (head)
        head->reset_utterance();
}

// Bound the top hypothesis and every N-best alternative at the source, before
// ITN, subtitles and speaker attribution read them.
void
bound_update_words(StreamingUpdate& update, int64_t frame_limit) {
    bound_word_frames(update.words, frame_limit);
    for (auto& hypothesis : update.extra_alternatives)
        bound_word_frames(hypothesis.words, frame_limit);
}

// Shared VAD/endpointer wiring for both runner ctors. The Silero VAD is built
// when feature masking or VAD-driven endpointing needs it; one inference per
// step feeds both. The endpointer is built unconditionally: cfg.enable gates
// threshold fires inside poll(), and force_eou() works regardless.
void
build_vad_stack(
    AsrModel* model, const std::string& vad_model_path, const VadMaskerCfg& vcfg,
    const VadEndpointerCfg& ecfg, std::shared_ptr<SileroVadModel> shared_model,
    std::unique_ptr<SileroVad>& vad, std::unique_ptr<VadMasker>& masker,
    std::unique_ptr<VadEndpointer>& endpointer) {
    const bool want_mask = !vad_model_path.empty() && vcfg.mask_enable;
    const bool want_vad_eou = ecfg.enable && ecfg.vad_based && !vad_model_path.empty();
    if (want_mask || want_vad_eou) {
        if (!shared_model) {
            // Allow direct runner construction without a shared VAD model.
            shared_model =
                std::make_shared<SileroVadModel>(model->backend_manager(), vad_model_path);
        }
        vad = std::make_unique<SileroVad>(std::move(shared_model));
        vad->set_binarizer(vcfg.onset, vcfg.offset, model->fe().hop_length());
        if (want_mask) {
            masker = std::make_unique<VadMasker>(vad.get(), model->fe_config().n_mels, vcfg);
        }
    }
    endpointer = std::make_unique<VadEndpointer>(ecfg);
    if (ecfg.enable && ecfg.vad_based && !vad) {
        std::fprintf(
            stderr,
            "[asr] endpointing: vad_based EOU requested but no VAD model loaded; "
            "using decoder token-silence instead.\n");
    }
}

std::unique_ptr<Decoder>
make_ctc_decoder(
    CtcModel* model, const RecognizerConfig& cfg,
    std::shared_ptr<const FlashlightResources> flashlight) {
    if (cfg.decoder.kind == DecoderConfig::Kind::Flashlight) {
#ifdef NEMO_SPEECH_WITH_FLASHLIGHT
        if (cfg.decoder.lexicon_path.empty())
            throw std::runtime_error("flashlight decoder set but lexicon_path is empty");
        FlashlightCtcCfg fcfg;
        fcfg.lm_path = cfg.decoder.lm_path;
        fcfg.lexicon_path = cfg.decoder.lexicon_path;
        fcfg.tokenizer_path = cfg.decoder.tokenizer_path;
        fcfg.beam_size = cfg.decoder.beam_size;
        fcfg.beam_size_token = cfg.decoder.beam_size_token;
        fcfg.beam_threshold = cfg.decoder.beam_threshold;
        fcfg.lm_weight = cfg.decoder.lm_weight;
        fcfg.word_insertion_score = cfg.decoder.word_insertion_score;
        fcfg.max_boost = cfg.decoder.max_boost;
        fcfg.embedded_spm = model->embedded_tokenizer();
        return std::make_unique<FlashlightDecoder>(
            model->ctc_config(), model->vocab(), std::move(fcfg), std::move(flashlight));
#else
        (void)flashlight;
        throw std::runtime_error("flashlight decoder requires NEMO_SPEECH_WITH_FLASHLIGHT=ON");
#endif
    }
    (void)flashlight;
    return std::make_unique<GreedyCtcDecoder>(model->ctc_config(), model->vocab());
}
}  // namespace

BufferedStreamRunner::BufferedStreamRunner(
    CtcModel* model, const RecognizerConfig& cfg,
    std::shared_ptr<const FlashlightResources> flashlight,
    std::shared_ptr<SileroVadModel> vad_model)
    : model_(model), sample_rate_(model->sample_rate()),
      chunk_samples_(static_cast<size_t>(cfg.streaming.chunk_size * sample_rate_)),
      left_samples_(static_cast<size_t>(cfg.streaming.ctc_left_padding * sample_rate_)),
      right_samples_(static_cast<size_t>(cfg.streaming.ctc_right_padding * sample_rate_)),
      emit_start_(0), finalized_(false) {
    const float out_hz = 100.0f / static_cast<float>(model->subsampling_factor());
    left_out_frames_ = static_cast<int>(cfg.streaming.ctc_left_padding * out_hz);
    chunk_out_frames_ = static_cast<int>(cfg.streaming.chunk_size * out_hz);
    // Audio samples per encoder output frame, for the frame_offset passed to
    // the decoder (subsampling_factor * mel hop).
    enc_frame_samples_ =
        static_cast<int64_t>(model->subsampling_factor()) * model->fe().hop_length();

    head_ = make_ctc_decoder(model, cfg, std::move(flashlight));
    greedy_ctc_ = dynamic_cast<GreedyCtcDecoder*>(head_.get());

    build_vad_stack(
        model_, cfg.vad.model_path, cfg.vad.masker, cfg.endpointing, std::move(vad_model), vad_,
        vad_masker_, endpointer_);

    // last_emit_frame() is only polled for token-silence endpointing (enabled,
    // non-VAD). Tell the head so a beam decoder can skip the per-frame argmax it
    // would otherwise run only to feed that signal (greedy derives it for free).
    if (head_) {
        const bool token_silence_eou = cfg.endpointing.enable && !cfg.endpointing.vad_based;
        head_->set_track_speech_frame(token_silence_eou);
    }
}

void
BufferedStreamRunner::set_request_options(const AsrRequestOptions& opts) {
    opts_ = opts;
    if (head_)
        head_->set_request_options(opts);
    if (endpointer_)
        endpointer_->set_stop_history_eou_ms(opts.stop_history_eou_ms);
}

void
BufferedStreamRunner::force_eou() {
    if (endpointer_)
        endpointer_->force();
}

void
BufferedStreamRunner::feed_audio(const float* samples, size_t n_samples) {
    if (finalized_)
        return;
    audio_buf_.insert(audio_buf_.end(), samples, samples + n_samples);
}

StreamingUpdate
BufferedStreamRunner::step() {
    StreamingUpdate update;
    update.transcript_so_far = transcript_;
    if (finalized_)
        return update;

    // Feed the shared Silero VAD the new monotonic audio once (inference +
    // binarized timeline), consumed by the masker (apply) and the endpointer.
    const size_t audio_end = audio_base_ + audio_buf_.size();
    if (vad_ && audio_end > audio_fed_to_vad_) {
        vad_->observe_audio(
            audio_buf_.data() + (audio_fed_to_vad_ - audio_base_), audio_end - audio_fed_to_vad_);
        audio_fed_to_vad_ = audio_end;
    }

    // While enough audio is buffered to advance the emit cursor by one full
    // chunk with right_pad lookahead, process windows. The endpointer is
    // polled per window (not once per step) so a silence gap fully inside one
    // large feed still fires; an EOU breaks the loop, and the next
    // utterance's remaining windows decode on the next step() call.
    while (emit_start_ + chunk_samples_ + right_samples_ <= audio_end) {
        const size_t win_start = (emit_start_ >= left_samples_) ? (emit_start_ - left_samples_) : 0;
        const size_t win_end = emit_start_ + chunk_samples_ + right_samples_;

        auto chunk_update = process_window(win_start, win_end, /*is_last=*/false);
        update.new_token_ids.insert(
            update.new_token_ids.end(), chunk_update.new_token_ids.begin(),
            chunk_update.new_token_ids.end());
        update.transcript_so_far = transcript_;
        emit_start_ += chunk_samples_;
        if (poll_endpoint(update))
            break;
    }
    // Set on zero-window steps too: an EOU can fire without a new window.
    update.audio_processed_sec = static_cast<float>(emit_start_) / static_cast<float>(sample_rate_);
    // A pending force_eou() must fire even on a window-less step.
    if (!update.is_final)
        poll_endpoint(update);
    // On EOU finals the words were captured by fire_eou before
    // reset_utterance cleared the decoder's buffer.
    if (!update.is_final && opts_.needs_word_timings())
        update.words = head_->word_timings();
    bound_update_words(update, real_frame_limit());
    trim_buffers();
    return update;
}

int64_t
BufferedStreamRunner::real_frame_limit() const {
    return real_encoder_frames(total_mel_frames_produced_, model_->subsampling_factor());
}

// Advance the VAD speech scan over newly-decoded mel frames up to decoded_mel,
// clamped to committed_frames() so it never latches the provisional in_speech_
// bit of a not-yet-binarized frame (the cursor would then skip it forever).
// Shared by both runners' VAD-based endpointing so the clamp can't drift.
static void
scan_vad_speech(SileroVad& vad, int64_t decoded_mel, int64_t& scan_frame, int64_t& speech_seen) {
    const int64_t scan_end = std::min(decoded_mel, vad.committed_frames());
    for (int64_t g = scan_frame; g < scan_end; ++g) {
        if (vad.frame_speech(g))
            speech_seen = g;
    }
    scan_frame = std::max(scan_frame, scan_end);
}

bool
BufferedStreamRunner::poll_endpoint(StreamingUpdate& update) {
    // No EOU during finalize() (it drains via step()): the end-of-stream final
    // is emitted by the caller; an EOU here would clear the buffer and drop it.
    if (!endpointer_ || finalizing_)
        return false;
    // Both signals run on the decode clock (the emit cursor), never the raw
    // audio frontier: the frontier leads decoding by chunk+right_pad (~2 s),
    // which exceeds the EOU threshold, so a frontier-clocked fire would
    // finalize before the utterance tail is decoded and leak its words into
    // the next utterance.
    double now_ms = 0.0, last_speech_ms = 0.0;
    if (vad_ && endpointer_->config().vad_based) {
        // VAD-driven: scan the Silero speech bits over the newly decoded mel
        // frames; last speech is the latest speech frame at/before the cursor.
        const int hop = model_->fe().hop_length();
        const double mel_ms = 1000.0 * hop / sample_rate_;
        const int64_t decoded_mel = static_cast<int64_t>(emit_start_) / hop;
        scan_vad_speech(*vad_, decoded_mel, vad_scan_frame_, vad_speech_seen_frame_);
        now_ms = static_cast<double>(decoded_mel) * mel_ms;
        last_speech_ms = (vad_speech_seen_frame_ < 0)
                             ? 0.0
                             : static_cast<double>(vad_speech_seen_frame_ + 1) * mel_ms;
    } else {
        // Token-silence: time since the decoder's last speech evidence (exact
        // emission frame - works for greedy AND beam heads, whose step()
        // returns no token ids).
        const double frame_ms = model_->ms_per_enc_frame();
        now_ms = static_cast<double>(emit_start_) / sample_rate_ * 1000.0;
        const int64_t lef = head_ ? head_->last_emit_frame() : -1;
        last_speech_ms = (lef < 0) ? 0.0 : static_cast<double>(lef + 1) * frame_ms;
    }
    if (!endpointer_->poll(now_ms, last_speech_ms))
        return false;
    // Keep the masker FSM + cursors: the stream continues into the next
    // utterance.
    fire_eou(head_.get(), opts_, all_tokens_, transcript_, update);
    return true;
}

void
BufferedStreamRunner::trim_buffers() {
    const int n_fft = model_->fe_config().n_fft;
    const int hop = model_->fe().hop_length();
    // Oldest sample any consumer can still read: the next window's left
    // context, the FE's incremental left edge, and un-observed VAD audio.
    size_t keep_from = (emit_start_ >= left_samples_) ? (emit_start_ - left_samples_) : 0;
    const int64_t fe_from = total_mel_frames_produced_ * hop - n_fft / 2;
    if (fe_from < static_cast<int64_t>(keep_from))
        keep_from = (fe_from > 0) ? static_cast<size_t>(fe_from) : 0;
    if (vad_ && audio_fed_to_vad_ < keep_from)
        keep_from = audio_fed_to_vad_;
    if (keep_from > audio_base_) {
        audio_buf_.erase(audio_buf_.begin(), audio_buf_.begin() + (keep_from - audio_base_));
        audio_base_ = keep_from;
    }
    // Mel cache (non-VAD path): windows never reach before the left context.
    const int64_t keep_frame = static_cast<int64_t>(
        ((emit_start_ >= left_samples_) ? (emit_start_ - left_samples_) : 0) / hop);
    if (keep_frame > mel_base_frame_) {
        const size_t n_mels = static_cast<size_t>(model_->fe_config().n_mels);
        const size_t drop = static_cast<size_t>(keep_frame - mel_base_frame_) * n_mels;
        if (drop <= mel_buf_.size()) {
            mel_buf_.erase(mel_buf_.begin(), mel_buf_.begin() + drop);
            mel_base_frame_ = keep_frame;
        }
    }
    // Silero timeline: keep a margin below the decode cursor so the masker's
    // neighbourhood scans never cross the trimmed base, whatever its config.
    if (vad_) {
        const int64_t margin =
            std::max<int64_t>(256, vad_masker_ ? 2 * vad_masker_->max_scan() : 0);
        const int64_t g = keep_frame - margin;
        if (g > 0)
            vad_->discard_timeline_before(g);
    }
}

// Fill the final-result fields common to every finalize() exit (both runners,
// early-return and tail paths). The caller is responsible for any
// head->finalize() (flushing the trailing word) before this, and computes
// audio_processed_sec from its own sample-rate source.
static void
fill_final_update(
    StreamingUpdate& u, Decoder* head, bool want_word_timings, const std::string& transcript,
    float audio_processed_sec, int max_alternatives) {
    u.is_final = true;
    u.transcript_so_far = transcript;
    u.audio_processed_sec = audio_processed_sec;
    if (head) {
        if (want_word_timings)
            u.words = head->word_timings();
        u.confidence = head->confidence();
        if (max_alternatives > 1)
            u.extra_alternatives = head->additional_hypotheses(max_alternatives);
    }
}

StreamingUpdate
BufferedStreamRunner::finalize() {
    StreamingUpdate update;
    if (finalized_) {
        fill_final_update(
            update, head_.get(), opts_.needs_word_timings(), transcript_,
            static_cast<float>(audio_base_ + audio_buf_.size()) / static_cast<float>(sample_rate_),
            opts_.max_alternatives);
        bound_update_words(update, real_frame_limit());
        return update;
    }

    finalizing_ = true;
    // Drain any whole-chunks that have enough audio for full right_pad first.
    auto draining = step();
    update.new_token_ids.insert(
        update.new_token_ids.end(), draining.new_token_ids.begin(), draining.new_token_ids.end());

    // Flush Silero's trailing partial window BEFORE the tail decode so the
    // tail window's mask uses the refined speech bits.
    if (vad_)
        vad_->flush_timeline();

    // Then process the tail (whatever remains after emit_start_), with no
    // right_pad lookahead. The window ends at the audio frontier.
    const size_t audio_end = audio_base_ + audio_buf_.size();
    if (emit_start_ < audio_end) {
        const size_t win_start = (emit_start_ >= left_samples_) ? (emit_start_ - left_samples_) : 0;
        auto tail = process_window(win_start, audio_end, /*is_last=*/true);
        update.new_token_ids.insert(
            update.new_token_ids.end(), tail.new_token_ids.begin(), tail.new_token_ids.end());
        emit_start_ = audio_end;
    } else if (head_) {
        // No tail window (stream ended exactly on a chunk boundary): the head
        // still needs its finalize (beam decoders commit the in-flight words).
        head_->finalize();
        const std::string ft = head_->final_transcript();
        if (!ft.empty())
            transcript_ = ft;
    }

    finalized_ = true;
    // head_->finalize() already ran above (process_window is_last, or the
    // else branch) so word_timings include the trailing word.
    fill_final_update(
        update, head_.get(), opts_.needs_word_timings(), transcript_,
        static_cast<float>(audio_end) / static_cast<float>(sample_rate_), opts_.max_alternatives);
    bound_update_words(update, real_frame_limit());
    return update;
}

void
BufferedStreamRunner::reset() {
    audio_buf_.clear();
    audio_base_ = 0;
    mel_buf_.clear();
    mel_base_frame_ = 0;
    total_mel_frames_produced_ = 0;
    emit_start_ = 0;
    all_tokens_.clear();
    transcript_.clear();
    finalized_ = false;
    finalizing_ = false;
    if (head_)
        head_->reset();
    if (vad_)
        vad_->reset();
    audio_fed_to_vad_ = 0;
    if (endpointer_)
        endpointer_->reset();
    vad_scan_frame_ = 0;
    vad_speech_seen_frame_ = -1;
}

void
BufferedStreamRunner::ensure_mel_cache() {
    std::vector<float> new_mel;
    const int n = produce_new_mel_frames(
        model_->fe(), audio_buf_, audio_base_, total_mel_frames_produced_, new_mel);
    if (n > 0) {
        mel_buf_.insert(mel_buf_.end(), new_mel.begin(), new_mel.end());
        total_mel_frames_produced_ += n;
    }
}

StreamingUpdate
BufferedStreamRunner::process_window(size_t win_start, size_t win_end, bool is_last) {
    StreamingUpdate update;
    const size_t win_len = win_end - win_start;

    std::vector<float> log_probs;
    std::vector<int32_t> best_ids;
    std::vector<float> best_probs;
    int T_out = 0, n_classes = 0;
    {
        // Slice this window's (win_len/hop + 1) frames from the incremental
        // cache rather than recomputing the ~96%-overlapping window's mel each
        // step. Only the ~2 leftmost frames differ from a per-window reflect
        // pad (real vs reflected left context); they fall in the discarded
        // left-context region. VAD masking, when enabled, mutates only the
        // sliced copy (the cache stays raw). The re-masking across overlapping
        // windows is deliberate, not redundant: decide_masked() scans forward
        // neighbours up to max_scan, whose Silero bits may still be provisional
        // when a frame is first produced; re-deciding it in a later window picks
        // up the now-committed forward context. The decision is a pure function
        // of the timeline by global index, so re-masking is safe/idempotent.
        static const bool t_log = std::getenv("NEMO_SPEECH_TIMING") != nullptr;
        using _clk = std::chrono::high_resolution_clock;
        auto _a = _clk::now();
        ensure_mel_cache();
        auto _b = _clk::now();
        const int n_mels = model_->fe_config().n_mels;
        const int hop = model_->fe().hop_length();
        const int64_t g0 = static_cast<int64_t>(win_start) / hop;
        const int64_t want = static_cast<int64_t>(win_len) / hop + 1;
        const int64_t avail = total_mel_frames_produced_ - g0;
        const int n_win = static_cast<int>(std::max<int64_t>(0, std::min(want, avail)));
        if (n_win > 0) {
            const int64_t s0 = g0 - mel_base_frame_;  // storage index of global frame g0
            std::vector<float> feats(
                mel_buf_.begin() + s0 * n_mels, mel_buf_.begin() + (s0 + n_win) * n_mels);
            auto _c = _clk::now();
            if (vad_masker_)
                vad_masker_->apply(feats.data(), n_win, g0);
            const double stddev_floor = vad_masker_ ? vad_masker_->config().stddev_floor : 1e-5;
            normalize_per_feature(feats, n_mels, n_win, stddev_floor);
            auto _d = _clk::now();
            if (greedy_ctc_) {
                model_->infer_ctc_greedy_from_mel(feats.data(), n_win, best_ids, best_probs, T_out);
                n_classes = model_->ctc_config().num_classes + 1;
            } else {
                model_->infer_ctc_from_mel(feats.data(), n_win, log_probs, T_out, n_classes);
            }
            auto _e = _clk::now();
            if (t_log) {
                auto ms = [](auto a, auto b) {
                    return std::chrono::duration<double, std::milli>(b - a).count();
                };
                fprintf(
                    stderr,
                    "[timing] buffered-chunk n_win=%d mel_cache=%.2f mask+norm=%.2f "
                    "infer=%.2f ms\n",
                    n_win, ms(_a, _b), ms(_c, _d), ms(_d, _e));
            }
        }
    }
    if (T_out == 0 || n_classes == 0)
        return update;

    // Emit only the center chunk's CTC output. Skip the model output frames
    // that correspond to audio in [win_start, emit_start_). In steady state
    // emit_start_ - win_start == left_samples_, so skip_out == left_out_frames_;
    // during startup win_start clamps at 0 while emit_start_ advances, so we
    // must compute skip_out from the live offset to avoid re-emitting the
    // window's leading frames every step.
    const int skip_out = static_cast<int>(
        static_cast<uint64_t>(emit_start_ - win_start) * chunk_out_frames_ / chunk_samples_);
    int T_eff;
    if (is_last) {
        T_eff = std::max(0, T_out - skip_out);
    } else {
        T_eff = std::min(chunk_out_frames_, std::max(0, T_out - skip_out));
    }
    if (T_eff <= 0)
        return update;

    // frame_offset is the GLOBAL ENCODER-frame index of the first log-prob
    // column we hand the decoder (the center chunk start = emit_start_), so the
    // decoder can stamp token timestamps as frame_offset + local_t.
    const int64_t frame_offset =
        static_cast<int64_t>(emit_start_) / std::max<int64_t>(1, enc_frame_samples_);
    std::vector<int> new_ids;
    if (greedy_ctc_) {
        new_ids = greedy_ctc_->step_compact(
            best_ids.data() + skip_out, best_probs.data() + skip_out, T_eff, frame_offset);
    } else {
        new_ids =
            head_->step(log_probs.data() + skip_out * n_classes, n_classes, T_eff, frame_offset);
    }
    for (int id : new_ids) all_tokens_.push_back(id);
    update.new_token_ids = std::move(new_ids);

    if (is_last) {
        head_->finalize();
    }

    // Heads that own decoding internally (e.g. FlashlightDecoder with KenLM)
    // produce the transcript directly. Otherwise detokenize the accumulated
    // greedy token stream.
    const std::string head_transcript =
        is_last ? head_->final_transcript() : head_->partial_transcript();
    if (!head_transcript.empty()) {
        transcript_ = head_transcript;
    } else {
        transcript_ = detokenize_sentencepiece(all_tokens_, head_->vocab());
    }
    update.transcript_so_far = transcript_;
    if (opts_.needs_word_timings())
        update.words = head_->word_timings();
    return update;
}

OfflineRunner::OfflineRunner(
    AsrModel* model, const RecognizerConfig& cfg,
    std::shared_ptr<const FlashlightResources> flashlight)
    : model_(model), decoder_cfg_(cfg.decoder) {
    if (!model_)
        throw std::invalid_argument("OfflineRunner: null model");
    if (cfg.batching.offline_bucket_ms > 0) {
        bucket_samples_ = static_cast<size_t>(cfg.batching.offline_bucket_ms) *
                          static_cast<size_t>(model_->sample_rate()) / 1000;
    }
    if (model_->head_kind() == HeadKind::Ctc)
        ctc_decoder_ = make_ctc_decoder(static_cast<CtcModel*>(model_), cfg, std::move(flashlight));
}

// Trailing-silence pad to the next bucket boundary: the offline microbatchers
// batch only identical frame counts, so bucketed lengths are what lets mixed-
// duration requests share batches (and graph shapes). Skipped if the pad would
// cross the positional-encoding budget; the exact length is always safe.
size_t
OfflineRunner::max_offline_samples_() const {
    if (!exceeds_offline_position_limit(*model_, audio_.size(), model_->sample_rate()))
        return audio_.size();
    size_t lo = static_cast<size_t>(model_->sample_rate());
    size_t hi = audio_.size();
    while (hi - lo > static_cast<size_t>(model_->fe().hop_length())) {
        const size_t mid = lo + (hi - lo) / 2;
        if (exceeds_offline_position_limit(*model_, mid, model_->sample_rate()))
            hi = mid;
        else
            lo = mid;
    }
    return lo;
}

// Center of the quietest 100 ms window in [target - search_span, target], so
// segment boundaries land in pauses rather than mid-word.
size_t
OfflineRunner::snap_to_quiet_(size_t target, size_t search_span) const {
    const size_t win = static_cast<size_t>(model_->sample_rate()) / 10;
    const size_t hop = win / 2;
    if (target <= search_span || search_span < 2 * win || target > audio_.size())
        return target;
    const size_t begin = target - search_span;
    size_t best = target;
    double best_energy = std::numeric_limits<double>::max();
    for (size_t off = begin; off + win <= target; off += hop) {
        double energy = 0.0;
        for (size_t i = off; i < off + win; ++i) energy += audio_[i] * audio_[i];
        if (energy < best_energy) {
            best_energy = energy;
            best = off + win / 2;
        }
    }
    return best;
}

std::vector<std::pair<size_t, size_t>>
OfflineRunner::offline_segments_() const {
    const size_t max_seg = max_offline_samples_();
    std::vector<std::pair<size_t, size_t>> segments;
    size_t off = 0;
    while (audio_.size() - off > max_seg) {
        size_t cut = snap_to_quiet_(off + max_seg, max_seg / 10);
        cut = std::max(cut, off + max_seg / 2);
        segments.emplace_back(off, cut - off);
        off = cut;
    }
    segments.emplace_back(off, audio_.size() - off);
    return segments;
}

void
OfflineRunner::pad_audio_to_bucket_() {
    if (bucket_samples_ == 0 || audio_.empty())
        return;
    const size_t padded = (audio_.size() + bucket_samples_ - 1) / bucket_samples_ * bucket_samples_;
    if (padded == audio_.size())
        return;
    if (exceeds_offline_position_limit(*model_, padded, model_->sample_rate()))
        return;
    audio_.resize(padded, 0.0f);
}

void
OfflineRunner::feed_audio(const float* samples, size_t n_samples) {
    if (finalized_)
        throw std::runtime_error("OfflineRunner: feed_audio after finalize");
    audio_.insert(audio_.end(), samples, samples + n_samples);
}

StreamingUpdate
OfflineRunner::finalize() {
    if (finalized_)
        throw std::runtime_error("OfflineRunner: finalize called twice");
    finalized_ = true;
    StreamingUpdate update;
    update.is_final = true;
    update.audio_processed_sec =
        static_cast<float>(audio_.size()) / static_cast<float>(model_->sample_rate());
    if (audio_.empty())
        return update;
    const size_t real_samples = audio_.size();
    pad_audio_to_bucket_();

    // Audio past the positional-encoding budget is split at quiet points and
    // decoded segment by segment through one stateful decoder with cumulative
    // frame offsets - the same contract the streaming runners use, so
    // transcripts and word timings stitch without any seam handling here.
    const auto segments = offline_segments_();
    std::unique_ptr<Decoder> owned_decoder;
    Decoder* decoder = nullptr;
    std::vector<int> tokens;
    // Encoder frames past the real audio (bucket padding and the final
    // centered frame) can still emit; bound words to the real frames.
    int64_t frame_limit = 0;
    const auto note_real_frames = [&](size_t off, size_t len, int64_t frame_offset) {
        if (off >= real_samples)
            return;
        const auto mel =
            static_cast<int64_t>(std::min(len, real_samples - off)) / model_->fe().hop_length();
        frame_limit = frame_offset +
                      real_encoder_frames(std::max<int64_t>(1, mel), model_->subsampling_factor());
    };
    if (model_->head_kind() == HeadKind::Ctc) {
        auto* ctc = static_cast<CtcModel*>(model_);
        decoder = ctc_decoder_.get();
        decoder->set_compute_timestamps(opts_.enable_word_time_offsets);
        decoder->set_request_options(opts_);
        int64_t frame_offset = 0;
        for (const auto& [off, len] : segments) {
            std::vector<int> seg_tokens;
            if (auto* greedy = dynamic_cast<GreedyCtcDecoder*>(decoder)) {
                std::vector<int32_t> best_ids;
                std::vector<float> best_probs;
                int T = 0;
                ctc->infer_ctc_greedy(audio_.data() + off, len, best_ids, best_probs, T);
                seg_tokens =
                    greedy->step_compact(best_ids.data(), best_probs.data(), T, frame_offset);
                note_real_frames(off, len, frame_offset);
                frame_offset += T;
            } else {
                std::vector<float> log_probs;
                int T = 0, C = 0;
                ctc->infer_ctc(audio_.data() + off, len, log_probs, T, C);
                seg_tokens = decoder->step(log_probs.data(), C, T, frame_offset);
                note_real_frames(off, len, frame_offset);
                frame_offset += T;
            }
            tokens.insert(tokens.end(), seg_tokens.begin(), seg_tokens.end());
        }
    } else {
        auto* transducer = static_cast<RnntModel*>(model_);
        owned_decoder = transducer->make_transducer_decoder(decoder_cfg_);
        decoder = owned_decoder.get();
        decoder->set_compute_timestamps(opts_.enable_word_time_offsets);
        decoder->set_request_options(opts_);
        const auto decode_begin = std::chrono::steady_clock::now();
        int64_t frame_offset = 0;
        for (const auto& [off, len] : segments) {
            std::vector<float> enc;
            int T = 0;
            transducer->infer_offline(audio_.data() + off, len, enc, T, prompt_index_);
            auto seg_tokens =
                decoder->step(enc.data(), transducer->rnnt_config().joint_dim, T, frame_offset);
            note_real_frames(off, len, frame_offset);
            frame_offset += T;
            tokens.insert(tokens.end(), seg_tokens.begin(), seg_tokens.end());
        }
        if (std::getenv("NEMO_SPEECH_TIMING")) {
            std::fprintf(
                stderr, "[timing] offline-transducer decode frames=%lld segments=%zu = %.2f ms\n",
                static_cast<long long>(frame_offset), segments.size(),
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - decode_begin)
                    .count());
        }
    }

    decoder->finalize();
    update.new_token_ids = tokens;
    update.transcript_so_far = decoder->final_transcript();
    if (update.transcript_so_far.empty())
        update.transcript_so_far = detokenize_sentencepiece(tokens, decoder->vocab());
    detected_languages_ = extract_lang_tags(update.transcript_so_far);
    if (opts_.enable_word_time_offsets)
        update.words = decoder->word_timings();
    update.confidence = decoder->confidence();
    if (opts_.max_alternatives > 1)
        update.extra_alternatives = decoder->additional_hypotheses(opts_.max_alternatives);
    bound_update_words(update, frame_limit);
    return update;
}

void
OfflineRunner::reset() {
    audio_.clear();
    detected_languages_.clear();
    finalized_ = false;
    if (ctc_decoder_)
        ctc_decoder_->reset();
}

CacheStreamRunner::CacheStreamRunner(
    RnntModel* model, const RecognizerConfig& cfg, std::shared_ptr<SileroVadModel> vad_model)
    : model_(model) {
    if (!model)
        throw std::runtime_error("CacheStreamRunner: null model");

    // Set the requested right context before the cache-aware session is built.
    const int right_ctx = cfg.streaming.resolved_rnnt_right_context(model->is_multitalker());
    if (right_ctx >= 0) {
        model->set_cache_right_ctx(right_ctx);
    }

    // The cache-aware encoder geometry the model's CacheAwareEncoder will use -
    // we need cache_left_ctx / cache_right_ctx / cache_chunk_frames for our
    // attn_mask sizing and chunk-shift math. Same derivation the encoder uses
    // (make_cache_aware_config), so the two can't drift.
    enc_cfg_ = make_cache_aware_config(model->encoder_config(), right_ctx);

    // The per-stream K/V/conv cache is device-resident (cache_state_), allocated
    // lazily on first encode. Only attn_mask stays host-side - it's a per-call
    // Input that grows with cache_filled_frames_. The FE and the cache-aware encoder
    // Session are owned by the model; the runner just drives them.
    const int left_ctx = enc_cfg_.cache_left_ctx;
    attn_mask_.assign(left_ctx + enc_cfg_.cache_chunk_frames, 0.0f);

    head_ = model->make_transducer_decoder(cfg.decoder);

    build_vad_stack(
        model_, cfg.vad.model_path, cfg.vad.masker, cfg.endpointing, std::move(vad_model), vad_,
        vad_masker_, endpointer_);
}

// Out-of-line (not defaulted in the header) so cache_state_'s device buffers
// free against the complete runtime types.
CacheStreamRunner::~CacheStreamRunner() = default;

RnntDecodeStats
CacheStreamRunner::rnnt_decode_stats() const {
    if (const auto* rnnt = dynamic_cast<const RnntGreedyDecoder*>(head_.get()))
        return rnnt->stats();
    if (const auto* tdt = dynamic_cast<const TdtGreedyDecoder*>(head_.get()))
        return tdt->stats();
    return {};
}

void
CacheStreamRunner::set_request_options(const AsrRequestOptions& opts) {
    opts_ = opts;
    if (head_)
        head_->set_request_options(opts);
    if (endpointer_)
        endpointer_->set_stop_history_eou_ms(opts.stop_history_eou_ms);
}

void
CacheStreamRunner::force_eou() {
    if (endpointer_) {
        force_eou_pending_ = true;
        endpointer_->force();
    }
}

void
CacheStreamRunner::zero_caches() {
    // Swap in a fresh zeroed device cache for the next utterance. Only once one
    // has been allocated (first encode) - before that the next encode allocates
    // a zeroed one anyway, so leaving it invalid here preserves the lazy build.
    if (cache_state_.valid()) {
        model_->reset_cache_state(cache_state_);
    }
}

void
CacheStreamRunner::upload_attn_mask() {
    // attn_mask layout: (kv_len, 1). offset = left_ctx - cache_filled_frames:
    // positions [0, offset) are masked (-1e9), rest are 0. Same warm-up rule
    // as NeMo's `offset = cache_len - cache_last_channel_len` feeding
    // _create_masks (conformer_encoder.py), expressed as an additive mask.
    const int left_ctx = enc_cfg_.cache_left_ctx;
    const int kv_len = static_cast<int>(attn_mask_.size());
    const int offset = std::max(0, left_ctx - cache_filled_frames_);
    for (int i = 0; i < kv_len; i++) {
        attn_mask_[i] = (i < offset) ? -1e9f : 0.0f;
    }
}

void
CacheStreamRunner::feed_audio(const float* samples, size_t n_samples) {
    if (finalized_)
        return;
    audio_buf_.insert(audio_buf_.end(), samples, samples + n_samples);
}

int
CacheStreamRunner::next_chunk_mel_frames() const {
    // Preserve the existing overlap and steady-state formula; only startup
    // uses the shorter causal chunk.
    return first_chunk_ ? enc_cfg_.cache_first_chunk_mel_frames()
                        : pre_encode_cache_size_ +
                              enc_cfg_.subsampling_factor * (1 + enc_cfg_.cache_right_ctx);
}

void
CacheStreamRunner::process_one_chunk() {
    const int sub = enc_cfg_.subsampling_factor;
    const int R = enc_cfg_.cache_right_ctx;
    const int chunk_size_mel = next_chunk_mel_frames();
    const int shift_size_mel = sub * (1 + R - cache_drop_size_);
    const int n_mels = model_->fe_config().n_mels;
    const int left_ctx = enc_cfg_.cache_left_ctx;

    upload_attn_mask();

    static const bool t_log = std::getenv("NEMO_SPEECH_TIMING") != nullptr;
    using _clk = std::chrono::high_resolution_clock;
    auto _e0 = _clk::now();

    // mel_buf_ must already hold >= chunk_size_mel frames. The model binds this
    // stream's device-resident cache (cache_state_), runs the encoder, and reads
    // back enc_out; the cache persists on device between chunks (in-graph
    // feedback). Allocated lazily on first use so the Session builds with final R.
    if (!cache_state_.valid()) {
        cache_state_ = model_->make_cache_state();
    }
    // Cached encoder activations are shared across streams, so hand the
    // projection to the decoder through stream-owned host storage.
    model_->encode_cache_aware(
        cache_state_, mel_buf_.data() + mel_offset_, chunk_size_mel, attn_mask_.data(),
        static_cast<int>(attn_mask_.size()), last_enc_out_, last_enc_T_, prompt_index_);
    auto _e1 = _clk::now();

    cache_filled_frames_ = std::min(cache_filled_frames_ + last_enc_T_, left_ctx);

    // If a head is attached (RNNT path), drive greedy decoding on this
    // chunk's encoder output. Accumulate emitted tokens + maintain transcript.
    if (head_ && last_enc_T_ > 0) {
        // RnntModel returns joint.enc-projected features, not the wider raw
        // encoder representation. This projection is computed once for the
        // whole chunk (after optional prompt fusion) and reused by every symbol
        // attempt in the greedy head.
        auto ids = head_->step(
            last_enc_out_.data(), model_->rnnt_config().joint_dim, last_enc_T_,
            total_frames_emitted_);
        const bool first_tokens = all_tokens_.empty();
        for (int id : ids) {
            all_tokens_.push_back(id);
            last_step_new_tokens_.push_back(id);
        }
        if (!ids.empty()) {
            if (first_tokens)
                detected_languages_.clear();
            const size_t old_size = transcript_.size();
            append_sentencepiece_tokens(transcript_, ids, head_->vocab());
            extract_appended_lang_tags(transcript_, old_size, detected_languages_);
        }
    }

    if (t_log) {
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        auto _e2 = _clk::now();
        fprintf(
            stderr, "[timing] cache-chunk enc_frames=%d encode=%.2f decode=%.2f ms\n", last_enc_T_,
            ms(_e0, _e1), ms(_e1, _e2));
    }

    total_frames_emitted_ += last_enc_T_;
    chunks_processed_ += 1;

    // Advance mel buffer: drop shift_size_mel; keep overlap_mel_frames at
    // the head so the next chunk's leading frames see the same context.
    if (first_chunk_) {
        first_chunk_ = false;
        if (chunk_size_mel < pre_encode_cache_size_) {
            // R=0 begins with one real mel frame. Its first subsequent chunk
            // still needs the existing overlap; only the unavailable negative
            // history is zero, and only AFTER the first chunk was encoded.
            compact_mel_buffer();
            mel_buf_.insert(
                mel_buf_.begin(),
                static_cast<size_t>(pre_encode_cache_size_ - chunk_size_mel) * n_mels, 0.0f);
        } else {
            mel_offset_ += static_cast<size_t>(chunk_size_mel - pre_encode_cache_size_) * n_mels;
        }
    } else {
        const size_t shift_floats = static_cast<size_t>(shift_size_mel) * n_mels;
        mel_offset_ = std::min(mel_offset_ + shift_floats, mel_buf_.size());
    }
}

StreamingUpdate
CacheStreamRunner::step() {
    StreamingUpdate update;
    if (finalized_)
        return update;

    // Streaming FE - produce only the *new* mel frames since last call.
    //
    // Frame i (NeMo center=True) has its window at audio[i*hop - n_fft/2,
    // i*hop + n_fft/2]. For i >= ceil(n_fft/(2*hop)) (= 2 here), the left
    // edge is real samples; for i < 2 the left edge needs reflection (start
    // of stream - acceptable, NeMo does the same). We only release frames
    // whose RIGHT edge is also real samples (no right-reflection
    // contamination), i.e. i*hop + n_fft/2 <= audio_buf_.size().
    //
    // NOTE: We deliberately do NOT apply per_feature normalization here.
    // The streaming model accepts raw log-mel directly. Per-utterance
    // normalization is incompatible with streaming anyway - stats computed
    // from a partial utterance early on diverge enough from full-utterance
    // stats that the encoder's cache state gets poisoned by wrongly-
    // normalized initial frames.
    const int n_mels = model_->fe_config().n_mels;
    const size_t audio_end = audio_base_ + audio_buf_.size();
    const int64_t i_start = total_mel_frames_produced_;
    std::vector<float> new_mel;
    const int n = produce_new_mel_frames(model_->fe(), audio_buf_, audio_base_, i_start, new_mel);
    if (n > 0) {
        // VAD masking happens in mel space, before these frames are appended to
        // mel_buf_ and consumed by the encoder. Feed all audio not yet seen by
        // Silero (it windows it into 512-sample blocks internally); i_start is
        // the true global index of new_mel's first frame, since frames are
        // produced strictly in order.
        if (vad_) {
            const float* new_audio = audio_buf_.data() + (audio_fed_to_vad_ - audio_base_);
            const size_t n_new = audio_end - audio_fed_to_vad_;
            vad_->observe_audio(new_audio, n_new);  // inference + binarize, once
            audio_fed_to_vad_ = audio_end;
            if (vad_masker_)
                vad_masker_->apply(new_mel.data(), n, i_start);
        }
        mel_buf_.insert(mel_buf_.end(), new_mel.begin(), new_mel.end());
        total_mel_frames_produced_ = i_start + n;
    }

    // Process every whole chunk available, polling the endpointer per chunk
    // so a silence gap interior to one large feed still fires. An EOU breaks
    // the loop; the next utterance's remaining chunks decode on the next
    // step() call.
    last_step_new_tokens_.clear();
    while (static_cast<int>((mel_buf_.size() - mel_offset_) / n_mels) >= next_chunk_mel_frames()) {
        process_one_chunk();
        if (poll_endpoint(update, /*after_chunk=*/true))
            break;
    }
    update.new_token_ids = last_step_new_tokens_;
    // On EOU, fire_eou captured the final transcript + words; the
    // per-utterance buffers are already cleared.
    if (!update.is_final)
        update.transcript_so_far = transcript_;
    // Decoded progress, like the buffered runner's emit cursor: the decoded
    // mel frontier (the endpointer's clock), not audio queued for lookahead.
    const auto decoded_samples = std::min<int64_t>(
        enc_cfg_.cache_decoded_mel_frames(total_frames_emitted_) * model_->fe().hop_length(),
        static_cast<int64_t>(audio_end));
    update.audio_processed_sec =
        static_cast<float>(decoded_samples) / static_cast<float>(model_->fe_config().sample_rate);
    // A pending force_eou() must fire even on a chunk-less step.
    if (!update.is_final)
        poll_endpoint(update, /*after_chunk=*/false);
    if (!update.is_final && opts_.needs_word_timings() && head_)
        update.words = head_->word_timings();
    if (head_)
        update.late_punctuation = head_->take_late_punctuation();
    bound_update_words(update, real_frame_limit());
    trim_buffers();
    return update;
}

int64_t
CacheStreamRunner::real_frame_limit() const {
    return real_encoder_frames(total_mel_frames_produced_, enc_cfg_.subsampling_factor);
}

bool
CacheStreamRunner::poll_endpoint(StreamingUpdate& update, bool after_chunk) {
    if (!endpointer_ || finalizing_)
        return false;
    // A client-forced boundary publishes after all currently decodable audio,
    // not after the first chunk of a larger request. Keep any lookahead for
    // subsequent audio; only actual end-of-stream may synthesize an EOS tail.
    if (force_eou_pending_ && after_chunk)
        return false;
    const int sample_rate = model_->fe_config().sample_rate;
    const int hop = model_->fe().hop_length();
    // Both signals run on the decode clock (encoder frames emitted), never
    // the raw-audio frontier; see BufferedStreamRunner::poll_endpoint. The
    // cache-aware decode lag is only ~1 chunk, but the clocks must agree for
    // the threshold to hold its meaning.
    double now_ms = 0.0, last_speech_ms = 0.0;
    if (vad_ && endpointer_->config().vad_based) {
        // VAD-driven: scan the Silero speech bits over the newly decoded mel
        // frames. Causal encoder frame f ends at mel f*sub (inclusive), so
        // the shorter first chunk shifts the exclusive frontier by sub-1.
        const double mel_ms = 1000.0 * hop / sample_rate;
        const int64_t decoded_mel = enc_cfg_.cache_decoded_mel_frames(total_frames_emitted_);
        scan_vad_speech(*vad_, decoded_mel, vad_scan_frame_, vad_speech_seen_frame_);
        now_ms = static_cast<double>(decoded_mel) * mel_ms;
        last_speech_ms = (vad_speech_seen_frame_ < 0)
                             ? 0.0
                             : static_cast<double>(vad_speech_seen_frame_ + 1) * mel_ms;
    } else {
        // Sentence punctuation must not prolong silence or re-arm an endpoint.
        const double frame_ms = model_->ms_per_enc_frame();
        now_ms = static_cast<double>(total_frames_emitted_) * frame_ms;
        const int64_t lef = head_ ? head_->last_speech_frame() : -1;
        last_speech_ms = (lef < 0) ? 0.0 : static_cast<double>(lef + 1) * frame_ms;
    }
    if (!endpointer_->poll(now_ms, last_speech_ms))
        return false;
    force_eou_pending_ = false;
    // EOU publishes a hypothesis; it does not end the acoustic stream. Keep
    // encoder caches, predictor state, mel overlap and the absolute clock.
    // Flushing synthetic EOS frames and resetting here changes recognition
    // after every pause and can delete words from the next utterance.
    fire_eou(head_.get(), opts_, all_tokens_, transcript_, update);
    return true;
}

void
CacheStreamRunner::compact_mel_buffer() {
    if (mel_offset_ == 0)
        return;
    mel_buf_.erase(mel_buf_.begin(), mel_buf_.begin() + mel_offset_);
    mel_offset_ = 0;
}

void
CacheStreamRunner::trim_buffers() {
    compact_mel_buffer();
    // Oldest sample still readable: the FE's incremental left edge and any
    // audio Silero hasn't observed yet.
    const int hop = model_->fe().hop_length();
    const int n_fft = model_->fe_config().n_fft;
    const int64_t fe_from = total_mel_frames_produced_ * hop - n_fft / 2;
    size_t keep_from = (fe_from > 0) ? static_cast<size_t>(fe_from) : 0;
    if (vad_ && audio_fed_to_vad_ < keep_from)
        keep_from = audio_fed_to_vad_;
    if (keep_from > audio_base_) {
        audio_buf_.erase(audio_buf_.begin(), audio_buf_.begin() + (keep_from - audio_base_));
        audio_base_ = keep_from;
    }
    if (vad_) {
        // Silero timeline: keep a margin below the decode cursor so the
        // masker's neighbourhood scans never cross the trimmed base.
        const int64_t margin =
            std::max<int64_t>(256, vad_masker_ ? 2 * vad_masker_->max_scan() : 0);
        const int64_t decoded_mel = enc_cfg_.cache_decoded_mel_frames(total_frames_emitted_);
        const int64_t g = decoded_mel - margin;
        if (g > 0)
            vad_->discard_timeline_before(g);
    }
}

StreamingUpdate
CacheStreamRunner::finalize() {
    StreamingUpdate update;
    if (finalized_) {
        fill_final_update(
            update, head_.get(), opts_.needs_word_timings(), transcript_,
            static_cast<float>(audio_base_ + audio_buf_.size()) /
                static_cast<float>(model_->fe_config().sample_rate),
            opts_.max_alternatives);
        bound_update_words(update, real_frame_limit());
        return update;
    }
    finalizing_ = true;

    // Flush Silero before the tail is masked + encoded, mirroring the buffered
    // runner. Masking happens at mel-production time inside step(), so the
    // trailing partial Silero window must be finalized first or tail frames
    // mask against preliminary speech/silence bits. Feed any audio Silero has
    // not yet seen, then flush; the synthetic zero pad appended below is never
    // fed to Silero (it stays unmasked, as intended).
    if (vad_) {
        const size_t audio_end = audio_base_ + audio_buf_.size();
        if (audio_end > audio_fed_to_vad_) {
            vad_->observe_audio(
                audio_buf_.data() + (audio_fed_to_vad_ - audio_base_),
                audio_end - audio_fed_to_vad_);
            audio_fed_to_vad_ = audio_end;
        }
        vad_->flush_timeline();
    }

    auto drained = step();  // process any whole chunks first.
    update.new_token_ids = std::move(drained.new_token_ids);
    update.late_punctuation = std::move(drained.late_punctuation);

    const int n_mels = model_->fe_config().n_mels;
    const int sub = enc_cfg_.subsampling_factor;
    const int R = enc_cfg_.cache_right_ctx;
    const int chunk_size_mel = pre_encode_cache_size_ + sub * (1 + R);
    const int shift_size_mel = sub * (1 + R - cache_drop_size_);
    const size_t buffered = (mel_buf_.size() - mel_offset_) / n_mels;
    if (buffered > 0) {
        // Tail flush: pad enough zero mel for the final real frame to
        // see a full right-context window AND for the RNNT predictor
        // to get at least one all-zero enc frame to commit pending tail tokens.
        // Real speech can surface only in these frames (late emission), so
        // they are decoded; their words are bounded to real_frame_limit().
        const size_t flush_pad_frames = static_cast<size_t>(chunk_size_mel + shift_size_mel);
        mel_buf_.resize(mel_buf_.size() + flush_pad_frames * static_cast<size_t>(n_mels), 0.0f);
        const size_t before = all_tokens_.size();
        last_step_new_tokens_.clear();
        while (static_cast<int>((mel_buf_.size() - mel_offset_) / n_mels) >=
               next_chunk_mel_frames()) {
            process_one_chunk();
        }
        for (size_t i = before; i < all_tokens_.size(); i++) {
            update.new_token_ids.push_back(all_tokens_[i]);
        }
    }

    finalized_ = true;
    // Flush the head's trailing in-progress word into word_timings before
    // reading them: an EOS open word otherwise never reaches word_timings()
    // (mid-stream EOU flushes via fire_eou; EOS did not). Idempotent - a second
    // finalize() flushes nothing.
    if (head_)
        head_->finalize();
    fill_final_update(
        update, head_.get(), opts_.needs_word_timings(), transcript_,
        static_cast<float>(audio_base_ + audio_buf_.size()) /
            static_cast<float>(model_->fe_config().sample_rate),
        opts_.max_alternatives);
    if (head_)
        update.late_punctuation += head_->take_late_punctuation(/*end_of_stream=*/true);
    bound_update_words(update, real_frame_limit());
    return update;
}

void
CacheStreamRunner::reset() {
    audio_buf_.clear();
    audio_base_ = 0;
    mel_buf_.clear();
    mel_offset_ = 0;
    total_mel_frames_produced_ = 0;
    if (vad_) {
        vad_->reset();
    }
    audio_fed_to_vad_ = 0;
    if (endpointer_)
        endpointer_->reset();
    force_eou_pending_ = false;
    vad_scan_frame_ = 0;
    vad_speech_seen_frame_ = -1;
    cache_filled_frames_ = 0;
    chunks_processed_ = 0;
    total_frames_emitted_ = 0;
    last_enc_out_.clear();
    last_enc_T_ = 0;
    finalized_ = false;
    finalizing_ = false;
    first_chunk_ = true;
    zero_caches();
    std::fill(attn_mask_.begin(), attn_mask_.end(), 0.0f);
    if (head_)
        head_->reset();
    all_tokens_.clear();
    transcript_.clear();
    last_step_new_tokens_.clear();
    detected_languages_.clear();
}

int
CacheStreamRunner::take_encoder_frames(std::vector<float>& out, int& T_out, int& d_model) {
    out = last_enc_out_;
    T_out = last_enc_T_;
    d_model = model_->rnnt_config().joint_dim;
    return last_enc_T_;
}

MultiTalkerStreamRunner::MultiTalkerStreamRunner(
    RnntModel* model, const RecognizerConfig& cfg, DiarModel* diar_model,
    std::shared_ptr<SileroVadModel> shared_vad)
    : model_(model), diar_model_(diar_model), decoder_cfg_(cfg.decoder) {
    if (!model)
        throw std::runtime_error("MultiTalkerStreamRunner: null model");
    if (model->rnnt_config().is_tdt())
        throw std::invalid_argument("MultiTalkerStreamRunner requires an RNNT decoder");

    const int right_ctx = cfg.streaming.resolved_rnnt_right_context(model->is_multitalker());
    if (right_ctx >= 0) {
        model->set_cache_right_ctx(right_ctx);
    }
    enc_cfg_ = make_cache_aware_config(model->encoder_config(), right_ctx);
    num_speakers_ = std::max(1, enc_cfg_.speaker_kernel.num_speakers);
    slots_.resize(static_cast<size_t>(num_speakers_));
    asr_frame_sec_ = static_cast<double>(model_->fe().hop_length()) /
                     static_cast<double>(model_->fe_config().sample_rate) *
                     static_cast<double>(enc_cfg_.subsampling_factor);
    diar_frame_sec_ = asr_frame_sec_;
    if (diar_model_ != nullptr) {
        diar_geo_ = diar_model_->resolved_geometry(cfg.diar.resolved_geometry());
    }
    build_vad_stack(
        model_, cfg.vad.model_path, cfg.vad.masker, cfg.endpointing, std::move(shared_vad), vad_,
        masker_, endpointer_);
}

MultiTalkerStreamRunner::~MultiTalkerStreamRunner() = default;

void
MultiTalkerStreamRunner::force_eou() {
    if (!endpointer_ || finalizing_ || force_eou_target_frames_ >= 0)
        return;

    // Include mel frames that this audio can produce even if step() has not run yet.
    const auto& fe = model_->fe();
    const int64_t mel_end = streaming_mel_frame_count(fe, audio_base_ + audio_buf_.size());
    const int64_t buffered = static_cast<int64_t>((mel_buf_.size() - mel_offset_) / fe.n_mels());
    const int64_t available = buffered + mel_end - total_mel_frames_produced_;
    force_eou_target_frames_ =
        total_frames_emitted_ + count_complete_chunks(available) * enc_cfg_.cache_chunk_frames;
    endpointer_->force();
}

bool
MultiTalkerStreamRunner::emits_speaker_tags() const {
    return opts_.enable_speaker_diarization || use_external_diar_;
}

int
MultiTalkerStreamRunner::slot_cache_filled_frames(int slot) const {
    if (slot < 0 || slot >= static_cast<int>(slots_.size()))
        return 0;
    return slots_[static_cast<size_t>(slot)].cache_filled_frames;
}

bool
MultiTalkerStreamRunner::slot_allocated(int slot) const {
    if (slot < 0 || slot >= static_cast<int>(slots_.size()))
        return false;
    return slots_[static_cast<size_t>(slot)].allocated;
}

void
MultiTalkerStreamRunner::set_external_diar_probs(
    std::vector<float> probs, int num_speakers, double frame_sec) {
    if (frame_sec <= 0.0 || !std::isfinite(frame_sec))
        throw std::invalid_argument("external diarization frame duration must be positive");
    use_external_diar_ = true;
    external_diar_probs_ = std::move(probs);
    external_diar_speakers_ = std::max(1, num_speakers);
    diar_frame_sec_ = frame_sec;
    diar_.reset();
}

void
MultiTalkerStreamRunner::set_request_options(const AsrRequestOptions& opts) {
    opts_ = opts;
    if (endpointer_)
        endpointer_->set_stop_history_eou_ms(opts.stop_history_eou_ms);
    if (opts_.enable_speaker_diarization && !use_external_diar_) {
        if (diar_model_ == nullptr) {
            throw std::invalid_argument(
                "speaker diarization requested but no diarizer model is loaded "
                "(start the server with --diar-model)");
        }
        if (diar_model_->cfg().num_speakers > num_speakers_)
            throw std::invalid_argument("diarizer speaker count exceeds multitalker ASR capacity");
        DiarGeometry geo = diar_geo_;
        geo.chunk_len = enc_cfg_.cache_chunk_frames;
        geo.chunk_left_context = 0;
        diar_ = std::make_unique<DiarStream>(*diar_model_, geo, /*bypass_birth_gate=*/true);
        diar_frame_sec_ = diar_->seconds_per_frame();
        if (diar_frame_sec_ <= 0.0 || !std::isfinite(diar_frame_sec_) || asr_frame_sec_ <= 0.0) {
            diar_.reset();
            throw std::invalid_argument("incompatible diarizer frame duration for multitalker ASR");
        }
        // Hold probabilities from the ASR cursor so >20m compaction cannot discard unread
        // prefixes when audio arrives in one large feed_audio() call.
        diar_->hold_frames_from(0);
    } else if (!opts_.enable_speaker_diarization) {
        diar_.reset();
    }
    for (auto& slot : slots_) {
        if (slot.head) {
            slot.head->set_request_options(opts_);
            slot.head->set_compute_timestamps(true);
        }
    }
}

void
MultiTalkerStreamRunner::feed_audio(const float* samples, size_t n_samples) {
    if (broken_) {
        throw std::runtime_error(
            "MultiTalkerStreamRunner: stream invalidated after partial chunk commit; call reset()");
    }
    if (finalized_ || n_samples == 0)
        return;
    if (finalizing_)
        throw std::runtime_error("cannot feed audio while multitalker finalization is in progress");
    audio_buf_.insert(audio_buf_.end(), samples, samples + n_samples);
    if (diar_)
        diar_->feed_audio(samples, n_samples);
}

int
MultiTalkerStreamRunner::next_chunk_mel_frames() const {
    return first_chunk_ ? enc_cfg_.cache_first_chunk_mel_frames()
                        : pre_encode_cache_size_ +
                              enc_cfg_.subsampling_factor * (1 + enc_cfg_.cache_right_ctx);
}

int64_t
MultiTalkerStreamRunner::count_complete_chunks(int64_t buffered) const {
    const int chunk =
        pre_encode_cache_size_ + enc_cfg_.subsampling_factor * enc_cfg_.cache_chunk_frames;
    const int shift =
        enc_cfg_.subsampling_factor * (enc_cfg_.cache_chunk_frames - cache_drop_size_);
    int count = 0;
    if (first_chunk_) {
        const int first = enc_cfg_.cache_first_chunk_mel_frames();
        if (buffered < first)
            return 0;
        ++count;
        buffered += pre_encode_cache_size_ - first;
    }
    return count + (buffered >= chunk ? 1 + (buffered - chunk) / shift : 0);
}

int64_t
MultiTalkerStreamRunner::real_frame_limit() const {
    return real_encoder_frames(total_mel_frames_produced_, enc_cfg_.subsampling_factor);
}

int64_t
MultiTalkerStreamRunner::asr_to_diar_frame_floor(int64_t asr_frame) const {
    if (asr_frame <= 0)
        return 0;
    const double ratio = asr_frame_sec_ / diar_frame_sec_;
    return static_cast<int64_t>(std::floor(static_cast<double>(asr_frame) * ratio + 1e-9));
}

int64_t
MultiTalkerStreamRunner::asr_to_diar_frame_ceil(int64_t asr_frame) const {
    if (asr_frame <= 0)
        return 0;
    const double ratio = asr_frame_sec_ / diar_frame_sec_;
    return static_cast<int64_t>(std::ceil(static_cast<double>(asr_frame) * ratio - 1e-9));
}

bool
MultiTalkerStreamRunner::diar_ready_for_frame(int64_t end_frame) const {
    if (finalizing_)
        return true;
    if (use_external_diar_) {
        if (external_diar_committed_frames_ < 0)
            return true;
        return external_diar_committed_frames_ >= asr_to_diar_frame_ceil(end_frame);
    }
    if (diar_ == nullptr)
        return true;
    return diar_->n_frames() >= asr_to_diar_frame_ceil(end_frame);
}

float
MultiTalkerStreamRunner::diar_prob(int64_t frame, int speaker) const {
    if (frame < 0 || speaker < 0 || (!use_external_diar_ && !diar_))
        return 0.0f;
    const auto& probs = use_external_diar_ ? external_diar_probs_ : diar_->frame_probs();
    const int speakers = use_external_diar_ ? external_diar_speakers_ : diar_->num_speakers();
    if (speaker >= speakers)
        return 0.0f;
    const int64_t base = use_external_diar_ ? 0 : diar_->frame_probs_base();
    const int64_t limit = base + static_cast<int64_t>(probs.size()) / speakers;
    const int64_t start = asr_to_diar_frame_floor(frame);
    const int64_t end = std::max(start + 1, asr_to_diar_frame_floor(frame + 1));
    const int64_t lo = std::max(start, base);
    const int64_t hi = std::min(end, limit);
    if (lo >= hi)
        return 0.0f;
    double sum = 0.0;
    for (int64_t d = lo; d < hi; ++d)
        sum += probs[static_cast<size_t>((d - base) * speakers + speaker)];
    return static_cast<float>(sum / static_cast<double>(hi - lo));
}

void
MultiTalkerStreamRunner::ensure_slot(int speaker) {
    auto& slot = slots_[static_cast<size_t>(speaker)];
    if (slot.allocated)
        return;
    auto cache_state = model_->make_cache_state();
    std::vector<float> attn_mask(
        static_cast<size_t>(enc_cfg_.cache_left_ctx + enc_cfg_.cache_chunk_frames), 0.0f);
    auto head = std::make_unique<RnntGreedyDecoder>(model_, decoder_cfg_);
    head->set_request_options(opts_);
    head->set_compute_timestamps(true);
    slot.cache_state = std::move(cache_state);
    slot.cache_filled_frames = 0;
    slot.attn_mask = std::move(attn_mask);
    slot.head = std::move(head);
    slot.allocated = true;
}

void
MultiTalkerStreamRunner::process_one_chunk() {
    const int sub = enc_cfg_.subsampling_factor;
    const int R = enc_cfg_.cache_right_ctx;
    const int T_enc = enc_cfg_.cache_chunk_frames;
    const int chunk_size_mel = next_chunk_mel_frames();
    const int shift_size_mel = sub * (1 + R - cache_drop_size_);
    const int n_mels = model_->fe_config().n_mels;
    const int left_ctx = enc_cfg_.cache_left_ctx;
    const int64_t frame_start = total_frames_emitted_;
    const int64_t frame_end = frame_start + T_enc;

    const bool use_diar = (diar_ != nullptr) || use_external_diar_;
    std::vector<int> active_speakers;
    if (!use_diar) {
        // Explicit single-speaker mode: foreground=1.0, background=0.0, speaker_tag=0.
        active_speakers.push_back(0);
    } else {
        // cache_gating = true, buffer_size = 2: active iff max_prob[s] > 0.5 over
        // trailing 2 * T_enc frames.
        const int64_t win_start = std::max<int64_t>(0, frame_end - static_cast<int64_t>(2) * T_enc);
        const int max_spk = std::min(
            num_speakers_, use_external_diar_ ? external_diar_speakers_ : diar_->num_speakers());
        for (int s = 0; s < max_spk; ++s) {
            float max_p = 0.0f;
            for (int64_t f = win_start; f < frame_end; ++f) {
                max_p = std::max(max_p, diar_prob(f, s));
            }
            if (max_p > 0.5f) {
                active_speakers.push_back(s);
            }
        }
    }

    struct CommitGuard {
        bool& broken;
        bool armed = false;
        ~CommitGuard() {
            if (armed)
                broken = true;
        }
    } commit_guard{broken_};

    if (active_speakers.empty()) {
        // An empty chunk advances the clock without changing speaker caches.
        ++chunks_skipped_silence_;
    } else {
        const float* mel_ptr = mel_buf_.data() + mel_offset_;
        std::vector<CacheAwareEncoder::BatchItem> batch_items;
        batch_items.reserve(active_speakers.size());
        std::vector<std::vector<float>> spk_target_bufs(active_speakers.size());

        struct SlotRollbackGuard {
            std::vector<SpeakerSlot>& slots;
            std::vector<int> acquired;
            bool armed = true;
            ~SlotRollbackGuard() {
                if (armed) {
                    for (int speaker : acquired)
                        slots[static_cast<size_t>(speaker)] = SpeakerSlot{};
                }
            }
        } slot_rollback{slots_, {}};
        for (size_t i = 0; i < active_speakers.size(); ++i) {
            const int s = active_speakers[i];
            auto& slot = slots_[static_cast<size_t>(s)];
            if (!slot.allocated) {
                // Record ownership before acquiring the slot so bookkeeping can fail safely.
                slot_rollback.acquired.push_back(s);
                ensure_slot(s);
            }
            const int offset = std::max(0, left_ctx - slot.cache_filled_frames);
            const auto boundary = slot.attn_mask.begin() + offset;
            std::fill(slot.attn_mask.begin(), boundary, -1e9f);
            std::fill(boundary, slot.attn_mask.end(), 0.0f);

            auto& targets = spk_target_bufs[i];
            targets.resize(static_cast<size_t>(2) * T_enc, 0.0f);
            if (!use_diar) {
                for (int t = 0; t < T_enc; ++t) targets[static_cast<size_t>(2 * t)] = 1.0f;
            } else {
                // binary_diar_preds = true: threshold probabilities at 0.5.
                for (int t = 0; t < T_enc; ++t) {
                    const int64_t f = frame_start + t;
                    const float m_spk = (diar_prob(f, s) > 0.5f) ? 1.0f : 0.0f;
                    float m_bg = 0.0f;
                    for (int s2 : active_speakers) {
                        if (s2 != s && diar_prob(f, s2) > 0.5f) {
                            m_bg = 1.0f;
                            break;
                        }
                    }
                    targets[static_cast<size_t>(2 * t + 0)] = m_spk;
                    targets[static_cast<size_t>(2 * t + 1)] = m_bg;
                }
            }

            auto& item = batch_items.emplace_back();
            item.state = &slot.cache_state;
            item.mel = mel_ptr;
            item.attn_mask = slot.attn_mask.data();
            item.spk_targets = targets.data();
        }

        std::vector<std::vector<float>> enc_outs;
        int out_T = 0;
        const int attn_mask_len = left_ctx + T_enc;
        model_->encode_cache_aware_batch(
            batch_items, chunk_size_mel, attn_mask_len, enc_outs, out_T, prompt_index_);

        // Device K/V ring caches for all active speakers have now advanced. Newly
        // allocated slots are committed to this stream; if any subsequent decoder,
        // transcript, or cursor update throws (e.g. std::bad_alloc), invalidate the
        // stream as a unit so retries cannot replay the same chunk into diverged
        // encoder/decoder state.
        slot_rollback.armed = false;
        commit_guard.armed = true;

        const bool interleave_tokens = active_speakers.size() > 1;
        std::vector<std::pair<int64_t, int>> chunk_tokens;
        std::vector<int64_t> emission_frames;
        for (size_t i = 0; i < active_speakers.size(); ++i) {
            const int s = active_speakers[i];
            auto& slot = slots_[static_cast<size_t>(s)];
            slot.cache_filled_frames = std::min(slot.cache_filled_frames + out_T, left_ctx);
            if (slot.head && out_T > 0) {
                const int joint_dim = model_->rnnt_config().joint_dim;
                auto ids =
                    interleave_tokens
                        ? slot.head->step(
                              enc_outs[i].data(), joint_dim, out_T, frame_start, emission_frames)
                        : slot.head->step(enc_outs[i].data(), joint_dim, out_T, frame_start);
                if (!ids.empty()) {
                    slot.all_tokens.insert(slot.all_tokens.end(), ids.begin(), ids.end());
                    if (interleave_tokens) {
                        for (size_t j = 0; j < ids.size(); ++j)
                            chunk_tokens.emplace_back(emission_frames[j], ids[j]);
                    } else {
                        pending_token_ids_.insert(pending_token_ids_.end(), ids.begin(), ids.end());
                    }
                    const size_t old_size = slot.transcript.size();
                    append_sentencepiece_tokens(slot.transcript, ids, slot.head->vocab());
                    extract_appended_lang_tags(slot.transcript, old_size, detected_languages_);
                }
            }
        }
        std::stable_sort(
            chunk_tokens.begin(), chunk_tokens.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& entry : chunk_tokens) pending_token_ids_.push_back(entry.second);
    }

    total_frames_emitted_ += T_enc;
    chunks_processed_ += 1;

    // Advance the diarizer compaction hold behind the 2-chunk speaker-gating window.
    if (diar_) {
        const int64_t next_win_start = std::max<int64_t>(0, total_frames_emitted_ - T_enc);
        diar_->hold_frames_from(asr_to_diar_frame_floor(next_win_start));
    }

    if (first_chunk_) {
        first_chunk_ = false;
        if (chunk_size_mel < pre_encode_cache_size_) {
            compact_mel_buffer();
            mel_buf_.insert(
                mel_buf_.begin(),
                static_cast<size_t>(pre_encode_cache_size_ - chunk_size_mel) * n_mels, 0.0f);
        } else {
            mel_offset_ += static_cast<size_t>(chunk_size_mel - pre_encode_cache_size_) * n_mels;
        }
    } else {
        const size_t shift_floats = static_cast<size_t>(shift_size_mel) * n_mels;
        mel_offset_ = std::min(mel_offset_ + shift_floats, mel_buf_.size());
    }
    commit_guard.armed = false;
}

void
MultiTalkerStreamRunner::fill_merged_output(StreamingUpdate& update, bool is_final) {
    const bool use_diar = (diar_ != nullptr) || use_external_diar_;
    std::vector<WordTiming> merged_words;
    for (int s = 0; s < num_speakers_; ++s) {
        const auto& slot = slots_[static_cast<size_t>(s)];
        if (!slot.allocated || !slot.head)
            continue;
        auto words = slot.head->word_timings();
        for (auto& w : words) {
            w.speaker_tag = use_diar ? (s + 1) : 0;
            merged_words.push_back(std::move(w));
        }
        // Include any in-progress trailing word on interim updates so callers
        // see unfinished words before the next word boundary or endpoint/EOS.
        if (!is_final) {
            if (auto open = slot.head->open_word_timing(); open.has_value()) {
                open->speaker_tag = use_diar ? (s + 1) : 0;
                merged_words.push_back(std::move(*open));
            }
        }
    }
    bound_word_frames(merged_words, real_frame_limit());
    std::stable_sort(
        merged_words.begin(), merged_words.end(), [](const WordTiming& a, const WordTiming& b) {
            if (a.start_frame != b.start_frame)
                return a.start_frame < b.start_frame;
            return a.speaker_tag < b.speaker_tag;
        });

    if (!use_diar) {
        update.transcript_so_far = slots_[0].allocated ? slots_[0].transcript : std::string();
    } else {
        std::string joined;
        for (size_t i = 0; i < merged_words.size(); ++i) {
            if (i > 0)
                joined.push_back(' ');
            joined += merged_words[i].word;
        }
        update.transcript_so_far = std::move(joined);
    }

    if (opts_.needs_word_timings() || use_diar) {
        update.words = std::move(merged_words);
    }
    update.is_final = is_final;
    update.confidence = 1.0f;
}

bool
MultiTalkerStreamRunner::poll_endpoint(StreamingUpdate& update) {
    if (!endpointer_ || finalizing_)
        return false;
    const int sample_rate = model_->fe_config().sample_rate;
    const int hop = model_->fe().hop_length();
    double now_ms = 0.0;
    double last_speech_ms = 0.0;
    if (vad_ && endpointer_->config().vad_based) {
        const double mel_ms = 1000.0 * hop / sample_rate;
        const int64_t decoded_mel = enc_cfg_.cache_decoded_mel_frames(total_frames_emitted_);
        scan_vad_speech(*vad_, decoded_mel, vad_scan_frame_, vad_speech_seen_frame_);
        now_ms = static_cast<double>(decoded_mel) * mel_ms;
        last_speech_ms = (vad_speech_seen_frame_ < 0)
                             ? 0.0
                             : static_cast<double>(vad_speech_seen_frame_ + 1) * mel_ms;
    } else {
        const double frame_ms = model_->ms_per_enc_frame();
        now_ms = static_cast<double>(total_frames_emitted_) * frame_ms;
        int64_t lef = -1;
        for (const auto& slot : slots_) {
            if (slot.allocated && slot.head)
                lef = std::max(lef, slot.head->last_speech_frame());
        }
        last_speech_ms = (lef < 0) ? 0.0 : static_cast<double>(lef + 1) * frame_ms;
    }
    if (!endpointer_->poll(now_ms, last_speech_ms))
        return false;
    force_eou_target_frames_ = -1;
    for (auto& slot : slots_) {
        if (slot.allocated && slot.head)
            slot.head->finalize();
    }
    fill_merged_output(update, /*is_final=*/true);
    for (auto& slot : slots_) {
        if (slot.allocated) {
            slot.all_tokens.clear();
            slot.transcript.clear();
            if (slot.head)
                slot.head->reset_utterance();
        }
    }
    return true;
}

int64_t
MultiTalkerStreamRunner::mask_ready_mel_frames() const {
    if (!masker_ || !vad_ || finalizing_)
        return total_mel_frames_produced_;
    return std::max<int64_t>(0, vad_->committed_frames() - masker_->max_scan());
}

void
MultiTalkerStreamRunner::mask_pending_mel(int64_t up_to_frame) {
    if (!masker_)
        return;
    const int64_t target = std::min(up_to_frame, total_mel_frames_produced_);
    if (target <= mel_masked_until_)
        return;
    const int n_mels = model_->fe_config().n_mels;
    const int64_t buf_frames = static_cast<int64_t>(mel_buf_.size() / static_cast<size_t>(n_mels));
    const int64_t buf_start_frame = total_mel_frames_produced_ - buf_frames;
    const int64_t start_g = std::max(mel_masked_until_, buf_start_frame);
    if (start_g < target) {
        const size_t frame_offset = static_cast<size_t>(start_g - buf_start_frame);
        float* ptr = mel_buf_.data() + frame_offset * static_cast<size_t>(n_mels);
        const int count = static_cast<int>(target - start_g);
        masker_->apply(ptr, count, start_g);
        if (capture_masked_mel_) {
            captured_masked_mel_.insert(
                captured_masked_mel_.end(), ptr,
                ptr + static_cast<size_t>(count) * static_cast<size_t>(n_mels));
        }
    }
    mel_masked_until_ = target;
}

StreamingUpdate
MultiTalkerStreamRunner::step() {
    if (finalizing_ && !finalized_)
        throw std::runtime_error(
            "retry multitalker finalize() after end-of-stream processing starts");
    auto update = advance();
    take_pending_output(update, /*end_of_stream=*/false);
    return update;
}

void
MultiTalkerStreamRunner::take_pending_output(StreamingUpdate& update, bool end_of_stream) {
    const bool tagged = diar_ || use_external_diar_;
    for (size_t s = 0; s < slots_.size(); ++s) {
        auto& slot = slots_[s];
        if (!slot.head || !slot.head->has_late_punctuation(end_of_stream))
            continue;
        if (tagged) {
            if (update.speaker_punctuation.empty())
                update.speaker_punctuation.reserve(slots_.size());
            update.speaker_punctuation.push_back(
                {static_cast<int32_t>(s + 1), slot.head->take_late_punctuation(end_of_stream)});
        } else {
            update.late_punctuation = slot.head->take_late_punctuation(end_of_stream);
        }
    }
    update.new_token_ids = std::exchange(pending_token_ids_, {});
}

StreamingUpdate
MultiTalkerStreamRunner::advance() {
    if (broken_) {
        throw std::runtime_error(
            "MultiTalkerStreamRunner: stream invalidated after partial chunk commit; call reset()");
    }
    StreamingUpdate update;
    if (finalized_)
        return update;

    const int n_mels = model_->fe_config().n_mels;
    const size_t audio_end = audio_base_ + audio_buf_.size();
    const int64_t i_start = total_mel_frames_produced_;
    std::vector<float> new_mel;
    const int n = produce_new_mel_frames(model_->fe(), audio_buf_, audio_base_, i_start, new_mel);
    if (n > 0) {
        mel_buf_.insert(mel_buf_.end(), new_mel.begin(), new_mel.end());
        total_mel_frames_produced_ = i_start + n;
    }
    if (vad_) {
        if (audio_end > audio_fed_to_vad_) {
            const float* new_audio = audio_buf_.data() + (audio_fed_to_vad_ - audio_base_);
            const size_t n_new = audio_end - audio_fed_to_vad_;
            vad_->observe_audio(new_audio, n_new);
            audio_fed_to_vad_ = audio_end;
        }
        // Mask only frames whose VadMasker::decide_masked() forward neighbourhood
        // [g, g + max_scan()] is already committed in SileroVad (or all real frames
        // once finalize() has flushed the final partial VAD window).
        mask_pending_mel(mask_ready_mel_frames());
    }

    const int T_enc = enc_cfg_.cache_chunk_frames;
    const bool force_pending = !finalizing_ && force_eou_target_frames_ >= 0;
    while ((!force_pending || total_frames_emitted_ < force_eou_target_frames_) &&
           static_cast<int>((mel_buf_.size() - mel_offset_) / n_mels) >= next_chunk_mel_frames() &&
           diar_ready_for_frame(total_frames_emitted_ + T_enc)) {
        if (masker_ && !finalizing_) {
            const int64_t buf_frames =
                static_cast<int64_t>(mel_buf_.size() / static_cast<size_t>(n_mels));
            const int64_t buf_start_frame = total_mel_frames_produced_ - buf_frames;
            const int64_t chunk_end_frame =
                buf_start_frame + static_cast<int64_t>(mel_offset_ / static_cast<size_t>(n_mels)) +
                next_chunk_mel_frames();
            if (chunk_end_frame > mask_ready_mel_frames())
                break;
        }
        process_one_chunk();
        if ((!force_pending || total_frames_emitted_ >= force_eou_target_frames_) &&
            poll_endpoint(update)) {
            break;
        }
    }
    // Hold a pending forced endpoint until every complete chunk buffered at the
    // force request has committed (e.g. while waiting for diarizer probabilities
    // or VAD look-ahead). If no more audio arrives, finalize() drains those
    // chunks at end-of-stream. Immediate finalization is preserved when nothing
    // is blocked (total_frames_emitted_ >= force_eou_target_frames_).
    const bool force_blocked = force_pending && total_frames_emitted_ < force_eou_target_frames_;
    if (!update.is_final && !force_blocked)
        poll_endpoint(update);
    if (!update.is_final)
        fill_merged_output(update, /*is_final=*/false);
    const auto decoded_samples = std::min<int64_t>(
        enc_cfg_.cache_decoded_mel_frames(total_frames_emitted_) * model_->fe().hop_length(),
        static_cast<int64_t>(audio_end));
    update.audio_processed_sec =
        static_cast<float>(decoded_samples) / static_cast<float>(model_->fe_config().sample_rate);
    bound_update_words(update, real_frame_limit());
    trim_buffers();
    return update;
}

StreamingUpdate
MultiTalkerStreamRunner::finalize() {
    if (broken_) {
        throw std::runtime_error(
            "MultiTalkerStreamRunner: stream invalidated after partial chunk commit; call reset()");
    }
    StreamingUpdate update;
    if (finalized_) {
        fill_merged_output(update, /*is_final=*/true);
        update.audio_processed_sec = static_cast<float>(audio_base_ + audio_buf_.size()) /
                                     static_cast<float>(model_->fe_config().sample_rate);
        bound_update_words(update, real_frame_limit());
        return update;
    }
    if (!tail_padding_added_) {
        finalizing_ = true;
        if (diar_) {
            try {
                diar_->finish();
            }
            catch (...) {
                // DiarStream::finish() is one-shot. A failed flush cannot be resumed.
                broken_ = true;
                throw;
            }
        }

        if (vad_) {
            const size_t audio_end = audio_base_ + audio_buf_.size();
            if (audio_end > audio_fed_to_vad_) {
                vad_->observe_audio(
                    audio_buf_.data() + (audio_fed_to_vad_ - audio_base_),
                    audio_end - audio_fed_to_vad_);
                audio_fed_to_vad_ = audio_end;
            }
            vad_->flush_timeline();
        }

        advance();

        const int n_mels = model_->fe_config().n_mels;
        const int sub = enc_cfg_.subsampling_factor;
        const int R = enc_cfg_.cache_right_ctx;
        const int chunk_size_mel = pre_encode_cache_size_ + sub * (1 + R);
        const int shift_size_mel = sub * (1 + R - cache_drop_size_);
        const size_t buffered = (mel_buf_.size() - mel_offset_) / n_mels;
        if (buffered > 0) {
            const size_t flush_pad_frames = static_cast<size_t>(chunk_size_mel + shift_size_mel);
            mel_buf_.resize(mel_buf_.size() + flush_pad_frames * static_cast<size_t>(n_mels), 0.0f);
        }
        tail_padding_added_ = true;
    }
    if (!tail_flushed_) {
        const int n_mels = model_->fe_config().n_mels;
        while (static_cast<int>((mel_buf_.size() - mel_offset_) / n_mels) >=
               next_chunk_mel_frames()) {
            process_one_chunk();
        }
        tail_flushed_ = true;
    }

    for (int s = 0; s < num_speakers_; ++s) {
        auto& slot = slots_[static_cast<size_t>(s)];
        if (slot.allocated && slot.head) {
            if (fail_head_finalize_once_slot_ == s) {
                fail_head_finalize_once_slot_ = -1;
                throw std::bad_alloc();
            }
            slot.head->finalize();
        }
    }
    fill_merged_output(update, /*is_final=*/true);
    update.audio_processed_sec = static_cast<float>(audio_base_ + audio_buf_.size()) /
                                 static_cast<float>(model_->fe_config().sample_rate);
    bound_update_words(update, real_frame_limit());
    take_pending_output(update, /*end_of_stream=*/true);
    finalized_ = true;
    return update;
}

void
MultiTalkerStreamRunner::reset() {
    audio_buf_.clear();
    audio_base_ = 0;
    mel_buf_.clear();
    mel_offset_ = 0;
    total_mel_frames_produced_ = 0;
    mel_masked_until_ = 0;
    chunks_processed_ = 0;
    chunks_skipped_silence_ = 0;
    total_frames_emitted_ = 0;
    finalized_ = false;
    finalizing_ = false;
    tail_padding_added_ = false;
    tail_flushed_ = false;
    first_chunk_ = true;
    broken_ = false;
    fail_head_finalize_once_slot_ = -1;
    captured_masked_mel_.clear();
    pending_token_ids_.clear();
    detected_languages_.clear();
    if (vad_)
        vad_->reset();
    audio_fed_to_vad_ = 0;
    if (endpointer_)
        endpointer_->reset();
    force_eou_target_frames_ = -1;
    vad_scan_frame_ = 0;
    vad_speech_seen_frame_ = -1;
    if (diar_) {
        diar_->reset();
        diar_->hold_frames_from(0);
    }
    for (auto& slot : slots_) {
        if (slot.allocated) {
            if (slot.cache_state.valid())
                model_->reset_cache_state(slot.cache_state);
            slot.cache_filled_frames = 0;
            std::fill(slot.attn_mask.begin(), slot.attn_mask.end(), 0.0f);
            if (slot.head)
                slot.head->reset();
            slot.all_tokens.clear();
            slot.transcript.clear();
        }
    }
}

void
MultiTalkerStreamRunner::compact_mel_buffer() {
    if (mel_offset_ == 0)
        return;
    mel_buf_.erase(mel_buf_.begin(), mel_buf_.begin() + mel_offset_);
    mel_offset_ = 0;
}

void
MultiTalkerStreamRunner::trim_buffers() {
    compact_mel_buffer();
    const int hop = model_->fe().hop_length();
    const int n_fft = model_->fe_config().n_fft;
    const int64_t fe_from = total_mel_frames_produced_ * hop - n_fft / 2;
    size_t keep_from = (fe_from > 0) ? static_cast<size_t>(fe_from) : 0;
    if (vad_)
        keep_from = std::min(keep_from, audio_fed_to_vad_);
    if (keep_from > audio_base_) {
        audio_buf_.erase(audio_buf_.begin(), audio_buf_.begin() + (keep_from - audio_base_));
        audio_base_ = keep_from;
    }
    if (vad_) {
        const int64_t margin = std::max<int64_t>(256, masker_ ? 2 * masker_->max_scan() : 0);
        const int64_t decoded_mel = enc_cfg_.cache_decoded_mel_frames(total_frames_emitted_);
        const int64_t g = decoded_mel - margin;
        if (g > 0)
            vad_->discard_timeline_before(g);
    }
}

}  // namespace nemo_speech::asr
