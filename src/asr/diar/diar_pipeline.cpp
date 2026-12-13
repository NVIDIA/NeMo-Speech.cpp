// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "diar_pipeline.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>


using namespace nemo_speech::asr;

static MelSpecConfig
make_fe_cfg(const SortformerModelConfig& c) {
    MelSpecConfig fe;
    fe.sample_rate = c.sample_rate;
    fe.n_fft = c.n_fft;
    fe.n_mels = c.n_mels;
    fe.window_size = c.window_size;
    fe.window_stride = c.window_stride;
    fe.preemph = c.preemph;
    fe.log_zero_guard = c.log_zero_guard;
    // NeMo torch.stft parity (see MelSpecConfig): centered window, symmetric
    // hann. The ASR models keep the legacy placement they were validated with.
    fe.stft_center_window = true;
    fe.hann_periodic = false;
    return fe;
}

DiarModel::DiarModel(
    ggml_runtime::BackendManager& bm, const std::string& gguf_path, const BatchingConfig& batching)
    : model_(bm, gguf_path, batching), fe_cfg_(make_fe_cfg(model_.cfg())),
      fe_(fe_cfg_, /*bm=*/nullptr) {  // CPU FFT path, same choice as AsrModel
    const int n_bins = fe_cfg_.n_fft / 2 + 1;
    fe_.set_mel_basis(model_.mel_basis().data(), fe_cfg_.n_mels, n_bins);
}

DiarGeometry
DiarModel::resolved_geometry(const DiarGeometry& requested) const {
    return requested.resolved(cfg().is_v3());
}

std::vector<float>
DiarModel::diarize_offline(const float* audio, size_t n_samples, int64_t* n_frames) {
    // NeMo's offline path (streaming_mode=False, process_signal) peak-
    // normalizes the waveform before FE: x * 1/(max(x) + eps), eps=1e-3.
    // The streaming path does NOT - this is offline-only.
    float peak = n_samples ? audio[0] : 0.f;
    for (size_t i = 1; i < n_samples; i++) peak = std::max(peak, audio[i]);
    const float gain = 1.0f / (peak + 1e-3f);
    std::vector<float> scaled(n_samples);
    for (size_t i = 0; i < n_samples; i++) scaled[i] = audio[i] * gain;

    // Whole-file mel in one FE call (reflect-left at stream start; the FE
    // zero-pads the right edge internally, NeMo pad_mode="constant").
    std::vector<float> mel;
    int t_mel = 0;
    fe_.compute(scaled.data(), n_samples, mel, t_mel, /*reflect_left=*/true, /*normalize=*/false);

    const int t_enc = model_.subsampled_len(t_mel);
    const int max_enc = model_.cfg().encoder.pos_emb_max_len;
    if (t_enc > max_enc) {
        throw std::invalid_argument(
            "diarize_offline: " + std::to_string(t_enc) +
            " encoder frames exceeds the model position limit (" + std::to_string(max_enc) +
            " = ~" + std::to_string(max_enc * 8 / 100 / 60) +
            " min); use DiarStream for long-form audio");
    }

    // One forward with empty spkcache/fifo == NeMo streaming_mode=False.
    auto out = model_.run_chunk(mel.data(), t_mel, nullptr, 0, nullptr, 0);
    if (model_.cfg().is_v3()) {
        const int valid = static_cast<int>(
            std::ceil(t_mel / static_cast<double>(model_.cfg().output_subsampling_factor)));
        out.native_preds.resize(
            static_cast<size_t>(std::min(valid, out.native_total_frames)) *
            model_.cfg().num_speakers);
        if (n_frames)
            *n_frames = static_cast<int64_t>(out.native_preds.size()) / model_.cfg().num_speakers;
        return std::move(out.native_preds);
    }
    if (n_frames)
        *n_frames = out.total_frames;
    return std::move(out.preds);
}

DiarStream::DiarStream(DiarModel& model, const DiarGeometry& geometry)
    : m_(model), geo_(model.resolved_geometry(geometry)), n_spk_(model.cfg().num_speakers),
      sub_(model.cfg().encoder.subsampling_factor),
      sec_per_frame_(model.cfg().seconds_per_output_frame()),
      word_anchor_frames_(model.cfg().word_anchor_frames()),
      state_(
          geo_, model.cfg().scoring, n_spk_, model.cfg().encoder.d_model,
          model.model().learnable_silence_embedding()),
      birth_gate_(n_spk_), history_(n_spk_, sec_per_frame_) {
    n_mels_ = m_.fe().n_mels();
    compact_trigger_frames_ = static_cast<int64_t>(std::ceil(20.0 * 60.0 / sec_per_frame_));
    compact_retain_frames_ = static_cast<int64_t>(std::ceil(10.0 * 60.0 / sec_per_frame_));
    geo_.validate(
        n_spk_, model.cfg().scoring.sil_frames_per_spk, model.cfg().encoder.pos_emb_max_len);
}

void
DiarStream::reset() {
    state_ = AoscState(
        geo_, m_.cfg().scoring, n_spk_, m_.cfg().encoder.d_model,
        m_.model().learnable_silence_embedding());
    birth_gate_.reset();
    audio_buf_.clear();
    audio_base_ = 0;
    mel_buf_.clear();
    mel_base_ = 0;
    mel_consumed_ = 0;
    provisional_frames_ = 0;
    finished_ = false;
    probs_.clear();
    history_ = DiarSegmentHistory(n_spk_, sec_per_frame_);
    if (hold_from_ != std::numeric_limits<int64_t>::max())
        hold_from_ = 0;
}

void
DiarStream::ensure_mel() {
    std::vector<float> new_mel;
    const int n = produce_new_mel_frames(m_.fe(), audio_buf_, audio_base_, mel_produced(), new_mel);
    if (n > 0)
        mel_buf_.insert(mel_buf_.end(), new_mel.begin(), new_mel.end());
}

void
DiarStream::feed_audio(const float* samples, size_t n_samples) {
    // Trailing push after finish() is a silent no-op, matching the ASR
    // runners' post-finalize contract (a capture thread racing the stop path
    // must not turn into a mode-dependent stream error).
    if (finished_)
        return;
    audio_buf_.insert(audio_buf_.end(), samples, samples + n_samples);
    ensure_mel();
    run_ready_chunks(/*end_of_stream=*/false);
}

void
DiarStream::finish() {
    if (finished_)
        return;
    finished_ = true;
    // Release the tail frames the streaming FE held back (their windows run
    // past the last real sample). NeMo's torch.stft(center=True,
    // pad_mode="constant") pads the right edge with zeros AFTER pre-emphasis;
    // our FE pre-emphasizes whatever we append, so plain zeros would leak a
    // -preemph*x[N-1] impulse into the first pad sample. Append a geometric
    // decay tail x[N-1]*a^(k+1) instead: y[k] = a^(k+1)*x[N-1] -
    // a*a^k*x[N-1] = 0, i.e. the post-preemphasis pad is exactly zero,
    // matching NeMo's tail frames bit-for-bit (a=0 degenerates to zeros).
    const int half = m_.fe().n_fft() / 2;
    if (!audio_buf_.empty() || audio_base_ > 0) {
        const float a = m_.cfg().preemph;
        float tail = audio_buf_.empty() ? 0.f : audio_buf_.back();
        for (int k = 0; k < half; k++) {
            tail *= a;
            audio_buf_.push_back(tail);
        }
        ensure_mel();
    }
    run_ready_chunks(/*end_of_stream=*/true);
}

// Chunk scheduler, the streaming counterpart of NeMo's streaming_feat_loader:
// the next chunk covers mel [mel_consumed_, mel_consumed_ + hop) plus lc/rc
// context, clamped at stream edges. Forced on-demand chunks are temporary
// predictions; they must not alter the persistent 80 ms-grid chunk schedule.
bool
DiarStream::run_one_chunk(bool force, bool final_flush) {
    const int hop_mel = geo_.chunk_len * sub_;
    const int lc_mel_max = geo_.chunk_left_context * sub_;
    const int rc_mel_max = geo_.chunk_right_context * sub_;

    const int64_t stt = mel_consumed_;
    int64_t end = stt + hop_mel;
    const bool provisional = force && !final_flush;
    if (!force) {
        // Run only when the full window incl. right context is covered.
        if (end + rc_mel_max > mel_produced())
            return false;
    } else if (final_flush) {
        end = std::min(end, mel_produced());
        if (end <= stt)
            return false;
    } else {
        if (mel_produced() - stt < rc_mel_max + sub_)
            return false;
        end = std::min(end, mel_produced() - rc_mel_max);
        end = stt + ((end - stt) / sub_) * sub_;
        if (end <= stt)
            return false;
    }
    const int64_t lc_mel = std::min<int64_t>(lc_mel_max, stt);
    const int64_t rc_mel =
        provisional ? rc_mel_max : std::min<int64_t>(rc_mel_max, mel_produced() - end);
    const int64_t w0 = stt - lc_mel;
    const int t_mel = static_cast<int>(end + rc_mel - w0);
    if (t_mel <= 0)
        return false;

    if (w0 < mel_base_)
        throw std::runtime_error("DiarStream: mel window trimmed too aggressively");
    const float* mel = mel_buf_.data() + (w0 - mel_base_) * m_.fe().n_mels();

    std::optional<AoscState> preview_state;
    if (provisional)
        preview_state.emplace(state_);
    auto& run_state = preview_state ? *preview_state : state_;
    auto out = m_.model().run_chunk(
        mel, t_mel, run_state.spkcache_frames() ? run_state.spkcache().data() : nullptr,
        run_state.spkcache_frames(), run_state.fifo_frames() ? run_state.fifo().data() : nullptr,
        run_state.fifo_frames());

    const int lc_enc = static_cast<int>(std::lround(lc_mel / static_cast<double>(sub_)));
    const int rc_enc = static_cast<int>(std::ceil(rc_mel / static_cast<double>(sub_)));
    auto emitted =
        run_state.update(out.chunk_embs.data(), out.chunk_frames, out.preds.data(), lc_enc, rc_enc);
    if (m_.cfg().is_v3()) {
        const int native_factor = m_.cfg().upsample_factor;
        const int state_frames = out.total_frames - out.chunk_frames;
        const int native_offset = (state_frames + lc_enc) * native_factor;
        const int native_count = static_cast<int>(
            std::ceil((end - stt) / static_cast<double>(m_.cfg().output_subsampling_factor)));
        if (native_offset < 0 || native_count < 0 ||
            native_offset + native_count > out.native_total_frames) {
            throw std::runtime_error("DiarStream: invalid v3 high-resolution output slice");
        }
        const auto begin = out.native_preds.begin() + static_cast<size_t>(native_offset) * n_spk_;
        // V3's streaming Sortformer state already preserves speaker identity
        // across chunks.  The V2 birth heuristic can reject a real V3
        // channel during a continuous handoff and fold it into an established
        // speaker, permanently merging the two speakers.  Keep the native V3
        // channel probabilities exactly as NeMo emits them.
        emitted.assign(begin, begin + static_cast<size_t>(native_count) * n_spk_);
    }
    if (emitted.empty())
        return false;

    const size_t preview_values = static_cast<size_t>(provisional_frames_) * n_spk_;
    if (preview_values > probs_.size())
        throw std::runtime_error("DiarStream: inconsistent provisional probability tail");
    probs_.resize(probs_.size() - preview_values);
    provisional_frames_ = 0;
    if (m_.cfg().is_v3()) {
        probs_.insert(probs_.end(), emitted.begin(), emitted.end());
    } else if (provisional) {
        ChannelBirthGate preview_gate = birth_gate_;
        std::vector<float> preview_probs;
        preview_gate.append(emitted, preview_probs);
        probs_.insert(probs_.end(), preview_probs.begin(), preview_probs.end());
    } else {
        // V2 can transiently redraw channels and still needs the legacy gate.
        birth_gate_.append(emitted, probs_);
    }
    if (provisional) {
        provisional_frames_ = static_cast<int64_t>(emitted.size()) / n_spk_;
        return true;
    }
    maybe_compact();
    mel_consumed_ = end;

    // Trim consumed buffers. The next window starts at mel_consumed_ -
    // lc_mel_max; its first FE sample sits n_fft/2 before that frame's hop
    // position. compact_front erases lazily, so a whole-file push costs
    // amortized O(N) moves instead of one full-buffer memmove per chunk. The
    // buffers keep holding [base, produced), so every index below stays valid.
    const int64_t keep_mel = std::max<int64_t>(mel_consumed_ - lc_mel_max, 0);
    if (keep_mel > mel_base_ &&
        compact_front(mel_buf_, static_cast<size_t>(keep_mel - mel_base_) * m_.fe().n_mels()))
        mel_base_ = keep_mel;
    const int64_t keep_sample =
        std::max<int64_t>(keep_mel * m_.fe().hop_length() - m_.fe().n_fft() / 2, 0);
    if (keep_sample > static_cast<int64_t>(audio_base_) &&
        compact_front(audio_buf_, static_cast<size_t>(keep_sample) - audio_base_))
        audio_base_ = static_cast<size_t>(keep_sample);
    return true;
}

void
DiarStream::run_ready_chunks(bool end_of_stream) {
    while (run_one_chunk(/*force=*/end_of_stream, /*final_flush=*/end_of_stream)) {
    }
}

void
DiarStream::flush_available(int64_t target_frame) {
    if (!finished_ && n_frames() < target_frame)
        run_one_chunk(/*force=*/true, /*final_flush=*/false);
}

int64_t
DiarStream::stable_frames() const {
    if (finished_)
        return n_frames();
    const int64_t committed = std::max<int64_t>(0, n_frames() - provisional_frames_);
    if (m_.cfg().is_v3())
        return committed;
    return std::clamp<int64_t>(birth_gate_.settled_frames(), 0, committed);
}

int
DiarStream::speaker_for_frames(int64_t start_frame, int64_t end_frame) const {
    const int64_t n = n_frames();
    if (n == 0 || probs_.empty())
        return -1;
    // riva extrapolates words past the diarized frontier with the last frame;
    // symmetrically, ranges before the retained window clamp to its first
    // frame. Callers that tag late hold their frames (hold_frames_from), so
    // the clamp only affects ranges nobody held.
    start_frame = std::min(std::max<int64_t>(start_frame, frame_probs_base()), n - 1);
    end_frame = std::max(start_frame + 1, std::min(end_frame, n));
    std::vector<double> mean(n_spk_, 0.0);
    for (int64_t f = start_frame; f < end_frame; f++)
        for (int s = 0; s < n_spk_; s++) mean[s] += probs_[(f - frame_probs_base()) * n_spk_ + s];
    int best = 0;
    for (int s = 1; s < n_spk_; s++)
        if (mean[s] > mean[best])
            best = s;
    return best;
}

int
DiarStream::speaker_for_time(double t0, double t1) const {
    const int64_t f0 = static_cast<int64_t>(t0 / sec_per_frame_);
    const int64_t f1 = static_cast<int64_t>(std::ceil(t1 / sec_per_frame_));
    return speaker_for_frames(f0, f1);
}

int
DiarStream::speaker_for_word_time(double t0, double t1) const {
    const int64_t f0 = static_cast<int64_t>(t0 / sec_per_frame_);
    const int64_t f1 = static_cast<int64_t>(std::ceil(t1 / sec_per_frame_));
    return speaker_for_frames(f0, std::min(f1, f0 + word_anchor_frames_));
}

std::vector<DiarSegment>
nemo_speech::asr::diar_segments_from_probs(
    const float* probs, int64_t n_frames, int n_spk, double sec_per_frame,
    const DiarSegmentationCfg& cfg) {
    return DiarSegmentHistory(n_spk, sec_per_frame).segments(probs, n_frames, cfg);
}

void
DiarSegmentHistory::emit(int speaker, double end) {
    const auto& turn = speakers_[speaker];
    if (turn.start >= 0 && end - turn.start >= turn.minimum)
        closed_.push_back({turn.start, end, speaker});
}

void
DiarSegmentHistory::advance(const float* probs, int64_t count, const DiarSegmentationCfg& cfg) {
    const int n_spk = static_cast<int>(speakers_.size());
    for (int s = 0; s < n_spk; ++s) {
        auto& turn = speakers_[s];
        for (int64_t f = 0; f < count; ++f) {
            const float p = probs[f * n_spk + s];
            if (!turn.active && p > cfg.onset) {
                const double start = std::max(0., (frames_ + f) * frame_seconds_ - cfg.pad_onset);
                // A closed turn stays pending until the next onset rules out
                // merging across a short gap. Filter duration after merging.
                if (turn.start < 0 || start - turn.end >= cfg.min_duration_off) {
                    emit(s, turn.end);
                    turn = {true, start, 0., cfg.min_duration_on};
                } else {
                    turn.active = true;
                }
            } else if (turn.active && p < cfg.offset) {
                turn.active = false;
                turn.end = std::max(turn.end, (frames_ + f) * frame_seconds_ + cfg.pad_offset);
            }
        }
    }
    frames_ += count;
}

void
DiarSegmentHistory::compact(
    std::vector<float>& probs, int64_t before_frame, int64_t retain_frames) {
    const int64_t retained = static_cast<int64_t>(probs.size() / speakers_.size());
    const int64_t drop = std::min(before_frame - frames_, retained - retain_frames);
    if (drop <= 0)
        return;
    advance(probs.data(), drop, {});
    probs.erase(probs.begin(), probs.begin() + drop * speakers_.size());
}

std::vector<DiarSegment>
DiarSegmentHistory::segments(
    const float* tail, int64_t tail_frames, const DiarSegmentationCfg& cfg) const {
    auto snapshot = *this;
    snapshot.advance(tail, tail_frames, cfg);
    const double total = snapshot.frames_ * frame_seconds_;
    for (int s = 0; s < static_cast<int>(speakers_.size()); ++s) {
        const auto& turn = snapshot.speakers_[s];
        snapshot.emit(s, turn.active ? total : std::min(turn.end, total));
    }
    auto& out = snapshot.closed_;
    std::sort(out.begin(), out.end(), [](const DiarSegment& a, const DiarSegment& b) {
        return a.t0 < b.t0;
    });
    return std::move(snapshot.closed_);
}

std::vector<DiarStream::Segment>
DiarStream::segments(const DiarSegmentationCfg& cfg) const {
    return history_.segments(probs_.data(), n_frames() - frame_probs_base(), cfg);
}

void
DiarStream::set_compaction(int64_t trigger_frames, int64_t retain_frames) {
    if (retain_frames <= 0 || trigger_frames <= retain_frames)
        throw std::invalid_argument("compaction: need trigger_frames > retain_frames > 0");
    compact_trigger_frames_ = trigger_frames;
    compact_retain_frames_ = retain_frames;
}

void
DiarStream::maybe_compact() {
    const int64_t retained = static_cast<int64_t>(probs_.size()) / n_spk_;
    if (retained <= compact_trigger_frames_)
        return;
    // A V2 birth may relabel recent frames even while draining several
    // chunks at EOS. Keep those frames and every untagged ASR word intact.
    const int64_t stable = m_.cfg().is_v3() ? n_frames() : birth_gate_.settled_frames();
    history_.compact(probs_, std::min(stable, hold_from_), compact_retain_frames_);
}
