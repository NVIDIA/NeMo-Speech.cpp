// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Standalone streaming diarization pipeline: audio in -> per-frame speaker
// probabilities at the model's native cadence (80 ms for v2, 10 ms for v3)
// plus word/segment-level speaker attribution.
//
// The diarizer owns a model-specific mel frontend, slides an
// [lc | chunk | rc] window, and carries AOSC state between chunks. It can run
// independently or as an ASR sidecar.
//
// One SortformerModel (Session) can back many DiarStream instances; compute
// serializes on the BackendManager mutex.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "aosc_state.h"
#include "fe.h"
#include "parameter_parser.h"
#include "sortformer_model.h"

namespace nemo_speech::asr {

// Recognizer-level diarization config.
struct DiarConfig {
    std::string model_path;  // empty = diarization not available
    // Named geometry preset (see DiarGeometry). With neither a preset nor
    // individual overrides, the runtime selects the model-specific default.
    // When set it REPLACES the individual geometry keys below
    // (mixing a preset with individual overrides is not supported).
    std::string preset;
    DiarGeometry geometry;

    DiarGeometry resolved_geometry() const {
        return preset.empty() ? geometry : DiarGeometry::preset(preset);
    }

    void Register(common::ParameterParser& p) {
        p.Register("model_path", &model_path, "Sortformer diarizer GGUF path", {"--diar-model"});
        p.Register(
            "preset", &preset,
            "diarizer geometry preset (streaming | offline | v3-streaming | v3-offline); "
            "overrides the individual geometry keys",
            {"--diar-preset"});
        p.Register(
            "chunk", &geometry.chunk_len, "diarizer chunk length (coarse 80ms frames)",
            {"--diar-chunk"});
        p.Register(
            "right_context", &geometry.chunk_right_context,
            "diarizer chunk right context (coarse 80ms frames)", {"--diar-rc"});
        p.Register(
            "left_context", &geometry.chunk_left_context,
            "diarizer chunk left context (coarse 80ms frames)", {"--diar-lc"});
        p.Register("fifo", &geometry.fifo_len, "diarizer FIFO length (frames)", {"--diar-fifo"});
        p.Register(
            "spkcache", &geometry.spkcache_len, "diarizer speaker cache length (frames)",
            {"--diar-spkcache"});
        p.Register(
            "update_period", &geometry.spkcache_update_period,
            "diarizer speaker cache update period (frames)", {"--diar-update-period"});
    }
};

// Shared, stream-independent resources: the model Session + its FE config.
class DiarModel {
   public:
    DiarModel(
        ggml_runtime::BackendManager& bm, const std::string& gguf_path,
        const BatchingConfig& batching = {});

    SortformerModel& model() { return model_; }
    MelSpectrogramExtractor& fe() { return fe_; }
    const SortformerModelConfig& cfg() const { return model_.cfg(); }
    BatchMetrics batch_metrics() const { return model_.batch_metrics(); }
    DiarGeometry resolved_geometry(const DiarGeometry& requested) const;

    // Full offline diarization: one forward pass over the whole file with
    // full self-attention and NO streaming state (NeMo streaming_mode=False;
    // the per-chunk graph with empty spkcache/fifo is exactly that forward).
    // Returns per-frame speaker probabilities, (n_frames x n_spk) frame-major,
    // one frame per model output step. Bounded by the position table: audio longer than
    // pos_emb_max_len encoder frames (5000 = ~6.6 min) throws - use
    // DiarStream for long-form.
    std::vector<float> diarize_offline(const float* audio, size_t n_samples, int64_t* n_frames);

   private:
    SortformerModel model_;
    MelSpecConfig fe_cfg_;
    MelSpectrogramExtractor fe_;
};

// Per-speaker segmentation parameters, NeMo ts_vad_post_processing semantics
// (pyannote binarize): onset/offset hysteresis -> pad segment edges -> fill
// gaps < min_duration_off -> drop segments < min_duration_on. Defaults are
// NeMo's tuned values for this checkpoint
// (post_processing/diar_streaming_sortformer_4spk-v2_callhome-part1.yaml).
// NOTE: dataset-sensitive - callhome-like conversational audio scores well
// with these; clean read speech wants lower onset + larger pads.
struct DiarSegmentationCfg {
    float onset = 0.641f;
    float offset = 0.561f;
    double pad_onset = 0.229;
    double pad_offset = 0.079;
    double min_duration_on = 0.511;
    double min_duration_off = 0.296;
};

// Per-speaker segmentation of a frame-probability timeline; shared by the
// streaming (DiarStream::segments) and offline (diarize_offline) paths.
struct DiarSegment {
    double t0, t1;
    int speaker;
};
std::vector<DiarSegment> diar_segments_from_probs(
    const float* probs, int64_t n_frames, int n_spk, double sec_per_frame,
    const DiarSegmentationCfg& cfg);

// Consume stable probabilities once, carrying hysteresis and the last
// mergeable turn per speaker across cuts. A query operates on a snapshot so
// changing the tail thresholds never mutates an earlier or a future query.
class DiarSegmentHistory {
   public:
    DiarSegmentHistory(int speakers, double frame_seconds)
        : speakers_(speakers), frame_seconds_(frame_seconds) {}

    int64_t frames() const { return frames_; }
    void compact(std::vector<float>& probs, int64_t before_frame, int64_t retain_frames);
    std::vector<DiarSegment> segments(
        const float* tail, int64_t tail_frames, const DiarSegmentationCfg& cfg) const;

   private:
    struct Turn {
        bool active = false;
        double start = -1, end = 0, minimum = 0;
    };
    void advance(const float* probs, int64_t count, const DiarSegmentationCfg& cfg);
    void emit(int speaker, double end);

    std::vector<Turn> speakers_;
    double frame_seconds_;
    int64_t frames_ = 0;
    std::vector<DiarSegment> closed_;
};

// Drops the first `dead` elements of `buf`, but only once they are at least as
// many as the elements after them, so trimming after every chunk costs
// amortized O(1) moves per element. Returns whether it erased.
template <typename T>
bool
compact_front(std::vector<T>& buf, size_t dead) {
    if (dead < buf.size() - dead)
        return false;
    buf.erase(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(dead));
    return true;
}

// Per-stream streaming state + timeline.
class DiarStream {
   public:
    DiarStream(DiarModel& model, const DiarGeometry& geometry);

    // Feed 16 kHz mono samples; runs any chunks whose right context is
    // covered. Call finish() once at end-of-stream to flush the tail.
    void feed_audio(const float* samples, size_t n_samples);
    void finish();
    void reset();

    // Label arrived audio toward target_frame using a temporary state copy.
    // Preserve the full right context; the next complete chunk replaces this
    // preview without changing the persistent cache or chunk boundaries.
    // target_frame and the public timeline use the model's native cadence.
    void flush_available(int64_t target_frame);

    // Total emitted native-cadence frames (monotonic; includes frames whose raw
    // probabilities were compacted away, see below).
    int64_t n_frames() const {
        return history_.frames() + static_cast<int64_t>(probs_.size()) / n_spk_;
    }
    // Frames before this frontier cannot be revised. V2 additionally excludes
    // its birth-gate history; V3 uses native probabilities with no birth gate.
    int64_t stable_frames() const;
    // Retained per-frame speaker probabilities, frame-major, covering frames
    // [frame_probs_base(), n_frames()). For streams below the compaction
    // horizon frame_probs_base() is 0 and this is the whole timeline.
    const std::vector<float>& frame_probs() const { return probs_; }
    int64_t frame_probs_base() const { return history_.frames(); }
    double seconds_per_frame() const { return sec_per_frame_; }

    // Above the trigger, fold stable, unheld frames into speaker turns
    // using default thresholds. Sustained speech needs no silence gap.
    // Defaults retain roughly 10 minutes after a 20-minute trigger.
    void set_compaction(int64_t trigger_frames, int64_t retain_frames);
    // Compaction never drops frames at or after `frame`. A caller that tags
    // words only once their result is final holds the first frame it may
    // still tag, so those words read raw probabilities instead of the clamped
    // first retained frame. Unset (the default), only the retain window
    // limits the cut. reset() rewinds a set hold to frame 0.
    void hold_frames_from(int64_t frame) { hold_from_ = frame; }

    // Speaker id (0-based) for a [start, end) frame range: mean probability
    // over the range, argmax. Frames beyond the emitted timeline use the last
    // emitted frame (riva's extrapolation for words past the diarized
    // frontier). Returns -1 when nothing has been emitted yet.
    int speaker_for_frames(int64_t start_frame, int64_t end_frame) const;
    // Same, for a time range in seconds.
    int speaker_for_time(double t0, double t1) const;
    // Word attribution is onset-anchored because late punctuation emissions
    // can extend transducer word spans into the next speaker's turn.
    int speaker_for_word_time(double t0, double t1) const;

    using Segment = DiarSegment;
    std::vector<Segment> segments(const DiarSegmentationCfg& cfg = DiarSegmentationCfg()) const;

   private:
    // Forced non-final chunks are previews only; only full chunks and the
    // final flush advance persistent model/feature state.
    bool run_one_chunk(bool force, bool final_flush);
    void run_ready_chunks(bool end_of_stream);
    void ensure_mel();
    void maybe_compact();

    DiarModel& m_;
    DiarGeometry geo_;
    int n_spk_;
    int sub_;  // mel frames per encoder frame
    double sec_per_frame_;
    int word_anchor_frames_;

    AoscState state_;
    ChannelBirthGate birth_gate_;
    std::vector<float> audio_buf_;
    size_t audio_base_ = 0;  // global sample index of audio_buf_[0]
    std::vector<float> mel_buf_;
    int64_t mel_base_ = 0;  // global mel frame index of mel_buf_[0]
    // Global mel frames produced so far - derived, so it cannot desync from
    // the buffer: mel_buf_ always holds frames [mel_base_, mel_produced()).
    int64_t mel_produced() const {
        return mel_base_ + static_cast<int64_t>(mel_buf_.size()) / n_mels_;
    }
    int n_mels_ = 0;
    int64_t mel_consumed_ = 0;        // mel frames consumed = start of the next chunk
    int64_t provisional_frames_ = 0;  // native-cadence tail replaced on replay
    bool finished_ = false;

    std::vector<float> probs_;  // retained timeline tail (see frame_probs_base)
    DiarSegmentHistory history_;
    // Initialized to ~20 min trigger / ~10 min retained at native cadence.
    int64_t compact_trigger_frames_ = 0;
    int64_t compact_retain_frames_ = 0;
    int64_t hold_from_ = std::numeric_limits<int64_t>::max();
};

}  // namespace nemo_speech::asr
