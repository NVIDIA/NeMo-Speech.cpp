// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Per-stream audio buffering, encoder execution, and head decoding.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "aosc_state.h"
#include "decoder.h"
#include "fastconformer.h"
#include "fe.h"
#include "model.h"
#include "parameter_parser.h"
#include "runtime.h"
#include "types.h"
#include "vad_endpointer.h"
#include "vad_masker.h"

namespace nemo_speech::asr {

struct RecognizerConfig;
class DiarModel;
class DiarStream;

// Defined in flashlight_decoder.h; non-flashlight builds hold it null.
struct FlashlightResources;

// Runtime latency/throughput policy, independent of model identity.
struct StreamingConfig {
    static constexpr int kAutoRightContext = -2;
    float chunk_size = 0.16f;         // seconds (CTC buffered window)
    float ctc_left_padding = 1.92f;   // seconds
    float ctc_right_padding = 1.92f;  // seconds
    // A trained cache-aware right-context mode in encoder frames.
    // kAutoRightContext (-2) selects 13 for multitalker models and 1 otherwise;
    // -1 uses the value stored in the model.
    int rnnt_right_context = kAutoRightContext;
    int resolved_rnnt_right_context(bool is_multitalker) const {
        if (rnnt_right_context == kAutoRightContext)
            return is_multitalker ? 13 : 1;
        return rnnt_right_context;
    }
    void Register(common::ParameterParser& p) {
        p.Register("chunk_size", &chunk_size, "CTC buffered chunk size (s)", {"--chunk-sec"});
        p.Register(
            "ctc_left_padding", &ctc_left_padding, "CTC left context padding (s)",
            {"--left-pad-sec"});
        p.Register(
            "ctc_right_padding", &ctc_right_padding, "CTC right context padding (s)",
            {"--right-pad-sec"});
        p.Register(
            "rnnt_right_context", &rnnt_right_context,
            "RNNT cache-aware right context (encoder frames; -1 = model default)");
    }
};

// Snapshot returned by step() and finalize().
struct StreamingUpdate {
    // Tokens emitted by this call, in stream order.
    std::vector<int> new_token_ids;
    // Full transcript after this update.
    std::string transcript_so_far;
    // Per-word time spans (global encoder frames), populated when requested
    // explicitly or required for diarization. Scoped per utterance: a
    // mid-stream EOU final carries that utterance's words, then the buffer restarts.
    std::vector<WordTiming> words;
    // Additional final hypotheses, best-first and excluding the top result.
    std::vector<Hypothesis> extra_alternatives;
    bool is_final = false;
    // Mean token posterior for greedy CTC; 1.0 when the decoder has no posterior.
    float confidence = 1.0f;
    // Decoded progress in seconds: audio whose output this or an earlier call
    // returned, excluding unconsumed lookahead. finalize() reports all audio fed.
    float audio_processed_sec = 0.0f;
    // Punctuation for the previous final (Decoder::take_late_punctuation);
    // not part of this update's text.
    std::string late_punctuation;
    std::vector<SpeakerPunctuation> speaker_punctuation;
};

// Runner methods are single-threaded. Independent runners may execute
// concurrently; compatible work is batched below this layer and indexed state
// rows keep streams isolated.
class AsrRunner {
   public:
    virtual ~AsrRunner() = default;

    // Feed mono float32 audio at the model's sample rate.
    virtual void feed_audio(const float* samples, size_t n_samples) = 0;

    // Advance: process any chunks that are ready, return the new tokens.
    // Empty result means no chunk was ready (need more audio).
    virtual StreamingUpdate step() = 0;

    // No more audio is coming. Flush the tail and return the final result.
    virtual StreamingUpdate finalize() = 0;

    // Reset for a fresh utterance (same model, same runner).
    virtual void reset() = 0;

    // Set the language-ID prompt slot for prompt-conditioned multilingual
    // models (nemotron-3.5). No-op for non-prompt runners. -1 = no prompt.
    virtual void set_prompt_index(int /*prompt_index*/) {}

    // Language codes detected from model language-ID tags. Empty for
    // non-prompt models.
    virtual std::vector<std::string> detected_languages() const { return {}; }

    // Per-request options (word timestamps, boosting, ...). Call once after
    // construction, before feed_audio. Default no-op.
    virtual void set_request_options(const AsrRequestOptions& /*opts*/) {}

    // Finalize the current utterance on the next step, then continue the stream.
    // This works even when endpointing is disabled. Default no-op.
    virtual void force_eou() {}

    // True when this runner natively populates WordTiming::speaker_tag (e.g.
    // MultiTalkerStreamRunner with diarization), so RecognitionStream skips
    // post-hoc DiarStream word retagging.
    virtual bool emits_speaker_tags() const { return false; }
};

// Buffered streaming over a non-cache-aware encoder.
//
// Each encoder pass sees [left_pad | chunk | right_pad] seconds of audio
// (RecognizerConfig::streaming), emits CTC output only for the center chunk.
// Latency ~ chunk_size + ctc_right_padding. The decoder, VAD masker, and
// endpointer are read from the same RecognizerConfig - there is no separate
// per-runner config to keep in sync.
class BufferedStreamRunner final : public AsrRunner {
   public:
    // `flashlight` shares the prebuilt KenLM and lexicon trie across streams.
    // When null, the decoder builds its own resources.
    explicit BufferedStreamRunner(
        CtcModel* model, const RecognizerConfig& cfg,
        std::shared_ptr<const FlashlightResources> flashlight = nullptr,
        std::shared_ptr<SileroVadModel> vad_model = nullptr);

    void feed_audio(const float* samples, size_t n_samples) override;
    StreamingUpdate step() override;
    StreamingUpdate finalize() override;
    void reset() override;
    void set_request_options(const AsrRequestOptions& opts) override;
    void force_eou() override;

   private:
    StreamingUpdate process_window(size_t win_start, size_t win_end, bool is_last);
    // Encoder frames covering real audio; word spans are bounded to it.
    int64_t real_frame_limit() const;

    // Poll the endpointer on the decode clock (now = emit cursor; last speech
    // = VAD bits over decoded frames, or the decoder's last_emit_frame).
    // Called after each processed window so silence gaps interior to one feed
    // still fire. On EOU it runs the shared fire_eou and returns true; the
    // step loop breaks so the next utterance's windows decode on the next
    // step() call.
    bool poll_endpoint(StreamingUpdate& update);

    // Drop audio/mel/timeline prefixes nothing can read again (left context,
    // un-melled FE tail, and un-observed VAD audio are kept). Bounds per-stream
    // memory on endless streams; global indices (emit_start_, frame cursors)
    // are unaffected - only the storage base moves.
    void trim_buffers();

    // Extend mel_buf_ with raw log-mel for any audio frames newly available in
    // audio_buf_. Consecutive windows overlap ~96%, so without this each step
    // would recompute the whole window's mel; here only the new frames are
    // computed and appended. Windows slice from here in both the plain and
    // VAD-masking paths (masking mutates the slice copy, never the cache).
    void ensure_mel_cache();

    CtcModel* model_;
    std::unique_ptr<Decoder> head_;
    // Non-owning alias into head_ when the compact device-argmax CTC path is
    // active. Null for Flashlight, which requires full log probabilities.
    GreedyCtcDecoder* greedy_ctc_ = nullptr;
    AsrRequestOptions opts_;
    int64_t enc_frame_samples_ = 1;  // subsampling_factor * FE hop (for frame_offset)

    // Streaming chunk geometry - derived from chunk_sec/* and sample_rate at ctor.
    int sample_rate_;
    size_t chunk_samples_;
    size_t left_samples_;
    size_t right_samples_;
    int left_out_frames_;
    int chunk_out_frames_;

    // Optional Silero VAD (per-stream; null unless masking or VAD-driven
    // endpointing needs it). Owns the speech/silence timeline; observed once
    // per step and shared by the masker + endpointer (no double inference).
    std::unique_ptr<SileroVad> vad_;
    // Optional masker (null unless mask_enable). Borrows vad_; masks silence
    // mel frames in raw log-mel space before normalize + the encoder.
    std::unique_ptr<VadMasker> vad_masker_;
    size_t audio_fed_to_vad_ = 0;  // GLOBAL sample count already fed to vad_

    // Always constructed so force_eou() works when threshold endpointing is off.
    std::unique_ptr<VadEndpointer> endpointer_;
    // VAD-driven EOU scan state: next global mel frame to scan, and the last
    // speech mel frame seen at or before the decode cursor.
    int64_t vad_scan_frame_ = 0;
    int64_t vad_speech_seen_frame_ = -1;

    // audio_buf_ and mel_buf_ are sliding stores: audio_base_ and
    // mel_base_frame_ are the GLOBAL sample/mel-frame index of element 0, so
    // all cursors (emit_start_, window bounds, frame indices) stay global and
    // trim_buffers() only moves the storage base.
    std::vector<float> audio_buf_;
    size_t audio_base_ = 0;
    // Global raw log-mel cache (frame-major: n_mels inner, frames outer) and
    // the count of frames computed so far. Windows slice their frames from
    // here, optionally VAD-mask the slice copy, then apply per_feature
    // normalization before the encoder. The cache itself always stays raw.
    std::vector<float> mel_buf_;
    int64_t mel_base_frame_ = 0;
    int64_t total_mel_frames_produced_ = 0;
    size_t emit_start_;
    std::vector<int> all_tokens_;
    std::string transcript_;
    bool finalized_;
    // True once finalize() begins, so its internal drain step() doesn't fire EOU.
    bool finalizing_ = false;
};

// Unary/full-utterance path. Unlike BufferedStreamRunner/CacheStreamRunner it
// performs one non-cache-aware encoder pass over the entire recording. This is
// the full-utterance path for every head; streaming uses the buffered CTC or
// cache-aware transducer runners.
class OfflineRunner final : public AsrRunner {
   public:
    OfflineRunner(
        AsrModel* model, const RecognizerConfig& cfg,
        std::shared_ptr<const FlashlightResources> flashlight = nullptr);

    void feed_audio(const float* samples, size_t n_samples) override;
    StreamingUpdate step() override { return {}; }
    StreamingUpdate finalize() override;
    void reset() override;
    void set_prompt_index(int prompt_index) override { prompt_index_ = prompt_index; }
    std::vector<std::string> detected_languages() const override { return detected_languages_; }
    void set_request_options(const AsrRequestOptions& opts) override { opts_ = opts; }
    void force_eou() override {}

   private:
    void pad_audio_to_bucket_();
    size_t max_offline_samples_() const;
    size_t snap_to_quiet_(size_t target, size_t search_span) const;
    std::vector<std::pair<size_t, size_t>> offline_segments_() const;

    AsrModel* model_;
    DecoderConfig decoder_cfg_;
    std::unique_ptr<Decoder> ctc_decoder_;
    AsrRequestOptions opts_;
    std::vector<float> audio_;
    int prompt_index_ = -1;
    size_t bucket_samples_ = 0;  // BatchingConfig::offline_bucket_ms in samples; 0 = off
    bool finalized_ = false;
    std::vector<std::string> detected_languages_;
};

bool exceeds_offline_position_limit(const AsrModel& model, size_t n_samples, int input_sample_rate);

// Drives first/steady-state encoder shapes (each producing chunk_enc_frames)
// with per-layer K/V/conv caches threaded across chunks in a
// device-resident indexed cache row. Audio is buffered until at least one chunk's
// worth of mel frames is ready; each step uploads mel + a small validity mask
// and downloads only the joint-projected encoder output.
//
// The right-context value selects one of the model's trained latency modes;
// -1 uses its stored default. Mel-frame geometry is fixed by the model.
class CacheStreamRunner final : public AsrRunner {
   public:
    // Borrows shared model resources and owns a per-stream encoder cache row.
    explicit CacheStreamRunner(
        RnntModel* model, const RecognizerConfig& cfg,
        std::shared_ptr<SileroVadModel> vad_model = nullptr);

    ~CacheStreamRunner() override;

    void feed_audio(const float* samples, size_t n_samples) override;
    StreamingUpdate step() override;
    StreamingUpdate finalize() override;
    void reset() override;
    void set_prompt_index(int prompt_index) override { prompt_index_ = prompt_index; }
    std::vector<std::string> detected_languages() const override { return detected_languages_; }
    void set_request_options(const AsrRequestOptions& opts) override;
    void force_eou() override;

    // Diagnostic accessor: copy out the prompt-conditioned joint encoder
    // projection from the most recent chunk. Returns the number of frames.
    // Layout is column-major (joint_dim, T_out).
    int take_encoder_frames(std::vector<float>& out, int& T_out, int& d_model);

    int chunks_processed() const { return chunks_processed_; }
    int cache_filled_frames() const { return cache_filled_frames_; }
    RnntDecodeStats rnnt_decode_stats() const;

   private:
    int next_chunk_mel_frames() const;
    // Encoder frames covering real mel frames, excluding the EOS flush pad.
    int64_t real_frame_limit() const;
    void process_one_chunk();
    void upload_attn_mask();
    void zero_caches();
    // Poll the endpointer on the decode clock (now = encoder frames emitted;
    // last speech = VAD bits over decoded mel frames, or the decoder's
    // last_speech_frame). EOU publishes the utterance without changing acoustic
    // or predictor state. A forced EOU waits for all currently decodable chunks.
    // The chunk loop breaks when this returns true.
    bool poll_endpoint(StreamingUpdate& update, bool after_chunk);
    // Drop the audio prefix that FE and VAD have both consumed.
    void trim_buffers();
    void compact_mel_buffer();

    RnntModel* model_ = nullptr;
    AsrRequestOptions opts_;
    // GGUF-pinned cache-aware mel-frame geometry. These are NeMo's
    // CacheAwareStreamingConfig chunk_size / shift_size in mel frames
    // (setup_streaming_params, conformer_encoder.py):
    //   first_chunk_mel = 1 + subsampling_factor*R
    //   subsequent_chunk_mel = pre_encode_cache_size + subsampling_factor*(1 + R)
    //   shift_size_mel = subsampling_factor*(1 + R - cache_drop_size)
    // These values are fixed by the model.
    int pre_encode_cache_size_ = 9;  // overlap, mel frames
    int cache_drop_size_ = 0;        // 0 for chunked_limited

    // Language-ID prompt slot for prompt-conditioned multilingual models
    // (nemotron-3.5), set per-stream from the request's language_code via
    // set_prompt_index(). -1 = no prompt fusion. Passed to encode_cache_aware.
    int prompt_index_ = -1;
    // Language codes stripped from transcript tags and exposed in results.
    std::vector<std::string> detected_languages_;

    // Cache-aware encoder shape copied from the model at construction.
    EncoderConfig enc_cfg_;

    // Optional Silero VAD (per-stream; null unless masking or VAD-driven
    // endpointing needs it). Owns the speech/silence timeline, observed once
    // per step and shared by the masker + endpointer (no double inference).
    std::unique_ptr<SileroVad> vad_;
    // Optional masker (null unless mask_enable). Borrows vad_; zeros silence
    // mel frames at the FE→mel hand-off in step().
    std::unique_ptr<VadMasker> vad_masker_;
    // GLOBAL sample count already fed to vad_.
    size_t audio_fed_to_vad_ = 0;

    // Always constructed so force_eou() works with threshold endpointing off. Polled
    // after each chunk; on fire the runner emits is_final and resets
    // per-utterance output state, preserving encoder and predictor context.
    std::unique_ptr<VadEndpointer> endpointer_;
    bool force_eou_pending_ = false;
    // VAD-driven EOU scan state: next global mel frame to scan, and the last
    // speech mel frame seen at or before the decode cursor.
    int64_t vad_scan_frame_ = 0;
    int64_t vad_speech_seen_frame_ = -1;

    // audio_buf_ is a sliding store: audio_base_ is the
    // GLOBAL sample index of element 0 (trim_buffers drops consumed prefix).
    std::vector<float> audio_buf_;
    size_t audio_base_ = 0;
    std::vector<float> mel_buf_;  // (n_mels, T) flat, frame-major
    size_t mel_offset_ = 0;
    // Total number of mel frames produced from audio_buf_ across all step()
    // calls (monotonic). NB: mel_buf_ also gets frames *consumed* from the
    // front each chunk, so its current size is smaller than this counter.
    int64_t total_mel_frames_produced_ = 0;

    // Per-stream K/V/conv cache, device-resident. Allocated lazily on first
    // encode (and re-allocated fresh on reset) via AsrModel::make_cache_state().
    // The encoder graph binds these buffers per run and updates them in-graph -
    // no host<->device copies, no cross-stream hand-off.
    CacheAwareEncoder::State cache_state_;
    // attn_mask is still a per-call Input (it grows with cache_filled_frames_), so
    // it lives host-side and is uploaded every chunk.
    std::vector<float> attn_mask_;

    int cache_filled_frames_ = 0;
    int chunks_processed_ = 0;
    int64_t total_frames_emitted_ = 0;
    bool finalized_ = false;
    // True once finalize() begins, so its internal drain step() doesn't fire EOU.
    bool finalizing_ = false;
    // Reset at an encoder-state boundary, independently of the absolute stream
    // frame clock. The first chunk has no pre-encoder overlap to discard.
    bool first_chunk_ = true;

    // Encoder output from most recent chunk (column-major (d_model, T_out)).
    std::vector<float> last_enc_out_;
    int last_enc_T_ = 0;

    // RNNT head (null for CTC or when constructed via model_path ctor).
    // Runs the greedy emit loop on the encoder output of each chunk; per-stream
    // LSTM state lives inside it.
    std::unique_ptr<Decoder> head_;
    std::vector<int> all_tokens_;
    std::string transcript_;
    // Tokens emitted during the most recent step()/finalize() call.
    std::vector<int> last_step_new_tokens_;
};

// Multi-speaker cache-aware streaming runner for nvidia/multitalker-parakeet-*.
// Shares one MelSpectrogramExtractor and drives an optional raw-prob Sortformer
// DiarStream alongside up to `num_speakers` (4) lazily allocated speaker slots.
// Each active speaker owns an isolated CacheAwareEncoder::State and RNNT
// decoder; all active speakers in a chunk execute in one batched encoder run.
class MultiTalkerStreamRunner final : public AsrRunner {
   public:
    MultiTalkerStreamRunner(
        RnntModel* model, const RecognizerConfig& cfg, DiarModel* diar_model = nullptr,
        std::shared_ptr<SileroVadModel> shared_vad = nullptr);
    ~MultiTalkerStreamRunner() override;

    void feed_audio(const float* samples, size_t n_samples) override;
    StreamingUpdate step() override;
    StreamingUpdate finalize() override;
    void reset() override;
    void set_prompt_index(int prompt_index) override { prompt_index_ = prompt_index; }
    std::vector<std::string> detected_languages() const override { return detected_languages_; }
    void set_request_options(const AsrRequestOptions& opts) override;
    void force_eou() override;
    bool emits_speaker_tags() const override;

    // Diagnostic / test accessors.
    int chunks_processed() const { return chunks_processed_; }
    int chunks_skipped_silence() const { return chunks_skipped_silence_; }
    int slot_cache_filled_frames(int slot) const;
    bool slot_allocated(int slot) const;
    const std::vector<float>& mel_buffer() const { return mel_buf_; }
    int64_t mel_masked_until() const { return mel_masked_until_; }
    // Test hook: throw std::bad_alloc once before flushing `slot`'s decoder head
    // inside finalize() to simulate a trailing-word allocation failure.
    void set_fail_head_finalize_once(int slot) { fail_head_finalize_once_slot_ = slot; }
    // Diagnostic hook: record every real mel frame immediately after masking.
    void set_capture_masked_mel(bool enable) {
        capture_masked_mel_ = enable;
        captured_masked_mel_.clear();
    }
    const std::vector<float>& captured_masked_mel() const { return captured_masked_mel_; }
    // Inject precomputed per-frame speaker probabilities [n_frames * num_speakers]
    // for deterministic unit tests without a Sortformer checkpoint.
    void set_external_diar_probs(
        std::vector<float> probs, int num_speakers, double frame_sec = 0.08);
    // Test hook: limit how many external diarizer frames are considered committed
    // (< 0 = unbounded / all frames ready), simulating Sortformer look-ahead lag.
    void set_external_diar_committed_frames(int64_t n_frames) {
        external_diar_committed_frames_ = n_frames;
    }

   private:
    struct SpeakerSlot {
        bool allocated = false;
        CacheAwareEncoder::State cache_state;
        int cache_filled_frames = 0;
        std::vector<float> attn_mask;
        std::unique_ptr<RnntGreedyDecoder> head;
        std::vector<int> all_tokens;
        std::string transcript;
    };

    int next_chunk_mel_frames() const;
    int64_t count_complete_chunks(int64_t buffered) const;
    int64_t real_frame_limit() const;
    int64_t asr_to_diar_frame_floor(int64_t asr_frame) const;
    int64_t asr_to_diar_frame_ceil(int64_t asr_frame) const;
    bool diar_ready_for_frame(int64_t end_frame) const;
    float diar_prob(int64_t frame, int speaker) const;
    void ensure_slot(int speaker);
    int64_t mask_ready_mel_frames() const;
    void mask_pending_mel(int64_t up_to_frame);
    void process_one_chunk();
    StreamingUpdate advance();
    void take_pending_output(StreamingUpdate& update, bool end_of_stream);
    bool poll_endpoint(StreamingUpdate& update);
    void fill_merged_output(StreamingUpdate& update, bool is_final);
    void compact_mel_buffer();
    void trim_buffers();

    RnntModel* model_ = nullptr;
    DiarModel* diar_model_ = nullptr;
    DecoderConfig decoder_cfg_;
    AsrRequestOptions opts_;
    EncoderConfig enc_cfg_;
    DiarGeometry diar_geo_;
    double asr_frame_sec_ = 0.08;
    double diar_frame_sec_ = 0.08;
    int pre_encode_cache_size_ = 9;
    int cache_drop_size_ = 0;
    int prompt_index_ = -1;
    int num_speakers_ = 4;

    // Optional raw-prob Sortformer stream (created when diarization is requested).
    std::unique_ptr<DiarStream> diar_;
    // Optional externally injected diarization timeline for unit tests.
    bool use_external_diar_ = false;
    std::vector<float> external_diar_probs_;
    int external_diar_speakers_ = 0;
    int64_t external_diar_committed_frames_ = -1;

    // Optional VAD + endpointer stack (shared with CacheStreamRunner).
    std::unique_ptr<SileroVad> vad_;
    std::unique_ptr<VadMasker> masker_;
    std::unique_ptr<VadEndpointer> endpointer_;
    size_t audio_fed_to_vad_ = 0;
    int64_t vad_scan_frame_ = 0;
    int64_t vad_speech_seen_frame_ = -1;
    int64_t force_eou_target_frames_ = -1;
    int fail_head_finalize_once_slot_ = -1;
    bool capture_masked_mel_ = false;
    std::vector<float> captured_masked_mel_;

    std::vector<SpeakerSlot> slots_;
    std::vector<std::string> detected_languages_;

    std::vector<float> audio_buf_;
    size_t audio_base_ = 0;
    std::vector<float> mel_buf_;
    size_t mel_offset_ = 0;
    int64_t total_mel_frames_produced_ = 0;
    int64_t mel_masked_until_ = 0;

    int chunks_processed_ = 0;
    int chunks_skipped_silence_ = 0;
    int64_t total_frames_emitted_ = 0;
    bool finalized_ = false;
    bool finalizing_ = false;
    bool tail_padding_added_ = false;
    bool tail_flushed_ = false;
    bool first_chunk_ = true;
    bool broken_ = false;
    // Committed chunks may precede a failed step; deliver their deltas on retry.
    std::vector<int> pending_token_ids_;
};

}  // namespace nemo_speech::asr
