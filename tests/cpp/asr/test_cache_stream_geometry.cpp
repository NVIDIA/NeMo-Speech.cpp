// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// No arguments: model-independent causal first/steady-state shape checks.
// Optional: MODEL.gguf [--gpu N] exercises actual streaming, reset and EOF,
// plus word coordinates and end-of-stream word bounds on the repository's JFK sample.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml.h"
#include "gguf.h"
#include "recognizer.h"

using namespace nemo_speech::asr;

static void
require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

static void
check_shapes() {
    for (int right : {0, 1, 3, 6, 13}) {
        const auto cfg = make_cache_aware_config(EncoderConfig{}, right);
        const int first = 1 + 8 * right;
        const int steady = 9 + 8 * (1 + right);
        require(cfg.cache_first_chunk_mel_frames() == first, "wrong first mel length");
        require(cfg.subsample_time_length(first) == 1 + right, "first chunk needs no drop");
        require(
            cfg.subsample_time_length(steady) - cfg.cache_drop_extra == 1 + right,
            "steady chunk must drop only the overlap");
        require(cfg.cache_decoded_mel_frames(0) == 0, "empty stream has a nonzero decode clock");
        require(cfg.cache_decoded_mel_frames(1) == 1, "first encoder frame must end at mel zero");
        for (int chunks : {1, 2, 100}) {
            const int64_t emitted = static_cast<int64_t>(chunks) * (1 + right);
            const int64_t consumed = first + static_cast<int64_t>(chunks - 1) * 8 * (1 + right);
            require(cfg.cache_decoded_mel_frames(emitted) == consumed, "VAD decode clock is ahead");
        }
    }

    // R13: 14 emitted frames cover 105 real mel frames, not 112. At a 10ms
    // hop, the old clock would fire an 800ms endpoint after only 730ms silence.
    const auto cfg = make_cache_aware_config(EncoderConfig{}, 13);
    VadEndpointer endpoint(VadEndpointerCfg{true, true, 800.0f});
    require(!endpoint.poll(320.0, 320.0), "speech must not immediately endpoint");
    require(
        !endpoint.poll(cfg.cache_decoded_mel_frames(14) * 10.0, 320.0),
        "VAD endpoint fired on the old 70ms-ahead clock");
    require(
        endpoint.poll(cfg.cache_decoded_mel_frames(15) * 10.0, 320.0),
        "VAD endpoint did not fire after decoded silence reached the threshold");
}

// Speaker attribution places encoder frame f at the centre of its receptive
// field. Derive that field by walking the k=3/stride-2 stages: stage output j
// reads input [2j - pad_left, 2j - pad_left + 2].
static void
check_frame_centers() {
    for (int sub : {2, 4, 8}) {
        for (auto context : {ConvContext::Causal, ConvContext::Symmetric}) {
            EncoderConfig cfg;
            cfg.subsampling_factor = sub;
            cfg.conv_context = context;
            const int pad_left = context == ConvContext::Causal ? 2 : 1;
            for (int f : {0, 1, 13, 14, 1000}) {
                int lo = f, hi = f;
                for (int stage = sub; stage > 1; stage /= 2) {
                    lo = 2 * lo - pad_left;
                    hi = 2 * hi - pad_left + 2;
                }
                require(
                    lo + hi == 2 * (f * sub + cfg.frame_center_mel_offset()),
                    "frame centre offset disagrees with the receptive field");
                if (context == ConvContext::Causal)
                    require(hi == f * sub, "causal frame must end at mel f*sub");
            }
        }
    }
    // Nemotron 8x causal subsampling: frame f spans mel [8f-14, 8f], so word
    // times (f * 80 ms) sit 70 ms after the centre the diarizer compares with.
    const auto cfg = make_cache_aware_config(EncoderConfig{}, 13);
    require(cfg.frame_center_mel_offset() == -7, "Nemotron frame centre must be 7 mel early");
}

static void
same_encoder(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "encoder size differs from explicit reference chunk");
    float largest = 0.0f;
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "nonfinite encoder projection");
        largest = std::max(largest, std::fabs(a[i] - b[i]));
        sum += static_cast<double>(a[i] - b[i]) * (a[i] - b[i]);
    }
    if (largest > 1e-5f)
        std::fprintf(
            stderr, "encoder max abs error=%g RMS=%g\n", largest, std::sqrt(sum / a.size()));
    require(largest <= 1e-5f, "encoder differs from explicit first/history chunk");
}

static std::vector<float>
jfk_audio() {
    std::vector<float> audio;
    int rate = 0;
    require(
        read_wav_mono_16k(NEMO_SPEECH_TEST_FILES_DIR "/asr/wav/test/jfk.wav", audio, rate) &&
            rate == 16000,
        "cannot read test_files/asr/wav/test/jfk.wav");
    return audio;
}

// Runner words must sit on an independently derived coordinate: decode
// explicitly assembled chunks with a fresh decoder at absolute frame
// chunk * (R + 1). Packets match chunk boundaries, as in check_model.
static void
check_first_word_frame(const RecognizerConfig& cfg, RnntModel* model, int right) {
    const auto audio = jfk_audio();
    const auto enc = make_cache_aware_config(model->encoder_config(), right);
    const auto& fe = model->fe_config();
    const int hop = model->fe().hop_length();
    const int first_mel = 1 + enc.subsampling_factor * right;
    const int new_mel = enc.subsampling_factor * (1 + right);
    const int overlap = 9;
    const size_t first_samples = (first_mel - 1) * hop + fe.n_fft / 2;
    const size_t stride_samples = new_mel * hop;
    const int prompt = model->prompt_index_for_lang("auto");

    AsrRequestOptions opts;
    opts.enable_word_time_offsets = true;
    CacheStreamRunner runner(model, cfg);
    runner.set_prompt_index(prompt);
    runner.set_request_options(opts);
    auto reference = model->make_transducer_decoder();
    reference->set_compute_timestamps(true);
    auto state = model->make_cache_state();
    std::vector<float> all_mel;
    int consumed = 0, cached = 0;
    bool compared = false;
    for (int chunk = 0; !compared; ++chunk) {
        const size_t available = first_samples + chunk * stride_samples;
        require(available <= audio.size(), "no word in the JFK sample");
        const std::vector<float> prefix(audio.begin(), audio.begin() + available);
        std::vector<float> fresh_mel;
        produce_new_mel_frames(
            model->fe(), prefix, 0, static_cast<int64_t>(all_mel.size() / fe.n_mels), fresh_mel);
        all_mel.insert(all_mel.end(), fresh_mel.begin(), fresh_mel.end());
        const int lead = chunk == 0 ? 0 : overlap;
        const int frames = lead + (chunk == 0 ? first_mel : new_mel);
        std::vector<float> mel(static_cast<size_t>(frames) * fe.n_mels, 0.0f);
        for (int f = 0; f < frames; ++f)
            if (consumed - lead + f >= 0)
                std::copy_n(
                    all_mel.data() + static_cast<size_t>(consumed - lead + f) * fe.n_mels,
                    fe.n_mels, mel.data() + static_cast<size_t>(f) * fe.n_mels);
        std::vector<float> mask(enc.cache_left_ctx + enc.cache_chunk_frames, 0.0f);
        std::fill_n(mask.begin(), std::max(0, enc.cache_left_ctx - cached), -1e9f);
        std::vector<float> projected;
        int count = 0;
        model->encode_cache_aware(
            state, mel.data(), frames, mask.data(), static_cast<int>(mask.size()), projected, count,
            prompt, /*device_output=*/nullptr, /*is_first_chunk=*/(chunk == 0));
        require(count == right + 1, "wrong reference encoder frame count");
        reference->step(
            projected.data(), model->rnnt_config().joint_dim, count,
            static_cast<int64_t>(chunk) * (right + 1));
        consumed += chunk == 0 ? first_mel : new_mel;
        cached = std::min(enc.cache_left_ctx, cached + count);

        const size_t begin = chunk == 0 ? 0 : first_samples + (chunk - 1) * stride_samples;
        runner.feed_audio(audio.data() + begin, available - begin);
        const auto update = runner.step();
        require(runner.chunks_processed() == chunk + 1, "runner did not consume one chunk");
        const double decoded_sec = static_cast<double>(enc.cache_decoded_mel_frames(
                                       static_cast<int64_t>(chunk + 1) * (right + 1))) *
                                   hop / fe.sample_rate;
        require(
            std::fabs(update.audio_processed_sec - decoded_sec) < 1e-6,
            "audio_processed is not the decoded mel frontier");
        const auto& expected = reference->word_timings();
        require(update.words.size() == expected.size(), "runner and reference word counts differ");
        if (!expected.empty()) {
            require(
                update.words.front().word == expected.front().word &&
                    update.words.front().start_frame == expected.front().start_frame &&
                    update.words.front().end_frame == expected.front().end_frame,
                "first word is not at the independently derived emission frame");
            std::fprintf(
                stdout, "[PASS] R=%d first word '%s' at encoder frame %lld (chunk %d)\n", right,
                expected.front().word.c_str(), static_cast<long long>(expected.front().start_frame),
                chunk);
            compared = true;
        }
    }
}

// End-of-stream flush words must stay within the audio on every path that
// reaches the SDK (PR #46 report: 0.64 s of JFK at R13 timed "And" at 1.12 s).
static void
check_eof_word_times(const RecognizerConfig& cfg, int right) {
    const auto full = jfk_audio();
    const std::vector<float> audio(full.begin(), full.begin() + 10240);  // 0.64 s
    std::vector<float> audio_8k;                                         // the same audio at 8 kHz
    const std::vector<float>* inputs[] = {&audio, &audio_8k};
    for (size_t i = 0; i < audio.size(); i += 2) audio_8k.push_back(audio[i]);
    Recognizer recognizer(cfg);
    AsrRequestOptions opts;
    opts.enable_word_time_offsets = true;
    auto check_words = [&](const Result& result, int32_t limit_ms, const char* what) {
        require(!result.alternatives.empty(), what);
        int32_t previous = 0;
        for (const auto& word : result.alternatives.front().words) {
            if (!(word.start_time >= previous && word.start_time < word.end_time &&
                  word.end_time <= limit_ms)) {
                std::fprintf(
                    stderr, "%s: '%s' %d-%d ms, audio %d ms\n", what, word.word.c_str(),
                    word.start_time, word.end_time, limit_ms);
                throw std::runtime_error("word time outside the audio");
            }
            previous = word.start_time;
        }
        return result.alternatives.front().words.size();
    };
    size_t streamed_words = 0;
    size_t offline_words = 0;
    for (const auto* input : inputs) {
        const int rate = input == &audio ? 16000 : 8000;
        auto stream = recognizer.streaming_recognize(opts, "auto");
        stream->set_interim_words(true);
        for (size_t off = 0; off < input->size(); off += rate / 10) {
            stream->push(
                input->data() + off, std::min<size_t>(rate / 10, input->size() - off), rate);
            const int32_t pushed_ms = static_cast<int32_t>(
                std::min(input->size(), off + rate / 10) * 1000 / static_cast<size_t>(rate));
            while (auto result = stream->next()) {
                check_words(*result, pushed_ms, "interim/EOU word");
                require(result->audio_processed * 1000 <= pushed_ms, "progress past pushed audio");
                if (!result->is_final)
                    break;
            }
        }
        const auto final = stream->finish();
        const size_t words = check_words(final, 640, "end-of-stream word");
        require(std::fabs(final.audio_processed - 0.64f) < 1e-6f, "final progress is not 0.64 s");
        const size_t off_words = check_words(
            recognizer.recognize(input->data(), input->size(), opts, "auto", rate), 640,
            "offline word");
        if (rate == 16000) {
            streamed_words = words;
            offline_words = off_words;
        }
    }
    // At 0.64 s unpadded streaming must not lose words offline emits; at 0.72 s
    // (11520 samples, still a partial first chunk at R=13) it must emit the
    // tail word bounded within <= 720 ms.
    if (right == 13) {
        require(
            streamed_words >= offline_words,
            "end-of-stream flush lost a word that offline emits at 0.64 s");
        const std::vector<float> audio720(full.begin(), full.begin() + 11520);
        auto stream720 = recognizer.streaming_recognize(opts, "auto");
        for (size_t off = 0; off < audio720.size(); off += 1600) {
            stream720->push(
                audio720.data() + off, std::min<size_t>(1600, audio720.size() - off), 16000);
            while (auto result = stream720->next()) {
                if (!result->is_final)
                    break;
            }
        }
        const auto final720 = stream720->finish();
        const size_t w720 = check_words(final720, 720, "end-of-stream 0.72 s word");
        require(w720 > 0, "end-of-stream flush lost the tail word at 0.72 s");
    }
    std::fprintf(
        stdout, "[PASS] R=%d end-of-stream words within 0.64 s (%zu streamed, %zu offline)\n", right,
        streamed_words, offline_words);
}

static void
check_model(const std::string& path, int gpu, int right) {
    RecognizerConfig cfg;
    cfg.model.path = path;
    cfg.backend.gpu = gpu;
    cfg.streaming.rnnt_right_context = right;
    cfg.log_status = false;
    Recognizer recognizer(cfg);
    auto* model = dynamic_cast<RnntModel*>(recognizer.model());
    require(model != nullptr, "expected cache-aware RNNT model");
    const auto enc = make_cache_aware_config(model->encoder_config(), right);
    const auto& fe = model->fe_config();
    require(
        std::fabs(
            recognizer.enc_frame_center_offset_ms() -
            (1 - enc.subsampling_factor) * recognizer.ms_per_enc_frame() / enc.subsampling_factor) <
            1e-9,
        "word attribution must use the causal frame centre");
    const int first_mel = 1 + enc.subsampling_factor * right;
    const int new_mel = enc.subsampling_factor * (1 + right);
    const int overlap = 9;  // Existing runner policy, not inferred from subsampling.
    const int hop = model->fe().hop_length();
    const size_t first_samples = (first_mel - 1) * hop + fe.n_fft / 2;
    const size_t stride_samples = new_mel * hop;
    std::vector<float> audio(first_samples + 2 * stride_samples);
    for (size_t i = 0; i < audio.size(); ++i)
        audio[i] = 0.08f * std::sin(0.071f * i) + 0.03f * std::cos(0.019f * i);

    const int prompt = model->prompt_index_for_lang("auto");
    CacheStreamRunner runner(model, cfg);
    runner.set_prompt_index(prompt);
    runner.feed_audio(audio.data(), first_samples - 1);
    runner.step();
    require(runner.chunks_processed() == 0, "first chunk ran before its last stable mel frame");
    runner.feed_audio(audio.data() + first_samples - 1, 1);
    runner.step();
    require(
        runner.chunks_processed() == 1, "first chunk incorrectly waits for steady-state length");

    // Independent chunk assembly, including negative history for R=0. Use
    // another cache slot so runner buffer movement cannot affect the oracle.
    std::vector<float> all_mel;
    std::vector<float> initial_audio(audio.begin(), audio.begin() + first_samples - 1);
    produce_new_mel_frames(model->fe(), initial_audio, 0, 0, all_mel);
    auto state = model->make_cache_state();
    int consumed = 0;
    int cached = 0;
    std::vector<float> first_output;
    for (int step = 0; step < 3; ++step) {
        std::fprintf(stderr, "[check] R=%d chunk=%d\n", right, step);
        // Match the available audio frontier, not future audio: the first
        // reflected STFT frame of a minimal R=0 packet must use the same
        // boundary in the runner and in this chunk-assembly reference.
        const size_t available = first_samples + step * stride_samples;
        std::vector<float> prefix_audio(audio.begin(), audio.begin() + available);
        std::vector<float> new_features;
        produce_new_mel_frames(
            model->fe(), prefix_audio, 0, static_cast<int64_t>(all_mel.size() / fe.n_mels),
            new_features);
        all_mel.insert(all_mel.end(), new_features.begin(), new_features.end());
        const int prefix = step == 0 ? 0 : overlap;
        const int fresh = step == 0 ? first_mel : new_mel;
        const int frames = prefix + fresh;
        std::vector<float> chunk(static_cast<size_t>(frames) * fe.n_mels, 0.0f);
        for (int f = 0; f < frames; ++f) {
            const int source = consumed - prefix + f;
            if (source >= 0) {
                require(
                    static_cast<size_t>(source + 1) * fe.n_mels <= all_mel.size(),
                    "reference mel underrun");
                std::copy_n(
                    all_mel.data() + static_cast<size_t>(source) * fe.n_mels, fe.n_mels,
                    chunk.data() + static_cast<size_t>(f) * fe.n_mels);
            }
        }
        std::vector<float> mask(enc.cache_left_ctx + enc.cache_chunk_frames, 0.0f);
        std::fill_n(mask.begin(), std::max(0, enc.cache_left_ctx - cached), -1e9f);
        std::vector<float> expected;
        int expected_t = 0;
        model->encode_cache_aware(
            state, chunk.data(), frames, mask.data(), static_cast<int>(mask.size()), expected,
            expected_t, prompt, /*device_output=*/nullptr, /*is_first_chunk=*/(step == 0));
        require(expected_t == right + 1, "wrong reference encoder frame count");
        if (step > 0) {
            runner.feed_audio(
                audio.data() + first_samples + (step - 1) * stride_samples, stride_samples);
            runner.step();
        }
        std::vector<float> actual;
        int actual_t = 0, dim = 0;
        runner.take_encoder_frames(actual, actual_t, dim);
        require(actual_t == expected_t, "wrong runner encoder frame count");
        require(runner.chunks_processed() == step + 1, "wrong chunk consumption");
        const auto emitted = static_cast<int64_t>(runner.rnnt_decode_stats().encoder_frames);
        require(
            emitted == static_cast<int64_t>(step + 1) * (right + 1),
            "first/steady transition changed the absolute decoder frame offset");
        require(
            enc.cache_decoded_mel_frames(emitted) == consumed + fresh,
            "decoded frontier differs from independently assembled real Mel coverage");
        same_encoder(actual, expected);
        if (step == 0)
            first_output = actual;
        consumed += fresh;
        cached = std::min(enc.cache_left_ctx, cached + expected_t);
    }
    runner.reset();
    require(
        runner.rnnt_decode_stats().encoder_frames == 0,
        "new stream retained the previous decoder frame clock");
    // Preserve FE packet shapes as well: Metal FFT rounding can differ across
    // packet shapes independently of the encoder's chunk geometry.
    runner.feed_audio(audio.data(), first_samples - 1);
    runner.step();
    runner.feed_audio(audio.data() + first_samples - 1, 1);
    runner.step();
    require(runner.chunks_processed() == 1, "reset did not restore first-chunk geometry");
    std::vector<float> reset_output;
    int reset_t = 0, reset_dim = 0;
    runner.take_encoder_frames(reset_output, reset_t, reset_dim);
    same_encoder(first_output, reset_output);

    auto decode = [&](size_t size, size_t packet, bool drain) {
        runner.reset();
        std::vector<int> ids;
        for (size_t off = 0; off < size;) {
            const size_t count = std::min(packet, size - off);
            runner.feed_audio(audio.data() + off, count);
            off += count;
            if (drain) {
                const auto update = runner.step();
                ids.insert(ids.end(), update.new_token_ids.begin(), update.new_token_ids.end());
            }
        }
        const auto final = runner.finalize();
        ids.insert(ids.end(), final.new_token_ids.begin(), final.new_token_ids.end());
        require(final.is_final, "EOF not final");
        require(runner.finalize().new_token_ids.empty(), "EOF duplicated tokens");
        return ids;
    };
    for (size_t size :
         {size_t(0), size_t(1), size_t(159), first_samples - 1, first_samples, first_samples + 1,
          audio.size()}) {
        const auto expected = decode(size, audio.size(), false);
        require(decode(size, 1279, true) == expected, "odd packet EOF differs");
        require(decode(size, 1600, true) == expected, "100ms packet EOF differs");
    }
    // EOU publishes text without ending the acoustic stream. Preserve the
    // first chunk's cache and require steady-state geometry after the event.
    // Use identical FE packet shapes for the EOU and no-EOU controls: otherwise
    // Metal FFT rounding differences would test packetization, not the boundary.
    auto after_boundary = [&](bool force) {
        runner.reset();
        runner.feed_audio(audio.data(), first_samples - 1);
        runner.step();
        runner.feed_audio(audio.data() + first_samples - 1, 1);
        if (force)
            runner.force_eou();
        require(runner.step().is_final == force, "unexpected forced EOU result");
        require(runner.cache_filled_frames() == right + 1, "EOU changed encoder cache");
        const int before = runner.chunks_processed();
        require(before == 1, "EOU synthesized extra chunks");
        require(
            runner.rnnt_decode_stats().encoder_frames == static_cast<uint64_t>(right + 1),
            "EOU reset the absolute decoder clock after the first chunk");
        runner.feed_audio(audio.data() + first_samples, stride_samples - 1);
        runner.step();
        require(runner.chunks_processed() == before, "post-EOU reused first-chunk geometry");
        runner.feed_audio(audio.data() + first_samples + stride_samples - 1, 1);
        runner.step();
        require(runner.chunks_processed() == before + 1, "post-EOU steady chunk was not processed");
        require(
            runner.rnnt_decode_stats().encoder_frames == static_cast<uint64_t>(2 * (right + 1)),
            "post-EOU decoder clock did not retain the first chunk offset");
        std::vector<float> output;
        int count = 0, dim = 0;
        runner.take_encoder_frames(output, count, dim);
        return output;
    };
    const auto no_eou = after_boundary(false);
    same_encoder(no_eou, after_boundary(true));
    std::fprintf(stdout, "[PASS] R=%d first/history encoder, reset, EOF and EOU\n", right);
    check_first_word_frame(cfg, model, right);
    check_eof_word_times(cfg, right);
}

static std::string
write_synthetic_cache_rnnt_gguf(
    const std::filesystem::path& path, const char* normalize_mode, bool mask_invalid_frames,
    int offline_right_ctx) {
    constexpr int kDModel = 16;
    constexpr int kNLayers = 1;
    constexpr int kNHeads = 2;
    constexpr int kDFf = 32;
    constexpr int kConvK = 5;
    constexpr int kSubFactor = 8;
    constexpr int kSubCh = 4;
    constexpr int kFeatIn = 16;
    constexpr int kVocab = 8;
    constexpr int kBlank = 7;
    constexpr int kPredEmbed = 8;
    constexpr int kPredHidden = 8;
    constexpr int kPredLayers = 1;
    constexpr int kJointDim = 8;
    constexpr int kLeftCtx = 70;
    constexpr int kRightCtx = 13;

    // Causal 3-stage 2x subsampling on kFeatIn=16:
    // 16 -> 16/2+1=9 -> 9/2+1=5 -> 5/2+1=3
    constexpr int kSubOutFeat = 3;

    struct GgufDeleter {
        void operator()(gguf_context* c) const { gguf_free(c); }
    };
    struct GgmlDeleter {
        void operator()(ggml_context* c) const { ggml_free(c); }
    };
    std::unique_ptr<gguf_context, GgufDeleter> gctx(gguf_init_empty());
    ggml_init_params ip = {/*mem_size=*/16 << 20, /*mem_buffer=*/nullptr, /*no_alloc=*/false};
    std::unique_ptr<ggml_context, GgmlDeleter> ctx(ggml_init(ip));

    gguf_set_val_str(gctx.get(), "general.architecture", "asr");
    gguf_set_val_str(gctx.get(), "general.name", "synthetic-cache-rnnt");
    gguf_set_val_str(gctx.get(), "asr.head_type", "rnnt");

    gguf_set_val_u32(gctx.get(), "asr.encoder.d_model", kDModel);
    gguf_set_val_u32(gctx.get(), "asr.encoder.n_layers", kNLayers);
    gguf_set_val_u32(gctx.get(), "asr.encoder.n_heads", kNHeads);
    gguf_set_val_u32(gctx.get(), "asr.encoder.d_ff", kDFf);
    gguf_set_val_u32(gctx.get(), "asr.encoder.conv_kernel_size", kConvK);
    gguf_set_val_u32(gctx.get(), "asr.encoder.subsampling_factor", kSubFactor);
    gguf_set_val_u32(gctx.get(), "asr.encoder.subsampling_conv_channels", kSubCh);
    gguf_set_val_u32(gctx.get(), "asr.encoder.feat_in", kFeatIn);
    gguf_set_val_u32(gctx.get(), "asr.encoder.pos_emb_max_len", 512);
    gguf_set_val_bool(gctx.get(), "asr.encoder.xscaling", true);
    gguf_set_val_bool(gctx.get(), "asr.encoder.use_bias", true);
    gguf_set_val_str(gctx.get(), "asr.encoder.conv_norm", "layer_norm");
    gguf_set_val_str(gctx.get(), "asr.encoder.conv_context", "causal");
    gguf_set_val_str(gctx.get(), "asr.encoder.att_context_style", "chunked_limited");
    gguf_set_val_bool(gctx.get(), "asr.encoder.cache_supported", true);
    gguf_set_val_u32(gctx.get(), "asr.encoder.train_left_ctx", kLeftCtx);
    gguf_set_val_u32(gctx.get(), "asr.encoder.train_right_ctx", kRightCtx);
    gguf_set_val_i32(gctx.get(), "asr.encoder.offline_left_ctx", kLeftCtx);
    gguf_set_val_i32(gctx.get(), "asr.encoder.offline_right_ctx", offline_right_ctx);

    gguf_set_val_u32(gctx.get(), "asr.rnnt.vocab_size", kVocab);
    gguf_set_val_u32(gctx.get(), "asr.rnnt.blank_id", kBlank);
    gguf_set_val_u32(gctx.get(), "asr.rnnt.pred_embed_dim", kPredEmbed);
    gguf_set_val_u32(gctx.get(), "asr.rnnt.pred_hidden", kPredHidden);
    gguf_set_val_u32(gctx.get(), "asr.rnnt.pred_num_layers", kPredLayers);
    gguf_set_val_u32(gctx.get(), "asr.rnnt.joint_dim", kJointDim);
    gguf_set_val_u32(gctx.get(), "asr.rnnt.max_symbols_per_step", 4);

    gguf_set_val_u32(gctx.get(), "asr.preprocessor.sample_rate", 16000);
    gguf_set_val_f32(gctx.get(), "asr.preprocessor.window_size", 0.025f);
    gguf_set_val_f32(gctx.get(), "asr.preprocessor.window_stride", 0.01f);
    gguf_set_val_u32(gctx.get(), "asr.preprocessor.n_fft", 512);
    gguf_set_val_u32(gctx.get(), "asr.preprocessor.features", kFeatIn);
    gguf_set_val_f32(gctx.get(), "asr.preprocessor.preemph", 0.97f);
    gguf_set_val_str(gctx.get(), "asr.preprocessor.normalize", normalize_mode);
    gguf_set_val_bool(gctx.get(), "asr.preprocessor.stft_center_window", true);
    gguf_set_val_bool(gctx.get(), "asr.preprocessor.hann_periodic", false);
    gguf_set_val_bool(gctx.get(), "asr.preprocessor.mask_invalid_frames", mask_invalid_frames);

    const char* vocab_items[kVocab] = {"a", "b", "c", "d", "e", "f", "g", "<blk>"};
    gguf_set_arr_str(gctx.get(), "asr.tokenizer.vocab", vocab_items, kVocab);

    std::mt19937 rng(424242u);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);

    auto add_tensor = [&](const std::string& name, ggml_type type,
                          std::initializer_list<int64_t> dims, bool ones = false) {
        std::vector<int64_t> d(dims);
        ggml_tensor* t = nullptr;
        if (d.size() == 1)
            t = ggml_new_tensor_1d(ctx.get(), type, d[0]);
        else if (d.size() == 2)
            t = ggml_new_tensor_2d(ctx.get(), type, d[0], d[1]);
        else if (d.size() == 3)
            t = ggml_new_tensor_3d(ctx.get(), type, d[0], d[1], d[2]);
        else
            t = ggml_new_tensor_4d(ctx.get(), type, d[0], d[1], d[2], d[3]);
        ggml_set_name(t, name.c_str());
        const int64_t n = ggml_nelements(t);
        if (type == GGML_TYPE_F32) {
            auto* p = static_cast<float*>(t->data);
            for (int64_t i = 0; i < n; ++i) p[i] = ones ? 1.0f : dist(rng);
        } else if (type == GGML_TYPE_F16) {
            auto* p = static_cast<ggml_fp16_t*>(t->data);
            for (int64_t i = 0; i < n; ++i) p[i] = ggml_fp32_to_fp16(ones ? 1.0f : dist(rng));
        }
        gguf_add_tensor(gctx.get(), t);
    };

    auto add_linear = [&](const std::string& prefix, int in_dim, int out_dim, bool bias = true) {
        add_tensor(prefix + ".weight", GGML_TYPE_F32, {in_dim, out_dim});
        if (bias)
            add_tensor(prefix + ".bias", GGML_TYPE_F32, {out_dim});
    };
    auto add_ln = [&](const std::string& prefix, int dim) {
        add_tensor(prefix + ".weight", GGML_TYPE_F32, {dim}, /*ones=*/true);
        add_tensor(prefix + ".bias", GGML_TYPE_F32, {dim});
    };

    // SubSampling stem: conv.0 (1->4, 3x3), conv.2 (dw 4, 3x3), conv.3 (4->4, 1x1),
    // conv.5 (dw 4, 3x3), conv.6 (4->4, 1x1), out (4*3 -> 16)
    add_tensor("encoder.pre_encode.conv.0.weight", GGML_TYPE_F16, {3, 3, 1, kSubCh});
    add_tensor("encoder.pre_encode.conv.0.bias", GGML_TYPE_F32, {1, 1, kSubCh, 1});
    add_tensor("encoder.pre_encode.conv.2.weight", GGML_TYPE_F16, {3, 3, 1, kSubCh});
    add_tensor("encoder.pre_encode.conv.2.bias", GGML_TYPE_F32, {1, 1, kSubCh, 1});
    add_tensor("encoder.pre_encode.conv.3.weight", GGML_TYPE_F16, {1, 1, kSubCh, kSubCh});
    add_tensor("encoder.pre_encode.conv.3.bias", GGML_TYPE_F32, {1, 1, kSubCh, 1});
    add_tensor("encoder.pre_encode.conv.5.weight", GGML_TYPE_F16, {3, 3, 1, kSubCh});
    add_tensor("encoder.pre_encode.conv.5.bias", GGML_TYPE_F32, {1, 1, kSubCh, 1});
    add_tensor("encoder.pre_encode.conv.6.weight", GGML_TYPE_F16, {1, 1, kSubCh, kSubCh});
    add_tensor("encoder.pre_encode.conv.6.bias", GGML_TYPE_F32, {1, 1, kSubCh, 1});
    add_linear("encoder.pre_encode.out", kSubCh * kSubOutFeat, kDModel);
    add_tensor("encoder.pos_enc.pe", GGML_TYPE_F32, {kDModel, 2 * 512 - 1});

    // 1 ConformerLayer
    const std::string l0 = "encoder.layers.0";
    add_ln(l0 + ".norm_feed_forward1", kDModel);
    add_linear(l0 + ".feed_forward1.linear1", kDModel, kDFf);
    add_linear(l0 + ".feed_forward1.linear2", kDFf, kDModel);
    add_ln(l0 + ".norm_self_att", kDModel);
    add_linear(l0 + ".self_attn.linear_q", kDModel, kDModel);
    add_linear(l0 + ".self_attn.linear_k", kDModel, kDModel);
    add_linear(l0 + ".self_attn.linear_v", kDModel, kDModel);
    add_linear(l0 + ".self_attn.linear_pos", kDModel, kDModel, /*bias=*/false);
    add_linear(l0 + ".self_attn.linear_out", kDModel, kDModel);
    add_tensor(l0 + ".self_attn.pos_bias_u", GGML_TYPE_F32, {kDModel / kNHeads, kNHeads, 1, 1});
    add_tensor(l0 + ".self_attn.pos_bias_v", GGML_TYPE_F32, {kDModel / kNHeads, kNHeads, 1, 1});
    add_ln(l0 + ".norm_conv", kDModel);
    add_tensor(l0 + ".conv.pointwise_conv1.weight", GGML_TYPE_F32, {kDModel, 2 * kDModel});
    add_tensor(l0 + ".conv.pointwise_conv1.bias", GGML_TYPE_F32, {2 * kDModel});
    add_tensor(l0 + ".conv.depthwise_conv.weight", GGML_TYPE_F16, {kConvK, 1, kDModel});
    add_tensor(l0 + ".conv.depthwise_conv.bias", GGML_TYPE_F32, {kDModel});
    add_ln(l0 + ".conv.batch_norm", kDModel);
    add_tensor(l0 + ".conv.pointwise_conv2.weight", GGML_TYPE_F32, {kDModel, kDModel});
    add_tensor(l0 + ".conv.pointwise_conv2.bias", GGML_TYPE_F32, {kDModel});
    add_ln(l0 + ".norm_feed_forward2", kDModel);
    add_linear(l0 + ".feed_forward2.linear1", kDModel, kDFf);
    add_linear(l0 + ".feed_forward2.linear2", kDFf, kDModel);
    add_ln(l0 + ".norm_out", kDModel);

    // RNNT Predictor + Joint
    add_tensor("decoder.prediction.embed.weight", GGML_TYPE_F32, {kPredEmbed, kVocab});
    add_linear("decoder.prediction.dec_rnn.lstm.ih_l0", kPredEmbed, 4 * kPredHidden);
    add_linear("decoder.prediction.dec_rnn.lstm.hh_l0", kPredHidden, 4 * kPredHidden);
    add_linear("joint.enc", kDModel, kJointDim);
    add_linear("joint.pred", kPredHidden, kJointDim);
    add_linear("joint.joint_net.2", kJointDim, kVocab);

    require(gguf_write_to_file(gctx.get(), path.c_str(), false), "failed to write synthetic GGUF");
    return path.string();
}

static void
check_synthetic_unpadded_eof() {
    const auto tmp_dir = std::filesystem::temp_directory_path();
    std::mt19937 rng(20261218u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> audio(25000);
    for (float& s : audio) s = dist(rng);

    struct ModeSpec {
        const char* normalize;
        bool mask_invalid;
    };
    const ModeSpec modes[] = {{"NA", true}, {"per_feature", false}};

    for (const auto& mode : modes) {
        const auto gguf_path =
            tmp_dir / (std::string("test_cache_eof_") + mode.normalize + ".gguf");
        const auto gguf_path_r0 =
            tmp_dir / (std::string("test_cache_eof_r0_") + mode.normalize + ".gguf");
        write_synthetic_cache_rnnt_gguf(gguf_path, mode.normalize, mode.mask_invalid, -1);
        write_synthetic_cache_rnnt_gguf(gguf_path_r0, mode.normalize, mode.mask_invalid, 0);

        for (int right : {0, 3, 6, 13}) {
            RecognizerConfig cfg;
            cfg.model.path = (right == 0 ? gguf_path_r0 : gguf_path).string();
            cfg.backend.gpu = -1;  // CPU deterministic parity
            cfg.streaming.rnnt_right_context = right;
            cfg.log_status = false;

            Recognizer recognizer(cfg);
            auto* model = dynamic_cast<RnntModel*>(recognizer.model());
            require(model != nullptr, "synthetic model must be RnntModel");
            const auto enc_cfg = make_cache_aware_config(model->encoder_config(), right);
            const int hop = model->fe().hop_length();
            const int sub = enc_cfg.subsampling_factor;
            const int first_mel = enc_cfg.cache_first_chunk_mel_frames();

            auto offline_enc_for = [&](size_t n_samples, std::vector<float>& out, int& T_out) {
                std::vector<float> raw_mel;
                int raw_frames = 0;
                model->fe().compute(
                    audio.data(), n_samples, raw_mel, raw_frames, /*reflect_left=*/true,
                    /*normalize=*/false);
                model->infer_offline_from_mel(raw_mel.data(), raw_frames, out, T_out);
            };

            auto run_stream = [&](size_t n_samples, size_t packet, std::vector<float>& last_enc,
                                  int& last_T, int& dim, uint64_t& total_enc, int& chunks,
                                  std::vector<int>& tokens) {
                CacheStreamRunner runner(model, cfg);
                tokens.clear();
                for (size_t off = 0; off < n_samples;) {
                    const size_t take = std::min(packet, n_samples - off);
                    runner.feed_audio(audio.data() + off, take);
                    off += take;
                    auto u = runner.step();
                    tokens.insert(tokens.end(), u.new_token_ids.begin(), u.new_token_ids.end());
                }
                auto fin = runner.finalize();
                require(fin.is_final, "finalize must return is_final=true");
                tokens.insert(tokens.end(), fin.new_token_ids.begin(), fin.new_token_ids.end());
                runner.take_encoder_frames(last_enc, last_T, dim);
                total_enc = runner.rnnt_decode_stats().encoder_frames;
                chunks = runner.chunks_processed();

                // Double-finalize idempotency.
                auto fin2 = runner.finalize();
                require(fin2.is_final, "second finalize must stay final");
                require(fin2.new_token_ids.empty(), "second finalize must not emit tokens");
                require(
                    runner.rnnt_decode_stats().encoder_frames == total_enc,
                    "second finalize must not encode extra frames");
                require(
                    runner.chunks_processed() == chunks,
                    "second finalize must not process extra chunks");
            };

            // 1. 0, 1, and 159-sample EOF -> encoder_frames == 0, 1, 1.
            for (auto [n_samp, want_enc] :
                 std::initializer_list<std::pair<size_t, uint64_t>>{{0, 0}, {1, 1}, {159, 1}}) {
                std::vector<float> enc;
                int last_T = 0, dim = 0, chunks = 0;
                uint64_t total_enc = 0;
                std::vector<int> toks;
                run_stream(n_samp, 1279, enc, last_T, dim, total_enc, chunks, toks);
                if (total_enc != want_enc) {
                    std::fprintf(
                        stderr,
                        "[FAIL] synthetic %s R=%d n_samp=%zu: encoder_frames=%llu != %llu\n",
                        mode.normalize, right, n_samp,
                        static_cast<unsigned long long>(total_enc),
                        static_cast<unsigned long long>(want_enc));
                    throw std::runtime_error("short EOF encoder_frames mismatch");
                }
            }

            // 2. Partial FIRST chunk (2500 samples -> 16 mel frames < first_mel for R >= 3).
            if (right > 0) {
                const size_t n_samp = 2500;
                const int want_mel = static_cast<int>(n_samp / hop) + 1;
                require(want_mel < first_mel, "expected partial first chunk");
                const int want_enc = enc_cfg.subsample_time_length(want_mel);
                std::vector<float> off_enc;
                int off_T = 0;
                offline_enc_for(n_samp, off_enc, off_T);
                require(off_T == want_enc, "offline T mismatch on partial first chunk");

                std::vector<float> str_enc;
                int last_T = 0, dim = 0, chunks = 0;
                uint64_t total_enc = 0;
                std::vector<int> toks;
                run_stream(n_samp, 1279, str_enc, last_T, dim, total_enc, chunks, toks);
                if (static_cast<int>(total_enc) != want_enc || last_T != want_enc) {
                    std::fprintf(
                        stderr,
                        "[FAIL] synthetic %s R=%d partial-first: total_enc=%llu last_T=%d want=%d\n",
                        mode.normalize, right, static_cast<unsigned long long>(total_enc), last_T,
                        want_enc);
                    throw std::runtime_error("partial first chunk frame count mismatch");
                }
                float max_diff = 0.0f;
                for (size_t i = 0; i < off_enc.size(); ++i)
                    max_diff = std::max(max_diff, std::fabs(str_enc[i] - off_enc[i]));
                if (!(max_diff < 1e-4f)) {
                    std::fprintf(
                        stderr,
                        "[FAIL] synthetic %s R=%d partial-first: max_diff=%g >= 1e-4\n",
                        mode.normalize, right, max_diff);
                    throw std::runtime_error("partial first chunk offline parity failed");
                }
            }

            // 3. Partial STEADY chunk (T_mel > first_mel, not an exact chunk multiple).
            {
                const size_t n_samp = (right == 13) ? 22719 : 15555;
                const int want_mel = static_cast<int>(n_samp / hop) + 1;
                require(want_mel > first_mel, "expected partial steady chunk");
                const int want_enc = enc_cfg.subsample_time_length(want_mel);

                std::vector<float> str_enc;
                int last_T = 0, dim = 0, chunks = 0;
                uint64_t total_enc = 0;
                std::vector<int> toks_1279;
                run_stream(n_samp, 1279, str_enc, last_T, dim, total_enc, chunks, toks_1279);
                if (static_cast<int>(total_enc) != want_enc) {
                    std::fprintf(
                        stderr,
                        "[FAIL] synthetic %s R=%d partial-steady: total_enc=%llu != %d\n",
                        mode.normalize, right, static_cast<unsigned long long>(total_enc),
                        want_enc);
                    throw std::runtime_error("partial steady chunk frame count mismatch");
                }
                // For R=0, offline_right_ctx=0 matches streaming causally on every frame,
                // so the final real tail chunk must match offline's final last_T frames.
                if (right == 0) {
                    std::vector<float> off_enc;
                    int off_T = 0;
                    offline_enc_for(n_samp, off_enc, off_T);
                    require(off_T == want_enc, "offline T mismatch on R=0 steady chunk");
                    const size_t tail_off = static_cast<size_t>(off_T - last_T) * dim;
                    float max_diff = 0.0f;
                    for (size_t i = 0; i < str_enc.size(); ++i)
                        max_diff = std::max(max_diff, std::fabs(str_enc[i] - off_enc[tail_off + i]));
                    if (!(max_diff < 1e-4f)) {
                        std::fprintf(
                            stderr,
                            "[FAIL] synthetic %s R=0 partial-steady: max_diff=%g >= 1e-4\n",
                            mode.normalize, max_diff);
                        throw std::runtime_error("partial steady chunk R=0 offline parity failed");
                    }
                }

                // Odd-packet invariance: 1279 vs 1600 vs single full feed.
                std::vector<float> enc_1600, enc_full;
                int t1600 = 0, d1600 = 0, c1600 = 0, tfull = 0, dfull = 0, cfull = 0;
                uint64_t tot1600 = 0, totfull = 0;
                std::vector<int> toks_1600, toks_full;
                run_stream(n_samp, 1600, enc_1600, t1600, d1600, tot1600, c1600, toks_1600);
                run_stream(n_samp, n_samp, enc_full, tfull, dfull, totfull, cfull, toks_full);
                require(
                    tot1600 == total_enc && totfull == total_enc && t1600 == last_T &&
                        tfull == last_T,
                    "odd-packet invariance frame count mismatch");
                require(
                    toks_1279 == toks_full && toks_1600 == toks_full,
                    "odd-packet invariance token mismatch");
                float max_pkt_diff = 0.0f;
                for (size_t i = 0; i < str_enc.size(); ++i) {
                    max_pkt_diff = std::max(max_pkt_diff, std::fabs(str_enc[i] - enc_full[i]));
                    max_pkt_diff = std::max(max_pkt_diff, std::fabs(enc_1600[i] - enc_full[i]));
                }
                require(max_pkt_diff < 1e-5f, "odd-packet invariance encoder mismatch");
            }

            // 4. Exact-chunk-multiple EOF: no extra tail chunk.
            {
                const int exact_mel = first_mel + sub * (1 + right);  // 2 full chunks
                const size_t n_samp = static_cast<size_t>(exact_mel - 1) * hop;
                require(static_cast<int>(n_samp / hop) + 1 == exact_mel, "bad exact_mel math");
                const int want_enc = 2 * (1 + right);
                std::vector<float> str_enc;
                int last_T = 0, dim = 0, chunks = 0;
                uint64_t total_enc = 0;
                std::vector<int> toks;
                run_stream(n_samp, 1279, str_enc, last_T, dim, total_enc, chunks, toks);
                if (chunks != 2 || static_cast<int>(total_enc) != want_enc) {
                    std::fprintf(
                        stderr,
                        "[FAIL] synthetic %s R=%d exact-multiple: chunks=%d (want 2) "
                        "total_enc=%llu (want %d)\n",
                        mode.normalize, right, chunks, static_cast<unsigned long long>(total_enc),
                        want_enc);
                    throw std::runtime_error("exact-chunk-multiple emitted extra tail chunk");
                }
            }
        }
        std::filesystem::remove(gguf_path);
        std::filesystem::remove(gguf_path_r0);
    }
    std::fprintf(
        stdout,
        "[PASS] synthetic 1-layer cache-aware unpadded EOF (NA + per_feature, R=0,3,6,13)\n");
}

static void
check_tail_non_eviction() {
    const auto gguf_path =
        std::filesystem::temp_directory_path() / "test_cache_eof_non_eviction.gguf";
    write_synthetic_cache_rnnt_gguf(gguf_path, "NA", true, -1);

    RecognizerConfig cfg;
    cfg.model.path = gguf_path.string();
    cfg.backend.gpu = -1;
    cfg.streaming.rnnt_right_context = 6;
    cfg.log_status = false;

    Recognizer recognizer(cfg);
    auto* model = dynamic_cast<RnntModel*>(recognizer.model());
    require(model != nullptr, "expected RnntModel");
    model->set_cache_right_ctx(6);
    const auto enc_cfg = make_cache_aware_config(model->encoder_config(), 6);
    const int n_mels = model->fe_config().n_mels;
    const int first_mel = enc_cfg.cache_first_chunk_mel_frames();            // 49
    const int steady_mel = 9 + enc_cfg.subsampling_factor * (1 + 6);         // 65
    const int full_mask_len = enc_cfg.cache_left_ctx + enc_cfg.cache_chunk_frames;

    std::vector<float> mel_first(static_cast<size_t>(n_mels) * first_mel, 0.1f);
    std::vector<float> mel_steady(static_cast<size_t>(n_mels) * steady_mel, 0.1f);
    std::vector<float> mask_full(static_cast<size_t>(full_mask_len), 0.0f);
    std::vector<float> enc_out;
    int T_enc = 0;

    auto state = model->make_cache_state();
    // Warm up full steady + first graphs in session_ (run steady first so the
    // scheduler pool settles at the larger steady shape before recording).
    model->encode_cache_aware(
        state, mel_steady.data(), steady_mel, mask_full.data(), full_mask_len, enc_out, T_enc, -1,
        nullptr, /*is_first_chunk=*/false);
    model->encode_cache_aware(
        state, mel_first.data(), first_mel, mask_full.data(), full_mask_len, enc_out, T_enc, -1,
        nullptr, /*is_first_chunk=*/true);
    const size_t misses_after_warmup = model->steady_run_cache_misses();
    require(
        misses_after_warmup == 3,
        "warmup must record exactly 3 steady session misses (precompute + steady + first)");

    // Run 40 distinct unpadded tail lengths (exceeding steady session capacity of 16).
    for (int tail_mel = 10; tail_mel < 50; ++tail_mel) {
        const int rem_enc = enc_cfg.subsample_time_length(tail_mel) - enc_cfg.cache_drop_extra;
        std::vector<float> tail_buf(static_cast<size_t>(n_mels) * tail_mel, 0.05f);
        std::vector<float> tail_mask(static_cast<size_t>(enc_cfg.cache_left_ctx + rem_enc), 0.0f);
        model->encode_cache_aware(
            state, tail_buf.data(), tail_mel, tail_mask.data(),
            static_cast<int>(tail_mask.size()), enc_out, T_enc, -1, nullptr,
            /*is_first_chunk=*/false);
        require(T_enc == rem_enc, "unexpected tail T_enc");
    }

    // Re-run full first + steady-state chunks: must hit steady session cache with 0 new misses.
    model->encode_cache_aware(
        state, mel_first.data(), first_mel, mask_full.data(), full_mask_len, enc_out, T_enc, -1,
        nullptr, /*is_first_chunk=*/true);
    model->encode_cache_aware(
        state, mel_steady.data(), steady_mel, mask_full.data(), full_mask_len, enc_out, T_enc, -1,
        nullptr, /*is_first_chunk=*/false);
    const size_t misses_after_tails = model->steady_run_cache_misses();

    std::filesystem::remove(gguf_path);
    if (misses_after_tails != misses_after_warmup) {
        std::fprintf(
            stderr,
            "[FAIL] steady-state graph evicted by unpadded tails: misses %zu -> %zu (+%zu)\n",
            misses_after_warmup, misses_after_tails, misses_after_tails - misses_after_warmup);
        throw std::runtime_error("unpadded tail chunks evicted steady-state run cache");
    }
    std::fprintf(
        stdout,
        "[PASS] 40 distinct unpadded tail lengths caused 0 steady-state graph evictions "
        "(misses=%zu)\n",
        misses_after_tails);
}

int
main(int argc, char** argv) try {
    check_shapes();
    check_frame_centers();
    check_synthetic_unpadded_eof();
    check_tail_non_eviction();
    if (argc > 1) {
        int gpu = -1;
        if (argc == 4 && std::string(argv[2]) == "--gpu")
            gpu = std::stoi(argv[3]);
        else if (argc != 2)
            throw std::runtime_error("Usage: test_cache_stream_geometry [MODEL.gguf [--gpu N]]");
        for (int right : {0, 3, 6, 13}) check_model(argv[1], gpu, right);
    } else {
        std::fprintf(stdout, "[SKIP] model checks: no cache-aware RNNT model supplied\n");
    }
    std::fprintf(stdout, "[PASS] cache-aware chunk geometry\n");
    return 0;
}
catch (const std::exception& error) {
    std::fprintf(stderr, "[FAIL] %s\n", error.what());
    return 1;
}
