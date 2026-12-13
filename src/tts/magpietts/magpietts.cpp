// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "magpietts.h"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <utility>

#include "audio_pp.h"
#include "decoder.h"
#include "encoder.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml_log_filter.h"
#include "lt.h"
#include "nvtx_utils.h"
#include "token_utils.h"
#include "tts/nanocodec/model.h"
#if defined(MAGPIETTS_CUDA_SAMPLING)
#include <cuda_runtime_api.h>

#include "magpietts_decoder_fused.h"
#include "magpietts_lt_fused.h"
#endif

namespace nemo_speech::tts {

namespace nc = nemo_speech::tts::nanocodec;

static void
log_attention_prior_trace_values(
    const char* label, int step, const magpietts_hparams& h, const std::vector<float>& prior,
    int last_attended) {
    if (prior.empty()) {
        fprintf(
            stderr, "%s attention-prior step=%d prior=<none> last_attended=%d\n", label, step,
            last_attended);
        return;
    }

    fprintf(
        stderr, "%s attention-prior step=%d last_attended=%d epsilon=%.4f active_indices=", label,
        step, last_attended, h.attention_prior_epsilon);
    bool first = true;
    for (int i = 0; i < (int)prior.size(); ++i) {
        if (prior[(size_t)i] > h.attention_prior_epsilon) {
            fprintf(stderr, "%s%d:%.2f", first ? "" : ",", i, prior[(size_t)i]);
            first = false;
        }
    }
    if (first) {
        fprintf(stderr, "<none>");
    }
    fprintf(stderr, "\n");
}

static void
log_longform_attention_prior_trace(
    const char* label, int chunk_index, int step, const magpietts_hparams& h,
    const MagpieLongformAttentionPriorState& state) {
    char scoped_label[128];
    snprintf(scoped_label, sizeof(scoped_label), "%s chunk=%d", label, chunk_index);
    log_attention_prior_trace_values(
        scoped_label, step, h, state.prior(), state.lastAttendedRelative());
}

static size_t
token_count(const std::vector<std::vector<int32_t>>& chunks) {
    size_t total = 0;
    for (const auto& chunk : chunks) {
        total += chunk.size();
    }
    return total;
}

static bool
splice_longform_history_context(
    std::vector<float>& text_cond, int text_len, int current_chunk_len, int n_embd,
    const std::vector<float>& previous_context, int previous_context_len) {
    if (text_len < 0 || current_chunk_len < 0 || current_chunk_len > text_len || n_embd <= 0) {
        fprintf(stderr, "invalid longform text context dimensions\n");
        return false;
    }
    const int history_len = text_len - current_chunk_len;
    if (history_len <= 0) {
        return true;
    }
    if (previous_context_len < history_len ||
        previous_context.size() < (size_t)previous_context_len * (size_t)n_embd ||
        text_cond.size() < (size_t)text_len * (size_t)n_embd) {
        fprintf(
            stderr, "longform history context cache is too short: need %d token(s), have %d\n",
            history_len, previous_context_len);
        return false;
    }

    const float* src =
        previous_context.data() + (size_t)(previous_context_len - history_len) * (size_t)n_embd;
    std::copy(src, src + (size_t)history_len * (size_t)n_embd, text_cond.data());
    return true;
}

static std::vector<std::vector<int32_t>>
select_token_chunks(
    const magpie_stream_params& params, const std::vector<std::vector<int32_t>>& token_chunks) {
    std::vector<std::vector<int32_t>> selected;
    for (const auto& chunk : token_chunks) {
        if (!chunk.empty()) {
            selected.push_back(chunk);
        }
    }
    if (selected.empty() && !params.tokens.empty()) {
        selected.push_back(params.tokens);
    }
    if (selected.empty()) {
        return selected;
    }
    if (params.longform_mode == MAGPIE_LONGFORM_OFF) {
        return {flatten_token_chunks(selected)};
    }
    if (params.longform_mode == MAGPIE_LONGFORM_AUTO && selected.size() <= 1) {
        return selected;
    }
    return selected;
}

#if defined(MAGPIETTS_CUDA_SAMPLING)
// Requests may arrive on a different host thread than model loading. ggml
// switches devices internally but the CUDA sampler allocates and launches
// directly, before its first ggml operation. Follow the physical device of the
// embedding allocation, even when ggml exposes virtual ordinals.
struct MagpieCudaDeviceScope {
    int previous = -1;

    bool bind(const magpietts_model& model) {
        if (!magpietts_backend_is_cuda(model.backend))
            return true;
        cudaPointerAttributes attributes{};
        int current = 0;
        if (cudaPointerGetAttributes(&attributes, model.text_embedding->data) != cudaSuccess ||
            cudaGetDevice(&current) != cudaSuccess ||
            (current != attributes.device && cudaSetDevice(attributes.device) != cudaSuccess)) {
            (void)cudaGetLastError();
            return false;
        }
        if (current != attributes.device)
            previous = current;
        return true;
    }

    ~MagpieCudaDeviceScope() {
        if (previous >= 0 && cudaSetDevice(previous) != cudaSuccess)
            (void)cudaGetLastError();
    }
};

struct MagpieCudaSamplerDeleter {
    void operator()(magpietts_cuda_sampler* sampler) const { magpietts_cuda_sampler_free(sampler); }
};
#endif

class MagpieStreamingWorkspace {
   private:
    magpietts_model& magpie_;

   public:
    MagpieStreamingWorkspace(magpietts_model& magpie, const nc::NanoCodecModel& codec)
        : magpie_(magpie), encoder(magpie), decoder(magpie), local_sampler(magpie, 1),
          codec_decoder(codec) {}

    bool beginRequest(int threads, bool use_cuda_sampling, int audio_codebooks) {
        local_sampler.setThreads(threads);
        if (local_transformer_cpu_sampler) {
            local_transformer_cpu_sampler->setThreads(threads);
        }
        if (local_transformer_fp32_cpu_sampler) {
            local_transformer_fp32_cpu_sampler->setThreads(threads);
        }
        if (local_transformer_fp32_cuda_sampler) {
            local_transformer_fp32_cuda_sampler->setThreads(threads);
        }
        cond_kv.clear();
        uncond_kv.clear();
        cond_cross_kv.clear();
        codec_stream_state.clear();

#if defined(MAGPIETTS_CUDA_SAMPLING)
        if (use_cuda_sampling && (!cuda_sampler || cuda_sampler_codebooks != audio_codebooks)) {
            cuda_sampler.reset(magpietts_cuda_sampler_create(audio_codebooks));
            cuda_sampler_codebooks = cuda_sampler ? audio_codebooks : 0;
            if (!cuda_sampler) {
                fprintf(stderr, "failed to create CUDA sampler\n");
                return false;
            }
        }
#else
        if (use_cuda_sampling) {
            fprintf(stderr, "CUDA sampling was not compiled into this MagpieTTS build\n");
            return false;
        }
#endif
        return true;
    }

    LocalCodebookSampler* localSampler(bool use_cuda_lt, bool fp32, int threads) {
        if (fp32) {
            MagpieModel& fp32_model =
                use_cuda_lt ? local_transformer_fp32_cuda_model : local_transformer_fp32_cpu_model;
            std::unique_ptr<LocalCodebookSampler>& fp32_sampler =
                use_cuda_lt ? local_transformer_fp32_cuda_sampler
                            : local_transformer_fp32_cpu_sampler;
            if (!fp32_sampler) {
                if (!magpietts_model_init_local_transformer_fp32(
                        magpie_, fp32_model, use_cuda_lt)) {
                    return nullptr;
                }
                fp32_sampler = std::make_unique<LocalCodebookSampler>(fp32_model, threads);
            }
            fp32_sampler->setThreads(threads);
            return fp32_sampler.get();
        }
        if (use_cuda_lt || !magpietts_backend_is_cuda(magpie_.backend)) {
            local_sampler.setThreads(threads);
            return &local_sampler;
        }
        if (!local_transformer_cpu_sampler) {
            if (!magpietts_model_init_local_transformer_cpu(magpie_, local_transformer_cpu_model)) {
                return nullptr;
            }
            local_transformer_cpu_sampler =
                std::make_unique<LocalCodebookSampler>(local_transformer_cpu_model, threads);
        }
        local_transformer_cpu_sampler->setThreads(threads);
        return local_transformer_cpu_sampler.get();
    }

    bool prewarmLocalTransformer(
        LocalCodebookSampler& sampler, bool use_cuda_lt, bool fp32, bool use_cfg, bool verbose) {
        const bool use_cpu_mirror = !use_cuda_lt && magpietts_backend_is_cuda(magpie_.backend);
        bool& prewarmed =
            fp32 ? (use_cuda_lt ? (use_cfg ? local_transformer_fp32_cuda_pair_prewarmed
                                           : local_transformer_fp32_cuda_single_prewarmed)
                                : (use_cfg ? local_transformer_fp32_cpu_pair_prewarmed
                                           : local_transformer_fp32_cpu_single_prewarmed))
                 : (use_cpu_mirror ? (use_cfg ? local_transformer_cpu_pair_prewarmed
                                              : local_transformer_cpu_single_prewarmed)
                                   : (use_cfg ? local_transformer_main_pair_prewarmed
                                              : local_transformer_main_single_prewarmed));
        if (prewarmed) {
            return true;
        }
        if (verbose) {
            fprintf(
                stderr, "prewarming MagpieTTS local-transformer %s precision=%s %s graphs\n",
                use_cuda_lt ? "CUDA" : "CPU", fp32 ? "fp32" : "native",
                use_cfg ? "CFG pair" : "single");
        }
        if (!sampler.prewarm(use_cfg, 2)) {
            fprintf(stderr, "failed to prewarm MagpieTTS local-transformer graphs\n");
            return false;
        }
        prewarmed = true;
        if (verbose) {
            fprintf(
                stderr, "prewarmed MagpieTTS local-transformer %s precision=%s %s graphs\n",
                use_cuda_lt ? "CUDA" : "CPU", fp32 ? "fp32" : "native",
                use_cfg ? "CFG pair" : "single");
        }
        return true;
    }

#if defined(MAGPIETTS_CUDA_SAMPLING)
    magpietts_cuda_sampler* cudaSampler() const { return cuda_sampler.get(); }
#endif

    MagpieEncoder encoder;
    MagpieDecoder decoder;
    LocalCodebookSampler local_sampler;
    nc::NanoCodecDecoder codec_decoder;
    std::vector<float> text_cond;
    magpietts_backend_tensor text_cond_device;
    magpietts_backend_tensor cond_hidden_device;
    magpietts_backend_tensor uncond_hidden_device;
    DecoderKvCache cond_kv;
    DecoderKvCache uncond_kv;
    DecoderCrossKvCache cond_cross_kv;
    nc::NanoCodecStreamState codec_stream_state;
    std::map<int, nc::NanoCodecStreamGraph> codec_stream_graphs;

    // Longform chunk prefetch: the next text chunk's encoder pass, cross K/V and baked-context
    // prefill run on this side backend (own CUDA stream, default priority) from a helper thread
    // while the current chunk is being generated (see stream_magpie_to_audio).
    ggml_backend_t prefetch_backend = nullptr;
    DecoderKvCache prefetch_cond_kv;
    DecoderKvCache prefetch_uncond_kv;
    DecoderCrossKvCache prefetch_cross_kv;
    magpietts_backend_tensor prefetch_text_cond_device;
    magpietts_backend_tensor prefetch_cond_hidden;
    magpietts_backend_tensor prefetch_uncond_hidden;
    MagpiePinnedHostScratch prefetch_staging;
    ggml_gallocr_t prefetch_encoder_allocr = nullptr;
    ggml_gallocr_t prefetch_prefill_allocr = nullptr;
    ggml_gallocr_t prefetch_cross_allocr = nullptr;

    bool ensurePrefetchBackend() {
        if (prefetch_backend) {
            return true;
        }
        if (!magpietts_backend_is_cuda(magpie_.backend)) {
            return false;
        }
        ggml_backend_dev_t device = ggml_backend_get_device(magpie_.backend);
        if (!device) {
            return false;
        }
        prefetch_backend = ggml_backend_dev_init(device, nullptr);
#if defined(GGML_USE_CUDA) && defined(NEMO_SPEECH_GGML_PATCHED)
        if (prefetch_backend)
            ggml_backend_cuda_set_graphs_enabled(prefetch_backend, false);  // one-shot graphs
#endif
        return prefetch_backend != nullptr;
    }

    ~MagpieStreamingWorkspace() {
        if (prefetch_encoder_allocr) {
            ggml_gallocr_free(prefetch_encoder_allocr);
        }
        if (prefetch_prefill_allocr) {
            ggml_gallocr_free(prefetch_prefill_allocr);
        }
        if (prefetch_cross_allocr) {
            ggml_gallocr_free(prefetch_cross_allocr);
        }
        if (prefetch_backend) {
            ggml_backend_free(prefetch_backend);
        }
    }

   private:
    MagpieModel local_transformer_cpu_model;
    std::unique_ptr<LocalCodebookSampler> local_transformer_cpu_sampler;
    MagpieModel local_transformer_fp32_cpu_model;
    MagpieModel local_transformer_fp32_cuda_model;
    std::unique_ptr<LocalCodebookSampler> local_transformer_fp32_cpu_sampler;
    std::unique_ptr<LocalCodebookSampler> local_transformer_fp32_cuda_sampler;
#if defined(MAGPIETTS_CUDA_SAMPLING)
    std::unique_ptr<magpietts_cuda_sampler, MagpieCudaSamplerDeleter> cuda_sampler;
    int cuda_sampler_codebooks = 0;
#endif
    bool local_transformer_main_single_prewarmed = false;
    bool local_transformer_main_pair_prewarmed = false;
    bool local_transformer_cpu_single_prewarmed = false;
    bool local_transformer_cpu_pair_prewarmed = false;
    bool local_transformer_fp32_cpu_single_prewarmed = false;
    bool local_transformer_fp32_cpu_pair_prewarmed = false;
    bool local_transformer_fp32_cuda_single_prewarmed = false;
    bool local_transformer_fp32_cuda_pair_prewarmed = false;
};

class MagpieStreamingRuntime::Impl {
   public:
    MagpieModel magpie;
    nc::NanoCodecModel codec;
    std::unique_ptr<MagpieStreamingWorkspace> workspace;
};

namespace {
GgmlLogFilter magpie_ggml_logs;
}

MagpieStreamingRuntime::MagpieStreamingRuntime() : impl_(std::make_unique<Impl>()) {}

MagpieStreamingRuntime::~MagpieStreamingRuntime() = default;

bool
MagpieStreamingRuntime::load(
    const std::string& magpie_model, const std::string& codec_model, magpietts_uma_mode uma_mode,
    bool magpie_cpu, bool codec_cpu, bool verbose, int gpu_index) {
    magpie_ggml_logs.set_verbose(verbose);
    ggml_log_set(GgmlLogFilter::callback, &magpie_ggml_logs);
    impl_->workspace.reset();
    if (!impl_->magpie.load(magpie_model, uma_mode, magpie_cpu, verbose, gpu_index)) {
        return false;
    }
    if (!impl_->codec.load(codec_model, codec_cpu, verbose, gpu_index)) {
        impl_->magpie.reset();
        return false;
    }
    impl_->workspace = std::make_unique<MagpieStreamingWorkspace>(impl_->magpie, impl_->codec);
    return true;
}

int
MagpieStreamingRuntime::sampleRate() const {
    return impl_ ? impl_->codec.sampleRate() : 0;
}

int
MagpieStreamingRuntime::speakerCount() const {
    return impl_ ? impl_->magpie.hparams.baked_speakers : 0;
}

std::vector<std::string>
MagpieStreamingRuntime::speakerNames() const {
    std::vector<std::string> out;
    if (!impl_ || !impl_->magpie.gguf) {
        return out;
    }
    const int64_t id = gguf_find_key(impl_->magpie.gguf, "magpietts.speaker_names");
    if (id < 0 || gguf_get_kv_type(impl_->magpie.gguf, id) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(impl_->magpie.gguf, id) != GGUF_TYPE_STRING) {
        return out;
    }
    const size_t n = gguf_get_arr_n(impl_->magpie.gguf, id);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const char* value = gguf_get_arr_str(impl_->magpie.gguf, id, i);
        if (value && value[0]) {
            out.emplace_back(value);
        }
    }
    return out;
}

const std::string&
MagpieStreamingRuntime::tokenizerProfile() const {
    static const std::string empty;
    return impl_ ? impl_->magpie.tokenizer_profile : empty;
}

int
MagpieStreamingRuntime::textVocabSize() const {
    return impl_ ? impl_->magpie.hparams.text_vocab_size : 0;
}

void
stream_latency_metrics::begin(int64_t now_us) {
    *this = {};
    start_us = now_us;
    inter_event_min_ms = std::numeric_limits<double>::max();
}

double
stream_latency_metrics::record_event(int64_t now_us, bool& first_event) {
    first_event = first_event_us == 0;
    double inter_ms = 0.0;
    if (first_event) {
        first_event_us = now_us;
        first_event_ms = start_us > 0 ? (double)(now_us - start_us) / 1000.0 : 0.0;
    } else {
        inter_ms = (double)(now_us - last_event_us) / 1000.0;
        inter_event_sum_ms += inter_ms;
        inter_event_min_ms = std::min(inter_event_min_ms, inter_ms);
        inter_event_max_ms = std::max(inter_event_max_ms, inter_ms);
        inter_event_ms.push_back(inter_ms);
    }
    last_event_us = now_us;
    ++events;
    return inter_ms;
}

void
stream_latency_metrics::finish(int64_t now_us) {
    elapsed_s = start_us > 0 ? (double)(now_us - start_us) / 1000000.0 : 0.0;
}

double
stream_latency_metrics::inter_event_avg_ms() const {
    return events > 1 ? inter_event_sum_ms / (double)(events - 1) : 0.0;
}

double
stream_latency_metrics::inter_event_min_value_ms() const {
    return events > 1 ? inter_event_min_ms : 0.0;
}

double
stream_latency_metrics::inter_event_percentile_ms(double percentile) const {
    if (inter_event_ms.empty()) {
        return 0.0;
    }
    std::vector<double> sorted = inter_event_ms;
    std::sort(sorted.begin(), sorted.end());
    const double clamped = std::max(0.0, std::min(100.0, percentile));
    const size_t rank = (size_t)std::ceil((clamped / 100.0) * (double)sorted.size());
    const size_t idx = rank == 0 ? 0 : std::min(rank - 1, sorted.size() - 1);
    return sorted[idx];
}

double
stream_latency_metrics::inter_event_p95_ms() const {
    return inter_event_percentile_ms(95.0);
}

double
stream_latency_metrics::inter_event_p99_ms() const {
    return inter_event_percentile_ms(99.0);
}

void
stream_run_metrics::begin() {
    *this = {};
    start_us = ggml_time_us();
    decoder.begin(start_us);
    codec.begin(start_us);
    e2e.begin(start_us);
}

double
stream_run_metrics::record_decoder_frame(int64_t now_us, bool& first_frame) {
    return decoder.record_event(now_us, first_frame);
}

double
stream_run_metrics::record_codec_chunk(int64_t now_us, bool& first_chunk) {
    const double inter_ms = codec.record_event(now_us, first_chunk);
    chunks = codec.events;
    return inter_ms;
}

double
stream_run_metrics::record_audio_write(int64_t now_us, bool& first_write) {
    const double inter_ms = e2e.record_event(now_us, first_write);
    e2e_chunks = e2e.events;
    ttfa_ms = e2e.first_event_ms;
    return inter_ms;
}

void
stream_run_metrics::add_codec_work(double elapsed_s, double audio_s) {
    codec_elapsed_s += elapsed_s;
    codec_audio_s += audio_s;
    codec_rtfx = codec_elapsed_s > 0.0 ? codec_audio_s / codec_elapsed_s : 0.0;
}

void
stream_run_metrics::finish(uint64_t samples_written, int sample_rate, double codec_fps) {
    const int64_t now_us = ggml_time_us();
    this->samples_written = samples_written;
    if (decoder.elapsed_s == 0.0) {
        decoder.finish(now_us);
    }
    if (codec.elapsed_s == 0.0) {
        codec.finish(now_us);
    }
    e2e.finish(now_us);
    e2e_elapsed_s = start_us > 0 ? (double)(now_us - start_us) / 1000000.0 : 0.0;
    audio_s = sample_rate > 0 ? (double)samples_written / (double)sample_rate : 0.0;
    e2e_rtf = audio_s > 0.0 ? e2e_elapsed_s / audio_s : 0.0;
    e2e_rtfx = e2e_elapsed_s > 0.0 ? audio_s / e2e_elapsed_s : 0.0;
    decoder_audio_s = codec_fps > 0.0 ? (double)generated_frames / codec_fps : 0.0;
    decoder_rtfx = decoder.elapsed_s > 0.0 ? decoder_audio_s / decoder.elapsed_s : 0.0;
    codec_rtfx = codec_elapsed_s > 0.0 ? codec_audio_s / codec_elapsed_s : 0.0;
    chunks = codec.events;
    e2e_chunks = e2e.events;
    ttfa_ms = e2e.first_event_ms;
}

double
stream_run_metrics::inter_chunk_avg_ms() const {
    return e2e.inter_event_avg_ms();
}

double
stream_run_metrics::inter_chunk_min_value_ms() const {
    return e2e.inter_event_min_value_ms();
}

struct stream_audio_outputs {
    int sample_rate = 0;
    uint64_t samples_written = 0;
    stream_run_metrics* metrics = nullptr;
    std::function<bool(const std::vector<uint8_t>&)> pcm_callback;

    bool write_audio(const std::vector<float>& audio) {
        const ggml_nvtx::range nvtx_range("magpietts_stream_audio_write");
        std::vector<uint8_t> bytes;
        bytes.reserve(audio.size() * 2);
        for (float x : audio) {
            x = std::max(-1.0f, std::min(1.0f, x));
            const int32_t v = (int32_t)std::lrintf(x * 32767.0f);
            const int16_t s = (int16_t)v;
            bytes.push_back((uint8_t)((uint16_t)s & 0xff));
            bytes.push_back((uint8_t)(((uint16_t)s >> 8) & 0xff));
        }

        if (pcm_callback && !pcm_callback(bytes)) {
            if (metrics)
                metrics->cancelled = true;
            return false;
        }

        samples_written += audio.size();
        if (metrics && !audio.empty()) {
            bool first_write = false;
            metrics->record_audio_write(ggml_time_us(), first_write);
        }
        return true;
    }
};

struct stream_code_writer {
    std::ofstream out;
    bool enabled = false;

    bool open(const std::string& path) {
        if (path.empty()) {
            return true;
        }
        out.open(path);
        if (!out) {
            fprintf(stderr, "failed to open %s for writing codec frames\n", path.c_str());
            return false;
        }
        enabled = true;
        return true;
    }

    bool write_frame(const std::vector<int32_t>& frame) {
        const ggml_nvtx::range nvtx_range("magpietts_stream_write_codec_frame");
        if (!enabled) {
            return true;
        }
        for (int c = 0; c < (int)frame.size(); ++c) {
            if (c) {
                out << ' ';
            }
            out << frame[c];
        }
        out << '\n';
        out.flush();
        return (bool)out;
    }
};

static bool
load_forced_code_frames(
    const char* path, int audio_codebooks, std::vector<std::vector<int32_t>>& frames) {
    frames.clear();
    if (!path || !path[0]) {
        return true;
    }

    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "failed to open MagpieTTS forced-code file: %s\n", path);
        return false;
    }

    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty()) {
            continue;
        }
        std::vector<int32_t> frame;
        try {
            frame = parse_token_list(line);
        }
        catch (const std::exception& e) {
            fprintf(
                stderr, "failed to parse forced-code frame %d in %s: %s\n", line_no, path,
                e.what());
            return false;
        }
        if ((int)frame.size() != audio_codebooks) {
            fprintf(
                stderr, "forced-code frame %d in %s has %zu codebooks, expected %d\n", line_no,
                path, frame.size(), audio_codebooks);
            return false;
        }
        frames.push_back(std::move(frame));
    }
    return true;
}

static bool
make_codec_chunk(
    const nc::NanoCodecHParams& h, const std::vector<std::vector<int32_t>>& generated,
    nc::NanoCodecFrames& frames) {
    const ggml_nvtx::range nvtx_range("magpietts_stream_make_codec_chunk");
    if (h.num_codebooks != 8) {
        fprintf(
            stderr, "NanoCodec model has %d codebooks; this streaming runner expects 8\n",
            h.num_codebooks);
        return false;
    }

    frames.resize(generated.size());
    for (size_t i = 0; i < generated.size(); ++i) {
        if ((int)generated[i].size() != h.num_codebooks) {
            fprintf(
                stderr, "frame %zu has %zu codebooks; expected %d\n", i, generated[i].size(),
                h.num_codebooks);
            return false;
        }
        for (int c = 0; c < h.num_codebooks; ++c) {
            const int32_t token = generated[i][c];
            if (token < 0 || token >= h.codebook_size) {
                fprintf(
                    stderr, "frame %zu codebook %d token %d outside codec codebook size %d\n", i, c,
                    token, h.codebook_size);
                return false;
            }
            frames[i][c] = token;
        }
    }
    return true;
}

static bool
decode_and_stream_chunk(
    const nc::NanoCodecModel& codec, const nc::NanoCodecDecoder& decoder,
    nc::NanoCodecStreamState* stream_state, nc::NanoCodecStreamGraph* stream_graph,
    const std::vector<std::vector<int32_t>>& chunk, int threads, stream_audio_outputs& outputs,
    AudioPostProcessor& audio_pp, stream_run_metrics* metrics, const char* run_label,
    int chunk_index, int history_frames, bool final_chunk, bool verbose) {
    const ggml_nvtx::range nvtx_range("magpietts_stream_decode_and_write_chunk");
    if (chunk.empty()) {
        return true;
    }

    nc::NanoCodecFrames codec_frames;
    if (!make_codec_chunk(codec.hparams(), chunk, codec_frames)) {
        return false;
    }

    std::vector<float> audio;
    const int64_t t_start = ggml_time_us();
    if (metrics && metrics->codec.events == 0) {
        metrics->codec.begin(t_start);
    }
    bool decoded = false;
    if (stream_state) {
        if (!stream_graph) {
            fprintf(stderr, "stateful codec stream requested without a persistent graph\n");
            return false;
        }
        if (!stream_graph->initialized() ||
            stream_graph->chunkFrames() != (int)codec_frames.size()) {
            if (!decoder.initStreamGraph(*stream_state, (int)codec_frames.size(), *stream_graph)) {
                return false;
            }
        }
        decoded = decoder.decodeStream(*stream_state, *stream_graph, codec_frames, threads, audio);
    } else {
        decoded = decoder.decode(codec_frames, threads, audio);
    }
    if (!decoded) {
        return false;
    }
    const int64_t decoded_us = ggml_time_us();
    bool first_chunk = false;
    double inter_ms = 0.0;
    if (metrics) {
        inter_ms = metrics->record_codec_chunk(decoded_us, first_chunk);
    }
    const double elapsed_ms = (double)(decoded_us - t_start) / 1000.0;
    const double audio_s =
        codec.sampleRate() > 0 ? (double)audio.size() / (double)codec.sampleRate() : 0.0;
    const double elapsed_s = elapsed_ms / 1000.0;
    if (metrics) {
        metrics->add_codec_work(elapsed_s, audio_s);
    }
    if (!audio_pp.writeDecodedAudio(
            audio, history_frames, final_chunk,
            [&](const std::vector<float>& processed) { return outputs.write_audio(processed); })) {
        return false;
    }

    const double rtf = audio_s > 0.0 ? elapsed_s / audio_s : 0.0;
    const double rtfx = elapsed_s > 0.0 ? audio_s / elapsed_s : 0.0;
    if (verbose && (chunk_index < 4 || chunk_index % 10 == 0)) {
        const char* label = run_label ? run_label : "stream";
        if (metrics && first_chunk) {
            fprintf(
                stderr,
                "%s codec chunk %d: %zu frames history=%d -> %zu decoded samples in %.2f ms "
                "rtf=%.4f rtfx=%.2f ttfa=%.2f ms%s\n",
                label, chunk_index, chunk.size(), history_frames, audio.size(), elapsed_ms, rtf,
                rtfx, metrics->ttfa_ms, final_chunk ? " (final)" : "");
        } else if (metrics) {
            fprintf(
                stderr,
                "%s codec chunk %d: %zu frames history=%d -> %zu decoded samples in %.2f ms "
                "rtf=%.4f rtfx=%.2f inter=%.2f ms%s\n",
                label, chunk_index, chunk.size(), history_frames, audio.size(), elapsed_ms, rtf,
                rtfx, inter_ms, final_chunk ? " (final)" : "");
        } else {
            fprintf(
                stderr,
                "%s codec chunk %d: %zu frames history=%d -> %zu decoded samples in %.2f ms "
                "rtf=%.4f rtfx=%.2f%s\n",
                label, chunk_index, chunk.size(), history_frames, audio.size(), elapsed_ms, rtf,
                rtfx, final_chunk ? " (final)" : "");
        }
    }
    return true;
}

struct codec_read_result {
    std::vector<std::vector<int32_t>> frames;
    int history_frames = 0;
    int chunk_index = 0;
    bool final_read = false;
};

struct codec_stream_worker {
    const nc::NanoCodecModel& codec;
    nc::NanoCodecDecoder& decoder;
    int threads = 1;
    stream_audio_outputs& outputs;
    AudioPostProcessor audio_pp;
    nc::NanoCodecStreamState& stream_state;
    std::map<int, nc::NanoCodecStreamGraph>& stream_graphs;
    stream_run_metrics* metrics = nullptr;
    const char* run_label = "stream";
    int chunk_size = 3;
    int history_size = 1;
    int future_size = 1;
    bool true_stateful = true;
    bool verbose = false;
    size_t max_buffered_frames = 16;

    std::vector<std::vector<int32_t>> audio_codes;
    std::mutex mutex;
    std::condition_variable has_work;
    std::condition_variable has_room;
    std::condition_variable first_audio;
    std::thread worker;
    bool input_closed = false;
    bool abort_requested = false;
    bool failed = false;
    bool is_last_token_in = false;
    bool send_final_audio = false;
    bool final_audio_sent = false;
    // Failure reporting must also work after a worker allocation failure.
    char error[256]{};
    int read_idx = 0;
    int write_idx = 0;
    int last_token_id = -1;
    int chunks_done = 0;
    bool first_chunk_taken = false;
    bool first_chunk_done = false;

    codec_stream_worker(
        const nc::NanoCodecModel& codec_, nc::NanoCodecDecoder& decoder_,
        nc::NanoCodecStreamState& stream_state_,
        std::map<int, nc::NanoCodecStreamGraph>& stream_graphs_, int threads_,
        stream_audio_outputs& outputs_, int samples_per_frame, int chunk_size_, int history_size_,
        int future_frames, int window_samples, size_t queue_depth, bool true_stateful_,
        stream_run_metrics* metrics_, const char* run_label_, bool verbose_)
        : codec(codec_), decoder(decoder_), threads(threads_), outputs(outputs_),
          audio_pp(samples_per_frame, future_frames, window_samples), stream_state(stream_state_),
          stream_graphs(stream_graphs_), metrics(metrics_),
          run_label(run_label_ ? run_label_ : "stream"), chunk_size(std::max(1, chunk_size_)),
          history_size(std::max(0, history_size_)), future_size(std::max(0, future_frames)),
          true_stateful(true_stateful_), verbose(verbose_) {
        max_buffered_frames = std::max<size_t>(1, queue_depth) * (size_t)chunk_size +
                              (size_t)history_size + (size_t)future_size + 1;
    }

    ~codec_stream_worker() {
        // Exceptions on the producer (including prefetch launch) bypass the
        // ordinary return paths. Wake the worker before destroying its inputs.
        if (worker.joinable())
            cancel();
    }

    void start() { worker = std::thread(&codec_stream_worker::run, this); }

    bool write_frame(const std::vector<int32_t>& frame) {
        const ggml_nvtx::range nvtx_range("magpietts_stream_queue_write_frame");
        std::unique_lock<std::mutex> lock(mutex);
        has_room.wait(lock, [&] {
            const int buffered = write_idx - read_idx;
            return buffered < (int)max_buffered_frames || failed || abort_requested || input_closed;
        });
        if (failed || abort_requested || input_closed) {
            return false;
        }
        audio_codes.push_back(frame);
        ++write_idx;
        has_work.notify_one();
        return true;
    }

    bool is_failed() {
        std::lock_guard<std::mutex> lock(mutex);
        return failed;
    }

    bool first_audio_done() {
        std::lock_guard<std::mutex> lock(mutex);
        return first_chunk_done;
    }

    // Block the producer until the first audio chunk is decoded, so a decoder step that occupies
    // the whole GPU does not delay first audio.
    void wait_first_audio() {
        std::unique_lock<std::mutex> lock(mutex);
        first_audio.wait(lock, [&] {
            return first_chunk_done || failed || abort_requested || input_closed ||
                   (!first_chunk_taken && !has_tokens_locked());
        });
    }

    std::vector<int32_t> eos_frame() const {
        static const int32_t nemo_eos[8] = {621, 1455, 1184, 1038, 463, 377, 1536, 1742};
        std::vector<int32_t> frame(codec.numCodebooks(), 0);
        for (int c = 0; c < codec.numCodebooks(); ++c) {
            int32_t token = c < 8 ? nemo_eos[c] : 0;
            if (token < 0 || token >= codec.codebookSize()) {
                token = 0;
            }
            frame[c] = token;
        }
        return frame;
    }

    std::vector<int32_t> silence_frame() const {
        static const int32_t nemo_silence[8] = {621, 1455, 1184, 1038, 463, 377, 1536, 1742};
        std::vector<int32_t> frame(codec.numCodebooks(), 0);
        for (int c = 0; c < codec.numCodebooks(); ++c) {
            int32_t token = c < 8 ? nemo_silence[c] : 0;
            if (token < 0 || token >= codec.codebookSize()) {
                token = 0;
            }
            frame[c] = token;
        }
        return frame;
    }

    void finish_tokens() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!is_last_token_in) {
            last_token_id = write_idx;
            is_last_token_in = true;
            for (int i = 0; i < future_size; ++i) {
                audio_codes.push_back(eos_frame());
                ++write_idx;
            }
        }
        input_closed = true;
        has_work.notify_one();
    }

    void close_input() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            input_closed = true;
        }
        has_work.notify_one();
    }

    bool join() {
        close_input();
        if (worker.joinable()) {
            worker.join();
        }

        std::lock_guard<std::mutex> lock(mutex);
        if (failed && error[0] && !(metrics && metrics->cancelled)) {
            fprintf(stderr, "codec worker failed: %s\n", error);
        }
        return !failed;
    }

    void cancel() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            abort_requested = true;
            input_closed = true;
        }
        has_work.notify_all();
        has_room.notify_all();
        first_audio.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
    }

    void set_failed(const char* message) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            failed = true;
            if (!error[0])
                std::snprintf(error, sizeof(error), "%s", message);
            input_closed = true;
        }
        has_work.notify_all();
        has_room.notify_all();
        first_audio.notify_all();
    }

    bool has_tokens_locked() const {
        const int diff = write_idx - read_idx;
        if (true_stateful) {
            if (diff <= 0) {
                return false;
            }
            if (is_last_token_in || input_closed) {
                return true;
            }
            return diff >= chunk_size;
        }
        if (diff <= future_size) {
            return false;
        }
        if (read_idx == 0 && diff > future_size) {
            return true;
        }
        if (read_idx == 1 && diff > future_size) {
            return true;
        }
        if (is_last_token_in && diff > future_size) {
            return true;
        }
        return diff >= chunk_size;
    }

    codec_read_result read_tokens_locked() {
        codec_read_result out;
        const int end = write_idx;
        if (true_stateful) {
            if (end <= read_idx) {
                return out;
            }
            const int chunk_end = std::min(end, read_idx + chunk_size);
            out.history_frames = 0;
            out.chunk_index = chunks_done;
            out.final_read = is_last_token_in && last_token_id <= chunk_end;
            out.frames.assign(audio_codes.begin() + read_idx, audio_codes.begin() + chunk_end);
            read_idx = chunk_end;
            has_room.notify_one();
            return out;
        }
        if (end - read_idx <= future_size) {
            return out;
        }
        const int start = std::max(0, read_idx - history_size);
        out.history_frames = read_idx - start;
        out.chunk_index = chunks_done;
        out.final_read = is_last_token_in && last_token_id <= end;
        out.frames.assign(audio_codes.begin() + start, audio_codes.begin() + end);
        read_idx = end - future_size;
        has_room.notify_one();
        return out;
    }

    bool next_work(codec_read_result& item, bool& flush_final) {
        const ggml_nvtx::range nvtx_range("magpietts_stream_worker_next_work");
        std::unique_lock<std::mutex> lock(mutex);
        has_work.wait(lock, [&] {
            return abort_requested || send_final_audio || input_closed || has_tokens_locked();
        });
        if (abort_requested) {
            return false;
        }
        if (has_tokens_locked()) {
            item = read_tokens_locked();
            first_chunk_taken = true;
            return !item.frames.empty();
        }
        if (send_final_audio) {
            send_final_audio = false;
            final_audio_sent = true;
            flush_final = true;
            return true;
        }
        if (input_closed) {
            return false;
        }
        return false;
    }

    void run() {
        const ggml_nvtx::range nvtx_range("magpietts_stream_codec_worker_run");
        if (verbose) {
            fprintf(
                stderr,
                "codec worker started: chunk_size=%d history=%d future=%d max_buffered=%zu\n",
                chunk_size, history_size, future_size, max_buffered_frames);
        }
        try {
            for (;;) {
                codec_read_result item;
                bool flush_final = false;
                if (!next_work(item, flush_final)) {
                    break;
                }
                if (flush_final) {
                    if (!audio_pp.flush([&](const std::vector<float>& processed) {
                            return outputs.write_audio(processed);
                        })) {
                        set_failed("failed to flush final audio");
                        return;
                    }
                    continue;
                }
                nc::NanoCodecStreamGraph* stream_graph = nullptr;
                if (true_stateful) {
                    stream_graph = &stream_graphs[(int)item.frames.size()];
                }
                if (!decode_and_stream_chunk(
                        codec, decoder, true_stateful ? &stream_state : nullptr, stream_graph,
                        item.frames, threads, outputs, audio_pp, metrics, run_label,
                        item.chunk_index, item.history_frames, item.final_read, verbose)) {
                    set_failed("decode or audio output failed");
                    return;
                }
                ++chunks_done;
                if (chunks_done == 1) {
                    std::lock_guard<std::mutex> lock(mutex);
                    first_chunk_done = true;
                    first_audio.notify_all();
                }
                if (item.final_read) {
                    std::lock_guard<std::mutex> lock(mutex);
                    send_final_audio = true;
                    has_work.notify_one();
                }
            }

            bool should_flush = false;
            {
                std::lock_guard<std::mutex> lock(mutex);
                should_flush = !abort_requested && !failed && !final_audio_sent;
            }
            if (should_flush && !audio_pp.flush([&](const std::vector<float>& processed) {
                    return outputs.write_audio(processed);
                })) {
                set_failed("failed to flush overlap audio");
                return;
            }
        }
        catch (const std::exception& e) {
            set_failed(e.what());
            return;
        }
        catch (...) {
            set_failed("unknown exception");
            return;
        }
        if (verbose) {
            fprintf(stderr, "codec worker stopped after %d chunks\n", chunks_done);
        }
    }
};

static bool
stream_magpie_to_audio(
    magpietts_model& magpie, const nc::NanoCodecModel& codec, MagpieStreamingWorkspace& workspace,
    magpie_stream_params& params, const std::vector<std::vector<int32_t>>& input_token_chunks,
    stream_audio_outputs& outputs, stream_run_metrics& metrics, const char* run_label,
    bool write_codes) {
    const ggml_nvtx::range nvtx_range("magpietts_stream_magpie_to_audio");
    // Request overrides are applied to this copy; the loaded model is shared across requests.
    magpietts_hparams h = magpie.hparams;
    const std::vector<std::vector<int32_t>> token_chunks =
        select_token_chunks(params, input_token_chunks);
    if (token_chunks.empty()) {
        fprintf(stderr, "text token chunk list is empty\n");
        return false;
    }
    const size_t total_text_tokens = token_count(token_chunks);
    const bool longform_active = token_chunks.size() > 1;
    if (params.speaker < 0 || params.speaker >= h.baked_speakers) {
        fprintf(stderr, "speaker must be in [0, %d]\n", h.baked_speakers - 1);
        return false;
    }
    if (h.audio_codebooks != codec.numCodebooks()) {
        fprintf(
            stderr, "MagpieTTS emits %d codebooks but NanoCodec expects %d\n", h.audio_codebooks,
            codec.numCodebooks());
        return false;
    }
    if (params.steps > 0) {
        h.max_decoder_steps = params.steps;
    }
    if (params.top_k > 0) {
        h.top_k = params.top_k;
    }
    if (!std::isnan(params.temperature)) {
        h.temperature = params.temperature;
    }
    if (!std::isnan(params.cfg_scale)) {
        h.cfg_scale = params.cfg_scale;
    }
    if (params.seed < 0) {
        params.seed = (int)time(nullptr);
    }

    const int stateful_history_frames = codec.decoderLeftContextFrames();
    const int64_t stateful_history_samples = codec.decoderLeftContextSamples();
    if (params.use_stateful_codec) {
        params.codec_history_frames = 0;
        params.codec_future_frames = 0;
    } else if (params.codec_history_frames < 0) {
        params.codec_history_frames = 1;
    }

    std::mt19937 rng((uint32_t)params.seed);
    std::mt19937 boundary_silence_rng((uint32_t)params.seed ^ 0x9E3779B9u);
    std::uniform_int_distribution<int> boundary_silence_dist(6, 10);
    bool use_cuda_lt = false;
    if (params.use_local_transformer &&
        !magpietts_resolve_lt_backend(magpie, params.lt_backend, use_cuda_lt)) {
        return false;
    }
    bool use_cuda_sampling = false;
    if (!magpietts_resolve_sampling_backend(magpie, params.sampling_backend, use_cuda_sampling)) {
        return false;
    }
    if (params.sampling_backend == MAGPIETTS_BACKEND_AUTO && params.use_local_transformer &&
        !use_cuda_lt) {
        use_cuda_sampling = false;
    }
    if (params.use_local_transformer && !use_cuda_lt && use_cuda_sampling) {
        fprintf(
            stderr,
            "--lt-backend cpu with --sampling-backend cuda is not supported when the local "
            "transformer is enabled\n");
        return false;
    }
    const char* local_transformer_effective =
        params.use_local_transformer ? (use_cuda_lt ? "cuda" : "cpu") : "off";
    const double codec_fps = codec.samplesPerFrame() > 0
                                 ? (double)codec.sampleRate() / (double)codec.samplesPerFrame()
                                 : 0.0;
    const int window_samples = (int)((int64_t)codec.sampleRate() * params.window_ms / 1000);
    const char* label = run_label ? run_label : "stream";
    const char* logit_dump_path = std::getenv("MAGPIETTS_LOGIT_DUMP");
    const char* forced_codes_path = std::getenv("MAGPIETTS_FORCE_CODES");
    std::vector<std::vector<int32_t>> forced_code_frames;
    if (std::strcmp(label, "stream") == 0 &&
        !load_forced_code_frames(forced_codes_path, h.audio_codebooks, forced_code_frames)) {
        return false;
    }
    if (params.verbose) {
        fprintf(
            stderr,
            "%s encoding %zu text tokens in %zu chunk(s) longform=%s with speaker=%d seed=%d; "
            "audio worker chunk=%d history=%d "
            "future=%d "
            "stateful=%s kv-cache=%s lt-backend=%s effective=%s lt-precision=%s "
            "sampling-backend=%s effective=%s managed=%s "
            "rf=%d frames/%lld samples hanning window=%d ms (%d samples, %.2f fps)\n",
            label, total_text_tokens, token_chunks.size(), longform_active ? "on" : "off",
            params.speaker, params.seed, params.chunk_frames, params.codec_history_frames,
            params.codec_future_frames, params.use_stateful_codec ? "yes" : "no",
            params.use_kv_cache ? "yes" : "no",
            magpietts_backend_preference_name(params.lt_backend), local_transformer_effective,
            params.lt_fp32 ? "fp32" : "native",
            magpietts_backend_preference_name(params.sampling_backend),
            use_cuda_sampling ? "cuda" : "cpu", magpie.cuda_unified_memory ? "on" : "off",
            stateful_history_frames, (long long)stateful_history_samples, params.window_ms,
            window_samples, codec_fps);
    }

    metrics.begin();
    outputs.metrics = &metrics;

    if (!workspace.beginRequest(params.threads, use_cuda_sampling, h.stacked_audio_codebooks())) {
        return false;
    }
    LocalCodebookSampler* local_sampler = nullptr;
    if (params.use_local_transformer) {
        local_sampler = workspace.localSampler(use_cuda_lt, params.lt_fp32, params.threads);
        if (!local_sampler) {
            return false;
        }
        if (!workspace.prewarmLocalTransformer(
                *local_sampler, use_cuda_lt, params.lt_fp32, params.use_cfg, params.verbose)) {
            return false;
        }
    }

    std::vector<float>& text_cond = workspace.text_cond;
    magpietts_backend_tensor& text_cond_device = workspace.text_cond_device;
    magpietts_backend_tensor& cond_hidden_device = workspace.cond_hidden_device;
    magpietts_backend_tensor& uncond_hidden_device = workspace.uncond_hidden_device;
    DecoderKvCache& cond_kv = workspace.cond_kv;
    DecoderKvCache& uncond_kv = workspace.uncond_kv;
    DecoderCrossKvCache& cond_cross_kv = workspace.cond_cross_kv;
    MagpieDecoder& decoder = workspace.decoder;
    MagpieEncoder& encoder = workspace.encoder;

    stream_code_writer code_writer;
    if (!code_writer.open(write_codes ? params.codes_out : std::string())) {
        return false;
    }

    codec_stream_worker codec_worker(
        codec, workspace.codec_decoder, workspace.codec_stream_state, workspace.codec_stream_graphs,
        params.codec_threads, outputs, codec.samplesPerFrame(), params.chunk_frames,
        params.codec_history_frames, params.codec_future_frames, window_samples,
        (size_t)params.codec_queue_depth, params.use_stateful_codec, &metrics, label,
        params.verbose);
    codec_worker.start();
    if (params.verbose) {
        fprintf(
            stderr, "%s MagpieTTS producer and %s NanoCodec worker are running in parallel\n",
            label, params.use_stateful_codec ? "fast stateful" : "rolling-window");
    }

    auto cancel_worker = [&]() -> bool {
        codec_worker.cancel();
        return false;
    };

    int frames_generated = 0;
    bool first_audio_pending = true;  // see codec_stream_worker::wait_first_audio
    int decoder_frames_generated = 0;
    MagpieLongformAttentionPriorState attention_prior;
    std::vector<int32_t> prior_text_tokens;
    std::vector<float> history_text_context;
    int history_text_context_len = 0;
    MagpiePinnedHostScratch text_context_staging;

    // Longform chunk prefetch: while chunk k is being generated, a helper thread runs chunk k+1's
    // encoder pass, cross K/V build and baked-context prefill on the workspace's side backend.
    // Everything it needs is known ahead except the text history length, which depends on where
    // the attention prior leaves chunk k; it is speculated with the default window and verified
    // at the boundary (any mismatch falls back to the regular synchronous path).
    struct chunk_prefetch_state {
        bool ok = false;
        size_t chunk_index = 0;
        int text_len = 0;
        std::vector<int32_t> text_window;
        std::vector<float> text_cond;
        std::vector<float> prior;
        bool collect_alignment = false;
        std::vector<float> alignment;
    } chunk_prefetch;
    // Destroy first so exceptional exits also wait for writes to chunk_prefetch.
    std::future<void> prefetch_task;
    const bool prefetch_enabled = longform_active && use_cuda_sampling &&
                                  params.use_local_transformer && params.use_cfg &&
                                  params.use_kv_cache && h.dec_kernel == 1 &&
                                  token_chunks.size() > 1 && workspace.ensurePrefetchBackend();
    int prefetch_max_window = 0;
    if (longform_active && params.use_kv_cache) {
        // Size the cross caches once for the widest text window so the persistent decoder
        // runtime (built on the cross cache buffer) survives every chunk transition.
        int max_window = 0;
        size_t seen = 0;
        for (const auto& chunk : token_chunks) {
            const int cur = (int)chunk.size();
            const int hist = std::min<int>(
                {(int)std::min<size_t>(seen, (size_t)1 << 30), cur, 20,
                 std::max(0, h.n_ctx - cur)});
            max_window = std::max(max_window, hist + cur);
            seen += chunk.size();
        }
        if (max_window > 0 && !cond_cross_kv.init(magpie, max_window)) {
            return cancel_worker();
        }
        if (prefetch_enabled && max_window > 0 &&
            !workspace.prefetch_cross_kv.init(magpie, max_window)) {
            return cancel_worker();
        }
        prefetch_max_window = max_window;
    }
    int absolute_token_offset = 0;
    auto start_chunk_prefetch = [&](size_t next_index, const std::vector<int32_t>& current_tokens) {
        if (!prefetch_enabled || prefetch_task.valid() || next_index >= token_chunks.size()) {
            return;
        }
        const std::vector<int32_t>& next_tokens = token_chunks[next_index];
        if (next_tokens.empty() || (int)next_tokens.size() > h.n_ctx) {
            return;
        }
        // Speculate the history with the default window (mirrors the chunk loop with
        // required_history = 0, its usual value).
        const size_t prior_size = prior_text_tokens.size() + current_tokens.size();
        const int max_history = std::max(0, h.n_ctx - (int)next_tokens.size());
        const int history_len = std::min<int>(
            {(int)std::min<size_t>(prior_size, (size_t)1 << 30), (int)next_tokens.size(), 20,
             max_history});
        const int left_offset = absolute_token_offset + (int)current_tokens.size() - history_len;
        std::vector<int32_t> window;
        window.reserve((size_t)history_len + next_tokens.size());
        if (history_len > 0) {
            const int from_current = std::min<int>(history_len, (int)current_tokens.size());
            const int from_prior = history_len - from_current;
            if (from_prior > 0) {
                window.insert(
                    window.end(), prior_text_tokens.end() - from_prior, prior_text_tokens.end());
            }
            window.insert(window.end(), current_tokens.end() - from_current, current_tokens.end());
        }
        window.insert(window.end(), next_tokens.begin(), next_tokens.end());
        const int text_len = (int)window.size();
        MagpieLongformAttentionPriorState speculative;
        speculative.beginChunk(h, left_offset, text_len, (int)next_tokens.size(), false);
        chunk_prefetch.chunk_index = next_index;
        chunk_prefetch.text_len = text_len;
        chunk_prefetch.text_window = window;
        chunk_prefetch.prior.clear();
        if (const std::vector<float>* prior = speculative.priorForStep(h, text_len)) {
            chunk_prefetch.prior = *prior;
        }
        chunk_prefetch.collect_alignment = speculative.shouldCollect(h, 0, text_len);
        chunk_prefetch.alignment.clear();
        chunk_prefetch.ok = false;
        std::vector<float> history_context = history_text_context;
        const int history_context_len = history_text_context_len;
        const int current_len = (int)next_tokens.size();
        const int speaker = params.speaker;
        const int threads = params.threads;
        auto prefetch = [&, window, history_context, history_context_len, current_len, text_len,
                         speaker, threads, prefetch_max_window]() {
            const ggml_nvtx::range nvtx_range("magpietts_stream_chunk_prefetch");
            MagpieStreamingWorkspace& ws = workspace;
            // pinned staging sized once for the widest window (cudaMallocHost holds the driver
            // lock)
            ws.prefetch_staging.reserve(
                magpie,
                (size_t)h.n_embd * (size_t)std::max(text_len, prefetch_max_window) * sizeof(float));
            if (!encoder.evalDevice(
                    window, threads, ws.prefetch_text_cond_device, ws.prefetch_backend,
                    &ws.prefetch_encoder_allocr)) {
                return;
            }
            std::vector<float>& cond = chunk_prefetch.text_cond;
            cond.resize((size_t)h.n_embd * (size_t)text_len);
            magpietts_backend_tensor_get_staged(
                magpie, ws.prefetch_staging, ws.prefetch_text_cond_device.tensor, cond.data(), 0,
                cond.size() * sizeof(float));
            if (!splice_longform_history_context(
                    cond, text_len, current_len, h.n_embd, history_context, history_context_len)) {
                return;
            }
            if (text_len > current_len) {
                magpietts_backend_tensor_set_staged(
                    magpie, ws.prefetch_staging, ws.prefetch_text_cond_device.tensor, cond.data(),
                    0, cond.size() * sizeof(float));
            }
            if (!ws.prefetch_cond_hidden.alloc2d(
                    magpie, GGML_TYPE_F32, h.n_embd, 1, "prefetch_hidden_cond") ||
                !ws.prefetch_uncond_hidden.alloc2d(
                    magpie, GGML_TYPE_F32, h.n_embd, 1, "prefetch_hidden_uncond")) {
                return;
            }
            std::vector<std::vector<int32_t>> bos_codes((size_t)h.audio_codebooks);
            for (auto& codes : bos_codes) {
                codes.assign((size_t)h.frame_stacking_factor, h.audio_bos_id);
            }
            magpietts_decoder_attention attention;
            attention.prior = chunk_prefetch.prior.empty() ? nullptr : &chunk_prefetch.prior;
            attention.alignment_scores =
                chunk_prefetch.collect_alignment ? &chunk_prefetch.alignment : nullptr;
            ws.prefetch_cross_kv.clear();
            chunk_prefetch.ok = decoder.prefillPair(
                cond, text_len, bos_codes, speaker, threads, ws.prefetch_cond_kv,
                ws.prefetch_uncond_kv, &ws.prefetch_text_cond_device, &ws.prefetch_cond_hidden,
                &ws.prefetch_uncond_hidden, &ws.prefetch_cross_kv,
                (attention.prior || attention.alignment_scores) ? &attention : nullptr,
                ws.prefetch_staging, ws.prefetch_backend, &ws.prefetch_prefill_allocr,
                &ws.prefetch_cross_allocr);
        };
        prefetch_task = std::async(std::launch::async, std::move(prefetch));
    };
    const int64_t t_start = ggml_time_us();
    metrics.decoder.begin(t_start);
    {
        const ggml_nvtx::range nvtx_loop("magpietts_stream_generation_loop");
        for (size_t chunk_index = 0; chunk_index < token_chunks.size(); ++chunk_index) {
            const std::vector<int32_t>& current_tokens = token_chunks[chunk_index];
            if (current_tokens.empty()) {
                continue;
            }
            if ((int)current_tokens.size() > h.n_ctx) {
                fprintf(
                    stderr, "%s text chunk %zu has %zu tokens, exceeding model context %d\n", label,
                    chunk_index, current_tokens.size(), h.n_ctx);
                return cancel_worker();
            }

            const int max_history = std::max(0, h.n_ctx - (int)current_tokens.size());
            const int default_history = std::min<int>(
                {(int)prior_text_tokens.size(), (int)current_tokens.size(), 20, max_history});
            int required_history = 0;
            if (chunk_index > 0 && attention_prior.initialized()) {
                const int last_abs = attention_prior.lastAttendedAbsolute();
                if (last_abs >= 0 && last_abs < absolute_token_offset) {
                    required_history = absolute_token_offset - last_abs;
                }
            }
            const int history_len = std::min<int>(
                (int)prior_text_tokens.size(),
                std::min(max_history, std::max(default_history, required_history)));
            const int left_offset = absolute_token_offset - history_len;

            std::vector<int32_t> text_window;
            text_window.reserve((size_t)history_len + current_tokens.size());
            if (history_len > 0) {
                text_window.insert(
                    text_window.end(), prior_text_tokens.end() - history_len,
                    prior_text_tokens.end());
            }
            text_window.insert(text_window.end(), current_tokens.begin(), current_tokens.end());
            const int text_len = (int)text_window.size();
            const bool first_text_chunk = chunk_index == 0;
            const bool final_text_chunk = chunk_index + 1 == token_chunks.size();

            if (params.verbose && longform_active) {
                fprintf(
                    stderr,
                    "%s longform text chunk %zu/%zu: current=%zu history=%d window=%d "
                    "left_offset=%d absolute_start=%d\n",
                    label, chunk_index + 1, token_chunks.size(), current_tokens.size(), history_len,
                    text_len, left_offset, absolute_token_offset);
            }

            text_cond.clear();
            cond_kv.clear();
            uncond_kv.clear();
            cond_cross_kv.clear();
            std::vector<std::vector<int32_t>> audio_codes(h.audio_codebooks);
            for (int c = 0; c < h.audio_codebooks; ++c) {
                audio_codes[c].assign((size_t)h.frame_stacking_factor, h.audio_bos_id);
            }
            attention_prior.beginChunk(
                h, left_offset, text_len, (int)current_tokens.size(), first_text_chunk);

            const int64_t encoder_start_us = ggml_time_us();
            bool adopted_prefetch = false;
            if (prefetch_task.valid()) {
                prefetch_task.get();  // join and propagate any worker exception
                const std::vector<float>* live_prior = attention_prior.priorForStep(h, text_len);
                const bool prior_matches = live_prior ? (*live_prior == chunk_prefetch.prior)
                                                      : chunk_prefetch.prior.empty();
                adopted_prefetch = chunk_prefetch.ok && chunk_prefetch.chunk_index == chunk_index &&
                                   chunk_prefetch.text_window == text_window && prior_matches &&
                                   chunk_prefetch.collect_alignment ==
                                       attention_prior.shouldCollect(h, 0, text_len);
                if (params.verbose) {
                    fprintf(
                        stderr, "%s text chunk %zu/%zu prefetch %s\n", label, chunk_index + 1,
                        token_chunks.size(),
                        adopted_prefetch
                            ? "adopted"
                            : (chunk_prefetch.ok ? "discarded (history/prior differ)" : "failed"));
                }
            }
            if (adopted_prefetch) {
                text_cond = chunk_prefetch.text_cond;
                if (!text_cond_device.alloc2d(
                        magpie, GGML_TYPE_F32, h.n_embd, text_len, "text_cond_device")) {
                    return cancel_worker();
                }
                ggml_backend_tensor_copy_async(
                    magpie.backend, magpie.backend, workspace.prefetch_text_cond_device.tensor,
                    text_cond_device.tensor);
                if (params.use_local_transformer) {
                    if (!cond_hidden_device.alloc2d(
                            magpie, GGML_TYPE_F32, h.n_embd, 1, "decoder_hidden_cond_device")) {
                        return cancel_worker();
                    }
                    if (params.use_cfg &&
                        !uncond_hidden_device.alloc2d(
                            magpie, GGML_TYPE_F32, h.n_embd, 1, "decoder_hidden_uncond_device")) {
                        return cancel_worker();
                    }
                }
            } else if (use_cuda_sampling) {
                if (!encoder.evalDevice(text_window, params.threads, text_cond_device)) {
                    return cancel_worker();
                }
                if (longform_active) {
                    text_cond.resize((size_t)h.n_embd * (size_t)text_len);
                    magpietts_backend_tensor_get_staged(
                        magpie, text_context_staging, text_cond_device.tensor, text_cond.data(), 0,
                        text_cond.size() * sizeof(float));
                }
                if (params.use_local_transformer) {
                    if (!cond_hidden_device.alloc2d(
                            magpie, GGML_TYPE_F32, h.n_embd, 1, "decoder_hidden_cond_device")) {
                        return cancel_worker();
                    }
                    if (params.use_cfg &&
                        !uncond_hidden_device.alloc2d(
                            magpie, GGML_TYPE_F32, h.n_embd, 1, "decoder_hidden_uncond_device")) {
                        return cancel_worker();
                    }
                }
            } else if (!encoder.eval(text_window, params.threads, text_cond)) {
                return cancel_worker();
            }
            if (longform_active) {
                if (!first_text_chunk && !adopted_prefetch) {
                    if (!splice_longform_history_context(
                            text_cond, text_len, (int)current_tokens.size(), h.n_embd,
                            history_text_context, history_text_context_len)) {
                        return cancel_worker();
                    }
                    if (use_cuda_sampling && history_len > 0) {
                        magpietts_backend_tensor_set_staged(
                            magpie, text_context_staging, text_cond_device.tensor, text_cond.data(),
                            0, text_cond.size() * sizeof(float));
                    }
                }
                history_text_context = text_cond;
                history_text_context_len = text_len;
            }
            metrics.encoder_ms += (double)(ggml_time_us() - encoder_start_us) / 1000.0;

            int chunk_frames_generated = 0;
            int near_end_frames = 0;
            bool suppress_nonfinal_codec_output = false;
            int suppressed_nonfinal_frames = 0;
            const int max_decoder_positions =
                (h.max_decoder_steps + h.frame_stacking_factor - 1) / h.frame_stacking_factor;
            for (int step = 0; step < max_decoder_positions; ++step) {
                const ggml_nvtx::range nvtx_step("magpietts_stream_generation_step");
                if (step == 3 && !final_text_chunk) {
                    // Past the first audio chunk (TTFA); the prefetch shares the GPU with the
                    // decoder steps, so keep it off the very first ones.
                    start_chunk_prefetch(chunk_index + 1, current_tokens);
                }
                const int frames_remaining = h.max_decoder_steps - step * h.frame_stacking_factor;
                if (frames_remaining <= 0) {
                    break;
                }
                if (codec_worker.is_failed()) {
                    codec_worker.join();
                    return false;
                }
                if (params.verbose && step % 10 == 0) {
                    fprintf(
                        stderr, "%s generating codec frame %d/%d for text chunk %zu/%zu\n", label,
                        step, max_decoder_positions, chunk_index + 1, token_chunks.size());
                }

                decoder_result cond;
                decoder_result uncond;
                cond.logits_required = !params.use_local_transformer;
                uncond.logits_required = !params.use_local_transformer;
                const bool forbid_eos = step * h.frame_stacking_factor < h.min_generated_frames;
                std::vector<int32_t> next_codes;
                std::vector<int32_t> argmax_codes;
                std::vector<float> alignment_scores;
                magpietts_decoder_attention decoder_attention;
                decoder_attention.prior = attention_prior.priorForStep(h, text_len);
                // the alignment feeds the NEXT step's prior only: read it back after the sampler
                decoder_attention.defer_alignment =
                    use_cuda_sampling && params.use_local_transformer;
                if (attention_prior.shouldCollect(h, step, text_len)) {
                    decoder_attention.alignment_scores = &alignment_scores;
                }
                const magpietts_decoder_attention* decoder_attention_arg =
                    (decoder_attention.prior || decoder_attention.alignment_scores)
                        ? &decoder_attention
                        : nullptr;
                const int sample_frame_index = decoder_frames_generated;

                if (use_cuda_sampling) {
                    if (params.use_local_transformer) {
                        bool decode_ok = false;
                        if (adopted_prefetch && step == 0) {
                            // The prefetched baked-context prefill is this chunk's first step.
                            decode_ok = decoder.adoptPrefill(
                                workspace.prefetch_cond_kv, workspace.prefetch_uncond_kv,
                                workspace.prefetch_cross_kv, cond_kv, uncond_kv, cond_cross_kv,
                                text_len, max_decoder_positions);
                            if (decode_ok) {
                                ggml_backend_tensor_copy_async(
                                    magpie.backend, magpie.backend,
                                    workspace.prefetch_cond_hidden.tensor,
                                    cond_hidden_device.tensor);
                                ggml_backend_tensor_copy_async(
                                    magpie.backend, magpie.backend,
                                    workspace.prefetch_uncond_hidden.tensor,
                                    uncond_hidden_device.tensor);
                                if (decoder_attention.alignment_scores) {
                                    alignment_scores = chunk_prefetch.alignment;
                                }
                            } else if (params.verbose) {
                                fprintf(
                                    stderr, "%s prefetched prefill rejected; running it inline\n",
                                    label);
                            }
                        }
                        if (!decode_ok) {
                            decode_ok =
                                params.use_cfg
                                    ? (params.use_kv_cache
                                           ? decoder.evalCachedPair(
                                                 text_cond, text_len, audio_codes, params.speaker,
                                                 params.threads, cond_kv, uncond_kv, cond, uncond,
                                                 max_decoder_positions, nullptr, &text_cond_device,
                                                 &cond_hidden_device, &uncond_hidden_device,
                                                 &cond_cross_kv, decoder_attention_arg)
                                           : decoder.evalPair(
                                                 text_cond, text_len, audio_codes, params.speaker,
                                                 params.threads, cond, uncond, nullptr,
                                                 &text_cond_device, &cond_hidden_device,
                                                 &uncond_hidden_device, decoder_attention_arg))
                                    : (params.use_kv_cache
                                           ? decoder.evalCached(
                                                 text_cond, text_len, audio_codes, params.speaker,
                                                 true, params.threads, cond_kv, cond, nullptr,
                                                 &text_cond_device, &cond_hidden_device,
                                                 &cond_cross_kv, decoder_attention_arg)
                                           : decoder.eval(
                                                 text_cond, text_len, audio_codes, params.speaker,
                                                 true, params.threads, cond, nullptr,
                                                 &text_cond_device, &cond_hidden_device,
                                                 decoder_attention_arg));
                        }
                        if (!decode_ok) {
                            return cancel_worker();
                        }
#if defined(MAGPIETTS_CUDA_SAMPLING)
                        if (local_sampler != &workspace.local_sampler) {
                            // The FP32 local-transformer mirror runs on its own CUDA backend
                            // (stream); the decoder's hidden states are written asynchronously
                            // on the Magpie stream, so finish those before the mirror reads them.
                            ggml_backend_synchronize(magpie.backend);
                        }
                        if (!local_sampler->sampleCuda(
                                cond_hidden_device, uncond_hidden_device, params.use_cfg,
                                h.cfg_scale, h.temperature, h.top_k, forbid_eos,
                                workspace.cudaSampler(), (uint64_t)(uint32_t)params.seed,
                                sample_frame_index, next_codes, argmax_codes)) {
                            return cancel_worker();
                        }
                        if (decoder_attention_arg &&
                            !decoder.completeAlignment(decoder_attention_arg)) {
                            return cancel_worker();
                        }
#else
                        fprintf(
                            stderr, "CUDA sampling was not compiled into this MagpieTTS build\n");
                        return cancel_worker();
#endif
                    } else {
                        magpietts_cuda_sample_request cuda_sample;
#if defined(MAGPIETTS_CUDA_SAMPLING)
                        cuda_sample.sampler = workspace.cudaSampler();
#endif
                        cuda_sample.use_cfg = params.use_cfg;
                        cuda_sample.cfg_scale = h.cfg_scale;
                        cuda_sample.temperature = h.temperature;
                        cuda_sample.top_k = h.top_k;
                        cuda_sample.forbid_audio_eos = forbid_eos;
                        cuda_sample.seed = (uint64_t)(uint32_t)params.seed;
                        cuda_sample.frame_index = sample_frame_index;

                        const bool decode_ok =
                            params.use_cfg
                                ? (params.use_kv_cache
                                       ? decoder.evalCachedPair(
                                             text_cond, text_len, audio_codes, params.speaker,
                                             params.threads, cond_kv, uncond_kv, cond, uncond,
                                             max_decoder_positions, &cuda_sample, &text_cond_device,
                                             nullptr, nullptr, &cond_cross_kv,
                                             decoder_attention_arg)
                                       : decoder.evalPair(
                                             text_cond, text_len, audio_codes, params.speaker,
                                             params.threads, cond, uncond, &cuda_sample,
                                             &text_cond_device, nullptr, nullptr,
                                             decoder_attention_arg))
                                : (params.use_kv_cache
                                       ? decoder.evalCached(
                                             text_cond, text_len, audio_codes, params.speaker, true,
                                             params.threads, cond_kv, cond, &cuda_sample,
                                             &text_cond_device, nullptr, &cond_cross_kv,
                                             decoder_attention_arg)
                                       : decoder.eval(
                                             text_cond, text_len, audio_codes, params.speaker, true,
                                             params.threads, cond, &cuda_sample, &text_cond_device,
                                             nullptr, decoder_attention_arg));
                        if (!decode_ok) {
                            return cancel_worker();
                        }
                        next_codes = std::move(cuda_sample.codes);
                        argmax_codes = std::move(cuda_sample.argmax_codes);
                    }
                    if ((int)next_codes.size() != h.stacked_audio_codebooks() ||
                        (int)argmax_codes.size() != h.stacked_audio_codebooks()) {
                        fprintf(
                            stderr, "CUDA sampler returned an unexpected number of codebooks\n");
                        return cancel_worker();
                    }
                } else {
                    if (params.use_cfg) {
                        const bool pair_ok =
                            params.use_kv_cache
                                ? decoder.evalCachedPair(
                                      text_cond, text_len, audio_codes, params.speaker,
                                      params.threads, cond_kv, uncond_kv, cond, uncond,
                                      max_decoder_positions, nullptr, nullptr, nullptr, nullptr,
                                      &cond_cross_kv, decoder_attention_arg)
                                : decoder.evalPair(
                                      text_cond, text_len, audio_codes, params.speaker,
                                      params.threads, cond, uncond, nullptr, nullptr, nullptr,
                                      nullptr, decoder_attention_arg);
                        if (!pair_ok) {
                            return cancel_worker();
                        }
                    } else {
                        const bool cond_ok =
                            params.use_kv_cache
                                ? decoder.evalCached(
                                      text_cond, text_len, audio_codes, params.speaker, true,
                                      params.threads, cond_kv, cond, nullptr, nullptr, nullptr,
                                      &cond_cross_kv, decoder_attention_arg)
                                : decoder.eval(
                                      text_cond, text_len, audio_codes, params.speaker, true,
                                      params.threads, cond, nullptr, nullptr, nullptr,
                                      decoder_attention_arg);
                        if (!cond_ok) {
                            return cancel_worker();
                        }
                    }

                    if (params.use_local_transformer) {
                        LocalCodebookLogitDump logit_dump;
                        const bool dump_logits = logit_dump_path && logit_dump_path[0] &&
                                                 std::strcmp(label, "stream") == 0 &&
                                                 chunk_index == 0;
                        if (dump_logits) {
                            logit_dump.path = logit_dump_path;
                            logit_dump.label = label;
                            logit_dump.chunk_index = (int)chunk_index;
                            logit_dump.step = step;
                            logit_dump.frame_index = sample_frame_index;
                        }
                        std::vector<int32_t> stacked_forced_codes;
                        const std::vector<int32_t>* forced_codes = nullptr;
                        const size_t first_forced_frame =
                            static_cast<size_t>(step) *
                            static_cast<size_t>(h.frame_stacking_factor);
                        if (chunk_index == 0 && first_forced_frame < forced_code_frames.size()) {
                            if (!magpietts_stack_forced_code_frames(
                                    forced_code_frames, first_forced_frame, h,
                                    stacked_forced_codes)) {
                                return cancel_worker();
                            }
                            forced_codes = &stacked_forced_codes;
                        }
                        if (!local_sampler->sample(
                                cond.hidden_last, uncond.hidden_last, params.use_cfg, h.cfg_scale,
                                h.temperature, h.top_k, forbid_eos, rng, next_codes, argmax_codes,
                                dump_logits ? &logit_dump : nullptr, forced_codes)) {
                            return cancel_worker();
                        }
                    } else {
                        next_codes = MagpieCodebookSampler::sampleParallel(
                            cond.logits_last, uncond.logits_last, h, params.use_cfg, h.cfg_scale,
                            h.temperature, h.top_k, forbid_eos, rng, &argmax_codes);
                    }
                }

                bool end_chunk_after_frame = false;
                bool start_suppressing_after_frame = false;
                bool reached_chunk_end = final_text_chunk;
                bool can_catch_up_nonfinal = false;
                if (decoder_attention.alignment_scores && !alignment_scores.empty()) {
                    attention_prior.update(h, step, text_len, alignment_scores);
                    if (params.verbose) {
                        log_longform_attention_prior_trace(
                            label, (int)chunk_index, step, h, attention_prior);
                    }
                    const int near_end_threshold = 3;
                    const int last_rel = attention_prior.lastAttendedRelative();
                    reached_chunk_end = last_rel >= std::max(0, text_len - 1);
                    if (!final_text_chunk) {
                        can_catch_up_nonfinal = true;
                        if (last_rel >= std::max(0, text_len - near_end_threshold)) {
                            ++near_end_frames;
                        } else {
                            near_end_frames = 0;
                        }
                        if (suppress_nonfinal_codec_output) {
                            end_chunk_after_frame = reached_chunk_end;
                        } else if (
                            near_end_frames >= 1 &&
                            chunk_frames_generated >= h.min_generated_frames) {
                            if (reached_chunk_end) {
                                end_chunk_after_frame = true;
                            } else {
                                start_suppressing_after_frame = true;
                            }
                        }
                    } else if (
                        reached_chunk_end && chunk_frames_generated >= h.min_generated_frames) {
                        end_chunk_after_frame = true;
                    }
                }

                std::vector<std::vector<int32_t>> codec_frames;
                if (!magpietts_unstack_codes(next_codes, h, codec_frames)) {
                    fprintf(stderr, "sampled an invalid stacked MagpieTTS frame\n");
                    return cancel_worker();
                }
                const int eos_lane =
                    forbid_eos ? -1 : magpietts_first_eos_lane(next_codes, argmax_codes, h);
                const bool has_eos = eos_lane >= 0 && eos_lane < frames_remaining;
                bool terminate_after_frame = false;
                if (has_eos) {
                    ggml_nvtx::mark("magpietts_stream_eos");
                    if (params.verbose) {
                        fprintf(
                            stderr, "%s EOS detected at frame %d for text chunk %zu/%zu\n", label,
                            step, chunk_index + 1, token_chunks.size());
                    }
                    if (final_text_chunk || reached_chunk_end || !can_catch_up_nonfinal) {
                        terminate_after_frame = true;
                    }
                    if (!suppress_nonfinal_codec_output) {
                        suppress_nonfinal_codec_output = true;
                        if (params.verbose) {
                            fprintf(
                                stderr,
                                "%s suppressing codec output for text chunk %zu/%zu after "
                                "non-final EOS until attention reaches chunk end "
                                "(relative=%d text_len=%d)\n",
                                label, chunk_index + 1, token_chunks.size(),
                                attention_prior.lastAttendedRelative(), text_len);
                        }
                    }
                }

                bool first_frame = false;
                metrics.record_decoder_frame(ggml_time_us(), first_frame);

                for (int c = 0; c < h.audio_codebooks; ++c) {
                    for (int lane = 0; lane < h.frame_stacking_factor; ++lane) {
                        audio_codes[c].push_back(next_codes[c + lane * h.audio_codebooks]);
                    }
                }

                decoder_frames_generated += h.frame_stacking_factor;
                const int frames_to_emit = magpietts_frames_to_emit(
                    frames_remaining, h.frame_stacking_factor, has_eos ? eos_lane : -1);
                if (!suppress_nonfinal_codec_output) {
                    for (int lane = 0; lane < frames_to_emit; ++lane) {
                        const auto& frame = codec_frames[(size_t)lane];
                        if (!code_writer.write_frame(frame) || !codec_worker.write_frame(frame)) {
                            codec_worker.join();
                            if (!metrics.cancelled)
                                fprintf(stderr, "failed to write streamed codec frame\n");
                            return false;
                        }
                        ++frames_generated;
                        ++chunk_frames_generated;
                    }
                    if (first_audio_pending) {
                        first_audio_pending = false;
                        if (decoder.fusedStepExclusive() && codec.onAccelerator()) {
                            codec_worker.wait_first_audio();
                            first_audio_pending = !codec_worker.first_audio_done();
                        }
                    }
                } else {
                    suppressed_nonfinal_frames += frames_to_emit;
                }
                if (start_suppressing_after_frame) {
                    suppress_nonfinal_codec_output = true;
                    if (params.verbose) {
                        fprintf(
                            stderr,
                            "%s continuing text chunk %zu/%zu without codec output until "
                            "attention reaches chunk end (relative=%d text_len=%d)\n",
                            label, chunk_index + 1, token_chunks.size(),
                            attention_prior.lastAttendedRelative(), text_len);
                    }
                }
                if (end_chunk_after_frame) {
                    if (params.verbose) {
                        fprintf(
                            stderr,
                            "%s ending text chunk %zu/%zu after attention reached chunk end "
                            "(relative=%d text_len=%d suppressed_codec_frames=%d)\n",
                            label, chunk_index + 1, token_chunks.size(),
                            attention_prior.lastAttendedRelative(), text_len,
                            suppressed_nonfinal_frames);
                    }
                    break;
                }
                if (terminate_after_frame) {
                    break;
                }
            }

            if (longform_active && !final_text_chunk) {
                const int boundary_silence_frames = boundary_silence_dist(boundary_silence_rng);
                const std::vector<int32_t> silence = codec_worker.silence_frame();
                for (int i = 0; i < boundary_silence_frames; ++i) {
                    if (!code_writer.write_frame(silence)) {
                        fprintf(stderr, "failed to write streamed silence codec frame\n");
                        return cancel_worker();
                    }
                    ++frames_generated;
                    if (!codec_worker.write_frame(silence)) {
                        codec_worker.join();
                        return false;
                    }
                }
                if (params.verbose) {
                    fprintf(
                        stderr, "%s inserted %d silence codec frames after text chunk %zu/%zu\n",
                        label, boundary_silence_frames, chunk_index + 1, token_chunks.size());
                }
            }

            prior_text_tokens.insert(
                prior_text_tokens.end(), current_tokens.begin(), current_tokens.end());
            absolute_token_offset += (int)current_tokens.size();
        }
    }
    metrics.decoder.finish(
        metrics.decoder.last_event_us > 0 ? metrics.decoder.last_event_us : ggml_time_us());

    if (frames_generated == 0) {
        codec_worker.cancel();
        fprintf(stderr, "no codec frames generated\n");
        return false;
    }

    if (params.flush_partial_chunk) {
        codec_worker.finish_tokens();
    } else {
        codec_worker.close_input();
    }
    if (!codec_worker.join()) {
        return false;
    }

    metrics.generated_frames = frames_generated;
    metrics.finish(outputs.samples_written, codec.sampleRate(), codec_fps);
#if defined(MAGPIETTS_CUDA_SAMPLING)
    // -DLTF_CHAIN_TIMING builds only
    magpietts_decoder_fused_timing_report();
    magpietts_lt_fused_timing_report();
#endif
    const double generation_elapsed_s = (ggml_time_us() - t_start) / 1000000.0;
    const bool warmup = std::strcmp(label, "warmup") == 0;
    if (params.verbose || (params.benchmark && !warmup)) {
        const char* summary_prefix = warmup ? "warmup " : "";
        fprintf(
            stderr,
            "%sgenerated %d codec frames and streamed %zu samples in %.2f s; "
            "encoder_ms=%.2f "
            "decoder_ttft_ms=%.2f decoder_itl_avg_ms=%.2f decoder_itl_min_ms=%.2f "
            "decoder_itl_max_ms=%.2f decoder_itl_p95_ms=%.2f decoder_itl_p99_ms=%.2f "
            "decoder_rtfx=%.2f "
            "codec_ttfa_ms=%.2f codec_icl_avg_ms=%.2f codec_icl_min_ms=%.2f "
            "codec_icl_max_ms=%.2f codec_icl_p95_ms=%.2f codec_icl_p99_ms=%.2f "
            "codec_rtfx=%.2f "
            "e2e_audio_s=%.3f e2e_elapsed_s=%.2f e2e_rtf=%.4f e2e_rtfx=%.2f "
            "e2e_ttfa_ms=%.2f e2e_icl_avg_ms=%.2f e2e_icl_min_ms=%.2f "
            "e2e_icl_max_ms=%.2f e2e_icl_p95_ms=%.2f e2e_icl_p99_ms=%.2f "
            "codec_chunks=%d e2e_chunks=%d\n",
            summary_prefix, frames_generated, outputs.samples_written, generation_elapsed_s,
            metrics.encoder_ms, metrics.decoder.first_event_ms,
            metrics.decoder.inter_event_avg_ms(), metrics.decoder.inter_event_min_value_ms(),
            metrics.decoder.inter_event_max_ms, metrics.decoder.inter_event_p95_ms(),
            metrics.decoder.inter_event_p99_ms(), metrics.decoder_rtfx,
            metrics.codec.first_event_ms, metrics.codec.inter_event_avg_ms(),
            metrics.codec.inter_event_min_value_ms(), metrics.codec.inter_event_max_ms,
            metrics.codec.inter_event_p95_ms(), metrics.codec.inter_event_p99_ms(),
            metrics.codec_rtfx, metrics.audio_s, metrics.e2e_elapsed_s, metrics.e2e_rtf,
            metrics.e2e_rtfx, metrics.e2e.first_event_ms, metrics.e2e.inter_event_avg_ms(),
            metrics.e2e.inter_event_min_value_ms(), metrics.e2e.inter_event_max_ms,
            metrics.e2e.inter_event_p95_ms(), metrics.e2e.inter_event_p99_ms(), metrics.chunks,
            metrics.e2e_chunks);
    }
    return true;
}

bool
MagpieStreamingRuntime::synthesize(
    magpie_stream_params& params, const std::vector<int32_t>& tokens,
    const magpie_pcm_callback& pcm_callback, stream_run_metrics& metrics) {
    return synthesize(params, tokens, pcm_callback, metrics, "riva_tts", false);
}

bool
MagpieStreamingRuntime::synthesize(
    magpie_stream_params& params, const std::vector<int32_t>& tokens,
    const magpie_pcm_callback& pcm_callback, stream_run_metrics& metrics, const char* run_label,
    bool write_codes) {
    return synthesize(
        params, std::vector<std::vector<int32_t>>{tokens}, pcm_callback, metrics, run_label,
        write_codes);
}

bool
MagpieStreamingRuntime::synthesize(
    magpie_stream_params& params, const std::vector<std::vector<int32_t>>& token_chunks,
    const magpie_pcm_callback& pcm_callback, stream_run_metrics& metrics, const char* run_label,
    bool write_codes) {
    if (!impl_) {
        return false;
    }
#if defined(MAGPIETTS_CUDA_SAMPLING)
    MagpieCudaDeviceScope device_scope;
    if (!device_scope.bind(impl_->magpie))
        return false;
#endif
    stream_audio_outputs outputs;
    outputs.sample_rate = impl_->codec.sampleRate();
    outputs.pcm_callback = pcm_callback;
    if (!impl_->workspace) {
        impl_->workspace = std::make_unique<MagpieStreamingWorkspace>(impl_->magpie, impl_->codec);
    }
    return stream_magpie_to_audio(
        impl_->magpie, impl_->codec, *impl_->workspace, params, token_chunks, outputs, metrics,
        run_label, write_codes);
}

bool
magpie_stream_runtime_init(
    magpie_stream_runtime*& runtime, const std::string& magpie_model,
    const std::string& codec_model, magpietts_uma_mode uma_mode, bool magpie_cpu, bool codec_cpu) {
    runtime = new magpie_stream_runtime();
    if (!runtime->load(magpie_model, codec_model, uma_mode, magpie_cpu, codec_cpu)) {
        magpie_stream_runtime_free(runtime);
        runtime = nullptr;
        return false;
    }
    return true;
}

void
magpie_stream_runtime_free(magpie_stream_runtime* runtime) {
    if (!runtime) {
        return;
    }
    delete runtime;
}

int
magpie_stream_runtime_sample_rate(const magpie_stream_runtime* runtime) {
    return runtime ? runtime->sampleRate() : 0;
}

int
magpie_stream_runtime_speaker_count(const magpie_stream_runtime* runtime) {
    return runtime ? runtime->speakerCount() : 0;
}

std::vector<std::string>
magpie_stream_runtime_speaker_names(const magpie_stream_runtime* runtime) {
    return runtime ? runtime->speakerNames() : std::vector<std::string>();
}

bool
magpie_stream_runtime_synthesize(
    magpie_stream_runtime* runtime, magpie_stream_params& params,
    const std::vector<int32_t>& tokens, const magpie_pcm_callback& pcm_callback,
    stream_run_metrics& metrics) {
    if (!runtime) {
        return false;
    }
    return runtime->synthesize(params, tokens, pcm_callback, metrics);
}

const char*
magpie_longform_mode_name(magpie_longform_mode mode) {
    switch (mode) {
        case MAGPIE_LONGFORM_AUTO:
            return "auto";
        case MAGPIE_LONGFORM_OFF:
            return "off";
        case MAGPIE_LONGFORM_ON:
            return "on";
    }
    return "unknown";
}

bool
parse_magpie_longform_mode(const std::string& value, magpie_longform_mode& mode) {
    if (value == "auto") {
        mode = MAGPIE_LONGFORM_AUTO;
        return true;
    }
    if (value == "off") {
        mode = MAGPIE_LONGFORM_OFF;
        return true;
    }
    if (value == "on") {
        mode = MAGPIE_LONGFORM_ON;
        return true;
    }
    return false;
}

}  // namespace nemo_speech::tts
