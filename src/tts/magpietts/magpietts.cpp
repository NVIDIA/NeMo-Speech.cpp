// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "magpietts.h"

#include <algorithm>
#include <array>
#include <atomic>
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
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <utility>

#include "audio_pp.h"
#include "batch/batch_engine.h"
#include "batch/batch_request.h"
#include "decoder.h"
#include "encoder.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml_log_filter.h"
#include "longform_context.h"
#include "lt.h"
#include "nvtx_utils.h"
#include "request_state.h"
#include "token_utils.h"
#include "tts/nanocodec/model.h"
#if defined(MAGPIETTS_CUDA_SAMPLING)
#include <cuda_runtime.h>

#include "ggml-cuda.h"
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
        request.beginRequest();
        codec.state.clear();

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

    LocalCodebookSampler* localSampler(
        bool use_cuda_lt, bool use_cpu_mirror, bool fp32, int threads) {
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
        if (!use_cpu_mirror) {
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
        LocalCodebookSampler& sampler, bool use_cuda_lt, bool use_cpu_mirror, bool fp32,
        bool use_cfg, bool verbose) {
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

    // Shared by every request.
    MagpieEncoder encoder;
    MagpieDecoder decoder;
    LocalCodebookSampler local_sampler;
    nc::NanoCodecDecoder codec_decoder;
    MagpieCodecContext codec;

    // Buffers of the request being synthesized (one request at a time).
    MagpieRequestBuffers request;

    // Longform chunk prefetch: the next text chunk's encoder pass, cross K/V and baked-context
    // prefill run on this side backend (own CUDA stream, default priority) from a helper thread
    // while the current chunk is being generated (see MagpieChunkPrefetch).
    ggml_backend_t prefetch_backend = nullptr;
    ggml_gallocr_t prefetch_encoder_allocr = nullptr;
    // Batching engine: the text encoder's graph allocator, kept across requests.
    ggml_gallocr_t engine_encoder_allocr = nullptr;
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
        if (engine_encoder_allocr) {
            ggml_gallocr_free(engine_encoder_allocr);
        }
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
    bool magpie_cpu, bool codec_cpu, bool verbose) {
    magpie_ggml_logs.set_verbose(verbose);
    ggml_log_set(GgmlLogFilter::callback, &magpie_ggml_logs);
    impl_->workspace.reset();
    if (!impl_->magpie.load(magpie_model, uma_mode, magpie_cpu, verbose)) {
        return false;
    }
    if (!impl_->codec.load(codec_model, codec_cpu, verbose)) {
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
            fprintf(stderr, "failed to write PCM callback output\n");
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
    int chunk_index, int history_frames, bool final_chunk, bool verbose,
    std::mutex* decode_mutex = nullptr, ggml_backend_t decode_backend = nullptr,
    nc::NanoCodecBatchDecoder* batch_decoder = nullptr, int batch_slot = -1) {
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
    // Requests assigned to the same codec backend decode one at a time.
    std::unique_lock<std::mutex> decode_lock;
    if (batch_decoder) {
        // batched codec: this chunk joins the other requests' chunks in one call
        decoded = batch_decoder->decode(batch_slot, codec_frames, audio);
    } else if (decode_mutex) {
        decode_lock = std::unique_lock<std::mutex>(*decode_mutex);
    }
    const int64_t t_locked = ggml_time_us();
    if (batch_decoder) {
        // decoded above
    } else if (stream_state) {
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
        decoded = decoder.decodeStream(
            *stream_state, *stream_graph, codec_frames, threads, audio, decode_backend);
    } else {
        decoded = decoder.decode(codec_frames, threads, audio, decode_backend);
    }
    if (decode_lock.owns_lock()) {
        decode_lock.unlock();
    }
    if (!decoded) {
        return false;
    }
    const int64_t decoded_us = ggml_time_us();
    static const bool trace = std::getenv("NEMO_SPEECH_BATCH_TRACE") != nullptr;
    if (trace) {
        fprintf(
            stderr, "BTRACE codec start=%lld locked=%lld end=%lld lane=%p frames=%d chunk=%d\n",
            (long long)t_start, (long long)t_locked, (long long)decoded_us, (void*)decode_backend,
            (int)codec_frames.size(), chunk_index);
    }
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
    int first_chunk_size = 0;  // frames of the first chunk (stateful codec); 0 = chunk_size
    int history_size = 1;
    int future_size = 1;
    bool true_stateful = true;
    bool verbose = false;
    size_t max_buffered_frames = 16;
    // Batching engine: the codec backend this request decodes on and the lock of the requests
    // sharing it.
    std::mutex* decode_mutex = nullptr;
    ggml_backend_t decode_backend = nullptr;
    // Batched codec (NanoCodecBatchDecoder) and this request's slot in it; replaces the above.
    nc::NanoCodecBatchDecoder* batch_decoder = nullptr;
    int batch_slot = -1;
    // The first chunk's codec backend (a highest-priority stream) and its lock, if set.
    std::mutex* first_mutex = nullptr;
    ggml_backend_t first_backend = nullptr;

    int chunkSizeAt(int idx) const {
        return idx == 0 && first_chunk_size > 0 ? first_chunk_size : chunk_size;
    }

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
    std::string error;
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

    void start() { worker = std::thread(&codec_stream_worker::run, this); }

    bool write_frame(const std::vector<int32_t>& frame, bool wait_for_room) {
        const ggml_nvtx::range nvtx_range("magpietts_stream_queue_write_frame");
        std::unique_lock<std::mutex> lock(mutex);
        if (wait_for_room)
            has_room.wait(lock, [&] { return can_write_locked(); });
        if (failed || abort_requested || input_closed) {
            return false;
        }
        audio_codes.push_back(frame);
        ++write_idx;
        has_work.notify_one();
        return true;
    }

    bool can_write_locked() const {
        return (size_t)(write_idx - read_idx) < max_buffered_frames || failed || abort_requested ||
               input_closed;
    }

    bool can_write() {
        std::lock_guard<std::mutex> lock(mutex);
        return can_write_locked();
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
        if (failed && !error.empty()) {
            fprintf(stderr, "codec worker failed: %s\n", error.c_str());
        }
        return !failed;
    }

    void cancel() {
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

    void set_failed(const std::string& message) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            failed = true;
            if (error.empty()) {
                error = message;
            }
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
            return diff >= chunkSizeAt(read_idx);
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
            const int chunk_end = std::min(end, read_idx + chunkSizeAt(read_idx));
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
                        item.chunk_index, item.history_frames, item.final_read, verbose,
                        chunks_done == 0 && first_backend ? first_mutex : decode_mutex,
                        chunks_done == 0 && first_backend ? first_backend : decode_backend,
                        batch_decoder, batch_slot)) {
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

// Runs one synthesis request on a workspace: resolves the request's parameters, then generates
// each text chunk as a prefill (encoder pass and the first decoder step) followed by decoder steps,
// each split into the model step (decodeStep) and its effect on the request (applyStep). Audio
// frames stream to the NanoCodec worker as they are produced.
class MagpieRequestRunner {
   public:
    using StepStatus = IMagpieBatchRequest::Status;

    MagpieRequestRunner(
        magpietts_model& magpie, const nc::NanoCodecModel& codec,
        MagpieStreamingWorkspace& workspace, magpie_stream_params& params,
        stream_audio_outputs& outputs, stream_run_metrics& metrics, const char* run_label,
        bool write_codes)
        : magpie_(magpie), codec_(codec), workspace_(workspace), buffers_(workspace.request),
          codec_ctx_(workspace.codec), params_(params), outputs_(outputs), metrics_(metrics),
          label_(run_label ? run_label : "stream"), write_codes_(write_codes) {}

    // In-flight batching: the request owns its buffers and codec context; the workspace only
    // lends the text encoder and the codec decoder.
    MagpieRequestRunner(
        magpietts_model& magpie, const nc::NanoCodecModel& codec,
        MagpieStreamingWorkspace& workspace, MagpieRequestBuffers& buffers,
        MagpieCodecContext& codec_ctx, std::mutex* codec_mutex, ggml_backend_t codec_backend,
        magpie_stream_params& params, stream_audio_outputs& outputs, stream_run_metrics& metrics,
        const char* run_label, bool write_codes)
        : magpie_(magpie), codec_(codec), workspace_(workspace), buffers_(buffers),
          codec_ctx_(codec_ctx), codec_mutex_(codec_mutex), codec_backend_(codec_backend),
          params_(params), outputs_(outputs), metrics_(metrics),
          label_(run_label ? run_label : "stream"), write_codes_(write_codes), engine_mode_(true) {}

    ~MagpieRequestRunner() {
        // Every failure path after start() already cancelled or joined the codec worker; this only
        // guards against a worker thread outliving the runner.
        state_.chunk_prefetch.join();
        if (codec_worker_ && codec_worker_->worker.joinable()) {
            codec_worker_->cancel();
        }
        releaseBatchSlot();
    }

    MagpieRequestRunner(const MagpieRequestRunner&) = delete;
    MagpieRequestRunner& operator=(const MagpieRequestRunner&) = delete;

    bool run(const std::vector<std::vector<int32_t>>& input_token_chunks) {
        const ggml_nvtx::range nvtx_range("magpietts_stream_magpie_to_audio");
        if (!resolve(input_token_chunks) || !start()) {
            return false;
        }
        t_start_ = ggml_time_us();
        metrics_.decoder.begin(t_start_);
        {
            const ggml_nvtx::range nvtx_loop("magpietts_stream_generation_loop");
            for (size_t chunk_index = 0; chunk_index < state_.token_chunks.size(); ++chunk_index) {
                if (state_.token_chunks[chunk_index].empty()) {
                    continue;
                }
                if (!beginTextChunk(chunk_index)) {
                    return false;
                }
                MagpieTextChunkState& chunk = state_.chunk;
                for (chunk.step = 0; chunk.step < chunk.max_decoder_positions; ++chunk.step) {
                    const StepStatus status = step();
                    if (status == StepStatus::Failed) {
                        return false;
                    }
                    if (status == StepStatus::EndSegment) {
                        break;
                    }
                }
                if (!endTextChunk()) {
                    return false;
                }
            }
        }
        return finish();
    }

    // ---- In-flight batching (see batch_scheduler.h): the scheduler drives the same phases as
    // run(), with each decoder step (and a chunk's prefill) batched across requests. ----

    // Resolve the request and check it fits the engine. Errors go to `error`.
    bool engineResolve(
        const std::vector<std::vector<int32_t>>& input_token_chunks,
        const MagpieBatchRequestLimits& limits, std::string* error) {
        auto fail = [&](const std::string& message) {
            if (error) {
                *error = message;
            }
            return false;
        };
        if (!resolve(input_token_chunks)) {
            return fail("invalid MagpieTTS request");
        }
        limits_ = limits;
        const magpietts_hparams& h = state_.h;
        if (params_.use_cfg != limits.use_cfg) {
            return fail(
                limits.use_cfg ? "the batching engine runs CFG; the request disables it"
                               : "the batching engine runs without CFG; the request uses it");
        }
        if (!params_.use_local_transformer) {
            return fail("the batching engine needs the local transformer");
        }
        const int positions = magpietts_max_decoder_positions(h);
        if (positions > limits.max_decoder_positions) {
            return fail(
                "requested decoder steps exceed the batching engine budget (" +
                std::to_string(limits.max_decoder_positions * h.frame_stacking_factor) + ")");
        }
        // Each chunk's window needs its default history (up to 20 tokens, as beginTextChunk).
        // History the attention prior asks for beyond that is cut to the capacity when the chunk
        // starts, so it cannot make a request fail.
        int max_window = 0;
        size_t seen = 0;
        for (const auto& chunk : state_.token_chunks) {
            const int cur = (int)chunk.size();
            const int hist = std::min<int>(
                {static_cast<int>(std::min(seen, static_cast<size_t>(h.n_ctx))), cur, 20,
                 std::max(0, h.n_ctx - cur)});
            max_window = std::max(max_window, hist + cur);
            seen += chunk.size();
        }
        if (max_window > limits.text_capacity) {
            return fail(
                "text window of " + std::to_string(max_window) +
                " tokens exceeds the batching engine capacity of " +
                std::to_string(limits.text_capacity));
        }
        // Latency (TTFA, end to end) counts from submission, queueing included.
        metrics_.begin();
        outputs_.metrics = &metrics_;
        // The encoder output stays on the device when the model runs on CUDA.
        state_.use_cuda_sampling = magpietts_backend_is_cuda(magpie_.backend);
        state_.first_audio_pending = false;
        state_.prefetch_enabled = false;
        return true;
    }

    // Admission: start the codec worker and the request's clocks.
    bool engineStart() {
        magpie_stream_params& params = params_;
        if (!code_writer_.open(write_codes_ ? params.codes_out : std::string())) {
            return false;
        }
        codec_worker_ = std::make_unique<codec_stream_worker>(
            codec_, workspace_.codec_decoder, codec_ctx_.state, codec_ctx_.graphs,
            params.codec_threads, outputs_, codec_.samplesPerFrame(), params.chunk_frames,
            params.codec_history_frames, params.codec_future_frames, state_.window_samples,
            (size_t)params.codec_queue_depth, params.use_stateful_codec, &metrics_, label_,
            params.verbose);
        codec_worker_->decode_mutex = codec_mutex_;
        codec_worker_->decode_backend = codec_backend_;
        if (params.use_stateful_codec) {
            codec_worker_->first_chunk_size = params.first_chunk_frames;
            codec_worker_->first_mutex = first_codec_mutex_;
            codec_worker_->first_backend = first_codec_backend_;
        }
        if (batch_codec_ && params.use_stateful_codec) {
            batch_slot_ = batch_codec_->acquire();  // -1: no free slot, decode on the lane
            if (batch_slot_ >= 0) {
                codec_worker_->batch_decoder = batch_codec_;
                codec_worker_->batch_slot = batch_slot_;
            }
        }
        codec_worker_->start();
        t_start_ = ggml_time_us();
        metrics_.decoder.begin(t_start_);
        return true;
    }

    // The scheduler is this queue's only producer, and checks for room before each step.
    // A step can add one stack of frames and a chunk boundary's silence before it yields.
    bool engineReady() { return codec_worker_->can_write(); }

    // The next text chunk's window and encoder pass (its prefill runs as the chunk's first step).
    bool engineBeginChunk(size_t chunk_index) {
        if (!beginTextChunk(chunk_index)) {
            return false;
        }
        if (state_.chunk.text_len > limits_.text_capacity) {
            fprintf(
                stderr, "%s text window %d exceeds the batching capacity %d\n", label_,
                state_.chunk.text_len, limits_.text_capacity);
            return cancelWorker();
        }
        state_.chunk.step = 0;
        return true;
    }

    StepStatus enginePrepare(MagpieBatchRowInput& row) {
        const magpietts_hparams& h = state_.h;
        MagpieTextChunkState& chunk = state_.chunk;
        if (chunk.step >= chunk.max_decoder_positions) {
            return StepStatus::EndSegment;
        }
        pending_ = MagpieStepOutput{};
        const StepStatus status = beginStep(pending_);
        if (status != StepStatus::Continue) {
            return status;
        }
        const int step = chunk.step;
        if (step > 0) {
            // stacked codes of the previous frame (the decoder input of this step)
            row.tokens.assign((size_t)h.stacked_audio_codebooks(), 0);
            const size_t raw_len = chunk.audio_codes[0].size();
            const size_t frame_start = raw_len - (size_t)h.frame_stacking_factor;
            for (int lane = 0; lane < h.frame_stacking_factor; ++lane) {
                for (int c = 0; c < h.audio_codebooks; ++c) {
                    row.tokens[(size_t)(c + lane * h.audio_codebooks)] =
                        chunk.audio_codes[(size_t)c][frame_start + (size_t)lane];
                }
            }
        }
        row.text_len = chunk.text_len;
        row.prior = state_.attention_prior.priorForStep(h, chunk.text_len);
        row.collect_alignment = state_.attention_prior.shouldCollect(h, step, chunk.text_len);
        pending_.alignment_collected = row.collect_alignment;
        row.temperature = h.temperature;
        row.cfg_scale = h.cfg_scale;
        row.top_k = h.top_k;
        row.forbid_eos = pending_.forbid_eos;
        row.seed = (uint64_t)(uint32_t)params_.seed;
        row.frame_index = state_.decoder_frames_generated;
        row.rng = &state_.rng;
        if (step == 0) {
            row.text_cond = &buffers_.text_cond;
            row.text_cond_device = !chunk.encoder_deferred && buffers_.text_cond_device.tensor
                                       ? &buffers_.text_cond_device
                                       : nullptr;
            row.text_tokens = chunk.encoder_deferred ? &chunk.text_window : nullptr;
            row.speaker = params_.speaker;
        }
        return StepStatus::Continue;
    }

    StepStatus engineApply(const MagpieBatchRowOutput& out) {
        const magpietts_hparams& h = state_.h;
        if ((int)out.codes.size() != h.stacked_audio_codebooks() ||
            (int)out.argmax.size() != h.stacked_audio_codebooks()) {
            fprintf(stderr, "%s batch step returned an unexpected number of codebooks\n", label_);
            cancelWorker();
            return StepStatus::Failed;
        }
        pending_.next_codes = out.codes;
        pending_.argmax_codes = out.argmax;
        pending_.alignment_scores = out.alignment;
        const StepStatus status = applyStep(pending_);
        if (status == StepStatus::Continue) {
            ++state_.chunk.step;
        }
        return status;
    }

    bool engineEndChunk() { return endTextChunk(); }
    bool engineFinish() {
        const bool ok = finish();
        releaseBatchSlot();  // finish() joined or cancelled the codec worker
        return ok;
    }
    void engineAbort() {
        if (codec_worker_) {
            codec_worker_->cancel();
        }
        releaseBatchSlot();
    }
    void setBatchCodec(nc::NanoCodecBatchDecoder* decoder) { batch_codec_ = decoder; }
    void setDeferEncoder(bool defer) { defer_encoder_ = defer; }
    void setFirstChunkCodec(std::mutex* lock, ggml_backend_t backend) {
        first_codec_mutex_ = lock;
        first_codec_backend_ = backend;
    }
    void releaseBatchSlot() {
        if (batch_codec_ && batch_slot_ >= 0) {
            batch_codec_->release(batch_slot_);
            batch_slot_ = -1;
        }
    }
    const MagpieRequestState& state() const { return state_; }

   private:
    bool cancelWorker() {
        if (!engine_mode_)
            codec_worker_->cancel();
        return false;
    }

    // Validate the request and apply its overrides; nothing is started yet.
    bool resolve(const std::vector<std::vector<int32_t>>& input_token_chunks) {
        magpie_stream_params& params = params_;
        // Request overrides are applied to this copy; the loaded model is shared across requests.
        state_.h = magpie_.hparams;
        magpietts_hparams& h = state_.h;
        state_.token_chunks = select_token_chunks(params, input_token_chunks);
        if (state_.token_chunks.empty()) {
            fprintf(stderr, "text token chunk list is empty\n");
            return false;
        }
        state_.total_text_tokens = token_count(state_.token_chunks);
        state_.longform_active = state_.token_chunks.size() > 1;
        if (params.speaker < 0 || params.speaker >= h.baked_speakers) {
            fprintf(stderr, "speaker must be in [0, %d]\n", h.baked_speakers - 1);
            return false;
        }
        if (h.audio_codebooks != codec_.numCodebooks()) {
            fprintf(
                stderr, "MagpieTTS emits %d codebooks but NanoCodec expects %d\n",
                h.audio_codebooks, codec_.numCodebooks());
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

        const int stateful_history_frames = codec_.decoderLeftContextFrames();
        const int64_t stateful_history_samples = codec_.decoderLeftContextSamples();
        if (params.use_stateful_codec) {
            params.codec_history_frames = 0;
            params.codec_future_frames = 0;
        } else if (params.codec_history_frames < 0) {
            params.codec_history_frames = 1;
        }

        state_.rng.seed((uint32_t)params.seed);
        state_.boundary_silence_rng.seed((uint32_t)params.seed ^ 0x9E3779B9u);
        state_.use_cuda_lt = false;
        state_.use_cuda_sampling = false;
        // The batch engine has already selected its local transformer and sampler.
        if (!engine_mode_) {
            if (params.use_local_transformer &&
                !magpietts_resolve_lt_backend(magpie_, params.lt_backend, state_.use_cuda_lt)) {
                return false;
            }
            if (!magpietts_resolve_sampling_backend(
                    magpie_, params.sampling_backend,
                    params.use_local_transformer && magpietts_uses_cpu_local_transformer(
                                                        magpie_, params.lt_backend, params.lt_fp32),
                    state_.use_cuda_sampling)) {
                return false;
            }
        }
        state_.codec_fps = codec_.samplesPerFrame() > 0
                               ? (double)codec_.sampleRate() / (double)codec_.samplesPerFrame()
                               : 0.0;
        state_.window_samples = (int)((int64_t)codec_.sampleRate() * params.window_ms / 1000);
        logit_dump_path_ = std::getenv("MAGPIETTS_LOGIT_DUMP");
        const char* forced_codes_path = std::getenv("MAGPIETTS_FORCE_CODES");
        if (std::strcmp(label_, "stream") == 0 &&
            !load_forced_code_frames(
                forced_codes_path, h.audio_codebooks, state_.forced_code_frames)) {
            return false;
        }
        if (params.verbose) {
            std::string backends;
            if (!engine_mode_) {
                const char* effective_lt =
                    params.use_local_transformer ? (state_.use_cuda_lt ? "cuda" : "cpu") : "off";
                backends = std::string(" lt-backend=") +
                           magpietts_backend_preference_name(params.lt_backend) +
                           " effective=" + effective_lt +
                           " lt-precision=" + (params.lt_fp32 ? "fp32" : "native") +
                           " sampling-backend=" +
                           magpietts_backend_preference_name(params.sampling_backend) +
                           " effective=" + (state_.use_cuda_sampling ? "cuda" : "cpu");
            }
            fprintf(
                stderr,
                "%s encoding %zu text tokens in %zu chunk(s) longform=%s with speaker=%d "
                "seed=%d; "
                "audio worker chunk=%d history=%d "
                "future=%d "
                "stateful=%s kv-cache=%s%s managed=%s "
                "rf=%d frames/%lld samples hanning window=%d ms (%d samples, %.2f fps)\n",
                label_, state_.total_text_tokens, state_.token_chunks.size(),
                state_.longform_active ? "on" : "off", params.speaker, params.seed,
                params.chunk_frames, params.codec_history_frames, params.codec_future_frames,
                params.use_stateful_codec ? "yes" : "no", params.use_kv_cache ? "yes" : "no",
                backends.c_str(), magpie_.cuda_unified_memory ? "on" : "off",
                stateful_history_frames, (long long)stateful_history_samples, params.window_ms,
                state_.window_samples, state_.codec_fps);
        }
        return true;
    }

    // Bind the request to the workspace, start the codec worker and size the longform caches.
    bool start() {
        magpie_stream_params& params = params_;
        const magpietts_hparams& h = state_.h;
        metrics_.begin();
        outputs_.metrics = &metrics_;

        if (!workspace_.beginRequest(
                params.threads, state_.use_cuda_sampling, h.stacked_audio_codebooks())) {
            return false;
        }
        if (params.use_local_transformer) {
            const bool use_cpu_mirror =
                params.lt_backend == MAGPIETTS_BACKEND_CPU && !ggml_backend_is_cpu(magpie_.backend);
            local_sampler_ = workspace_.localSampler(
                state_.use_cuda_lt, use_cpu_mirror, params.lt_fp32, params.threads);
            if (!local_sampler_) {
                return false;
            }
            if (!workspace_.prewarmLocalTransformer(
                    *local_sampler_, state_.use_cuda_lt, use_cpu_mirror, params.lt_fp32,
                    params.use_cfg, params.verbose)) {
                return false;
            }
        }

        if (!code_writer_.open(write_codes_ ? params.codes_out : std::string())) {
            return false;
        }

        codec_worker_ = std::make_unique<codec_stream_worker>(
            codec_, workspace_.codec_decoder, codec_ctx_.state, codec_ctx_.graphs,
            params.codec_threads, outputs_, codec_.samplesPerFrame(), params.chunk_frames,
            params.codec_history_frames, params.codec_future_frames, state_.window_samples,
            (size_t)params.codec_queue_depth, params.use_stateful_codec, &metrics_, label_,
            params.verbose);
        if (params.use_stateful_codec) {
            codec_worker_->first_chunk_size = params.first_chunk_frames;
        }
        codec_worker_->start();
        if (params.verbose) {
            fprintf(
                stderr, "%s MagpieTTS producer and %s NanoCodec worker are running in parallel\n",
                label_, params.use_stateful_codec ? "fast stateful" : "rolling-window");
        }

        state_.prefetch_enabled =
            state_.longform_active && state_.use_cuda_sampling && params.use_local_transformer &&
            params.use_cfg && params.use_kv_cache && h.dec_kernel == 1 &&
            state_.token_chunks.size() > 1 && workspace_.ensurePrefetchBackend();
        state_.prefetch_max_window = 0;
        if (state_.longform_active && params.use_kv_cache) {
            // Size the cross caches once for the widest text window so the persistent decoder
            // runtime (built on the cross cache buffer) survives every chunk transition.
            int max_window = 0;
            size_t seen = 0;
            for (const auto& chunk : state_.token_chunks) {
                const int cur = (int)chunk.size();
                const int hist = std::min<int>(
                    {(int)std::min<size_t>(seen, (size_t)1 << 30), cur, 20,
                     std::max(0, h.n_ctx - cur)});
                max_window = std::max(max_window, hist + cur);
                seen += chunk.size();
            }
            if (max_window > 0 && !buffers_.cond_cross_kv.init(magpie_, max_window)) {
                return cancelWorker();
            }
            if (state_.prefetch_enabled && max_window > 0 &&
                !buffers_.prefetch_cross_kv.init(magpie_, max_window)) {
                return cancelWorker();
            }
            state_.prefetch_max_window = max_window;
        }
        return true;
    }

    // Launch the next chunk's prefetch on the workspace's side backend (see MagpieChunkPrefetch).
    void startChunkPrefetch(size_t next_index, const std::vector<int32_t>& current_tokens) {
        const magpietts_hparams& h = state_.h;
        MagpieChunkPrefetch& chunk_prefetch = state_.chunk_prefetch;
        if (!state_.prefetch_enabled || chunk_prefetch.launched ||
            next_index >= state_.token_chunks.size()) {
            return;
        }
        const std::vector<int32_t>& next_tokens = state_.token_chunks[next_index];
        if (next_tokens.empty() || (int)next_tokens.size() > h.n_ctx) {
            return;
        }
        // Speculate the history with the default window (mirrors the chunk loop with
        // required_history = 0, its usual value).
        const std::vector<int32_t>& prior_text_tokens = state_.prior_text_tokens;
        const size_t prior_size = prior_text_tokens.size() + current_tokens.size();
        const int max_history = std::max(0, h.n_ctx - (int)next_tokens.size());
        const int history_len = std::min<int>(
            {(int)std::min<size_t>(prior_size, (size_t)1 << 30), (int)next_tokens.size(), 20,
             max_history});
        const int left_offset =
            state_.absolute_token_offset + (int)current_tokens.size() - history_len;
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
        // The window splices only its newest history_len rows.
        std::vector<float> history_context = longform_history_context_tail(
            state_.history_text_context, state_.history_text_context_len, history_len, h.n_embd);
        const int history_context_len = (int)(history_context.size() / (size_t)h.n_embd);
        const int current_len = (int)next_tokens.size();
        const int speaker = params_.speaker;
        const int threads = params_.threads;
        const int prefetch_max_window = state_.prefetch_max_window;
        chunk_prefetch.thread = std::thread([this, window,
                                             history_context = std::move(history_context),
                                             history_context_len, current_len, text_len, speaker,
                                             threads, prefetch_max_window]() {
            const ggml_nvtx::range nvtx_range("magpietts_stream_chunk_prefetch");
            const magpietts_hparams& h = state_.h;
            MagpieChunkPrefetch& chunk_prefetch = state_.chunk_prefetch;
            MagpieStreamingWorkspace& ws = workspace_;
            MagpieRequestBuffers& buf = buffers_;
            magpietts_model& magpie = magpie_;
            // pinned staging sized once for the widest window (cudaMallocHost holds the
            // driver lock)
            buf.prefetch_staging.reserve(
                magpie,
                (size_t)h.n_embd * (size_t)std::max(text_len, prefetch_max_window) * sizeof(float));
            if (!ws.encoder.evalDevice(
                    window, threads, buf.prefetch_text_cond_device, ws.prefetch_backend,
                    &ws.prefetch_encoder_allocr)) {
                return;
            }
            std::vector<float>& cond = chunk_prefetch.text_cond;
            cond.resize((size_t)h.n_embd * (size_t)text_len);
            magpietts_backend_tensor_get_staged(
                magpie, buf.prefetch_staging, buf.prefetch_text_cond_device.tensor, cond.data(), 0,
                cond.size() * sizeof(float));
            if (!splice_longform_history_context(
                    cond, text_len, current_len, h.n_embd, history_context, history_context_len)) {
                return;
            }
            if (text_len > current_len) {
                magpietts_backend_tensor_set_staged(
                    magpie, buf.prefetch_staging, buf.prefetch_text_cond_device.tensor, cond.data(),
                    0, cond.size() * sizeof(float));
            }
            if (!buf.prefetch_cond_hidden.alloc2d(
                    magpie, GGML_TYPE_F32, h.n_embd, 1, "prefetch_hidden_cond") ||
                !buf.prefetch_uncond_hidden.alloc2d(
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
            buf.prefetch_cross_kv.clear();
            chunk_prefetch.ok = ws.decoder.prefillPair(
                cond, text_len, bos_codes, speaker, threads, buf.prefetch_cond_kv,
                buf.prefetch_uncond_kv, &buf.prefetch_text_cond_device, &buf.prefetch_cond_hidden,
                &buf.prefetch_uncond_hidden, &buf.prefetch_cross_kv,
                (attention.prior || attention.alignment_scores) ? &attention : nullptr,
                buf.prefetch_staging, ws.prefetch_backend, &ws.prefetch_prefill_allocr,
                &ws.prefetch_cross_allocr);
        });
        chunk_prefetch.launched = true;
    }

    // Prefill side of a text chunk: pick the text window (longform history + chunk tokens), reset
    // the decoder caches and run the text encoder (or adopt the prefetched one). The baked-context
    // decoder prefill itself runs as the chunk's first decoder step.
    bool beginTextChunk(size_t chunk_index) {
        magpie_stream_params& params = params_;
        const magpietts_hparams& h = state_.h;
        const std::vector<int32_t>& current_tokens = state_.token_chunks[chunk_index];
        if ((int)current_tokens.size() > h.n_ctx) {
            fprintf(
                stderr, "%s text chunk %zu has %zu tokens, exceeding model context %d\n", label_,
                chunk_index, current_tokens.size(), h.n_ctx);
            return cancelWorker();
        }
        const std::vector<int32_t>& prior_text_tokens = state_.prior_text_tokens;
        MagpieLongformAttentionPriorState& attention_prior = state_.attention_prior;

        int max_history = std::max(0, h.n_ctx - (int)current_tokens.size());
        if (engine_mode_) {
            // The batching engine holds text_capacity cross-attention rows per slot. History the
            // attention prior asks for beyond that is dropped, as it is beyond the model context.
            max_history = std::min(
                max_history, std::max(0, limits_.text_capacity - (int)current_tokens.size()));
        }
        const int default_history = std::min<int>(
            {(int)prior_text_tokens.size(), (int)current_tokens.size(), 20, max_history});
        int required_history = 0;
        if (chunk_index > 0 && attention_prior.initialized()) {
            const int last_abs = attention_prior.lastAttendedAbsolute();
            if (last_abs >= 0 && last_abs < state_.absolute_token_offset) {
                required_history = state_.absolute_token_offset - last_abs;
            }
        }
        const int history_len = std::min<int>(
            (int)prior_text_tokens.size(),
            std::min(max_history, std::max(default_history, required_history)));
        const int left_offset = state_.absolute_token_offset - history_len;

        MagpieTextChunkState& chunk = state_.chunk;
        chunk = MagpieTextChunkState{};
        chunk.index = chunk_index;
        chunk.tokens = &current_tokens;
        std::vector<int32_t>& text_window = chunk.text_window;
        text_window.reserve((size_t)history_len + current_tokens.size());
        if (history_len > 0) {
            text_window.insert(
                text_window.end(), prior_text_tokens.end() - history_len, prior_text_tokens.end());
        }
        text_window.insert(text_window.end(), current_tokens.begin(), current_tokens.end());
        const int text_len = (int)text_window.size();
        chunk.text_len = text_len;
        chunk.first = chunk_index == 0;
        chunk.final = chunk_index + 1 == state_.token_chunks.size();

        if (params.verbose && state_.longform_active) {
            fprintf(
                stderr,
                "%s longform text chunk %zu/%zu: current=%zu history=%d window=%d "
                "left_offset=%d absolute_start=%d\n",
                label_, chunk_index + 1, state_.token_chunks.size(), current_tokens.size(),
                history_len, text_len, left_offset, state_.absolute_token_offset);
        }

        std::vector<float>& text_cond = buffers_.text_cond;
        text_cond.clear();
        buffers_.cond_kv.clear();
        buffers_.uncond_kv.clear();
        buffers_.cond_cross_kv.clear();
        chunk.audio_codes.assign(h.audio_codebooks, {});
        for (int c = 0; c < h.audio_codebooks; ++c) {
            chunk.audio_codes[c].assign((size_t)h.frame_stacking_factor, h.audio_bos_id);
        }
        attention_prior.beginChunk(
            h, left_offset, text_len, (int)current_tokens.size(), chunk.first);

        const int64_t encoder_start_us = ggml_time_us();
        MagpieChunkPrefetch& chunk_prefetch = state_.chunk_prefetch;
        bool adopted_prefetch = false;
        if (chunk_prefetch.launched) {
            chunk_prefetch.join();
            const std::vector<float>* live_prior = attention_prior.priorForStep(h, text_len);
            const bool prior_matches =
                live_prior ? (*live_prior == chunk_prefetch.prior) : chunk_prefetch.prior.empty();
            adopted_prefetch =
                chunk_prefetch.ok && chunk_prefetch.chunk_index == chunk_index &&
                chunk_prefetch.text_window == text_window && prior_matches &&
                chunk_prefetch.collect_alignment == attention_prior.shouldCollect(h, 0, text_len);
            if (params.verbose) {
                fprintf(
                    stderr, "%s text chunk %zu/%zu prefetch %s\n", label_, chunk_index + 1,
                    state_.token_chunks.size(),
                    adopted_prefetch
                        ? "adopted"
                        : (chunk_prefetch.ok ? "discarded (history/prior differ)" : "failed"));
            }
        }
        chunk.adopted_prefetch = adopted_prefetch;
        magpietts_backend_tensor& text_cond_device = buffers_.text_cond_device;
        // Batched prefill: the encoder runs inside the requests' batched prefill pass.
        chunk.encoder_deferred = engine_mode_ && defer_encoder_ && state_.use_cuda_sampling &&
                                 !state_.longform_active && !adopted_prefetch;
        if (chunk.encoder_deferred) {
            if (params.use_local_transformer && !allocHiddenDevice()) {
                return cancelWorker();
            }
        } else if (adopted_prefetch) {
            text_cond = chunk_prefetch.text_cond;
            if (!text_cond_device.alloc2d(
                    magpie_, GGML_TYPE_F32, h.n_embd, text_len, "text_cond_device")) {
                return cancelWorker();
            }
            ggml_backend_tensor_copy_async(
                magpie_.backend, magpie_.backend, buffers_.prefetch_text_cond_device.tensor,
                text_cond_device.tensor);
            if (params.use_local_transformer && !allocHiddenDevice()) {
                return cancelWorker();
            }
        } else if (state_.use_cuda_sampling) {
            if (!workspace_.encoder.evalDevice(
                    text_window, params.threads, text_cond_device, nullptr,
                    engine_mode_ ? &workspace_.engine_encoder_allocr : nullptr)) {
                return cancelWorker();
            }
            if (state_.longform_active) {
                text_cond.resize((size_t)h.n_embd * (size_t)text_len);
                magpietts_backend_tensor_get_staged(
                    magpie_, state_.text_context_staging, text_cond_device.tensor, text_cond.data(),
                    0, text_cond.size() * sizeof(float));
            }
            if (params.use_local_transformer && !allocHiddenDevice()) {
                return cancelWorker();
            }
        } else if (!workspace_.encoder.eval(text_window, params.threads, text_cond)) {
            return cancelWorker();
        }
        if (state_.longform_active) {
            if (!chunk.first && !adopted_prefetch) {
                if (!splice_longform_history_context(
                        text_cond, text_len, (int)current_tokens.size(), h.n_embd,
                        state_.history_text_context, state_.history_text_context_len)) {
                    return cancelWorker();
                }
                if (state_.use_cuda_sampling && history_len > 0) {
                    magpietts_backend_tensor_set_staged(
                        magpie_, state_.text_context_staging, text_cond_device.tensor,
                        text_cond.data(), 0, text_cond.size() * sizeof(float));
                }
            }
            // A window's history never exceeds n_ctx - 1 tokens, so n_ctx rows always suffice.
            if (!append_longform_history_context(
                    state_.history_text_context, state_.history_text_context_len, text_cond,
                    text_len, (int)current_tokens.size(), h.n_embd, h.n_ctx)) {
                return cancelWorker();
            }
        }
        metrics_.encoder_ms += (double)(ggml_time_us() - encoder_start_us) / 1000.0;

        chunk.max_decoder_positions = magpietts_max_decoder_positions(h);
        return true;
    }

    bool allocHiddenDevice() {
        const magpietts_hparams& h = state_.h;
        if (!buffers_.cond_hidden_device.alloc2d(
                magpie_, GGML_TYPE_F32, h.n_embd, 1, "decoder_hidden_cond_device")) {
            return false;
        }
        if (params_.use_cfg &&
            !buffers_.uncond_hidden_device.alloc2d(
                magpie_, GGML_TYPE_F32, h.n_embd, 1, "decoder_hidden_uncond_device")) {
            return false;
        }
        return true;
    }

    // One decoder step of the current chunk: the step's bookkeeping checks, the model step and the
    // application of its output to the request.
    StepStatus step() {
        const ggml_nvtx::range nvtx_step("magpietts_stream_generation_step");
        MagpieStepOutput out;
        const StepStatus status = beginStep(out);
        if (status != StepStatus::Continue) {
            return status;
        }
        if (!decodeStep(out)) {
            return StepStatus::Failed;
        }
        return applyStep(out);
    }

    // Bookkeeping before a decoder step: the chunk prefetch launch, the frame budget, the codec
    // worker's health and whether EOS may be sampled yet.
    StepStatus beginStep(MagpieStepOutput& out) {
        const magpietts_hparams& h = state_.h;
        MagpieTextChunkState& chunk = state_.chunk;
        const int step = chunk.step;
        if (step == 3 && !chunk.final) {
            // Past the first audio chunk (TTFA); the prefetch shares the GPU with the decoder
            // steps, so keep it off the very first ones.
            startChunkPrefetch(chunk.index + 1, *chunk.tokens);
        }
        out.frames_remaining = h.max_decoder_steps - step * h.frame_stacking_factor;
        if (out.frames_remaining <= 0) {
            return StepStatus::EndSegment;
        }
        if (codec_worker_->is_failed()) {
            if (!engine_mode_)
                codec_worker_->join();
            return StepStatus::Failed;
        }
        if (params_.verbose && step % 10 == 0) {
            fprintf(
                stderr, "%s generating codec frame %d/%d for text chunk %zu/%zu\n", label_, step,
                chunk.max_decoder_positions, chunk.index + 1, state_.token_chunks.size());
        }
        out.forbid_eos = step * h.frame_stacking_factor < h.min_generated_frames;
        return StepStatus::Continue;
    }

    // Run the decoder (the baked-context prefill on a chunk's first step) and sample the next
    // stacked frame. Fills out.next_codes, out.argmax_codes and the alignment, if collected.
    bool decodeStep(MagpieStepOutput& out) {
        magpie_stream_params& params = params_;
        const magpietts_hparams& h = state_.h;
        MagpieTextChunkState& chunk = state_.chunk;
        const int step = chunk.step;
        const int text_len = chunk.text_len;
        const std::vector<std::vector<int32_t>>& audio_codes = chunk.audio_codes;
        MagpieDecoder& decoder = workspace_.decoder;
        const std::vector<float>& text_cond = buffers_.text_cond;
        magpietts_backend_tensor& text_cond_device = buffers_.text_cond_device;
        magpietts_backend_tensor& cond_hidden_device = buffers_.cond_hidden_device;
        magpietts_backend_tensor& uncond_hidden_device = buffers_.uncond_hidden_device;
        DecoderKvCache& cond_kv = buffers_.cond_kv;
        DecoderKvCache& uncond_kv = buffers_.uncond_kv;
        DecoderCrossKvCache& cond_cross_kv = buffers_.cond_cross_kv;
        const int max_decoder_positions = chunk.max_decoder_positions;
        const bool forbid_eos = out.forbid_eos;
        std::vector<int32_t>& next_codes = out.next_codes;
        std::vector<int32_t>& argmax_codes = out.argmax_codes;
        std::vector<float>& alignment_scores = out.alignment_scores;

        decoder_result cond;
        decoder_result uncond;
        cond.logits_required = !params.use_local_transformer;
        uncond.logits_required = !params.use_local_transformer;
        magpietts_decoder_attention decoder_attention;
        decoder_attention.prior = state_.attention_prior.priorForStep(h, text_len);
        // the alignment feeds the NEXT step's prior only: read it back after the sampler
        decoder_attention.defer_alignment =
            state_.use_cuda_sampling && params.use_local_transformer;
        if (state_.attention_prior.shouldCollect(h, step, text_len)) {
            decoder_attention.alignment_scores = &alignment_scores;
            out.alignment_collected = true;
        }
        const magpietts_decoder_attention* decoder_attention_arg =
            (decoder_attention.prior || decoder_attention.alignment_scores) ? &decoder_attention
                                                                            : nullptr;
        const int sample_frame_index = state_.decoder_frames_generated;

        if (state_.use_cuda_sampling) {
            if (params.use_local_transformer) {
                bool decode_ok = false;
                if (chunk.adopted_prefetch && step == 0) {
                    // The prefetched baked-context prefill is this chunk's first step.
                    decode_ok = decoder.adoptPrefill(
                        buffers_.prefetch_cond_kv, buffers_.prefetch_uncond_kv,
                        buffers_.prefetch_cross_kv, cond_kv, uncond_kv, cond_cross_kv, text_len,
                        max_decoder_positions);
                    if (decode_ok) {
                        ggml_backend_tensor_copy_async(
                            magpie_.backend, magpie_.backend, buffers_.prefetch_cond_hidden.tensor,
                            cond_hidden_device.tensor);
                        ggml_backend_tensor_copy_async(
                            magpie_.backend, magpie_.backend,
                            buffers_.prefetch_uncond_hidden.tensor, uncond_hidden_device.tensor);
                        if (decoder_attention.alignment_scores) {
                            alignment_scores = state_.chunk_prefetch.alignment;
                        }
                    } else if (params.verbose) {
                        fprintf(
                            stderr, "%s prefetched prefill rejected; running it inline\n", label_);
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
                                         &cond_hidden_device, &uncond_hidden_device, &cond_cross_kv,
                                         decoder_attention_arg)
                                   : decoder.evalPair(
                                         text_cond, text_len, audio_codes, params.speaker,
                                         params.threads, cond, uncond, nullptr, &text_cond_device,
                                         &cond_hidden_device, &uncond_hidden_device,
                                         decoder_attention_arg))
                            : (params.use_kv_cache
                                   ? decoder.evalCached(
                                         text_cond, text_len, audio_codes, params.speaker, true,
                                         params.threads, cond_kv, cond, nullptr, &text_cond_device,
                                         &cond_hidden_device, &cond_cross_kv, decoder_attention_arg)
                                   : decoder.eval(
                                         text_cond, text_len, audio_codes, params.speaker, true,
                                         params.threads, cond, nullptr, &text_cond_device,
                                         &cond_hidden_device, decoder_attention_arg));
                }
                if (!decode_ok) {
                    return cancelWorker();
                }
#if defined(MAGPIETTS_CUDA_SAMPLING)
                if (local_sampler_ != &workspace_.local_sampler) {
                    // The FP32 local-transformer mirror runs on its own CUDA backend (stream);
                    // the decoder's hidden states are written asynchronously on the Magpie
                    // stream, so finish those before the mirror reads them.
                    ggml_backend_synchronize(magpie_.backend);
                }
                if (!local_sampler_->sampleCuda(
                        cond_hidden_device, uncond_hidden_device, params.use_cfg, h.cfg_scale,
                        h.temperature, h.top_k, forbid_eos, workspace_.cudaSampler(),
                        (uint64_t)(uint32_t)params.seed, sample_frame_index, next_codes,
                        argmax_codes)) {
                    return cancelWorker();
                }
                if (decoder_attention_arg && !decoder.completeAlignment(decoder_attention_arg)) {
                    return cancelWorker();
                }
#else
                fprintf(stderr, "CUDA sampling was not compiled into this MagpieTTS build\n");
                return cancelWorker();
#endif
            } else {
                magpietts_cuda_sample_request cuda_sample;
#if defined(MAGPIETTS_CUDA_SAMPLING)
                cuda_sample.sampler = workspace_.cudaSampler();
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
                                     nullptr, nullptr, &cond_cross_kv, decoder_attention_arg)
                               : decoder.evalPair(
                                     text_cond, text_len, audio_codes, params.speaker,
                                     params.threads, cond, uncond, &cuda_sample, &text_cond_device,
                                     nullptr, nullptr, decoder_attention_arg))
                        : (params.use_kv_cache
                               ? decoder.evalCached(
                                     text_cond, text_len, audio_codes, params.speaker, true,
                                     params.threads, cond_kv, cond, &cuda_sample, &text_cond_device,
                                     nullptr, &cond_cross_kv, decoder_attention_arg)
                               : decoder.eval(
                                     text_cond, text_len, audio_codes, params.speaker, true,
                                     params.threads, cond, &cuda_sample, &text_cond_device, nullptr,
                                     decoder_attention_arg));
                if (!decode_ok) {
                    return cancelWorker();
                }
                next_codes = std::move(cuda_sample.codes);
                argmax_codes = std::move(cuda_sample.argmax_codes);
            }
            if ((int)next_codes.size() != h.stacked_audio_codebooks() ||
                (int)argmax_codes.size() != h.stacked_audio_codebooks()) {
                fprintf(stderr, "CUDA sampler returned an unexpected number of codebooks\n");
                return cancelWorker();
            }
        } else {
            if (params.use_cfg) {
                const bool pair_ok =
                    params.use_kv_cache
                        ? decoder.evalCachedPair(
                              text_cond, text_len, audio_codes, params.speaker, params.threads,
                              cond_kv, uncond_kv, cond, uncond, max_decoder_positions, nullptr,
                              nullptr, nullptr, nullptr, &cond_cross_kv, decoder_attention_arg)
                        : decoder.evalPair(
                              text_cond, text_len, audio_codes, params.speaker, params.threads,
                              cond, uncond, nullptr, nullptr, nullptr, nullptr,
                              decoder_attention_arg);
                if (!pair_ok) {
                    return cancelWorker();
                }
            } else {
                const bool cond_ok =
                    params.use_kv_cache ? decoder.evalCached(
                                              text_cond, text_len, audio_codes, params.speaker,
                                              true, params.threads, cond_kv, cond, nullptr, nullptr,
                                              nullptr, &cond_cross_kv, decoder_attention_arg)
                                        : decoder.eval(
                                              text_cond, text_len, audio_codes, params.speaker,
                                              true, params.threads, cond, nullptr, nullptr, nullptr,
                                              decoder_attention_arg);
                if (!cond_ok) {
                    return cancelWorker();
                }
            }

            if (params.use_local_transformer) {
                LocalCodebookLogitDump logit_dump;
                const bool dump_logits = logit_dump_path_ && logit_dump_path_[0] &&
                                         std::strcmp(label_, "stream") == 0 && chunk.index == 0;
                if (dump_logits) {
                    logit_dump.path = logit_dump_path_;
                    logit_dump.label = label_;
                    logit_dump.chunk_index = (int)chunk.index;
                    logit_dump.step = step;
                    logit_dump.frame_index = sample_frame_index;
                }
                std::vector<int32_t> stacked_forced_codes;
                const std::vector<int32_t>* forced_codes = nullptr;
                const size_t first_forced_frame =
                    static_cast<size_t>(step) * static_cast<size_t>(h.frame_stacking_factor);
                if (chunk.index == 0 && first_forced_frame < state_.forced_code_frames.size()) {
                    if (!magpietts_stack_forced_code_frames(
                            state_.forced_code_frames, first_forced_frame, h,
                            stacked_forced_codes)) {
                        return cancelWorker();
                    }
                    forced_codes = &stacked_forced_codes;
                }
                if (!local_sampler_->sample(
                        cond.hidden_last, uncond.hidden_last, params.use_cfg, h.cfg_scale,
                        h.temperature, h.top_k, forbid_eos, state_.rng, next_codes, argmax_codes,
                        dump_logits ? &logit_dump : nullptr, forced_codes)) {
                    return cancelWorker();
                }
            } else {
                next_codes = MagpieCodebookSampler::sampleParallel(
                    cond.logits_last, uncond.logits_last, h, params.use_cfg, h.cfg_scale,
                    h.temperature, h.top_k, forbid_eos, state_.rng, &argmax_codes);
            }
        }
        return true;
    }

    // Apply a step's output to the request: attention prior and chunk-end tracking, EOS, the
    // decoder feedback codes and the frames streamed to the codec.
    StepStatus applyStep(const MagpieStepOutput& out) {
        const magpietts_hparams& h = state_.h;
        MagpieTextChunkState& chunk = state_.chunk;
        MagpieLongformAttentionPriorState& attention_prior = state_.attention_prior;
        const int step = chunk.step;
        const int text_len = chunk.text_len;
        const bool final_text_chunk = chunk.final;
        const std::vector<int32_t>& next_codes = out.next_codes;

        bool end_chunk_after_frame = false;
        bool start_suppressing_after_frame = false;
        bool reached_chunk_end = final_text_chunk;
        bool can_catch_up_nonfinal = false;
        if (out.alignment_collected && !out.alignment_scores.empty()) {
            attention_prior.update(h, step, text_len, out.alignment_scores);
            if (params_.verbose) {
                log_longform_attention_prior_trace(
                    label_, (int)chunk.index, step, h, attention_prior);
            }
            const int near_end_threshold = 3;
            const int last_rel = attention_prior.lastAttendedRelative();
            reached_chunk_end = last_rel >= std::max(0, text_len - 1);
            if (!final_text_chunk) {
                can_catch_up_nonfinal = true;
                if (last_rel >= std::max(0, text_len - near_end_threshold)) {
                    ++chunk.near_end_frames;
                } else {
                    chunk.near_end_frames = 0;
                }
                if (chunk.suppress_nonfinal_codec_output) {
                    end_chunk_after_frame = reached_chunk_end;
                } else if (
                    chunk.near_end_frames >= 1 &&
                    chunk.frames_generated >= h.min_generated_frames) {
                    if (reached_chunk_end) {
                        end_chunk_after_frame = true;
                    } else {
                        start_suppressing_after_frame = true;
                    }
                }
            } else if (reached_chunk_end && chunk.frames_generated >= h.min_generated_frames) {
                end_chunk_after_frame = true;
            }
        }

        std::vector<std::vector<int32_t>> codec_frames;
        if (!magpietts_unstack_codes(next_codes, h, codec_frames)) {
            fprintf(stderr, "sampled an invalid stacked MagpieTTS frame\n");
            cancelWorker();
            return StepStatus::Failed;
        }
        const int eos_lane =
            out.forbid_eos ? -1 : magpietts_first_eos_lane(next_codes, out.argmax_codes, h);
        const bool has_eos = eos_lane >= 0 && eos_lane < out.frames_remaining;
        bool terminate_after_frame = false;
        if (has_eos) {
            ggml_nvtx::mark("magpietts_stream_eos");
            if (params_.verbose) {
                fprintf(
                    stderr, "%s EOS detected at frame %d for text chunk %zu/%zu\n", label_, step,
                    chunk.index + 1, state_.token_chunks.size());
            }
            if (final_text_chunk || reached_chunk_end || !can_catch_up_nonfinal) {
                terminate_after_frame = true;
            }
            if (!chunk.suppress_nonfinal_codec_output) {
                chunk.suppress_nonfinal_codec_output = true;
                if (params_.verbose) {
                    fprintf(
                        stderr,
                        "%s suppressing codec output for text chunk %zu/%zu after "
                        "non-final EOS until attention reaches chunk end "
                        "(relative=%d text_len=%d)\n",
                        label_, chunk.index + 1, state_.token_chunks.size(),
                        attention_prior.lastAttendedRelative(), text_len);
                }
            }
        }

        bool first_frame = false;
        metrics_.record_decoder_frame(ggml_time_us(), first_frame);

        for (int c = 0; c < h.audio_codebooks; ++c) {
            for (int lane = 0; lane < h.frame_stacking_factor; ++lane) {
                chunk.audio_codes[c].push_back(next_codes[c + lane * h.audio_codebooks]);
            }
        }

        state_.decoder_frames_generated += h.frame_stacking_factor;
        const int frames_to_emit = magpietts_frames_to_emit(
            out.frames_remaining, h.frame_stacking_factor, has_eos ? eos_lane : -1);
        if (!chunk.suppress_nonfinal_codec_output) {
            for (int lane = 0; lane < frames_to_emit; ++lane) {
                const auto& frame = codec_frames[(size_t)lane];
                if (!code_writer_.write_frame(frame) ||
                    !codec_worker_->write_frame(frame, !engine_mode_)) {
                    fprintf(stderr, "failed to write streamed codec frame\n");
                    if (!engine_mode_)
                        codec_worker_->join();
                    return StepStatus::Failed;
                }
                ++state_.frames_generated;
                ++chunk.frames_generated;
            }
            if (state_.first_audio_pending) {
                state_.first_audio_pending = false;
                if (workspace_.decoder.fusedStepExclusive() && codec_.onAccelerator()) {
                    codec_worker_->wait_first_audio();
                    state_.first_audio_pending = !codec_worker_->first_audio_done();
                }
            }
        } else {
            chunk.suppressed_nonfinal_frames += frames_to_emit;
        }
        if (start_suppressing_after_frame) {
            chunk.suppress_nonfinal_codec_output = true;
            if (params_.verbose) {
                fprintf(
                    stderr,
                    "%s continuing text chunk %zu/%zu without codec output until "
                    "attention reaches chunk end (relative=%d text_len=%d)\n",
                    label_, chunk.index + 1, state_.token_chunks.size(),
                    attention_prior.lastAttendedRelative(), text_len);
            }
        }
        if (end_chunk_after_frame) {
            if (params_.verbose) {
                fprintf(
                    stderr,
                    "%s ending text chunk %zu/%zu after attention reached chunk end "
                    "(relative=%d text_len=%d suppressed_codec_frames=%d)\n",
                    label_, chunk.index + 1, state_.token_chunks.size(),
                    attention_prior.lastAttendedRelative(), text_len,
                    chunk.suppressed_nonfinal_frames);
            }
            return StepStatus::EndSegment;
        }
        if (terminate_after_frame) {
            return StepStatus::EndSegment;
        }
        return StepStatus::Continue;
    }

    // Close a text chunk: longform boundary silence and the text history for the next chunk.
    bool endTextChunk() {
        MagpieTextChunkState& chunk = state_.chunk;
        if (state_.longform_active && !chunk.final) {
            const int boundary_silence_frames =
                state_.boundary_silence_dist(state_.boundary_silence_rng);
            const std::vector<int32_t> silence = codec_worker_->silence_frame();
            for (int i = 0; i < boundary_silence_frames; ++i) {
                if (!code_writer_.write_frame(silence)) {
                    fprintf(stderr, "failed to write streamed silence codec frame\n");
                    return cancelWorker();
                }
                ++state_.frames_generated;
                if (!codec_worker_->write_frame(silence, !engine_mode_)) {
                    if (!engine_mode_)
                        codec_worker_->join();
                    return false;
                }
            }
            if (params_.verbose) {
                fprintf(
                    stderr, "%s inserted %d silence codec frames after text chunk %zu/%zu\n",
                    label_, boundary_silence_frames, chunk.index + 1, state_.token_chunks.size());
            }
        }

        state_.prior_text_tokens.insert(
            state_.prior_text_tokens.end(), chunk.tokens->begin(), chunk.tokens->end());
        state_.absolute_token_offset += (int)chunk.tokens->size();
        return true;
    }

    // Drain the codec worker and report the request's metrics.
    bool finish() {
        magpie_stream_params& params = params_;
        stream_run_metrics& metrics = metrics_;
        metrics.decoder.finish(
            metrics.decoder.last_event_us > 0 ? metrics.decoder.last_event_us : ggml_time_us());

        if (state_.frames_generated == 0) {
            codec_worker_->cancel();
            fprintf(stderr, "no codec frames generated\n");
            return false;
        }

        if (params.flush_partial_chunk) {
            codec_worker_->finish_tokens();
        } else {
            codec_worker_->close_input();
        }
        if (!codec_worker_->join()) {
            return false;
        }

        metrics.generated_frames = state_.frames_generated;
        metrics.finish(outputs_.samples_written, codec_.sampleRate(), state_.codec_fps);
#if defined(MAGPIETTS_CUDA_SAMPLING)
        // -DLTF_CHAIN_TIMING builds only
        magpietts_decoder_fused_timing_report();
        magpietts_lt_fused_timing_report();
#endif
        const double generation_elapsed_s = (ggml_time_us() - t_start_) / 1000000.0;
        const bool warmup = std::strcmp(label_, "warmup") == 0;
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
                summary_prefix, state_.frames_generated, outputs_.samples_written,
                generation_elapsed_s, metrics.encoder_ms, metrics.decoder.first_event_ms,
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

    magpietts_model& magpie_;
    const nc::NanoCodecModel& codec_;
    MagpieStreamingWorkspace& workspace_;
    MagpieRequestBuffers& buffers_;
    MagpieCodecContext& codec_ctx_;
    std::mutex* codec_mutex_ = nullptr;
    ggml_backend_t codec_backend_ = nullptr;
    nc::NanoCodecBatchDecoder* batch_codec_ = nullptr;
    bool defer_encoder_ = false;  // batched prefill runs the text encoder
    int batch_slot_ = -1;
    std::mutex* first_codec_mutex_ = nullptr;
    ggml_backend_t first_codec_backend_ = nullptr;
    magpie_stream_params& params_;
    stream_audio_outputs& outputs_;
    stream_run_metrics& metrics_;
    const char* label_;
    bool write_codes_;
    bool engine_mode_ = false;
    MagpieBatchRequestLimits limits_;
    MagpieStepOutput pending_;  // engine mode: the step being decoded by the batch
    const char* logit_dump_path_ = nullptr;
    int64_t t_start_ = 0;

    LocalCodebookSampler* local_sampler_ = nullptr;
    stream_code_writer code_writer_;
    std::unique_ptr<codec_stream_worker> codec_worker_;
    MagpieRequestState state_;
};

static bool
stream_magpie_to_audio(
    magpietts_model& magpie, const nc::NanoCodecModel& codec, MagpieStreamingWorkspace& workspace,
    magpie_stream_params& params, const std::vector<std::vector<int32_t>>& input_token_chunks,
    stream_audio_outputs& outputs, stream_run_metrics& metrics, const char* run_label,
    bool write_codes) {
    MagpieRequestRunner runner(
        magpie, codec, workspace, params, outputs, metrics, run_label, write_codes);
    return runner.run(input_token_chunks);
}


// A request's device buffers and codec stream context, kept for the next request on the same
// codec lane when it finishes: allocating them per request costs several cudaMalloc/cudaFree
// pairs, and cudaFree waits for the whole device.
static bool
request_pooling_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("NEMO_SPEECH_TTS_REQUEST_POOL");
        return !(v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0));
    }();
    return enabled;
}

struct MagpiePooledRequestState {
    MagpieRequestBuffers buffers;
    MagpieCodecContext codec_ctx;
};

class MagpieRequestStatePool : public std::enable_shared_from_this<MagpieRequestStatePool> {
   public:
    std::shared_ptr<MagpiePooledRequestState> acquire() {
        std::unique_ptr<MagpiePooledRequestState> state;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!free_.empty()) {
                state = std::move(free_.back());
                free_.pop_back();
            }
        }
        if (!state) {
            state = std::make_unique<MagpiePooledRequestState>();
        }
        state->buffers.beginRequest();
        state->codec_ctx.state.clear();
        std::weak_ptr<MagpieRequestStatePool> pool = shared_from_this();
        return std::shared_ptr<MagpiePooledRequestState>(
            state.release(), [pool](MagpiePooledRequestState* p) {
                if (auto owner = pool.lock()) {
                    owner->release(std::unique_ptr<MagpiePooledRequestState>(p));
                } else {
                    delete p;
                }
            });
    }

   private:
    void release(std::unique_ptr<MagpiePooledRequestState> state) {
        std::lock_guard<std::mutex> lock(mutex_);
        free_.push_back(std::move(state));
    }

    std::mutex mutex_;
    std::vector<std::unique_ptr<MagpiePooledRequestState>> free_;
};

// IMagpieBatchRequest over MagpieRequestRunner: the per-request logic of the serial runtime,
// with its decoder steps batched by MagpieBatchScheduler.
class MagpieBatchRequestAdapter final : public IMagpieBatchRequest {
   public:
    MagpieBatchRequestAdapter(
        magpietts_model& magpie, const nc::NanoCodecModel& codec,
        MagpieStreamingWorkspace& workspace, std::mutex* codec_mutex, ggml_backend_t codec_backend,
        const magpie_stream_params& params, const magpie_pcm_callback& pcm_callback,
        stream_run_metrics* metrics, const std::string& run_label, bool write_codes,
        std::shared_ptr<MagpiePooledRequestState> pooled)
        : params_(params), label_(run_label), metrics_(metrics ? metrics : &own_metrics_),
          pooled_(pooled ? std::move(pooled) : std::make_shared<MagpiePooledRequestState>()) {
        outputs_.sample_rate = codec.sampleRate();
        outputs_.pcm_callback = pcm_callback;
        if (std::getenv("NEMO_SPEECH_BATCH_TRACE") && pcm_callback) {
            // per-request timeline: the first audio (pairs with the scheduler's BTRACE prefill)
            auto first = std::make_shared<std::atomic<bool>>(false);
            const void* id = static_cast<const IMagpieBatchRequest*>(this);
            outputs_.pcm_callback = [pcm_callback, first, id](auto&&... args) {
                if (!first->exchange(true)) {
                    const long long t = std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now().time_since_epoch())
                                            .count();
                    fprintf(stderr, "BTRACE audio req=%p t=%lld\n", id, t);
                }
                return pcm_callback(std::forward<decltype(args)>(args)...);
            };
        }
        runner_ = std::make_unique<MagpieRequestRunner>(
            magpie, codec, workspace, pooled_->buffers, pooled_->codec_ctx, codec_mutex,
            codec_backend, params_, outputs_, *metrics_, label_.c_str(), write_codes);
    }

    bool resolve(
        const std::vector<std::vector<int32_t>>& token_chunks,
        const MagpieBatchRequestLimits& limits, std::string* error) {
        return runner_->engineResolve(token_chunks, limits, error);
    }

    bool start(int) override { return runner_->engineStart(); }
    void setBatchCodec(nc::NanoCodecBatchDecoder* decoder) { runner_->setBatchCodec(decoder); }
    void setDeferEncoder(bool defer) { runner_->setDeferEncoder(defer); }
    void setFirstChunkCodec(std::mutex* lock, ggml_backend_t backend) {
        runner_->setFirstChunkCodec(lock, backend);
    }
    bool readyToStep() override { return runner_->engineReady(); }

    bool beginSegment() override {
        const auto& chunks = runner_->state().token_chunks;
        while (next_chunk_ < chunks.size() && chunks[next_chunk_].empty()) {
            ++next_chunk_;
        }
        if (next_chunk_ >= chunks.size()) {
            return false;
        }
        return runner_->engineBeginChunk(next_chunk_++);
    }

    Status prepareStep(MagpieBatchRowInput& row) override { return runner_->enginePrepare(row); }
    Status applyStep(const MagpieBatchRowOutput& out) override { return runner_->engineApply(out); }

    bool endSegment(bool& more) override {
        if (!runner_->engineEndChunk()) {
            return false;
        }
        const auto& chunks = runner_->state().token_chunks;
        more = false;
        for (size_t i = next_chunk_; i < chunks.size(); ++i) {
            more = more || !chunks[i].empty();
        }
        return true;
    }

    bool finish() override { return runner_->engineFinish(); }
    void abort() override { runner_->engineAbort(); }

   private:
    magpie_stream_params params_;
    std::string label_;
    stream_run_metrics own_metrics_;
    stream_run_metrics* metrics_;
    stream_audio_outputs outputs_;
    // returned to its pool after runner_ (declared later, destroyed first) is gone
    std::shared_ptr<MagpiePooledRequestState> pooled_;
    std::unique_ptr<MagpieRequestRunner> runner_;
    size_t next_chunk_ = 0;
};

struct MagpieBatchRequestFactory::Impl {
    // Codec backends (streams) the requests decode on, round robin: decodes on different
    // backends overlap on the GPU; requests sharing one take turns.
    static constexpr int kCodecLanes = 4;

    Impl(
        magpietts_model& magpie_, const nc::NanoCodecModel& codec_, int lanes, int batch_streams,
        bool priority_first_chunk, bool defer_encoder_)
        : magpie(magpie_), codec(codec_), workspace(magpie_, codec_),
          defer_encoder(defer_encoder_) {
        if (priority_first_chunk) {
            first_backend = codec.createComputeBackend();
#if defined(MAGPIETTS_CUDA_SAMPLING)
            if (first_backend && ggml_backend_is_cuda(first_backend)) {
                int least = 0, greatest = 0;
                if (cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess) {
                    ggml_backend_cuda_set_stream_priority(first_backend, greatest);
                }
            }
#endif
        }
        if (batch_streams > 0) {
            batch_codec =
                std::make_unique<nc::NanoCodecBatchDecoder>(codec, batch_streams, batch_streams);
            if (!batch_codec->ok()) {
                fprintf(stderr, "MagpieTTS batch: batched codec unavailable, using codec lanes\n");
                batch_codec.reset();
            } else {
                fprintf(stderr, "MagpieTTS batch: batched codec (%d streams)\n", batch_streams);
            }
        }
        // lane 0 is the model's own backend; the others get their own streams
        codec_backends.push_back(nullptr);
        if (lanes < 1)
            lanes = kCodecLanes;
        for (int i = 1; i < lanes; ++i) {
            ggml_backend_t backend = codec.createComputeBackend();
            if (!backend)
                break;
            codec_backends.push_back(backend);
        }
        codec_mutexes = std::vector<std::mutex>(codec_backends.size());
    }
    ~Impl() {
        for (ggml_backend_t backend : codec_backends)
            if (backend)
                ggml_backend_free(backend);
        if (first_backend)
            ggml_backend_free(first_backend);
    }
    magpietts_model& magpie;
    const nc::NanoCodecModel& codec;
    MagpieStreamingWorkspace workspace;  // lends the text encoder and the codec decoder
    std::vector<ggml_backend_t> codec_backends;
    std::vector<std::mutex> codec_mutexes;
    std::atomic<size_t> next_codec{0};
    bool defer_encoder = false;  // requests leave their text encoder to the batched prefill
    std::vector<std::shared_ptr<MagpieRequestStatePool>> state_pools;  // one per codec lane
    std::mutex state_pools_mutex;
    MagpieRequestStatePool* statePool(size_t lane) {
        std::lock_guard<std::mutex> lock(state_pools_mutex);
        if (state_pools.size() < codec_backends.size())
            state_pools.resize(codec_backends.size());
        if (!state_pools[lane])
            state_pools[lane] = std::make_shared<MagpieRequestStatePool>();
        return state_pools[lane].get();
    }
    std::unique_ptr<nc::NanoCodecBatchDecoder> batch_codec;  // streams decoded in batched calls
    // first chunks: a highest-priority codec stream shared by all requests, one at a time
    ggml_backend_t first_backend = nullptr;
    std::mutex first_mutex;
};

MagpieBatchRequestFactory::MagpieBatchRequestFactory(
    magpietts_model& magpie, const nc::NanoCodecModel& codec, int codec_lanes,
    int batch_codec_streams, bool priority_first_chunk, bool defer_encoder)
    : impl_(std::make_unique<Impl>(
          magpie, codec, codec_lanes, batch_codec_streams, priority_first_chunk, defer_encoder)) {}

MagpieBatchRequestFactory::~MagpieBatchRequestFactory() = default;

std::shared_ptr<IMagpieBatchRequest>
MagpieBatchRequestFactory::create(
    const magpie_stream_params& params, const std::vector<std::vector<int32_t>>& token_chunks,
    const magpie_pcm_callback& pcm_callback, stream_run_metrics* metrics,
    const std::string& run_label, bool write_codes, const MagpieBatchRequestLimits& limits,
    std::string* error) {
    const size_t lane = impl_->next_codec++ % impl_->codec_backends.size();
    auto request = std::make_shared<MagpieBatchRequestAdapter>(
        impl_->magpie, impl_->codec, impl_->workspace, &impl_->codec_mutexes[lane],
        impl_->codec_backends[lane], params, pcm_callback, metrics, run_label, write_codes,
        request_pooling_enabled() ? impl_->statePool(lane)->acquire() : nullptr);
    request->setBatchCodec(impl_->batch_codec.get());
    request->setDeferEncoder(impl_->defer_encoder);
    if (impl_->first_backend) {
        request->setFirstChunkCodec(&impl_->first_mutex, impl_->first_backend);
    }
    if (!request->resolve(token_chunks, limits, error)) {
        return nullptr;
    }
    return request;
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

std::unique_ptr<MagpieBatchEngine>
MagpieStreamingRuntime::createBatchEngine(const MagpieBatchConfig& config, std::string* error) {
    if (!impl_ || !impl_->magpie.loaded() || !impl_->codec.loaded()) {
        if (error)
            *error = "the runtime has no loaded models";
        return nullptr;
    }
    auto engine = std::make_unique<MagpieBatchEngine>(impl_->magpie, impl_->codec, config);
    if (!engine->init(error)) {
        return nullptr;
    }
    return engine;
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
