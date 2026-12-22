// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "batch_engine.h"

#include <algorithm>

#include "batch_backend.h"
#include "batch_request.h"
#include "batching/blocking.h"

namespace nemo_speech::tts {

MagpieBatchEngine::MagpieBatchEngine(
    magpietts_model& magpie, const nanocodec::NanoCodecModel& codec,
    const MagpieBatchConfig& config)
    : magpie_(magpie), codec_(codec), config_(config) {}

MagpieBatchEngine::~MagpieBatchEngine() {
    stop();
}

bool
MagpieBatchEngine::init(std::string* error) {
    if (scheduler_) {
        return true;
    }
    if (!magpie_.loaded() || !codec_.loaded()) {
        if (error)
            *error = "the Magpie and codec models must be loaded";
        return false;
    }
    if (magpie_.hparams.audio_codebooks != codec_.numCodebooks()) {
        if (error)
            *error = "MagpieTTS and NanoCodec codebook counts differ";
        return false;
    }
    auto backend = std::make_unique<MagpieBatchModelBackend>(magpie_, config_);
    if (!backend->init(error)) {
        if (!config_.kv_f16) {
            return false;
        }
        // F16 K/V arenas run on the fused kernels only: without them, F32 arenas
        config_.kv_f16 = false;
        backend = std::make_unique<MagpieBatchModelBackend>(magpie_, config_);
        if (!backend->init(error)) {
            return false;
        }
    }
    // Requests sharing a codec lane decode one at a time. With fewer lanes than slots the decoder
    // outruns the codec, chunks queue and audio arrives in bursts (measured on GB10: the p99
    // inter-chunk gap grows with slots per lane), so auto gives one lane per slot, 4 to 64.
    const int lanes =
        config_.codec_lanes > 0 ? config_.codec_lanes : std::clamp(config_.max_slots, 4, 64);
    // batched codec: a slot per live request (the scheduler admits up to 2 x max_slots)
    const int batch_streams = config_.codec_batch ? 2 * config_.max_slots : 0;
    auto factory = std::make_unique<MagpieBatchRequestFactory>(
        magpie_, codec_, lanes, batch_streams, config_.codec_priority_first_chunk,
        backend->defersEncoder());
    auto scheduler = std::make_unique<MagpieBatchScheduler>(*backend, config_);
    scheduler->start();
    backend_ = std::move(backend);
    factory_ = std::move(factory);
    scheduler_ = std::move(scheduler);
    return true;
}

void
MagpieBatchEngine::stop() {
    if (scheduler_) {
        scheduler_->stop();
    }
    if (backend_) {
        backend_->kernelTimingReport();  // -DBF_TIMING builds only; no-op otherwise
    }
}

int64_t
MagpieBatchEngine::submit(
    const magpie_stream_params& params, const std::vector<std::vector<int32_t>>& token_chunks,
    const magpie_pcm_callback& pcm_callback, stream_run_metrics* metrics,
    const std::string& run_label, Done done, std::string* error) {
    auto reject = [&](const char* message) -> int64_t {
        if (error)
            *error = message;
        return -1;
    };
    if (!scheduler_) {
        return reject("the batching engine is not initialized");
    }
    if (!params.use_kv_cache) {
        return reject("in-flight batching requires the decoder KV cache");
    }
    if (params.lt_fp32 && !config_.lt_fp32) {
        return reject("--tts.lt-fp32 must be enabled when configuring the batching engine");
    }
    const ggml_backend_t lt_backend = backend_->localTransformerBackend();
    if ((params.lt_backend == MAGPIETTS_BACKEND_CPU && !ggml_backend_is_cpu(lt_backend)) ||
        (params.lt_backend == MAGPIETTS_BACKEND_CUDA && !magpietts_backend_is_cuda(lt_backend))) {
        return reject("--tts.lt-backend does not match the batching engine's local transformer");
    }
    if (!ggml_backend_is_cpu(lt_backend) && params.sampling_backend != MAGPIETTS_BACKEND_AUTO &&
        (params.sampling_backend == MAGPIETTS_BACKEND_CUDA) != backend_->usesCudaSampling()) {
        return reject("--tts.sampling-backend must match the batching engine's configuration");
    }
    MagpieBatchRequestLimits limits;
    limits.use_cfg = config_.use_cfg;
    limits.text_capacity = backend_->textCapacity();
    limits.max_decoder_positions = backend_->maxDecoderPositions();
    std::shared_ptr<IMagpieBatchRequest> request = factory_->create(
        params, token_chunks, pcm_callback, metrics, run_label, false, limits, error);
    if (!request) {
        return -1;
    }
    const int64_t id = scheduler_->submit(std::move(request), std::move(done));
    if (id < 0 && error) {
        *error = "the batching queue is full";
    }
    return id;
}

bool
MagpieBatchEngine::cancel(int64_t id) {
    return scheduler_ && scheduler_->cancel(id);
}

bool
MagpieBatchEngine::synthesize(
    const magpie_stream_params& params, const std::vector<std::vector<int32_t>>& token_chunks,
    const magpie_pcm_callback& pcm_callback, stream_run_metrics& metrics,
    const std::string& run_label, std::string* error) {
    return batching::submit_and_wait([&](std::function<void(bool)> done) {
        return submit(
            params, token_chunks, pcm_callback, &metrics, run_label, std::move(done), error);
    });
}

bool
MagpieBatchEngine::fusedKernels() const {
    return backend_ && backend_->fused();
}

int
MagpieBatchEngine::slotOf(int64_t id) const {
    return scheduler_ ? scheduler_->slotOf(id) : -1;
}

MagpieBatchStats
MagpieBatchEngine::stats() const {
    return scheduler_ ? scheduler_->stats() : MagpieBatchStats{};
}

}  // namespace nemo_speech::tts
