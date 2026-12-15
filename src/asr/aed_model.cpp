// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "aed_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "aed_runner.h"
#include "batching/blocking.h"
#include "batching/static_runner.h"
#include "errors.h"

namespace nemo_speech::asr {

namespace {

int
mel_frames(const MelSpecConfig& fe, size_t n_samples) {
    const int hop = static_cast<int>(fe.window_stride * fe.sample_rate + 0.5f);
    return static_cast<int>(n_samples / static_cast<size_t>(hop)) + 1;
}

}  // namespace

AedModel::AedModel(ggml_runtime::BackendManager& bm, Common&& c, const BatchingConfig& batching)
    : AsrModel(bm, std::move(c), batching), batching_(batching) {
#if !defined(NEMO_SPEECH_GGML_PATCHED)
    throw std::runtime_error("Canary requires a build with NEMO_SPEECH_GGML_PATCHED=ON");
#endif
    cfg_ = load_aed_config(*loader());
    tokenizer_ = AedTokenizer(vocab_, cfg_.tok_langs, cfg_.tok_offsets);
    if (tokenizer_.size() != cfg_.vocab_size) {
        throw std::runtime_error("Canary: tokenizer and decoder vocabulary sizes differ");
    }
    limits_.max_seq = cfg_.max_seq;
    limits_.max_generation_delta = cfg_.max_generation_delta;
    limits_.eos_id = cfg_.eos_id;
    limits_.pad_id = cfg_.pad_id;
    limits_.frame_sec = ms_per_enc_frame() / 1000.0;
    limits_.sample_rate = fe_cfg_.sample_rate;

    // CPU frontend on every backend: its FP64 FFT matches NeMo's features most closely, and it runs
    // beside the GPU, while the GPU frontend's per-request uploads and downloads stall the encoder
    // (measured end to end at batch 32: CPU about 7% faster).
    offline_fe_ = std::make_unique<MelSpectrogramExtractor>(fe_cfg_, nullptr, batching);
    apply_model_mel_basis(*offline_fe_);

    const int rows =
        batching.enabled
            ? std::max(1, std::min(batching.max_batch_size, batching.state_arena_slots))
            : 1;
    const int ahead =
        rows > 1 ? (batching.aed.encode_ahead_slots < 0 ? rows : batching.aed.encode_ahead_slots)
                 : 0;
    const int64_t slots = static_cast<int64_t>(rows) + ahead;
    if (slots >= std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Canary decode and encode-ahead slots exceed the slot limit");
    }
    build_network(static_cast<int>(slots), rows, kMaxSegmentSeconds);

    // Encoder passes are efficient only on many segments. Without encode-ahead, freed slots gather
    // (up to 8 decode steps, or until a quarter of the rows wait) into one prefill. With it, the
    // waiting prefilled requests keep every decode row busy, so prefill gathers half of them.
    engine_cfg_.max_slots = net_->slots();
    engine_cfg_.max_decode_rows = net_->decodeSeats();
    engine_cfg_.max_prefills_per_iter = net_->decodeSeats();
    engine_cfg_.max_decode_steps_before_prefill = ahead > 0 ? 32 : 8;
    engine_cfg_.prefill_batch_min = std::max(1, ahead > 0 ? ahead / 2 : rows / 4);
    engine_cfg_.max_queue_depth = static_cast<size_t>(std::max(1, batching.max_queue_depth));
    GGMLF_LOG_INFO(
        "[asr_model] canary decoder: %d layers, prompt %s, %zu languages, %d slot(s), %d decode "
        "row(s), "
        "%d-lane steps\n",
        cfg_.n_layers, cfg_.prompt_format.c_str(), cfg_.languages.size(), net_->slots(),
        net_->decodeSeats(), net_->stepLanes());
}

AedModel::~AedModel() {
    if (engine_) {
        engine_->stop();
    }
}

std::vector<AsrModel::DiagSession>
AedModel::diagnostic_sessions() const {
    std::vector<DiagSession> out;
    for (ggml_runtime::Session* s : net_->sessions()) out.push_back({"canary", s});
    return out;
}

bool
AedModel::supports_language(const std::string& code) const {
    const std::string base = aed_base_language(code);
    return std::find(cfg_.languages.begin(), cfg_.languages.end(), base) != cfg_.languages.end();
}

std::vector<int32_t>
AedModel::prompt_ids(const AedTask& task) const {
    return aed_build_prompt(cfg_.prompt_format, tokenizer_, cfg_.languages, task);
}

std::vector<AedSegment>
AedModel::segment(const float* audio, size_t n_samples) const {
    const int sr = fe_cfg_.sample_rate;
    const size_t max_len = static_cast<size_t>(kMaxSegmentSeconds * sr);
    const size_t search = static_cast<size_t>(5.0 * sr);
    const size_t win = static_cast<size_t>(0.05 * sr);
    std::vector<AedSegment> out;
    size_t begin = 0;
    while (n_samples - begin > max_len) {
        // Near-equal parts: cut at the quietest 50 ms window within 5 s of the ideal boundary
        // (never past max_len), so no segment is left with a short tail of context.
        const size_t rest = n_samples - begin;
        const size_t parts = (rest + max_len - 1) / max_len;
        const size_t ideal = begin + rest / parts;
        const size_t lo = std::max(begin + win, ideal > search ? ideal - search : 0);
        const size_t hi = std::min(begin + max_len, ideal + search);
        size_t best = std::min(ideal, begin + max_len);
        double best_energy = -1.0;
        for (size_t s = lo; s + win <= hi; s += win / 2) {
            double e = 0.0;
            for (size_t i = s; i < s + win; ++i) e += static_cast<double>(audio[i]) * audio[i];
            if (best_energy < 0.0 || e < best_energy) {
                best_energy = e;
                best = s + win / 2;
            }
        }
        out.push_back({begin, best});
        begin = best;
    }
    if (n_samples > begin) {
        out.push_back({begin, n_samples});
    }
    return out;
}

std::shared_ptr<AedRequest>
AedModel::make_request(
    const float* audio, size_t n_samples, const AedTask& task, std::string* error) const {
    try {
        if (!audio || n_samples == 0) {
            throw std::invalid_argument("empty audio");
        }
        if (task.timestamps && !supports_timestamps()) {
            throw std::invalid_argument("this Canary model does not predict timestamps");
        }
        std::vector<int32_t> prompt = prompt_ids(task);
        return std::make_shared<AedRequest>(
            audio, segment(audio, n_samples), std::move(prompt), limits_, tokenizer_,
            task.timestamps);
    }
    catch (const std::invalid_argument& e) {
        if (error)
            *error = e.what();
        return nullptr;
    }
}

void
AedModel::ensure_no_engine(const char* what) const {
    if (engine_running()) {
        throw std::logic_error(
            std::string(what) + " cannot run while the Canary batching engine runs");
    }
}

AedResult
AedModel::transcribe(const float* audio, size_t n_samples, const AedTask& task) {
    std::string error;
    auto request = make_request(audio, n_samples, task, &error);
    if (!request) {
        AedResult r;
        r.error = error;
        return r;
    }
    transcribe_static({request}, 1);
    return request->result();
}

std::vector<AedResult>
AedModel::transcribe_static(
    const std::vector<std::shared_ptr<AedRequest>>& requests, int batch, double* decode_seconds) {
    std::lock_guard<std::mutex> lock(run_mu_);
    ensure_no_engine("static batching");
    batch = std::max(1, std::min(batch, net_->decodeSeats()));
    // Longest first, so each batch holds segments of similar length: less encoder padding and
    // fewer steps spent waiting on one long row. Results keep the callers' order.
    std::vector<std::shared_ptr<batching::IRequest<AedTraits>>> generic(
        requests.begin(), requests.end());
    std::stable_sort(generic.begin(), generic.end(), [&](const auto& a, const auto& b) {
        auto samples = [](const auto& r) {
            return r ? static_cast<const AedRequest&>(*r).firstSegmentSamples() : 0;
        };
        return samples(a) > samples(b);
    });
    batching::StaticBatchRunner<AedTraits> runner(*backend_, batch, net_->slots());
    const auto t0 = std::chrono::steady_clock::now();
    runner.run(generic);
    if (decode_seconds) {
        *decode_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    std::vector<AedResult> out;
    out.reserve(requests.size());
    for (const auto& r : requests) out.push_back(r ? r->result() : AedResult{});
    return out;
}

void
AedModel::build_network(int slots, int decode_seats, double memory_seconds) {
    AedNetwork::Options options;
    options.slots = slots;
    options.decode_seats = decode_seats;
    options.step_lanes = step_lanes_for(decode_seats);
    const size_t max_samples = static_cast<size_t>(memory_seconds * fe_cfg_.sample_rate);
    options.max_enc_frames = enc_cfg_.subsample_time_length(mel_frames(fe_cfg_, max_samples));
    options.threads = bm_->get_params().n_threads;
    // An all-F32 model computes in FP32 and batches its encoder exactly; without exact batching,
    // every model uses TF32 and batches its encoder.
    const bool exact = batching_.aed.exact_batching;
    options.fp32_math = exact && loader()->get_u32("general.file_type", 1) == 0;
    options.batch_encoder = options.fp32_math || !exact;
    // only batching overlaps encoding with decoding
    options.encoder_stream = batching_.aed.encoder_stream && decode_seats > 1;
    options.max_encode_batch = batching_.aed.max_encode_batch;
    backend_.reset();
    net_.reset();
    net_ = std::make_unique<AedNetwork>(*bm_, loader(), enc_cfg_, cfg_, options);
    backend_ = std::make_unique<AedBatchBackend>(*net_, *offline_fe_);
}

void
AedModel::set_memory_seconds(double seconds) {
    std::lock_guard<std::mutex> lock(run_mu_);
    ensure_no_engine("resizing the encoder memory");
    build_network(net_->slots(), net_->decodeSeats(), std::max(seconds, kMaxSegmentSeconds));
}

AedResult
AedModel::teacher_forced(
    const float* audio, size_t n_samples, const std::vector<int32_t>& prompt,
    const std::vector<int32_t>& targets) {
    if (targets.empty()) {
        throw std::invalid_argument("Canary teacher forcing requires at least one target");
    }
    auto request = std::make_shared<AedRequest>(
        audio, std::vector<AedSegment>{{0, n_samples}}, prompt, limits_, tokenizer_, false,
        &targets);
    transcribe_static({request}, 1);
    return request->result();
}

void
AedModel::set_engine_config(const batching::SchedulerConfig& config) {
    std::lock_guard<std::mutex> run_lock(run_mu_);
    std::lock_guard<std::mutex> lock(engine_mu_);
    if (engine_) {
        throw std::logic_error("the Canary batching engine already runs");
    }
    engine_cfg_ = config;
    engine_cfg_.max_slots = std::min(std::max(1, config.max_slots), net_->slots());
    const int rows = config.max_decode_rows > 0 ? config.max_decode_rows : engine_cfg_.max_slots;
    engine_cfg_.max_decode_rows = std::min(rows, net_->decodeSeats());
}

AedScheduler&
AedModel::engine() {
    std::lock_guard<std::mutex> run_lock(run_mu_);
    std::lock_guard<std::mutex> lock(engine_mu_);
    if (!engine_) {
        auto engine = std::make_unique<AedScheduler>(*backend_, engine_cfg_);
        engine->start();
        engine_ = std::move(engine);
    }
    return *engine_;
}

bool
AedModel::engine_running() const {
    std::lock_guard<std::mutex> lock(engine_mu_);
    return static_cast<bool>(engine_);
}

batching::SchedulerConfig
AedModel::engine_config() const {
    std::lock_guard<std::mutex> lock(engine_mu_);
    return engine_cfg_;
}

batching::Stats
AedModel::engine_stats() const {
    std::lock_guard<std::mutex> lock(engine_mu_);
    return engine_ ? engine_->stats() : batching::Stats{};
}

std::unique_ptr<AsrRunner>
AedModel::make_request_runner() {
    return std::make_unique<AedRunner>(this);
}

bool
AedModel::translates(const std::string& source, const std::string& target) const {
    if (target.empty())
        return false;
    const std::string src = aed_base_language(source);
    const std::string dst = aed_base_language(target);
    return aed_supports_pair(src, dst) && supports_language(src) && supports_language(dst);
}

bool
AedModel::decode_batch_stats(
    uint64_t& steps, uint64_t& rows, int& max_batch, uint64_t* singletons,
    bool reset_decode_peak) const {
    std::lock_guard<std::mutex> lock(engine_mu_);
    if (!engine_)
        return false;
    const batching::Stats st = engine_->stats(reset_decode_peak);
    steps = st.decode_steps;
    rows = st.decode_rows;
    max_batch = st.max_decode_rows;
    if (singletons)
        *singletons = st.singleton_steps;
    return true;
}

AedResult
AedModel::recognize(
    const float* audio, size_t n_samples, const AedTask& task,
    const std::function<bool()>& cancelled) {
    if (cancelled && cancelled()) {
        throw Cancelled("Canary request cancelled");
    }
    std::string error;
    auto request = make_request(audio, n_samples, task, &error);
    if (!request) {
        throw std::invalid_argument(error);
    }
    bool batched;
    {
        std::lock_guard<std::mutex> lock(run_mu_);
        batched = batching_.enabled && net_->decodeSeats() > 1;
    }
    if (!batched) {
        request->set_cancellation_check(cancelled);
        transcribe_static({request}, 1);
        if (request->result().cancelled) {
            throw Cancelled("Canary request cancelled");
        }
        return request->result();
    }

    AedScheduler& sched = engine();
    using batching::CompletionStatus;
    CompletionStatus status = CompletionStatus::Failed;
    std::function<void(int64_t)> poll;
    if (cancelled) {
        poll = [&](int64_t id) {
            if (cancelled()) {
                sched.cancel(id);
            }
        };
    }
    const bool ok = batching::submit_and_wait(
        [&](std::function<void(bool)> done) {
            batching::SubmitRejection rejection = batching::SubmitRejection::InvalidRequest;
            const int64_t id = sched.submitWithStatus(
                request,
                [&, done = std::move(done)](CompletionStatus reason) {
                    status = reason;
                    done(reason == CompletionStatus::Succeeded);
                },
                &rejection);
            if (id < 0) {
                if (rejection == batching::SubmitRejection::QueueFull)
                    throw ResourceExhausted("Canary batching queue is full");
                if (rejection == batching::SubmitRejection::Stopped)
                    throw Unavailable("Canary batching engine is shutting down");
            }
            return id;
        },
        {}, poll);
    if (status == CompletionStatus::Cancelled) {
        throw Cancelled("Canary request cancelled");
    }
    if (!ok)
        throw std::runtime_error("Canary batching engine failed the request");
    return request->result();
}

void
AedModel::mel(const float* audio, size_t n_samples, std::vector<float>& features, int& n_frames) {
    offline_fe_->compute(audio, n_samples, features, n_frames);
}

void
AedModel::encode(const float* audio, size_t n_samples, std::vector<float>& enc, int& n_enc) {
    std::lock_guard<std::mutex> lock(run_mu_);
    ensure_no_engine("diagnostic encoding");
    std::vector<float> feats;
    int n_frames = 0;
    offline_fe_->compute(audio, n_samples, feats, n_frames);
    n_enc = net_->encode(feats.data(), n_frames, enc);
}

void
AedModel::encode_batch(
    const std::vector<std::vector<float>>& audios, std::vector<std::vector<float>>& enc) {
    std::lock_guard<std::mutex> lock(run_mu_);
    ensure_no_engine("diagnostic encoding");
    std::vector<std::vector<float>> feats(audios.size());
    std::vector<int> frames(audios.size());
    std::vector<const float*> ptrs;
    for (size_t i = 0; i < audios.size(); ++i) {
        offline_fe_->compute(audios[i].data(), audios[i].size(), feats[i], frames[i]);
        ptrs.push_back(feats[i].data());
    }
    net_->encodeBatch(ptrs, frames, enc);
}

}  // namespace nemo_speech::asr
