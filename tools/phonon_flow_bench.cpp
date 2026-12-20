// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Batched flow-LM step: the ggml implementation (PHONON_FLOW_GGML=1) against the fused CUDA step.
//
//   phonon-flow-bench MODEL [--streams N] [--steps N] [--slots N] [--iters N] [--sizes a,b,..]
//                     [--no-parity] [--no-timing]
//
// Parity, teacher-forced: N streams start from the same voice/text prefixes on both paths; each
// step both paths sample from the same state (the CUDA path's KV caches and previous latents are
// copied to the ggml path before every step) with the same noise. Reports the latent and EOS-logit
// differences per step, i.e. one step's error with no compounding.
// Solo vs batched: the ggml path runs the N streams together and each stream alone (free
// running); the latents must be bit-identical.
// Timing: median time of one step (submit + collect) for B streams, and the time per step with
// the pipeline kept full.
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "phonon/model.h"

using namespace nemo_speech::tts::phonon;
using Clock = std::chrono::steady_clock;

namespace {

#if defined(_WIN32)
int
setenv(const char* name, const char* value, int) {
    return _putenv_s(name, value);
}
#endif

#define CUDA_OK(x)                                                               \
    do {                                                                         \
        const cudaError_t e_ = (x);                                              \
        if (e_ != cudaSuccess) {                                                 \
            std::fprintf(stderr, "%s failed: %s\n", #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

std::unique_ptr<FlowBatch>
make(const Model& m, bool ggml, int cap, int slots) {
    setenv("PHONON_FLOW_GGML", ggml ? "1" : "0", 1);
    auto fb = FlowBatch::create(m, cap, slots);
    if (!fb) {
        std::fprintf(stderr, "FlowBatch unavailable (%s path)\n", ggml ? "ggml" : "cuda");
        std::exit(2);
    }
    return fb;
}

// Copies the first n_slots slots of a's KV caches and previous latents into b (same layout; b may
// have extra slots). Both batches are idle (every step collected). Device-to-device cudaMemcpy
// can return before the copy finishes, and both steps run on non-blocking streams that do not
// wait for it, so the device is synchronized before the next submit.
void
copy_state(const FlowBatch& a, const FlowBatch& b, ggml_tensor* prev_a, ggml_tensor* prev_b) {
    CUDA_OK(cudaDeviceSynchronize());
    for (size_t l = 0; l < a.k_cache().size(); ++l) {
        CUDA_OK(cudaMemcpy(
            b.k_cache()[l]->data, a.k_cache()[l]->data, ggml_nbytes(a.k_cache()[l]),
            cudaMemcpyDeviceToDevice));
        CUDA_OK(cudaMemcpy(
            b.v_cache()[l]->data, a.v_cache()[l]->data, ggml_nbytes(a.v_cache()[l]),
            cudaMemcpyDeviceToDevice));
    }
    CUDA_OK(cudaMemcpy(prev_b->data, prev_a->data, ggml_nbytes(prev_a), cudaMemcpyDeviceToDevice));
    CUDA_OK(cudaDeviceSynchronize());
}

// Whole-string positive integer, or exit with a CLI error naming the option.
int
positive(const std::string& opt, const std::string& v) {
    char* end = nullptr;
    errno = 0;
    const long x = std::strtol(v.c_str(), &end, 10);
    if (v.empty() || *end != '\0' || errno != 0 || x < 1 || x > 1 << 20) {
        std::fprintf(stderr, "%s needs a positive integer, got '%s'\n", opt.c_str(), v.c_str());
        std::exit(2);
    }
    return (int)x;
}

struct Stream {
    int voice, rows;
    std::vector<int32_t> tokens;
};

// Prefills each stream's prefix on the staging sequence and starts it in slot i of every batch.
void
start_all(
    const Model& m, FlowLm& staging, std::vector<FlowBatch*> fbs, const std::vector<Stream>& ss,
    std::vector<int>& pos) {
    pos.resize(ss.size());
    for (size_t i = 0; i < ss.size(); ++i) {
        for (FlowBatch* fb : fbs) fb->wait_staging();
        const std::vector<float> emb = m.voice_embedding(ss[i].voice);
        const int vr = m.voice_frames(ss[i].voice);
        staging.prefill_embeddings(emb.data(), vr, 0);
        staging.prefill_tokens(ss[i].tokens, vr);
        staging.set_voice(ss[i].voice);
        const int rows = vr + (int)ss[i].tokens.size();
        for (FlowBatch* fb : fbs) fb->start((int)i, staging, rows, ss[i].voice);
        pos[i] = rows;
    }
    for (FlowBatch* fb : fbs) fb->wait_staging();
}

}  // namespace

int
main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(
            stderr,
            "usage: %s MODEL [--streams N] [--steps N] [--slots N] [--iters N] "
            "[--sizes a,b,..] [--no-parity] [--no-timing]\n",
            argv[0]);
        return 2;
    }
    int n_streams = 12, steps = 40, slots = 256, iters = 30;
    bool parity = true, timing = true;
    std::vector<int> sizes = {1, 4, 16, 64, 128, 256};
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--streams")
            n_streams = positive(a, next());
        else if (a == "--steps")
            steps = positive(a, next());
        else if (a == "--slots")
            slots = positive(a, next());
        else if (a == "--iters")
            iters = positive(a, next());
        else if (a == "--no-parity")
            parity = false;
        else if (a == "--no-timing")
            timing = false;
        else if (a == "--sizes") {
            sizes.clear();
            std::stringstream ss(next());
            for (std::string t; std::getline(ss, t, ',');) sizes.push_back(positive(a, t));
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    ModelOptions mo;
    mo.use_gpu = true;
    auto model = Model::load(argv[1], mo);
    const Hparams& h = model->hparams();
    const int ldim = h.ldim, cap = 512;
    const int vocab = (int)model->weights().text_embd->ne[1];
    const int n_voices = (int)model->voice_names().size();
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float noise_scale = std::sqrt(0.3f);

    n_streams = std::min(n_streams, slots);
    std::vector<Stream> ss(n_streams);
    int max_prefix = 0;
    for (int i = 0; i < n_streams; ++i) {
        ss[i].voice = i % n_voices;
        ss[i].tokens.resize(8 + (i * 7) % 33);
        for (int32_t& t : ss[i].tokens) t = (int32_t)(rng() % vocab);
        max_prefix =
            std::max(max_prefix, model->voice_frames(ss[i].voice) + (int)ss[i].tokens.size());
    }
    // Parity steps every stream from its prefix; the KV cache must hold all of them.
    if (parity && steps > cap - max_prefix) {
        std::fprintf(
            stderr,
            "--steps %d does not fit the %d-row KV cache after the longest prefix (%d rows); use "
            "--steps <= %d\n",
            steps, cap, max_prefix, cap - max_prefix);
        return 2;
    }
    FlowLm staging(*model, cap);

    if (parity) {
        auto ref = make(*model, false, cap, n_streams);
        auto test = make(*model, true, cap, n_streams);
        std::vector<int> pos;
        start_all(*model, staging, {ref.get(), test.get()}, ss, pos);
        std::vector<int> sl(n_streams);
        for (int i = 0; i < n_streams; ++i) sl[i] = i;
        std::vector<float> noise((size_t)n_streams * ldim), la(noise.size()), lb(noise.size());
        std::vector<float> ea(n_streams), eb(n_streams);
        double worst_lat = 0, sum_lat = 0, worst_eos = 0, sig = 0, err = 0;
        size_t count = 0;
        for (int t = 0; t < steps; ++t) {
            copy_state(*ref, *test, ref->prev_latent(), test->prev_latent());
            for (float& x : noise) x = noise_scale * nd(rng);
            ref->submit(n_streams, sl.data(), pos.data(), noise.data());
            ref->collect(la.data(), ea.data());
            test->submit(n_streams, sl.data(), pos.data(), noise.data());
            test->collect(lb.data(), eb.data());
            for (size_t i = 0; i < la.size(); ++i) {
                const double d = std::fabs((double)la[i] - lb[i]);
                worst_lat = std::max(worst_lat, d);
                sum_lat += d;
                sig += (double)la[i] * la[i];
                err += d * d;
                ++count;
            }
            for (int b = 0; b < n_streams; ++b)
                worst_eos = std::max(worst_eos, std::fabs((double)ea[b] - eb[b]));
            for (int& p : pos) ++p;
        }
        std::printf(
            "teacher-forced ggml vs cuda, %d steps x %d streams: latent max |diff| %.2e, mean "
            "%.2e, SNR %.1f dB; EOS logit max |diff| %.2e\n",
            steps, n_streams, worst_lat, sum_lat / count,
            10 * std::log10(sig / std::max(err, 1e-30)), worst_eos);

        // Solo vs batched on the ggml path, free running.
        auto batched = make(*model, true, cap, n_streams);
        auto solo = make(*model, true, cap, n_streams);
        start_all(*model, staging, {batched.get(), solo.get()}, ss, pos);
        std::vector<int> pos_b = pos, pos_s = pos;
        std::vector<std::vector<float>> nz(steps, std::vector<float>((size_t)n_streams * ldim));
        for (auto& v : nz)
            for (float& x : v) x = noise_scale * nd(rng);
        std::vector<float> outb((size_t)steps * n_streams * ldim), outs(outb.size());
        for (int t = 0; t < steps; ++t) {
            batched->submit(n_streams, sl.data(), pos_b.data(), nz[t].data());
            batched->collect(&outb[(size_t)t * n_streams * ldim], eb.data());
            for (int& p : pos_b) ++p;
        }
        for (int b = 0; b < n_streams; ++b) {
            int p = pos_s[b];
            for (int t = 0; t < steps; ++t, ++p) {
                solo->submit(1, &sl[b], &p, &nz[t][(size_t)b * ldim]);
                solo->collect(&outs[((size_t)t * n_streams + b) * ldim], eb.data());
            }
        }
        int mismatched = 0;
        for (int b = 0; b < n_streams; ++b) {
            bool same = true;
            for (int t = 0; t < steps && same; ++t)
                same = std::memcmp(
                           &outb[((size_t)t * n_streams + b) * ldim],
                           &outs[((size_t)t * n_streams + b) * ldim], ldim * sizeof(float)) == 0;
            mismatched += !same;
        }
        std::printf(
            "ggml solo vs batched, %d streams x %d steps (free running): %d stream(s) differ\n",
            n_streams, steps, mismatched);
    }

    if (timing) {
        std::printf(
            "\nstep of B streams (ms): latency = submit + collect, median of %d; "
            "pipelined = per step with %s\n",
            iters, "the pipeline full");
        std::printf("    B   cuda lat   ggml lat   ratio   cuda pipe  ggml pipe   ratio\n");
        std::vector<Stream> one(1, ss[0]);
        for (int B : sizes) {
            if (B < 1 || B > slots)
                continue;
            double res[2][2];
            for (int g = 0; g < 2; ++g) {
                auto fb = make(*model, g == 1, cap, B);
                std::vector<int> pos0;
                std::vector<Stream> sb(B, ss[0]);
                start_all(*model, staging, {fb.get()}, sb, pos0);
                std::vector<int> sl(B);
                for (int i = 0; i < B; ++i) sl[i] = i;
                std::vector<float> noise((size_t)B * ldim, 0.1f), lat(noise.size()), eos(B);
                std::vector<int> pos = pos0;
                auto step = [&]() {
                    fb->submit(B, sl.data(), pos.data(), noise.data());
                    fb->collect(lat.data(), eos.data());
                    for (int& p : pos) p = p + 1 < cap ? p + 1 : pos0[0];
                };
                for (int w = 0; w < 3; ++w) step();
                std::vector<double> t;
                for (int it = 0; it < iters; ++it) {
                    const auto t0 = Clock::now();
                    step();
                    t.push_back(
                        std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
                std::sort(t.begin(), t.end());
                res[g][0] = t[t.size() / 2];
                // Pipelined: keep depth steps in flight.
                const int depth = fb->pipeline_depth();
                const auto t0 = Clock::now();
                int queued = 0;
                for (int it = 0; it < iters; ++it) {
                    if (queued == depth) {
                        fb->collect(lat.data(), eos.data());
                        --queued;
                    }
                    fb->submit(B, sl.data(), pos.data(), noise.data());
                    ++queued;
                    for (int& p : pos) p = p + 1 < cap ? p + 1 : pos0[0];
                }
                while (queued-- > 0) fb->collect(lat.data(), eos.data());
                res[g][1] =
                    std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / iters;
            }
            std::printf(
                "  %3d  %9.3f  %9.3f  %6.2fx  %9.3f  %9.3f  %6.2fx\n", B, res[0][0], res[1][0],
                res[1][0] / res[0][0], res[0][1], res[1][1], res[1][1] / res[0][1]);
        }
    }
    return 0;
}
