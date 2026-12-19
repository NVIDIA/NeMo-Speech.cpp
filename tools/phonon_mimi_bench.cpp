// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Batched Mimi decoder: parity between two decoder paths, and decode time vs batch size.
//
//   phonon-mimi-bench MODEL [--ref PATH] [--test PATH] [--slots N] [--iters N] [--sizes a,b,...]
//                     [--no-parity] [--no-timing]
//
// PATH selects the decoder implementation through the PHONON_MIMI_* switches it is built with:
//   ggml      the whole decoder as a ggml graph            (PHONON_MIMI_FAST=0)
//   ggml-tf   ggml transformer, CUDA SEANet decoder        (PHONON_MIMI_FAST=1
//   PHONON_MIMI_TF_CUDA=0) cuda      transformer and SEANet decoder in raw CUDA (PHONON_MIMI_FAST=1
//   PHONON_MIMI_TF_CUDA=1)
//
// Parity: 12 consecutive decodes of 37 streams (state carried; includes 1- and 2-frame calls) on
// both paths, reporting per-stream PCM SNR of --test against --ref, and each path's solo-vs-
// batched SNR for one stream. Timing: median wall time of one decode of B streams x 4 frames.
#include <algorithm>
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

#if defined(_WIN32)
static int
setenv(const char* name, const char* value, int) {
    return _putenv_s(name, value);
}
#endif

namespace {

bool
select_path(const std::string& p) {
    if (p == "ggml") {
        setenv("PHONON_MIMI_FAST", "0", 1);
        setenv("PHONON_MIMI_TF_CUDA", "0", 1);
    } else if (p == "ggml-tf") {
        setenv("PHONON_MIMI_FAST", "1", 1);
        setenv("PHONON_MIMI_TF_CUDA", "0", 1);
    } else if (p == "cuda") {
        setenv("PHONON_MIMI_FAST", "1", 1);
        setenv("PHONON_MIMI_TF_CUDA", "1", 1);
    } else {
        return false;
    }
    return true;
}

std::unique_ptr<MimiDecoder>
make(const Model& m, const std::string& path, int slots) {
    if (!select_path(path)) {
        std::fprintf(stderr, "unknown path '%s' (ggml | ggml-tf | cuda)\n", path.c_str());
        std::exit(2);
    }
    auto d = std::make_unique<MimiDecoder>(m, slots);
    // The requested path may not run: one slot always uses the single-stream ggml graph, and the
    // CUDA decoder falls back to ggml when it cannot start. Results under the wrong name would
    // compare a path with itself.
    if (path != d->decoder_path()) {
        std::fprintf(
            stderr, "path '%s' requested, but the decoder runs '%s' (slots %d)\n", path.c_str(),
            d->decoder_path(), slots);
        std::exit(1);
    }
    return d;
}

double
snr_db(double sig, double err) {
    return 10 * std::log10(sig / std::max(err, 1e-30));
}

}  // namespace

int
main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(
            stderr,
            "usage: %s MODEL [--ref PATH] [--test PATH] [--slots N] [--iters N] [--sizes a,b,..] "
            "[--no-parity] [--no-timing]\n",
            argv[0]);
        return 2;
    }
    std::string ref_path = "cuda", test_path = "ggml-tf";
    int slots = 128, iters = 20;
    bool parity = true, timing = true;
    std::vector<int> sizes = {1, 8, 16, 32, 64, 70, 128};
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--ref")
            ref_path = next();
        else if (a == "--test")
            test_path = next();
        else if (a == "--slots" || a == "--iters") {
            // Whole-string positive count: 0 would index empty buffers / an empty sample vector.
            const std::string v = next();
            char* end = nullptr;
            const long x = std::strtol(v.c_str(), &end, 10);
            if (v.empty() || *end != '\0' || x < 1 || x > 1 << 20) {
                std::fprintf(
                    stderr, "%s needs a positive integer, got '%s'\n", a.c_str(), v.c_str());
                return 2;
            }
            (a == "--slots" ? slots : iters) = (int)x;
        } else if (a == "--no-parity")
            parity = false;
        else if (a == "--no-timing")
            timing = false;
        else if (a == "--sizes") {
            sizes.clear();
            std::stringstream ss(next());
            for (std::string t; std::getline(ss, t, ',');) sizes.push_back(std::atoi(t.c_str()));
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }

    ModelOptions mo;
    mo.use_gpu = true;
    auto model = Model::load(argv[1], mo);
    const Hparams& h = model->hparams();
    const int F = 4, fs = h.frame_samples();
    std::vector<int> sl(slots);
    for (int i = 0; i < slots; ++i) sl[i] = i;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);

    if (parity) {
        auto ref = make(*model, ref_path, slots), ref_solo = make(*model, ref_path, slots);
        auto test = make(*model, test_path, slots), test_solo = make(*model, test_path, slots);
        const int n = std::min(37, slots), calls = 12, probe = std::min(5, n - 1);
        std::vector<float> lat((size_t)n * F * h.ldim), pr((size_t)n * F * fs),
            pt((size_t)n * F * fs), prs((size_t)F * fs), pts((size_t)F * fs);
        std::vector<double> sig(n, 0), err(n, 0);
        double s_ref = 0, e_ref = 0, s_test = 0, e_test = 0, maxabs = 0;
        for (int c = 0; c < calls; ++c) {
            for (float& x : lat) x = nd(rng);
            const int frames = c == 3 ? 1 : c == 7 ? 2 : F;
            const size_t per = (size_t)frames * fs;
            std::vector<float> l2((size_t)n * frames * h.ldim);
            for (int b = 0; b < n; ++b)
                std::memcpy(
                    &l2[(size_t)b * frames * h.ldim], &lat[(size_t)b * F * h.ldim],
                    (size_t)frames * h.ldim * sizeof(float));
            const float* lp = &l2[(size_t)probe * frames * h.ldim];
            ref->decode(n, sl.data(), l2.data(), frames, pr.data());
            test->decode(n, sl.data(), l2.data(), frames, pt.data());
            ref_solo->decode(1, &sl[probe], lp, frames, prs.data());
            test_solo->decode(1, &sl[probe], lp, frames, pts.data());
            for (int b = 0; b < n; ++b)
                for (size_t i = 0; i < per; ++i) {
                    const double r = pr[b * per + i], d = pt[b * per + i] - r;
                    sig[b] += r * r;
                    err[b] += d * d;
                    maxabs = std::max(maxabs, std::fabs(d));
                }
            for (size_t i = 0; i < per; ++i) {
                double a = pr[probe * per + i], d = prs[i] - a;
                s_ref += a * a;
                e_ref += d * d;
                a = pt[probe * per + i];
                d = pts[i] - a;
                s_test += a * a;
                e_test += d * d;
            }
        }
        double worst = 1e9, mean = 0;
        for (int b = 0; b < n; ++b) {
            const double s = snr_db(sig[b], err[b]);
            worst = std::min(worst, s);
            mean += s / n;
        }
        std::printf(
            "parity %s vs %s, %d decodes x %d streams: SNR mean %.1f dB, worst %.1f dB, "
            "max |diff| %.2e\n",
            test_path.c_str(), ref_path.c_str(), calls, n, mean, worst, maxabs);
        std::printf(
            "solo vs batched PCM SNR (stream %d): %s %.1f dB, %s %.1f dB\n", probe,
            ref_path.c_str(), snr_db(s_ref, e_ref), test_path.c_str(), snr_db(s_test, e_test));
    }

    if (timing) {
        auto ref = make(*model, ref_path, slots);
        auto test = make(*model, test_path, slots);
        std::vector<float> lt((size_t)slots * F * h.ldim), pc((size_t)slots * F * fs);
        for (float& x : lt) x = nd(rng);
        std::printf("\ndecode of B streams x %d frames, median of %d (ms)\n", F, iters);
        std::printf(
            "    B  %10s  %10s   ratio   %s us/frame\n", ref_path.c_str(), test_path.c_str(),
            test_path.c_str());
        for (int B : sizes) {
            if (B < 1 || B > slots)
                continue;
            double tm[2];
            for (int k = 0; k < 2; ++k) {
                MimiDecoder& d = k ? *test : *ref;
                std::vector<double> t;
                for (int it = 0; it < iters + 3; ++it) {
                    if (it % 8 == 0)
                        d.reset();  // keep positions in a realistic range
                    const auto t0 = Clock::now();
                    d.decode(B, sl.data(), lt.data(), F, pc.data());
                    if (it >= 3)
                        t.push_back(
                            std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
                std::sort(t.begin(), t.end());
                tm[k] = t[t.size() / 2];
            }
            std::printf(
                "  %3d  %10.3f  %10.3f  %6.2fx  %8.1f\n", B, tm[0], tm[1], tm[1] / tm[0],
                1e3 * tm[1] / (B * F));
        }
    }
    return 0;
}
