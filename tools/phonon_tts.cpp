// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Phonon TTS developer tool: synthesize one text or a line-per-utterance file, write WAVs, and
// report streaming timings (RTFx = audio seconds / generation wall seconds, TTFA = request start
// to first PCM). Also dumps per-frame latents/EOS logits and replays recorded noise for parity
// checks against the reference runtime. With --concurrency N, N requests run at once (in-flight
// batching on the GPU) and --check-solo verifies that every request matches its line run alone
// (latents bit-identical, PCM above an SNR floor).
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "phonon/model.h"
#include "phonon/runtime.h"

using namespace nemo_speech::tts::phonon;

namespace {

void
usage() {
    fprintf(
        stderr,
        "usage: phonon-tts --model M.gguf (--text TEXT | --input LINES.txt) [-o out.wav | "
        "--out-dir DIR]\n"
        "  [--voice NAME] [--lang en] [--seed N] [--temperature T] [--cpu] [--gpu N]\n"
        "  [--flow-threads N] [--codec-threads N] [--codec-min-batch N] [--warmup N] [--passes N]\n"
        "  [--dump-frames FILE] [--replay-noise FILE] [--json FILE] [--verbose]\n"
        "  [--concurrency N [--requests N] [--max-streams N] [--max-queue N] [--check-solo]\n"
        "   [--riva-compat [--throttle-ms N] [--offset-ms N]]]\n");
}

void
write_wav(const std::string& path, const std::vector<float>& pcm, int rate) {
    std::ofstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("cannot write " + path);
    auto u32 = [&](uint32_t v) { f.write((const char*)&v, 4); };
    auto u16 = [&](uint16_t v) { f.write((const char*)&v, 2); };
    const uint32_t data = (uint32_t)pcm.size() * 2;
    f.write("RIFF", 4);
    u32(36 + data);
    f.write("WAVEfmt ", 8);
    u32(16);
    u16(1);
    u16(1);
    u32((uint32_t)rate);
    u32((uint32_t)rate * 2);
    u16(2);
    u16(16);
    f.write("data", 4);
    u32(data);
    for (float s : pcm) {
        const int16_t v = (int16_t)(std::clamp(s, -1.0f, 1.0f) * 32767.0f);
        f.write((const char*)&v, 2);
    }
    f.close();
    if (!f)
        throw std::runtime_error("cannot write " + path + " (write failed)");
}

// fopen for a requested report file; throws instead of returning null.
FILE*
open_output(const std::string& path, const char* mode) {
    FILE* f = fopen(path.c_str(), mode);
    if (!f)
        throw std::runtime_error("cannot open " + path + ": " + strerror(errno));
    return f;
}

// Closes a file from open_output; throws if any write to it or the close failed (e.g. disk full).
void
close_output(FILE* f, const std::string& path) {
    const bool write_err = ferror(f) != 0;
    if (fclose(f) != 0 || write_err)
        throw std::runtime_error("cannot write " + path + " (write failed)");
}

// A report file opened before the run (so a bad path fails before any synthesis), written at the
// end; closed without a check if the run throws first.
struct FileCloser {
    void operator()(FILE* f) const { fclose(f); }
};
using OutputFile = std::unique_ptr<FILE, FileCloser>;

double
percentile(std::vector<double> xs, double q) {
    std::sort(xs.begin(), xs.end());
    const double pos = (xs.size() - 1) * q;
    const size_t lo = (size_t)std::floor(pos), hi = (size_t)std::ceil(pos);
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo);
}

std::string
json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += c;
        } else if (c == '\n') {
            o += "\\n";
        } else if (c == '\r') {
            o += "\\r";
        } else if (c == '\t') {
            o += "\\t";
        } else if ((unsigned char)c < 0x20) {
            char u[8];
            snprintf(u, sizeof(u), "\\u%04x", (unsigned)(unsigned char)c);
            o += u;
        } else {
            o += c;
        }
    }
    return o;
}

using Clock = std::chrono::steady_clock;

double
ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Result {
    size_t line = 0;
    PhononSynthesisStats st;
    std::vector<float> pcm;
    std::vector<float> latents;  // per frame: latent [ldim] then the EOS logit
    std::vector<double> gaps;    // ms between consecutive PCM callbacks
    size_t callbacks = 0;
    double min_slack_ms = 1e30;  // playback from the first PCM: audio ahead of the clock
    double ttfa_ms = 0.0;     // client side: call to first PCM (includes any wait for the runtime)
    double latency_ms = 0.0;  // client side: call to return
};

Result
run_one(PhononRuntime& rt, const std::string& text, const PhononSynthesisOptions& opts, bool keep) {
    Result r;
    const int ldim = rt.model().hparams().ldim;
    const double rate = rt.sample_rate();
    Clock::time_point first, last;
    double delivered = 0.0;  // ms of audio received
    const auto t0 = Clock::now();
    r.st = rt.synthesize(
        text, opts,
        [&](const float* x, size_t n) {
            const auto now = Clock::now();
            if (delivered == 0.0) {
                first = now;
                r.ttfa_ms = ms_between(t0, now);
            } else {
                r.gaps.push_back(ms_between(last, now));
                r.min_slack_ms = std::min(r.min_slack_ms, delivered - ms_between(first, now));
            }
            last = now;
            ++r.callbacks;
            delivered += 1e3 * n / rate;
            if (keep)
                r.pcm.insert(r.pcm.end(), x, x + n);
            return true;
        },
        [&](int, int, const float* lat, float eos) {
            if (!keep)
                return;
            r.latents.insert(r.latents.end(), lat, lat + ldim);
            r.latents.push_back(eos);
        });
    r.latency_ms = ms_between(t0, Clock::now());
    return r;
}

double
snr_db(const std::vector<float>& ref, const std::vector<float>& x) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size() && i < x.size(); ++i) {
        sig += (double)ref[i] * ref[i];
        err += ((double)ref[i] - x[i]) * ((double)ref[i] - x[i]);
    }
    if (err == 0.0)
        return 200.0;
    return sig == 0.0 ? -200.0 : 10.0 * std::log10(sig / err);
}

// riva_tts_perf_client emulation (nvidia-riva/cpp-clients,
// riva/clients/tts/riva_tts_perf_client.cc): requests are dealt round-robin to the workers up front
// (worker w runs requests w, w+N, ... in order), optional per-worker start offset and request
// throttle, and the client's report format: mean and P90/P95/P99 by its nearest-rank-down rule
// v[int(p * n)], latencies in seconds, and throughput = all audio / wall time of the whole run.
struct RivaCompat {
    bool on = false;
    int throttle_ms =
        0;  // --throttle_milliseconds: worker starts request b at (b + 1) * T after its start
    int offset_ms = 0;  // --offset_milliseconds: worker w starts w * offset after the run starts
};

double
riva_percentile(std::vector<double> v, double p) {
    if (v.empty())
        return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(p * v.size()))];
}

// N requests at a time over the input lines (request k synthesizes line k % lines).
int
run_concurrent(
    PhononRuntime& rt, const std::vector<std::string>& lines, const PhononSynthesisOptions& opts,
    int concurrency, int requests, int warmup, int passes, bool check_solo,
    const std::string& out_dir, OutputFile json, const std::string& json_path,
    const PhononRuntimeConfig& cfg, const std::string& voice, const RivaCompat& riva) {
    const int rate = rt.sample_rate();
    if (requests <= 0)
        requests = std::max<int>((int)lines.size(), concurrency);
    auto pass = [&](bool keep, std::vector<Result>& out) {
        out.assign(requests, Result{});
        std::atomic<int> next{0};
        std::atomic<bool> stop{false};  // set if a worker cannot be launched
        std::vector<std::thread> workers;
        std::exception_ptr err;
        std::mutex err_mu;
        const auto t0 = Clock::now();
        auto one = [&](int k) {
            try {
                out[k] = run_one(rt, lines[k % lines.size()], opts, keep);
                out[k].line = k % lines.size();
            }
            catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                err = std::current_exception();
            }
        };
        try {
            for (int w = 0; w < concurrency; ++w) {
                if (riva.on) {
                    // Static round-robin split, offset and throttle as riva_tts_perf_client does.
                    workers.emplace_back([&, w] {
                        std::this_thread::sleep_for(
                            std::chrono::milliseconds((int64_t)w * riva.offset_ms));
                        const auto start = Clock::now();
                        int b = 0;
                        for (int k = w; k < requests && !stop; k += concurrency, ++b) {
                            if (riva.throttle_ms > 0) {
                                std::this_thread::sleep_until(
                                    start +
                                    std::chrono::milliseconds((int64_t)(b + 1) * riva.throttle_ms));
                            }
                            one(k);
                        }
                    });
                } else {
                    workers.emplace_back([&] {
                        for (int k; !stop && (k = next++) < requests;) one(k);
                    });
                }
            }
        }
        catch (...) {
            // A later launch failed (e.g. thread limit): the started workers reference this
            // frame, so stop them and join before unwinding.
            stop = true;
            for (auto& t : workers) t.join();
            throw;
        }
        for (auto& t : workers) t.join();
        if (err)
            std::rethrow_exception(err);
        return ms_between(t0, Clock::now()) / 1e3;
    };
    std::vector<Result> res;
    for (int w = 0; w < warmup; ++w) pass(false, res);
    std::vector<double> pass_rtfx, ttfa, ttfa_adm, latency, queue, gaps, stream_rtfx, plan;
    double audio = 0.0, wall = 0.0, min_slack = 1e30;
    size_t callbacks = 0;
    std::vector<Result> first;
    for (int p = 0; p < passes; ++p) {
        const double secs = pass(p == 0, res);
        double pa = 0.0;
        for (const Result& r : res) {
            pa += r.st.audio_seconds;
            ttfa.push_back(r.ttfa_ms);
            // From slot admission: excludes the wait for a free stream when every slot is busy.
            ttfa_adm.push_back(std::max(0.0, r.ttfa_ms - r.st.queue_ms));
            latency.push_back(r.latency_ms);
            queue.push_back(r.st.queue_ms);
            plan.push_back(r.st.plan_ms);
            stream_rtfx.push_back(r.st.audio_seconds / (r.latency_ms / 1e3));
            gaps.insert(gaps.end(), r.gaps.begin(), r.gaps.end());
            min_slack = std::min(min_slack, r.min_slack_ms);
            callbacks += r.callbacks;
        }
        pass_rtfx.push_back(pa / secs);
        audio += pa;
        wall += secs;
        if (p == 0)
            first = std::move(res);
    }
    const std::vector<double> gaps_raw = gaps;
    if (gaps.empty())
        gaps.push_back(0.0);
    auto mean = [](const std::vector<double>& v) {
        double s = 0.0;
        for (double x : v) s += x;
        return v.empty() ? 0.0 : s / v.size();
    };
    fprintf(
        stderr,
        "concurrency %d, %d requests x %d passes: aggregate RTFx %.2f (passes:", concurrency,
        requests, passes, audio / wall);
    for (double r : pass_rtfx) fprintf(stderr, " %.2f", r);
    fprintf(
        stderr,
        "), per-stream RTFx %.2f, TTFA mean %.2f ms p95 %.2f ms (from admission: p50 %.2f p95 %.2f "
        "ms), queue mean %.2f ms, ICL p95 %.2f ms max "
        "%.2f ms, min slack %.1f ms\n",
        mean(stream_rtfx), mean(ttfa), percentile(ttfa, 0.95), percentile(ttfa_adm, 0.5),
        percentile(ttfa_adm, 0.95), mean(queue), percentile(gaps, 0.95), percentile(gaps, 1.0),
        min_slack);
    // Per-request TTFA and per-gap ICL pooled over all measured passes, as the Riva client pools
    // over all requests of all workers. A request with no second chunk adds no chunk latency.
    double riva_samples = audio * rate;
    if (riva.on) {
        std::vector<double> fa_s, ck_s;
        for (double t : ttfa) fa_s.push_back(t / 1e3);
        for (double g : gaps_raw) ck_s.push_back(g / 1e3);
        auto avg = [](const std::vector<double>& v) {
            double s = 0.0;
            for (double x : v) s += x;
            return v.empty() ? 0.0 : s / v.size();
        };
        printf("Latencies: \n");
        printf("First audio - average: %g\n", avg(fa_s));
        printf("First audio - P90: %g\n", riva_percentile(fa_s, 0.90));
        printf("First audio - P95: %g\n", riva_percentile(fa_s, 0.95));
        printf("First audio - P99: %g\n", riva_percentile(fa_s, 0.99));
        printf("Chunk - average: %g\n", avg(ck_s));
        printf("Chunk - P90: %g\n", riva_percentile(ck_s, 0.90));
        printf("Chunk - P95: %g\n", riva_percentile(ck_s, 0.95));
        printf("Chunk - P99: %g\n", riva_percentile(ck_s, 0.99));
        printf("Throughput (RTF): %g\n", audio / wall);
        printf("Total samples: %.0f\n", riva_samples);
        fflush(stdout);
    }
    if (!out_dir.empty()) {
        std::vector<bool> written(lines.size(), false);
        for (const Result& r : first) {
            if (written[r.line])
                continue;
            written[r.line] = true;
            char name[32];
            snprintf(name, sizeof(name), "/%04zu.wav", r.line + 1);
            write_wav(out_dir + name, r.pcm, rate);
        }
    }
    // Every request against its line synthesized alone (one request at a time). The latents must
    // be bit-identical. The PCM cannot be: the batched Mimi decode runs other GPU kernels for other
    // batch shapes (solo vs batched PCM is about 45 dB SNR at worst), so it must have the same
    // length and stay above kSoloPcmSnrFloorDb. `identical` counts requests passing both.
    constexpr double kSoloPcmSnrFloorDb = 40.0;
    int identical = -1, latents_identical = -1, compared = 0;
    double worst_snr = 1e9;
    if (check_solo) {
        identical = latents_identical = 0;
        std::vector<Result> solo;
        for (size_t li = 0; li < lines.size(); ++li)
            solo.push_back(run_one(rt, lines[li], opts, true));
        for (const Result& r : first) {
            const Result& s = solo[r.line];
            ++compared;
            const bool lat_same =
                r.latents.size() == s.latents.size() &&
                std::memcmp(r.latents.data(), s.latents.data(), s.latents.size() * sizeof(float)) ==
                    0;
            const double snr = r.pcm.size() == s.pcm.size() ? snr_db(s.pcm, r.pcm) : -1.0;
            worst_snr = std::min(worst_snr, snr);
            latents_identical += lat_same;
            identical += lat_same && snr >= kSoloPcmSnrFloorDb;
        }
        fprintf(
            stderr,
            "check-solo: %d/%d requests match solo (%d with latents bit-identical; worst PCM SNR "
            "%.1f dB, floor %.0f dB%s)\n",
            identical, compared, latents_identical, worst_snr, kSoloPcmSnrFloorDb,
            worst_snr < 0.0 ? ", -1 = PCM length differs" : "");
    }
    std::string riva_json;
    if (riva.on) {
        char buf[1024];
        snprintf(
            buf, sizeof(buf),
            "\"riva\":{\"work_split\":\"static_round_robin\",\"throttle_ms\":%d,\"offset_ms\":%d,"
            "\"first_audio_ms\":{\"mean\":%.4f,\"p90\":%.4f,\"p95\":%.4f,\"p99\":%.4f,\"n\":%zu},"
            "\"chunk_ms\":{\"mean\":%.4f,\"p90\":%.4f,\"p95\":%.4f,\"p99\":%.4f,\"n\":%zu},"
            "\"throughput_rtfx\":%.6f,\"total_samples\":%.0f,\"wall_s\":%.6f},",
            riva.throttle_ms, riva.offset_ms, mean(ttfa), riva_percentile(ttfa, 0.90),
            riva_percentile(ttfa, 0.95), riva_percentile(ttfa, 0.99), ttfa.size(), mean(gaps_raw),
            riva_percentile(gaps_raw, 0.90), riva_percentile(gaps_raw, 0.95),
            riva_percentile(gaps_raw, 0.99), gaps_raw.size(), audio / wall, riva_samples, wall);
        riva_json = buf;
    }
    if (json) {
        FILE* j = json.get();
        fprintf(
            j,
            "{\"concurrency\":%d,\"requests\":%d,\"passes\":%d,\"utterances\":%zu,\"total_audio_"
            "s\":%.6f,"
            "\"total_wall_s\":%.6f,\"aggregate_rtfx\":%.6f,\"pass_rtfx\":[",
            concurrency, requests, passes, lines.size(), audio, wall, audio / wall);
        for (size_t i = 0; i < pass_rtfx.size(); ++i)
            fprintf(j, "%s%.6f", i ? "," : "", pass_rtfx[i]);
        fprintf(
            j,
            "],\"per_stream_rtfx\":%.4f,\"ttfa_ms\":{\"mean\":%.4f,\"p50\":%.4f,\"p90\":%.4f,"
            "\"p95\":%.4f,\"p99\":%.4f,\"max\":%.4f},"
            "\"ttfa_admitted_ms\":{\"mean\":%.4f,\"p50\":%.4f,\"p90\":%.4f,\"p95\":%.4f,\"p99\":%."
            "4f,\"max\":%.4f},"
            "\"latency_ms\":{\"mean\":%.4f,\"p95\":%.4f},\"queue_ms_mean\":%.4f,"
            "\"queue_ms\":{\"p50\":%.4f,\"p90\":%.4f,\"p95\":%.4f,\"p99\":%.4f,\"max\":%.4f},"
            "\"icl_ms\":{\"mean\":%.4f,\"p50\":%.4f,\"p90\":%.4f,\"p95\":%.4f,\"p99\":%.4f,\"max\":"
            "%.4f,\"n\":%zu},\"chunk_audio_ms_mean\":%.3f,"
            "\"min_slack_ms\":%.3f,\"plan_ms\":{\"p50\":%.4f,\"p90\":%.4f,\"p99\":%.4f,\"max\":%."
            "4f},%s"
            "\"max_streams\":%d,\"check_solo\":{\"identical\":%d,\"compared\":%d,\"worst_snr_db\":%"
            ".2f,\"latents_identical\":%d,\"pcm_snr_floor_db\":%.1f},"
            "\"setup\":{\"model\":\"%s\",\"device\":\"%s\",\"voice\":\"%s\",\"seed\":%llu,\"warmup_"
            "passes\":%d}}\n",
            mean(stream_rtfx), mean(ttfa), percentile(ttfa, 0.5), percentile(ttfa, 0.9),
            percentile(ttfa, 0.95), percentile(ttfa, 0.99), percentile(ttfa, 1.0), mean(ttfa_adm),
            percentile(ttfa_adm, 0.5), percentile(ttfa_adm, 0.9), percentile(ttfa_adm, 0.95),
            percentile(ttfa_adm, 0.99), percentile(ttfa_adm, 1.0), mean(latency),
            percentile(latency, 0.95), mean(queue), percentile(queue, 0.5), percentile(queue, 0.9),
            percentile(queue, 0.95), percentile(queue, 0.99), percentile(queue, 1.0), mean(gaps),
            percentile(gaps, 0.5), percentile(gaps, 0.9), percentile(gaps, 0.95),
            percentile(gaps, 0.99), percentile(gaps, 1.0), gaps.size(),
            callbacks ? 1e3 * audio / callbacks : 0.0, min_slack, percentile(plan, 0.5),
            percentile(plan, 0.9), percentile(plan, 0.99), percentile(plan, 1.0), riva_json.c_str(),
            rt.max_streams(), identical, compared, worst_snr, latents_identical, kSoloPcmSnrFloorDb,
            json_escape(cfg.model_path).c_str(), cfg.use_gpu ? "gpu" : "cpu",
            json_escape(voice).c_str(), (unsigned long long)opts.seed, warmup);
        close_output(json.release(), json_path);
    }
    return check_solo && identical != compared ? 1 : 0;
}

}  // namespace

int
main(int argc, char** argv) {
    PhononRuntimeConfig cfg;
    PhononSynthesisOptions opts;
    std::string text, input, out, out_dir, dump_frames, replay_path, json_path;
    int warmup = 0, passes = 1, concurrency = 0, requests = 0;
    bool check_solo = false;
    RivaCompat riva;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        // Parses the whole value, so "--passes 2x" or "--passes abc" is an error, not 2 or a crash.
        auto parse = [&](const std::string& v, auto conv) {
            size_t end = 0;
            decltype(conv(v, &end)) x{};
            try {
                x = conv(v, &end);
            }
            catch (const std::exception&) {
                end = std::string::npos;
            }
            if (v.empty() || end != v.size()) {
                fprintf(stderr, "phonon-tts: invalid value for %s: '%s'\n", a.c_str(), v.c_str());
                std::exit(2);
            }
            return x;
        };
        auto num = [&](const std::string& v) {
            return parse(v, [](const std::string& t, size_t* e) { return std::stoi(t, e); });
        };
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage();
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model")
            cfg.model_path = next();
        else if (a == "--text")
            text = next();
        else if (a == "--input")
            input = next();
        else if (a == "-o" || a == "--output")
            out = next();
        else if (a == "--out-dir")
            out_dir = next();
        else if (a == "--voice")
            opts.voice = next();
        else if (a == "--lang")
            opts.language = next();
        else if (a == "--seed")
            opts.seed =
                parse(next(), [](const std::string& t, size_t* e) { return std::stoull(t, e); });
        else if (a == "--temperature")
            opts.temperature =
                parse(next(), [](const std::string& t, size_t* e) { return std::stof(t, e); });
        else if (a == "--cpu")
            cfg.use_gpu = false;
        else if (a == "--gpu")
            cfg.gpu_device = num(next());
        else if (a == "--flow-threads")
            cfg.flow_threads = num(next());
        else if (a == "--codec-threads")
            cfg.codec_threads = num(next());
        else if (a == "--codec-min-batch")
            cfg.codec_min_batch = num(next());
        else if (a == "--warmup")
            warmup = num(next());
        else if (a == "--passes")
            passes = num(next());
        else if (a == "--dump-frames")
            dump_frames = next();
        else if (a == "--replay-noise")
            replay_path = next();
        else if (a == "--json")
            json_path = next();
        else if (a == "--verbose")
            cfg.verbose = true;
        else if (a == "--concurrency")
            concurrency = num(next());
        else if (a == "--requests")
            requests = num(next());
        else if (a == "--max-streams")
            cfg.max_streams = num(next());
        else if (a == "--max-queue")
            cfg.max_queue = num(next());
        else if (a == "--check-solo")
            check_solo = true;
        else if (a == "--riva-compat")
            riva.on = true;
        else if (a == "--throttle-ms")
            riva.throttle_ms = num(next());
        else if (a == "--offset-ms")
            riva.offset_ms = num(next());
        else {
            usage();
            return 2;
        }
    }
    if (!riva.on && (riva.throttle_ms || riva.offset_ms)) {
        fprintf(stderr, "--throttle-ms and --offset-ms need --riva-compat\n");
        return 2;
    }
    if (cfg.model_path.empty() || (text.empty() == input.empty())) {
        usage();
        return 2;
    }
    if (passes < 1 || warmup < 0 || concurrency < 0 || requests < 0) {
        fprintf(
            stderr,
            "phonon-tts: --passes must be >= 1 and --warmup, --concurrency, --requests >= 0\n");
        return 2;
    }
    std::vector<std::string> lines;
    if (!text.empty()) {
        lines.push_back(text);
    } else {
        std::ifstream f(input);
        if (!f) {
            fprintf(stderr, "phonon-tts: cannot open %s: %s\n", input.c_str(), strerror(errno));
            return 1;
        }
        for (std::string l; std::getline(f, l);) {
            if (!l.empty() && l.back() == '\r')  // CRLF input
                l.pop_back();
            if (l.find_first_not_of(" \t\r") != std::string::npos)
                lines.push_back(l);
        }
        if (f.bad()) {
            fprintf(stderr, "phonon-tts: cannot read %s\n", input.c_str());
            return 1;
        }
        if (lines.empty()) {
            fprintf(stderr, "phonon-tts: %s has no non-blank lines\n", input.c_str());
            return 1;
        }
    }
    std::vector<float> replay;
    try {
        if (!replay_path.empty()) {
            std::ifstream f(replay_path, std::ios::binary | std::ios::ate);
            if (!f)
                throw std::runtime_error(
                    "cannot open " + replay_path + ": " + std::string(strerror(errno)));
            const std::streamoff bytes = f.tellg();
            if (bytes <= 0 || bytes % (std::streamoff)sizeof(float) != 0)
                throw std::runtime_error(
                    replay_path + ": not a non-empty array of float32 (" +
                    std::to_string((long long)bytes) + " bytes)");
            replay.resize((size_t)bytes / sizeof(float));
            f.seekg(0);
            if (!f.read((char*)replay.data(), (std::streamsize)bytes))
                throw std::runtime_error("cannot read " + replay_path);
            opts.replay_noise = &replay;
        }
        // Output paths are checked before the model loads and anything runs: a bad one must not
        // cost a whole benchmark.
        if (!out_dir.empty() && !std::filesystem::is_directory(out_dir))
            throw std::runtime_error("--out-dir " + out_dir + ": not an existing directory");
        OutputFile json(json_path.empty() ? nullptr : open_output(json_path, "w"));
        PhononRuntime rt(cfg);
        const int rate = rt.sample_rate();
        if (concurrency > 0 || check_solo) {
            return run_concurrent(
                rt, lines, opts, std::max(1, concurrency), requests, warmup, passes, check_solo,
                out_dir, std::move(json), json_path, cfg, opts.voice, riva);
        }
        FILE* dump = dump_frames.empty() ? nullptr : open_output(dump_frames, "wb");
        for (int w = 0; w < warmup; ++w) {
            auto st = rt.synthesize(lines[0], opts, [](const float*, size_t) { return true; });
            fprintf(
                stderr, "warmup %d: TTFA %.2f ms, %.3f s\n", w + 1, st.ttfa_ms, st.total_ms / 1e3);
        }
        std::vector<double> ttfas, rtfxs, pass_rtfx;
        // Inter-chunk latency: wall time between consecutive PCM callbacks within an utterance.
        std::vector<double> icls;
        size_t pcm_calls = 0, pcm_samples = 0;
        double total_audio = 0, total_gen = 0;
        std::string rows;
        for (int p = 0; p < passes; ++p) {
            double pa = 0, pg = 0;
            for (size_t li = 0; li < lines.size(); ++li) {
                std::vector<float> pcm;
                const bool record = p == 0;
                std::chrono::steady_clock::time_point last;
                bool have_last = false;
                double max_icl = 0.0;
                auto st = rt.synthesize(
                    lines[li], opts,
                    [&](const float* x, size_t n) {
                        const auto now = std::chrono::steady_clock::now();
                        if (have_last) {
                            const double gap =
                                std::chrono::duration<double, std::milli>(now - last).count();
                            icls.push_back(gap);
                            max_icl = std::max(max_icl, gap);
                        }
                        last = now;
                        have_last = true;
                        ++pcm_calls;
                        pcm_samples += n;
                        if (record)
                            pcm.insert(pcm.end(), x, x + n);
                        return true;
                    },
                    [&](int chunk, int frame, const float* lat, float eos) {
                        if (!dump || !record)
                            return;
                        const float hdr[3] = {(float)li, (float)chunk, (float)frame};
                        fwrite(hdr, sizeof(float), 3, dump);
                        fwrite(&eos, sizeof(float), 1, dump);
                        fwrite(lat, sizeof(float), 32, dump);
                    });
                const double gen = st.total_ms / 1e3;
                pa += st.audio_seconds;
                pg += gen;
                ttfas.push_back(st.ttfa_ms);
                rtfxs.push_back(st.audio_seconds / gen);
                fprintf(
                    stderr,
                    "pass %d %03zu/%zu: audio %.2fs, generation %.3fs, RTFx %.2f, TTFA %.2fms, "
                    "frames %d, chunks %d, flow %.1fms, codec %.1fms\n",
                    p, li + 1, lines.size(), st.audio_seconds, gen, st.audio_seconds / gen,
                    st.ttfa_ms, st.frames, st.chunks, st.flow_ms, st.codec_ms);
                if (record) {
                    if (!out.empty() && lines.size() == 1)
                        write_wav(out, pcm, rate);
                    if (!out_dir.empty()) {
                        char name[32];
                        snprintf(name, sizeof(name), "/%04zu.wav", li + 1);
                        write_wav(out_dir + name, pcm, rate);
                    }
                }
                char row[512];
                snprintf(
                    row, sizeof(row),
                    "%s{\"pass\":%d,\"line\":%zu,\"audio_s\":%.6f,\"generation_s\":%.6f,"
                    "\"ttfa_ms\":%.4f,\"max_icl_ms\":%.4f,\"frames\":%d,\"chunks\":%d,"
                    "\"text\":\"",
                    rows.empty() ? "" : ",", p, li + 1, st.audio_seconds, gen, st.ttfa_ms, max_icl,
                    st.frames, st.chunks);
                rows += row + json_escape(lines[li]) + "\"}";
            }
            pass_rtfx.push_back(pa / pg);
            total_audio += pa;
            total_gen += pg;
        }
        if (dump)
            close_output(dump, dump_frames);
        double tmean = 0;
        for (double t : ttfas) tmean += t;
        tmean /= ttfas.size();
        fprintf(stderr, "aggregate RTFx %.2f (passes:", total_audio / total_gen);
        for (double r : pass_rtfx) fprintf(stderr, " %.2f", r);
        fprintf(stderr, "), TTFA mean %.2f ms p95 %.2f ms\n", tmean, percentile(ttfas, 0.95));
        double imean = 0;
        for (double t : icls) imean += t;
        if (!icls.empty())
            imean /= icls.size();
        if (icls.empty())
            icls.push_back(0.0);
        const double chunk_ms = pcm_calls ? 1e3 * pcm_samples / pcm_calls / rate : 0.0;
        fprintf(
            stderr, "ICL mean %.2f ms p95 %.2f ms max %.2f ms, %.1f ms of audio per chunk\n", imean,
            percentile(icls, 0.95), percentile(icls, 1.0), chunk_ms);
        if (json) {
            FILE* j = json.get();
            fprintf(
                j,
                "{\"utterances\":%zu,\"passes\":%d,\"total_audio_s\":%.6f,\"total_generation_s\":%."
                "6f,"
                "\"aggregate_rtfx\":%.6f,\"pass_rtfx\":[",
                lines.size(), passes, total_audio, total_gen, total_audio / total_gen);
            for (size_t i = 0; i < pass_rtfx.size(); ++i)
                fprintf(j, "%s%.6f", i ? "," : "", pass_rtfx[i]);
            fprintf(
                j,
                "],\"ttfa_ms\":{\"mean\":%.4f,\"p50\":%.4f,\"p95\":%.4f,\"min\":%.4f,\"max\":%.4f},"
                "\"icl_ms\":{\"mean\":%.4f,\"p50\":%.4f,\"p95\":%.4f,\"max\":%.4f},"
                "\"chunk_audio_ms_mean\":%.3f,"
                "\"setup\":{\"model\":\"%s\",\"device\":\"%s\",\"voice\":\"%s\",\"seed\":%llu,"
                "\"flow_threads\":%d,\"codec_threads\":%d,\"warmup_runs\":%d},\"rows\":[%s]}\n",
                tmean, percentile(ttfas, 0.5), percentile(ttfas, 0.95), percentile(ttfas, 0.0),
                percentile(ttfas, 1.0), imean, percentile(icls, 0.5), percentile(icls, 0.95),
                percentile(icls, 1.0), chunk_ms, json_escape(cfg.model_path).c_str(),
                cfg.use_gpu ? "gpu" : "cpu", json_escape(opts.voice).c_str(),
                (unsigned long long)opts.seed, cfg.flow_threads, cfg.codec_threads, warmup,
                rows.c_str());
            close_output(json.release(), json_path);
        }
    }
    catch (const std::exception& e) {
        fprintf(stderr, "phonon-tts: error: %s\n", e.what());
        return 1;
    }
    return 0;
}
