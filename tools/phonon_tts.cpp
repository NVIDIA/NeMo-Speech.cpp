// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Phonon TTS developer tool: synthesize one text or a line-per-utterance file, write WAVs, and
// report streaming timings (RTFx = audio seconds / generation wall seconds, TTFA = request start
// to first PCM). Also dumps per-frame latents/EOS logits and replays recorded noise for parity
// checks against the reference runtime.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "phonon/runtime.h"

using namespace nemo_speech::tts::phonon;

namespace {

void
usage() {
    fprintf(stderr,
            "usage: phonon-tts --model M.gguf (--text TEXT | --input LINES.txt) [-o out.wav | --out-dir DIR]\n"
            "  [--voice NAME] [--lang en] [--seed N] [--temperature T] [--cpu] [--gpu N]\n"
            "  [--flow-threads N] [--codec-threads N] [--codec-min-batch N] [--warmup N] [--passes N]\n"
            "  [--dump-frames FILE] [--replay-noise FILE] [--json FILE] [--verbose]\n");
}

void
write_wav(const std::string& path, const std::vector<float>& pcm, int rate) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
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
}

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
        } else {
            o += c;
        }
    }
    return o;
}

}  // namespace

int
main(int argc, char** argv) {
    PhononRuntimeConfig cfg;
    PhononSynthesisOptions opts;
    std::string text, input, out, out_dir, dump_frames, replay_path, json_path;
    int warmup = 0, passes = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage();
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") cfg.model_path = next();
        else if (a == "--text") text = next();
        else if (a == "--input") input = next();
        else if (a == "-o" || a == "--output") out = next();
        else if (a == "--out-dir") out_dir = next();
        else if (a == "--voice") opts.voice = next();
        else if (a == "--lang") opts.language = next();
        else if (a == "--seed") opts.seed = std::stoull(next());
        else if (a == "--temperature") opts.temperature = std::stof(next());
        else if (a == "--cpu") cfg.use_gpu = false;
        else if (a == "--gpu") cfg.gpu_device = std::stoi(next());
        else if (a == "--flow-threads") cfg.flow_threads = std::stoi(next());
        else if (a == "--codec-threads") cfg.codec_threads = std::stoi(next());
        else if (a == "--codec-min-batch") cfg.codec_min_batch = std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--passes") passes = std::stoi(next());
        else if (a == "--dump-frames") dump_frames = next();
        else if (a == "--replay-noise") replay_path = next();
        else if (a == "--json") json_path = next();
        else if (a == "--verbose") cfg.verbose = true;
        else {
            usage();
            return 2;
        }
    }
    if (cfg.model_path.empty() || (text.empty() == input.empty())) {
        usage();
        return 2;
    }
    std::vector<std::string> lines;
    if (!text.empty()) {
        lines.push_back(text);
    } else {
        std::ifstream f(input);
        for (std::string l; std::getline(f, l);) {
            if (l.find_first_not_of(" \t\r") != std::string::npos) lines.push_back(l);
        }
    }
    std::vector<float> replay;
    if (!replay_path.empty()) {
        std::ifstream f(replay_path, std::ios::binary | std::ios::ate);
        replay.resize((size_t)f.tellg() / sizeof(float));
        f.seekg(0);
        f.read((char*)replay.data(), (std::streamsize)(replay.size() * sizeof(float)));
        opts.replay_noise = &replay;
    }
    try {
        PhononRuntime rt(cfg);
        const int rate = rt.sample_rate();
        FILE* dump = dump_frames.empty() ? nullptr : fopen(dump_frames.c_str(), "wb");
        for (int w = 0; w < warmup; ++w) {
            auto st = rt.synthesize(lines[0], opts, [](const float*, size_t) { return true; });
            fprintf(stderr, "warmup %d: TTFA %.2f ms, %.3f s\n", w + 1, st.ttfa_ms, st.total_ms / 1e3);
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
                        if (record) pcm.insert(pcm.end(), x, x + n);
                        return true;
                    },
                    [&](int chunk, int frame, const float* lat, float eos) {
                        if (!dump || !record) return;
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
                fprintf(stderr,
                        "pass %d %03zu/%zu: audio %.2fs, generation %.3fs, RTFx %.2f, TTFA %.2fms, "
                        "frames %d, chunks %d, flow %.1fms, codec %.1fms\n",
                        p, li + 1, lines.size(), st.audio_seconds, gen, st.audio_seconds / gen,
                        st.ttfa_ms, st.frames, st.chunks, st.flow_ms, st.codec_ms);
                if (record) {
                    if (!out.empty() && lines.size() == 1) write_wav(out, pcm, rate);
                    if (!out_dir.empty()) {
                        char name[32];
                        snprintf(name, sizeof(name), "/%04zu.wav", li + 1);
                        write_wav(out_dir + name, pcm, rate);
                    }
                }
                char row[512];
                snprintf(row, sizeof(row),
                         "%s{\"pass\":%d,\"line\":%zu,\"audio_s\":%.6f,\"generation_s\":%.6f,"
                         "\"ttfa_ms\":%.4f,\"max_icl_ms\":%.4f,\"frames\":%d,\"chunks\":%d,"
                         "\"text\":\"",
                         rows.empty() ? "" : ",", p, li + 1, st.audio_seconds, gen, st.ttfa_ms,
                         max_icl, st.frames, st.chunks);
                rows += row + json_escape(lines[li]) + "\"}";
            }
            pass_rtfx.push_back(pa / pg);
            total_audio += pa;
            total_gen += pg;
        }
        if (dump) fclose(dump);
        double tmean = 0;
        for (double t : ttfas) tmean += t;
        tmean /= ttfas.size();
        fprintf(stderr, "aggregate RTFx %.2f (passes:", total_audio / total_gen);
        for (double r : pass_rtfx) fprintf(stderr, " %.2f", r);
        fprintf(stderr, "), TTFA mean %.2f ms p95 %.2f ms\n", tmean, percentile(ttfas, 0.95));
        double imean = 0;
        for (double t : icls) imean += t;
        if (!icls.empty()) imean /= icls.size();
        if (icls.empty()) icls.push_back(0.0);
        const double chunk_ms = pcm_calls ? 1e3 * pcm_samples / pcm_calls / rate : 0.0;
        fprintf(stderr, "ICL mean %.2f ms p95 %.2f ms max %.2f ms, %.1f ms of audio per chunk\n",
                imean, percentile(icls, 0.95), percentile(icls, 1.0), chunk_ms);
        if (!json_path.empty()) {
            FILE* j = fopen(json_path.c_str(), "w");
            fprintf(j,
                    "{\"utterances\":%zu,\"passes\":%d,\"total_audio_s\":%.6f,\"total_generation_s\":%.6f,"
                    "\"aggregate_rtfx\":%.6f,\"pass_rtfx\":[",
                    lines.size(), passes, total_audio, total_gen, total_audio / total_gen);
            for (size_t i = 0; i < pass_rtfx.size(); ++i) fprintf(j, "%s%.6f", i ? "," : "", pass_rtfx[i]);
            fprintf(j,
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
            fclose(j);
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "phonon-tts: error: %s\n", e.what());
        return 1;
    }
    return 0;
}
