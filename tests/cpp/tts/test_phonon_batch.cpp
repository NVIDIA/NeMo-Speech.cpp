// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Phonon in-flight batching building blocks on the GPU:
//   * FlowBatch: streams stepped together (joining at different steps, in shuffled order and slots,
//     with up to three steps in flight) produce latents and EOS logits bit-identical to stepping
//     each stream alone through the single-stream FlowLm;
//   * MimiDecoder with slots: several streams decoded per call give the same sample counts as the
//     single-stream decoder and are as accurate against an fp32 CPU decode of the same latents
//     (pooled SNR within 3 dB, every stream above 40 dB). The audio is not bit-identical: ggml
//     picks other GPU kernels (tensor-core precision) for other matrix shapes, and either GPU
//     decode is only ~40-56 dB from fp32, varying by stream;
//   * the scheduler (PhononRuntime with max_streams > 1): more concurrent requests than streams,
//     multi-chunk text, mixed voices and seeds give latents bit-identical to the serial runtime
//     (max_streams = 1) and the same sample counts; a cancelled request stops early without
//     disturbing the others; a sequence that does not fit the KV capacity fails alone; a full wait
//     queue rejects requests; a request counts against the queue only until the scheduler
//     completed it, not while a slow consumer still drains its audio;
//   * the batching engine's health: a request-local error leaves it healthy, a device failure of
//     the flow step makes it unhealthy and later requests fail fast.
//
// Needs a Phonon GGUF (NEMO_SPEECH_TEST_PHONON_GGUF or the first argument) and a CUDA GPU with the
// fused flow step. Exits 77 (skipped) otherwise.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "tts/phonon/batch_engine.h"
#include "tts/phonon/model.h"
#include "tts/phonon/rng.h"
#include "tts/phonon/runtime.h"
#include "tts/phonon/text.h"

namespace {

namespace phonon = nemo_speech::tts::phonon;

int failures = 0;

void
expect(bool ok, const std::string& what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok)
        ++failures;
}

struct Stream {
    std::string text;
    int voice = 0;
    uint64_t seed = 0;
    int slot = 0;
    int join = 0;   // batched run: step at which the stream joins
    int steps = 0;  // frames to generate
    std::vector<int32_t> tokens;
    int rows = 0;  // voice rows + tokens
    std::vector<float> solo_lat, solo_eos, batch_lat, batch_eos;
};

void
prime(const phonon::Model& m, phonon::FlowLm& staging, const Stream& s) {
    const std::vector<float> emb = m.voice_embedding(s.voice);
    staging.prefill_embeddings(emb.data(), m.voice_frames(s.voice), 0);
    staging.prefill_tokens(s.tokens, m.voice_frames(s.voice));
    staging.set_voice(s.voice);
}

struct Out {
    std::vector<float> latents;  // per frame: latent then EOS logit
    size_t samples = 0;
    phonon::PhononSynthesisStats st;
    std::string error;
};

Out
synth(
    phonon::PhononRuntime& rt, const std::string& text, const std::string& voice, uint64_t seed,
    size_t cancel_after = 0) {
    Out o;
    phonon::PhononSynthesisOptions opts;
    opts.voice = voice;
    opts.seed = seed;
    const int ldim = rt.model().hparams().ldim;
    try {
        o.st = rt.synthesize(
            text, opts,
            [&](const float*, size_t n) {
                o.samples += n;
                return cancel_after == 0 || o.samples < cancel_after;
            },
            [&](int, int, const float* lat, float eos) {
                o.latents.insert(o.latents.end(), lat, lat + ldim);
                o.latents.push_back(eos);
            });
    }
    catch (const std::exception& e) {
        o.error = e.what();
    }
    return o;
}

// Sets (value non-null) or removes an environment variable.
void
set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}

double
snr_db(const std::vector<float>& ref, const std::vector<float>& x) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        sig += (double)ref[i] * ref[i];
        err += ((double)ref[i] - x[i]) * ((double)ref[i] - x[i]);
    }
    return err == 0.0 ? 200.0 : 10.0 * std::log10(sig / err);
}

}  // namespace

int
main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* env = std::getenv("NEMO_SPEECH_TEST_PHONON_GGUF");
    const std::string path = argc > 1 ? argv[1] : (env ? env : "");
    if (path.empty()) {
        std::printf("skipped: set NEMO_SPEECH_TEST_PHONON_GGUF\n");
        return 77;
    }
    phonon::ModelOptions mo;
    mo.use_gpu = true;
    auto model = phonon::Model::load(path, mo);
    if (!model->is_gpu()) {
        std::printf("skipped: no GPU backend\n");
        return 77;
    }
    const phonon::Hparams& h = model->hparams();
    const int ldim = h.ldim;
    constexpr int kCap = 1280, kSlots = 16;
    phonon::FlowLm staging(*model, kCap);
    auto batch = phonon::FlowBatch::create(*model, kCap, kSlots);
    if (!batch || staging.pipeline_depth() < 2) {
        std::printf("skipped: fused CUDA flow step unavailable\n");
        return 77;
    }

    // 16 streams: mixed texts, voices, seeds and lengths; staggered joins; scattered slots.
    const std::vector<std::string> texts = {
        "Hello there.",
        "The quick brown fox jumps over the lazy dog.",
        "In-flight batching lets many requests share every step of the model.",
        "Is it raining?",
        "She sells sea shells by the sea shore, and the shells she sells are surely seashells.",
        "Twelve.",
        "We take care of the future best by taking care of the present now.",
        "A long time ago, in a galaxy far, far away, there was a very small robot.",
    };
    const int n_voices = std::min<int>(3, (int)model->voice_names().size());
    std::mt19937 gen(1234);
    std::vector<int> slots(kSlots);
    for (int i = 0; i < kSlots; ++i) slots[i] = i;
    std::shuffle(slots.begin(), slots.end(), gen);
    std::vector<Stream> streams(kSlots);
    for (int i = 0; i < kSlots; ++i) {
        Stream& s = streams[i];
        s.text = texts[i % texts.size()];
        s.voice = i % n_voices;
        s.seed = 1000 + 7919ull * i;
        s.slot = slots[i];
        s.join = (i * 5) % 23;
        s.steps = 20 + (i * 13) % 37;
        s.tokens = model->tokenizer().encode(s.text);
        s.rows = model->voice_frames(s.voice) + (int)s.tokens.size();
    }

    // Solo: one stream at a time through FlowLm (pipelined like the runtime).
    for (Stream& s : streams) {
        prime(*model, staging, s);
        staging.reset_latent();
        phonon::NormalRng rng(0.3f, s.seed);
        std::vector<float> noise(ldim), lat(ldim);
        s.solo_lat.resize((size_t)s.steps * ldim);
        s.solo_eos.resize(s.steps);
        int sub = 0, col = 0;
        while (col < s.steps) {
            while (sub < s.steps && sub - col < staging.pipeline_depth()) {
                rng.fill(noise.data(), ldim);
                staging.submit(s.rows + sub, staging.bucket(s.rows + s.steps), noise.data());
                ++sub;
            }
            s.solo_eos[col] = staging.collect(s.solo_lat.data() + (size_t)col * ldim);
            ++col;
        }
    }

    // Batched: streams join at their step, each step serves every active stream (shuffled
    // order), up to pipeline_depth() steps in flight.
    struct Live {
        int stream;
        int submitted = 0;
        int collected = 0;
        phonon::NormalRng rng;
    };
    std::vector<std::unique_ptr<Live>> live;
    std::deque<std::vector<int>> in_flight;  // per queued step: stream ids in batch order
    int t = 0;
    int finished = 0;
    std::vector<int> b_slot, b_pos, order;
    std::vector<float> b_noise, out_lat, out_eos;
    while (finished < kSlots) {
        // Admit streams whose join step has come.
        for (int i = 0; i < kSlots; ++i) {
            Stream& s = streams[i];
            if (s.join != t)
                continue;
            prime(*model, staging, s);
            batch->start(s.slot, staging, s.rows, s.voice);
            batch->wait_staging();
            live.push_back(std::make_unique<Live>(Live{i, 0, 0, phonon::NormalRng(0.3f, s.seed)}));
            s.batch_lat.resize((size_t)s.steps * ldim);
            s.batch_eos.resize(s.steps);
        }
        order.clear();
        for (size_t k = 0; k < live.size(); ++k) {
            if (live[k]->submitted < streams[live[k]->stream].steps)
                order.push_back((int)k);
        }
        std::shuffle(order.begin(), order.end(), gen);
        if (!order.empty() && batch->pending() < batch->pipeline_depth()) {
            b_slot.clear();
            b_pos.clear();
            b_noise.clear();
            std::vector<int> ids;
            for (int k : order) {
                Live& l = *live[k];
                const Stream& s = streams[l.stream];
                std::vector<float> noise(ldim);
                l.rng.fill(noise.data(), ldim);
                b_slot.push_back(s.slot);
                b_pos.push_back(s.rows + l.submitted);
                b_noise.insert(b_noise.end(), noise.begin(), noise.end());
                ids.push_back(k);
                ++l.submitted;
            }
            batch->submit((int)ids.size(), b_slot.data(), b_pos.data(), b_noise.data());
            in_flight.push_back(ids);
        }
        if (!in_flight.empty() && (batch->pending() >= batch->pipeline_depth() || order.empty())) {
            const std::vector<int> ids = in_flight.front();
            in_flight.pop_front();
            out_lat.resize(ids.size() * ldim);
            out_eos.resize(ids.size());
            const int n = batch->collect(out_lat.data(), out_eos.data());
            for (int b = 0; b < n; ++b) {
                Live& l = *live[ids[b]];
                Stream& s = streams[l.stream];
                std::memcpy(
                    s.batch_lat.data() + (size_t)l.collected * ldim,
                    out_lat.data() + (size_t)b * ldim, ldim * sizeof(float));
                s.batch_eos[l.collected] = out_eos[b];
                if (++l.collected == s.steps)
                    ++finished;
            }
        }
        ++t;
        if (t > 100000)
            break;
    }
    int exact = 0;
    for (int i = 0; i < kSlots; ++i) {
        const Stream& s = streams[i];
        const bool same =
            s.batch_lat.size() == s.solo_lat.size() &&
            std::memcmp(s.batch_lat.data(), s.solo_lat.data(), s.solo_lat.size() * sizeof(float)) ==
                0 &&
            std::memcmp(s.batch_eos.data(), s.solo_eos.data(), s.solo_eos.size() * sizeof(float)) ==
                0;
        if (!same) {
            int first = -1;
            for (int f = 0; f < s.steps && first < 0; ++f) {
                if (std::memcmp(
                        s.batch_lat.data() + (size_t)f * ldim, s.solo_lat.data() + (size_t)f * ldim,
                        ldim * sizeof(float)) != 0 ||
                    s.batch_eos[f] != s.solo_eos[f]) {
                    first = f;
                }
            }
            std::printf(
                "  stream %d (slot %d, join %d): first differing frame %d of %d\n", i, s.slot,
                s.join, first, s.steps);
        }
        exact += same;
    }
    expect(
        exact == kSlots, "batched flow steps are bit-identical to solo steps (" +
                             std::to_string(exact) + "/" + std::to_string(kSlots) + " streams)");

    // Mimi: each stream decoded alone (first frame alone, then up to 4 frames per call) vs the
    // streams decoded together in rounds, grouped by frames per call.
    const int fs = h.frame_samples();
    constexpr int kMimiStreams = 6;
    phonon::MimiDecoder solo(*model);
    phonon::MimiDecoder multi(*model, 8);
    std::vector<std::vector<float>> ref(kMimiStreams), got(kMimiStreams);
    std::vector<std::vector<int>> plan(kMimiStreams);
    for (int i = 0; i < kMimiStreams; ++i) {
        const Stream& s = streams[i];
        plan[i].push_back(1);
        int left = s.steps - 1;
        for (int k = 0; left > 0; ++k) {
            const int f = std::min(left, 1 << (k % 3));  // 1, 2, 4, 1, 2, 4, ...
            plan[i].push_back(f);
            left -= f;
        }
        solo.reset();
        int at = 0;
        for (int f : plan[i]) {
            std::vector<float> pcm((size_t)f * fs);
            solo.decode(s.solo_lat.data() + (size_t)at * ldim, f, pcm.data());
            ref[i].insert(ref[i].end(), pcm.begin(), pcm.end());
            at += f;
        }
    }
    multi.reset();
    std::vector<size_t> next(kMimiStreams, 0), at(kMimiStreams, 0);
    const int mimi_slots[kMimiStreams] = {5, 0, 7, 2, 3, 6};
    for (int round = 0;; ++round) {
        std::map<int, std::vector<int>> by_frames;
        for (int i = 0; i < kMimiStreams; ++i) {
            if (round >= i && next[i] < plan[i].size())
                by_frames[plan[i][next[i]]].push_back(i);
        }
        if (by_frames.empty()) {
            bool done = true;
            for (int i = 0; i < kMimiStreams; ++i) done = done && next[i] == plan[i].size();
            if (done)
                break;
            continue;
        }
        for (const auto& [f, ids] : by_frames) {
            std::vector<int> sl;
            std::vector<float> lat;
            for (int i : ids) {
                sl.push_back(mimi_slots[i]);
                const float* src = streams[i].solo_lat.data() + at[i] * ldim;
                lat.insert(lat.end(), src, src + (size_t)f * ldim);
            }
            std::vector<float> pcm(ids.size() * (size_t)f * fs);
            multi.decode((int)ids.size(), sl.data(), lat.data(), f, pcm.data());
            for (size_t b = 0; b < ids.size(); ++b) {
                const int i = ids[b];
                got[i].insert(
                    got[i].end(), pcm.begin() + b * (size_t)f * fs,
                    pcm.begin() + (b + 1) * (size_t)f * fs);
                at[i] += f;
                ++next[i];
            }
        }
    }
    // fp32 CPU decode of the same latents: the accuracy reference for both GPU decodes.
    phonon::ModelOptions co;
    co.use_gpu = false;
    auto cpu_model = phonon::Model::load(path, co);
    phonon::MimiDecoder cpu(*cpu_model);
    bool lengths = true;
    double floor_db = 1e9;
    std::vector<float> all_cpu, all_single, all_multi;
    for (int i = 0; i < kMimiStreams; ++i) {
        std::vector<float> want;
        cpu.reset();
        int a = 0;
        for (int f : plan[i]) {
            std::vector<float> pcm((size_t)f * fs);
            cpu.decode(streams[i].solo_lat.data() + (size_t)a * ldim, f, pcm.data());
            want.insert(want.end(), pcm.begin(), pcm.end());
            a += f;
        }
        lengths = lengths && got[i].size() == ref[i].size();
        if (got[i].size() != ref[i].size())
            continue;
        const double single = snr_db(want, ref[i]), many = snr_db(want, got[i]);
        std::printf(
            "  mimi stream %d: SNR vs fp32 CPU %.1f dB single-stream, %.1f dB multi-stream; %.1f "
            "dB "
            "between them\n",
            i, single, many, snr_db(ref[i], got[i]));
        floor_db = std::min(floor_db, many);
        all_cpu.insert(all_cpu.end(), want.begin(), want.end());
        all_single.insert(all_single.end(), ref[i].begin(), ref[i].end());
        all_multi.insert(all_multi.end(), got[i].begin(), got[i].end());
    }
    expect(lengths, "multi-stream Mimi sample counts match");
    const double pooled_single = snr_db(all_cpu, all_single),
                 pooled_multi = snr_db(all_cpu, all_multi);
    char msg[160];
    std::snprintf(
        msg, sizeof(msg),
        "multi-stream Mimi is as accurate as single-stream Mimi vs fp32 CPU (pooled %.1f vs %.1f "
        "dB, "
        "worst stream %.1f dB)",
        pooled_multi, pooled_single, floor_db);
    expect(pooled_multi >= pooled_single - 3.0 && floor_db >= 40.0, msg);
    // Scheduler vs the serial runtime.
    {
        const std::string long_text =
            "In-flight batching lets many requests share every step of the model. Each stream "
            "keeps its "
            "own slot, position and noise. Streams join and leave at step boundaries, and requests "
            "beyond "
            "the slot count wait in order. The audio of every stream stays the same as when it "
            "runs alone.";
        struct Req {
            std::string text, voice;
            uint64_t seed;
        };
        const auto& names = model->voice_names();
        const std::vector<Req> reqs = {
            {long_text, names[0], 11},
            {texts[1], names[1 % names.size()], 12},
            {texts[3], names[2 % names.size()], 13},
            {long_text, names[1 % names.size()], 14},
            {texts[4], names[0], 15},
            {texts[0], names[2 % names.size()], 16},
        };
        phonon::PhononRuntimeConfig sc;
        sc.model_path = path;
        sc.max_streams = 1;
        phonon::PhononRuntime serial(sc);
        sc.max_streams = 4;
        phonon::PhononRuntime batched(sc);
        expect(serial.max_streams() == 1 && batched.max_streams() == 4, "runtime stream counts");
        std::vector<Out> want, got(reqs.size());
        for (const Req& r : reqs) want.push_back(synth(serial, r.text, r.voice, r.seed));
        std::vector<std::thread> th;
        for (size_t i = 0; i < reqs.size(); ++i) {
            th.emplace_back(
                [&, i] { got[i] = synth(batched, reqs[i].text, reqs[i].voice, reqs[i].seed); });
        }
        for (auto& t : th) t.join();
        int same = 0, chunks = 0;
        for (size_t i = 0; i < reqs.size(); ++i) {
            const bool ok = got[i].error.empty() && got[i].latents == want[i].latents &&
                            got[i].samples == want[i].samples;
            if (!ok) {
                std::printf(
                    "  request %zu: error '%s', frames %zu vs %zu, samples %zu vs %zu\n", i,
                    got[i].error.c_str(), got[i].latents.size(), want[i].latents.size(),
                    got[i].samples, want[i].samples);
            }
            same += ok;
            chunks = std::max(chunks, got[i].st.chunks);
        }
        expect(chunks > 1, "a request spans several text chunks (" + std::to_string(chunks) + ")");
        expect(
            same == (int)reqs.size(),
            "6 concurrent requests on 4 streams match the serial runtime bit for bit (" +
                std::to_string(same) + "/6)");

        // Cancellation: one request stops after its first audio; a concurrent one is unaffected.
        Out cancelled, other;
        std::thread a([&] { cancelled = synth(batched, long_text, names[0], 11, 1); });
        std::thread b([&] { other = synth(batched, reqs[1].text, reqs[1].voice, reqs[1].seed); });
        a.join();
        b.join();
        expect(
            cancelled.error.empty() && cancelled.st.cancelled &&
                cancelled.samples < want[0].samples,
            "a cancelled request stops early");
        expect(
            other.latents == want[1].latents,
            "a concurrent request is unaffected by the cancellation");

        // A PCM callback that throws: the error reaches the caller only once the scheduler is done
        // with the request (no frame of it after synthesize() returned: it borrows the caller's
        // chunks and callbacks), a concurrent request is unaffected and a later one succeeds.
        {
            std::atomic<bool> returned{false};
            std::atomic<int> late_frames{0};
            std::string thrown;
            const phonon::PhononRuntime::FrameCallback on_frame = [&](int, int, const float*,
                                                                      float) {
                if (returned.load())
                    ++late_frames;
            };
            std::thread t([&] {
                phonon::PhononSynthesisOptions opts;
                opts.voice = names[0];
                opts.seed = 11;
                try {
                    batched.synthesize(
                        long_text, opts,
                        [](const float*, size_t) -> bool {
                            throw std::runtime_error("pcm consumer failed");
                        },
                        on_frame);
                }
                catch (const std::exception& e) {
                    thrown = e.what();
                }
                returned = true;
            });
            Out side = synth(batched, reqs[1].text, reqs[1].voice, reqs[1].seed);
            t.join();
            const Out after = synth(batched, reqs[2].text, reqs[2].voice, reqs[2].seed);
            expect(
                thrown == "pcm consumer failed" && late_frames.load() == 0,
                "a throwing PCM callback fails its request after the request completed (" + thrown +
                    ", " + std::to_string(late_frames.load()) + " late frames)");
            expect(
                side.error.empty() && side.latents == got[1].latents && after.error.empty() &&
                    after.latents == got[2].latents,
                "requests beside and after a throwing PCM callback are unaffected");
        }

        // One request at a time: a frame callback that throws with pipelined steps queued; the
        // next request must not collect the failed request's steps.
        {
            phonon::PhononSynthesisOptions opts;
            opts.voice = names[0];
            opts.seed = 11;
            std::string thrown;
            try {
                serial.synthesize(
                    long_text, opts, [](const float*, size_t) { return true; },
                    [](int, int frame, const float*, float) {
                        if (frame == 2)
                            throw std::runtime_error("frame consumer failed");
                    });
            }
            catch (const std::exception& e) {
                thrown = e.what();
            }
            const Out next = synth(serial, reqs[1].text, reqs[1].voice, reqs[1].seed);
            expect(
                thrown == "frame consumer failed" && next.error.empty() &&
                    next.latents == want[1].latents,
                "max_streams 1: a request after a throwing frame callback matches its solo run");
        }

        // KV capacity: the long chunk does not fit 256 rows and fails alone.
        phonon::PhononRuntimeConfig small = sc;
        small.kv_capacity = 256;
        phonon::PhononRuntime tight(small);
        Out too_long, fits;
        std::thread c([&] { too_long = synth(tight, long_text, names[0], 1); });
        std::thread d([&] { fits = synth(tight, "Hi.", names[0], 1); });
        c.join();
        d.join();
        expect(
            !too_long.error.empty() && fits.error.empty() && fits.samples > 0,
            "a sequence over the KV capacity fails without failing others (" + too_long.error +
                ")");

        // Wait queue: 2 streams and 1 waiting request. Two requests take both streams; once both
        // have a frame, the stepper is held in their frame callback, so no stream frees up and the
        // queue is not drained. Of 3 more concurrent requests exactly one waits and two are
        // rejected, whatever order they arrive in; the gate opens once the two have returned.
        phonon::PhononRuntimeConfig q = sc;
        q.max_streams = 2;
        q.max_queue = 1;
        phonon::PhononRuntime queued(q);
        std::mutex gm;
        std::condition_variable gcv;
        int seen[2] = {0, 0}, returned = 0;
        bool held = false, open = false;
        auto release = [&] {
            std::lock_guard<std::mutex> l(gm);
            open = true;
            gcv.notify_all();
        };
        std::vector<Out> outs(5);
        std::vector<std::thread> qt;
        const auto timeout = std::chrono::seconds(60);
        // With max_queue 1 the two initial requests must not sit in the queue together (the
        // second would be rejected): submit the second only once the first has a frame.
        bool ok_first = true;
        for (int i = 0; i < 2; ++i) {
            if (i == 1) {
                std::unique_lock<std::mutex> l(gm);
                ok_first = gcv.wait_for(l, timeout, [&] { return seen[0] > 0; });
            }
            qt.emplace_back([&, i] {
                phonon::PhononSynthesisOptions opts;
                opts.voice = names[0];
                opts.seed = 20 + i;
                try {
                    outs[i].st = queued.synthesize(
                        long_text, opts,
                        [&, i](const float*, size_t n) {
                            outs[i].samples += n;
                            return true;
                        },
                        [&, i](int, int, const float*, float) {  // stepper thread
                            std::unique_lock<std::mutex> l(gm);
                            if (++seen[i] == 1)
                                gcv.notify_all();
                            if (seen[0] > 0 && seen[1] > 0 && !open) {
                                held = true;
                                gcv.notify_all();
                                gcv.wait(l, [&] { return open; });
                            }
                        });
                }
                catch (const std::exception& e) {
                    outs[i].error = e.what();
                }
            });
        }
        bool ok_hold;
        {
            std::unique_lock<std::mutex> l(gm);
            ok_hold = ok_first && gcv.wait_for(l, timeout, [&] { return held; });
        }
        expect(ok_hold, "both streams of the queue test are busy with the stepper held");
        for (int i = 2; i < 5; ++i) {
            qt.emplace_back([&, i] {
                outs[i] = synth(queued, long_text, names[0], 20 + i);
                std::lock_guard<std::mutex> l(gm);
                ++returned;
                gcv.notify_all();
            });
        }
        bool ok_reject;
        {
            // Only rejected requests can return while the stepper is held.
            std::unique_lock<std::mutex> l(gm);
            ok_reject = gcv.wait_for(l, timeout, [&] { return returned >= 2; });
        }
        release();
        for (auto& t : qt) t.join();
        int rejected = 0, done = 0;
        for (const Out& o : outs) {
            rejected += o.error.find("too many requests") != std::string::npos;
            done += o.error.empty() && o.samples > 0;
        }
        expect(
            ok_reject && rejected == 2 && done == 3, "a full wait queue rejects requests (" +
                                                         std::to_string(rejected) + " rejected, " +
                                                         std::to_string(done) + " done)");

        // max_queue counts only requests that wait for a slot: a burst of as many concurrent
        // requests as free streams plus the queue is accepted on an idle engine.
        {
            phonon::PhononRuntimeConfig bc = sc;
            bc.max_streams = 4;
            bc.max_queue = 1;
            phonon::PhononRuntime burst(bc);
            std::vector<Out> bo(5);
            std::vector<std::thread> bt;
            for (int i = 0; i < 5; ++i)
                bt.emplace_back([&, i] { bo[i] = synth(burst, texts[0], names[0], 30 + i); });
            for (auto& t : bt) t.join();
            int ok = 0;
            for (const Out& o : bo) ok += o.error.empty() && o.samples > 0;
            expect(
                ok == 5, "max_queue 1 accepts 5 concurrent requests on 4 idle streams (" +
                             std::to_string(ok) + "/5)");
        }

        // max_streams 1 (one request at a time) honours max_queue too: with one request held in
        // its frame callback, one of 3 more waits and two are rejected.
        {
            phonon::PhononRuntimeConfig s1 = sc;
            s1.max_streams = 1;
            s1.max_queue = 1;
            phonon::PhononRuntime one(s1);
            std::mutex m1;
            std::condition_variable cv1;
            bool held1 = false, open1 = false;
            int returned1 = 0;
            std::vector<Out> o1(4);
            std::vector<std::thread> t1;
            t1.emplace_back([&] {
                phonon::PhononSynthesisOptions opts;
                opts.voice = names[0];
                try {
                    o1[0].st = one.synthesize(
                        texts[0], opts,
                        [&](const float*, size_t n) {
                            o1[0].samples += n;
                            return true;
                        },
                        [&](int, int, const float*, float) {
                            std::unique_lock<std::mutex> l(m1);
                            held1 = true;
                            cv1.notify_all();
                            cv1.wait(l, [&] { return open1; });
                        });
                }
                catch (const std::exception& e) {
                    o1[0].error = e.what();
                }
            });
            bool ok_held;
            {
                std::unique_lock<std::mutex> l(m1);
                ok_held = cv1.wait_for(l, std::chrono::seconds(60), [&] { return held1; });
            }
            for (int i = 1; i < 4; ++i) {
                t1.emplace_back([&, i] {
                    o1[i] = synth(one, texts[0], names[0], 40 + i);
                    std::lock_guard<std::mutex> l(m1);
                    ++returned1;
                    cv1.notify_all();
                });
            }
            bool ok_rejected;
            {
                std::unique_lock<std::mutex> l(m1);
                ok_rejected =
                    cv1.wait_for(l, std::chrono::seconds(60), [&] { return returned1 >= 2; });
                open1 = true;
                cv1.notify_all();
            }
            for (auto& t : t1) t.join();
            int rejected1 = 0, done1 = 0;
            for (const Out& o : o1) {
                rejected1 += o.error.find("too many requests") != std::string::npos;
                done1 += o.error.empty() && o.samples > 0;
            }
            expect(
                ok_held && ok_rejected && rejected1 == 2 && done1 == 2,
                "max_streams 1: a full wait queue rejects requests (" + std::to_string(rejected1) +
                    " rejected, " + std::to_string(done1) + " done)");
        }
        // Admission ends when the scheduler completed a request, not when its consumer drained
        // the audio: with 2 streams and 1 waiting request, 3 requests whose consumers are blocked
        // (their audio fully generated) must not keep a 4th from being admitted.
        {
            phonon::PhononRuntimeConfig sq = sc;
            sq.max_streams = 2;
            sq.max_queue = 1;
            phonon::PhononRuntime slow(sq);
            std::mutex sm;
            std::condition_variable scv;
            int blocked = 0;
            bool gate = false;
            std::vector<Out> so(3);
            std::vector<std::thread> st;
            for (int i = 0; i < 3; ++i) {
                st.emplace_back([&, i] {
                    phonon::PhononSynthesisOptions opts;
                    opts.voice = names[0];
                    opts.seed = 50 + i;
                    try {
                        so[i].st = slow.synthesize(texts[0], opts, [&, i](const float*, size_t n) {
                            std::unique_lock<std::mutex> l(sm);
                            if (so[i].samples == 0) {
                                ++blocked;
                                scv.notify_all();
                            }
                            so[i].samples += n;
                            scv.wait(l, [&] { return gate; });
                            return true;
                        });
                    }
                    catch (const std::exception& e) {
                        std::lock_guard<std::mutex> l(sm);
                        so[i].error = e.what();
                        scv.notify_all();
                    }
                });
                // One at a time, so none is rejected while the others wait for a slot.
                std::unique_lock<std::mutex> l(sm);
                scv.wait_for(l, std::chrono::seconds(60), [&] {
                    return blocked > i || !so[i].error.empty();
                });
            }
            // The 4th is rejected while the three still hold admission; retry until admitted.
            Out fourth;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            int attempts = 0;
            do {
                ++attempts;
                fourth = synth(slow, texts[0], names[0], 60);
                if (fourth.error.find("too many requests") == std::string::npos)
                    break;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            } while (std::chrono::steady_clock::now() < deadline);
            {
                std::lock_guard<std::mutex> l(sm);
                gate = true;
                scv.notify_all();
            }
            for (auto& t : st) t.join();
            int slow_ok = 0;
            for (const Out& o : so) slow_ok += o.error.empty() && o.samples > 0;
            expect(
                blocked == 3 && fourth.error.empty() && fourth.samples > 0 && slow_ok == 3,
                "a request is admitted while 3 slow consumers drain finished requests (" +
                    std::to_string(attempts) + " attempts" +
                    (fourth.error.empty() ? std::string() : ": " + fourth.error) + ")");
        }
    }

    // Engine health: a request-local error (a sequence over the KV capacity) leaves the engine
    // healthy; a device failure of the flow step (simulated) makes it unhealthy, and later
    // requests fail fast. The fused CUDA step (PHONON_FLOW_GGML=0) is the one that survives a
    // failed device wait (the ggml step aborts the process).
    {
        phonon::FlowLm hstaging(*model, kCap);
        const char* prev_env = std::getenv("PHONON_FLOW_GGML");
        const std::string prev = prev_env ? prev_env : "";
        set_env("PHONON_FLOW_GGML", "0");
        auto hflow = phonon::FlowBatch::create(*model, kCap, 2);
        set_env("PHONON_FLOW_GGML", prev_env ? prev.c_str() : nullptr);
        phonon::FlowBatch* hraw = hflow.get();
        auto hmimi = std::make_unique<phonon::MimiDecoder>(*model, 2);
        phonon::BatchEngine engine(
            *model, hstaging, std::move(hflow), std::move(hmimi), phonon::BatchEngineConfig{});
        const auto plan = [&](const std::string& t) {
            return phonon::plan_chunks(model->tokenizer(), t, "en", h.frame_rate);
        };
        auto run = [&](const std::vector<phonon::ChunkPlan>& chunks) {
            std::string err;
            size_t samples = 0;
            try {
                engine.run(
                    chunks, 0, phonon::PhononSynthesisOptions{},
                    [&](const float*, size_t n) {
                        samples += n;
                        return true;
                    },
                    nullptr);
            }
            catch (const std::exception& e) {
                err = e.what();
            }
            return std::make_pair(err, samples);
        };
        const auto ok1 = run(plan(texts[0]));
        expect(ok1.first.empty() && ok1.second > 0 && engine.healthy(), "engine runs a request");
        std::vector<phonon::ChunkPlan> too_long = plan(texts[0]);
        too_long[0].frame_budget = kCap + 1;
        const auto local = run(too_long);
        const auto ok2 = run(plan(texts[0]));
        expect(
            local.first.find("KV capacity") != std::string::npos && engine.healthy() &&
                ok2.first.empty() && ok2.second > 0,
            "a request-local error leaves the engine healthy (" + local.first + ")");
        hraw->simulate_failure();  // the engine is idle
        if (!hraw->unusable()) {
            std::printf("skipped: the flow step cannot simulate a device failure\n");
        } else {
            const auto dev = run(plan(texts[0]));
            const bool unhealthy = !engine.healthy();
            const auto after = run(plan(texts[0]));
            expect(
                !dev.first.empty() && unhealthy &&
                    after.first.find("stopped after a fatal error") != std::string::npos,
                "a flow step device failure makes the engine unhealthy (" + dev.first + "; then " +
                    after.first + ")");
        }
    }

    std::printf(
        "flow batch state %.1f MiB, Mimi multi-slot state %.1f MiB, compute %.1f MiB\n",
        batch->state_bytes() / 1048576.0, multi.state_bytes() / 1048576.0,
        multi.compute_bytes() / 1048576.0);
    return failures == 0 ? 0 : 1;
}
