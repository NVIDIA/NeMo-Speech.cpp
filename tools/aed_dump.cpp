// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Canary (AED) diagnostics and parity driver: model facts, prompts, features, teacher-forced
// log-probs, and transcription jobs through serial decoding, static batches or the in-flight
// batching engine. Arrays are written as NERB files (scripts/asr/export_ref_bins.py's format).
//
//   aed_dump info <gguf>
//   aed_dump prompt <gguf> <src> <tgt> <pnc 0|1> <timestamps 0|1>
//   aed_dump features <gguf> <wav> <out_dir> [--cpu]            -> mel.bin [n_mels,T], enc.bin
//   [T',D] aed_dump features-batch <gguf> <out_dir> [--cpu] <wav>...   -> enc_<i>.bin (one padded
//   batch) aed_dump teacher <gguf> <wav> <ids.json> <out.bin> [--cpu]  ids.json
//   {"prompt":[],"target":[]} aed_dump run <gguf> <jobs.json> <out.json> [--cpu] [--mode
//   serial|static|ifb] [--batch N]
//                [--slots S] [--stagger-ms M] [--cancel-every K] [--queue-depth Q] [--repeat R]
//                [--threads T]  (CPU backend threads; default min(16, hardware threads))
//                [--prefills-per-iter P] [--decode-steps-before-prefill D] [--prefill-batch-min N]
//                [--encode-ahead A]  (ifb scheduler; defaults from the model; --slots S = decode
//                rows, A extra slots encode ahead, default S)
//                [--fast-math]  (exact_batching off: TF32, batched encoding of quantized models)
//                [--no-encoder-stream]  (encode on the decoder's stream, without overlap)
//       jobs.json: [{"id","wav","src","tgt","pnc","ts"}]
//       out.json:  {"results":[{"id","ok","cancelled","rejected","ids","text","words","segments"}],
//                   "decode_wall_s","audio_s","stats":{...}}
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "aed_model.h"
#include "fe.h"
#include "json.h"
#include "runtime.h"

namespace asr = nemo_speech::asr;
namespace json = nemo_speech::json;

namespace {

std::string
read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void
write_file(const std::string& path, const std::string& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("cannot write " + path);
    f << data;
}

// NERB: magic, u32 dtype (0 = f32), i64 n_dims, i64 dims[], data.
void
write_nerb(
    const std::string& path, const std::vector<int64_t>& dims, const std::vector<float>& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("cannot write " + path);
    f.write("NERB", 4);
    const uint32_t code = 0;
    f.write(reinterpret_cast<const char*>(&code), 4);
    const int64_t nd = static_cast<int64_t>(dims.size());
    f.write(reinterpret_cast<const char*>(&nd), 8);
    for (int64_t d : dims) f.write(reinterpret_cast<const char*>(&d), 8);
    f.write(
        reinterpret_cast<const char*>(data.data()),
        static_cast<std::streamsize>(data.size() * sizeof(float)));
}

std::vector<float>
read_wav(const std::string& path) {
    std::vector<float> samples;
    int sr = 0;
    if (!read_wav_mono_16k(path, samples, sr) || sr != 16000) {
        throw std::runtime_error("cannot read 16 kHz audio from " + path);
    }
    return samples;
}

std::vector<int32_t>
ids_of(const json::Value& v) {
    std::vector<int32_t> out;
    for (const json::Value& x : v.array()) out.push_back(static_cast<int32_t>(x.number()));
    return out;
}

json::Value
ids_json(const std::vector<int32_t>& ids) {
    json::Value::Array a;
    for (int32_t id : ids) a.emplace_back(static_cast<int>(id));
    return json::Value(std::move(a));
}

struct Loaded {
    std::unique_ptr<ggml_runtime::BackendManager> bm;
    std::unique_ptr<asr::AsrModel> model;
    asr::AedModel* aed = nullptr;
};

Loaded
load(
    const std::string& path, bool cpu, int slots, int threads = 0, int encode_ahead = 0,
    bool fast_math = false, bool encoder_stream = true) {
    ggml_runtime::Params params;
    params.use_gpu = !cpu;
    params.n_threads =
        threads > 0
            ? threads
            : static_cast<int>(std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
    Loaded l;
    l.bm = std::make_unique<ggml_runtime::BackendManager>(params);
    l.bm->init_backends();
    asr::BatchingConfig batching;
    batching.enabled = slots > 1;
    batching.max_batch_size = std::max(1, slots);
    batching.state_arena_slots = std::max(1, slots);
    batching.aed.encode_ahead_slots = encode_ahead;
    batching.aed.exact_batching = !fast_math;
    batching.aed.encoder_stream = encoder_stream;
    l.model = asr::AsrModel::load(*l.bm, path, batching);
    l.aed = dynamic_cast<asr::AedModel*>(l.model.get());
    if (!l.aed)
        throw std::runtime_error(path + " is not a Canary (AED) model");
    return l;
}

bool
has_flag(int argc, char** argv, const char* flag) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], flag) == 0)
            return true;
    return false;
}

int
int_opt(int argc, char** argv, const char* name, int fallback) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0)
            return std::atoi(argv[i + 1]);
    return fallback;
}

std::string
str_opt(int argc, char** argv, const char* name, const std::string& fallback) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0)
            return argv[i + 1];
    return fallback;
}

int
cmd_info(const std::string& path) {
    ggml_runtime::GGUFLoader loader(path);
    const asr::AedConfig c = asr::load_aed_config(loader);
    json::Value v(json::Value::Object{});
    v["head_type"] = loader.get_str("asr.head_type", "");
    v["prompt_format"] = c.prompt_format;
    v["vocab"] = c.vocab_size;
    v["bos"] = c.bos_id;
    v["eos"] = c.eos_id;
    v["pad"] = c.pad_id;
    v["decoder_max_seq"] = c.max_seq;
    v["decoder_layers"] = c.n_layers;
    v["encoder_layers"] = static_cast<int>(loader.get_u32("asr.encoder.n_layers", 0));
    json::Value offsets(json::Value::Object{});
    for (size_t i = 0; i < c.tok_langs.size() && i < c.tok_offsets.size(); ++i)
        offsets[c.tok_langs[i]] = c.tok_offsets[i];
    v["lang_offsets"] = offsets;
    json::Value::Array langs;
    for (const auto& l : c.languages) langs.emplace_back(l);
    v["languages"] = json::Value(std::move(langs));
    std::printf("%s\n", v.dump().c_str());
    return 0;
}

int
cmd_prompt(
    const std::string& path, const std::string& src, const std::string& tgt, bool pnc, bool ts) {
    ggml_runtime::GGUFLoader loader(path);
    const asr::AedConfig c = asr::load_aed_config(loader);
    asr::AedTokenizer tok(loader.get_str_array("asr.tokenizer.vocab"), c.tok_langs, c.tok_offsets);
    asr::AedTask task;
    task.source_lang = src;
    task.target_lang = tgt;
    task.pnc = pnc;
    task.timestamps = ts;
    std::printf(
        "%s\n",
        ids_json(asr::aed_build_prompt(c.prompt_format, tok, c.languages, task)).dump().c_str());
    return 0;
}

int
cmd_features(
    const std::string& path, const std::string& wav, const std::string& out_dir, bool cpu) {
    Loaded l = load(path, cpu, 1);
    const std::vector<float> audio = read_wav(wav);
    std::vector<float> mel;
    int n_frames = 0;
    l.aed->mel(audio.data(), audio.size(), mel, n_frames);
    const int F = l.aed->fe_config().n_mels;
    std::vector<float> mel_t(mel.size());  // frame-major -> [n_mels, T]
    for (int t = 0; t < n_frames; ++t)
        for (int f = 0; f < F; ++f)
            mel_t[static_cast<size_t>(f) * n_frames + t] = mel[static_cast<size_t>(t) * F + f];
    write_nerb(out_dir + "/mel.bin", {F, n_frames}, mel_t);
    std::vector<float> enc;
    int n_enc = 0;
    l.aed->encode(audio.data(), audio.size(), enc, n_enc);
    write_nerb(out_dir + "/enc.bin", {n_enc, l.aed->aed_config().hidden}, enc);
    return 0;
}

int
cmd_features_batch(
    const std::string& path, const std::string& out_dir, bool cpu,
    const std::vector<std::string>& wavs) {
    Loaded l = load(path, cpu, 1);
    std::vector<std::vector<float>> audios;
    for (const auto& w : wavs) audios.push_back(read_wav(w));
    std::vector<std::vector<float>> enc;
    l.aed->encode_batch(audios, enc);
    const int D = l.aed->aed_config().hidden;
    for (size_t i = 0; i < enc.size(); ++i) {
        write_nerb(
            out_dir + "/enc_" + std::to_string(i) + ".bin",
            {static_cast<int64_t>(enc[i].size() / D), D}, enc[i]);
    }
    return 0;
}

int
cmd_teacher(
    const std::string& path, const std::string& wav, const std::string& ids_path,
    const std::string& out, bool cpu) {
    Loaded l = load(path, cpu, 1);
    const json::Value ids = json::Value::parse(read_file(ids_path));
    const std::vector<float> audio = read_wav(wav);
    // one pass over the whole clip, like the reference, however long
    l.aed->set_memory_seconds(static_cast<double>(audio.size()) / 16000.0 + 1.0);
    const asr::AedResult r = l.aed->teacher_forced(
        audio.data(), audio.size(), ids_of(ids.at("prompt")), ids_of(ids.at("target")));
    if (!r.ok)
        throw std::runtime_error("teacher forcing failed");
    const int V = l.aed->aed_config().vocab_size;
    std::vector<float> flat;
    for (const auto& row : r.logits) flat.insert(flat.end(), row.begin(), row.end());
    write_nerb(out, {static_cast<int64_t>(r.logits.size()), V}, flat);
    return 0;
}

json::Value
result_json(const std::string& id, const asr::AedResult& r, bool cancelled, bool rejected) {
    json::Value v(json::Value::Object{});
    v["id"] = id;
    v["ok"] = r.ok;
    v["cancelled"] = cancelled;
    v["rejected"] = rejected;
    v["ids"] = ids_json(r.ids);
    v["text"] = r.text;
    v["segments"] = r.segments;
    json::Value::Array words;
    for (const auto& w : r.words) {
        json::Value wv(json::Value::Object{});
        wv["word"] = w.word;
        wv["start"] = w.start;
        wv["end"] = w.end;
        words.push_back(std::move(wv));
    }
    v["words"] = json::Value(std::move(words));
    if (!r.error.empty())
        v["error"] = r.error;
    return v;
}

struct Job {
    std::string id;
    std::string wav;
    asr::AedTask task;
};

int
cmd_run(int argc, char** argv) {
    const std::string path = argv[2], jobs_path = argv[3], out_path = argv[4];
    const bool cpu = has_flag(argc, argv, "--cpu");
    const std::string mode = str_opt(argc, argv, "--mode", "serial");
    const int batch = int_opt(argc, argv, "--batch", 1);
    const int slots_opt = int_opt(argc, argv, "--slots", 4);
    const int stagger_ms = int_opt(argc, argv, "--stagger-ms", 0);
    const int cancel_every = int_opt(argc, argv, "--cancel-every", 0);
    const int queue_depth = int_opt(argc, argv, "--queue-depth", 0);
    const int repeat = int_opt(argc, argv, "--repeat", 0);
    const int threads = int_opt(argc, argv, "--threads", 0);

    std::vector<Job> base;
    const json::Value jobs_json = json::Value::parse(read_file(jobs_path));
    for (const json::Value& j : jobs_json.array()) {
        Job job;
        job.id = j.string_or("id");
        job.wav = j.string_or("wav");
        job.task.source_lang = j.string_or("src");
        job.task.target_lang = j.string_or("tgt");
        job.task.pnc = j.bool_or("pnc", true);
        job.task.timestamps = j.bool_or("ts", false);
        base.push_back(job);
    }
    std::vector<Job> jobs = base;
    if (repeat > 0) {
        if (base.empty())
            throw std::invalid_argument("--repeat requires at least one job");
        std::mt19937 rng(1234);
        jobs.clear();
        for (int i = 0; i < repeat; ++i) {
            Job j = base[rng() % base.size()];
            j.id += "#" + std::to_string(i);
            jobs.push_back(j);
        }
    }
    std::map<std::string, std::vector<float>> audio;
    double audio_s = 0.0;
    for (const Job& j : jobs) {
        if (!audio.count(j.wav))
            audio[j.wav] = read_wav(j.wav);
        audio_s += static_cast<double>(audio[j.wav].size()) / 16000.0;
    }

    const int slots = mode == "static" ? batch : (mode == "ifb" ? slots_opt : 1);
    // encode-ahead slots serve in-flight batching, and static batching's next batch with an
    // encoder stream
    const bool encoder_stream = !has_flag(argc, argv, "--no-encoder-stream");
    Loaded l = load(
        path, cpu, slots, threads,
        int_opt(
            argc, argv, "--encode-ahead",
            mode == "ifb" || (mode == "static" && encoder_stream) ? -1 : 0),
        has_flag(argc, argv, "--fast-math"), encoder_stream);
    std::vector<asr::AedResult> results(jobs.size());
    std::vector<char> cancelled(jobs.size(), 0), rejected(jobs.size(), 0);
    double wall = 0.0;
    json::Value stats(json::Value::Object{});

    if (mode == "serial" || mode == "static") {
        std::vector<std::shared_ptr<asr::AedRequest>> requests;
        for (size_t i = 0; i < jobs.size(); ++i) {
            std::string error;
            const auto& a = audio[jobs[i].wav];
            requests.push_back(l.aed->make_request(a.data(), a.size(), jobs[i].task, &error));
            if (!requests.back())
                results[i].error = error;
        }
        std::vector<std::shared_ptr<asr::AedRequest>> valid;
        for (const auto& r : requests)
            if (r)
                valid.push_back(r);
        l.aed->transcribe_static(valid, mode == "serial" ? 1 : batch, &wall);
        for (size_t i = 0; i < jobs.size(); ++i)
            if (requests[i])
                results[i] = requests[i]->result();
    } else if (mode == "ifb") {
        nemo_speech::batching::SchedulerConfig cfg = l.aed->engine_config();
        cfg.max_prefills_per_iter =
            int_opt(argc, argv, "--prefills-per-iter", cfg.max_prefills_per_iter);
        cfg.max_decode_steps_before_prefill = int_opt(
            argc, argv, "--decode-steps-before-prefill", cfg.max_decode_steps_before_prefill);
        cfg.prefill_batch_min = int_opt(argc, argv, "--prefill-batch-min", cfg.prefill_batch_min);
        cfg.max_queue_depth = queue_depth > 0 ? static_cast<size_t>(queue_depth) : 4096;
        l.aed->set_engine_config(cfg);
        asr::AedScheduler& engine = l.aed->engine();
        std::mutex mu;
        std::condition_variable cv;
        size_t pending = 0;
        std::vector<std::shared_ptr<asr::AedRequest>> requests(jobs.size());
        std::vector<int64_t> ids(jobs.size(), -1);
        std::vector<char> done(jobs.size(), 0);
        std::vector<std::thread> cancellers;
        std::mt19937 rng(42);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < jobs.size(); ++i) {
            const auto& a = audio[jobs[i].wav];
            std::string error;
            requests[i] = l.aed->make_request(a.data(), a.size(), jobs[i].task, &error);
            if (!requests[i]) {
                results[i].error = error;
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(mu);
                ++pending;
            }
            ids[i] = engine.submitWithStatus(
                requests[i], [&, i](nemo_speech::batching::CompletionStatus status) {
                    std::lock_guard<std::mutex> lock(mu);
                    cancelled[i] = status == nemo_speech::batching::CompletionStatus::Cancelled;
                    done[i] = 1;
                    --pending;
                    cv.notify_all();
                });
            if (ids[i] < 0) {
                rejected[i] = 1;
                std::lock_guard<std::mutex> lock(mu);
                --pending;
            } else if (cancel_every > 0 && static_cast<int>(i % cancel_every) == cancel_every - 1) {
                // cancel once the request is decoding
                const int64_t id = ids[i];
                cancellers.emplace_back([&engine, &mu, &done, id, i]() {
                    for (int k = 0; k < 2000; ++k) {
                        {
                            std::lock_guard<std::mutex> lock(mu);
                            if (done[i])
                                return;
                        }
                        if (engine.slotOf(id) >= 0) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(15));
                            engine.cancel(id);
                            return;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                });
            }
            if (stagger_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(rng() % (stagger_ms + 1)));
            }
        }
        {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&] { return pending == 0; });
        }
        wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (auto& t : cancellers) t.join();
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (requests[i] && !rejected[i]) {
                results[i] = requests[i]->result();
                if (cancelled[i]) {
                    results[i].ok = false;
                    results[i].cancelled = true;
                }
            }
        }
        const auto st = l.aed->engine_stats();
        stats["decode_steps"] = static_cast<double>(st.decode_steps);
        stats["decode_rows"] = static_cast<double>(st.decode_rows);
        stats["mean_batch"] =
            st.decode_steps ? static_cast<double>(st.decode_rows) / st.decode_steps : 0.0;
        stats["prefills"] = static_cast<double>(st.prefills);
        stats["cancelled"] = static_cast<double>(st.cancelled);
        stats["rejected"] = static_cast<double>(st.rejected);
        stats["max_active"] = st.max_active;
        stats["prefill_ms"] = st.prefill_ms;
        stats["slots"] = cfg.max_slots;
        stats["decode_ms"] = st.decode_ms;
    } else {
        throw std::runtime_error("unknown --mode " + mode);
    }

    json::Value out(json::Value::Object{});
    json::Value::Array arr;
    for (size_t i = 0; i < jobs.size(); ++i)
        arr.push_back(result_json(jobs[i].id, results[i], cancelled[i], rejected[i]));
    out["results"] = json::Value(std::move(arr));
    out["decode_wall_s"] = wall;
    out["audio_s"] = audio_s;
    out["stats"] = stats;
    write_file(out_path, out.dump());
    std::fprintf(
        stderr, "%s: %zu jobs, %.1f s audio in %.3f s (RTFx %.1f)\n", mode.c_str(), jobs.size(),
        audio_s, wall, wall > 0 ? audio_s / wall : 0.0);
    return 0;
}

}  // namespace

int
main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(
            stderr, "usage: aed_dump info|prompt|features|features-batch|teacher|run ...\n");
        return 2;
    }
    const std::string cmd = argv[1];
    try {
        if (cmd == "info")
            return cmd_info(argv[2]);
        if (cmd == "prompt" && argc >= 7)
            return cmd_prompt(
                argv[2], argv[3], argv[4], std::atoi(argv[5]) != 0, std::atoi(argv[6]) != 0);
        if (cmd == "features" && argc >= 5)
            return cmd_features(argv[2], argv[3], argv[4], has_flag(argc, argv, "--cpu"));
        if (cmd == "features-batch" && argc >= 4) {
            std::vector<std::string> wavs;
            for (int i = 4; i < argc; ++i)
                if (std::strcmp(argv[i], "--cpu") != 0)
                    wavs.push_back(argv[i]);
            return cmd_features_batch(argv[2], argv[3], has_flag(argc, argv, "--cpu"), wavs);
        }
        if (cmd == "teacher" && argc >= 6)
            return cmd_teacher(argv[2], argv[3], argv[4], argv[5], has_flag(argc, argv, "--cpu"));
        if (cmd == "run" && argc >= 5)
            return cmd_run(argc, argv);
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "aed_dump: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "aed_dump: bad arguments for %s\n", cmd.c_str());
    return 2;
}
