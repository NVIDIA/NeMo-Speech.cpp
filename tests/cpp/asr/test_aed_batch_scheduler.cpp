// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Canary (AED) requests on the shared batching library without a model: a scripted backend stands
// in for the network. Checks the prompt is forced token by token, EOS ends a segment, NeMo's
// length cap min(max_seq, encoder frames + delta), multi-segment requests (texts joined, one
// slot), teacher forcing (log-probs of each target), and that the in-flight scheduler and the
// static runner (batch 1 and 4) produce the same outputs.
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "aed_batch.h"
#include "aed_prompt.h"
#include "batching/static_runner.h"

namespace asr = nemo_speech::asr;
namespace batching = nemo_speech::batching;

namespace {

int failures = 0;

void
expect(bool cond, const std::string& what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// Vocabulary: 0 <pad>, 1 <|endoftext|>, 2 <|startoftranscript|>, 3 <|en|>, then words.
const std::vector<std::string> kPieces = {"<pad>",  "<|endoftext|>",     "<|startoftranscript|>",
                                          "<|en|>", "\xE2\x96\x81hello", "\xE2\x96\x81world",
                                          "!"};

// Each slot "decodes" a script: after the prompt it emits script[k] at generated position k,
// then EOS. The script depends only on the segment's audio length, like a real model depends
// only on its own inputs. Records every input token it was fed per slot.
class ScriptBackend final : public batching::IBackend<asr::AedTraits> {
   public:
    std::map<int, std::vector<int>> fed;  // slot -> input tokens of the current segment
    std::map<int, int> generated;         // slot -> tokens produced after the prompt
    std::map<int, size_t> samples;        // slot -> segment length
    int prompt_len = 3;
    int n_enc_per_sample = 1;  // encoder frames = samples * n_enc_per_sample
    int max_rows = 0;
    std::mutex mu;

    static std::vector<int32_t> script_for(size_t n) {
        if (n == 7)
            return {4, 5, 6};  // "hello world!"
        if (n == 5)
            return {5};
        std::vector<int32_t> s(40, 4);  // never ends on its own: hits the length cap
        return s;
    }

    asr::AedRowOutput step(int slot, const asr::AedRowInput& r) {
        asr::AedRowOutput o;
        fed[slot].push_back(r.token);
        const int pos = static_cast<int>(fed[slot].size()) - 1;
        const std::vector<int32_t> script = script_for(samples[slot]);
        const int k = pos - (prompt_len - 1);  // generated index this step predicts
        o.id =
            k < 0 ? 0 : (k < static_cast<int>(script.size()) ? script[static_cast<size_t>(k)] : 1);
        if (r.want_logits) {
            o.logits.assign(kPieces.size(), 0.0f);
            o.logits[static_cast<size_t>(o.id)] = 2.0f;
        }
        return o;
    }

    bool batchesPrefill() const override { return true; }
    bool prefill(int, const asr::AedRowInput&, asr::AedRowOutput&) override { return false; }
    void prefillBatch(
        const std::vector<int>& slots, const std::vector<const asr::AedRowInput*>& rows,
        std::vector<asr::AedRowOutput>& out, std::vector<char>& ok) override {
        std::lock_guard<std::mutex> lock(mu);
        out.assign(rows.size(), {});
        ok.assign(rows.size(), 1);
        for (size_t i = 0; i < rows.size(); ++i) {
            fed[slots[i]].clear();
            samples[slots[i]] = rows[i]->n_samples;
            out[i] = step(slots[i], *rows[i]);
            out[i].n_enc = static_cast<int>(rows[i]->n_samples) * n_enc_per_sample;
        }
    }
    bool decode(
        const std::vector<int>& slots, const std::vector<const asr::AedRowInput*>& rows,
        std::vector<asr::AedRowOutput>& out) override {
        std::lock_guard<std::mutex> lock(mu);
        max_rows = std::max(max_rows, static_cast<int>(rows.size()));
        out.resize(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) out[i] = step(slots[i], *rows[i]);
        return true;
    }
    void release(int) override {}
};

asr::AedDecodeLimits
limits(int max_seq, int delta) {
    asr::AedDecodeLimits l;
    l.max_seq = max_seq;
    l.max_generation_delta = delta;
    l.eos_id = 1;
    l.pad_id = 0;
    l.sample_rate = 10;
    return l;
}

}  // namespace

int
main() {
    const asr::AedTokenizer tok(kPieces, {"spl_tokens", "en"}, {0, 4});
    const std::vector<int32_t> prompt = {2, 3, 3};
    std::vector<float> audio(100, 0.0f);

    {
        const asr::AedTokenizer tokenizer(
            {"<|nodiarize|>", "<|en|>", "<|1|>", "<|3|>", "\xE2\x96\x81hello"},
            {"spl_tokens", "en"}, {0, 4});
        const std::vector<int32_t> ids = {0, 1, 2, 4, 0, 3};
        expect(tokenizer.text(ids) == "hello", "plain text omits control and timestamp tokens");
        std::vector<asr::AedWord> words;
        expect(
            tokenizer.text_with_timestamps(ids, 0.08, 1.0, words) == "hello" && words.size() == 1 &&
                words[0].word == "hello" && std::abs(words[0].start - 1.08) < 1e-6 &&
                std::abs(words[0].end - 1.24) < 1e-6,
            "timestamp decoding omits control tags and preserves word times");
        expect(
            tokenizer.text_with_timestamps({1, 2, 4}, 0.08, 0.0, words) == "hello" && words.empty(),
            "unpaired timestamps stay out of the text");
    }
    {
        const asr::AedTokenizer tokenizer(
            {"<|1|>", "<|3|>", "<|2147483648|>", "\xE2\x96\x81hello", "\xE2\x96\x81world"},
            {"spl_tokens", "en"}, {0, 3});
        std::vector<asr::AedWord> words;
        expect(
            tokenizer.text_with_timestamps({0, 3, 1, 0, 4, 2}, 0.08, 0.0, words) == "hello world" &&
                words.empty(),
            "overflowing timestamp preserves the full text and drops incomplete alignment");
    }
    {
        expect(asr::aed_supports_pair("en", "de"), "English to German is supported");
        expect(asr::aed_supports_pair("de", "en"), "German to English is supported");
        expect(asr::aed_supports_pair("de", "de"), "German transcription is supported");
        expect(!asr::aed_supports_pair("de", "fr"), "German to French is unsupported");
        asr::AedTask task;
        task.source_lang = "DE-de";
        task.target_lang = "fr-FR";
        bool rejected = false;
        try {
            asr::aed_build_prompt("canary2", tok, {"en", "de", "fr"}, task);
        }
        catch (const std::invalid_argument& error) {
            rejected = std::string(error.what()).find("only translates between English") !=
                       std::string::npos;
        }
        expect(rejected, "the prompt builder rejects unsupported language pairs");
    }

    // 1. One segment, ended by EOS; the prompt is fed token by token.
    {
        ScriptBackend backend;
        batching::StaticBatchRunner<asr::AedTraits> runner(backend, 1);
        auto r = std::make_shared<asr::AedRequest>(
            audio.data(), std::vector<asr::AedSegment>{{0, 7}}, prompt, limits(64, 50), tok, false);
        const auto ok = runner.run({r});
        expect(ok[0] && r->result().ok, "request completed");
        expect(r->result().ids == std::vector<int32_t>({4, 5, 6}), "ids up to EOS");
        expect(r->result().text == "hello world!", "detokenized text: " + r->result().text);
        expect(
            backend.fed[0] == std::vector<int>({2, 3, 3, 4, 5, 6}),
            "prompt then outputs fed in order");
    }
    // 2. Length cap: min(max_seq, n_enc + delta) positions including the prompt.
    {
        ScriptBackend backend;
        batching::StaticBatchRunner<asr::AedTraits> runner(backend, 1);
        // n_enc = 3 samples * 1, delta 4 -> 7 positions -> 7 - 3 + 1 = 5 generated tokens
        auto r = std::make_shared<asr::AedRequest>(
            audio.data(), std::vector<asr::AedSegment>{{0, 3}}, prompt, limits(64, 4), tok, false);
        runner.run({r});
        expect(
            r->result().ids.size() == 5,
            "length cap from encoder frames + delta: " + std::to_string(r->result().ids.size()));
        // max_seq 6 binds first: 6 - 3 + 1 = 4 generated
        auto r2 = std::make_shared<asr::AedRequest>(
            audio.data(), std::vector<asr::AedSegment>{{0, 30}}, prompt, limits(6, 50), tok, false);
        runner.run({r2});
        expect(
            r2->result().ids.size() == 4,
            "length cap from max_seq: " + std::to_string(r2->result().ids.size()));
    }
    // 3. Two segments decode in turn on one slot; texts are joined.
    {
        ScriptBackend backend;
        batching::StaticBatchRunner<asr::AedTraits> runner(backend, 1);
        auto r = std::make_shared<asr::AedRequest>(
            audio.data(), std::vector<asr::AedSegment>{{0, 7}, {7, 12}}, prompt, limits(64, 50),
            tok, false);
        runner.run({r});
        expect(r->result().segments == 2, "two segments");
        expect(r->result().ids == std::vector<int32_t>({4, 5, 6, 5}), "ids of both segments");
        expect(
            r->result().text == "hello world! world", "segment texts joined: " + r->result().text);
    }
    // 4. Teacher forcing feeds the targets and returns a log-prob row per target.
    {
        ScriptBackend backend;
        batching::StaticBatchRunner<asr::AedTraits> runner(backend, 1);
        const std::vector<int32_t> targets = {5, 5, 1};
        auto r = std::make_shared<asr::AedRequest>(
            audio.data(), std::vector<asr::AedSegment>{{0, 7}}, prompt, limits(64, 50), tok, false,
            &targets);
        runner.run({r});
        expect(r->result().logits.size() == 3, "one log-prob row per target");
        expect(backend.fed[0] == std::vector<int>({2, 3, 3, 5, 5}), "targets fed after the prompt");
        double sum = 0.0;
        for (float v : r->result().logits[0]) sum += std::exp(static_cast<double>(v));
        expect(std::fabs(sum - 1.0) < 1e-5, "log-probs normalize");
    }
    // 5. Static batches of 1 and 4 and the in-flight scheduler agree on every request.
    {
        const std::vector<std::vector<asr::AedSegment>> segs = {
            {{0, 7}}, {{0, 5}}, {{0, 7}, {7, 12}}, {{0, 9}}, {{0, 5}, {5, 12}}, {{0, 7}}};
        auto make = [&] {
            std::vector<std::shared_ptr<asr::AedRequest>> reqs;
            for (const auto& s : segs)
                reqs.push_back(
                    std::make_shared<asr::AedRequest>(
                        audio.data(), s, prompt, limits(64, 6), tok, false));
            return reqs;
        };
        std::vector<std::vector<int32_t>> ref;
        {
            ScriptBackend backend;
            batching::StaticBatchRunner<asr::AedTraits> runner(backend, 1);
            auto reqs = make();
            std::vector<std::shared_ptr<batching::IRequest<asr::AedTraits>>> g(
                reqs.begin(), reqs.end());
            runner.run(g);
            for (auto& r : reqs) ref.push_back(r->result().ids);
        }
        {
            ScriptBackend backend;
            batching::StaticBatchRunner<asr::AedTraits> runner(backend, 4);
            auto reqs = make();
            std::vector<std::shared_ptr<batching::IRequest<asr::AedTraits>>> g(
                reqs.begin(), reqs.end());
            runner.run(g);
            for (size_t i = 0; i < reqs.size(); ++i)
                expect(reqs[i]->result().ids == ref[i], "static B=4 row " + std::to_string(i));
            expect(backend.max_rows > 1, "static steps are batched");
        }
        {
            ScriptBackend backend;
            batching::SchedulerConfig cfg;
            cfg.max_slots = 3;
            asr::AedScheduler sched(backend, cfg);
            auto reqs = make();
            std::vector<int> done(reqs.size(), 0);
            for (size_t i = 0; i < reqs.size(); ++i)
                sched.submit(reqs[i], [&, i](bool ok) { done[i] = ok ? 1 : -1; });
            sched.waitIdle();
            for (size_t i = 0; i < reqs.size(); ++i) {
                expect(done[i] == 1, "in-flight request " + std::to_string(i) + " completed");
                expect(reqs[i]->result().ids == ref[i], "in-flight row " + std::to_string(i));
            }
            expect(
                backend.max_rows > 1 && backend.max_rows <= 3,
                "in-flight steps are batched within the slots");
        }
    }
    if (failures) {
        std::fprintf(stderr, "%d AED batching check(s) failed\n", failures);
        return 1;
    }
    std::printf("AED batch scheduler OK\n");
    return 0;
}
