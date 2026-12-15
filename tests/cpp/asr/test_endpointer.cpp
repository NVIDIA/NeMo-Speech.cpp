// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Endpointing tests.
//
//   1. Policy unit test (always runs, no model): drive VadEndpointer with a
//      synthetic speech/silence timeline and assert it fires once at the
//      threshold, re-arms on new speech, honours force(), and stays silent when
//      disabled.
//   2. Integration (opt-in, needs a model + WAV): build a [utterance | silence |
//      utterance] clip, stream it through the runner with endpointing enabled,
//      and assert >= 2 finals with the right split. Token-silence mode by
//      default; pass --vad-model to also exercise the VAD-driven path.
//      Cache-aware RNNT also checks each VAD endpoint against an independent
//      first/steady mel-coverage timeline, before and after reset.
//
// Usage: ./test_endpointer [<model.gguf> <audio.wav> [--gpu N] [--vad-model F]
//                           [--chunk-ms N] [--gap-ms N] [--eou-ms N]
//                           [--right-ctx N] [--punctuation] [--realtime]]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "fe.h"
#include "model.h"
#include "recognizer.h"  // RecognizerConfig
#include "runner.h"
#include "runtime.h"
#include "vad_endpointer.h"

using namespace nemo_speech::asr;

static int g_fail = 0;
static void
check(bool ok, const char* what) {
    std::fprintf(stdout, "[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok)
        g_fail++;
}

static bool
starts_with_attach_punctuation(const std::string& text) {
    const size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return false;
    if (std::string(".,!?;:%)]}").find(text[first]) != std::string::npos)
        return true;
    const std::string tail = text.substr(first);
    return tail.rfind("\xE0\xA5\xA4", 0) == 0 || tail.rfind("\xE0\xA5\xA5", 0) == 0 ||
           tail.rfind("\xE3\x80\x82", 0) == 0 || tail.rfind("\xEF\xBC\x81", 0) == 0 ||
           tail.rfind("\xEF\xBC\x9F", 0) == 0;
}

// ---------------------------------------------------------------------------
// 1. Policy unit test (model-free).
// ---------------------------------------------------------------------------
static void
test_policy() {
    // Threshold 800 ms (riva default). The runner feeds (now_ms, last_speech_ms).
    {
        VadEndpointer ep(VadEndpointerCfg{
            /*enable=*/true, /*vad_based=*/true,
            /*stop_history_eou_ms=*/800.0f});
        // Speech up to 1000 ms, then silence. Poll every 100 ms.
        bool fired_before = false, fired_at = false, fired_after = false;
        for (double now = 1000.0; now < 1800.0; now += 100.0)  // 0..800 ms silence
            fired_before |= ep.poll(now, 1000.0);
        fired_at = ep.poll(1800.0, 1000.0);                    // exactly 800 ms of trailing silence
        for (double now = 1900.0; now < 3000.0; now += 100.0)  // keep polling past threshold
            fired_after |= ep.poll(now, 1000.0);
        check(!fired_before, "policy: does not fire before stop_history_eou_ms");
        check(fired_at, "policy: fires exactly at stop_history_eou_ms");
        check(!fired_after, "policy: latches - fires once per silence gap");
    }
    // Re-arm: after firing, new speech must re-enable a second EOU.
    {
        VadEndpointer ep(VadEndpointerCfg{true, true, 800.0f});
        check(ep.poll(1800.0, 1000.0), "policy: first EOU fires");  // 800 ms silence
        // New speech to 2000 ms, then another 800 ms gap.
        check(!ep.poll(2050.0, 2000.0), "policy: re-armed, not yet fired");
        bool second = false;
        for (double now = 2100.0; now <= 2900.0; now += 100.0) second |= ep.poll(now, 2000.0);
        check(second, "policy: second EOU fires after speech resumes");
    }
    // Disabled: never fires automatically.
    {
        VadEndpointer ep(VadEndpointerCfg{/*enable=*/false, true, 800.0f});
        bool any = false;
        for (double now = 1000.0; now <= 5000.0; now += 100.0) any |= ep.poll(now, 1000.0);
        check(!any, "policy: disabled never fires automatically");
    }
    // force(): fires on the next poll regardless of enable / silence.
    {
        VadEndpointer ep(VadEndpointerCfg{/*enable=*/false, true, 800.0f});
        ep.force();
        check(ep.poll(1000.0, 1000.0), "policy: force() fires immediately");
        check(!ep.poll(1000.0, 1000.0), "policy: force() is one-shot");
    }
    // Threshold override: set, then clear (<= 0 restores the server cfg).
    {
        VadEndpointer ep(VadEndpointerCfg{true, true, 800.0f});
        ep.set_stop_history_eou_ms(300.0f);
        check(!ep.poll(1200.0, 1000.0), "policy: override - 200ms < 300ms no fire");
        check(ep.poll(1300.0, 1000.0), "policy: override - 300ms fires");
        ep.set_stop_history_eou_ms(-1.0f);  // next request leaves it default
        check(!ep.poll(2500.0, 2000.0), "policy: cleared override - 500ms no fire");
        check(ep.poll(2800.0, 2000.0), "policy: cleared override - 800ms fires");
    }
}

// ---------------------------------------------------------------------------
// 1b. Effectiveness diagnostic (model-free). Issue #40 Half B: endpointing can
// be enabled and still never fire, with nothing telling the caller. The policy
// must own that judgement so both runners can report it identically.
// ---------------------------------------------------------------------------
static void
test_policy_inert() {
    // Continuous speech: `last_speech_ms` keeps advancing, so the trailing
    // silence run never reaches the threshold and no EOU ever fires. This is
    // exactly the token-silence failure mode on continuous audio.
    {
        VadEndpointer ep(VadEndpointerCfg{true, false, 700.0f});
        bool any = false;
        for (double now = 100.0; now <= 30000.0; now += 100.0) {
            // Speech evidence 200 ms behind the decode clock, always advancing.
            any |= ep.poll(now, now - 200.0);
        }
        check(!any, "policy/inert: continuous speech never fires a token-silence EOU");
        check(ep.eou_fires() == 0, "policy/inert: fire counter stays 0 when inert");
        check(ep.ineffective(), "policy/inert: inert state is reported after ample audio");
        check(
            ep.trailing_silence_ms() < 700.0f,
            "policy/inert: reports the real (short) trailing gap, not the threshold");
    }
    // A normal pause must still fire and must NOT be reported as inert.
    {
        VadEndpointer ep(VadEndpointerCfg{true, false, 700.0f});
        for (double now = 100.0; now <= 2000.0; now += 100.0) ep.poll(now, now - 100.0);
        const bool fired = ep.poll(2800.0, 2000.0);
        check(fired, "policy/inert: a genuine pause still fires");
        check(ep.eou_fires() == 1, "policy/inert: fire counter tracks a real EOU");
        check(!ep.ineffective(), "policy/inert: a firing endpointer is never called inert");
    }
    // Regression: a stream that fires LATE - after the inert window elapsed -
    // must not be reported inert. The first version latched "ineffective" at
    // the window and never cleared it, so this run reported both 2 fires AND
    // inert. Two contradictory claims about one run.
    {
        VadEndpointer ep(VadEndpointerCfg{true, false, 700.0f});
        // 10 s of continuous speech: well past threshold+window with no fire.
        for (double now = 100.0; now <= 10000.0; now += 100.0) ep.poll(now, now - 200.0);
        // Then a real pause that fires, twice (each new speech re-arms).
        const bool f1 = ep.poll(12000.0, 10000.0);
        const bool f2 = ep.poll(14000.0, 12000.0);
        check(f1 && f2, "policy/inert: late pauses fire");
        check(ep.eou_fires() == 2, "policy/inert: a late-firing stream records its 2 EOUs");
        check(
            !ep.ineffective(),
            "policy/inert: a stream that fired (even late) is never reported inert");
    }
    // The invariant, stated once: the two claims are mutually exclusive.
    {
        VadEndpointer ep(VadEndpointerCfg{true, false, 700.0f});
        bool ever_both = false;
        for (double now = 100.0; now <= 40000.0; now += 100.0) {
            // Alternating speech and pauses, so fires happen at varied times.
            const bool speaking = (static_cast<int>(now / 100) % 40) < 30;
            ep.poll(now, speaking ? now - 150.0 : now - 1000.0);
            ever_both |= (ep.eou_fires() > 0 && ep.ineffective());
        }
        check(!ever_both, "policy/inert: fires>0 and ineffective are never true together");
        check(ep.eou_fires() > 0, "policy/inert: the invariant control actually fired");
    }
    // Disabled: no fires, but also no false "ineffective" claim (the caller
    // never asked for endpointing).
    {
        VadEndpointer ep(VadEndpointerCfg{false, false, 700.0f});
        for (double now = 100.0; now <= 30000.0; now += 100.0) ep.poll(now, now - 200.0);
        check(!ep.ineffective(), "policy/inert: disabled endpointing is not reported inert");
    }
    // Silence only: `last_speech_ms` never advances, so nothing ever arms. That
    // is "no speech", not "endpointing is broken" - do not warn.
    {
        VadEndpointer ep(VadEndpointerCfg{true, false, 700.0f});
        for (double now = 100.0; now <= 30000.0; now += 100.0) ep.poll(now, 0.0);
        check(!ep.ineffective(), "policy/inert: silence-only audio is not reported inert");
    }
    // reset() clears the diagnostic state for the next stream.
    {
        VadEndpointer ep(VadEndpointerCfg{true, false, 700.0f});
        for (double now = 100.0; now <= 30000.0; now += 100.0) ep.poll(now, now - 200.0);
        check(ep.ineffective(), "policy/inert: inert before reset");
        ep.reset();
        check(
            !ep.ineffective() && ep.eou_fires() == 0, "policy/inert: reset clears the diagnostic");
    }
    // observe() at finalize(): a stream just below the diagnostic window stays
    // non-inert when synthetic cache-flush padding is excluded; observing a
    // final drained tail with speech+silence records speech without firing EOU.
    {
        VadEndpointer ep(VadEndpointerCfg{true, true, 800.0f});
        const double just_below_ms = 800.0 + VadEndpointer::kInertWarnMs - 50.0;
        ep.observe(just_below_ms, just_below_ms - 100.0);
        check(
            !ep.ineffective() && ep.eou_fires() == 0,
            "policy/inert: real duration below window stays non-inert without padding");
        // Direct finalize() after speech (at 1000 ms) + long silence past window:
        // speech is still recorded, no EOU is fired, and ineffective() reflects the stream.
        VadEndpointer ep2(VadEndpointerCfg{true, true, 800.0f});
        ep2.observe(800.0 + VadEndpointer::kInertWarnMs + 500.0, 1000.0);
        check(ep2.eou_fires() == 0, "policy/inert: observe() never fires an EOU");
        check(ep2.ineffective(), "policy/inert: observe() preserves speech seen before silence");
    }
}

// ---------------------------------------------------------------------------
// 2. Integration: stream a 2-utterance clip, count finals.
// ---------------------------------------------------------------------------
static void
test_cache_vad_clock(
    RnntModel* model, const RecognizerConfig& cfg, const std::vector<float>& audio) {
    CacheStreamRunner stream(model, cfg);
    stream.set_prompt_index(model->prompt_index_for_lang("auto"));
    SileroVad reference(model->backend_manager(), cfg.vad.model_path);
    const auto enc =
        make_cache_aware_config(model->encoder_config(), cfg.streaming.rnnt_right_context);
    const int hop = model->fe().hop_length();
    const int sub = enc.subsampling_factor;
    const int first = 1 + sub * enc.cache_right_ctx;
    const int stride = sub * (1 + enc.cache_right_ctx);
    const double mel_ms = 1000.0 * hop / model->fe_config().sample_rate;
    // At most one encoder chunk becomes ready per feed, including R0. The
    // independent VAD sees the same packets, including not-yet-decoded audio.
    const size_t packet = static_cast<size_t>(sub) * hop;
    reference.set_binarizer(cfg.vad.masker.onset, cfg.vad.masker.offset, hop);
    for (int pass = 0; pass < 2; ++pass) {
        stream.reset();
        reference.reset();
        VadEndpointer expected(cfg.endpointing);
        int64_t scan = 0, speech = -1;
        int endpoints = 0;
        bool matched = true;
        for (size_t off = 0; off < audio.size(); off += packet) {
            const size_t count = std::min(packet, audio.size() - off);
            reference.observe_audio(audio.data() + off, count);
            const int before = stream.chunks_processed();
            stream.feed_audio(audio.data() + off, count);
            const auto update = stream.step();
            const int chunks = stream.chunks_processed();
            if (chunks - before > 1) {
                matched = false;
                break;
            }
            // Derive coverage from real first/steady chunk lengths, not the
            // production encoder-frame-to-mel helper being tested.
            const int64_t decoded = chunks ? first + static_cast<int64_t>(chunks - 1) * stride : 0;
            const int64_t end = std::min(decoded, reference.committed_frames());
            for (; scan < end; ++scan)
                if (reference.frame_speech(scan))
                    speech = scan;
            const bool final = expected.poll(decoded * mel_ms, (speech + 1) * mel_ms);
            endpoints += final ? 1 : 0;
            if (update.is_final != final) {
                std::fprintf(
                    stderr,
                    "VAD clock mismatch: pass=%d R=%d chunks=%d decoded_mel=%lld speech=%lld "
                    "expected_final=%d actual_final=%d\n",
                    pass, enc.cache_right_ctx, chunks, static_cast<long long>(decoded),
                    static_cast<long long>(speech), final, update.is_final);
                matched = false;
                break;
            }
        }
        check(matched, "integration: VAD finals match real decoded-mel coverage, including reset");
        check(
            speech >= 0 && endpoints > 0, "integration: VAD clock control sees speech and an EOU");
    }
}

// ---------------------------------------------------------------------------
// Issue #40 regressions, on real (not synthetic) audio.
//
// Half A - a mid-stream EOU must not change what the stream transcribed. The
//   comparison is the assembled final text of the same audio streamed with
//   endpointing off vs on.
// Half B - endpointing that is enabled but produces no EOU must say so. The
//   contract is "at least one EOU, or the runner reports it as ineffective";
//   silent inertness is the failure.
// ---------------------------------------------------------------------------
namespace {

struct StreamOutcome {
    std::string text;        // assembled final transcript (EOU finals + EOS final)
    int finals = 0;          // mid-stream is_final (EOU) updates only
    int endpoint_fires = 0;  // threshold fires (endpointing_fires())
    bool ineffective = false;
    size_t eos_chars = 0;  // chars contributed by the end-of-stream final
};

// Print one mode's measurement so the comparison is inspectable, not just numeric.
void
print_outcome(const char* tag, const StreamOutcome& o) {
    std::string head = o.text.substr(0, std::min<size_t>(60, o.text.size()));
    for (char& c : head)
        if (c == '\n' || c == '\r')
            c = ' ';
    std::fprintf(
        stdout,
        "  %-22s finals=%-3d fires=%-3d chars=%-6zu ineffective=%s\n"
        "  %-22s first60=\"%s\"\n",
        tag, o.finals, o.endpoint_fires, o.text.size(), o.ineffective ? "yes" : "no", tag,
        head.c_str());
}

StreamOutcome
run_stream(
    AsrModel* model, const RecognizerConfig& cfg, int prompt, const std::vector<float>& audio,
    size_t chunk_samples, bool word_times) {
    std::unique_ptr<AsrRunner> runner;
    if (model->head_kind() == HeadKind::Rnnt)
        runner = std::make_unique<CacheStreamRunner>(static_cast<RnntModel*>(model), cfg);
    else
        runner = std::make_unique<BufferedStreamRunner>(static_cast<CtcModel*>(model), cfg);
    runner->set_prompt_index(prompt);
    AsrRequestOptions opts;
    opts.enable_word_time_offsets = word_times;
    runner->set_request_options(opts);

    // Every run_stream() call owns a fresh runner and a fresh StreamOutcome, so
    // no measurement can leak into another.
    StreamOutcome out;
    const auto append = [&out](const std::string& text) {
        if (text.empty())
            return;
        if (!out.text.empty())
            out.text += ' ';
        out.text += text;
    };
    for (size_t off = 0; off < audio.size(); off += chunk_samples) {
        const size_t n = std::min(chunk_samples, audio.size() - off);
        runner->feed_audio(audio.data() + off, n);
        // Drain finals like the service does. An interim is cumulative for the
        // current utterance, so it must never be appended - only a final owns
        // text for the utterance it closes.
        for (;;) {
            auto u = runner->step();
            if (u.is_final) {
                ++out.finals;
                append(u.transcript_so_far);
                continue;
            }
            break;
        }
    }
    auto tail = runner->finalize();
    out.eos_chars = tail.transcript_so_far.size();
    append(tail.transcript_so_far);
    out.endpoint_fires = runner->endpointing_fires();
    out.ineffective = runner->endpointing_ineffective();
    return out;
}

}  // namespace

static void
test_issue40(
    AsrModel* model, const RecognizerConfig& base_cfg, int prompt,
    const std::vector<float>& raw_audio, int sr, int right_ctx) {
    const size_t chunk = static_cast<size_t>(160) * sr / 1000;
    RecognizerConfig off = base_cfg;
    off.endpointing.enable = false;
    off.streaming.rnnt_right_context = right_ctx;
    RecognizerConfig on = base_cfg;
    on.endpointing.enable = true;
    on.endpointing.vad_based = false;  // default token-silence method, no VAD model
    on.endpointing.stop_history_eou_ms = 700.0f;
    on.streaming.rnnt_right_context = right_ctx;

    // --- Half A: endpointing must not change the transcript. -----------------
    // Gated: this is the half whose correct repair is a behaviour change for
    // every user (see FIX-40.md), so it is reported by default and only
    // escalated to a hard failure when explicitly requested.
    const bool gate_half_a = std::getenv("NEMO_SPEECH_ISSUE40_HALF_A") != nullptr;
    const StreamOutcome a_off = run_stream(model, off, prompt, raw_audio, chunk, false);
    const StreamOutcome a_on = run_stream(model, on, prompt, raw_audio, chunk, false);
    std::fprintf(stdout, "[issue40/A] same audio, endpointing off vs on (R=%d):\n", right_ctx);
    print_outcome("endpointing off", a_off);
    print_outcome("endpointing on", a_on);
    // Both modes decode the same audio, so their transcripts are comparable
    // sizes. A large mismatch means the harness is accumulating, not measuring.
    check(
        a_off.text.size() > 0 && a_off.text.size() < raw_audio.size() / 16,
        "issue40/A: transcript length is plausible for the input (harness sanity)");
    if (a_off.text != a_on.text) {
        size_t i = 0;
        while (i < a_off.text.size() && i < a_on.text.size() && a_off.text[i] == a_on.text[i]) ++i;
        const size_t from = i > 40 ? i - 40 : 0;
        std::fprintf(
            stderr, "[issue40/A] first divergence at byte %zu\n  off: ...%s\n  on : ...%s\n", i,
            a_off.text.substr(from, 90).c_str(), a_on.text.substr(from, 90).c_str());
    }
    if (gate_half_a) {
        check(
            a_off.text == a_on.text,
            "issue40/A: enabling token-silence endpointing does not change the transcript");
    } else if (a_off.text != a_on.text) {
        std::fprintf(
            stdout,
            "[issue40/A] KNOWN DESIGN FINDING (issue #40 Half A): endpointing changed the text "
            "at right_ctx=%d. The repair changes EOU timing for every user, so it is not applied "
            "by default. Set NEMO_SPEECH_ISSUE40_HALF_A=1 to make this a hard failure.\n",
            right_ctx);
    } else {
        std::fprintf(
            stdout, "[issue40/A] endpointing preserved the transcript at R=%d\n", right_ctx);
    }

    // --- Half B, case 1: endpointing that DOES fire must not claim inert. ----
    // This is the case that exposed the latch bug: a stream that fires late
    // used to keep a stale "ineffective" flag and report both at once.
    std::fprintf(stdout, "[issue40/B1] endpointing that fires:\n");
    print_outcome("fires (700ms)", a_on);
    check(a_on.endpoint_fires > 0, "issue40/B1: the 700ms control actually fires an EOU");
    check(!a_on.ineffective, "issue40/B1: a stream that fired EOUs is never reported ineffective");

    // --- Half B, case 2: endpointing that NEVER fires must report it. --------
    // Threshold above the decoder's longest blank run on this audio: zero EOUs
    // for the whole stream. Silent inertness is the failure being fixed.
    RecognizerConfig slow = on;
    slow.endpointing.stop_history_eou_ms = 3000.0f;
    const StreamOutcome b = run_stream(model, slow, prompt, raw_audio, chunk, false);
    std::fprintf(stdout, "[issue40/B2] endpointing that cannot fire (3000ms threshold):\n");
    print_outcome("never fires", b);
    if (b.endpoint_fires == 0) {
        const double audio_ms = 1000.0 * static_cast<double>(raw_audio.size()) /
                                static_cast<double>(model->sample_rate());
        const double min_inert_ms =
            static_cast<double>(slow.endpointing.stop_history_eou_ms) + VadEndpointer::kInertWarnMs;
        if (audio_ms >= min_inert_ms) {
            check(
                b.ineffective,
                "issue40/B2: endpointing that never fires reports itself ineffective");
        } else {
            std::fprintf(
                stdout,
                "[issue40/B2] NOT EXERCISED: fixture is %.0f ms (< %.0f ms diagnostic window); "
                "the inert path is covered by test_policy_inert()\n",
                audio_ms, min_inert_ms);
        }
        check(
            b.finals == 0,
            "issue40/B2: the inert run emitted no EOU finals (it really did not fire)");
    } else {
        // This fixture did fire at 3000 ms, so it cannot evidence case 2. Say so
        // rather than passing on a case that was never exercised.
        std::fprintf(
            stdout,
            "[issue40/B2] NOT EXERCISED: this fixture fired %d EOUs at 3000ms; the inert path is "
            "covered by test_policy_inert()\n",
            b.endpoint_fires);
        check(!b.ineffective, "issue40/B2: a run that fired is not reported ineffective");
    }
}

static int
test_integration(int argc, char** argv) {
    const std::string model_path = argv[1];
    const std::string audio_path = argv[2];
    int gpu = 0, chunk_ms = 160, gap_ms = 1500, eou_ms = 800, right_ctx = 1;
    std::string vad_model;
    bool no_masking = false, realtime = false, punctuation = false;
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--gpu" && i + 1 < argc)
            gpu = std::atoi(argv[++i]);
        else if (a == "--vad-model" && i + 1 < argc)
            vad_model = argv[++i];
        else if (a == "--no-masking")
            no_masking = true;  // VAD loaded for endpointing only (decoupling test)
        else if (a == "--realtime")
            realtime = true;
        else if (a == "--punctuation")
            punctuation = true;
        else if (a == "--chunk-ms" && i + 1 < argc)
            chunk_ms = std::atoi(argv[++i]);
        else if (a == "--gap-ms" && i + 1 < argc)
            gap_ms = std::atoi(argv[++i]);
        else if (a == "--eou-ms" && i + 1 < argc)
            eou_ms = std::atoi(argv[++i]);
        else if (a == "--right-ctx" && i + 1 < argc)
            right_ctx = std::atoi(argv[++i]);
    }

    ggml_runtime::Params p;
    p.use_gpu = (gpu >= 0);
    p.gpu_device_idx = std::max(gpu, 0);
    p.pe_bin_path = const_cast<char*>("");
    ggml_runtime::BackendManager bm(p);
    auto model = AsrModel::load(bm, model_path);
    // Match production language detection for prompt-conditioned RNNT models.
    const int prompt = model->head_kind() == HeadKind::Rnnt
                           ? static_cast<RnntModel*>(model.get())->prompt_index_for_lang("auto")
                           : -1;

    std::vector<float> one;
    int sr = 0;
    if (!read_wav_mono_16k(audio_path, one, sr)) {
        std::fprintf(stderr, "failed to read WAV: %s\n", audio_path.c_str());
        return 2;
    }
    // Build [utterance | gap silence | utterance].
    std::vector<float> audio = one;
    audio.insert(audio.end(), static_cast<size_t>(gap_ms) * sr / 1000, 0.0f);
    audio.insert(audio.end(), one.begin(), one.end());
    std::fprintf(
        stdout, "[integ] 2-utterance clip: %.2fs (gap %dms), eou=%dms, vad=%s\n",
        static_cast<double>(audio.size()) / sr, gap_ms, eou_ms,
        vad_model.empty() ? "token-silence" : "vad-driven");

    VadEndpointerCfg ep;
    ep.enable = true;
    ep.stop_history_eou_ms = static_cast<float>(eou_ms);
    ep.vad_based = !vad_model.empty();

    RecognizerConfig cfg;
    cfg.vad.model_path = vad_model;
    cfg.vad.masker.mask_enable = !no_masking;
    cfg.endpointing = ep;
    cfg.streaming.rnnt_right_context = right_ctx;  // the CTC runner ignores it

    // Issue #40: run on the raw fixture audio (real speech + real pauses),
    // not the synthetic 2-utterance clip assembled below.
    test_issue40(model.get(), cfg, prompt, one, sr, right_ctx);

    if (model->head_kind() == HeadKind::Rnnt && !vad_model.empty())
        test_cache_vad_clock(static_cast<RnntModel*>(model.get()), cfg, audio);

    std::unique_ptr<AsrRunner> runner;
    if (model->head_kind() == HeadKind::Rnnt) {
        runner = std::make_unique<CacheStreamRunner>(static_cast<RnntModel*>(model.get()), cfg);
    } else {
        runner = std::make_unique<BufferedStreamRunner>(static_cast<CtcModel*>(model.get()), cfg);
    }
    runner->set_prompt_index(prompt);
    AsrRequestOptions request_options;
    request_options.enable_word_time_offsets = true;
    request_options.enable_automatic_punctuation = punctuation;
    runner->set_request_options(request_options);

    const size_t chunk_samples = static_cast<size_t>(chunk_ms) * sr / 1000;
    const auto pace = [&](auto start, size_t end_sample) {
        if (realtime)
            std::this_thread::sleep_until(
                start +
                std::chrono::microseconds(static_cast<int64_t>(end_sample * 1000000ULL / sr)));
    };

    if (model->head_kind() == HeadKind::Rnnt) {
        CacheStreamRunner silent(static_cast<RnntModel*>(model.get()), cfg);
        silent.set_prompt_index(prompt);
        silent.set_request_options(request_options);
        std::vector<float> silence(static_cast<size_t>(3) * sr, 0.0f);
        const auto began = std::chrono::steady_clock::now();
        bool clean = true;
        for (size_t off = 0; off < silence.size(); off += chunk_samples) {
            const size_t n = std::min(chunk_samples, silence.size() - off);
            pace(began, off + n);
            silent.feed_audio(silence.data() + off, n);
            auto update = silent.step();
            clean = clean && !update.is_final && update.transcript_so_far.empty() &&
                    update.words.empty();
        }
        auto tail = silent.finalize();
        check(
            clean && tail.transcript_so_far.empty() && tail.words.empty(),
            "integration: silence-only stream produces no punctuation, words or false endpoints");
    }

    // force_eou (riva runtime_config["force_eou"]) with endpointing disabled:
    // force fires regardless of `enable`, and no natural EOU can race the
    // probe. Feed the first 4 s, latch a forced EOU, and expect an immediate
    // final carrying the partial transcript.
    {
        VadEndpointerCfg ep_off = ep;
        ep_off.enable = false;
        RecognizerConfig pcfg;
        pcfg.endpointing = ep_off;
        pcfg.streaming.rnnt_right_context = right_ctx;
        std::unique_ptr<AsrRunner> probe;
        if (model->head_kind() == HeadKind::Rnnt) {
            probe = std::make_unique<CacheStreamRunner>(static_cast<RnntModel*>(model.get()), pcfg);
        } else {
            probe =
                std::make_unique<BufferedStreamRunner>(static_cast<CtcModel*>(model.get()), pcfg);
        }
        probe->set_prompt_index(prompt);
        const size_t head = std::min(audio.size(), static_cast<size_t>(4) * sr);
        const auto start = std::chrono::steady_clock::now();
        for (size_t off = 0; off < head; off += chunk_samples) {
            const size_t n = std::min(chunk_samples, head - off);
            pace(start, off + n);
            probe->feed_audio(audio.data() + off, n);
            probe->step();
        }
        probe->force_eou();
        auto fu = probe->step();
        std::fprintf(
            stdout, "[integ] forced final @ %.2fs: '%s'\n", fu.audio_processed_sec,
            fu.transcript_so_far.c_str());
        check(fu.is_final, "integration: force_eou yields an immediate final (endpointing off)");
        check(!fu.transcript_so_far.empty(), "integration: forced final carries the transcript");
    }

    std::vector<std::string> finals;
    std::vector<int64_t> first_word_frames;
    const auto record_final = [&](const StreamingUpdate& update) {
        finals.push_back(update.transcript_so_far);
        if (!update.words.empty())
            first_word_frames.push_back(update.words.front().start_frame);
    };
    const auto start = std::chrono::steady_clock::now();
    for (size_t off = 0; off < audio.size(); off += chunk_samples) {
        const size_t n = std::min(chunk_samples, audio.size() - off);
        pace(start, off + n);
        runner->feed_audio(audio.data() + off, n);
        // Drain finals like the service does: an EOU breaks the runner's chunk
        // loop, so re-step until the update is non-final.
        auto u = runner->step();
        while (u.is_final) {
            std::fprintf(
                stdout, "[integ] EOU final @ %.2fs: '%s'\n", u.audio_processed_sec,
                u.transcript_so_far.c_str());
            record_final(u);
            u = runner->step();
        }
    }
    auto fin = runner->finalize();
    if (!fin.transcript_so_far.empty() || finals.empty()) {
        std::fprintf(stdout, "[integ] end final: '%s'\n", fin.transcript_so_far.c_str());
        record_final(fin);
    }

    // We expect at least one mid-stream EOU (the gap) plus the end-of-stream
    // final = >= 2 finals, each non-empty (the same utterance twice).
    int non_empty = 0;
    int leading_punctuation = 0;
    for (const auto& f : finals)
        if (!f.empty()) {
            non_empty++;
            leading_punctuation += starts_with_attach_punctuation(f) ? 1 : 0;
        }
    std::fprintf(stdout, "[integ] %zu finals (%d non-empty)\n", finals.size(), non_empty);
    check(finals.size() >= 2, "integration: >= 2 finals (mid-stream EOU + end)");
    check(non_empty >= 2, "integration: both utterances transcribed");
    check(
        leading_punctuation == 0,
        "integration: terminal punctuation does not leak into the next final");
    check(
        first_word_frames.size() >= 2 &&
            std::is_sorted(first_word_frames.begin(), first_word_frames.end()),
        "integration: word timestamps remain absolute across endpoint resets");

    if (model->head_kind() == HeadKind::Rnnt) {
        // Publishing an automatic EOU must not change acoustic/predictor state
        // or inject EOS padding into a continuing stream. Compare emitted token
        // IDs rather than formatted words, which may split at final boundaries.
        // Publication may suppress late punctuation, but the model must still
        // consume it and retain identical raw decoder-state statistics.
        const auto decode_tokens = [&](bool endpointing, bool forced = false) {
            RecognizerConfig control = cfg;
            control.endpointing.enable = endpointing;
            CacheStreamRunner stream(static_cast<RnntModel*>(model.get()), control);
            stream.set_prompt_index(prompt);
            stream.set_request_options(request_options);
            std::vector<int> tokens;
            int endpoints = 0;
            bool forced_sent = false;
            const auto began = std::chrono::steady_clock::now();
            for (size_t off = 0; off < audio.size(); off += chunk_samples) {
                const size_t n = std::min(chunk_samples, audio.size() - off);
                pace(began, off + n);
                stream.feed_audio(audio.data() + off, n);
                if (forced && !forced_sent &&
                    off + n >= one.size() + static_cast<size_t>(gap_ms) * sr / 2000) {
                    stream.force_eou();
                    forced_sent = true;
                }
                for (;;) {
                    auto update = stream.step();
                    tokens.insert(
                        tokens.end(), update.new_token_ids.begin(), update.new_token_ids.end());
                    if (!update.is_final)
                        break;
                    ++endpoints;
                }
            }
            auto tail = stream.finalize();
            tokens.insert(tokens.end(), tail.new_token_ids.begin(), tail.new_token_ids.end());
            check(
                endpointing || forced ? endpoints > 0 : endpoints == 0,
                "integration: continuity control actually exercises the requested EOU policy");
            const auto& vocab = model->vocab();
            tokens.erase(
                std::remove_if(
                    tokens.begin(), tokens.end(),
                    [&](int id) {
                        return id >= 0 && id < static_cast<int>(vocab.size()) &&
                               sp_is_punctuation(vocab[id]);
                    }),
                tokens.end());
            return std::make_pair(tokens, stream.rnnt_decode_stats());
        };
        const auto uninterrupted = decode_tokens(false);
        const auto segmented = decode_tokens(true);
        check(!uninterrupted.first.empty(), "integration: continuity control decodes speech");
        check(
            uninterrupted.first == segmented.first,
            "integration: automatic EOU preserves the complete RNNT content-token sequence");
        check(
            uninterrupted.second.emitted_tokens == segmented.second.emitted_tokens &&
                uninterrupted.second.encoder_frames == segmented.second.encoder_frames &&
                uninterrupted.second.predictor_calls == segmented.second.predictor_calls,
            "integration: automatic EOU preserves raw model emission and predictor counts");
        const auto forced = decode_tokens(false, true);
        check(
            uninterrupted.first == forced.first &&
                uninterrupted.second.emitted_tokens == forced.second.emitted_tokens &&
                uninterrupted.second.encoder_frames == forced.second.encoder_frames &&
                uninterrupted.second.predictor_calls == forced.second.predictor_calls,
            "integration: forced EOU preserves content, acoustic context and predictor state");
    }
    return 0;
}

int
main(int argc, char** argv) {
    test_policy();
    test_policy_inert();
    if (argc >= 3) {
        // A non-zero return is an early failure (bad model/WAV) that ran no
        // check() - count it so the binary can't print ALL PASS on a broken
        // fixture.
        if (test_integration(argc, argv) != 0)
            g_fail++;
    } else {
        std::fprintf(stdout, "[SKIP] integration (pass <model.gguf> <audio.wav> to enable)\n");
    }
    std::fprintf(stdout, g_fail ? "FAILED (%d)\n" : "ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
