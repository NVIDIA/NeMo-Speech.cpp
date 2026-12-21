// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// End-to-end Phonon runtime test on the CPU backend: voice lookup, tokenizer ids against Hugging
// Face `tokenizers`, chunk planning, and seeded synthesis (repeatable, finite, non-silent, whole
// frames; temperature 0 is noise-free and so independent of the seed).
//
// Needs a Phonon GGUF: set NEMO_SPEECH_TEST_PHONON_GGUF (e.g. phonon-31m-en.q8_0.gguf) or pass the
// path as the first argument. Exits 77 (skipped) without one.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "tts/phonon/model.h"
#include "tts/phonon/runtime.h"
#include "tts/phonon/text.h"

namespace {

namespace phonon = nemo_speech::tts::phonon;

int failures = 0;

void
expect(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    } else {
        std::printf("ok: %s\n", what.c_str());
    }
}

std::string
ids_str(const std::vector<int32_t>& ids) {
    std::string s = "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        s += (i ? ", " : "") + std::to_string(ids[i]);
    }
    return s + "]";
}

std::string
join(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& x : v) {
        s += (s.empty() ? "" : ",") + x;
    }
    return s;
}

struct Run {
    std::vector<float> pcm;
    phonon::PhononSynthesisStats stats;
    std::vector<float> frames;  // per frame: latent [ldim] then the EOS logit
    int frame_callbacks = 0;
    bool latents_finite = true;
};

Run
synthesize(
    phonon::PhononRuntime& rt, const std::string& text, const std::string& voice, float temperature,
    uint64_t seed) {
    Run run;
    phonon::PhononSynthesisOptions opts;
    opts.voice = voice;
    opts.language = "en";
    opts.temperature = temperature;
    opts.seed = seed;
    const int ldim = rt.model().hparams().ldim;
    run.stats = rt.synthesize(
        text, opts,
        [&](const float* pcm, size_t n) {
            run.pcm.insert(run.pcm.end(), pcm, pcm + n);
            return true;
        },
        [&](int, int, const float* latent, float eos) {
            ++run.frame_callbacks;
            run.frames.insert(run.frames.end(), latent, latent + ldim);
            run.frames.push_back(eos);
            for (int i = 0; i < ldim; ++i) {
                run.latents_finite = run.latents_finite && std::isfinite(latent[i]);
            }
            run.latents_finite = run.latents_finite && std::isfinite(eos);
        });
    return run;
}

bool
same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

float
max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size())
        return INFINITY;
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            return INFINITY;  // std::max would ignore a NaN difference
        d = std::max(d, std::fabs(a[i] - b[i]));
    }
    return d;
}

// The flow LM is bit-exact for a given seed. The codec worker decodes whatever frames are queued
// (a timing-dependent batch partition); with f16/q8_0 Mimi weights the CPU decode is
// batch-invariant, so the PCM is bit-identical too, but ggml's f32 CPU GEMM rounds differently
// for different batch widths (~1e-7 differences), so f32 Mimi gets a tolerance.
void
expect_same_audio(const Run& x, const Run& y, bool exact_pcm, const std::string& what) {
    expect(same_bits(x.frames, y.frames), what + ": identical latents and EOS logits");
    if (exact_pcm) {
        expect(same_bits(x.pcm, y.pcm), what + ": identical PCM");
    } else {
        const float d = max_abs_diff(x.pcm, y.pcm);
        expect(
            d <= 1e-5f,
            what + ": PCM equal within 1e-5 (f32 Mimi; max diff " + std::to_string(d) + ")");
    }
}

}  // namespace

int
main(int argc, char** argv) {
    const char* env = std::getenv("NEMO_SPEECH_TEST_PHONON_GGUF");
    const std::string path = argc > 1 ? argv[1] : (env ? env : "");
    if (path.empty()) {
        std::printf("SKIP: set NEMO_SPEECH_TEST_PHONON_GGUF to a Phonon GGUF\n");
        return 77;
    }
    if (!std::ifstream(path).good()) {
        std::printf("SKIP: %s does not exist\n", path.c_str());
        return 77;
    }
    expect(phonon::is_phonon_gguf(path), "is_phonon_gguf(" + path + ")");

    phonon::PhononRuntimeConfig cfg;
    cfg.model_path = path;
    cfg.use_gpu = false;
    cfg.flow_threads = 4;
    cfg.codec_threads = 4;
    phonon::PhononRuntime rt(cfg);

    const int frame_samples = rt.model().hparams().frame_samples();
    expect(rt.sample_rate() == 24000, "sample rate 24000");
    expect(std::fabs(rt.frame_rate() - 12.5) < 1e-9, "frame rate 12.5");
    expect(frame_samples == 1920, "1920 samples per frame");
    expect(!rt.voice_names().empty(), "model has voices");

    // ---- voices ----
    const std::vector<std::string>& langs = rt.languages();
    const bool english = !langs.empty() && langs.front() == "en";
    std::string voice = rt.default_voice();
    const phonon::Model& model = rt.model();
    if (!model.voice_prompt()) {
        // A voice-table checkpoint (phonon-4.5m-en-9voices): every voice is an input bias with no
        // prompt, named after the catalog or by its voice id, and found by its table value too.
        const std::vector<std::string>& names = rt.voice_names();
        const std::vector<std::string>& ids = model.voice_ids();
        expect(ids.size() == names.size(), "every table voice has its table value");
        bool lookup = ids.size() == names.size(), no_prompt = true;
        for (size_t i = 0; lookup && i < names.size(); ++i) {
            const int v = (int)i;
            lookup = rt.find_voice(names[i]) == v && rt.find_voice(ids[i]) == v &&
                     rt.find_voice(ids[i].substr(0, ids[i].find('.'))) == v;
            no_prompt = no_prompt && model.voice_frames(v) == 0 &&
                        model.voice_condition(v).size() == (size_t)model.hparams().d_model;
        }
        expect(lookup, "table voices resolve by name, table value and voice id");
        expect(no_prompt, "table voices have no prompt frames and one input bias each");
        expect(rt.default_voice() == names.front(), "the table's default voice is the default");
        if (names.size() > 1)
            voice = names[1];  // exercise a voice other than the one folded into lm.input.b
    } else if (english) {
        const int bare = rt.find_voice("Easton");
        const int full = rt.find_voice("en_us_Easton");
        expect(bare >= 0 && bare == full, "\"Easton\" and \"en_us_Easton\" resolve to one voice");
        expect(rt.find_voice("easton") == bare, "voice lookup ignores case");
        voice = "Easton";
    }
    expect(rt.find_voice("No Such Voice") < 0, "unknown voice is not found");
    try {
        synthesize(rt, "Hi.", "No Such Voice", 0.3f, 1);
        expect(false, "unknown voice throws");
    }
    catch (const std::invalid_argument& e) {
        const std::string msg = e.what();
        const std::string listed = rt.voice_names().back();
        expect(
            msg.find("No Such Voice") != std::string::npos && msg.find(listed) != std::string::npos,
            "unknown voice error names the voice and lists the known voices");
    }

    // ---- tokenizer: ids from HF tokenizers on each checkpoint's tokenizer.json ----
    // Keyed by the GGUF's phonon.languages list; phonon-31m-en and phonon-40m-en share one.
    const std::map<std::string, std::vector<int32_t>> hello_ids = {
        {"en", {3248, 956, 663}},
        {"de", {987, 1142, 846, 771, 758, 1675, 662}},
        {"es", {1703, 1537, 660, 2514, 688, 1903, 665}},
        {"fr", {1164, 791, 687, 2546, 663}},
        {"pt", {2062, 753, 782, 660, 2291, 678, 1825, 663}},
        {"en,fr,de,pt,es", {1164, 791, 687, 2546, 663}},
    };
    const std::map<std::string, std::vector<int32_t>> mixed_ids = {
        {"en", {1463, 961, 1053, 660, 634, 555, 569, 634, 560,  576,
                1280, 599, 579,  717, 661, 660, 924, 769, 1240, 1367}},
    };
    const phonon::UnigramTokenizer& tok = rt.model().tokenizer();
    const std::string key = join(langs);
    const auto hello = hello_ids.find(key);
    if (hello != hello_ids.end()) {
        const std::vector<int32_t> got = tok.encode("Hello world.");
        expect(
            got == hello->second,
            "encode(\"Hello world.\") = " + ids_str(got) + ", HF " + ids_str(hello->second));
        expect(
            tok.decode(got, 0, got.size()) == "Hello world.", "decode(encode(\"Hello world.\"))");
    } else {
        std::printf(
            "note: no reference ids for languages [%s]; tokenizer id check skipped\n", key.c_str());
    }
    const auto mixed = mixed_ids.find(key);
    if (mixed != mixed_ids.end()) {
        const std::string text = "Caf\xC3\xA9 \xE6\x97\xA5\xE6\x9C\xAC na\xC3\xAFve, 42%!";
        const std::vector<int32_t> got = tok.encode(text);
        expect(
            got == mixed->second,
            "byte-fallback encode = " + ids_str(got) + ", HF " + ids_str(mixed->second));
        expect(tok.decode(got, 0, got.size()) == text, "byte-fallback decode round trip");
    }

    // ---- planning ----
    const std::vector<phonon::ChunkPlan> plan = rt.plan("hello world", "en");
    expect(plan.size() == 1, "short text plans one chunk");
    if (plan.size() == 1) {
        const auto [prepared, after] = phonon::prepare_text_prompt(plan[0].text);
        expect(prepared == "Hello world.", "chunk text prepares to \"Hello world.\"");
        expect(plan[0].tokens == tok.encode(prepared), "chunk tokens encode the prepared text");
        expect(plan[0].frames_after_eos == 3 && after == 3, "short chunk keeps 3 frames after EOS");
        expect(
            plan[0].frame_budget == phonon::frame_budget(plan[0].tokens.size(), 12.5),
            "chunk frame budget");
    }
    std::string long_text;
    for (int i = 0; i < 12; ++i) {
        long_text +=
            "This is sentence number " + std::to_string(i + 1) + " of a fairly long paragraph. ";
    }
    const std::vector<phonon::ChunkPlan> long_plan = rt.plan(long_text, "en");
    bool within = long_plan.size() > 1;
    for (const phonon::ChunkPlan& c : long_plan) {
        within = within && !c.tokens.empty() && c.tokens.size() <= phonon::kMaxFitTokens;
    }
    expect(
        within, "long text splits into " + std::to_string(long_plan.size()) +
                    " chunks within the token limit");

    // ---- synthesis ----
    const std::string text = "The quick brown fox jumps over the lazy dog.";
    const Run a = synthesize(rt, text, voice, 0.3f, 1234);
    const Run b = synthesize(rt, text, voice, 0.3f, 1234);
    std::printf(
        "synthesized %zu samples (%d frames, %.2f s audio) in %.0f ms\n", a.pcm.size(),
        a.stats.frames, a.stats.audio_seconds, a.stats.total_ms);
    expect(!a.pcm.empty(), "synthesis produced audio");
    expect(a.pcm.size() % (size_t)frame_samples == 0, "PCM length is a whole number of frames");
    expect(a.stats.samples == a.pcm.size(), "stats.samples matches the PCM delivered");
    expect(
        a.frame_callbacks == a.stats.frames && a.stats.frames > 0,
        "one frame callback per generated frame");
    expect(a.latents_finite, "latents and EOS logits are finite");
    bool finite = true;
    double energy = 0.0;
    float peak = 0.0f;
    for (float s : a.pcm) {
        finite = finite && std::isfinite(s);
        energy += (double)s * s;
        peak = std::max(peak, std::fabs(s));
    }
    const double rms = a.pcm.empty() ? 0.0 : std::sqrt(energy / a.pcm.size());
    std::printf("rms %.4f peak %.4f\n", rms, peak);
    expect(finite, "PCM is finite");
    expect(rms > 1e-3 && peak > 1e-2, "PCM is not silent");
    const bool exact_pcm = rt.model().weights().mm_tf.empty() ||
                           rt.model().weights().mm_tf[0].qkv->type != GGML_TYPE_F32;
    expect_same_audio(a, b, exact_pcm, "same seed");

    const Run c = synthesize(rt, text, voice, 0.3f, 99);
    expect(!same_bits(a.frames, c.frames), "a different seed gives different latents");

    const Run z1 = synthesize(rt, text, voice, 0.0f, 1);
    const Run z2 = synthesize(rt, text, voice, 0.0f, 2);
    expect(
        !z1.pcm.empty() && z1.pcm.size() % (size_t)frame_samples == 0,
        "temperature 0 produces whole frames");
    expect_same_audio(z1, z2, exact_pcm, "temperature 0 with different seeds");
    if (!model.voice_prompt() && voice != rt.default_voice()) {
        // The voice is only the input bias: at temperature 0 it alone changes the latents.
        const Run d = synthesize(rt, text, rt.default_voice(), 0.0f, 1);
        expect(!same_bits(z1.frames, d.frames), "another table voice gives different latents");
    }

    std::printf("%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
