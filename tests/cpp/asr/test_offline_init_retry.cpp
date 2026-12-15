// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A failed lazy offline-ASR initialisation must leave the model retryable (never a crash).
//
// ensure_offline_path() used to assign the Session into the member and only then call
// setup(), which throws when a device allocation fails. Readiness was "session_ is set",
// so the next request returned early from a half-built path and dereferenced a still-null
// OfflineEncoderBatcher -> SIGSEGV that takes the whole server down.
//
// This test injects exactly that failure. It interposes ggml_backend_buft_alloc_buffer,
// the single entry point Session::setup() reaches for its weight buffers, and fails the
// next allocation above a threshold. Then it drives the public offline inference path and
// requires that
//   1. the failing call throws a normal error (the OOM is not swallowed),
//   2. the very next call works (the retry rebuilt the path),
//   3. fail/fail/fail then succeed also works (a repeated failure leaves no bad state).
//
// No production hook is needed: on ELF, a definition in the executable wins over the one
// in libggml-base.so for every caller going through the PLT, so nothing in the shipped
// library changes and nothing has to be compiled out of release builds. Elsewhere, and
// without a model path, the test skips itself (exit 77).
//
// Usage: test_offline_init_retry <rnnt-or-tdt.gguf> [--gpu N] [--mb-threshold M]

#include <dlfcn.h>
#include <ggml-backend.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "fe.h"
#include "model.h"
#include "runtime.h"

using namespace nemo_speech::asr;

namespace {

#if defined(__ELF__)
constexpr bool kHookSupported = true;
#else
constexpr bool kHookSupported = false;
#endif

constexpr int kSkip = 77;

// Fault window. Inert until arm_fault(), so loading the streaming weights is unaffected.
std::atomic<int> g_fail_remaining{0};
std::atomic<size_t> g_min_bytes{0};
std::atomic<int> g_injected{0};

void
arm_fault(int count, size_t min_bytes) {
    g_injected.store(0);
    g_min_bytes.store(min_bytes);
    g_fail_remaining.store(count);
}

void
disarm_fault() {
    g_fail_remaining.store(0);
}

int
fail_reason(const char* what) {
    std::fprintf(stderr, "[FAIL] %s\n", what);
    return 3;
}

}  // namespace

// Interposed ahead of libggml-base.so's definition (the executable comes first in the
// global lookup scope). Forwards to the real allocator unless a fault is armed.
extern "C" ggml_backend_buffer_t
ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    using AllocFn = ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, size_t);
    static AllocFn real = [] {
        auto* fn = reinterpret_cast<AllocFn>(dlsym(RTLD_NEXT, "ggml_backend_buft_alloc_buffer"));
        if (fn == nullptr) {
            std::fprintf(stderr, "[FAIL] cannot resolve the real ggml_backend_buft_alloc_buffer\n");
            std::abort();
        }
        return fn;
    }();

    if (size >= g_min_bytes.load() && g_fail_remaining.load() > 0) {
        int remaining = g_fail_remaining.load();
        if (g_fail_remaining.compare_exchange_strong(remaining, remaining - 1)) {
            g_injected.fetch_add(1);
            std::fprintf(
                stderr, "[fault] injected allocation failure: buft=%s size=%zu\n",
                ggml_backend_buft_name(buft), size);
            return nullptr;
        }
    }
    return real(buft, size);
}

namespace {

struct CallResult {
    bool threw = false;
    std::string what;
    bool ok = false;
};

CallResult
run_offline_once(RnntModel& model, const std::vector<float>& audio, int prompt_index) {
    CallResult r;
    std::vector<float> enc;
    int T = 0;
    try {
        model.infer_offline(audio.data(), audio.size(), enc, T, prompt_index);
        r.ok = T > 0 && enc.size() == static_cast<size_t>(T) * model.rnnt_config().joint_dim;
    }
    catch (const std::exception& e) {
        r.threw = true;
        r.what = e.what();
    }
    return r;
}

}  // namespace

int
main(int argc, char** argv) {
    if (!kHookSupported) {
        std::fprintf(stderr, "[skip] allocation interposition needs an ELF platform\n");
        return kSkip;
    }
    std::string model_path;
    int first_flag = 1;
    if (argc >= 2 && argv[1][0] != '\0' && std::strncmp(argv[1], "--", 2) != 0) {
        model_path = argv[1];
        first_flag = 2;
    } else if (const char* env = std::getenv("NEMO_SPEECH_TEST_RNNT_OFFLINE_MODEL");
               env != nullptr && env[0] != '\0') {
        model_path = env;
    }
    if (model_path.empty()) {
        std::fprintf(
            stderr,
            "[skip] no model: set NEMO_SPEECH_TEST_RNNT_OFFLINE_MODEL, or pass a transducer "
            "GGUF as argv[1]\n");
        return kSkip;
    }
    int gpu = -1;
    size_t min_bytes = 16u * 1024u * 1024u;
    for (int i = first_flag; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--gpu" && i + 1 < argc)
            gpu = std::atoi(argv[++i]);
        else if (arg == "--mb-threshold" && i + 1 < argc)
            min_bytes = static_cast<size_t>(std::atol(argv[++i])) * 1024u * 1024u;
    }

    ggml_runtime::Params params;
    params.use_gpu = gpu >= 0;
    params.gpu_device_idx = gpu < 0 ? 0 : gpu;
    params.pe_bin_path = const_cast<char*>("");
    ggml_runtime::BackendManager backend(params);
    BatchingConfig batching;
    batching.enabled = true;
    batching.max_batch_size = 4;
    batching.max_queue_delay_us = 20000;
    batching.state_arena_slots = 8;

    auto load_model = [&]() -> std::unique_ptr<AsrModel> {
        auto base = AsrModel::load(backend, model_path, batching);
        if (base->head_kind() == HeadKind::Ctc) {
            std::fprintf(stderr, "[FAIL] expected a transducer model\n");
            std::exit(2);
        }
        return base;
    };

    std::vector<float> audio;
    int prompt = -1;
    {
        // Streaming weights load here; the offline encoder stays unbuilt, which is what
        // makes the first offline call the one that initialises it.
        auto base = load_model();
        auto& model = static_cast<RnntModel&>(*base);
        prompt = model.prompt_index_for_lang("");
        const int sr = model.sample_rate();
        audio.resize(static_cast<size_t>(sr) * 3);
        for (size_t i = 0; i < audio.size(); ++i) {
            audio[i] = 0.05f * std::sin(0.02f * static_cast<float>(i));
        }

        // 1. arm, then the first offline request fails its initialisation.
        arm_fault(1, min_bytes);
        auto first = run_offline_once(model, audio, prompt);
        disarm_fault();

        if (g_injected.load() == 0) {
            return fail_reason(
                "no allocation was injected: the threshold is above every allocation this "
                "path makes, so the regression was not exercised");
        }
        if (!first.threw) {
            return fail_reason("a failed offline initialisation did not surface as an error");
        }
        std::fprintf(stderr, "[ok] first request threw: %s\n", first.what.c_str());

        // 2. The retry must rebuild the path rather than trust half-built state. On the
        //    unfixed tree this dereferences a null batcher and SIGSEGVs right here.
        auto second = run_offline_once(model, audio, prompt);
        if (second.threw) {
            std::fprintf(
                stderr, "[FAIL] retry threw instead of recovering: %s\n", second.what.c_str());
            return fail_reason("the offline path did not recover after a failed initialisation");
        }
        if (!second.ok) {
            return fail_reason("retry returned an empty or garbled encoder output");
        }
        std::fprintf(stderr, "[ok] retry after one failure produced encoder output\n");

        // 5. Graph-allocation OOM inside Session::run_impl: the offline Session is
        //    already set up (3 s succeeded above). Running a longer utterance forces
        //    ggml_backend_sched_alloc_graph() to grow its compute buffer. Failing that
        //    allocation must leave the Session retryable rather than leaving
        //    sched->galloc corrupted (-> SIGSEGV on the next run).
        std::vector<float> longer_audio(static_cast<size_t>(sr) * 8);
        for (size_t i = 0; i < longer_audio.size(); ++i) {
            longer_audio[i] = 0.05f * std::sin(0.02f * static_cast<float>(i));
        }
        arm_fault(10, min_bytes);
        auto oom_run = run_offline_once(model, longer_audio, prompt);
        disarm_fault();

        if (g_injected.load() == 0) {
            return fail_reason("no allocation was injected for Session::run_impl graph-alloc OOM");
        }
        if (!oom_run.threw) {
            return fail_reason("a failed graph allocation did not surface as an error");
        }
        std::fprintf(stderr, "[ok] graph-alloc OOM threw: %s\n", oom_run.what.c_str());

        auto after_oom = run_offline_once(model, longer_audio, prompt);
        if (after_oom.threw) {
            std::fprintf(
                stderr, "[FAIL] retry after graph-alloc OOM threw: %s\n", after_oom.what.c_str());
            return fail_reason("Session did not recover after graph-alloc OOM");
        }
        if (!after_oom.ok) {
            return fail_reason("retry after graph-alloc OOM returned empty output");
        }
        auto replay_cached = run_offline_once(model, audio, prompt);
        if (replay_cached.threw || !replay_cached.ok) {
            return fail_reason("previously cached shape failed after graph-alloc OOM recovery");
        }
        std::fprintf(stderr, "[ok] retry after graph-alloc OOM produced encoder output\n");
    }

    // 3. Repeated failure: fail, fail, fail, then succeed, on a fresh model instance so
    //    the offline path is lazily built again.
    {
        auto base = load_model();
        auto& model = static_cast<RnntModel&>(*base);
        arm_fault(3, min_bytes);
        for (int attempt = 0; attempt < 3; ++attempt) {
            auto r = run_offline_once(model, audio, prompt);
            if (!r.threw) {
                return fail_reason("a failed offline initialisation did not surface as an error");
            }
            std::fprintf(stderr, "[ok] failure %d surfaced: %s\n", attempt + 1, r.what.c_str());
        }
        disarm_fault();
        if (g_injected.load() != 3) {
            return fail_reason("expected exactly three injected allocation failures");
        }
        auto recovered = run_offline_once(model, audio, prompt);
        if (recovered.threw) {
            std::fprintf(
                stderr, "[FAIL] recovery after three failures threw: %s\n", recovered.what.c_str());
            return fail_reason("the offline path did not recover after repeated failures");
        }
        if (!recovered.ok) {
            return fail_reason("recovery after three failures returned empty output");
        }
        std::fprintf(stderr, "[ok] fail/fail/fail then succeed produced encoder output\n");
    }

    // 4. Sibling cache-aware streaming encoder lazy init: a failed allocation in
    //    CacheAwareEncoder::ensure_session() must leave make_cache_state() retryable
    //    instead of leaving session_ non-null with empty slots_used_ (-> SIGSEGV).
    {
        auto base = load_model();
        auto& model = static_cast<RnntModel&>(*base);
        if (model.supports_cache_streaming()) {
            arm_fault(1, min_bytes);
            bool threw = false;
            std::string what;
            try {
                auto state = model.make_cache_state();
                (void)state;
            }
            catch (const std::exception& e) {
                threw = true;
                what = e.what();
            }
            disarm_fault();

            if (g_injected.load() == 0) {
                return fail_reason("no allocation was injected for cache-aware encoder init");
            }
            if (!threw) {
                return fail_reason(
                    "a failed cache-aware encoder initialisation did not surface as an error");
            }
            std::fprintf(stderr, "[ok] first make_cache_state threw: %s\n", what.c_str());

            try {
                auto state = model.make_cache_state();
                if (!state.valid()) {
                    return fail_reason("retry make_cache_state returned an invalid state");
                }
            }
            catch (const std::exception& e) {
                std::fprintf(
                    stderr, "[FAIL] retry make_cache_state threw instead of recovering: %s\n",
                    e.what());
                return fail_reason(
                    "cache-aware encoder did not recover after a failed initialisation");
            }
            std::fprintf(stderr, "[ok] retry make_cache_state succeeded after failure\n");
        }
    }

    std::fprintf(stderr, "[PASS] offline initialisation is retryable after allocation failure\n");
    return 0;
}
