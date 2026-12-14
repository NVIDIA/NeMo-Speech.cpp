// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Regression test for GitHub #107: when multiple long-lived caller threads
// (HTTP workers, ASR encoder/decoder batcher workers) drive ggml_runtime::Session
// on CPU with n_threads > 1, libgomp creates one persistent per-pthread thread
// pool for each distinct caller thread. Once gomp_managed_threads exceeds the
// host CPU count, libgomp permanently switches to its throttled spin count (100)
// and every ggml graph barrier drops into futex_wait.
//
// All CPU graph compute for a BackendManager must execute on a single persistent
// compute thread so libgomp allocates at most one thread pool regardless of how
// many caller threads invoke Session::run().
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "runtime.h"

namespace {

constexpr int64_t kDim = 128;

class MatMulModule final : public ggml_runtime::Module {
   public:
    void define_tensors(ggml_runtime::Session*) override {}
    void set_data(ggml_runtime::Session*) override {}

    ggml_runtime::TensorBag build_graph(
        ggml_runtime::Session*, ggml_runtime::TensorBag input,
        ggml_runtime::TensorContainer* tc) override {
        auto w = input.get_tensor(0);
        auto x = input.get_tensor(1);
        ggml_context* ctx = tc->get_ctx_of_buffer_type(w.buft).ctx;
        ggml_tensor* y = ggml_mul_mat(ctx, w.tensor, x.tensor);
        ggml_runtime::TensorBag out;
        out.add_tensor(ggml_runtime::ggml_bf_tensor(y, w.buft));
        return out;
    }
};

#if defined(__linux__)
int
read_process_thread_count() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("Threads:", 0) == 0) {
            return std::stoi(line.substr(8));
        }
    }
    return -1;
}
#endif

}  // namespace

int
main() {
    ggml_runtime::Params params;
    params.use_gpu = false;
    params.n_threads = 4;

    ggml_runtime::BackendManager bm(params);
    MatMulModule module;
    ggml_runtime::Session session(bm, &module, nullptr);
    session.setup();

    std::vector<float> w(kDim * kDim, 0.0f);
    for (int64_t i = 0; i < kDim; ++i) {
        w[static_cast<size_t>(i * kDim + i)] = 2.0f;  // 2 * I
    }
    std::vector<float> x(kDim * 8);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>(i % 17) * 0.25f;
    }

    auto run_once = [&]() -> bool {
        std::vector<ggml_runtime::Session::Input> inputs = {
            {"w", GGML_TYPE_F32, w.data(), {kDim, kDim}},
            {"x", GGML_TYPE_F32, x.data(), {kDim, 8}},
        };
        std::vector<float> y(x.size(), 0.0f);
        std::vector<ggml_runtime::Session::Output> outputs(1);
        outputs[0].index = 0;
        outputs[0].host_buffer = y.data();
        outputs[0].nbytes = y.size() * sizeof(float);
        session.run(inputs, outputs);
        for (size_t i = 0; i < x.size(); ++i) {
            if (std::fabs(y[i] - 2.0f * x[i]) > 1e-4f) {
                std::fprintf(
                    stderr, "mismatch at %zu: got=%f want=%f shape=[%lld,%lld]\n", i, y[i],
                    2.0f * x[i], static_cast<long long>(outputs[0].out_shape[0]),
                    static_cast<long long>(outputs[0].out_shape[1]));
                return false;
            }
        }
        return true;
    };

    if (!run_once()) {
        std::fprintf(stderr, "FAIL: warmup output mismatch\n");
        return 1;
    }

    // Re-entrancy safety: calling run_on_cpu_compute_thread() from inside the
    // CPU compute worker thread must execute inline rather than deadlocking.
    bool reentrant_ran = false;
    bm.run_on_cpu_compute_thread(
        [&]() { bm.run_on_cpu_compute_thread([&]() { reentrant_ran = true; }); });
    if (!reentrant_ran) {
        std::fprintf(stderr, "FAIL: re-entrant run_on_cpu_compute_thread did not execute\n");
        return 1;
    }

#if defined(__linux__)
    const int threads_after_warmup = read_process_thread_count();
    if (threads_after_warmup <= 0) {
        std::fprintf(stderr, "FAIL: could not read /proc/self/status Threads\n");
        return 1;
    }
#endif

    // Keep 8 distinct caller threads alive simultaneously after each runs
    // Session::run(), mirroring long-lived HTTP + ASR batcher worker pools.
    constexpr int kCallers = 8;
    std::mutex mu;
    std::condition_variable done_cv;
    std::condition_variable release_cv;
    int completed = 0;
    bool release = false;
    std::atomic<bool> all_ok{true};

    std::vector<std::thread> callers;
    callers.reserve(kCallers);
    for (int i = 0; i < kCallers; ++i) {
        callers.emplace_back([&]() {
            for (int iter = 0; iter < 3; ++iter) {
                if (!run_once()) {
                    all_ok.store(false);
                }
            }
            std::unique_lock<std::mutex> lock(mu);
            ++completed;
            done_cv.notify_one();
            release_cv.wait(lock, [&]() { return release; });
        });
    }

    {
        std::unique_lock<std::mutex> lock(mu);
        done_cv.wait(lock, [&]() { return completed == kCallers; });
    }

#if defined(__linux__)
    const int threads_with_callers = read_process_thread_count();
    const int extra_threads = threads_with_callers - (threads_after_warmup + kCallers);
    std::fprintf(
        stderr, "threads_after_warmup=%d callers=%d threads_with_callers=%d extra_threads=%d\n",
        threads_after_warmup, kCallers, threads_with_callers, extra_threads);
#endif

    {
        std::lock_guard<std::mutex> lock(mu);
        release = true;
    }
    release_cv.notify_all();
    for (auto& t : callers) {
        t.join();
    }

    if (!all_ok.load()) {
        std::fprintf(stderr, "FAIL: numerical mismatch in concurrent Session::run\n");
        return 1;
    }

#if defined(__linux__)
    // With a single persistent CPU compute thread, 8 distinct caller threads
    // must not create any additional OpenMP/ggml worker thread pools.
    if (extra_threads > 1) {
        std::fprintf(
            stderr, "FAIL: %d caller threads spawned %d extra runtime threads (expected <= 1)\n",
            kCallers, extra_threads);
        return 1;
    }
#endif

    return 0;
}
