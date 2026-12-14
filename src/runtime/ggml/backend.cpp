// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from parakeet.cpp:
// Copyright (c) 2025 Jason Ni
// Licensed under the MIT License. See THIRD_PARTY_NOTICES.md.
#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <thread>

#include "model_logging.h"
#include "runtime.h"

namespace ggml_runtime {

namespace {
void
set_environment_default(const char* name, const char* value) {
    if (std::getenv(name) != nullptr) {
        return;
    }
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
}
}  // namespace

void
keep_cuda_graphs_resident() {
    set_environment_default("GGML_CUDA_GRAPH_EVICT_AFTER_MS", "0");
}

void
keep_skinny_q8_weights_separate() {
    set_environment_default("GGML_SKINNY_Q8_INPLACE", "0");
}

BackendManager::BackendManager(Params params) {
    nemo_speech::common::ensure_ggml_logging();
    this->params = params;
    init_backends();
}

BackendManager::BackendManager(Params params, ggml_backend_t borrowed_gpu_backend) {
    this->params = params;
    borrowed_gpu_backend_ = borrowed_gpu_backend;
    init_backends();
}


void
BackendManager::init_backends() {
#if defined(GGML_USE_VULKAN)
    // Graph optimization is incompatible with in-place persistent cache tensors.
    // Vulkan reads this setting during device initialization.
    set_environment_default("GGML_VK_DISABLE_GRAPH_OPTIMIZE", "1");
#endif  // GGML_USE_VULKAN

    ggml_time_init();

    // Initialize ggml's process-wide f16 conversion tables.
    {
        struct ggml_init_params params = {0, NULL, false};
        struct ggml_context* ctx = ggml_init(params);
        ggml_free(ctx);
    }

    auto dev_count = ggml_backend_dev_count();
    GGMLF_LOG_INFO("Found %zu devices.\n", dev_count);

    ggml_backend_dev_t dev = nullptr;
    if (borrowed_gpu_backend_ != nullptr) {
        dev = ggml_backend_get_device(borrowed_gpu_backend_);
        const auto dev_type = dev ? ggml_backend_dev_type(dev) : GGML_BACKEND_DEVICE_TYPE_CPU;
        if (dev == nullptr || (dev_type != GGML_BACKEND_DEVICE_TYPE_GPU &&
                               dev_type != GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            throw std::runtime_error("borrowed GPU backend is not a GPU device");
        }
        auto* buft = ggml_backend_dev_buffer_type(dev);
        if (buft) {
            buft_list.emplace_back(dev, buft);
        }
        gpu_backend = borrowed_gpu_backend_;
        GGMLF_LOG_INFO("Using borrowed GPU backend: %s\n", ggml_backend_name(gpu_backend));
    } else if (params.use_gpu) {
        int idx = 0;
        for (int i = 0; i < dev_count; i++) {
            ggml_backend_dev_t dev_cur = ggml_backend_dev_get(i);
            GGMLF_LOG_INFO("Device %d: %s\n", i, ggml_backend_dev_name(dev_cur));
            const auto dev_type = ggml_backend_dev_type(dev_cur);
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU ||
                dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                // Register buffer types only for the selected device.
                if (idx == params.gpu_device_idx) {
                    dev = dev_cur;
                    auto* buft = ggml_backend_dev_buffer_type(dev);
                    if (buft) {
                        buft_list.emplace_back(dev, buft);
                    }
                }

                if (++idx > params.gpu_device_idx) {
                    break;
                }
            }
        }
        if (dev == nullptr) {
            throw std::runtime_error(
                "use_gpu=true but no matching GPU device found (gpu_device_idx=" +
                std::to_string(params.gpu_device_idx) + ")");
        }
        GGMLF_LOG_INFO("Using GPU backend: %s\n", ggml_backend_dev_name(dev));
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (backend == nullptr) {
            throw std::runtime_error(
                std::string("use_gpu=true but ggml_backend_dev_init failed for ") +
                ggml_backend_dev_name(dev));
        }
        gpu_backend = backend;
        backends.emplace_back(backend);
    }

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            GGMLF_LOG_INFO("Using %s backend\n", ggml_backend_dev_name(dev));
            ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
            if (!backend) {
                GGMLF_LOG_INFO("failed to initialize %s backend\n", ggml_backend_dev_name(dev));
                continue;
            }
            backends.emplace_back(backend);
        }
    }

    ggml_backend_t backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (backend_cpu == nullptr) {
        throw std::runtime_error("failed to initialize CPU backend");
    }
    GGMLF_LOG_INFO("Using CPU backend\n");
    backends.emplace_back(backend_cpu);

    auto* cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto* cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(
        cpu_reg, "ggml_backend_dev_get_extra_bufts");
    if (get_extra_bufts_fn) {
        ggml_backend_buffer_type_t* extra_bufts = get_extra_bufts_fn(cpu_dev);
        while (extra_bufts && *extra_bufts) {
            buft_list.emplace_back(cpu_dev, *extra_bufts);
            ++extra_bufts;
        }
    }
    buft_list.emplace_back(cpu_dev, ggml_backend_cpu_buffer_type());

    for (const auto& buft : buft_list) {
        ggml_backend_dev_t dev = buft.first;
        ggml_backend_buffer_type_t buft_type = buft.second;
        GGMLF_LOG_INFO("Buffer type: %s\n", ggml_backend_buft_name(buft_type));
    }
}

std::vector<ggml_backend_t>
BackendManager::get_backends() {
    std::vector<ggml_backend_t> handles;
    handles.reserve(backends.size() + (borrowed_gpu_backend_ ? 1 : 0));
    if (borrowed_gpu_backend_)
        handles.push_back(borrowed_gpu_backend_);
    for (const auto& b : backends) handles.push_back(b.get());
    return handles;
}

BackendManager::~BackendManager() {
    // Stop and join the CPU compute thread (and any per-thread OpenMP pool
    // attached to it) before tearing down backend handles.
    cpu_executor_.reset();
}

struct BackendManager::CpuComputeExecutor {
    std::mutex call_mu;
    std::mutex mu;
    std::condition_variable cv;
    std::function<void()> task;
    std::exception_ptr err;
    bool has_task = false;
    bool done = false;
    bool stop = false;
    std::thread worker;
    std::thread::id worker_tid_;

    CpuComputeExecutor() : worker([this] { loop(); }), worker_tid_(worker.get_id()) {}

    ~CpuComputeExecutor() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stop = true;
        }
        cv.notify_one();
        if (worker.joinable()) {
            worker.join();
        }
    }

    void run(std::function<void()> fn) {
        if (std::this_thread::get_id() == worker_tid_) {
            fn();
            return;
        }
        std::lock_guard<std::mutex> call_lock(call_mu);
        std::exception_ptr captured;
        {
            std::unique_lock<std::mutex> lock(mu);
            task = std::move(fn);
            err = nullptr;
            done = false;
            has_task = true;
            cv.notify_one();
            cv.wait(lock, [this] { return done; });
            captured = err;
            err = nullptr;
        }
        if (captured) {
            std::rethrow_exception(captured);
        }
    }

    void loop() {
        std::unique_lock<std::mutex> lock(mu);
        for (;;) {
            cv.wait(lock, [this] { return has_task || stop; });
            if (stop && !has_task) {
                return;
            }
            auto fn = std::move(task);
            has_task = false;
            lock.unlock();
            std::exception_ptr local_err;
            try {
                fn();
            }
            catch (...) {
                local_err = std::current_exception();
            }
            lock.lock();
            err = local_err;
            done = true;
            cv.notify_one();
        }
    }
};

void
BackendManager::run_on_cpu_compute_thread(std::function<void()> fn) {
    std::call_once(
        cpu_executor_once_, [this] { cpu_executor_ = std::make_unique<CpuComputeExecutor>(); });
    cpu_executor_->run(std::move(fn));
}

buft_list_t
BackendManager::get_buft_list() {
    return buft_list;
}


}  // namespace ggml_runtime
