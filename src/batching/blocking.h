// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Blocking call over an asynchronous submit: the caller's thread waits for the request's done
// callback (how concurrent server requests share one in-flight batching engine).
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>

namespace nemo_speech::batching {

// `submit` queues the request with the given done callback and returns its id (< 0 when it was
// not queued; done is then never called). Returns the request's result, or false when it was not
// queued. `on_queued` (optional) sees the id before the wait starts, e.g. to allow cancellation.
inline bool
submit_and_wait(
    const std::function<int64_t(std::function<void(bool)>)>& submit,
    const std::function<void(int64_t)>& on_queued = nullptr,
    const std::function<void(int64_t)>& poll = nullptr) {
    struct Waiter {
        std::mutex mutex;
        std::condition_variable cv;
        bool finished = false;
        bool result = false;
    };
    auto w = std::make_shared<Waiter>();
    const int64_t id = submit([w](bool ok) {
        std::lock_guard<std::mutex> lock(w->mutex);
        w->result = ok;
        w->finished = true;
        w->cv.notify_all();
    });
    if (id < 0) {
        return false;
    }
    std::exception_ptr error;
    auto notify = [&](const std::function<void(int64_t)>& callback) {
        try {
            callback(id);
        }
        catch (...) {
            error = std::current_exception();
        }
    };
    if (on_queued) {
        notify(on_queued);
    }
    std::unique_lock<std::mutex> lock(w->mutex);
    while (poll && !error && !w->finished) {
        lock.unlock();
        notify(poll);
        lock.lock();
        w->cv.wait_for(lock, std::chrono::milliseconds(20), [&] { return w->finished; });
    }
    w->cv.wait(lock, [&] { return w->finished; });
    if (error)
        std::rethrow_exception(error);
    return w->result;
}

}  // namespace nemo_speech::batching
