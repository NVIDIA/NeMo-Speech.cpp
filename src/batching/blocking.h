// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Blocking call over an asynchronous submit: the caller's thread waits for the request's done
// callback (how concurrent server requests share one in-flight batching engine).
#pragma once

#include <condition_variable>
#include <cstdint>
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
    const std::function<void(int64_t)>& on_queued = nullptr) {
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
    if (on_queued) {
        on_queued(id);
    }
    std::unique_lock<std::mutex> lock(w->mutex);
    w->cv.wait(lock, [&] { return w->finished; });
    return w->result;
}

}  // namespace nemo_speech::batching
