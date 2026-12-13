// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <chrono>
#include <future>
#include <utility>

namespace nemo_speech::s2s {

// Only the session thread drives start, poll and teardown. The worker reads
// cancellation and owns the decoder state until its future has been consumed.
class ToolTask {
   public:
    template <class Fn>
    void start(Fn fn) {
        join();
        cancelled_ = false;
        task_ = std::async(std::launch::async, std::move(fn));
    }

    bool poll() {
        if (task_.valid() && task_.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return false;
        join();
        return true;
    }

    void cancel() { cancelled_ = true; }
    bool cancelled() const { return cancelled_.load(); }

    void join() {
        if (task_.valid())
            task_.get();  // Includes worker exceptions, delivered on the session thread.
    }

    void stop() {
        cancel();
        if (task_.valid())
            task_.wait();
    }

    ~ToolTask() { stop(); }

   private:
    std::atomic<bool> cancelled_{false};
    std::future<void> task_;
};

}  // namespace nemo_speech::s2s
