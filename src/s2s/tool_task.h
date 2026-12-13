// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <chrono>
#include <future>
#include <stdexcept>
#include <string>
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
        if (!task_.valid())
            return;
        try {
            task_.get();
        }
        catch (const std::exception& error) {
            // A failed worker may have partially advanced its decoder. End the
            // session even if a dependency reported invalid_argument.
            throw std::runtime_error(std::string("VoiceChat tool decode failed: ") + error.what());
        }
        catch (...) {
            throw std::runtime_error("VoiceChat tool decode failed");
        }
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
