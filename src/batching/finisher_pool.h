// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Runs request completions (IRequest::finish / abort and the done callback) off the scheduler
// thread. A completion may block for a while (MagpieTTS drains its codec). The pool starts workers
// on demand up to its configured limit and keeps them for reuse.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "exception_guard.h"

namespace nemo_speech::batching {

class FinisherPool {
   public:
    explicit FinisherPool(size_t max_workers = 0) : max_workers_(max_workers) {}
    ~FinisherPool() {
        drain();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        work_.notify_all();
        for (std::thread& t : workers_) t.join();
    }
    FinisherPool(const FinisherPool&) = delete;
    FinisherPool& operator=(const FinisherPool&) = delete;

    void post(std::function<void()> task) {
        std::lock_guard<std::mutex> lock(mutex_);
        // Start a worker before accepting the task, so a failed thread launch leaves it unqueued.
        if (idle_ <= static_cast<int>(tasks_.size()) &&
            (max_workers_ == 0 || workers_.size() < max_workers_)) {
            workers_.emplace_back(&FinisherPool::worker, this);
            ++idle_;  // counted idle until it takes a task
        }
        tasks_.push_back(std::move(task));
        ++pending_;
        work_.notify_one();
    }

    // Tasks posted and not yet completed.
    int pending() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return pending_;
    }

    // Wait until every posted task completed.
    void drain() {
        std::unique_lock<std::mutex> lock(mutex_);
        drained_.wait(lock, [&] { return pending_ == 0; });
    }

   private:
    void worker() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            work_.wait(lock, [&] { return stopping_ || !tasks_.empty(); });
            if (tasks_.empty()) {
                return;  // stopping
            }
            std::function<void()> task = std::move(tasks_.front());
            tasks_.pop_front();
            --idle_;
            lock.unlock();
            detail::guarded_call("batch finisher", "completion", task);
            lock.lock();
            ++idle_;
            if (--pending_ == 0) {
                drained_.notify_all();
            }
        }
    }

    const size_t max_workers_;  // 0 = unlimited
    mutable std::mutex mutex_;
    std::condition_variable work_;
    std::condition_variable drained_;
    std::deque<std::function<void()>> tasks_;
    std::vector<std::thread> workers_;
    int idle_ = 0;
    int pending_ = 0;
    bool stopping_ = false;
};

}  // namespace nemo_speech::batching
