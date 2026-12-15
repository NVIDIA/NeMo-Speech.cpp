// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A worker thread for asynchronous prefill (IBackend::prefillsAsync): the backend's prefillBatch
// submits a job, the worker runs it (e.g. an encoder pass on its own GPU stream) while the
// scheduler keeps decoding, and collectPrefills takes the finished results. Jobs run one at a
// time, in submission order; the thread starts with the first job.
#pragma once

#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace nemo_speech::batching {

template <class Job, class Result>
class AsyncWorker {
   public:
    // Runs one job and returns its results (e.g. one per row).
    using Run = std::function<std::vector<Result>(Job&)>;

    explicit AsyncWorker(Run run) : run_(std::move(run)) {}
    ~AsyncWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
    }
    AsyncWorker(const AsyncWorker&) = delete;
    AsyncWorker& operator=(const AsyncWorker&) = delete;

    void submit(Job job) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (failure_) {
                std::rethrow_exception(failure_);
            }
            if (!thread_.joinable()) {
                thread_ = std::thread(&AsyncWorker::loop, this);
            }
            jobs_.push_back(std::move(job));
        }
        cv_.notify_all();
    }

    // The results of finished jobs. With wait, blocks until one is available or no job is queued
    // or running. A job that throws discards uncollected results and queued jobs, then collect
    // rethrows after the worker has stopped using those jobs' inputs.
    std::vector<Result> collect(bool wait) {
        std::vector<Result> out;
        std::unique_lock<std::mutex> lock(mutex_);
        if (wait) {
            cv_.wait(lock, [&] { return failure_ || !done_.empty() || (jobs_.empty() && !busy_); });
        }
        if (failure_) {
            const auto failure = std::exchange(failure_, {});
            lock.unlock();
            std::rethrow_exception(failure);
        }
        out.swap(done_);
        return out;
    }

   private:
    void loop() {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
            if (jobs_.empty()) {
                return;
            }
            try {
                Job job = std::move(jobs_.front());
                jobs_.pop_front();
                busy_ = true;
                lock.unlock();
                std::vector<Result> results = run_(job);
                lock.lock();
                for (Result& r : results) done_.push_back(std::move(r));
            }
            catch (...) {
                if (!lock.owns_lock()) {
                    lock.lock();
                }
                done_.clear();
                jobs_.clear();
                failure_ = std::current_exception();
            }
            busy_ = false;
            lock.unlock();
            cv_.notify_all();
        }
    }

    Run run_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    std::vector<Result> done_;
    std::exception_ptr failure_;
    bool busy_ = false;
    bool stopping_ = false;
    std::thread thread_;
};

}  // namespace nemo_speech::batching
