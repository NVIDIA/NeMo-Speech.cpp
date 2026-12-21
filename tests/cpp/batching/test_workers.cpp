// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The batching library's worker helpers without a model: FinisherPool (completions off the
// scheduler thread, never queued behind a blocked one, workers reused) and AsyncWorker (jobs in
// order, collect with and without waiting).
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "batching/async_worker.h"
#include "batching/finisher_pool.h"

namespace batching = nemo_speech::batching;

namespace {

int failures = 0;

void
expect(bool cond, const std::string& what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

void
finisher_pool() {
    {
        // A blocked task does not hold back the next one.
        batching::FinisherPool pool;
        std::mutex mu;
        std::condition_variable cv;
        bool release = false;
        std::atomic<int> done{0};
        pool.post([&] {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&] { return release; });
            ++done;
        });
        pool.post([&] { ++done; });
        for (int i = 0; i < 200 && pool.pending() != 1; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        expect(
            done.load() == 1 && pool.pending() == 1,
            "finisher: the second task ran while the first blocks");
        {
            std::lock_guard<std::mutex> lock(mu);
            release = true;
        }
        cv.notify_all();
        pool.drain();
        expect(done.load() == 2 && pool.pending() == 0, "finisher: drain waits for every task");
    }
    {
        // Sequential tasks reuse a worker.
        batching::FinisherPool pool;
        std::mutex mu;
        std::set<std::thread::id> ids;
        for (int i = 0; i < 50; ++i) {
            pool.post([&] {
                std::lock_guard<std::mutex> lock(mu);
                ids.insert(std::this_thread::get_id());
            });
            pool.drain();
        }
        expect(ids.size() == 1, "finisher: one worker serves sequential tasks");
    }
    {
        // Destruction completes queued tasks.
        std::atomic<int> done{0};
        {
            batching::FinisherPool pool;
            for (int i = 0; i < 16; ++i)
                pool.post([&] {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    ++done;
                });
        }
        expect(done.load() == 16, "finisher: the destructor drains");
    }
    {
        batching::FinisherPool pool;
        pool.post([] { throw std::runtime_error("finisher task exception"); });
        pool.drain();
        std::atomic<bool> ran{false};
        pool.post([&] { ran = true; });
        pool.drain();
        expect(ran && pool.pending() == 0, "finisher: a throwing task leaves the worker usable");
    }
}

void
async_worker() {
    std::mutex mu;
    std::condition_variable cv;
    int gate = 0;  // jobs allowed to finish
    std::vector<int> order;
    batching::AsyncWorker<int, int> worker([&](int& job) {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return gate > 0; });
        --gate;
        order.push_back(job);
        return std::vector<int>{job, job + 100};
    });
    expect(worker.collect(false).empty(), "async: nothing before a job");
    expect(worker.collect(true).empty(), "async: a waiting collect returns when nothing runs");
    worker.submit(1);
    worker.submit(2);
    expect(worker.collect(false).empty(), "async: a held job has no result");
    {
        std::lock_guard<std::mutex> lock(mu);
        gate = 1;
    }
    cv.notify_all();
    std::vector<int> r = worker.collect(true);
    expect(r == std::vector<int>{1, 101}, "async: a waiting collect gets the first job's results");
    {
        std::lock_guard<std::mutex> lock(mu);
        gate = 1;
    }
    cv.notify_all();
    r = worker.collect(true);
    expect(r == std::vector<int>{2, 102}, "async: then the second's");
    expect(order == std::vector<int>{1, 2}, "async: jobs run in submission order");
    expect(worker.collect(true).empty(), "async: idle again");

    batching::AsyncWorker<int, int> throwing_worker([](int& job) {
        if (job < 0)
            throw std::runtime_error("async job exception");
        return std::vector<int>{job};
    });
    throwing_worker.submit(-1);
    bool caught = false;
    try {
        throwing_worker.collect(true);
    }
    catch (const std::runtime_error&) {
        caught = true;
    }
    expect(caught, "async: a job exception is reported to the collector");
    throwing_worker.submit(3);
    expect(throwing_worker.collect(true) == std::vector<int>{3}, "async: worker recovers");
}

}  // namespace

int
main() {
    finisher_pool();
    async_worker();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("batching workers: all passed\n");
    return 0;
}
