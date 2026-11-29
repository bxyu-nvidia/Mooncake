// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace mooncake {

// A heartbeat owns one batch. Claim jobs lazily so staging and queued work
// remain bounded by workers, not by the number of buckets in the batch.
// Returning false stops dispatch; active jobs still finish. All threads join
// before return (including exceptions), keeping caller-owned payloads alive.
// The one-worker default executes inline, with no background thread.
template <typename WriteBucket>
void RunOffloadWorkers(size_t count, size_t workers, WriteBucket write_bucket) {
    if (workers == 0)
        throw std::invalid_argument("Offload workers must be positive");
    workers = std::min(count, workers);
    if (workers <= 1) {
        for (size_t i = 0; i < count; ++i) {
            if (!write_bucket(i)) break;
        }
        return;
    }

    std::mutex mutex;
    size_t next = 0;
    bool stopped = false;
    std::exception_ptr error;
    auto run = [&] {
        try {
            while (true) {
                size_t index;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (stopped || next == count) return;
                    index = next++;
                }
                if (!write_bucket(index)) {
                    std::lock_guard<std::mutex> lock(mutex);
                    stopped = true;
                    return;
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            stopped = true;
            if (!error) error = std::current_exception();
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(workers - 1);
    try {
        for (size_t i = 1; i < workers; ++i) threads.emplace_back(run);
        run();
    } catch (...) {
        // Thread creation can fail after earlier workers have started.
        std::lock_guard<std::mutex> lock(mutex);
        stopped = true;
        if (!error) error = std::current_exception();
    }
    for (auto& thread : threads) thread.join();
    if (error) std::rethrow_exception(error);
}

}  // namespace mooncake
