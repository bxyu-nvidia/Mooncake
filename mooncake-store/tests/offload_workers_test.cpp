// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0
#include "offload_workers.h"

#include <gtest/gtest.h>
#include <array>
#include <atomic>
#include <chrono>
#include <future>

namespace mooncake {
namespace {
using namespace std::chrono_literals;

TEST(OffloadWorkersTest, OneWorkerRunsSeriallyOnCaller) {
    const auto caller = std::this_thread::get_id();
    size_t next = 0;
    RunOffloadWorkers(10, 1, [&](size_t index) {
        EXPECT_EQ(std::this_thread::get_id(), caller);
        EXPECT_EQ(index, next++);
        return true;
    });
    EXPECT_EQ(next, 10);
    EXPECT_THROW(RunOffloadWorkers(1, 0, [](size_t) { return true; }),
                 std::invalid_argument);
    RunOffloadWorkers(0, 2, [](size_t) {
        ADD_FAILURE() << "Empty batch dispatched work";
        return true;
    });
}

TEST(OffloadWorkersTest, FastWriterContinuesAndAcknowledgesWithoutSlowWriter) {
    std::promise<void> release_slow, fast_done;
    auto release = release_slow.get_future().share();
    std::array<std::atomic<int>, 6> calls{};
    std::atomic<int> active{0}, acknowledged{0};
    auto batch = std::async(std::launch::async, [&] {
        RunOffloadWorkers(calls.size(), 2, [&](size_t index) {
            EXPECT_LE(++active, 2);
            ++calls[index];
            if (index == 0)
                release.wait();
            else if (++acknowledged == 5)
                fast_done.set_value();
            --active;
            return true;
        });
    });
    EXPECT_EQ(fast_done.get_future().wait_for(5s), std::future_status::ready);
    // Five buckets published while one still owns its payload. The batch
    // cannot return and destroy source buffers until that job finishes.
    EXPECT_EQ(batch.wait_for(0ms), std::future_status::timeout);
    release_slow.set_value();
    batch.get();
    EXPECT_EQ(active, 0);
    for (const auto& count : calls) EXPECT_EQ(count, 1);
}

TEST(OffloadWorkersTest, HardFailureStopsDispatchAndJoinsActiveJob) {
    std::promise<void> active_started, failed, release_active;
    auto started = active_started.get_future().share();
    auto release = release_active.get_future().share();
    std::atomic<int> claimed{0};
    std::atomic<bool> active_finished{false};
    auto batch = std::async(std::launch::async, [&] {
        RunOffloadWorkers(100, 2, [&](size_t index) {
            ++claimed;
            if (index == 0) {
                active_started.set_value();
                release.wait();
                active_finished = true;
                return true;
            }
            EXPECT_EQ(started.wait_for(5s), std::future_status::ready);
            failed.set_value();
            return false;
        });
    });
    EXPECT_EQ(failed.get_future().wait_for(5s), std::future_status::ready);
    EXPECT_EQ(batch.wait_for(100ms), std::future_status::timeout);
    EXPECT_EQ(claimed, 2);
    EXPECT_FALSE(active_finished);
    release_active.set_value();
    batch.get();
    EXPECT_TRUE(active_finished);
    EXPECT_EQ(claimed, 2);
}

TEST(OffloadWorkersTest, ExceptionJoinsActiveJobBeforeRethrowing) {
    std::promise<void> active_started, throwing, release_active;
    auto started = active_started.get_future().share();
    auto release = release_active.get_future().share();
    std::atomic<int> claimed{0}, live_buffers{0};
    auto batch = std::async(std::launch::async, [&] {
        RunOffloadWorkers(100, 2, [&](size_t index) -> bool {
            struct Buffer {
                std::atomic<int>& live;
                explicit Buffer(std::atomic<int>& n) : live(n) { ++live; }
                ~Buffer() { --live; }
            } buffer(live_buffers);
            ++claimed;
            if (index == 0) {
                active_started.set_value();
                release.wait();
                return true;
            }
            EXPECT_EQ(started.wait_for(5s), std::future_status::ready);
            throwing.set_value();
            throw std::runtime_error("injected write failure");
        });
    });
    EXPECT_EQ(throwing.get_future().wait_for(5s), std::future_status::ready);
    EXPECT_EQ(batch.wait_for(100ms), std::future_status::timeout);
    EXPECT_EQ(live_buffers, 1);
    release_active.set_value();
    EXPECT_THROW(batch.get(), std::runtime_error);
    EXPECT_EQ(claimed, 2);
    EXPECT_EQ(live_buffers, 0);
}
}  // namespace
}  // namespace mooncake
