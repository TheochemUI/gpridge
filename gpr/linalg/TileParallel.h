// SPDX-License-Identifier: MIT
#ifndef GPR_LINALG_TILE_PARALLEL_H_
#define GPR_LINALG_TILE_PARALLEL_H_

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace gpr {
namespace linalg {

/// Number of threads one rank devotes to independent tile products.
inline std::atomic<int>& tileThreadCount() noexcept
{
    static std::atomic<int> count{1};
    return count;
}

/// Sets the tile thread count (at least one).
inline void setTileThreads(int threads) noexcept
{
    tileThreadCount().store(std::max(1, threads));
}

/**
 * Runs fn(0) .. fn(count - 1) on the calling thread and a small pool of
 * workers. Items are claimed from a shared counter, so the item-to-thread
 * assignment varies between runs; the callers pass items that write disjoint
 * output and run each item's arithmetic on one thread, which makes the result
 * independent of the thread count. Called from a worker, or with one thread
 * configured, the items run in order on the calling thread.
 */
class TilePool {
public:
    static TilePool& instance()
    {
        static TilePool pool;
        return pool;
    }

    template <class F>
    void run(long count, F&& fn)
    {
        runWith(tileThreadCount().load(), count, std::forward<F>(fn));
    }

    /// run() with an explicit thread count in place of the configured one.
    template <class F>
    void runWith(int threads, long count, F&& fn)
    {
        if (count <= 0) return;
        if (threads <= 1 || count == 1 || in_worker()) {
            for (long i = 0; i < count; ++i)
                fn(i);
            return;
        }
        std::unique_lock<std::mutex> launch(launch_mutex_);
        ensureWorkers(threads - 1);
        const std::function<void(long)> job = [&fn](long i) { fn(i); };
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_ = &job;
            count_ = count;
            next_.store(0);
            error_ = nullptr;
            // Only as many workers as there are items beyond the caller's own.
            wanted_ = static_cast<int>(
                std::min<long>({count - 1, static_cast<long>(workers_.size()),
                                static_cast<long>(threads - 1)}));
            busy_ = wanted_;
            ++generation_;
        }
        wake_.notify_all();
        // Loops nested in an item run serially on the thread that owns it.
        in_worker() = true;
        drain();
        in_worker() = false;
        std::unique_lock<std::mutex> lock(mutex_);
        idle_.wait(lock, [&] { return busy_ == 0; });
        job_ = nullptr;
        if (error_) std::rethrow_exception(error_);
    }

    ~TilePool()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            ++generation_;
        }
        wake_.notify_all();
        for (std::thread& worker: workers_)
            worker.join();
    }

    TilePool(const TilePool&) = delete;
    TilePool& operator=(const TilePool&) = delete;

private:
    TilePool() = default;

    static bool& in_worker() noexcept
    {
        thread_local bool flag = false;
        return flag;
    }

    void ensureWorkers(int wanted)
    {
        while (static_cast<int>(workers_.size()) < wanted) {
            const int id = static_cast<int>(workers_.size());
            workers_.emplace_back([this, id] { workerLoop(id); });
        }
    }

    void drain()
    {
        for (;;) {
            const long i = next_.fetch_add(1);
            if (i >= count_) return;
            try {
                (*job_)(i);
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!error_) error_ = std::current_exception();
                next_.store(count_);
            }
        }
    }

    void workerLoop(int id)
    {
        in_worker() = true;
        unsigned long seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return generation_ != seen; });
                seen = generation_;
                if (stop_) return;
                if (id >= wanted_) continue;
            }
            drain();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                --busy_;
            }
            idle_.notify_all();
        }
    }

    std::mutex launch_mutex_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable idle_;
    std::vector<std::thread> workers_;
    const std::function<void(long)>* job_ = nullptr;
    long count_ = 0;
    std::atomic<long> next_{0};
    int wanted_ = 0;
    int busy_ = 0;
    unsigned long generation_ = 0;
    bool stop_ = false;
    std::exception_ptr error_;
};

/// parallelFor(count, fn): see TilePool::run.
template <class F>
inline void parallelFor(long count, F&& fn)
{
    TilePool::instance().run(count, std::forward<F>(fn));
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_TILE_PARALLEL_H_
