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
#include <stdexcept>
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

    /**
     * Starts fn(0) .. fn(count - 1) on the workers and returns at once; the
     * calling thread joins with finish(), which runs the items no worker has
     * claimed and waits for the rest. Between the two calls, loops started
     * by the calling thread run serially on it, which leaves it free for
     * communication and for work the items do not touch. fn must stay valid
     * until finish() returns. With one thread configured, or from inside a
     * worker, every item runs in finish().
     */
    template <class F>
    void start(long count, F&& fn)
    {
        if (started_) throw std::logic_error("TilePool::start while started");
        started_ = true;
        pending_ = std::function<void(long)>(std::forward<F>(fn));
        pending_count_ = count;
        const int threads = tileThreadCount().load();
        caller_was_worker_ = in_worker();
        async_ = threads > 1 && count > 0 && !caller_was_worker_;
        // Loops of the caller run serially on it until finish(), with or
        // without workers.
        in_worker() = true;
        if (!async_) return;
        launch_lock_ = std::unique_lock<std::mutex>(launch_mutex_);
        ensureWorkers(threads - 1);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_ = &pending_;
            count_ = count;
            next_.store(0);
            error_ = nullptr;
            wanted_ = static_cast<int>(
                std::min<long>({count, static_cast<long>(workers_.size()),
                                static_cast<long>(threads - 1)}));
            busy_ = wanted_;
            ++generation_;
        }
        wake_.notify_all();
    }

    /// Joins the items of start(); see there.
    void finish()
    {
        if (!started_) return;
        started_ = false;
        if (!async_) {
            // Restores the caller's state when an item throws, too.
            struct Restore {
                bool value;
                ~Restore()
                {
                    in_worker() = value;
                }
            } restore{caller_was_worker_};
            for (long i = 0; i < pending_count_; ++i)
                pending_(i);
            pending_ = nullptr;
            return;
        }
        drain();
        in_worker() = caller_was_worker_;
        std::unique_lock<std::mutex> lock(mutex_);
        idle_.wait(lock, [&] { return busy_ == 0; });
        job_ = nullptr;
        lock.unlock();
        pending_ = nullptr;
        launch_lock_.unlock();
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
    std::function<void(long)> pending_;
    long pending_count_ = 0;
    bool started_ = false;
    bool async_ = false;
    bool caller_was_worker_ = false;
    std::unique_lock<std::mutex> launch_lock_;
};

/// Items started on the workers by TilePool::start and joined when the
/// object leaves scope, unless finish() joined them first.
class TileBackground {
public:
    template <class F>
    TileBackground(long count, F&& fn)
    {
        TilePool::instance().start(count, std::forward<F>(fn));
    }
    void finish()
    {
        TilePool::instance().finish();
    }
    ~TileBackground()
    {
        try {
            TilePool::instance().finish();
        } catch (...) {
        }
    }
    TileBackground(const TileBackground&) = delete;
    TileBackground& operator=(const TileBackground&) = delete;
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
