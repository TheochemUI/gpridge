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
#include <utility>
#include <vector>

#if defined(USE_OPENMP)
#include <omp.h>
#endif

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
        std::unique_lock launch(launch_mutex_, std::defer_lock);
        if (threads <= 1 || count == 1 || in_worker() || !launch.try_lock()) {
            for (long i = 0; i < count; ++i)
                fn(i);
            return;
        }
        const std::function<void(long)> job = [&fn](long i) { fn(i); };
        dispatch(job, count, std::min<long>(threads - 1, count - 1));
        in_worker() = true;
        join(false);
    }

    /**
     * Starts fn(0) .. fn(count - 1) on the workers and returns at once; the
     * calling thread joins with finish(), which runs the items no worker has
     * claimed and waits for the rest. Between the two calls, loops started
     * by the calling thread run serially on it, which leaves it free for
     * communication and for work the items do not touch. fn must stay valid
     * until finish() returns. If another caller owns the pool, a worker
     * starts the loop, or the budget is one, finish() runs every item.
     */
    template <class F>
    void start(long count, F&& fn)
    {
        auto& slot = pending();
        if (slot) throw std::logic_error("TilePool::start while started");
        auto work = std::make_unique<Pending>();
        work->job = std::forward<F>(fn);
        work->count = count;
        work->nested = in_worker();
        const int threads = tileThreadCount().load();
        if (threads > 1 && count > 0 && !work->nested) {
            work->launch = std::unique_lock(launch_mutex_, std::try_to_lock);
            if (work->launch.owns_lock())
                dispatch(work->job, count, std::min<long>(threads - 1, count));
        }
        slot = std::move(work);
        in_worker() = true;
    }

    /// Joins the items of start(); see there.
    void finish()
    {
        auto work = std::move(pending());
        if (!work) return;
        if (work->launch.owns_lock()) {
            join(work->nested);
            return;
        }
        RestoreWorker restore{work->nested};
        for (long i = 0; i < work->count; ++i)
            work->job(i);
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

    struct RestoreWorker {
        bool value;
        ~RestoreWorker()
        {
            in_worker() = value;
        }
    };

    struct Pending {
        std::function<void(long)> job;
        long count;
        bool nested;
        std::unique_lock<std::mutex> launch;
    };

    // A deferred loop belongs to its caller. The worker team is shared.
    static std::unique_ptr<Pending>& pending()
    {
        thread_local std::unique_ptr<Pending> work;
        return work;
    }

    void dispatch(const std::function<void(long)>& job, long count, int workers)
    {
        ensureWorkers(workers);
        {
            std::lock_guard lock(mutex_);
            job_ = &job;
            count_ = count;
            next_.store(0);
            error_ = nullptr;
            wanted_ = busy_ = workers;
            ++generation_;
        }
        wake_.notify_all();
    }

    void join(bool nested)
    {
        RestoreWorker restore{nested};
        drain();
        std::unique_lock lock(mutex_);
        idle_.wait(lock, [&] { return busy_ == 0; });
        job_ = nullptr;
        if (error_) std::rethrow_exception(error_);
    }

    void ensureWorkers(int wanted)
    {
        const int existing = static_cast<int>(workers_.size());
        if (wanted <= existing) return;
        workers_.reserve(wanted);
        const auto add = [this](int id) {
            workers_.emplace_back([this, id] { workerLoop(id); });
        };
#if defined(USE_OPENMP)
        // A new worker inherits its creator's mask. Start each worker on
        // the corresponding OpenMP place, leaving place zero to the caller.
        // Only pool growth enters this region. The ordered section keeps
        // worker IDs contiguous, including on thread creation failure.
        if (omp_get_proc_bind() != omp_proc_bind_false && !omp_in_parallel()) {
            std::exception_ptr failure;
#pragma omp parallel for ordered schedule(static, 1) num_threads(wanted + 1)
            for (int lane = 0; lane <= wanted; ++lane) {
#pragma omp ordered
                {
                    if (lane > existing && !failure) {
                        try {
                            add(lane - 1);
                        } catch (...) {
                            failure = std::current_exception();
                        }
                    }
                }
            }
            if (failure) std::rethrow_exception(failure);
            return;
        }
#endif
        for (int id = existing; id < wanted; ++id)
            add(id);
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
                if (!error_ || i < failed_index_) {
                    failed_index_ = i;
                    error_ = std::current_exception();
                }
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
    long failed_index_ = 0;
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
        if (std::exchange(active_, false)) TilePool::instance().finish();
    }
    ~TileBackground()
    {
        try {
            finish();
        } catch (...) {
        }
    }
    TileBackground(const TileBackground&) = delete;
    TileBackground& operator=(const TileBackground&) = delete;

private:
    bool active_ = true;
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
