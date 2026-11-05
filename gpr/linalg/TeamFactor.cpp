// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#include "TeamFactor.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

#include "FixedOrderKernels.h"

#if defined(USE_OPENMP)
#include <omp.h>
#endif

namespace gpr::linalg {
namespace {

// METHOD
// The panel width is the largest power of two whose working set fits in
// one core's level-2 cache at the joint order of the scaling grid.
// One core's level-2 cache is the measured 16 MiB divided across 8 cores.
// The joint order is N_train * (1 + 3 * n_atoms). The grid tops out at
// 256 training rows and 2 atoms, so the order is 7 * 256.
// A panel stores width * order doubles. The next wider power of two does
// not fit. The same width is used at every team size, so the entry order
// does not follow the team.
constexpr std::int64_t kAtomsOnGrid = 2;
constexpr std::int64_t kCartesianAxes = 3;
constexpr std::int64_t kEnergyRow = 1;
constexpr std::int64_t kTrainRowsOnGrid = 256;
constexpr std::int64_t kJointOrder =
    kTrainRowsOnGrid * (kEnergyRow + kCartesianAxes * kAtomsOnGrid);
constexpr int kCores = 8;
constexpr std::size_t kLevel2Bytes =
    static_cast<std::size_t>(16) * 1024u * 1024u;
constexpr std::size_t kLevel2BytesPerCore =
    kLevel2Bytes / static_cast<std::size_t>(kCores);

constexpr std::int64_t panelFromCacheAndOrder()
{
    std::int64_t width = 1;
    for (;;) {
        const std::int64_t wider = width << 1;
        if (wider <= width) break;
        const std::size_t bytes = static_cast<std::size_t>(wider) *
                                  static_cast<std::size_t>(kJointOrder) *
                                  sizeof(double);
        if (bytes > kLevel2BytesPerCore) break;
        width = wider;
    }
    return width;
}

constexpr std::int64_t kPanel = panelFromCacheAndOrder();

static_assert(kJointOrder == kTrainRowsOnGrid *
                                 (kEnergyRow + kCartesianAxes * kAtomsOnGrid),
              "joint order is one energy row plus three coordinates per atom");
static_assert(kPanel >= 2, "a panel covers more than one column");
static_assert(static_cast<std::size_t>(kPanel) *
                      static_cast<std::size_t>(kJointOrder) * sizeof(double) <=
                  kLevel2BytesPerCore,
              "the panel fits in one core level-2 cache");
static_assert(static_cast<std::size_t>(kPanel) * 2u *
                      static_cast<std::size_t>(kJointOrder) * sizeof(double) >
                  kLevel2BytesPerCore,
              "the next power of two does not fit");

// The parallel estimate must be at most nine tenths of the serial estimate.
// The remaining tenth absorbs timer noise on a short region.
constexpr double kSerialMargin = 9.0 / 10.0;

// A calibration sample runs until it covers this interval, so the mean is
// not a single timer tick.
constexpr auto kSampleTarget = std::chrono::milliseconds(1);

// Stop if the clock never advances. One million empty regions is the cap.
constexpr int kSampleRepeatCap = 1000000;

// Three saxpy vectors. The length is the least power of two whose bytes
// exceed one core's level-2 cache, so the rate is not a level-1 hit rate.
constexpr std::int64_t saxpyLength()
{
    std::int64_t length = 1;
    while (static_cast<std::size_t>(length) * 3u * sizeof(double) <=
           kLevel2BytesPerCore) {
        const std::int64_t wider = length << 1;
        if (wider <= length) break;
        length = wider;
    }
    return length;
}

static_assert(static_cast<std::size_t>(saxpyLength()) * 3u * sizeof(double) >
                  kLevel2BytesPerCore,
              "the saxpy working set leaves level-2");

template <typename T>
void DoNotOptimize(T& value)
{
    // Keep the timed stores live. A compare against a sentinel is not a sink.
    asm volatile("" : "+m,r"(value) : : "memory");
}

void compilerBarrier()
{
    asm volatile("" ::: "memory");
}

struct TeamCost {
    double fork_s = 0;
    double flops_per_s = 0;
    bool measured = false;
    TeamCost()
    {
#if defined(USE_OPENMP)
        if (omp_get_max_threads() <= 1) return;
        fork_s = measureForkSeconds();
        flops_per_s = measureSaxpyFlopsPerSecond();
        measured = fork_s > 0.0 && flops_per_s > 0.0;
#else
        (void)fork_s;
#endif
    }

#if defined(USE_OPENMP)
    static double measureForkSeconds()
    {
        using clock = std::chrono::steady_clock;
        int repeats = 1;
        double elapsed = 0;
        const double target =
            std::chrono::duration<double>(kSampleTarget).count();
        while (repeats <= kSampleRepeatCap) {
            compilerBarrier();
            const auto start = clock::now();
            for (int n = 0; n < repeats; ++n) {
#pragma omp parallel
                {
                    compilerBarrier();
                }
            }
            compilerBarrier();
            elapsed =
                std::chrono::duration<double>(clock::now() - start).count();
            if (elapsed >= target) break;
            if (repeats > kSampleRepeatCap / 2) break;
            repeats *= 2;
        }
        if (!(elapsed > 0.0)) return 0;
        return elapsed / static_cast<double>(repeats);
    }

    static double measureSaxpyFlopsPerSecond()
    {
        constexpr std::int64_t length = saxpyLength();
        std::vector<double> left(static_cast<std::size_t>(length),
                                 0x1.000068p0);
        std::vector<double> right(static_cast<std::size_t>(length),
                                  0x1.fffff0p-1);
        std::vector<double> acc(static_cast<std::size_t>(length), 0);
        using clock = std::chrono::steady_clock;
        int repeats = 1;
        double elapsed = 0;
        const double target =
            std::chrono::duration<double>(kSampleTarget).count();
        while (repeats <= kSampleRepeatCap) {
            compilerBarrier();
            const auto start = clock::now();
            for (int rep = 0; rep < repeats; ++rep) {
                compilerBarrier();
                for (std::int64_t i = 0; i < length; ++i) {
                    acc[static_cast<std::size_t>(i)] +=
                        left[static_cast<std::size_t>(i)] *
                        right[static_cast<std::size_t>(i)];
                }
            }
            compilerBarrier();
            DoNotOptimize(acc.front());
            elapsed =
                std::chrono::duration<double>(clock::now() - start).count();
            if (elapsed >= target) break;
            if (repeats > kSampleRepeatCap / 2) break;
            repeats *= 2;
        }
        DoNotOptimize(acc.front());
        if (!(elapsed > 0.0)) return 0;
        const double flops =
            2.0 * static_cast<double>(length) * static_cast<double>(repeats);
        return flops / elapsed;
    }
#endif
};

const TeamCost& teamCost()
{
    static TeamCost cost;
    return cost;
}

bool parallelPays(double flops)
{
#if !defined(USE_OPENMP)
    (void)flops;
    return false;
#else
    if (flops <= 0.0 || omp_in_parallel()) return false;
    const int team = omp_get_max_threads();
    if (team <= 1) return false;
    const TeamCost& cost = teamCost();
    if (!cost.measured) return false;
    const double serial = flops / cost.flops_per_s;
    const double parallel = cost.fork_s + serial / static_cast<double>(team);
    return parallel < kSerialMargin * serial;
#endif
}

void solveRightRows(const double* l, std::int64_t ldl, std::int64_t width,
                    double* x, std::int64_t ldx, std::int64_t rows)
{
    if (rows <= 0 || width <= 0) return;
    const double flops = static_cast<double>(rows) *
                         static_cast<double>(width) *
                         static_cast<double>(width);
    const bool parallel = parallelPays(flops);
#if defined(USE_OPENMP)
#pragma omp parallel for schedule(static) if (parallel)
#endif
    for (std::int64_t i = 0; i < rows; ++i) {
        for (std::int64_t c = 0; c < width; ++c) {
            double value = x[i + c * ldx];
            for (std::int64_t q = 0; q < c; ++q)
                value -= x[i + q * ldx] * l[c + q * ldl];
            x[i + c * ldx] = value / l[c + c * ldl];
        }
    }
}

// trailing -= border * border^T on and below the diagonal. Entry (i, j)
// subtracts its panel terms in ascending order, one entry at a time.
void subtractTrailingLower(const double* border, std::int64_t ldb,
                           double* trailing, std::int64_t ldt, std::int64_t n,
                           std::int64_t width)
{
    if (n <= 0 || width <= 0) return;
    const double flops = static_cast<double>(width) * static_cast<double>(n) *
                         static_cast<double>(n + 1);
    const bool parallel = parallelPays(flops);
#if defined(USE_OPENMP)
#pragma omp parallel for schedule(guided) if (parallel)
#endif
    for (std::int64_t j = 0; j < n; ++j) {
        double* out = trailing + j * ldt;
        for (std::int64_t l = 0; l < width; ++l) {
            const double factor = border[j + l * ldb];
            const double* column = border + l * ldb;
            for (std::int64_t i = j; i < n; ++i)
                out[i] -= column[i] * factor;
        }
    }
}

void forwardColumn(const double* lower, std::int64_t lda, double* x,
                   std::int64_t n)
{
    for (std::int64_t first = 0; first < n; first += kPanel) {
        const std::int64_t width = std::min(kPanel, n - first);
        const std::int64_t panel_end = first + width;
        for (std::int64_t r = first; r < panel_end; ++r) {
            x[r] /= lower[r + r * lda];
            const double solved = x[r];
            const double* column = lower + r * lda;
            for (std::int64_t i = r + 1; i < panel_end; ++i)
                x[i] -= column[i] * solved;
        }
        for (std::int64_t i = panel_end; i < n; ++i) {
            double value = x[i];
            for (std::int64_t c = first; c < panel_end; ++c)
                value -= lower[i + c * lda] * x[c];
            x[i] = value;
        }
    }
}

void backColumn(const double* lower, std::int64_t lda, double* x,
                std::int64_t n)
{
    for (std::int64_t end = n; end > 0;) {
        const std::int64_t width = std::min(kPanel, end);
        const std::int64_t first = end - width;
        for (std::int64_t r = end - 1; r >= first; --r) {
            x[r] /= lower[r + r * lda];
            const double solved = x[r];
            const double* row = lower + r;
            for (std::int64_t i = first; i < r; ++i)
                x[i] -= row[i * lda] * solved;
        }
        for (std::int64_t i = 0; i < first; ++i) {
            double value = x[i];
            for (std::int64_t c = first; c < end; ++c)
                value -= lower[c + i * lda] * x[c];
            x[i] = value;
        }
        if (first == 0) break;
        end = first;
    }
}

}  // namespace

std::int64_t teamPanelWidth()
{
    return kPanel;
}

namespace {
double& solveWallSeconds()
{
    static double seconds = 0.0;
    return seconds;
}
}  // namespace

double teamSolveWallSeconds()
{
    return solveWallSeconds();
}

void teamSolveWallReset()
{
    solveWallSeconds() = 0.0;
}

bool teamParallelPays(double flops)
{
    return parallelPays(flops);
}

bool teamCholeskyLower(double* lower, std::int64_t lda, std::int64_t n)
{
    if (n < 0 || (n > 0 && (lower == nullptr || lda < n))) return false;
    for (std::int64_t first = 0; first < n; first += kPanel) {
        const std::int64_t rows = n - first;
        const std::int64_t width = std::min(kPanel, rows);
        double* panel = lower + first + first * lda;
        if (!fixed::choleskyLower(panel, lda, width)) return false;
        const std::int64_t below = rows - width;
        if (below <= 0) continue;
        solveRightRows(panel, lda, width, panel + width, lda, below);
        subtractTrailingLower(panel + width, lda,
                              lower + (first + width) + (first + width) * lda,
                              lda, below, width);
    }
    return true;
}

void teamSolveLower(const double* lower, std::int64_t lda, bool lower_factor,
                    double* rhs, std::int64_t ldb, std::int64_t n,
                    std::int64_t cols)
{
    if (n <= 0 || cols <= 0) return;
    const auto solve_start = std::chrono::steady_clock::now();
    const double flops = static_cast<double>(cols) * static_cast<double>(n) *
                         static_cast<double>(n);
    const bool parallel = cols > 1 && parallelPays(flops);
#if defined(USE_OPENMP)
#pragma omp parallel for schedule(static) if (parallel)
#endif
    for (std::int64_t j = 0; j < cols; ++j) {
        double* column = rhs + j * ldb;
        if (lower_factor)
            forwardColumn(lower, lda, column, n);
        else
            backColumn(lower, lda, column, n);
    }
    solveWallSeconds() +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      solve_start)
            .count();
}

}  // namespace gpr::linalg
