// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#include "TeamFactor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "FixedOrderKernels.h"

#if defined(USE_OPENMP)
#include <omp.h>
#endif

#ifdef GPR_HAVE_OPENBLAS
extern "C" void openblas_set_num_threads(int);
extern "C" int openblas_get_num_threads();
extern "C" int dpotrf_(char*, int*, double*, int*, int*);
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
    double fork_spread_s = 0;
    double flops_per_s = 0;
    double dtrsm_flops_per_s = 0;
    bool measured = false;
    TeamCost()
    {
#if defined(USE_OPENMP)
        if (omp_get_max_threads() <= 1) return;
        const double first = measureForkSeconds();
        const double second = measureForkSeconds();
        fork_s = 0.5 * (first + second);
        fork_spread_s = std::abs(first - second);
        flops_per_s = measureSaxpyFlopsPerSecond();
        dtrsm_flops_per_s = measureDtrsmFlopsPerSecond();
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

    static double measureDtrsmFlopsPerSecond()
    {
#ifdef GPR_HAVE_OPENBLAS
        constexpr int n = 256;
        constexpr int cols = 64;
        std::vector<double> lower(static_cast<std::size_t>(n) * n, 0.0);
        std::vector<double> rhs(static_cast<std::size_t>(n) * cols, 0.1);
        for (int j = 0; j < n; ++j)
            lower[static_cast<std::size_t>(j + j * n)] = 2.0;
        char side = 'L';
        char uplo = 'L';
        char trans = 'N';
        char diag = 'N';
        const double alpha = 1.0;
        int nn = n;
        int nrhs = cols;
        const int saved = openblas_get_num_threads();
        if (saved != 1) openblas_set_num_threads(1);
        dtrsm_(&side, &uplo, &trans, &diag, &nn, &nrhs, &alpha, lower.data(),
               &nn, rhs.data(), &nn);
        std::fill(rhs.begin(), rhs.end(), 0.1);
        const auto start = std::chrono::steady_clock::now();
        dtrsm_(&side, &uplo, &trans, &diag, &nn, &nrhs, &alpha, lower.data(),
               &nn, rhs.data(), &nn);
        const double elapsed = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
        if (saved != 1) openblas_set_num_threads(saved);
        DoNotOptimize(rhs.front());
        if (!(elapsed > 0.0)) return 0;
        return static_cast<double>(n) * n * cols / elapsed;
#else
        return 0;
#endif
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
    const double parallel = cost.fork_s + cost.fork_spread_s +
                            serial / static_cast<double>(team);
    return parallel < serial;
#endif
}

bool parallelDtrsm(std::int64_t n, std::int64_t cols)
{
#if !defined(USE_OPENMP)
    (void)n;
    (void)cols;
    return false;
#else
    if (n <= 0 || cols <= kPanel || omp_in_parallel()) return false;
    const int team = omp_get_max_threads();
    if (team <= 1) return false;
    const TeamCost& cost = teamCost();
    if (!(cost.dtrsm_flops_per_s > 0.0) || !(cost.fork_s > 0.0)) return true;
    const double flops = static_cast<double>(n) * static_cast<double>(n) *
                         static_cast<double>(cols);
    const double serial = flops / cost.dtrsm_flops_per_s;
    const double parallel = cost.fork_s + cost.fork_spread_s +
                            serial / static_cast<double>(team);
    return parallel < serial;
#endif
}

#ifdef GPR_HAVE_OPENBLAS
class OneBlasThread {
public:
    OneBlasThread()
    {
        saved_ = openblas_get_num_threads();
        if (saved_ != 1) openblas_set_num_threads(1);
    }
    ~OneBlasThread()
    {
        if (saved_ != 1) openblas_set_num_threads(saved_);
    }
    OneBlasThread(const OneBlasThread&) = delete;
    OneBlasThread& operator=(const OneBlasThread&) = delete;

private:
    int saved_ = 1;
};

void dtrsmPanels(const double* lower, int lda, bool lower_factor, double* rhs,
                 int ldb, int n, int cols, int panel, bool parallel)
{
    char side = 'L';
    char uplo = 'L';
    char trans = lower_factor ? 'N' : 'T';
    char diag = 'N';
    const double alpha = 1.0;
    int nn = n;
    int lda_i = lda;
    int ldb_i = ldb;
    if (!parallel || panel >= cols) {
        dtrsm_(&side, &uplo, &trans, &diag, &nn, &cols, &alpha, lower, &lda_i,
               rhs, &ldb_i);
        return;
    }
#if defined(USE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int c0 = 0; c0 < cols; c0 += panel) {
        const int nb = std::min(panel, cols - c0);
        dtrsm_(&side, &uplo, &trans, &diag, &nn, &nb, &alpha, lower, &lda_i,
               rhs + static_cast<std::int64_t>(c0) * ldb, &ldb_i);
    }
}
#endif

void scalarSolve(const double* lower, std::int64_t lda, bool lower_factor,
                 double* rhs, std::int64_t ldb, std::int64_t n,
                 std::int64_t cols)
{
    for (std::int64_t j = 0; j < cols; ++j) {
        double* x = rhs + j * ldb;
        if (lower_factor) {
            for (std::int64_t r = 0; r < n; ++r) {
                x[r] /= lower[r + r * lda];
                const double solved = x[r];
                const double* column = lower + r * lda;
                for (std::int64_t i = r + 1; i < n; ++i)
                    x[i] -= column[i] * solved;
            }
        } else {
            for (std::int64_t r = n - 1; r >= 0; --r) {
                double sum = x[r];
                const double* column = lower + r * lda;
                for (std::int64_t i = r + 1; i < n; ++i)
                    sum -= column[i] * x[i];
                x[r] = sum / lower[r + r * lda];
            }
        }
    }
}

bool fitsInt(std::int64_t value)
{
    return value >= 0 &&
           value <= static_cast<std::int64_t>(std::numeric_limits<int>::max());
}

#ifdef GPR_HAVE_OPENBLAS
bool sweepAgrees()
{
    constexpr int n = 96;
    constexpr int cols = 96;
    std::vector<double> lower(static_cast<std::size_t>(n) * n, 0.0);
    std::vector<double> rhs(static_cast<std::size_t>(n) * cols, 0.0);
    for (int j = 0; j < n; ++j) {
        lower[static_cast<std::size_t>(j + j * n)] = 1.25 + 0.01 * (j % 5);
        for (int i = j + 1; i < n; ++i)
            lower[static_cast<std::size_t>(i + j * n)] =
                ((i * 3 + j) % 11) * 0.01;
    }
    for (int i = 0; i < n * cols; ++i)
        rhs[static_cast<std::size_t>(i)] = 0.02 * (i % 13);
    const int panels[] = {1, static_cast<int>(std::min<std::int64_t>(kPanel, cols)),
                          cols};
    std::vector<double> reference;
    OneBlasThread guard;
    for (int panel : panels) {
        std::vector<double> trial = rhs;
        dtrsmPanels(lower.data(), n, true, trial.data(), n, n, cols, panel,
                    false);
        if (reference.empty()) {
            reference = std::move(trial);
            continue;
        }
        if (trial != reference) return false;
    }
    return true;
}
#endif

double& solveWallSeconds()
{
    static double seconds = 0.0;
    return seconds;
}
double& factorWallSeconds()
{
    static double seconds = 0.0;
    return seconds;
}
}  // namespace

std::int64_t teamPanelWidth()
{
    return kPanel;
}

bool teamPanelBitsIndependent()
{
#ifdef GPR_HAVE_OPENBLAS
    return sweepAgrees();
#else
    return true;
#endif
}

double teamSolveWallSeconds()
{
    return solveWallSeconds();
}

void teamSolveWallReset()
{
    solveWallSeconds() = 0.0;
}

void teamAddSolveWall(double seconds)
{
    if (seconds > 0.0) solveWallSeconds() += seconds;
}

double teamFactorWallSeconds()
{
    return factorWallSeconds();
}

void teamFactorWallReset()
{
    factorWallSeconds() = 0.0;
}

bool teamParallelPays(double flops)
{
    return parallelPays(flops);
}

bool teamCholeskyLower(double* lower, std::int64_t lda, std::int64_t n)
{
    if (n < 0 || (n > 0 && (lower == nullptr || lda < n))) return false;
    const auto factor_start = std::chrono::steady_clock::now();
    bool ok = false;
#ifdef GPR_HAVE_OPENBLAS
    if (fitsInt(n) && fitsInt(lda)) {
        OneBlasThread guard;
        int nn = static_cast<int>(n);
        int lda_i = static_cast<int>(lda);
        int info = 0;
        char uplo = 'L';
        dpotrf_(&uplo, &nn, lower, &lda_i, &info);
        ok = info == 0;
    } else
#endif
    {
        ok = fixed::choleskyLower(lower, lda, n);
    }
    factorWallSeconds() += std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - factor_start)
                               .count();
    return ok;
}

void teamSolveLower(const double* lower, std::int64_t lda, bool lower_factor,
                    double* rhs, std::int64_t ldb, std::int64_t n,
                    std::int64_t cols)
{
    if (n <= 0 || cols <= 0 || lower == nullptr || rhs == nullptr) return;
    const auto solve_start = std::chrono::steady_clock::now();
#ifdef GPR_HAVE_OPENBLAS
    if (fitsInt(n) && fitsInt(lda) && fitsInt(ldb) && fitsInt(cols)) {
        OneBlasThread guard;
        const bool parallel = parallelDtrsm(n, cols);
        const int panel = static_cast<int>(std::min<std::int64_t>(kPanel, cols));
        dtrsmPanels(lower, static_cast<int>(lda), lower_factor, rhs,
                    static_cast<int>(ldb), static_cast<int>(n),
                    static_cast<int>(cols), panel, parallel);
    } else
#endif
    {
        scalarSolve(lower, lda, lower_factor, rhs, ldb, n, cols);
    }
    solveWallSeconds() += std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - solve_start)
                              .count();
}

void teamSymmetricGram(const double* b, std::int64_t ldb, double* c,
                       std::int64_t ldc, std::int64_t n)
{
    if (n <= 0 || b == nullptr || c == nullptr) return;
    const auto gram_start = std::chrono::steady_clock::now();
#ifdef GPR_HAVE_OPENBLAS
    if (fitsInt(n) && fitsInt(ldb) && fitsInt(ldc)) {
        OneBlasThread guard;
        char trans_a = 'T';
        char trans_b = 'N';
        const double one = 1.0;
        const double zero = 0.0;
        int nn = static_cast<int>(n);
        int kk = nn;
        int ldb_i = static_cast<int>(ldb);
        int ldc_i = static_cast<int>(ldc);
        const bool parallel = parallelDtrsm(n, n);
        const int panel =
            static_cast<int>(std::min<std::int64_t>(kPanel, n));
        if (!parallel) {
            dgemm_(&trans_a, &trans_b, &nn, &nn, &kk, &one, b, &ldb_i, b,
                   &ldb_i, &zero, c, &ldc_i);
        } else {
#if defined(USE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (int i0 = 0; i0 < nn; i0 += panel) {
                int rows = std::min(panel, nn - i0);
                int cols = nn;
                int kdim = nn;
                dgemm_(&trans_a, &trans_b, &rows, &cols, &kdim, &one,
                       b + static_cast<std::int64_t>(i0) * ldb, &ldb_i, b,
                       &ldb_i, &zero, c + i0, &ldc_i);
            }
        }
    } else
#endif
    {
        for (std::int64_t j = 0; j < n; ++j) {
            for (std::int64_t i = 0; i < n; ++i) {
                double acc = 0.0;
                for (std::int64_t k = 0; k < n; ++k)
                    acc += b[k + i * ldb] * b[k + j * ldb];
                c[i + j * ldc] = acc;
            }
        }
    }
    solveWallSeconds() +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      gram_start)
            .count();
}

}  // namespace gpr::linalg
