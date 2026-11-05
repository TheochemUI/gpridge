// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#include "TeamFactor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

// The diagonal block is 32 columns. Thirty-two is the smallest block the
// reduction treats as a matrix update rather than a vector update. It is
// not a cache size, a core count, or a training-grid order.
constexpr int kAlgoBlock = 32;


int teamNow()
{
#if defined(USE_OPENMP)
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

// No clock and no saved rate. A team is used only when every thread
// receives at least sixteen mebiflops. Shorter work stays on the serial
// call, so the team cannot lose to one thread on a short region.
bool parallelPays(double flops)
{
#if !defined(USE_OPENMP)
    (void)flops;
    return false;
#else
    if (flops <= 0.0 || omp_in_parallel()) return false;
    const int team = teamNow();
    if (team <= 1) return false;
    return flops >= static_cast<double>(team) * 16777216.0;
#endif
}

bool parallelDtrsm(std::int64_t n, std::int64_t cols)
{
    if (n <= 0 || cols <= 1) return false;
    const double flops = static_cast<double>(n) * static_cast<double>(n) *
                         static_cast<double>(cols);
    if (!parallelPays(flops)) return false;
    return cols >= teamNow();
}

int equalShare(int cols)
{
    const int team = std::max(1, teamNow());
    return std::max(1, (cols + team - 1) / team);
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
    // cols is larger than the equal share of a four-thread team, so the
    // panelled loop runs. parallel is true for every width.
    constexpr int n = 128;
    constexpr int cols = 192;
    constexpr int team = 4;
    const int share = std::max(1, cols / team);
    static_assert(cols > cols / team, "the sweep has more columns than one share");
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
    const int panels[] = {1, share, cols};
#if defined(USE_OPENMP)
    const int saved = omp_get_max_threads();
    omp_set_num_threads(team);
#endif
    std::vector<double> reference;
    OneBlasThread guard;
    bool agree = cols > share;
    for (int panel : panels) {
        if (!(cols > panel) && panel != cols) agree = false;
        std::vector<double> trial = rhs;
        dtrsmPanels(lower.data(), n, true, trial.data(), n, n, cols, panel,
                    true);
        if (reference.empty()) {
            reference = std::move(trial);
            continue;
        }
        if (trial != reference) agree = false;
    }
#if defined(USE_OPENMP)
    omp_set_num_threads(saved);
#endif
    std::fprintf(stdout,
                 "panel_sweep n=%d cols=%d widths=%d,%d,%d parallel=1 match=%d\n",
                 n, cols, panels[0], panels[1], panels[2], agree ? 1 : 0);
    std::fflush(stdout);
    return agree;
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
    return kAlgoBlock;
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
        const int panel = equalShare(cols);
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
            equalShare(nn);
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
