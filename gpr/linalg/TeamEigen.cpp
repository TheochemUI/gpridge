// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem

#include "TeamEigen.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <limits>
#include <vector>

#if defined(USE_OPENMP)
#include <omp.h>
#endif

#ifdef GPR_HAVE_OPENBLAS
extern "C" int openblas_get_num_threads();
extern "C" void openblas_set_num_threads(int);
extern "C" int dlatrd_(char*, int*, int*, double*, int*, double*, double*,
                       double*, int*);
extern "C" void dsytd2_(char*, int*, double*, int*, double*, double*, double*,
                        int*);
extern "C" void dstevd_(char*, int*, double*, double*, double*, int*, double*,
                        int*, int*, int*, int*);
#endif

namespace gpr::linalg {
namespace {

#ifdef GPR_HAVE_OPENBLAS
class OneProductThread {
public:
    OneProductThread()
    {
        saved_ = openblas_get_num_threads();
        if (saved_ != 1) openblas_set_num_threads(1);
    }
    ~OneProductThread()
    {
        if (saved_ != 1) openblas_set_num_threads(saved_);
    }
    OneProductThread(const OneProductThread&) = delete;
    OneProductThread& operator=(const OneProductThread&) = delete;

private:
    int saved_ = 1;
};

// Thirty-two columns is the reduction's diagonal block. Sixty-four rows is
// the trailing update tile, twice that block. Neither number is a cache
// size or a core count. The same tiles run at every team size.
constexpr int kReduceBlock = 32;
constexpr int kUpdateTile = 64;

bool reduceAndSolve(std::vector<double> a, int n, std::vector<double>& evals,
                    std::vector<double>& evecs)
{
    const OneProductThread one_thread;
    int lda = n;
    char up = 'L';
    std::vector<double> d(static_cast<std::size_t>(n));
    std::vector<double> e(static_cast<std::size_t>(n), 0.0);
    std::vector<double> tau(static_cast<std::size_t>(n), 0.0);
    int i = 0;
    while (n - i > kReduceBlock + 1) {
        int m = n - i;
        int kb = std::min(kReduceBlock, m - 1);
        std::vector<double> w(static_cast<std::size_t>(m) * kb);
        std::vector<double> ee(static_cast<std::size_t>(m));
        std::vector<double> tt(static_cast<std::size_t>(m));
        int ldw = m;
        double* panel = a.data() + i + static_cast<std::size_t>(i) * n;
        dlatrd_(&up, &m, &kb, panel, &lda, ee.data(), tt.data(), w.data(),
                &ldw);
        for (int j = 0; j < kb; ++j) {
            d[static_cast<std::size_t>(i + j)] =
                panel[j + static_cast<std::size_t>(j) * lda];
            tau[static_cast<std::size_t>(i + j)] = tt[static_cast<std::size_t>(j)];
            e[static_cast<std::size_t>(i + j)] = ee[static_cast<std::size_t>(j)];
        }
        const int trail = m - kb;
        if (trail > 0) {
            double* v = panel + kb;
            double* ww = w.data() + kb;
#if defined(USE_OPENMP)
            const bool parallel_tiles =
                trail >= kUpdateTile * omp_get_max_threads();
#pragma omp parallel for schedule(static) if (parallel_tiles)
#endif
            for (int i0 = 0; i0 < trail; i0 += kUpdateTile) {
                const int rows = std::min(kUpdateTile, trail - i0);
                std::vector<double> tmp(static_cast<std::size_t>(rows) * trail);
                char trans_a = 'N';
                char trans_b = 'T';
                const double one = 1.0;
                const double zero = 0.0;
                dgemm_(&trans_a, &trans_b, &rows, &trail, &kb, &one, v + i0,
                       &lda, ww, &ldw, &zero, tmp.data(), &rows);
                dgemm_(&trans_a, &trans_b, &rows, &trail, &kb, &one, ww + i0,
                       &ldw, v, &lda, &one, tmp.data(), &rows);
                for (int c = 0; c < trail; ++c) {
                    for (int r = 0; r < rows; ++r) {
                        if (i0 + r < c) continue;
                        panel[(kb + i0 + r) +
                              static_cast<std::size_t>(kb + c) * lda] -=
                            tmp[static_cast<std::size_t>(r) +
                                static_cast<std::size_t>(c) * rows];
                    }
                }
            }
        }
        i += kb;
    }
    int m = n - i;
    if (m > 0) {
        int info = 0;
        double* tail = a.data() + i + static_cast<std::size_t>(i) * n;
        std::vector<double> dd(static_cast<std::size_t>(m));
        std::vector<double> ee(static_cast<std::size_t>(std::max(1, m)));
        std::vector<double> tt(static_cast<std::size_t>(m));
        dsytd2_(&up, &m, tail, &lda, dd.data(), ee.data(), tt.data(), &info);
        if (info != 0) return false;
        for (int j = 0; j < m; ++j) {
            d[static_cast<std::size_t>(i + j)] = dd[static_cast<std::size_t>(j)];
            tau[static_cast<std::size_t>(i + j)] = tt[static_cast<std::size_t>(j)];
            if (j < m - 1)
                e[static_cast<std::size_t>(i + j)] = ee[static_cast<std::size_t>(j)];
        }
    }
    std::vector<double> sub(static_cast<std::size_t>(std::max(1, n - 1)), 0.0);
    for (int j = 0; j < n - 1; ++j) sub[static_cast<std::size_t>(j)] = e[static_cast<std::size_t>(j)];
    std::vector<double> z(static_cast<std::size_t>(n) * n, 0.0);
    int info = 0;
    int lwork = -1;
    int liwork = -1;
    int iquery = 0;
    double work_query = 0.0;
    char job = 'V';
    int nn = n;
    dstevd_(&job, &nn, d.data(), sub.data(), z.data(), &nn, &work_query, &lwork,
            &iquery, &liwork, &info);
    if (info != 0) return false;
    lwork = std::max(1, static_cast<int>(work_query));
    liwork = std::max(1, iquery);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    info = 0;
    dstevd_(&job, &nn, d.data(), sub.data(), z.data(), &nn, work.data(), &lwork,
            iwork.data(), &liwork, &info);
    if (info != 0) return false;
    int lwork2 = -1;
    double work2_query = 0.0;
    info = 0;
    char side = 'L';
    char trans = 'N';
    dormtr_(&side, &up, &trans, &nn, &nn, a.data(), &nn, tau.data(), z.data(),
            &nn, &work2_query, &lwork2, &info);
    if (info != 0) return false;
    lwork2 = std::max(1, static_cast<int>(work2_query));
    std::vector<double> work2(static_cast<std::size_t>(lwork2));
    info = 0;
    dormtr_(&side, &up, &trans, &nn, &nn, a.data(), &nn, tau.data(), z.data(),
            &nn, work2.data(), &lwork2, &info);
    if (info != 0) return false;
    evals = std::move(d);
    evecs = std::move(z);
    return true;
}
#endif

}  // namespace

bool teamDivideConquerEigen(const Eigen::MatrixXd& sym, Eigen::VectorXd& evals,
                            Eigen::MatrixXd& evecs)
{
    if (sym.rows() != sym.cols()) return false;
    if (sym.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return false;
    const int n = static_cast<int>(sym.rows());
    if (n == 0) {
        evals.resize(0);
        evecs.resize(0, 0);
        return true;
    }
#ifndef GPR_HAVE_OPENBLAS
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(sym);
    if (solver.info() != Eigen::Success) return false;
    evals = solver.eigenvalues();
    evecs = solver.eigenvectors();
    return true;
#else
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n] =
                sym(i, j);
    std::vector<double> values;
    std::vector<double> vectors;
    if (!reduceAndSolve(std::move(a), n, values, vectors)) return false;
    evals.resize(n);
    evecs.resize(n, n);
    for (int i = 0; i < n; ++i) evals(i) = values[static_cast<std::size_t>(i)];
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            evecs(i, j) =
                vectors[static_cast<std::size_t>(i) +
                        static_cast<std::size_t>(j) * n];
    return true;
#endif
}

}  // namespace gpr::linalg
