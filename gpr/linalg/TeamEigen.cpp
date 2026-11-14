// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "TeamEigen.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <limits>
#include <vector>

#if defined(USE_OPENMP)
#include <omp.h>
#endif

namespace gpr::linalg {
namespace {

#ifdef GPR_HAVE_OPENBLAS
extern "C" void dsyevd_(char*, char*, int*, double*, int*, double*, double*,
                        int*, int*, int*, int*);

// Divide-and-conquer symmetric eigensolve. dsyevd runs on the OpenBLAS
// team configured by the caller. This function does not pin that team to
// one thread. Eigenvalues come back in ascending order.
bool reduceAndSolve(std::vector<double> a, int n, std::vector<double>& evals,
                    std::vector<double>& evecs)
{
    if (n <= 0) return false;
    char job = 'V';
    char up = 'L';
    int nn = n;
    int lda = n;
    int info = 0;
    std::vector<double> w(static_cast<std::size_t>(n));
    int lwork = -1;
    int liwork = -1;
    double work_query = 0.0;
    int iwork_query = 0;
    dsyevd_(&job, &up, &nn, a.data(), &lda, w.data(), &work_query, &lwork,
            &iwork_query, &liwork, &info);
    if (info != 0) return false;
    lwork = std::max(1, static_cast<int>(work_query));
    liwork = std::max(1, iwork_query);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    info = 0;
    dsyevd_(&job, &up, &nn, a.data(), &lda, w.data(), work.data(), &lwork,
            iwork.data(), &liwork, &info);
    if (info != 0) return false;
    evals = std::move(w);
    evecs = std::move(a);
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
