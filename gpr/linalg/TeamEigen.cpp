// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem

#include "TeamEigen.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <limits>
#include <vector>

#ifdef GPR_HAVE_OPENBLAS
extern "C" int openblas_get_num_threads();
extern "C" void openblas_set_num_threads(int);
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
    // LAPACK dsyevd on one BLAS thread. A second BLAS team would change the
    // reduction order inside the tridiagonal product, so the OpenMP team
    // does not own this call. The same one-thread call runs at every team
    // size, and the eigenpairs match.
    const OneProductThread product_thread;
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i)
            a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n] =
                sym(i, j);
    }
    std::vector<double> w(static_cast<std::size_t>(n));
    int info = 0;
    int lwork = -1;
    int liwork = -1;
    double work_query = 0.0;
    int iwork_query = 0;
    char jobz = 'V';
    char uplo = 'L';
    int n_arg = n;
    int lda = n;
    dsyevd_(&jobz, &uplo, &n_arg, a.data(), &lda, w.data(), &work_query, &lwork,
            &iwork_query, &liwork, &info);
    if (info != 0) return false;
    lwork = std::max(1, static_cast<int>(work_query));
    liwork = std::max(1, iwork_query);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    info = 0;
    n_arg = n;
    lda = n;
    dsyevd_(&jobz, &uplo, &n_arg, a.data(), &lda, w.data(), work.data(), &lwork,
            iwork.data(), &liwork, &info);
    if (info != 0) return false;
    evals.resize(n);
    evecs.resize(n, n);
    for (int i = 0; i < n; ++i) evals(i) = w[static_cast<std::size_t>(i)];
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i)
            evecs(i, j) =
                a[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n];
    }
    return true;
#endif
}

}  // namespace gpr::linalg
