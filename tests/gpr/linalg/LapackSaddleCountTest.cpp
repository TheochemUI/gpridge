// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The linked LAPACK and the distro reference LAPACK both solve the same
// symmetric saddle Hessian. Their raw eigenvectors differ in sign, and a
// near-zero curvature can change sign inside the backward error. The saddle
// step follows the canonical negative mode, so the number of gradient
// evaluations must be the same library either way.

#include <dlfcn.h>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "gpr/linalg/CanonicalEigen.h"

namespace {

using dsyevr_t = void (*)(const char*, const char*, const char*, const int*,
                          double*, const int*, const double*, const double*,
                          const int*, const int*, const double*, int*, double*,
                          double*, const int*, int*, double*, const int*, int*,
                          const int*, int*);

struct Gradient {
    double x;
    double y;
};

Gradient force(double x, double y)
{
    // V = -x^2/2 + x^4/4 + 0.15 x^3 + y^2/2, rotated by a fixed angle so
    // the negative eigenvector is not a coordinate axis.
    constexpr double c = 0.8;
    constexpr double s = 0.6;
    const double u = c * x + s * y;
    const double v = -s * x + c * y;
    const double du = -u + u * u * u + 0.45 * u * u;
    const double dv = v;
    return {c * du - s * dv, s * du + c * dv};
}

Eigen::Matrix2d hessian(double x, double y)
{
    constexpr double c = 0.8;
    constexpr double s = 0.6;
    const double u = c * x + s * y;
    const double duu = -1.0 + 3.0 * u * u + 0.9 * u;
    Eigen::Matrix2d local = Eigen::Matrix2d::Zero();
    local(0, 0) = duu;
    local(1, 1) = 1.0;
    Eigen::Matrix2d rotation;
    rotation << c, s, -s, c;
    return rotation.transpose() * local * rotation;
}

bool eigenpairs(dsyevr_t solve, const Eigen::MatrixXd& sym,
                Eigen::VectorXd& evals, Eigen::MatrixXd& evecs)
{
    const int n = static_cast<int>(sym.rows());
    Eigen::MatrixXd a = sym;
    evals.resize(n);
    evecs.resize(n, n);
    std::vector<int> isuppz(static_cast<std::size_t>(std::max(1, 2 * n)));
    const char jobz = 'V';
    const char range = 'A';
    const char uplo = 'L';
    const int lda = n;
    const int ldz = n;
    const int il = 1;
    const int iu = n;
    const double vl = 0.0;
    const double vu = 0.0;
    const double abstol = 0.0;
    int m = 0;
    int info = 0;
    int lwork = -1;
    int liwork = -1;
    double work_query = 0.0;
    int iwork_query = 0;
    solve(&jobz, &range, &uplo, &n, a.data(), &lda, &vl, &vu, &il, &iu, &abstol,
          &m, evals.data(), evecs.data(), &ldz, isuppz.data(), &work_query,
          &lwork, &iwork_query, &liwork, &info);
    if (info != 0) return false;
    lwork = std::max(1, static_cast<int>(std::ceil(work_query)));
    liwork = std::max(1, iwork_query);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    a = sym;
    info = 0;
    m = 0;
    solve(&jobz, &range, &uplo, &n, a.data(), &lda, &vl, &vu, &il, &iu, &abstol,
          &m, evals.data(), evecs.data(), &ldz, isuppz.data(), work.data(),
          &lwork, iwork.data(), &liwork, &info);
    if (info != 0 || m != n) return false;
    gpr::linalg::canonicalizeEigenpairs(evals, evecs);
    return true;
}

/// Gradient evaluations until the force is under the tolerance, stepping
/// along the canonical negative mode.
int saddleOracleCalls(dsyevr_t solve)
{
    double x = 0.15;
    double y = 0.02;
    const double step = 0.2;
    const double tolerance = 0.05;
    for (int call = 1; call <= 40; ++call) {
        const Gradient g = force(x, y);
        const double norm = std::hypot(g.x, g.y);
        if (norm < tolerance) return call;
        Eigen::VectorXd evals;
        Eigen::MatrixXd evecs;
        if (!eigenpairs(solve, hessian(x, y), evals, evecs)) return -1;
        double scale = 0.0;
        for (Eigen::Index i = 0; i < evals.size(); ++i)
            scale = std::max(scale, std::abs(evals(i)));
        if (!gpr::linalg::curvatureIsNegative(evals(0), scale, evals.size()))
            return call;
        const Eigen::Index mode = 0;
        x += step * evecs(0, mode);
        y += step * evecs(1, mode);
    }
    return -1;
}

dsyevr_t symbolOf(void* handle)
{
    return reinterpret_cast<dsyevr_t>(dlsym(handle, "dsyevr_"));
}

}  // namespace

TEST(LapackSaddleCount, OpenBlasAndReferenceTakeTheSameSteps)
{
    // The search library links one LAPACK. Opening it by soname yields that
    // dsyevr_. The distro file is the reference implementation.
    void* linked_lib = dlopen("libgpr_optim.so", RTLD_NOW | RTLD_LOCAL);
    const dsyevr_t openblas =
        linked_lib == nullptr ? nullptr : symbolOf(linked_lib);
    void* reference_lib =
        dlopen("/usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3.12.0",
               RTLD_NOW | RTLD_LOCAL);
    if (reference_lib == nullptr)
        reference_lib = dlopen("/usr/lib/x86_64-linux-gnu/liblapack.so.3",
                               RTLD_NOW | RTLD_LOCAL);
    if (openblas == nullptr || reference_lib == nullptr) {
        GTEST_SKIP() << "linked dsyevr_ and the reference liblapack are both "
                        "required";
    }
    const dsyevr_t reference = symbolOf(reference_lib);
    if (reference == nullptr || reference == openblas) {
        GTEST_SKIP() << "reference dsyevr_ is not a distinct library";
    }

    const int openblas_calls = saddleOracleCalls(openblas);
    const int reference_calls = saddleOracleCalls(reference);
    EXPECT_GT(openblas_calls, 0);
    EXPECT_EQ(openblas_calls, reference_calls);

    // A singular value that straddles the cutoff by less than the backward
    // error is the same rank for both solvers.
    Eigen::VectorXd just_above(3);
    Eigen::VectorXd just_below(3);
    just_above << 1.0, 1e-8, 1e-8 * (1.0 + 1e-15);
    just_below << 1.0, 1e-8, 1e-8 * (1.0 - 1e-15);
    const double cutoff = 1e-8;
    EXPECT_EQ(gpr::linalg::resolvedSingularRank(just_above, cutoff),
              gpr::linalg::resolvedSingularRank(just_below, cutoff));
}

// A large eigenvalue must not widen the component tie. The unique maximum
// here is the second entry; an eigenvalue-scale floor swallows it and
// leaves that entry negative.
TEST(CanonicalEigenSign, LargeEigenvalueDoesNotHideNegativeMaximum)
{
    Eigen::VectorXd evals(1);
    evals << 1.0e20;
    Eigen::MatrixXd evecs(2, 1);
    evecs(0, 0) = 1.0e-16;
    evecs(1, 0) = -1.0;
    gpr::linalg::canonicalizeEigenpairs(evals, evecs);
    EXPECT_GT(evecs(1, 0), 0.0);
    EXPECT_EQ(evals(0), 1.0e20);
}
