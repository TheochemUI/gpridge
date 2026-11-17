// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
//
// Compare the Eigen matrix triangular solve used by the serial GP backend
// with the linked BLAS DTRSM.  The production UMA build intentionally does
// not define EIGEN_USE_BLAS, so this isolates the possible ceiling of routing
// an already-batched variance right-hand side through BLAS-3.

#include <Eigen/Core>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

extern "C" void dtrsm_(const char* side, const char* uplo, const char* transa,
                        const char* diag, const int* m, const int* n,
                        const double* alpha, const double* a, const int* lda,
                        double* b, const int* ldb);

namespace {

using Clock = std::chrono::steady_clock;

double elapsed(const Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

Eigen::MatrixXd solveEigen(const Eigen::MatrixXd& lower,
                           const Eigen::MatrixXd& rhs)
{
    return lower.triangularView<Eigen::Lower>().solve(rhs);
}

Eigen::MatrixXd solveBlas(const Eigen::MatrixXd& lower,
                          const Eigen::MatrixXd& rhs)
{
    Eigen::MatrixXd solved = rhs;
    const int rows = static_cast<int>(solved.rows());
    const int columns = static_cast<int>(solved.cols());
    const int leading = rows;
    const double one = 1.0;
    dtrsm_("L", "L", "N", "N", &rows, &columns, &one, lower.data(), &leading,
           solved.data(), &leading);
    return solved;
}

template <class Solve>
double timeSolve(const Eigen::MatrixXd& lower, const Eigen::MatrixXd& rhs,
                 int repetitions, Solve&& solve, double& checksum)
{
    const auto start = Clock::now();
    for (int repetition = 0; repetition < repetitions; ++repetition) {
        const Eigen::MatrixXd result = solve(lower, rhs);
        checksum += result((repetition * 17) % result.rows(),
                           (repetition * 13) % result.cols());
    }
    return elapsed(start);
}

}  // namespace

int main(int argc, char** argv)
{
    const int order = argc > 1 ? std::atoi(argv[1]) : 820;
    const int right_hand_sides = argc > 2 ? std::atoi(argv[2]) : 1722;
    const int repetitions = argc > 3 ? std::atoi(argv[3]) : 8;
    const bool blas_first = argc > 4 && std::strcmp(argv[4], "blas-first") == 0;
    if (order <= 0 || right_hand_sides <= 0 || repetitions <= 0) return 2;

    std::mt19937_64 random(0x5a17);
    std::normal_distribution<double> normal;
    Eigen::MatrixXd lower = Eigen::MatrixXd::Zero(order, order);
    Eigen::MatrixXd rhs(order, right_hand_sides);
    for (int column = 0; column < order; ++column) {
        lower(column, column) = 2.0 + std::abs(normal(random));
        for (int row = column + 1; row < order; ++row)
            lower(row, column) = 0.01 * normal(random);
    }
    for (Eigen::Index i = 0; i < rhs.size(); ++i) rhs.data()[i] = normal(random);

    const Eigen::MatrixXd eigen_reference = solveEigen(lower, rhs);
    const Eigen::MatrixXd blas_reference = solveBlas(lower, rhs);
    const double relative_difference =
        (eigen_reference - blas_reference).norm() /
        std::max(1.0, eigen_reference.norm());

    double checksum = 0.0;
    double eigen_seconds = 0.0;
    double blas_seconds = 0.0;
    if (blas_first) {
        blas_seconds =
            timeSolve(lower, rhs, repetitions, solveBlas, checksum);
        eigen_seconds =
            timeSolve(lower, rhs, repetitions, solveEigen, checksum);
    } else {
        eigen_seconds =
            timeSolve(lower, rhs, repetitions, solveEigen, checksum);
        blas_seconds =
            timeSolve(lower, rhs, repetitions, solveBlas, checksum);
    }
    std::printf(
        "order=%d rhs=%d reps=%d order_first=%s eigen_s=%.9f dtrsm_s=%.9f "
        "speedup=%.6f relative_difference=%.17g checksum=%.17g\n",
        order, right_hand_sides, repetitions,
        blas_first ? "dtrsm" : "eigen", eigen_seconds, blas_seconds,
        eigen_seconds / blas_seconds, relative_difference, checksum);
    return std::isfinite(checksum) && std::isfinite(relative_difference) ? 0 : 1;
}
