// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <cstdint>

namespace gpr::linalg {

class CovarianceEquilibration;

/// @brief Factor the equilibrated lower triangle and restore physical units.
bool hostCholesky(const Eigen::MatrixXd& covariance,
                  const CovarianceEquilibration& scaling, Eigen::MatrixXd& out);

/// @brief Solve a triangular system with a single vector or a block of columns.
Eigen::VectorXd hostSolveVector(const Eigen::MatrixXd& lower, bool forward,
                                Eigen::VectorXd rhs);
Eigen::MatrixXd hostSolveMatrix(const Eigen::MatrixXd& lower, bool forward,
                                Eigen::MatrixXd rhs);

/// @brief Form the symmetric inverse from a physical lower factor.
Eigen::MatrixXd hostCholeskyInverse(const Eigen::MatrixXd& lower);

/// @brief Sum the diagonal of a square matrix exactly and round once.
double hostTrace(const Eigen::MatrixXd& matrix);

/// @brief Round the Frobenius product once with rgsafemath.
double hostTraceProduct(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b);

/// @brief Smallest matrix order for the blocked lower factorization.
[[nodiscard]] std::int64_t teamPanelWidth();

/// @brief The worker count does not alter the order of panel operations.
[[nodiscard]] bool teamPanelBitsIndependent();

/// Wall time accumulated by dense and distributed triangular solves since
/// the last reset.
[[nodiscard]] double teamSolveWallSeconds();
void teamSolveWallReset();

/// Adds the wall of its scope to the factor or the solve total. A scope
/// opened inside another one on the same thread adds nothing, so a
/// distributed factor whose tiles call another timed kernel counts once.
class KernelWall {
public:
    enum class Kind { Factor, Solve };
    explicit KernelWall(Kind kind) noexcept;
    ~KernelWall();
    KernelWall(const KernelWall&) = delete;
    KernelWall& operator=(const KernelWall&) = delete;

private:
    Kind kind_;
    bool outermost_;
    std::int64_t start_ns_;
};

/// The three kernels below run on configuredLinalgThreads() workers of the
/// tile pool. Each worker owns whole blocks of Eigen's own blocking, so the
/// bits do not follow the thread count.

/// C = B^T B for a column-major B. The product is Eigen's blocked product,
/// compiled without a BLAS kernel, so the bits do not follow OPENBLAS_CORETYPE.
void teamSymmetricGram(const double* b, std::int64_t ldb, double* c,
                       std::int64_t ldc, std::int64_t n);

/// Wall time accumulated by dense and distributed Cholesky factors since
/// the last reset.
[[nodiscard]] double teamFactorWallSeconds();
void teamFactorWallReset();

/// False. Vendor BLAS already uses the affinity count, so this function
/// does not start a second team. The flop argument is ignored. There is
/// no cutoff and no saved clock.
[[nodiscard]] bool teamParallelPays(double flops);

/// Lower Cholesky of a column-major matrix. Only the lower triangle is read
/// and written. The factor is Eigen's blocked Cholesky, compiled without a
/// BLAS kernel. Returns false when a pivot is not positive; the matrix may
/// then be partly overwritten.
bool teamCholeskyLower(double* lower, std::int64_t lda, std::int64_t n);

/// Solves L X = B (lower == true) or L^T X = B, L stored lower-triangular
/// and column-major. The substitution is Eigen's blocked triangular solve,
/// compiled without a BLAS kernel.
void teamSolveLower(const double* lower, std::int64_t lda, bool lower_factor,
                    double* rhs, std::int64_t ldb, std::int64_t n,
                    std::int64_t cols);

/// The solve above for one right-hand side held as a vector. It runs
/// Eigen's matrix-vector triangular sweep, the kernel a serial build runs
/// on a vector, so a vector solve has the same bits in every build. A
/// one-column matrix goes to teamSolveLower and its blocked matrix kernel.
void teamSolveLowerVector(const double* lower, std::int64_t lda,
                          bool lower_factor, double* rhs, std::int64_t n);

inline bool teamCholeskyLower(Eigen::Ref<Eigen::MatrixXd> lower)
{
    if (lower.rows() != lower.cols()) return false;
    return teamCholeskyLower(lower.data(), lower.outerStride(), lower.rows());
}

inline void teamSolveLower(const Eigen::Ref<const Eigen::MatrixXd>& lower,
                           bool lower_factor, Eigen::Ref<Eigen::MatrixXd> rhs)
{
    teamSolveLower(lower.data(), lower.outerStride(), lower_factor, rhs.data(),
                   rhs.outerStride(), lower.rows(), rhs.cols());
}

inline void teamSolveLowerVector(const Eigen::Ref<const Eigen::MatrixXd>& lower,
                                 bool lower_factor,
                                 Eigen::Ref<Eigen::VectorXd> rhs)
{
    teamSolveLowerVector(lower.data(), lower.outerStride(), lower_factor,
                         rhs.data(), lower.rows());
}

}  // namespace gpr::linalg
