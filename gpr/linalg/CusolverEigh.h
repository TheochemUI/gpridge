// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file CusolverEigh.h
 * @brief Runtime-dlopen'd cuSOLVER dense symmetric eigensolver (syevd).
 *
 * The runtime loader serves both local and distributed builds. cuSOLVER
 * supplies a candidate spectrum. rgsafemath encloses the eigenvalues
 * and the components of the associated unit vectors before publication.
 * A missing device, a solver failure or an inconclusive bound returns
 * control to the host eigensolver.
 */

#ifndef GPR_LINALG_CUSOLVER_EIGH_H_
#define GPR_LINALG_CUSOLVER_EIGH_H_

#include <Eigen/Dense>
#include <cstddef>
#include <cstdint>

namespace gpr {
namespace linalg {

/// @brief Sizes at which a host-resident operation transfers its operands.
/// Decisions depend only on shape, including for a repeated run on another
/// node.
struct DenseDeviceDispatch {
    static constexpr int minProductOrder = 128;
    static constexpr int minFactorOrder = 96;
    static constexpr int minBlockOrder = 64;
    static constexpr int minNarrowOrder = 512;

    static constexpr bool factor(Eigen::Index order) noexcept
    {
        return order >= minFactorOrder;
    }

    static constexpr bool solve(Eigen::Index order,
                                Eigen::Index columns) noexcept
    {
        return columns > 0 &&
               (order >= minNarrowOrder ||
                (order >= minBlockOrder && columns >= minBlockOrder));
    }
};

class CusolverEighLib {
public:
    static CusolverEighLib& instance();

    /// True if the cuSOLVER + cudart symbols loaded and a CUDA device is
    /// usable. When false, allEigenpairs() always returns false.
    [[nodiscard]] bool available() const noexcept;

    /// @brief Trace loader errors and inconclusive rounding checks on stderr.
    /// Set the reporting level before the first solve.
    static void setVerbose(bool verbose) noexcept;

    /// @brief Certified symmetric eigendecomposition via cusolverDnDsyevd.
    /// The input must be finite and symmetric in both triangles. On success
    /// evals is ascending and evecs contains the signed unit columns.
    /// On failure the caller's outputs are unchanged.
    [[nodiscard]] bool allEigenpairs(const Eigen::MatrixXd& sym,
                                     Eigen::VectorXd& evals,
                                     Eigen::MatrixXd& evecs) const;

    /// @brief Return the same certified values, discarding the vectors.
    [[nodiscard]] bool allEigenvalues(const Eigen::MatrixXd& sym,
                                      Eigen::VectorXd& evals) const;

    /// Dense lower-triangular Cholesky factorization A = L L^T via
    /// cusolverDnDpotrf, reusing the process-lifetime cuSOLVER handle and
    /// grow-only scratch pool.
    [[nodiscard]] bool choleskyLower(const Eigen::MatrixXd& sym,
                                     Eigen::MatrixXd& L) const;

    /// C = A * B via cublasDgemm. Column-major end to end, no transposes.
    /// Returns false below the dispatch floor or on any device error (the
    /// caller falls back to the Eigen product).
    [[nodiscard]] bool gemmNN(const Eigen::MatrixXd& A,
                              const Eigen::MatrixXd& B,
                              Eigen::MatrixXd& C) const;

    /// Symmetric rank-k update C = A * A^T (full symmetric matrix populated
    /// from the lower triangle computed by cublasDsyrk).
    [[nodiscard]] bool syrkAAt(const Eigen::MatrixXd& A,
                               Eigen::MatrixXd& C) const;

    /// Solve L X = B in place for a lower-triangular L that stays on the
    /// device between calls: the factor is uploaded when `epoch` or its
    /// order changes and reused otherwise, so a run of posterior variance
    /// queries against one training factor pays the upload once. Returns
    /// false below the dispatch floor or on any device error (the caller
    /// falls back to the Eigen triangular solve; B is then untouched).
    [[nodiscard]] bool trsmLowerResident(std::uint64_t epoch,
                                         const Eigen::MatrixXd& L,
                                         Eigen::MatrixXd& B) const;

    /// High-water device scratch bytes currently held across pooled buffers.
    [[nodiscard]] std::size_t peakScratchBytes() const noexcept;

private:
    CusolverEighLib();
    ~CusolverEighLib();
    CusolverEighLib(const CusolverEighLib&) = delete;
    CusolverEighLib& operator=(const CusolverEighLib&) = delete;

    struct Impl;
    Impl* impl_;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_CUSOLVER_EIGH_H_
