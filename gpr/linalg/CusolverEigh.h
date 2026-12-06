// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file CusolverEigh.h
 * @brief Runtime-dlopen'd cuSOLVER dense symmetric eigensolver (syevd).
 *
 * This is a drop-in GPU accelerator for the dense symmetric eigendecomposition
 * on the GPR critical path: the rank-N dual-kernel HS-SVD eigensolve that
 * StableBasisND runs once per outer iteration. For the large-molecule cells
 * (dim ~ 60, design rows ~ 7000, rank ~ 6000) that eigensolve is the campaign
 * bottleneck and dominates wall time; cusolverDnDsyevd moves
 * it onto the A100 with no change to the math (same all-eigenpairs ascending
 * decomposition as Eigen SelfAdjointEigenSolver / LAPACK dsyevr range 'A').
 *
 * Deliberately NOT wired through the compile-time linalg_backend macro
 * (Backend.h): the production campaign build is GPR_LINALG_SCALAPACK, which is
 * mutually exclusive with GPR_LINALG_CUSOLVER. Instead this mirrors the
 * LapackRrrLib dlopen pattern in StableBasis.cpp -- libcusolver / libcudart are
 * loaded at runtime, so the same binary GPU-accelerates where the CUDA runtime
 * is present (build-gpu-scalapack on A100 nodes) and transparently falls back
 * to LAPACK MRRR / Eigen where it is not (CPU-only builds link nothing CUDA).
 *
 * available() reports whether the cuSOLVER + CUDA runtime symbols loaded AND a
 * CUDA device is usable. allEigenpairs() returns false on any device error so
 * the caller falls through to the CPU eigensolve; it never aborts.
 */

#ifndef GPR_LINALG_CUSOLVER_EIGH_H_
#define GPR_LINALG_CUSOLVER_EIGH_H_

#include <Eigen/Dense>
#include <cstddef>
#include <cstdint>

namespace gpr {
namespace linalg {

class CusolverEighLib {
public:
    static CusolverEighLib& instance();

    /// True if the cuSOLVER + cudart symbols loaded and a CUDA device is
    /// usable. When false, allEigenpairs() always returns false.
    [[nodiscard]] bool available() const noexcept;

    /// Loader/step chatter on stderr. Wired from the GP report_level
    /// (>= 3); failures print regardless of this flag. Set before the
    /// first available()/allEigenpairs() call to cover dlopen loading.
    static void setVerbose(bool verbose) noexcept;

    /// Full symmetric eigendecomposition via cusolverDnDsyevd.
    ///
    /// On success @p evals holds all eigenvalues in ASCENDING order and
    /// @p evecs the corresponding orthonormal eigenvectors as columns
    /// (matching Eigen::SelfAdjointEigenSolver and LAPACK dsyevr range 'A').
    /// @p sym must be square; only its lower triangle is read. Returns false
    /// on any device/solver error (the caller falls back to the CPU path).
    [[nodiscard]] bool allEigenpairs(const Eigen::MatrixXd& sym,
                                     Eigen::VectorXd& evals,
                                     Eigen::MatrixXd& evecs) const;

    /// Eigenvalues-only symmetric eigensolve via cusolverDnDsyevd
    /// (CUSOLVER_EIG_MODE_NOVECTOR), skipping eigenvector back-transformation.
    /// Returns eigenvalues in ASCENDING order.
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
