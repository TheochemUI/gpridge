// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// Low-rank solver for the gradient-enhanced GP: pivoted partial Cholesky of the
// (PSD, numerically low-rank) training kernel K + a Woodbury noisy solve. This
// is the fast np=1 GP core (#88, vissue GPOptim-nzih): O(nobs^2 r) instead of
// the HS-SVD eigen-form's O(nobs * N_modes * r) (N_modes = 2925 Mercer
// functions at degree 24), since it works on the nobs x nobs kernel directly --
// no Mercer modes. It never factors the full ill-conditioned K to completion:
// the pivoted factorization stops at the numerical rank, dropping the tiny tail
// eigenvalues that carry the conditioning, and the Woodbury inner system is
// sigma^2-regularized. Math: scripts/derive_rank_reduction.py (Woodbury
// identity verified in SymPy); Fine-Scheinberg 2001; Harbrecht-Peters-Schneider
// 2012 (||K - L L^T||_tr = sum of dropped pivots); Williams-Seeger 2001.

#ifndef GPR_ML_GP_LOW_RANK_SOLVE_H_
#define GPR_ML_GP_LOW_RANK_SOLVE_H_

#include <Eigen/Core>

namespace gpr {

// Pivoted partial Cholesky of a symmetric PSD matrix K (nobs x nobs):
//   K ~ L L^T,   L in R^{nobs x r},  with greedy diagonal-residual pivoting.
// Stops when the largest residual diagonal <= rtol * trace0 (relative tail
// energy) or r == max_rank. The factor L holds the kept Cholesky columns in the
// PIVOTED order mapped back to original rows (L is lower-trapezoidal up to the
// pivot permutation, but stored in original-row layout so L L^T ~ K directly).
// Returns the achieved rank r. K is read-only; an O(nobs^2) scratch copy of the
// residual is used internally.
class LowRankCholesky {
public:
    // Factorize K -> L (nobs x rank). rtol is the relative trace-residual stop;
    // max_rank caps the rank (<=0 means nobs).
    void factorize(const Eigen::MatrixXd& K, double rtol = 1e-12,
                   int max_rank = 0);

    int rank() const
    {
        return static_cast<int>(L_.cols());
    }
    Eigen::Index numObs() const
    {
        return L_.rows();
    }
    const Eigen::MatrixXd& factor() const
    {
        return L_;
    }  // nobs x rank

    // alpha = (K + sigma2 I)^{-1} y via Woodbury with K ~ L L^T:
    //   (L L^T + sigma2 I)^{-1} y
    //     = (1/sigma2) [ y - L (sigma2 I_r + L^T L)^{-1} (L^T y) ].
    // The inner r x r system M = sigma2 I_r + L^T L is SPD and well-conditioned
    // (sigma2 floor); it is Cholesky-factored once in factorizeInner().
    Eigen::VectorXd solveNoisy(const Eigen::VectorXd& y, double sigma2) const;

    // log det(K + sigma2 I) for the marginal likelihood, via the matrix
    // determinant lemma:
    //   log det(L L^T + sigma2 I)
    //     = (nobs - r) log sigma2 + log det(sigma2 I_r + L^T L).
    double logDetNoisy(double sigma2) const;

private:
    Eigen::MatrixXd L_;  // nobs x rank low-rank Cholesky factor (K ~ L L^T)
};

}  // namespace gpr

#endif  // GPR_ML_GP_LOW_RANK_SOLVE_H_
