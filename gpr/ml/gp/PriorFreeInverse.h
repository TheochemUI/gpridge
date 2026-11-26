// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_GP_PRIOR_FREE_INVERSE_H_
#define GPR_ML_GP_PRIOR_FREE_INVERSE_H_

namespace gpr {

/// Whether the prior-free marginal-likelihood gradient may form a replicated
/// K^{-1}.
///
/// Eigen's prior-free fit was measured on that inverse: the solve-based
/// trace disagrees by about cond(K) * eps and the fit then stops one step
/// early. CHOLMOD's solve already takes the measured number of steps.
/// ScaLAPACK and SLATE (which also defines GPR_LINALG_SCALAPACK) take the
/// trace from the distributed factor and never read a replicated inverse,
/// so gathering one only costs N^2 memory per rank.
inline bool priorFreeReplicatedInverse(bool cholmod, bool scalapack, bool slate,
                                       bool unregularized,
                                       bool use_hssvd_gradient)
{
    if (cholmod || scalapack || slate) return false;
    return unregularized && !use_hssvd_gradient;
}

/// Whether evaluateGradientWithGeometry may pass dense Cholesky factor @p L
/// to the derivative trace contractions and appendLikelihoodNoiseGradient.
///
/// Prior-free Eigen fits use @c invC.trace() instead of @c L; HS-SVD Q-form
/// gradients skip Cholesky decomposition so @p L may be absent or stale;
/// ScaLAPACK/SLATE distributed fits must pass an empty factor so
/// appendLikelihoodNoiseGradient selects the collective distributed trace.
inline bool useDenseFactorForTrace(bool prior_free_inverse,
                                   bool use_hssvd_gradient,
                                   bool distributed_factor,
                                   long long factor_rows, long long factor_cols,
                                   long long target_size)
{
    return !prior_free_inverse && !use_hssvd_gradient && !distributed_factor &&
           factor_rows == target_size && factor_cols == target_size &&
           target_size > 0;
}

}  // namespace gpr

#endif  // GPR_ML_GP_PRIOR_FREE_INVERSE_H_
