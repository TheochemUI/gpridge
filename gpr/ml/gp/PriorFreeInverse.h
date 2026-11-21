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
/// ScaLAPACK and SLATE leave alpha in factor order. The replicated inverse
/// is unpermuted back to observation order, so it does not match alpha, and
/// forming it also drops the solve-based trace. Those backends keep the
/// factor solve.
inline bool priorFreeReplicatedInverse(bool cholmod, bool scalapack, bool slate,
                                       bool unregularized,
                                       bool use_hssvd_gradient)
{
    if (cholmod || scalapack || slate) return false;
    return unregularized && !use_hssvd_gradient;
}

}  // namespace gpr

#endif  // GPR_ML_GP_PRIOR_FREE_INVERSE_H_
