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

}  // namespace gpr

#endif  // GPR_ML_GP_PRIOR_FREE_INVERSE_H_
