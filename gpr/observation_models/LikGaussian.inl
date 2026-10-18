// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

//
//  LikGaussian.inl
//  gpr_dimer
//
//  Created by Maxim Masterov on 21/01/2021.
//

#ifndef LikGaussian_h
#define LikGaussian_h

#include "../numerics/PortableMath.h"

namespace gpr {

inline void LikGaussian::setSigma2(const double value)
{
    sigma2 = value;
}

inline void LikGaussian::setPriorParametersGaussian(const PriorBase& prior)
{
    prior_parameters_gaussian.setParameters(prior);
}

inline void LikGaussian::setPriorParametersSqrtt(const PriorBase& prior)
{
    prior_parameters_sqrtt.setParameters(prior);
}

inline void LikGaussian::setParameters(const Eigen::VectorXd& /*w*/)
{
    // No-op even when sigma2 is in the optimization set: the GP layer
    // owns the trailing-noise unpack (setParameters routes exp(w_last)
    // through trainingToPhysicalNoiseVariance before calling setSigma2),
    // matching the MATLAB lik_gaussian_unpak split of pak/unpak duties.
}

/**
 * @brief Combine parameters of the gaussian likelihood into one Eigen vector.
 *
 * Empty unless noise learning is enabled; with it, the single entry
 * log(sigma2) appends AFTER the covariance parameters in the shared
 * optimization vector, which is what arms the GP layer's trailing-noise
 * detection (hasTrailingLikelihoodNoiseParameter).
 */
inline Eigen::VectorXd LikGaussian::combineParameters()
{
    Eigen::VectorXd res;
    if (optimize_sigma2_ && std::isfinite(sigma2) && sigma2 > 0.0) {
        res.resize(1);
        res(0) = numerics::log(sigma2);
    }
    return res;
}

} /* namespace gpr */

#endif /* LikGaussian_h */
