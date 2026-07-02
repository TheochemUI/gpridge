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
    // No-op: sigma2 is not optimized by SCG (combineParameters returns empty),
    // so it must not be unpacked from the shared parameter vector w.
    // The MATLAB lik_gaussian_unpak only unpacks when sigma2 is in the
    // optimization set; since combineParameters() is empty, it never is.
}

/**
 * @brief Combine parameters of the gaussian likelihood into one Eigen vector.
 */
inline Eigen::VectorXd LikGaussian::combineParameters()
{
    Eigen::VectorXd res;
    return res;
}

} /* namespace gpr */

#endif /* LikGaussian_h */
