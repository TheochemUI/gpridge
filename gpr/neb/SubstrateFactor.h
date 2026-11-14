// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_NEB_SUBSTRATE_FACTOR_H_
#define GPR_NEB_SUBSTRATE_FACTOR_H_

#include <Eigen/Dense>

namespace gpr::neb {

/// Cholesky factor of a substrate Hessian.
///
/// The factor is double. A float factor rounds every entry onto a boundary
/// a one-ulp force can cross, and the quasi-Newton step then leaves the basin.
inline Eigen::LLT<Eigen::MatrixXd> factorSubstrate(
    const Eigen::MatrixXd& hessian)
{
    return Eigen::LLT<Eigen::MatrixXd>(hessian);
}

/// One substrate step, H^{-1} force, from that factor.
inline Eigen::VectorXd substrateStep(const Eigen::MatrixXd& hessian,
                                     const Eigen::VectorXd& force)
{
    auto factor = factorSubstrate(hessian);
    if (factor.info() != Eigen::Success) return {};
    return factor.solve(force);
}

}  // namespace gpr::neb

#endif  // GPR_NEB_SUBSTRATE_FACTOR_H_
