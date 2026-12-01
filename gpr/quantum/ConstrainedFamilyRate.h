// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include "GaussianTwistedRestriction.h"
#include "GaussianTwistedTrace.h"

namespace gpr::quantum {
struct ConstrainedFamilyPoint {
    double action{}, quadratureWeight{}, logParameterJacobian{};
    gaussian::TwistedRestrictedResult fluctuations;
};

/** Log coarea for N(theta)^T q=c(theta), with jointly orthonormal columns.
 * normalDerivatives[b] is partial_b N; targetDerivatives(a,b) is partial_b c_a.
 * Singular charts must be excluded from quadrature rather than assigned a
 * finite Gaussian density. Parameter units are handled by column scaling.
 */
double logConstraintFamilyJacobian(
    const Eigen::MatrixXd& normals,
    const std::vector<Eigen::MatrixXd>& normalDerivatives,
    const Eigen::MatrixXd& targetDerivatives, const Eigen::VectorXd& point);

/** ImF integral retaining k soft coordinates explicitly.
 * The restricted physical Gaussian has codimension k and exactly one negative
 * direction. Its determinant retains all original kinetic link factors.
 * Weights cover the supplied k-dimensional parameter domain; the coarea and
 * normalization (2*pi*hbar)^(-k/2) replace the retained Gaussian integrations.
 * Conditional stationarity, native curvatures and tail coverage are the
 * caller's responsibility. No amplitude saddle approximation is applied.
 */
double logImFConstrainedFamilyRate(
    double referenceAction, const gaussian::TwistedTraceResult& reference,
    const std::vector<ConstrainedFamilyPoint>& family,
    Eigen::Index retainedCoordinates, double hbar, double symmetryFactor = 1);
}  // namespace gpr::quantum
