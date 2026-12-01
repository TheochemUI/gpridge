// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include "GaussianTwistedRestriction.h"
#include "GaussianTwistedTrace.h"

namespace gpr::quantum {
struct SaddleFamilyPoint {
    double action{}, quadratureWeight{}, phaseJacobian{};
    gaussian::TwistedRestrictedResult fluctuations;
};

/** Coarea Jacobian for a moving unit plane n(theta)^T q=c(theta).
 * The returned value is abs(c' - dot(n', q)), not the speed along a curved
 * conditional family. A zero value is a singular phase chart.
 */
double phasePlaneJacobian(const Eigen::VectorXd& unitNormal,
                          const Eigen::VectorXd& normalDerivative,
                          double targetDerivative,
                          const Eigen::VectorXd& point);

/** Logarithmic ImF rate of a supplied closed-path saddle family.
 * Weights integrate the caller's phase coordinate over its explicitly covered
 * domain. Each transverse Gaussian must have exactly one resolved negative
 * direction and one removed phase coordinate. The matched reactant must be
 * positive, with the same duration, energy zero, coordinate units and measure.
 * The negative-contour half cancels the 2/duration ImF rate factor.
 *
 * A conditional family, its coverage, Jacobians and physical Hessians are
 * caller-supplied evidence. Stationarity, phase volume and degeneracies are
 * not inferred. The result uses inverse units of the supplied duration.
 */
double logImFSaddleFamilyRate(double referenceAction,
                              const gaussian::TwistedTraceResult& reference,
                              const std::vector<SaddleFamilyPoint>& family,
                              double hbar, double symmetryFactor = 1);
}  // namespace gpr::quantum
