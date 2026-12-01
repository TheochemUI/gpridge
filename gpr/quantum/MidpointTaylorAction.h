// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include "GaussianSegments.h"

namespace gpr::quantum::gaussian {
// Endpoints are midpoint +/- displacement/2 in mass-weighted coordinates.
// This is the classical action of one frozen local quadratic potential.
double midpointTaylorAction(const Matrix &hessian, const Vector &gradient,
                            const Vector &displacement, double potential,
                            double duration);
}  // namespace gpr::quantum::gaussian
