// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include "GaussianSegments.h"
namespace gpr::quantum {
/** Positive kinetic coupling fitted to one fixed physical curvature.
 * The returned link has A=L and no physical potential term. Adding h*V/2
 * at each endpoint preserves every constant stationary point. Its untwisted
 * harmonic trace is exact when the physical Hessian equals the fitting
 * curvature. Negative modes require h*sqrt(-lambda)<pi. Anharmonic paths
 * and reference ratios still require discretization comparisons.
 */
gaussian::Segment frequencyFittedKinetic(const Eigen::MatrixXd& curvature,
                                         double duration);
}  // namespace gpr::quantum
