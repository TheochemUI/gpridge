// SPDX-License-Identifier: MIT
#pragma once
#include "GaussianSegments.h"
#include <optional>

namespace gpr::quantum::gaussian {
struct TwistedRestrictedResult {
  std::optional<double> logAbsNormalizedDet;
  Inertia inertia;
  Eigen::Index dimension{};
  Eigen::Index codimension{};
  double duration{};
  std::size_t unresolvedBorderEigenvalues{};
  double logPositiveDensity(double hbar) const;
};

// The unit normal defines an affine nodal plane. Its integration range and
// physical phase Jacobian are separate caller-supplied quantities.
TwistedRestrictedResult restrictedTraceDeterminant(
    const std::vector<Segment> &segments, const Matrix &twist,
    const Vector &unitNormal);
TwistedRestrictedResult restrictedTraceDeterminant(
    const std::vector<Segment> &segments, const Matrix &twist,
    const Matrix &orthonormalNormals);

struct RestrictedCovarianceProjection {
  Matrix covariance;
  double relativeEquationResidual{};
  double relativeConstraintResidual{};
  double symmetryRoundoffTolerance{};
};
// Columns of features are linear observables in the full cyclic nodal space.
// The covariance includes hbar and retains the explicit constraint equations.
RestrictedCovarianceProjection restrictedTraceCovarianceProjection(
    const std::vector<Segment> &segments, const Matrix &twist,
    const Matrix &orthonormalNormals, const Matrix &features, double hbar);
} // namespace gpr::quantum::gaussian
