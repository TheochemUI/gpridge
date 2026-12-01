// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <optional>

#include "GaussianSegments.h"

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

struct RestrictedKernelSolution {
    Matrix values;
    Matrix multipliers;
    double relativeEquationResidual{};
    double relativeConstraintResidual{};
};

// Solve K X+N Lambda=F with N^T X=0 on a resolved restricted kernel.
// Signed saddle directions are retained. Columns of F are independent sources.
RestrictedKernelSolution solveRestrictedTraceKernel(
    const std::vector<Segment> &segments, const Matrix &twist,
    const Matrix &orthonormalNormals, const Matrix &sources);

struct RestrictedInverseProjection {
    Matrix inverse;
    double relativeEquationResidual{};
    double relativeConstraintResidual{};
    double symmetryRoundoffTolerance{};
};

struct RestrictedInverseDiagonalBlocks {
    std::vector<Matrix> blocks;
};

// Diagonal blocks of the signed inverse on the complement of the supplied
// orthonormal cyclic constraints. The block recursion avoids forming the
// full nodal inverse.
RestrictedInverseDiagonalBlocks restrictedTraceInverseDiagonalBlocks(
    const std::vector<Segment> &segments, const Matrix &orthonormalNormals,
    const Matrix &twist);

// Project the inverse of a resolved restricted kernel, retaining its sign.
// An indefinite inverse is a determinant response, not a probability
// covariance.
RestrictedInverseProjection restrictedTraceInverseProjection(
    const std::vector<Segment> &segments, const Matrix &twist,
    const Matrix &orthonormalNormals, const Matrix &features);

struct CurvatureRateInfluence {
    Matrix logGaussianRateGradient;
    Matrix unmeasuredGradient;
    Vector unmeasuredDirection;
    double largestAbsoluteInfluence{};
    double frobeniusInfluence{};
    Eigen::Index unmeasuredDimension{};
};

// For a nodal perturbation delta K=h delta H, d log k_G=-tr(G h delta H)/2.
// The leading unmeasured eigenvector maximizes sensitivity to a unit rank-one
// curvature perturbation. It supplies no bound on the unknown native curvature.
CurvatureRateInfluence nodalCurvatureRateInfluence(
    const Matrix &nodalKernelInverse, double duration,
    const Matrix &measuredOrthonormalBasis);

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
}  // namespace gpr::quantum::gaussian
