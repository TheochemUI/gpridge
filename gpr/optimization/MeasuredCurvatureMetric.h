// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#pragma once

#include "MeasuredCurvatureSpectrum.h"
#include "PhysicalCurvatureBasis.h"

namespace gpr::optim {

/// Empirical resolution in the mass-weighted physical coordinates of the
/// refinement, in eV/(A^2 amu). The Cartesian measured map is B (B^T A) B^T
/// with zero action outside the measured space. Its congruence on D Q is
/// C^T (B^T A) C, where D = M^(-1/2), Q is the physical basis of the
/// refinement and C = B^T D Q. Raw actions retain the measured asymmetry.
inline double massWeightedMeasuredCurvatureResolution(
    const gpr::Coord& positions, const gpr::AtomsConfiguration& configuration,
    const Eigen::MatrixXd& basis, const Eigen::MatrixXd& actions)
{
    const Eigen::Index dimension = positions.cols();
    if (basis.rows() != dimension || basis.cols() == 0 ||
        actions.rows() != dimension || actions.cols() != basis.cols() ||
        !basis.allFinite() || !actions.allFinite())
        return std::numeric_limits<double>::infinity();
    Eigen::MatrixXd cartesian_directions =
        massWeightedPhysicalCurvatureBasis(positions, configuration);
    const Eigen::Index physical_dimension = cartesian_directions.cols();
    if (physical_dimension == 0) return std::numeric_limits<double>::infinity();
    const Eigen::VectorXd masses =
        movingAtomicMasses(configuration, dimension / 3);
    for (Eigen::Index atom = 0; atom < masses.size(); ++atom)
        cartesian_directions.middleRows(3 * atom, 3) /= std::sqrt(masses(atom));
    const Eigen::MatrixXd coefficients =
        basis.transpose() * cartesian_directions;
    const Eigen::MatrixXd projected =
        coefficients.transpose() * (basis.transpose() * actions) * coefficients;
    return analyzeMeasuredCurvature(Eigen::MatrixXd::Identity(
                                        physical_dimension, physical_dimension),
                                    projected)
        .resolution;
}

}  // namespace gpr::optim
