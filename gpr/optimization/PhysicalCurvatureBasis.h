// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#pragma once

#include <Eigen/QR>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "../auxiliary/MinImage.h"
#include "../dimer/Dimer.h"
#include "../../structures/Structures.h"

namespace gpr::optim {

enum class RigidMotionMetric { Cartesian, MassWeighted };

/// Cartesian orthonormal basis for the physical vibrational subspace.
/// If R spans rigid displacements and M contains atomic masses, the Cartesian
/// image of the mass-weighted vibrational space is ker(R^T M). Congruence on
/// this space preserves the index without changing Cartesian probe lengths.
inline Eigen::MatrixXd physicalCurvatureBasis(
    const gpr::Coord& positions, const gpr::AtomsConfiguration& config,
    bool exclude_rotations = true,
    RigidMotionMetric metric = RigidMotionMetric::MassWeighted)
{
    const Eigen::Index dimension = positions.cols();
    const bool anchored = config.atoms_froz_active.positions.size() > 0 ||
                          config.atoms_froz_inactive.positions.size() > 0 ||
                          (config.is_frozen.array() == FROZEN_ATOM).any();
    if (anchored || positions.rows() != 1 || dimension % 3 != 0)
        return Eigen::MatrixXd::Identity(dimension, dimension);

    Eigen::MatrixXd excluded = dimer::rigid_motion_basis(
        positions,
        exclude_rotations && !gpr::geometry::cellIsMicLattice(config.cell));
    if (metric == RigidMotionMetric::MassWeighted &&
        config.atomic_masses.size() > 0) {
        if (config.atomic_masses.size() != dimension / 3 ||
            !config.atomic_masses.allFinite() ||
            (config.atomic_masses.array() <= 0.0).any())
            throw std::invalid_argument(
                "physical curvature requires one positive finite mass per atom");
        for (Eigen::Index atom = 0; atom < config.atomic_masses.size(); ++atom)
            excluded.middleRows(3 * atom, 3) *= config.atomic_masses(atom);
    }

    const Eigen::Index physical_dimension = dimension - excluded.cols();
    Eigen::MatrixXd basis =
        Eigen::MatrixXd::Zero(dimension, physical_dimension);
    basis.bottomRows(physical_dimension).setIdentity();
    if (excluded.cols() > 0) {
        const Eigen::HouseholderQR<Eigen::MatrixXd> qr(excluded);
        basis = qr.householderQ() * basis;
    }
    return basis;
}

/// Reproject search directions in their supplied order. Curvature signs
/// require fresh measurements; projection alone carries no certificate.
inline Eigen::MatrixXd transportPhysicalDirections(
    const Eigen::MatrixXd& directions, const Eigen::MatrixXd& physical)
{
    if (directions.rows() != physical.rows() || directions.cols() == 0 ||
        directions.cols() > physical.cols() || !directions.allFinite())
        return Eigen::MatrixXd(physical.rows(), 0);
    const Eigen::MatrixXd projected =
        physical * (physical.transpose() * directions);
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(projected);
    qr.setThreshold(std::sqrt(std::numeric_limits<double>::epsilon()));
    if (qr.rank() != directions.cols())
        return Eigen::MatrixXd(physical.rows(), 0);
    // Pivoting establishes rank but cannot choose the returned column order:
    // the leading direction carries the dimer axis and the second its escape.
    const Eigen::HouseholderQR<Eigen::MatrixXd> ordered(projected);
    return ordered.householderQ() *
           Eigen::MatrixXd::Identity(physical.rows(), directions.cols());
}

}  // namespace gpr::optim
