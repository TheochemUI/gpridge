// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#pragma once

#include <Eigen/Geometry>
#include <Eigen/QR>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "../../structures/Structures.h"
#include "../auxiliary/MinImage.h"
#include "../dimer/Dimer.h"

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
                "physical curvature requires one positive finite mass per "
                "atom");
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

/// Express measured Cartesian Hessian actions in another complete physical
/// basis at the same geometry. Rigid translations have zero action;
/// rotational invariance gives H (omega x R) = omega x gradient, including
/// at nonstationary points. These identities supply the rigid part removed
/// when changing between mass-weighted and Cartesian constraints.
inline Eigen::MatrixXd transportMeasuredHessianActions(
    const gpr::Coord& positions, const gpr::Coord& gradient,
    const Eigen::MatrixXd& measured_basis,
    const Eigen::MatrixXd& measured_action, const Eigen::MatrixXd& physical,
    bool include_rotations = true)
{
    const Eigen::Index dimension = positions.cols();
    const Eigen::Index columns = measured_basis.cols();
    if (positions.rows() != 1 || gradient.rows() != 1 || dimension == 0 ||
        dimension % 3 != 0 || gradient.cols() != dimension || columns == 0 ||
        measured_basis.rows() != dimension ||
        measured_action.rows() != dimension ||
        measured_action.cols() != columns || physical.rows() != dimension ||
        !positions.allFinite() || !gradient.allFinite() ||
        !measured_basis.allFinite() || !measured_action.allFinite() ||
        !physical.allFinite())
        return {};
    const Eigen::Index rigid =
        columns == dimension ? 0 : (include_rotations ? 6 : 3);
    Eigen::MatrixXd directions =
        Eigen::MatrixXd::Zero(dimension, columns + rigid);
    Eigen::MatrixXd actions = directions;
    directions.leftCols(columns) = measured_basis;
    actions.leftCols(columns) = measured_action;
    if (rigid > 0) {
        Eigen::Vector3d center = Eigen::Vector3d::Zero();
        for (Eigen::Index atom = 0; atom < dimension / 3; ++atom)
            center += positions.row(0).segment<3>(3 * atom).transpose();
        center /= dimension / 3;
        for (Eigen::Index atom = 0; atom < dimension / 3; ++atom) {
            const Eigen::Vector3d r =
                positions.row(0).segment<3>(3 * atom).transpose() - center;
            const Eigen::Vector3d g =
                gradient.row(0).segment<3>(3 * atom).transpose();
            for (Eigen::Index axis = 0; axis < 3; ++axis) {
                directions(3 * atom + axis, columns + axis) = 1.0;
                if (rigid == 6) {
                    const Eigen::Vector3d generator =
                        Eigen::Vector3d::Unit(axis);
                    directions.block<3, 1>(3 * atom, columns + 3 + axis) =
                        generator.cross(r);
                    actions.block<3, 1>(3 * atom, columns + 3 + axis) =
                        generator.cross(g);
                }
            }
        }
        for (Eigen::Index j = columns; j < directions.cols(); ++j) {
            const double norm = directions.col(j).stableNorm();
            if (norm > 0.0) {
                directions.col(j) /= norm;
                actions.col(j) /= norm;
            }
        }
    }
    const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> decomposition(directions);
    if (decomposition.rank() != dimension) return {};
    const Eigen::MatrixXd coefficients = decomposition.solve(physical);
    const double roundoff =
        64.0 * std::numeric_limits<double>::epsilon() * dimension;
    if (!coefficients.allFinite() ||
        !(directions * coefficients).isApprox(physical, roundoff))
        return {};
    return physical * (physical.transpose() * (actions * coefficients));
}

}  // namespace gpr::optim
