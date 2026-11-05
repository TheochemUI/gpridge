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

/// Positive finite masses in the packed moving-coordinate order. With a
/// mobility mask, input masses describe the full frame and moving entries
/// are selected in mask order. Empty input masses select unit masses.
inline Eigen::VectorXd movingAtomicMasses(const gpr::AtomsConfiguration& config,
                                          Eigen::Index n_moving)
{
    if (n_moving < 0)
        throw std::invalid_argument("moving atom count must be nonnegative");
    const Eigen::Index atoms = config.is_frozen.size();
    if (atoms > 0) {
        if (config.is_frozen.rows() != 1)
            throw std::invalid_argument("mobility flags require one row");
        Eigen::Index moving = 0;
        for (Eigen::Index atom = 0; atom < atoms; ++atom) {
            const auto flag = config.is_frozen(0, atom);
            if (flag != MOVING_ATOM && flag != FROZEN_ATOM)
                throw std::invalid_argument("invalid atom mobility flag");
            if (flag == MOVING_ATOM) ++moving;
        }
        if (moving != n_moving)
            throw std::invalid_argument(
                "mobility flags and moving coordinates differ");
    }
    const auto& supplied = config.atomic_masses;
    if (supplied.size() == 0) return Eigen::VectorXd::Ones(n_moving);
    if (supplied.size() != (atoms > 0 ? atoms : n_moving) ||
        !supplied.allFinite() || (supplied.array() <= 0.0).any())
        throw std::invalid_argument(
            "physical curvature requires one positive finite mass per input "
            "atom");
    if (atoms == 0) return supplied;
    Eigen::VectorXd masses(n_moving);
    Eigen::Index moving = 0;
    for (Eigen::Index atom = 0; atom < atoms; ++atom)
        if (config.is_frozen(0, atom) == MOVING_ATOM)
            masses(moving++) = supplied(atom);
    return masses;
}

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

    const Eigen::Index rigid = excluded.cols();
    // A single atom is spanned by rigid motion, so the vibrational block
    // has no columns and no storage. bottomRows on that matrix offsets null.
    if (rigid >= dimension) return Eigen::MatrixXd(dimension, 0);
    const Eigen::Index physical_dimension = dimension - rigid;
    Eigen::MatrixXd basis =
        Eigen::MatrixXd::Zero(dimension, physical_dimension);
    basis.bottomRows(physical_dimension).setIdentity();
    if (excluded.cols() > 0) {
        const Eigen::HouseholderQR<Eigen::MatrixXd> qr(excluded);
        basis = qr.householderQ() * basis;
    }
    return basis;
}

/// Orthonormal physical step directions in mass-weighted coordinates.
/// Cartesian directions in ker(R^T M) map through sqrt(M) to the complement
/// of the mass-weighted rigid motions. Frozen anchors retain every moving
/// coordinate; periodic cells exclude translations and retain rotations.
inline Eigen::MatrixXd massWeightedPhysicalCurvatureBasis(
    const gpr::Coord& positions, const gpr::AtomsConfiguration& config,
    bool exclude_rotations = true)
{
    const Eigen::Index dimension = positions.cols();
    if ((positions.rows() != 1 && !(positions.rows() == 0 && dimension == 0)) ||
        dimension % 3 != 0 || !positions.allFinite())
        throw std::invalid_argument(
            "finite packed Cartesian geometry required");
    const Eigen::VectorXd masses = movingAtomicMasses(config, dimension / 3);
    if (dimension == 0) return Eigen::MatrixXd(0, 0);
    Eigen::MatrixXd basis = physicalCurvatureBasis(
        positions, config, exclude_rotations, RigidMotionMetric::MassWeighted);
    if (basis.cols() == 0) return Eigen::MatrixXd(dimension, 0);
    if (basis.cols() == dimension)
        return Eigen::MatrixXd::Identity(dimension, dimension);
    for (Eigen::Index atom = 0; atom < masses.size(); ++atom)
        basis.middleRows(3 * atom, 3) *= std::sqrt(masses(atom));
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(basis);
    return qr.householderQ() *
           Eigen::MatrixXd::Identity(dimension, basis.cols());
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
