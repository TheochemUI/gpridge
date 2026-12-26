// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Geometry>
#include <Eigen/QR>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../../structures/Structures.h"
#include "../auxiliary/MinImage.h"
#include "../dimer/Dimer.h"
#include "VibrationalStencil.h"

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

namespace detail {

/// Orthonormal Cartesian basis of ker(R^T M) for a free packed geometry.
/// Empty `masses` selects the Cartesian metric.
inline Eigen::MatrixXd rigidMotionComplement(const gpr::Coord& positions,
                                             const Eigen::VectorXd& masses,
                                             bool exclude_rotations)
{
    const Eigen::Index dimension = positions.cols();
    if (!positions.allFinite())
        throw std::invalid_argument(
            "physical curvature requires a finite geometry");
    Eigen::MatrixXd excluded =
        dimer::rigid_motion_basis(positions, exclude_rotations);
    if (masses.size() > 0) {
        if (masses.size() != dimension / 3 || !masses.allFinite() ||
            (masses.array() <= 0.0).any())
            throw std::invalid_argument(
                "physical curvature requires one positive finite mass per "
                "atom");
        for (Eigen::Index atom = 0; atom < masses.size(); ++atom)
            excluded.middleRows(3 * atom, 3) *= masses(atom);
    }
    if (!excluded.allFinite())
        throw std::invalid_argument(
            "physical curvature requires a finite rigid basis");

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
    if (!basis.allFinite())
        throw std::invalid_argument("physical curvature basis is not finite");
    return basis;
}

}  // namespace detail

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
    return detail::rigidMotionComplement(
        positions,
        metric == RigidMotionMetric::MassWeighted ? config.atomic_masses
                                                  : Eigen::VectorXd(),
        exclude_rotations && !gpr::geometry::cellIsMicLattice(config.cell));
}

/// Displacement directions of the vibrational stencil: the
/// orthonormal Cartesian basis B of ker(R^T M), 3N-6 columns (3N-5 for a
/// linear molecule, 3N-3 in a periodic cell, where rotations are not
/// symmetries). An anchored geometry keeps every coordinate, and so does a
/// lone atom, whose energy can only vary in an external field. Frozen atoms
/// (nonzero `frozen` flags, one per atom) anchor the rest and never move:
/// the directions are then the moving atoms' coordinate axes. With Q the
/// mass-weighted vibrational basis, M^{-1/2} Q = B C for C = B^T M^{-1/2} Q,
/// so Q^T M^{-1/2} H M^{-1/2} Q = C^T (B^T H B) C reads only H B: the
/// vibrational index needs no rigid column and no invariance of the oracle.
inline Eigen::MatrixXd vibrationalStencilDirections(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses,
    bool periodic, bool anchored, const Eigen::VectorXi* frozen = nullptr)
{
    const Eigen::Index dimension = positions.size();
    if (frozen != nullptr && frozen->size() * 3 == dimension) {
        const Eigen::Index moving = (frozen->array() == 0).count();
        Eigen::MatrixXd axes = Eigen::MatrixXd::Zero(dimension, 3 * moving);
        Eigen::Index column = 0;
        for (Eigen::Index atom = 0; atom < frozen->size(); ++atom) {
            if ((*frozen)(atom) != 0) continue;
            for (int axis = 0; axis < 3; ++axis)
                axes(3 * atom + axis, column++) = 1.0;
        }
        return axes;
    }
    if (anchored || dimension == 3 || dimension % 3 != 0)
        return Eigen::MatrixXd::Identity(dimension, dimension);
    return detail::rigidMotionComplement(positions.transpose(), masses,
                                         !periodic);
}

/// Full measures every Cartesian coordinate: all 3 coordinates for N=1,
/// and all 3N when atoms are frozen, so measureVibrationalIndex(frozen,
/// Full) probes all 3N. Vibrational uses vibrationalStencilDirections.
/// A lone atom is the identity in both.
inline Eigen::MatrixXd stencilDirectionsForMode(
    VibrationalStencil mode, const Eigen::VectorXd& positions,
    const Eigen::VectorXd& masses, bool periodic, bool anchored,
    const Eigen::VectorXi* frozen = nullptr)
{
    if (mode == VibrationalStencil::Vibrational)
        return vibrationalStencilDirections(positions, masses, periodic,
                                            anchored, frozen);
    return Eigen::MatrixXd::Identity(positions.size(), positions.size());
}

/// True when every direction is a distinct coordinate axis: the stencil of
/// a geometry whose other coordinates are frozen. No coordinate axis is
/// orthogonal to the mass-weighted translations, so a vibrational basis
/// never reads as one.
inline bool directionsAreCoordinateAxes(const Eigen::MatrixXd& directions)
{
    if (directions.cols() == 0 || directions.cols() > directions.rows())
        return false;
    // Exact unit columns are orthogonal precisely when their rows differ.
    std::vector<bool> used(static_cast<std::size_t>(directions.rows()));
    for (Eigen::Index k = 0; k < directions.cols(); ++k) {
        bool found = false;
        for (Eigen::Index i = 0; i < directions.rows(); ++i) {
            const double value = directions(i, k);
            if (value == 0.0) continue;
            const auto row = static_cast<std::size_t>(i);
            if (value != 1.0 || found || used[row]) return false;
            used[row] = true;
            found = true;
        }
        if (!found) return false;
    }
    return true;
}

/// Central-difference geometries along each direction: column 2k is
/// center + step d_k and column 2k+1 is center - step d_k. Every stencil
/// forms its points here, so a held row is found again bit for bit.
inline Eigen::MatrixXd centralDifferencePoints(
    const Eigen::VectorXd& center, double step,
    const Eigen::MatrixXd& directions)
{
    if (!std::isfinite(step) || !center.allFinite() ||
        !directions.allFinite() ||
        (directions.cols() > 0 && directions.rows() != center.size()))
        throw std::invalid_argument(
            "central difference requires a finite center, step, and "
            "directions");
    Eigen::MatrixXd points(center.size(), 2 * directions.cols());
    for (Eigen::Index k = 0; k < directions.cols(); ++k) {
        points.col(2 * k) = center + step * directions.col(k);
        points.col(2 * k + 1) = center - step * directions.col(k);
    }
    return points;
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
        directions.cols() > physical.cols() || !directions.allFinite() ||
        !physical.allFinite())
        return Eigen::MatrixXd(physical.rows(), 0);
    const Eigen::MatrixXd projected =
        physical * (physical.transpose() * directions);
    if (!projected.allFinite()) return Eigen::MatrixXd(physical.rows(), 0);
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
        double largest = 0.0;
        for (Eigen::Index j = columns; j < directions.cols(); ++j) {
            const double norm = directions.col(j).stableNorm();
            if (norm > largest) largest = norm;
        }
        const double scale = largest > 1.0 ? largest : 1.0;
        const double floor =
            std::sqrt(std::numeric_limits<double>::epsilon()) * scale;
        for (Eigen::Index j = columns; j < directions.cols(); ++j) {
            const double norm = directions.col(j).stableNorm();
            if (norm > floor) {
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

/// Cartesian Hessian columns of a stencil measured along orthonormal
/// `directions`, with `actions.col(k)` the central difference of the
/// gradient along direction k. A complete set is the measurement itself.
/// Otherwise the removed rigid columns are the identities of
/// transportMeasuredHessianActions, about the measured center gradient:
/// rotations when more than translations were removed. The columns along
/// the directions stay the measured ones, so the vibrational block of the
/// result is the measured block exactly, and only full-Cartesian consumers
/// read the rigid columns: the spectrum and its resolution are taken on the
/// measured block (analyzeStencilIndex). Coordinate-axis
/// directions leave frozen coordinates, which carry no curvature: the
/// result is the measured moving block with zero frozen rows and columns.
/// Empty when the inputs cannot form that matrix.
inline Eigen::MatrixXd hessianColumnsFromDirections(
    const Eigen::VectorXd& center, const Eigen::VectorXd& center_gradient,
    const Eigen::MatrixXd& directions, const Eigen::MatrixXd& actions)
{
    const Eigen::Index dimension = center.size();
    if (dimension == 0 || directions.rows() != dimension ||
        directions.cols() == 0 || directions.cols() > dimension ||
        actions.rows() != dimension || actions.cols() != directions.cols() ||
        !directions.allFinite() || !actions.allFinite())
        return {};
    if (directions.cols() == dimension) {
        if (directions.isIdentity(0.0)) return actions;
        return actions * directions.transpose();
    }
    if (directionsAreCoordinateAxes(directions))
        return directions * (directions.transpose() * actions) *
               directions.transpose();
    if (center_gradient.size() != dimension) return {};
    return transportMeasuredHessianActions(
        center.transpose(), center_gradient.transpose(), directions, actions,
        Eigen::MatrixXd::Identity(dimension, dimension),
        dimension - directions.cols() > 3);
}

}  // namespace gpr::optim
