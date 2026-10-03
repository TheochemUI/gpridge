// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Lebedev–Laikov nodes on S^2, used here as an opt-in SO(3) averaging
// set, plus a rigid IRA frame applied immediately before an oracle
// energy evaluation. Both are off unless the caller asks.
//
// The 6, 14, and 26 point rules are the algebraic orders 3, 5, and 7
// from V. I. Lebedev, "Quadratures on a sphere", USSR Computational
// Mathematics and Mathematical Physics 16 (1976) 10–24. Weights below
// are the published orbit weights divided by 4π, so they sum to 1.
// V. I. Lebedev and D. N. Laikov, Doklady Mathematics 59 (1999) 477–481,
// extends the same family to high order; these three rules are not
// taken from a PET-MAD table.
//
// Each node n is lifted to one proper rotation taking e_z onto n
// (Rodrigues in span(e_z, n); the south pole is a half-turn about e_x).
// That is a section of SO(3) → S^2, not the metatomic rotation-count
// orbit and not a Haar product rule.

#ifndef GPR_AUXILIARY_LEBEDEV_LAIKOV_H_
#define GPR_AUXILIARY_LEBEDEV_LAIKOV_H_

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <stdexcept>
#include <vector>

#include "IRAAlign.h"

namespace aux {

struct LebedevNode {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double weight = 0.0;
};

inline void lebedevAddOrbit(std::vector<LebedevNode>& nodes, double x, double y,
                            double z, double weight)
{
    std::array<double, 3> coords{x, y, z};
    std::sort(coords.begin(), coords.end());
    std::set<std::array<long, 3>> seen;
    do {
        for (int signs = 0; signs < 8; ++signs) {
            const double sx = (signs & 1) ? -coords[0] : coords[0];
            const double sy = (signs & 2) ? -coords[1] : coords[1];
            const double sz = (signs & 4) ? -coords[2] : coords[2];
            const std::array<long, 3> key{std::lround(sx * 1.0e8),
                                          std::lround(sy * 1.0e8),
                                          std::lround(sz * 1.0e8)};
            if (!seen.insert(key).second) continue;
            nodes.push_back(LebedevNode{sx, sy, sz, weight});
        }
    } while (std::next_permutation(coords.begin(), coords.end()));
}

//! @p order is 6, 14, or 26. Any other value throws.
inline std::vector<LebedevNode> lebedevLaikovGrid(int order)
{
    std::vector<LebedevNode> nodes;
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    const double inv_sqrt3 = 1.0 / std::sqrt(3.0);
    if (order == 6) {
        lebedevAddOrbit(nodes, 1.0, 0.0, 0.0, 1.0 / 6.0);
    } else if (order == 14) {
        // 6·(1/15) + 8·(3/40) = 1.
        lebedevAddOrbit(nodes, 1.0, 0.0, 0.0, 1.0 / 15.0);
        lebedevAddOrbit(nodes, inv_sqrt3, inv_sqrt3, inv_sqrt3, 3.0 / 40.0);
    } else if (order == 26) {
        // 6·(1/21) + 12·(4/105) + 8·(9/280) = 1.
        lebedevAddOrbit(nodes, 1.0, 0.0, 0.0, 1.0 / 21.0);
        lebedevAddOrbit(nodes, inv_sqrt2, inv_sqrt2, 0.0, 4.0 / 105.0);
        lebedevAddOrbit(nodes, inv_sqrt3, inv_sqrt3, inv_sqrt3, 9.0 / 280.0);
    } else {
        throw std::invalid_argument(
            "Lebedev-Laikov order must be 6, 14, or 26");
    }
    return nodes;
}

inline double lebedevWeightSum(int order)
{
    double sum = 0.0;
    for (const LebedevNode& node: lebedevLaikovGrid(order))
        sum += node.weight;
    return sum;
}

//! Proper rotation taking e_z to the node. Identity for the north pole.
inline Eigen::Matrix3d lebedevNodeRotation(const LebedevNode& node)
{
    const Eigen::Vector3d n(node.x, node.y, node.z);
    const Eigen::Vector3d ez(0.0, 0.0, 1.0);
    const double cosine = n.dot(ez);
    if (cosine > 1.0 - 1.0e-14) return Eigen::Matrix3d::Identity();
    if (cosine < -1.0 + 1.0e-14) {
        Eigen::Matrix3d half_turn = Eigen::Matrix3d::Identity();
        half_turn(1, 1) = -1.0;
        half_turn(2, 2) = -1.0;
        return half_turn;
    }
    const Eigen::Vector3d crossed = ez.cross(n);
    const double sine = crossed.norm();
    const Eigen::Vector3d axis = crossed / sine;
    Eigen::Matrix3d skew = Eigen::Matrix3d::Zero();
    skew(0, 1) = -axis.z();
    skew(0, 2) = axis.y();
    skew(1, 0) = axis.z();
    skew(1, 2) = -axis.x();
    skew(2, 0) = -axis.y();
    skew(2, 1) = axis.x();
    return Eigen::Matrix3d::Identity() + skew * sine +
           skew * skew * (1.0 - cosine);
}

struct OracleOrientation {
    Eigen::VectorXd positions;
    //! x_eval = rotation * x_caller + translation. Identity when passthrough.
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    //! True when @p positions is the caller geometry, bit for bit.
    bool passthrough = true;
};

namespace detail {

inline bool permutationIsIdentity(const std::vector<int>& permutation, int nat)
{
    if (static_cast<int>(permutation.size()) != nat) return false;
    for (int i = 0; i < nat; ++i) {
        if (permutation[static_cast<size_t>(i)] != i) return false;
    }
    return true;
}

inline OracleOrientation kabschOrientation(const Eigen::VectorXd& reference,
                                           const Eigen::VectorXd& positions)
{
    OracleOrientation out;
    out.positions = positions;
    const Eigen::Index n = positions.size();
    if (n == 0 || n != reference.size() || n % 3 != 0) return out;
    const int nat = static_cast<int>(n / 3);
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> react(
        reference.data(), 3, nat);
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> prod(
        positions.data(), 3, nat);
    const Eigen::Vector3d react_centroid = react.rowwise().mean();
    const Eigen::Vector3d prod_centroid = prod.rowwise().mean();
    const Eigen::Matrix<double, 3, Eigen::Dynamic> react_c =
        react.colwise() - react_centroid;
    const Eigen::Matrix<double, 3, Eigen::Dynamic> prod_c =
        prod.colwise() - prod_centroid;
    const Eigen::Matrix3d covariance = prod_c * react_c.transpose();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d d = Eigen::Matrix3d::Identity();
    d(2, 2) = (svd.matrixV() * svd.matrixU().transpose()).determinant() < 0.0
                  ? -1.0
                  : 1.0;
    const Eigen::Matrix3d rotation =
        svd.matrixV() * d * svd.matrixU().transpose();
    const Eigen::Vector3d translation =
        react_centroid - rotation * prod_centroid;
    Eigen::VectorXd aligned(n);
    Eigen::Map<Eigen::Matrix<double, 3, Eigen::Dynamic>> mapped(aligned.data(),
                                                                3, nat);
    mapped = (rotation * prod_c).colwise() + react_centroid;
    double dev = 0.0;
    for (Eigen::Index i = 0; i < n; ++i)
        dev = std::max(dev, std::fabs(aligned[i] - positions[i]));
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double ident = (i == j) ? 1.0 : 0.0;
            dev = std::max(dev, std::fabs(rotation(i, j) - ident));
        }
        dev = std::max(dev, std::fabs(translation[i]));
    }
    if (dev < 1.0e-9) return out;
    out.positions = std::move(aligned);
    out.rotation = rotation;
    out.translation = translation;
    out.passthrough = false;
    return out;
}

}  // namespace detail

//! Rigid frame for one oracle energy evaluation.
//!
//! When @p align is false the returned coordinates are @p positions
//! unchanged (a rotated copy of an identical geometry stays rotated).
//! When @p align is true, IRA matches @p positions onto @p reference.
//! A non-identity atom permutation is rejected and the identity-paired
//! Kabsch rotation is used instead, so a reacting image is never
//! reindexed. An identity match returns @p positions bit-equal.
inline OracleOrientation orientGeometryForOracle(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& reference,
    const std::vector<int>& types, bool align, double kmax_factor)
{
    OracleOrientation out;
    out.positions = positions;
    if (!align) return out;
    const int nat = static_cast<int>(types.size());
    if (nat <= 0 || positions.size() != 3L * nat ||
        reference.size() != positions.size()) {
        return out;
    }
    const EndpointAlignResult matched =
        alignProductToReactant(reference, positions, types, types, kmax_factor);
    if (matched.applied && matched.identity) return out;
    if (matched.applied &&
        detail::permutationIsIdentity(matched.permutation, nat) &&
        matched.aligned.size() == positions.size()) {
        out.positions = matched.aligned;
        out.passthrough = false;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                out.rotation(i, j) =
                    matched.rotation[static_cast<size_t>(3 * i + j)];
            }
            out.translation[i] = matched.translation[static_cast<size_t>(i)];
        }
        return out;
    }
    return detail::kabschOrientation(reference, positions);
}

inline void pullForcesToCallerFrame(double* forces, long n_atoms,
                                    const Eigen::Matrix3d& rotation)
{
    if (!forces || n_atoms <= 0) return;
    Eigen::Map<Eigen::Matrix<double, 3, Eigen::Dynamic>> mapped(forces, 3,
                                                                n_atoms);
    const Eigen::Matrix<double, 3, Eigen::Dynamic> pulled =
        rotation.transpose() * mapped;
    mapped = pulled;
}

//! Weighted mean of evaluations at the Lebedev node rotations.
//! @p eval(pos, forces, energy, energy_noise, force_noise) sees one
//! rotated copy; forces it writes are in that copy's frame.
template <class Eval>
inline void averageOverLebedev(long n_atoms, const double* positions, int order,
                               Eval eval, double* energy, double* forces,
                               double* energy_noise, double* force_noise)
{
    const std::vector<LebedevNode> nodes = lebedevLaikovGrid(order);
    const Eigen::Index n3 = 3 * n_atoms;
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> cloud(
        positions, 3, n_atoms);
    const Eigen::Vector3d centroid = cloud.rowwise().mean();
    Eigen::VectorXd force_acc = Eigen::VectorXd::Zero(n3);
    Eigen::VectorXd force_i(n3);
    Eigen::VectorXd rotated(n3);
    double energy_acc = 0.0;
    double energy_noise_acc = 0.0;
    double force_noise_acc = 0.0;
    for (const LebedevNode& node: nodes) {
        const bool north = std::fabs(node.x) < 1.0e-15 &&
                           std::fabs(node.y) < 1.0e-15 && node.z > 0.0;
        const double* sample = positions;
        const Eigen::Matrix3d rotation = lebedevNodeRotation(node);
        if (!north) {
            Eigen::Map<Eigen::Matrix<double, 3, Eigen::Dynamic>> out(
                rotated.data(), 3, n_atoms);
            out =
                (rotation * (cloud.colwise() - centroid)).colwise() + centroid;
            sample = rotated.data();
        }
        double sample_energy = 0.0;
        double sample_energy_noise = 0.0;
        double sample_force_noise = 0.0;
        force_i.setZero();
        eval(sample, force_i.data(), &sample_energy, &sample_energy_noise,
             &sample_force_noise);
        if (!north) {
            Eigen::Map<Eigen::Matrix<double, 3, Eigen::Dynamic>> mapped(
                force_i.data(), 3, n_atoms);
            const Eigen::Matrix<double, 3, Eigen::Dynamic> pulled =
                rotation.transpose() * mapped;
            mapped = pulled;
        }
        force_acc += node.weight * force_i;
        energy_acc += node.weight * sample_energy;
        energy_noise_acc += node.weight * sample_energy_noise;
        force_noise_acc += node.weight * sample_force_noise;
    }
    if (energy) *energy = energy_acc;
    if (energy_noise) *energy_noise = energy_noise_acc;
    if (force_noise) *force_noise = force_noise_acc;
    if (forces) {
        Eigen::Map<Eigen::VectorXd>(forces, n3) = force_acc;
    }
}

}  // namespace aux

#endif  // GPR_AUXILIARY_LEBEDEV_LAIKOV_H_
