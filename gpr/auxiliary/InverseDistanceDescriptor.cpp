// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "InverseDistanceDescriptor.h"

#include <cmath>

namespace gpr {

namespace {

struct InverseDistanceDirectionalPair {
    double inv_r = 0.0;
    double inv_r3 = 0.0;
    double inv_r5 = 0.0;
    Eigen::Vector3d grad = Eigen::Vector3d::Zero();
    Eigen::Vector3d dgrad = Eigen::Vector3d::Zero();
    double directional_second = 0.0;
};

InverseDistanceDirectionalPair inverseDistanceDirectionalPair(
    const Eigen::Vector3d& delta, const Eigen::Vector3d& delta_v)
{
    InverseDistanceDirectionalPair terms;
    terms.inv_r = 1.0 / std::sqrt(delta.squaredNorm());
    const double inv_r2 = terms.inv_r * terms.inv_r;
    terms.inv_r3 = inv_r2 * terms.inv_r;
    terms.inv_r5 = terms.inv_r3 * inv_r2;
    const double delta_dot_v = delta.dot(delta_v);
    terms.grad = delta * terms.inv_r3;
    terms.dgrad =
        delta_v * terms.inv_r3 -
        3.0 * delta * delta_dot_v * terms.inv_r5;
    terms.directional_second =
        -delta_v.squaredNorm() * terms.inv_r3 +
        3.0 * delta_dot_v * delta_dot_v * terms.inv_r5;
    return terms;
}

}  // namespace

int InverseDistanceDescriptor::featureDimension(
    const AtomsConfiguration& conf_info) {
    Eigen::Index N_mov =
        static_cast<Eigen::Index>(conf_info.atoms_mov.positions.size()) / 3;
    Eigen::Index N_fro =
        static_cast<Eigen::Index>(
            conf_info.atoms_froz_active.positions.size()) /
        3;
    return static_cast<int>(N_mov * (N_mov - 1) / 2 + N_mov * N_fro);
}

std::vector<int> InverseDistanceDescriptor::featurePairtypes(
    const AtomsConfiguration& conf_info) {
    Eigen::Index N_mov =
        static_cast<Eigen::Index>(conf_info.atoms_mov.positions.size()) / 3;
    Eigen::Index N_fro =
        static_cast<Eigen::Index>(
            conf_info.atoms_froz_active.positions.size()) /
        3;
    int d_feat = static_cast<int>(N_mov * (N_mov - 1) / 2 + N_mov * N_fro);

    std::vector<int> pt(d_feat);
    int f = 0;

    // Moving-moving pairs: j=0..N_mov-2, i=j+1..N_mov-1
    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            pt[f++] = conf_info.pairtype(
                conf_info.atoms_mov.type(0, i),
                conf_info.atoms_mov.type(0, j));
        }
    }

    // Moving-frozen pairs: j=0..N_mov-1, i=0..N_fro-1
    for (Eigen::Index j = 0; j < N_mov; ++j) {
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            pt[f++] = conf_info.pairtype(
                conf_info.atoms_froz_active.type(0, i),
                conf_info.atoms_mov.type(0, j));
        }
    }

    return pt;
}

void InverseDistanceDescriptor::compute(
    const Coord& x, const AtomsConfiguration& conf_info,
    Eigen::VectorXd& phi) {
    Eigen::Index N_mov =
        static_cast<Eigen::Index>(conf_info.atoms_mov.positions.size()) / 3;
    Eigen::Index N_fro =
        static_cast<Eigen::Index>(
            conf_info.atoms_froz_active.positions.size()) /
        3;
    int d_feat = static_cast<int>(N_mov * (N_mov - 1) / 2 + N_mov * N_fro);
    phi.resize(d_feat);

    int f = 0;

    // Moving-moving pairs
    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            Eigen::Vector3d xi = coord::at(x, 0, static_cast<Index_t>(i));
            double r = (xj - xi).norm();
            phi(f++) = 1.0 / r;
        }
    }

    // Moving-frozen pairs
    for (Eigen::Index j = 0; j < N_mov; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            Eigen::Vector3d fi = coord::at(
                conf_info.atoms_froz_active.positions, 0,
                static_cast<Index_t>(i));
            double r = (xj - fi).norm();
            phi(f++) = 1.0 / r;
        }
    }
}

void InverseDistanceDescriptor::computeWithJacobian(
    const Coord& x, const AtomsConfiguration& conf_info,
    Eigen::VectorXd& phi, EigenMatrix& J_phi) {
    Eigen::Index N_mov =
        static_cast<Eigen::Index>(conf_info.atoms_mov.positions.size()) / 3;
    Eigen::Index N_fro =
        static_cast<Eigen::Index>(
            conf_info.atoms_froz_active.positions.size()) /
        3;
    Eigen::Index D = 3 * N_mov;
    int d_feat = static_cast<int>(N_mov * (N_mov - 1) / 2 + N_mov * N_fro);

    phi.resize(d_feat);
    J_phi.resize(d_feat, D);
    J_phi.setZero();

    int f = 0;

    // Moving-moving pairs: d(1/r)/d(x_j) = -(x_j - x_i) / r^3
    //                       d(1/r)/d(x_i) = +(x_j - x_i) / r^3
    // Pair convention: (j, i) with j < i, matching dist_at.
    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            Eigen::Vector3d xi = coord::at(x, 0, static_cast<Index_t>(i));
            Eigen::Vector3d delta = xj - xi;
            double r = delta.norm();
            double inv_r = 1.0 / r;
            double inv_r3 = inv_r * inv_r * inv_r;
            phi(f) = inv_r;

            // grad = -delta / r^3 = d(1/r)/d(x_j)
            Eigen::Vector3d neg_grad = delta * inv_r3;
            for (int d = 0; d < 3; ++d) {
                J_phi(f, 3 * j + d) = -neg_grad(d);  // d(1/r)/d(x_j)
                J_phi(f, 3 * i + d) = neg_grad(d);   // d(1/r)/d(x_i)
            }
            ++f;
        }
    }

    // Moving-frozen pairs: only the moving atom (j) has a gradient
    //   d(1/r)/d(x_j) = -(x_j - x_fro) / r^3
    for (Eigen::Index j = 0; j < N_mov; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            Eigen::Vector3d fi = coord::at(
                conf_info.atoms_froz_active.positions, 0,
                static_cast<Index_t>(i));
            Eigen::Vector3d delta = xj - fi;
            double r = delta.norm();
            double inv_r = 1.0 / r;
            double inv_r3 = inv_r * inv_r * inv_r;
            phi(f) = inv_r;

            for (int d = 0; d < 3; ++d) {
                J_phi(f, 3 * j + d) = -delta(d) * inv_r3;
            }
            ++f;
        }
    }
}

void InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
    const Coord& x, const AtomsConfiguration& conf_info,
    const Eigen::VectorXd& direction, Eigen::VectorXd& phi, EigenMatrix& J_phi,
    EigenMatrix& H_phi_direction) {
    Eigen::Index N_mov =
        static_cast<Eigen::Index>(conf_info.atoms_mov.positions.size()) / 3;
    Eigen::Index N_fro =
        static_cast<Eigen::Index>(
            conf_info.atoms_froz_active.positions.size()) /
        3;
    Eigen::Index D = 3 * N_mov;
    int d_feat = static_cast<int>(N_mov * (N_mov - 1) / 2 + N_mov * N_fro);

    phi.resize(d_feat);
    J_phi.resize(d_feat, D);
    J_phi.setZero();
    H_phi_direction.resize(d_feat, D);
    H_phi_direction.setZero();

    auto direction_at = [&](Eigen::Index atom) {
        return Eigen::Vector3d(direction(3 * atom + 0),
                               direction(3 * atom + 1),
                               direction(3 * atom + 2));
    };

    int f = 0;

    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        Eigen::Vector3d vj = direction_at(j);
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            Eigen::Vector3d xi = coord::at(x, 0, static_cast<Index_t>(i));
            Eigen::Vector3d vi = direction_at(i);
            Eigen::Vector3d delta = xj - xi;
            Eigen::Vector3d delta_v = vj - vi;
            double r = delta.norm();
            double inv_r = 1.0 / r;
            double inv_r3 = inv_r * inv_r * inv_r;
            double inv_r5 = inv_r3 * inv_r * inv_r;
            phi(f) = inv_r;

            const Eigen::Vector3d grad = delta * inv_r3;
            const Eigen::Vector3d dgrad =
                delta_v * inv_r3 -
                3.0 * delta * delta.dot(delta_v) * inv_r5;
            for (int d = 0; d < 3; ++d) {
                J_phi(f, 3 * j + d) = -grad(d);
                J_phi(f, 3 * i + d) = grad(d);
                H_phi_direction(f, 3 * j + d) = -dgrad(d);
                H_phi_direction(f, 3 * i + d) = dgrad(d);
            }
            ++f;
        }
    }

    for (Eigen::Index j = 0; j < N_mov; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        Eigen::Vector3d vj = direction_at(j);
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            Eigen::Vector3d fi = coord::at(
                conf_info.atoms_froz_active.positions, 0,
                static_cast<Index_t>(i));
            Eigen::Vector3d delta = xj - fi;
            double r = delta.norm();
            double inv_r = 1.0 / r;
            double inv_r3 = inv_r * inv_r * inv_r;
            double inv_r5 = inv_r3 * inv_r * inv_r;
            phi(f) = inv_r;

            const Eigen::Vector3d grad = delta * inv_r3;
            const Eigen::Vector3d dgrad =
                vj * inv_r3 - 3.0 * delta * delta.dot(vj) * inv_r5;
            for (int d = 0; d < 3; ++d) {
                J_phi(f, 3 * j + d) = -grad(d);
                H_phi_direction(f, 3 * j + d) = -dgrad(d);
            }
            ++f;
        }
    }
}

void InverseDistanceDescriptor::computeWithJacobianAndDirectionalSecond(
    const Coord& x, const AtomsConfiguration& conf_info,
    const Eigen::VectorXd& direction, Eigen::VectorXd& phi, EigenMatrix& J_phi,
    Eigen::VectorXd& phi_directional_second) {
    Eigen::Index N_mov =
        static_cast<Eigen::Index>(conf_info.atoms_mov.positions.size()) / 3;
    Eigen::Index N_fro =
        static_cast<Eigen::Index>(
            conf_info.atoms_froz_active.positions.size()) /
        3;
    Eigen::Index D = 3 * N_mov;
    int d_feat = static_cast<int>(N_mov * (N_mov - 1) / 2 + N_mov * N_fro);

    phi.resize(d_feat);
    J_phi.resize(d_feat, D);
    J_phi.setZero();
    phi_directional_second.resize(d_feat);

    auto direction_at = [&](Eigen::Index atom) {
        return Eigen::Vector3d(direction(3 * atom + 0),
                               direction(3 * atom + 1),
                               direction(3 * atom + 2));
    };

    int f = 0;

    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        Eigen::Vector3d vj = direction_at(j);
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            Eigen::Vector3d xi = coord::at(x, 0, static_cast<Index_t>(i));
            Eigen::Vector3d vi = direction_at(i);
            const auto terms =
                inverseDistanceDirectionalPair(xj - xi, vj - vi);
            phi(f) = terms.inv_r;

            for (int d = 0; d < 3; ++d) {
                J_phi(f, 3 * j + d) = -terms.grad(d);
                J_phi(f, 3 * i + d) = terms.grad(d);
            }
            phi_directional_second(f) = terms.directional_second;
            ++f;
        }
    }

    for (Eigen::Index j = 0; j < N_mov; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        Eigen::Vector3d vj = direction_at(j);
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            Eigen::Vector3d fi = coord::at(
                conf_info.atoms_froz_active.positions, 0,
                static_cast<Index_t>(i));
            const auto terms = inverseDistanceDirectionalPair(xj - fi, vj);
            phi(f) = terms.inv_r;

            for (int d = 0; d < 3; ++d) {
                J_phi(f, 3 * j + d) = -terms.grad(d);
            }
            phi_directional_second(f) = terms.directional_second;
            ++f;
        }
    }
}

void InverseDistanceDescriptor::computeDirectionalHessian(
    const Coord& x, const AtomsConfiguration& conf_info,
    const Eigen::VectorXd& direction, EigenMatrix& H_phi_direction) {
    Eigen::Index N_mov =
        static_cast<Eigen::Index>(conf_info.atoms_mov.positions.size()) / 3;
    Eigen::Index N_fro =
        static_cast<Eigen::Index>(
            conf_info.atoms_froz_active.positions.size()) /
        3;
    Eigen::Index D = 3 * N_mov;
    int d_feat = static_cast<int>(N_mov * (N_mov - 1) / 2 + N_mov * N_fro);

    H_phi_direction.resize(d_feat, D);
    H_phi_direction.setZero();

    auto direction_at = [&](Eigen::Index atom) {
        return Eigen::Vector3d(direction(3 * atom + 0),
                               direction(3 * atom + 1),
                               direction(3 * atom + 2));
    };

    int f = 0;

    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        Eigen::Vector3d vj = direction_at(j);
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            Eigen::Vector3d xi = coord::at(x, 0, static_cast<Index_t>(i));
            Eigen::Vector3d vi = direction_at(i);
            Eigen::Vector3d delta = xj - xi;
            Eigen::Vector3d delta_v = vj - vi;
            double r = delta.norm();
            double inv_r = 1.0 / r;
            double inv_r3 = inv_r * inv_r * inv_r;
            double inv_r5 = inv_r3 * inv_r * inv_r;

            const Eigen::Vector3d dgrad =
                delta_v * inv_r3 -
                3.0 * delta * delta.dot(delta_v) * inv_r5;
            for (int d = 0; d < 3; ++d) {
                H_phi_direction(f, 3 * j + d) = -dgrad(d);
                H_phi_direction(f, 3 * i + d) = dgrad(d);
            }
            ++f;
        }
    }

    for (Eigen::Index j = 0; j < N_mov; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        Eigen::Vector3d vj = direction_at(j);
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            Eigen::Vector3d fi = coord::at(
                conf_info.atoms_froz_active.positions, 0,
                static_cast<Index_t>(i));
            Eigen::Vector3d delta = xj - fi;
            double r = delta.norm();
            double inv_r = 1.0 / r;
            double inv_r3 = inv_r * inv_r * inv_r;
            double inv_r5 = inv_r3 * inv_r * inv_r;

            const Eigen::Vector3d dgrad =
                vj * inv_r3 - 3.0 * delta * delta.dot(vj) * inv_r5;
            for (int d = 0; d < 3; ++d) {
                H_phi_direction(f, 3 * j + d) = -dgrad(d);
            }
            ++f;
        }
    }
}

void InverseDistanceDescriptor::computeDirectionalSecond(
    const Coord& x, const AtomsConfiguration& conf_info,
    const Eigen::VectorXd& direction,
    Eigen::VectorXd& phi_directional_second) {
    Eigen::Index N_mov =
        static_cast<Eigen::Index>(conf_info.atoms_mov.positions.size()) / 3;
    Eigen::Index N_fro =
        static_cast<Eigen::Index>(
            conf_info.atoms_froz_active.positions.size()) /
        3;
    int d_feat = static_cast<int>(N_mov * (N_mov - 1) / 2 + N_mov * N_fro);

    phi_directional_second.resize(d_feat);

    auto direction_at = [&](Eigen::Index atom) {
        return Eigen::Vector3d(direction(3 * atom + 0),
                               direction(3 * atom + 1),
                               direction(3 * atom + 2));
    };

    int f = 0;

    for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        Eigen::Vector3d vj = direction_at(j);
        for (Eigen::Index i = j + 1; i < N_mov; ++i) {
            Eigen::Vector3d xi = coord::at(x, 0, static_cast<Index_t>(i));
            Eigen::Vector3d vi = direction_at(i);
            phi_directional_second(f++) =
                inverseDistanceDirectionalPair(xj - xi, vj - vi)
                    .directional_second;
        }
    }

    for (Eigen::Index j = 0; j < N_mov; ++j) {
        Eigen::Vector3d xj = coord::at(x, 0, static_cast<Index_t>(j));
        Eigen::Vector3d vj = direction_at(j);
        for (Eigen::Index i = 0; i < N_fro; ++i) {
            Eigen::Vector3d fi = coord::at(
                conf_info.atoms_froz_active.positions, 0,
                static_cast<Index_t>(i));
            phi_directional_second(f++) =
                inverseDistanceDirectionalPair(xj - fi, vj)
                    .directional_second;
        }
    }
}

}  // namespace gpr
