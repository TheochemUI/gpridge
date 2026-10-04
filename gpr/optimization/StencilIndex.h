// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_OPTIMIZATION_STENCIL_INDEX_H_
#define GPR_OPTIMIZATION_STENCIL_INDEX_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace gpr::optim {

/// Saddle index of a complete Cartesian central-difference stencil, decided
/// as the independent validation decides it: the mass-weighted Hessian on
/// the vibrational complement of rigid motion, signed against the spectral
/// norm of its antisymmetric part. Weak modes inside that resolution are
/// refined by a Richardson pair of stencils along each mode.
struct StencilIndex {
    bool valid = false;
    /// Vibrational eigenvalues, ascending, eV/(A^2 amu).
    Eigen::VectorXd curvatures;
    /// Mass-weighted eigenvectors on the 3N coordinates.
    Eigen::MatrixXd modes;
    double resolution = 0.0;
    /// Symmetrized mass-weighted Hessian on the 3N coordinates.
    Eigen::MatrixXd hessian;
};

/// Mass-weighted translations and rotations as columns, about the centre
/// of mass.
inline Eigen::MatrixXd massWeightedRigidMotions(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses)
{
    const Eigen::Index n = masses.size();
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    for (Eigen::Index i = 0; i < n; ++i)
        centre += masses(i) * positions.segment<3>(3 * i);
    centre /= masses.sum();
    Eigen::MatrixXd basis = Eigen::MatrixXd::Zero(3 * n, 6);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double root = std::sqrt(masses(i));
        const Eigen::Vector3d r = positions.segment<3>(3 * i) - centre;
        for (int k = 0; k < 3; ++k) {
            basis(3 * i + k, k) = root;
            Eigen::Vector3d axis = Eigen::Vector3d::Zero();
            axis(k) = 1.0;
            basis.block<3, 1>(3 * i, 3 + k) = root * r.cross(axis);
        }
    }
    return basis;
}

/// `columns` holds the Cartesian Hessian actions: column j is the central
/// difference of the gradient along Cartesian coordinate j.
inline StencilIndex analyzeStencilIndex(const Eigen::MatrixXd& columns,
                                        const Eigen::VectorXd& positions,
                                        const Eigen::VectorXd& masses)
{
    StencilIndex out;
    const Eigen::Index dof = positions.size();
    if (columns.rows() != dof || columns.cols() != dof ||
        masses.size() * 3 != dof || !columns.allFinite())
        return out;
    Eigen::VectorXd inverse_root(dof);
    for (Eigen::Index k = 0; k < dof; ++k)
        inverse_root(k) = 1.0 / std::sqrt(masses(k / 3));
    const Eigen::MatrixXd weight = inverse_root * inverse_root.transpose();
    const Eigen::MatrixXd antisymmetric =
        (0.5 * (columns - columns.transpose())).cwiseProduct(weight);
    out.hessian = (0.5 * (columns + columns.transpose())).cwiseProduct(weight);
    out.resolution = antisymmetric.size() > 0
                         ? Eigen::JacobiSVD<Eigen::MatrixXd>(antisymmetric)
                               .singularValues()(0)
                         : 0.0;
    const Eigen::MatrixXd rigid = massWeightedRigidMotions(positions, masses);
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(rigid, Eigen::ComputeFullU);
    Eigen::Index rank = 0;
    for (Eigen::Index k = 0; k < svd.singularValues().size(); ++k)
        if (svd.singularValues()(k) > 1e-8) ++rank;
    const Eigen::MatrixXd vibrational = svd.matrixU().rightCols(dof - rank);
    const Eigen::MatrixXd projected =
        vibrational.transpose() * out.hessian * vibrational;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
        0.5 * (projected + projected.transpose()));
    if (spectrum.info() != Eigen::Success) return out;
    out.curvatures = spectrum.eigenvalues();
    out.modes = vibrational * spectrum.eigenvectors();
    const double scale = out.curvatures.cwiseAbs().maxCoeff();
    out.resolution =
        std::max(out.resolution, std::numeric_limits<double>::epsilon() *
                                     static_cast<double>(std::max<Eigen::Index>(
                                         1, out.curvatures.size())) *
                                     scale);
    out.valid = true;
    return out;
}

/// A weak mode refined by four gradients along it: both signs of the
/// stencil step and of half the step. The Richardson action is exact
/// through the quartic force term, and the difference of the two stencils
/// is its truncation estimate.
struct RefinedWeakModes {
    bool valid = false;
    /// Refined curvatures of the weak block, ascending, eV/(A^2 amu).
    Eigen::VectorXd curvatures;
    /// Their mass-weighted directions on the 3N coordinates.
    Eigen::MatrixXd modes;
    /// Entrywise error envelope of the refined block, as a spectral bound.
    double error = 0.0;
};

/// `weak` holds mass-weighted mode columns. `gradients` takes Cartesian
/// positions as columns and returns their gradients as rows, so the host
/// can evaluate the whole batch at once.
template <typename Gradients>
RefinedWeakModes refineWeakModes(const Eigen::VectorXd& positions,
                                 const Eigen::VectorXd& masses,
                                 const Eigen::MatrixXd& weak, double step,
                                 const Gradients& gradients)
{
    RefinedWeakModes out;
    const Eigen::Index dof = positions.size();
    const Eigen::Index k = weak.cols();
    if (k == 0 || weak.rows() != dof) return out;
    Eigen::VectorXd root(dof);
    for (Eigen::Index i = 0; i < dof; ++i)
        root(i) = std::sqrt(masses(i / 3));
    Eigen::MatrixXd directions(dof, k);
    Eigen::VectorXd norms(k);
    for (Eigen::Index j = 0; j < k; ++j) {
        const Eigen::VectorXd cartesian = weak.col(j).cwiseQuotient(root);
        norms(j) = cartesian.norm();
        if (!(norms(j) > 0.0)) return out;
        directions.col(j) = cartesian / norms(j);
    }
    Eigen::MatrixXd points(dof, 4 * k);
    const double offsets[4] = {step, -step, 0.5 * step, -0.5 * step};
    for (Eigen::Index j = 0; j < k; ++j)
        for (int o = 0; o < 4; ++o)
            points.col(4 * j + o) = positions + offsets[o] * directions.col(j);
    const Eigen::MatrixXd g = gradients(points);
    if (g.rows() != 4 * k || g.cols() != dof || !g.allFinite()) return out;
    Eigen::MatrixXd action(dof, k), truncation(dof, k);
    for (Eigen::Index j = 0; j < k; ++j) {
        const Eigen::VectorXd coarse =
            (g.row(4 * j) - g.row(4 * j + 1)).transpose() / (2.0 * step);
        const Eigen::VectorXd fine =
            (g.row(4 * j + 2) - g.row(4 * j + 3)).transpose() / step;
        // Mass-weighted action of the unit mass-weighted mode.
        action.col(j) =
            ((4.0 * fine - coarse) / 3.0).cwiseQuotient(root) * norms(j);
        truncation.col(j) =
            ((coarse - fine) / 3.0).cwiseQuotient(root) * norms(j);
    }
    const Eigen::MatrixXd projected = weak.transpose() * action;
    const Eigen::MatrixXd symmetric = 0.5 * (projected + projected.transpose());
    const Eigen::MatrixXd projected_error = weak.transpose() * truncation;
    const Eigen::MatrixXd envelope =
        0.5 * (projected_error.cwiseAbs() +
               projected_error.transpose().cwiseAbs()) +
        (0.5 * (projected - projected.transpose())).cwiseAbs();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(symmetric);
    if (spectrum.info() != Eigen::Success) return out;
    out.curvatures = spectrum.eigenvalues();
    out.modes = weak * spectrum.eigenvectors();
    out.error = Eigen::JacobiSVD<Eigen::MatrixXd>(envelope).singularValues()(0);
    out.valid = true;
    return out;
}

}  // namespace gpr::optim

#endif
