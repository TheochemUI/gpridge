// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace gpr::quantum {
using Vector = Eigen::VectorXd;
using Matrix = Eigen::MatrixXd;
// Rigid generators use one global molecular translation/rotation. Internal
// coordinates retain every vibrational direction, including an unstable mode.
inline Matrix molecularRigidModes(const Vector& x, const Vector& masses)
{
    if (x.size() != masses.size() || x.size() % 3 || !x.allFinite() ||
        !masses.allFinite() || !(masses.array() > 0).all())
        throw std::invalid_argument(
            "Finite molecular positions and positive Cartesian masses "
            "required");
    const auto atoms = x.size() / 3;
    double total = 0;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (Eigen::Index a = 0; a < atoms; ++a) {
        if (masses[3 * a] != masses[3 * a + 1] ||
            masses[3 * a] != masses[3 * a + 2])
            throw std::invalid_argument(
                "One isotropic mass per molecular atom required");
        total += masses[3 * a];
        center += masses[3 * a] * x.segment<3>(3 * a);
    }
    center /= total;
    Matrix candidates = Matrix::Zero(x.size(), 6);
    for (Eigen::Index a = 0; a < atoms; ++a)
        for (int k = 0; k < 3; ++k) {
            const double root = std::sqrt(masses[3 * a]);
            candidates(3 * a + k, k) = root;
            candidates.block<3, 1>(3 * a, 3 + k) =
                root * Eigen::Vector3d::Unit(k).cross(
                           Eigen::Vector3d(x.segment<3>(3 * a) - center));
        }
    Matrix rigid(x.size(), 6);
    Eigen::Index rank = 0;
    for (int k = 0; k < 6; ++k) {
        Vector v = candidates.col(k);
        const double original = v.norm();
        for (int repeat = 0; repeat < 2; ++repeat)
            for (Eigen::Index j = 0; j < rank; ++j)
                v -= rigid.col(j).dot(v) * rigid.col(j);
        if (v.norm() > 1e-10 * std::max(1., original))
            rigid.col(rank++) = v.normalized();
    }
    return rigid.leftCols(rank);
}
inline Matrix molecularInternalBasis(const Vector& x, const Vector& masses)
{
    const Matrix rigid = molecularRigidModes(x, masses);
    Eigen::HouseholderQR<Matrix> qr(rigid);
    const Matrix q = qr.householderQ() * Matrix::Identity(x.size(), x.size());
    return q.rightCols(x.size() - rigid.cols());
}
}  // namespace gpr::quantum
