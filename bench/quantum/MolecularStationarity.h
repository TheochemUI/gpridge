// SPDX-License-Identifier: MIT
#pragma once
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "gpr/quantum/MolecularGeometry.h"
#include "gpr/quantum/PotentialPath.h"
namespace gpr::quantum::bench {
using Vector = Eigen::VectorXd;
using Matrix = Eigen::MatrixXd;
using gpr::quantum::molecularInternalBasis;
using gpr::quantum::molecularRigidModes;
inline Matrix nativeForceHessian(const Vector& x,
                                 const PathPotential& potential,
                                 double step = 1e-3)
{
    if (!potential.evaluate || !(step > 0) || !std::isfinite(step))
        throw std::invalid_argument(
            "Native gradient and positive Hessian step required");
    Matrix h(x.size(), x.size());
    for (Eigen::Index k = 0; k < x.size(); ++k) {
        Vector p = x, m = x;
        p[k] += step;
        m[k] -= step;
        const auto vp = potential.evaluate(p), vm = potential.evaluate(m);
        if (vp.gradient.size() != x.size() || vm.gradient.size() != x.size())
            throw std::runtime_error("Native Hessian gradient shape differs");
        h.col(k) = (vp.gradient - vm.gradient) / (2 * step);
    }
    if (!h.allFinite())
        throw std::runtime_error("Native Hessian contains nonfinite values");
    return Matrix(.5 * (h + h.transpose()));
}
struct MolecularStationaryPoint {
    Vector x, gradient, internalEigenvalues;
    Matrix massHessian, internalModes;
    double energy{};
    std::size_t iterations{};
    bool converged{};
    std::string failure;
};
// Newton root refinement on the molecular vibrational space. Acceptance uses
// the full native Cartesian gradient, and the final inertia is measured.
inline MolecularStationaryPoint refineMolecularStationaryPoint(
    Vector x, const Vector& masses, const PathPotential& potential,
    double tolerance = 1e-7, std::size_t maximumIterations = 80,
    const std::function<void(const MolecularStationaryPoint&)>& retain = {})
{
    MassMetric metric(masses, Vector::Zero(x.size()));
    MolecularStationaryPoint out;
    for (std::size_t iteration = 0; iteration <= maximumIterations;
         ++iteration) {
        const auto value = potential.evaluate(x);
        out.x = x;
        out.energy = value.energy;
        out.gradient = value.gradient;
        out.iterations = iteration;
        const Matrix basis = molecularInternalBasis(x, masses);
        const Matrix h = metric.hessian(potential.hessian
                                            ? potential.hessian(x)
                                            : nativeForceHessian(x, potential));
        Eigen::SelfAdjointEigenSolver<Matrix> eig(
            Matrix(basis.transpose() * h * basis));
        if (eig.info() != Eigen::Success)
            throw std::runtime_error(
                "Native stationary curvature eigensolve failed");
        out.massHessian = h;
        out.internalEigenvalues = eig.eigenvalues();
        out.internalModes = basis * eig.eigenvectors();
        out.converged = value.gradient.norm() <= tolerance;
        if (retain) retain(out);
        if (out.converged) return out;
        if (iteration == maximumIterations) break;
        Vector inv = eig.eigenvalues();
        for (Eigen::Index k = 0; k < inv.size(); ++k) {
            if (std::abs(inv[k]) < 1e-10)
                throw std::runtime_error(
                    "Unresolved internal stationary curvature");
            inv[k] = 1 / inv[k];
        }
        const Vector gradient = metric.gradient(value.gradient);
        Vector step = -(out.internalModes * inv.asDiagonal() *
                        out.internalModes.transpose() * gradient)
                           .cwiseQuotient(metric.roots());
        const double largest = step.cwiseAbs().maxCoeff();
        if (largest > .15) step *= .15 / largest;
        bool accepted = false;
        for (int trial = 0; trial < 24; ++trial) {
            const Vector candidate = x + step;
            const auto check = potential.evaluate(candidate);
            if (check.gradient.norm() < value.gradient.norm()) {
                x = candidate;
                accepted = true;
                break;
            }
            step *= .5;
        }
        if (!accepted) {
            out.failure = "Native stationary gradient does not decrease";
            return out;
        }
    }
    out.failure = "Native stationary iteration limit";
    return out;
}
}  // namespace gpr::quantum::bench
