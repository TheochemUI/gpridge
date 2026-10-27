// SPDX-License-Identifier: MIT
#include "HarmonicReference.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "FrequencyFittedKinetic.h"

namespace gpr::quantum {
namespace {
void symmetric(const Eigen::MatrixXd& matrix, Eigen::Index dimension)
{
    if (matrix.rows() != dimension || matrix.cols() != dimension ||
        !matrix.allFinite() ||
        (matrix - matrix.transpose()).norm() >
            1e-12 * std::max(1., matrix.norm()))
        throw std::invalid_argument(
            "Finite matching symmetric curvature required");
}
}  // namespace
Eigen::MatrixXd stationaryBathReference(const Eigen::MatrixXd& hessian,
                                        const Eigen::MatrixXd& directions)
{
    const auto d = hessian.rows(), k = directions.cols();
    if (!d || !k || k > d || directions.rows() != d || !directions.allFinite())
        throw std::invalid_argument(
            "Finite nonempty matching reaction directions required");
    symmetric(hessian, d);
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(directions);
    if (qr.rank() != k)
        throw std::invalid_argument("Independent reaction directions required");
    const Eigen::MatrixXd q =
        qr.householderQ() * Eigen::MatrixXd::Identity(d, d);
    const Eigen::MatrixXd v = q.leftCols(k), w = q.rightCols(d - k);
    const Eigen::MatrixXd a = v.transpose() * hessian * v;
    const double tolerance =
        128 * std::numeric_limits<double>::epsilon() * d * hessian.norm();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> gram(a);
    if (gram.info() != Eigen::Success || !gram.eigenvalues().allFinite() ||
        gram.eigenvalues().maxCoeff() >= -tolerance)
        throw std::invalid_argument(
            "Reaction restriction must be resolved negative definite");
    if (k == d) return Eigen::MatrixXd::Zero(d, d);
    const Eigen::MatrixXd b = v.transpose() * hessian * w;
    const Eigen::MatrixXd schur =
        w.transpose() * hessian * w - b.transpose() * a.ldlt().solve(b);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> bath(
        .5 * (schur + schur.transpose()));
    if (bath.info() != Eigen::Success || !bath.eigenvalues().allFinite() ||
        bath.eigenvalues().minCoeff() < -tolerance)
        throw std::invalid_argument(
            "Reaction span leaves an unstable bath direction");
    const Eigen::MatrixXd factor =
        w * bath.eigenvectors() *
        bath.eigenvalues().cwiseMax(0.).cwiseSqrt().asDiagonal();
    const Eigen::MatrixXd result = factor * factor.transpose();
    if (!result.allFinite())
        throw std::overflow_error("Nonfinite stationary bath reference");
    return result;
}
HarmonicReference::HarmonicReference(Eigen::MatrixXd curvature, double duration)
    : HarmonicReference(std::move(curvature), duration,
                        ReferenceDiscretization::SymmetricResidual)
{
}
HarmonicReference::HarmonicReference(Eigen::MatrixXd curvature, double duration,
                                     ReferenceDiscretization discretization)
    : curvature_(std::move(curvature))
{
    if (!curvature_.rows())
        throw std::invalid_argument("Nonempty reference required");
    symmetric(curvature_, curvature_.rows());
    if (discretization == ReferenceDiscretization::FrequencyFittedKinetic) {
        fitted_ = true;
        kernel_ = frequencyFittedKinetic(curvature_, duration);
        return;
    }
    if (discretization != ReferenceDiscretization::SymmetricResidual)
        throw std::invalid_argument("Unknown reference discretization");
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(curvature_);
    const double tolerance = 128 * std::numeric_limits<double>::epsilon() *
                             curvature_.rows() * curvature_.norm();
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite() ||
        eigen.eigenvalues().minCoeff() < -tolerance)
        throw std::invalid_argument(
            "Harmonic reference must be positive semidefinite");
    if (eigen.eigenvalues().minCoeff() < 0)
        curvature_ = eigen.eigenvectors() *
                     eigen.eigenvalues().cwiseMax(0.).asDiagonal() *
                     eigen.eigenvectors().transpose();
    kernel_ = gaussian::exactSegment(curvature_, duration);
}
HarmonicLinkEvaluation HarmonicReference::evaluate(
    const Eigen::VectorXd& left, const Eigen::VectorXd& right,
    const PotentialEvaluation& leftPotential,
    const PotentialEvaluation& rightPotential, double energyShift) const
{
    const auto d = curvature_.rows();
    if (left.size() != d || right.size() != d || !left.allFinite() ||
        !right.allFinite() || leftPotential.gradient.size() != d ||
        rightPotential.gradient.size() != d ||
        !leftPotential.gradient.allFinite() ||
        !rightPotential.gradient.allFinite() ||
        !std::isfinite(leftPotential.energy) ||
        !std::isfinite(rightPotential.energy) || !std::isfinite(energyShift))
        throw std::invalid_argument(
            "Finite mass-coordinate link values required");
    const double h = kernel_.duration;
    if (fitted_) {
        const Eigen::VectorXd difference = left - right;
        HarmonicLinkEvaluation result;
        result.action = .5 * difference.dot(kernel_.L * difference) +
                        .5 * h *
                            ((leftPotential.energy - energyShift) +
                             (rightPotential.energy - energyShift));
        result.leftGradient =
            kernel_.L * difference + .5 * h * leftPotential.gradient;
        result.rightGradient =
            -kernel_.L * difference + .5 * h * rightPotential.gradient;
        if (!std::isfinite(result.action) || !result.leftGradient.allFinite() ||
            !result.rightGradient.allFinite())
            throw std::overflow_error("Nonfinite frequency-fitted link action");
        return result;
    }
    const Eigen::VectorXd sum = left + right, difference = left - right;
    const Eigen::MatrixXd slow = kernel_.A - kernel_.L,
                          fast = kernel_.A + kernel_.L;
    HarmonicLinkEvaluation result;
    result.action = .25 * sum.dot(slow * sum) +
                    .25 * difference.dot(fast * difference) +
                    .5 * h *
                        ((leftPotential.energy - energyShift) -
                         .5 * left.dot(curvature_ * left) +
                         (rightPotential.energy - energyShift) -
                         .5 * right.dot(curvature_ * right));
    result.leftGradient = .5 * (slow * sum + fast * difference) +
                          .5 * h * (leftPotential.gradient - curvature_ * left);
    result.rightGradient =
        .5 * (slow * sum - fast * difference) +
        .5 * h * (rightPotential.gradient - curvature_ * right);
    if (!std::isfinite(result.action) || !result.leftGradient.allFinite() ||
        !result.rightGradient.allFinite())
        throw std::overflow_error("Nonfinite harmonic-reference link action");
    return result;
}
gaussian::Segment HarmonicReference::quadratic(
    const Eigen::MatrixXd& leftHessian,
    const Eigen::MatrixXd& rightHessian) const
{
    symmetric(leftHessian, curvature_.rows());
    symmetric(rightHessian, curvature_.rows());
    auto result = kernel_;
    if (fitted_) {
        result.A += .5 * kernel_.duration * leftHessian;
        result.rightA = kernel_.A + .5 * kernel_.duration * rightHessian;
        if (!result.A.allFinite() || !result.rightA.allFinite())
            throw std::overflow_error(
                "Nonfinite frequency-fitted link Hessian");
        return result;
    }
    result.A += .5 * kernel_.duration * (leftHessian - curvature_);
    result.rightA =
        kernel_.A + .5 * kernel_.duration * (rightHessian - curvature_);
    if (!result.A.allFinite() || !result.rightA.allFinite())
        throw std::overflow_error("Nonfinite harmonic-reference link Hessian");
    return result;
}
}  // namespace gpr::quantum
