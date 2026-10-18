// SPDX-License-Identifier: MIT
#include "HarmonicReference.h"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace gpr::quantum {
namespace {
void symmetric(const Eigen::MatrixXd& matrix, Eigen::Index dimension) {
    if (matrix.rows()!=dimension || matrix.cols()!=dimension ||
        !matrix.allFinite() || (matrix-matrix.transpose()).norm()>
          1e-12*std::max(1.,matrix.norm()))
        throw std::invalid_argument("Finite matching symmetric curvature required");
}
}
HarmonicReference::HarmonicReference(Eigen::MatrixXd curvature, double duration)
    : curvature_(std::move(curvature)) {
    if (!curvature_.rows()) throw std::invalid_argument("Nonempty reference required");
    symmetric(curvature_,curvature_.rows());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(curvature_);
    if (eigen.info()!=Eigen::Success || !eigen.eigenvalues().allFinite() ||
        eigen.eigenvalues().minCoeff()<0)
        throw std::invalid_argument("Harmonic reference must be positive semidefinite");
    kernel_=gaussian::exactSegment(curvature_,duration);
}
HarmonicLinkEvaluation HarmonicReference::evaluate(
    const Eigen::VectorXd& left, const Eigen::VectorXd& right,
    const PotentialEvaluation& leftPotential,
    const PotentialEvaluation& rightPotential, double energyShift) const {
    const auto d=curvature_.rows();
    if (left.size()!=d || right.size()!=d || !left.allFinite() || !right.allFinite() ||
        leftPotential.gradient.size()!=d || rightPotential.gradient.size()!=d ||
        !leftPotential.gradient.allFinite() || !rightPotential.gradient.allFinite() ||
        !std::isfinite(leftPotential.energy) || !std::isfinite(rightPotential.energy) ||
        !std::isfinite(energyShift))
        throw std::invalid_argument("Finite mass-coordinate link values required");
    const double h=kernel_.duration;
    HarmonicLinkEvaluation result;
    result.action=.5*left.dot(kernel_.A*left)+.5*right.dot(kernel_.A*right)
        -left.dot(kernel_.L*right)+.5*h*(leftPotential.energy+rightPotential.energy
          -.5*left.dot(curvature_*left)-.5*right.dot(curvature_*right)-2*energyShift);
    result.leftGradient=kernel_.A*left-kernel_.L*right
        +.5*h*(leftPotential.gradient-curvature_*left);
    result.rightGradient=kernel_.A*right-kernel_.L*left
        +.5*h*(rightPotential.gradient-curvature_*right);
    if (!std::isfinite(result.action) || !result.leftGradient.allFinite() ||
        !result.rightGradient.allFinite())
        throw std::overflow_error("Nonfinite harmonic-reference link action");
    return result;
}
gaussian::Segment HarmonicReference::quadratic(
    const Eigen::MatrixXd& leftHessian, const Eigen::MatrixXd& rightHessian) const {
    symmetric(leftHessian,curvature_.rows());
    symmetric(rightHessian,curvature_.rows());
    auto result=kernel_;
    result.A+=.5*kernel_.duration*(leftHessian-curvature_);
    result.rightA=kernel_.A+.5*kernel_.duration*(rightHessian-curvature_);
    if (!result.A.allFinite() || !result.rightA.allFinite())
        throw std::overflow_error("Nonfinite harmonic-reference link Hessian");
    return result;
}
}
