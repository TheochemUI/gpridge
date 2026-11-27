// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>

#include "gpr/quantum/GaussianInfluenceFunctional.h"
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
namespace {
struct Fixture {
    Matrix reference, projection, curvature;
    Vector source;
    double hbar;
};
int checks = 0;
double actionError = 0., gradientError = 0., hessianError = 0.;
Fixture fixture()
{
    Fixture value;
    value.reference = Matrix::Zero(5, 5);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
            value.reference(i, j) =
                i == j ? 2. + .1 * i : .01 / (1 + std::abs(i - j));
    value.projection = Matrix::Zero(5, 3);
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 3; ++j)
            value.projection(i, j) =
                (i == j ? 1. : 0.) + .1 * (j + 1) / (i + 1);
    value.curvature = Matrix::Zero(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            value.curvature(i, j) =
                i == j ? (i == 1 ? .4 : -.15) : .02 / (1 + std::abs(i - j));
    value.source = Vector::Zero(3);
    for (int i = 0; i < 3; ++i)
        value.source(i) = .1 * (i + 1);
    value.hbar = .73;
    return value;
}
void check(bool value, const char* label)
{
    ++checks;
    if (!value) throw std::runtime_error(label);
}
double fullAction(const Fixture& value, const Matrix& curvature,
                  const Vector& source)
{
    const Matrix full = value.reference + value.projection * curvature *
                                              value.projection.transpose();
    const Vector force = value.projection * source;
    Eigen::SelfAdjointEigenSolver<Matrix> referenceSpectrum(value.reference);
    Eigen::SelfAdjointEigenSolver<Matrix> fullSpectrum(full);
    check(referenceSpectrum.info() == Eigen::Success,
          "reference spectrum failed");
    check(fullSpectrum.info() == Eigen::Success, "full spectrum failed");
    check((referenceSpectrum.eigenvalues().array() > 0.).all(),
          "nonpositive reference");
    check((fullSpectrum.eigenvalues().array() > 0.).all(),
          "nonpositive full operator");
    const double determinant =
        fullSpectrum.eigenvalues().array().log().sum() -
        referenceSpectrum.eigenvalues().array().log().sum();
    return -.5 * force.dot(full.ldlt().solve(force)) +
           .5 * value.hbar * determinant;
}
double coordinateAction(const Fixture& value, double x, double y)
{
    const Matrix identity = Matrix::Identity(3, 3);
    const Matrix all = Matrix::Constant(3, 3, .05);
    const Matrix curvature =
        value.curvature + x * (.2 * identity + .1 * value.curvature) +
        y * (all - .1 * value.curvature) + x * y * .03 * identity;
    const Vector source = value.source + x * .3 * value.source +
                          y * .2 * value.source.reverse() -
                          x * y * .1 * value.source;
    return fullAction(value, curvature, source);
}
gaussianinfluence::Result compareFull(const Fixture& value)
{
    const Matrix projected = value.projection.transpose() *
                             value.reference.ldlt().solve(value.projection);
    const auto result = gaussianinfluence::evaluate(projected, value.curvature,
                                                    value.source, value.hbar);
    const Matrix full = value.reference + value.projection * value.curvature *
                                              value.projection.transpose();
    const Matrix inverse = full.ldlt().solve(Matrix::Identity(5, 5));
    const Matrix expectedResponse =
        value.projection.transpose() * inverse * value.projection;
    const Vector expectedMean =
        -value.projection.transpose() *
        full.ldlt().solve(value.projection * value.source);
    const double expectedAction =
        fullAction(value, value.curvature, value.source);
    actionError = std::abs(result.action - expectedAction);
    check(actionError < 2e-12 * std::abs(expectedAction) + 1e-14,
          "full action mismatch");
    check((result.response - expectedResponse).norm() <
              2e-12 * expectedResponse.norm() + 1e-14,
          "full response mismatch");
    check((result.mean - expectedMean).norm() <
              2e-12 * expectedMean.norm() + 1e-14,
          "full mean mismatch");
    check(
        (value.hbar * result.response - value.hbar * expectedResponse).norm() <
            2e-12 * value.hbar * expectedResponse.norm() + 1e-14,
        "physical covariance mismatch");
    return result;
}
Eigen::Vector2d numericalHessian(const Fixture& value)
{
    const double h = 5e-4;
    Eigen::Vector2d result;
    result(0) =
        (coordinateAction(value, h, h) - coordinateAction(value, h, -h) -
         coordinateAction(value, -h, h) + coordinateAction(value, -h, -h)) /
        (4. * h * h);
    result(1) =
        (coordinateAction(value, h, 0.) - 2. * coordinateAction(value, 0., 0.) +
         coordinateAction(value, -h, 0.)) /
        (h * h);
    return result;
}
void compareHessian(const Fixture& v, const gaussianinfluence::Result& r)
{
    const Matrix I = Matrix::Identity(3, 3);
    const Matrix Cx = .2 * I + .1 * v.curvature;
    const Matrix Cy = Matrix::Constant(3, 3, .05) - .1 * v.curvature;
    const Matrix Cxy = .03 * I;
    const Vector fx = .3 * v.source;
    const Vector fy = .2 * v.source.reverse();
    const Vector fxy = -.1 * v.source;
    const double mixed = gaussianinfluence::coordinateHessian(r, Cx, fx, Cy, fy,
                                                              Cxy, fxy, v.hbar);
    const double diagonal = gaussianinfluence::coordinateHessian(
        r, Cx, fx, Cx, fx, Matrix::Zero(3, 3), Vector::Zero(3), v.hbar);
    const double transposed = gaussianinfluence::coordinateHessian(
        r, Cy, fy, Cx, fx, Cxy, fxy, v.hbar);
    const Eigen::Vector2d expected = numericalHessian(v);
    hessianError = std::max(std::abs(mixed - expected(0)),
                            std::abs(diagonal - expected(1)));
    check(hessianError <
              3e-7 * (std::abs(expected(0)) + std::abs(expected(1))) + 2e-8,
          "coordinate Hessian finite difference mismatch");
    check(std::abs(mixed - transposed) < 1e-13,
          "coordinate Hessian is asymmetric");
    check(diagonal < 0., "linear source-curvature response is not concave");
}
void compareGradient(const Fixture& value,
                     const gaussianinfluence::Result& result)
{
    const Matrix identity = Matrix::Identity(3, 3);
    const Matrix all = Matrix::Constant(3, 3, .05);
    const double step = 2e-5;
    const double first = (coordinateAction(value, step, 0.) -
                          coordinateAction(value, -step, 0.)) /
                         (2. * step);
    const double second = (coordinateAction(value, 0., step) -
                           coordinateAction(value, 0., -step)) /
                          (2. * step);
    const double actualFirst = gaussianinfluence::coordinateGradient(
        result, .2 * identity + .1 * value.curvature, .3 * value.source,
        value.hbar);
    const double actualSecond = gaussianinfluence::coordinateGradient(
        result, all - .1 * value.curvature, .2 * value.source.reverse(),
        value.hbar);
    gradientError = std::max(std::abs(actualFirst - first),
                             std::abs(actualSecond - second));
    check(gradientError < 2e-8 * (std::abs(first) + std::abs(second)) + 2e-10,
          "coordinate gradient finite difference mismatch");
}
}  // namespace
int main()
{
    const Fixture value = fixture();
    const auto result = compareFull(value);
    compareGradient(value, result);
    compareHessian(value, result);
    std::printf(
        "checks=%d action_error=%.17g gradient_error=%.17g "
        "hessian_error=%.17g\n",
        checks, actionError, gradientError, hessianError);
}
