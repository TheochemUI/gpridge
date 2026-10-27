// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>
#include <cmath>
#include <functional>
#include <iostream>
#include <numbers>

#include "gpr/quantum/GaussianTwistedRestriction.h"
using namespace gpr::quantum::gaussian;
namespace {
int checks = 0;
void check(bool value)
{
    ++checks;
    if (!value)
        throw std::runtime_error("Curvature response check " +
                                 std::to_string(checks));
}
void reject(const std::function<void()>& call)
{
    bool failed = false;
    try {
        call();
    } catch (const std::exception&) {
        failed = true;
    }
    check(failed);
}
Matrix dense(const std::vector<Segment>& links)
{
    const Eigen::Index n = links.size(), d = links.front().A.rows();
    Matrix k = Matrix::Zero(n * d, n * d);
    for (Eigen::Index j = 0; j < n; ++j) {
        const auto next = (j + 1) % n;
        k.block(j * d, j * d, d, d) += links[j].A;
        k.block(next * d, next * d, d, d) += links[j].rightEndpoint();
        k.block(j * d, next * d, d, d) -= links[j].L;
        k.block(next * d, j * d, d, d) -= links[j].L.transpose();
    }
    return k;
}
double logdet(const Matrix& k, const Matrix& q)
{
    Eigen::SelfAdjointEigenSolver<Matrix> eigen(q.transpose() * k * q);
    return eigen.eigenvalues().cwiseAbs().array().log().sum();
}
}  // namespace
int main()
{
    try {
        for (int n: {3, 5}) {
            constexpr int d = 2;
            const double h = .2;
            Matrix hv = Matrix::Zero(d, d);
            hv(0, 0) = -.7;
            hv(1, 1) = 4;
            std::vector<Segment> links;
            const Matrix l = Matrix::Identity(d, d) / h;
            for (int j = 0; j < n; ++j)
                links.push_back(
                    {l + h * hv / 2, l, 2 * std::log(1 / h), h, 1, {}});
            Matrix normal = Matrix::Zero(n * d, 1);
            for (int j = 0; j < n; ++j)
                normal(j * d, 0) =
                    std::sqrt(2. / n) * std::sin(2 * std::numbers::pi * j / n);
            Eigen::HouseholderQR<Matrix> qr(normal);
            const Matrix q =
                (qr.householderQ() * Matrix::Identity(n * d, n * d))
                    .rightCols(n * d - 1);
            const Matrix k = dense(links), restricted = q.transpose() * k * q;
            Eigen::SelfAdjointEigenSolver<Matrix> eigen(restricted);
            check((eigen.eigenvalues().array() < 0).count() == 1);
            const Matrix expected = q * restricted.inverse() * q.transpose();
            const auto result = restrictedTraceInverseProjection(
                links, Matrix::Identity(d, d), normal,
                Matrix::Identity(n * d, n * d));
            check((result.inverse - expected).norm() < 1e-10);
            check(result.relativeEquationResidual < 1e-10);
            check(result.relativeConstraintResidual < 1e-10);
            check((result.inverse - result.inverse.transpose()).norm() < 1e-12);
            reject([&] {
                restrictedTraceCovarianceProjection(
                    links, Matrix::Identity(d, d), normal,
                    Matrix::Identity(n * d, n * d), .3);
            });
            const Matrix block = result.inverse.block(d, d, d, d);
            const Matrix measured = Matrix::Identity(d, d).leftCols(1);
            const auto influence =
                nodalCurvatureRateInfluence(block, h, measured);
            check(influence.unmeasuredDimension == 1);
            check((influence.logGaussianRateGradient + h * block / 2).norm() <
                  1e-12);
            check(
                (measured.transpose() * influence.unmeasuredDirection).norm() <
                1e-12);
            check(std::abs(influence.unmeasuredDirection.norm() - 1) < 1e-12);
            check(std::abs(influence.largestAbsoluteInfluence -
                           std::abs(influence.logGaussianRateGradient(1, 1))) <
                  1e-12);
            Matrix delta(d, d);
            delta << .6, .2, .2, -.3;
            const double step = 1e-5;
            auto plus = links, minus = links;
            plus[1].rightA = links[1].rightEndpoint();
            minus[1].rightA = links[1].rightEndpoint();
            plus[1].A += step * h * delta / 2;
            minus[1].A -= step * h * delta / 2;
            plus[0].rightA = l + h * hv / 2 + step * h * delta / 2;
            minus[0].rightA = l + h * hv / 2 - step * h * delta / 2;
            const double derivative =
                -.5 * (logdet(dense(plus), q) - logdet(dense(minus), q)) /
                (2 * step);
            check(std::abs(derivative -
                           (influence.logGaussianRateGradient.array() *
                            delta.array())
                               .sum()) < 2e-7);
            const auto full =
                nodalCurvatureRateInfluence(block, h, Matrix::Identity(d, d));
            check(full.unmeasuredDimension == 0 &&
                  full.largestAbsoluteInfluence == 0 &&
                  full.unmeasuredDirection.norm() == 0);
            const auto all =
                nodalCurvatureRateInfluence(block, h, Matrix(d, 0));
            check(all.unmeasuredDimension == d);
            check(std::abs(std::abs(all.unmeasuredDirection.dot(
                               all.logGaussianRateGradient *
                               all.unmeasuredDirection)) -
                           all.largestAbsoluteInfluence) < 1e-12);
            reject([&] { nodalCurvatureRateInfluence(block, -h, measured); });
            reject(
                [&] { nodalCurvatureRateInfluence(block, h, 2 * measured); });
            Matrix asymmetric = block;
            asymmetric(0, 1) += .01;
            reject(
                [&] { nodalCurvatureRateInfluence(asymmetric, h, measured); });
        }
        std::cout << checks
                  << " signed inverse, independent determinant derivative, "
                     "measured-span and rejection checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
