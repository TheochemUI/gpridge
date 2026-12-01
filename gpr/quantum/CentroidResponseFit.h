// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gpr::quantum::bathresponse {
struct CentroidResponseFit {
    Eigen::MatrixXd response;
    Eigen::MatrixXd conditionalCovariance;
    Eigen::MatrixXd meanMomentResidual;
    Eigen::MatrixXd scoreMomentResidual;
    double scaledMeanResidual;
    double relativeScoreResidual;
};

namespace centroid_detail {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
inline Eigen::SelfAdjointEigenSolver<Matrix> spectrum(const Matrix& value)
{
    if (!value.allFinite())
        throw std::overflow_error(
            "Centroid moment exceeds floating-point range");
    const double tolerance = 128 * std::numeric_limits<double>::epsilon() *
                             value.rows() * value.stableNorm();
    if ((value - value.transpose()).stableNorm() > tolerance)
        throw std::invalid_argument("Symmetric centroid moments required");
    Eigen::SelfAdjointEigenSolver<Matrix> eig(.5 * value +
                                              .5 * value.transpose());
    if (eig.info() != Eigen::Success)
        throw std::runtime_error("Centroid moment eigendecomposition failed");
    if (eig.eigenvalues().minCoeff() < -tolerance)
        throw std::domain_error(
            "Positive semidefinite centroid moments required");
    return eig;
}
inline Matrix root(const Matrix& value)
{
    auto eig = spectrum(value);
    const Vector values = eig.eigenvalues().cwiseMax(0.).cwiseSqrt();
    return eig.eigenvectors() * values.asDiagonal() *
           eig.eigenvectors().transpose();
}
inline double ratio(double numerator, double denominator)
{
    return denominator == 0. ? 0. : numerator / denominator;
}
inline double checked(long double value)
{
    const double result = static_cast<double>(value);
    if (!std::isfinite(result))
        throw std::overflow_error(
            "Centroid response exceeds floating-point range");
    return result;
}
}  // namespace centroid_detail

/** Fit R = B^T A^-1 B from uncentered second moments of forcing a and
 * projected bath centroid y. The conditional model is y|a ~ N(-R a,R/beta).
 * The score gives R Caa R + R/beta = Cyy. Mean consistency is an independent
 * diagnostic; solving the score cannot establish that the physical bath is
 * harmonic. For nonlinear forcing, a is its imaginary-time average.
 */
inline CentroidResponseFit fitCentroidResponse(const Eigen::MatrixXd& Caa,
                                               const Eigen::MatrixXd& Cyy,
                                               const Eigen::MatrixXd& Cya,
                                               double beta)
{
    using namespace centroid_detail;
    const auto n = Cyy.rows();
    if (n <= 0 || Cyy.cols() != n || Caa.rows() != n || Caa.cols() != n ||
        Cya.rows() != n || Cya.cols() != n || !Caa.allFinite() ||
        !Cyy.allFinite() || !Cya.allFinite() || !std::isfinite(beta) ||
        !(beta > 0.) || !std::isfinite(1. / beta) || !(1. / beta > 0.))
        throw std::invalid_argument(
            "Finite compatible centroid moments and positive beta required");
    Vector scale(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (Cyy(i, i) < 0.)
            throw std::domain_error("Nonnegative centroid variance required");
        if (Cyy(i, i) == 0. && ((Cyy.row(i).array() != 0.).any() ||
                                (Cyy.col(i).array() != 0.).any()))
            throw std::domain_error(
                "Zero centroid variance requires a zero covariance row");
        scale[i] = Cyy(i, i) == 0. ? 1. : std::sqrt(Cyy(i, i));
    }
    Matrix aa(n, n), yy(n, n), ya(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j) {
            const long double si = scale[i], sj = scale[j];
            aa(i, j) = checked(static_cast<long double>(Caa(i, j)) * si * sj);
            yy(i, j) = checked(static_cast<long double>(Cyy(i, j)) / si / sj);
            ya(i, j) = checked(static_cast<long double>(Cya(i, j)) * sj / si);
        }
    spectrum(aa);
    const Matrix S = root(yy);
    auto eig = spectrum(S * aa * S);
    const double b = 1. / beta;
    Vector weights(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double lambda = std::max(0., eig.eigenvalues()[i]);
        weights[i] = 1. / (.5 * b + .5 * std::hypot(b, 2 * std::sqrt(lambda)));
    }
    Matrix response = S * eig.eigenvectors() * weights.asDiagonal() *
                      eig.eigenvectors().transpose() * S;
    response = (.5 * response + .5 * response.transpose()).eval();
    const Matrix meanResidual = ya + response * aa;
    const Matrix quadratic = response * aa * response;
    const Matrix scoreResidual = quadratic + b * response - yy;
    CentroidResponseFit result;
    result.scaledMeanResidual =
        ratio(meanResidual.stableNorm(),
              std::max(ya.stableNorm(), (response * aa).stableNorm()));
    result.relativeScoreResidual =
        ratio(scoreResidual.stableNorm(),
              std::max({yy.stableNorm(), quadratic.stableNorm(),
                        (b * response).stableNorm()}));
    result.response.resize(n, n);
    result.conditionalCovariance.resize(n, n);
    result.meanMomentResidual.resize(n, n);
    result.scoreMomentResidual.resize(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j) {
            const long double si = scale[i], sj = scale[j];
            const long double entry =
                static_cast<long double>(response(i, j)) * si * sj;
            result.response(i, j) = checked(entry);
            result.conditionalCovariance(i, j) = checked(entry / beta);
            result.meanMomentResidual(i, j) =
                checked(static_cast<long double>(meanResidual(i, j)) * si / sj);
            result.scoreMomentResidual(i, j) = checked(
                static_cast<long double>(scoreResidual(i, j)) * si * sj);
        }
    return result;
}
}  // namespace gpr::quantum::bathresponse
