// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
namespace gpr::quantum::bathresponse {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
struct Model {
    Matrix stiffness, coupling;
    // With state (u,p), d(state)/dt = -gleDrift()*state + gleInput()*a.
    // This Hamiltonian bath has no thermostat or fitted dissipation.
    Matrix gleDrift() const
    {
        const auto n = stiffness.rows();
        Matrix drift = Matrix::Zero(2 * n, 2 * n);
        drift.topRightCorner(n, n) = -Matrix::Identity(n, n);
        drift.bottomLeftCorner(n, n) = stiffness;
        return drift;
    }
    Matrix gleInput() const
    {
        Matrix input = Matrix::Zero(2 * stiffness.rows(), coupling.cols());
        input.bottomRows(stiffness.rows()) = coupling;
        return input;
    }
    Matrix gleOutput() const
    {
        Matrix output = Matrix::Zero(coupling.cols(), 2 * stiffness.rows());
        output.leftCols(stiffness.rows()) = coupling.transpose();
        return output;
    }
    Matrix response(double shift) const
    {
        Matrix shifted = stiffness;
        shifted.diagonal().array() += shift;
        Eigen::LLT<Matrix> factor(shifted);
        if (factor.info() != Eigen::Success)
            throw std::domain_error("Positive shifted bath stiffness required");
        const Matrix result = coupling.transpose() * factor.solve(coupling);
        if (!result.allFinite())
            throw std::overflow_error("Bath response exceeds range");
        return .5 * (result + result.transpose());
    }
};
struct Bounds {
    Model lowerModel, upperModel;
    Matrix residualDirections;
    Vector residualSingularValues;
    Matrix lower, upper;
};
// A is self-adjoint and A >= alpha I. Q is orthonormal, AQ contains
// native operator actions, and range(B) lies in range(Q). The caller
// supplies the global lower bound; projected Ritz values cannot prove it.
inline Bounds boundResponse(const Matrix& B, const Matrix& Q, const Matrix& AQ,
                            double alpha, double shift)
{
    const auto n = B.rows(), r = B.cols(), m = Q.cols();
    if (n <= 0 || r <= 0 || m <= 0 || m > n || Q.rows() != n ||
        AQ.rows() != n || AQ.cols() != m || !B.allFinite() || !Q.allFinite() ||
        !AQ.allFinite() || !std::isfinite(alpha) || alpha < 0 ||
        !std::isfinite(shift) || !(shift + alpha > 0))
        throw std::invalid_argument(
            "Finite compatible bath data and positive spectral shift required");
    const double epsilon = 256 * std::numeric_limits<double>::epsilon() * n;
    if ((Q.transpose() * Q - Matrix::Identity(m, m)).norm() > epsilon)
        throw std::invalid_argument("Orthonormal bath response basis required");
    const Matrix G = Q.transpose() * B;
    const Matrix missing = B - Q * G;
    for (Eigen::Index j = 0; j < r; ++j)
        if (missing.col(j).stableNorm() > epsilon * B.col(j).stableNorm())
            throw std::invalid_argument(
                "Bath coupling lies outside the supplied basis");
    Matrix T = Q.transpose() * AQ;
    const double operatorScale = AQ.stableNorm();
    if ((T - T.transpose()).norm() > epsilon * operatorScale)
        throw std::invalid_argument(
            "Self-adjoint bath operator actions required");
    T = (.5 * T + .5 * T.transpose()).eval();
    Matrix positive = T;
    positive.diagonal().array() -= alpha;
    Eigen::SelfAdjointEigenSolver<Matrix> spectrum(positive);
    const double tolerance = epsilon * std::max(operatorScale, std::abs(alpha));
    if (spectrum.info() != Eigen::Success ||
        spectrum.eigenvalues().minCoeff() < -tolerance)
        throw std::domain_error(
            "Bath actions violate the declared spectral lower bound");
    Bounds result;
    result.lowerModel = {T, G};
    result.lower = result.lowerModel.response(shift);
    if (m == n) {
        result.upperModel = result.lowerModel;
        result.upper = result.lower;
        result.residualDirections = Matrix(n, 0);
        result.residualSingularValues = Vector(0);
        return result;
    }
    Matrix residual = AQ - Q * T;
    for (int pass = 0; pass < 2; ++pass)
        residual.noalias() -= Q * (Q.transpose() * residual).eval();
    Eigen::JacobiSVD<Matrix> factor(residual,
                                    Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (factor.info() != Eigen::Success)
        throw std::runtime_error("Bath residual factorization failed");
    result.residualDirections = factor.matrixU();
    result.residualSingularValues = factor.singularValues();
    const Matrix F =
        factor.singularValues().asDiagonal() * factor.matrixV().transpose();
    Vector inverse = Vector::Zero(m);
    for (Eigen::Index j = 0; j < m; ++j) {
        if (spectrum.eigenvalues()[j] > tolerance)
            inverse[j] = 1 / spectrum.eigenvalues()[j];
        else if ((F * spectrum.eigenvectors().col(j)).stableNorm() >
                 epsilon * operatorScale)
            throw std::domain_error(
                "Bath residual leaves the supported stiffness range");
    }
    const Matrix pseudoinverse = spectrum.eigenvectors() *
                                 inverse.asDiagonal() *
                                 spectrum.eigenvectors().transpose();
    Matrix extended = Matrix::Zero(2 * m, 2 * m);
    extended.topLeftCorner(m, m) = T;
    extended.bottomLeftCorner(m, m) = F;
    extended.topRightCorner(m, m) = F.transpose();
    extended.bottomRightCorner(m, m) = F * pseudoinverse * F.transpose();
    extended.bottomRightCorner(m, m).diagonal().array() += alpha;
    Matrix coupling = Matrix::Zero(2 * m, r);
    coupling.topRows(m) = G;
    result.upperModel = {std::move(extended), std::move(coupling)};
    result.upper = result.upperModel.response(shift);
    return result;
}
}  // namespace gpr::quantum::bathresponse
