// SPDX-License-Identifier: MIT
#include "TwistedConstraintNewton.h"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gpr::quantum {
TwistedConstraintStep solveTwistedConstraints(
    const std::vector<Eigen::MatrixXd> &diagonal,
    const std::vector<Eigen::VectorXd> &gradient,
    const std::vector<Eigen::MatrixXd> &normals, double coupling,
    const Eigen::MatrixXd &twist, const Eigen::VectorXd &correction)
{
    if (!(coupling > 0) || !std::isfinite(coupling) || diagonal.empty())
        throw std::invalid_argument("Finite positive scalar coupling required");
    const Eigen::MatrixXd matrix =
        coupling * Eigen::MatrixXd::Identity(diagonal.front().rows(),
                                             diagonal.front().rows());
    return solveTwistedConstraints(diagonal, gradient, normals, matrix, twist,
                                   correction);
}

TwistedConstraintStep solveTwistedConstraints(
    const std::vector<Eigen::MatrixXd> &diagonal,
    const std::vector<Eigen::VectorXd> &gradient,
    const std::vector<Eigen::MatrixXd> &normals,
    const Eigen::MatrixXd &coupling, const Eigen::MatrixXd &twist,
    const Eigen::VectorXd &correction)
{
    using Matrix = Eigen::MatrixXd;
    using Vector = Eigen::VectorXd;
    if (diagonal.empty() || gradient.size() != diagonal.size() ||
        normals.size() != diagonal.size() || !coupling.allFinite() ||
        !correction.allFinite())
        throw std::invalid_argument("Invalid twisted constrained chain");
    const std::size_t n = diagonal.size();
    const Eigen::Index d = gradient.front().size(), k = correction.size();
    if (coupling.rows() != d || coupling.cols() != d ||
        (coupling - coupling.transpose()).norm() >
            64 * std::numeric_limits<double>::epsilon() * d *
                std::max(1., coupling.norm()))
        throw std::invalid_argument(
            "Finite symmetric matrix coupling required");
    if (!d || twist.rows() != d || twist.cols() != d || !twist.allFinite() ||
        (twist.transpose() * twist - Matrix::Identity(d, d)).norm() > 1e-12 * d)
        throw std::invalid_argument("Expected orthogonal twist");
    Matrix gram = Matrix::Zero(k, k);
    for (std::size_t j = 0; j < n; ++j) {
        if (diagonal[j].rows() != d || diagonal[j].cols() != d ||
            gradient[j].size() != d || normals[j].rows() != d ||
            normals[j].cols() != k || !diagonal[j].allFinite() ||
            !gradient[j].allFinite() || !normals[j].allFinite() ||
            (diagonal[j] - diagonal[j].transpose()).norm() >
                64 * std::numeric_limits<double>::epsilon() * d *
                    diagonal[j].norm())
            throw std::invalid_argument("Inconsistent constrained blocks");
        gram += normals[j].transpose() * normals[j];
    }
    if ((gram - Matrix::Identity(k, k)).norm() > 1e-10 * k)
        throw std::invalid_argument(
            "Constraint columns must be globally orthonormal");
    TwistedConstraintStep result;
    Matrix reduced = Matrix::Zero(d + k, d + k);
    Vector right(d + k);
    std::vector<Matrix> solved, inverse;
    if (n == 1) {
        reduced.topLeftCorner(d, d) =
            diagonal[0] - coupling * twist - twist.transpose() * coupling;
        reduced.topRightCorner(d, k) = normals[0];
        reduced.bottomLeftCorner(k, d) = normals[0].transpose();
        right.head(d) = -gradient[0];
        right.tail(k) = correction;
    } else {
        std::vector<Matrix> forward;
        for (std::size_t j = 1; j < n; ++j) {
            Matrix pivot = diagonal[j], rhs = Matrix::Zero(d, d + 1 + k);
            if (j == 1) rhs.leftCols(d) -= coupling;
            if (j + 1 == n) rhs.leftCols(d) -= coupling * twist;
            rhs.col(d) = gradient[j];
            rhs.rightCols(k) = normals[j];
            if (j > 1) {
                pivot -= coupling * inverse.back() * coupling;
                rhs += coupling * forward.back();
            }
            Eigen::FullPivLU<Matrix> factor(pivot);
            if (!factor.isInvertible()) return result;
            inverse.push_back(factor.solve(Matrix::Identity(d, d)));
            forward.push_back(factor.solve(rhs));
            if (!inverse.back().allFinite() || !forward.back().allFinite())
                return result;
        }
        solved = forward;
        for (std::size_t j = n - 2; j > 0; --j)
            solved[j - 1] += inverse[j - 1] * coupling * solved[j];
        const Matrix btSolve = -coupling * solved.front() -
                               twist.transpose() * coupling * solved.back();
        reduced.topLeftCorner(d, d) = diagonal[0] - btSolve.leftCols(d);
        reduced.topRightCorner(d, k) = normals[0] - btSolve.rightCols(k);
        reduced.bottomLeftCorner(k, d) =
            reduced.topRightCorner(d, k).transpose();
        Matrix qSolveQ = Matrix::Zero(k, k);
        Vector qSolveG = Vector::Zero(k);
        for (std::size_t j = 1; j < n; ++j) {
            qSolveQ += normals[j].transpose() * solved[j - 1].rightCols(k);
            qSolveG += normals[j].transpose() * solved[j - 1].col(d);
        }
        reduced.bottomRightCorner(k, k) = -qSolveQ;
        right.head(d) = -gradient[0] + btSolve.col(d);
        right.tail(k) = correction + qSolveG;
    }
    if (!reduced.allFinite() || !right.allFinite()) return result;
    Eigen::FullPivLU<Matrix> border(reduced);
    if (!border.isInvertible()) return result;
    const Vector endpoint = border.solve(right);
    if (!endpoint.allFinite()) return result;
    result.multipliers = endpoint.tail(k);
    result.displacement.push_back(endpoint.head(d));
    for (std::size_t j = 1; j < n; ++j)
        result.displacement.push_back(
            -solved[j - 1].col(d) -
            solved[j - 1].leftCols(d) * endpoint.head(d) -
            solved[j - 1].rightCols(k) * result.multipliers);
    double error = 0, scale = 0;
    Vector projected = Vector::Zero(k);
    for (std::size_t j = 0; j < n; ++j) {
        Vector residual = diagonal[j] * result.displacement[j] +
                          normals[j] * result.multipliers + gradient[j];
        if (j) residual -= coupling * result.displacement[j - 1];
        if (j + 1 < n) residual -= coupling * result.displacement[j + 1];
        if (!j)
            residual -=
                twist.transpose() * coupling * result.displacement.back();
        if (j + 1 == n)
            residual -= coupling * twist * result.displacement.front();
        error = std::max(error, residual.norm());
        scale = std::max(scale, gradient[j].norm());
        projected += normals[j].transpose() * result.displacement[j];
        if (!result.displacement[j].allFinite()) return result;
    }
    result.relativeResidual = error / std::max(1.0, scale);
    result.constraintResidual = (projected - correction).norm();
    result.invertible = std::isfinite(result.relativeResidual) &&
                        std::isfinite(result.constraintResidual);
    return result;
}
}  // namespace gpr::quantum
