// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Core>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gpr::quantum {
namespace meshprojection_detail {
using Vector = Eigen::VectorXd;
using Matrix = Eigen::MatrixXd;
struct Geometry {
    Vector constraint;
    std::vector<Vector> tangent, leftUnit, rightUnit;
    std::vector<double> leftWeight, rightWeight;
};
inline Geometry geometry(const std::vector<Vector>& path,
                         const std::vector<double>& weights)
{
    if (path.size() < 3 || path.front().size() < 1 ||
        (!weights.empty() && weights.size() + 1 != path.size()))
        throw std::invalid_argument(
            "Compatible geodesic mesh geometry required");
    for (double weight: weights)
        if (!(weight > 0.) || !std::isfinite(weight))
            throw std::invalid_argument(
                "Positive finite geodesic mesh weights required");
    const auto n = path.size();
    for (const auto& point: path)
        if (point.size() != path.front().size() || !point.allFinite())
            throw std::invalid_argument(
                "Finite matching mesh coordinates required");
    Geometry result;
    result.constraint.resize(n - 2);
    result.tangent.resize(n);
    result.leftUnit.resize(n);
    result.rightUnit.resize(n);
    result.leftWeight.resize(n);
    result.rightWeight.resize(n);
    for (std::size_t j = 1; j + 1 < n; ++j) {
        const Vector left = path[j] - path[j - 1],
                     right = path[j + 1] - path[j];
        const double a = left.stableNorm(), b = right.stableNorm();
        if (!(a > 0.) || !(b > 0.) || !std::isfinite(a + b))
            throw std::domain_error(
                "Distinct finite geodesic mesh links required");
        double hm = weights.empty() ? 1. : weights[j - 1],
               hp = weights.empty() ? 1. : weights[j];
        const double scale = std::max(hm, hp);
        hm /= scale;
        hp /= scale;
        if (!(hm > 0.) || !(hp > 0.))
            throw std::domain_error(
                "Resolved graded geodesic weights required");
        result.leftUnit[j] = left / a;
        result.rightUnit[j] = right / b;
        const Vector tangent =
            weights.empty()
                ? Vector(left / a + right / b)
                : Vector((hp / hm * left + hm / hp * right) / (hm + hp));
        const double norm = tangent.stableNorm();
        if (!(norm > 0.) || !std::isfinite(norm))
            throw std::domain_error("Resolved geodesic mesh tangent required");
        result.tangent[j] = tangent / norm;
        result.leftWeight[j] = hm;
        result.rightWeight[j] = hp;
        result.constraint[j - 1] = 2 * (hp * a - hm * b) / (hm + hp);
    }
    return result;
}
}  // namespace meshprojection_detail

inline Eigen::VectorXd geodesicMeshConstraints(
    const std::vector<Eigen::VectorXd>& path,
    const std::vector<double>& weights = {})
{
    return meshprojection_detail::geometry(path, weights).constraint;
}

/** Retract a path onto prescribed link-length constraints by moving only
 * interior nodes along their mesh tangents. Endpoint geometries are fixed.
 * A target (1-s)*g(q) preserves the first-order Newton step from an
 * infeasible path; target zero gives the constrained mesh manifold.
 * This operation evaluates no potential and carries no cached values.
 */
inline std::vector<Eigen::VectorXd> retractGeodesicMesh(
    const std::vector<Eigen::VectorXd>& path,
    const std::vector<double>& weights, double tolerance,
    const Eigen::VectorXd& target = {})
{
    using namespace meshprojection_detail;
    if (!(tolerance > 0.) || !std::isfinite(tolerance))
        throw std::invalid_argument(
            "Positive mesh projection tolerance required");
    auto current = path;
    auto data = geometry(current, weights);
    const auto m = data.constraint.size();
    Vector goal = Vector::Zero(m);
    if (target.size()) goal = target;
    if (goal.size() != m || !goal.allFinite())
        throw std::invalid_argument(
            "Finite matching mesh constraint target required");
    for (unsigned iteration = 0; iteration < 32; ++iteration) {
        const Vector residual = data.constraint - goal;
        const double error = residual.cwiseAbs().maxCoeff();
        if (error <= tolerance) return current;
        Matrix jacobian = Matrix::Zero(m, m);
        for (Eigen::Index row = 0; row < m; ++row) {
            const auto j = static_cast<std::size_t>(row + 1);
            const double hm = data.leftWeight[j], hp = data.rightWeight[j],
                         sum = hm + hp;
            jacobian(row, row) =
                2 *
                (hp * data.leftUnit[j] + hm * data.rightUnit[j])
                    .dot(data.tangent[j]) /
                sum;
            if (row)
                jacobian(row, row - 1) =
                    -2 * hp * data.leftUnit[j].dot(data.tangent[j - 1]) / sum;
            if (row + 1 < m)
                jacobian(row, row + 1) =
                    -2 * hm * data.rightUnit[j].dot(data.tangent[j + 1]) / sum;
        }
        Eigen::FullPivLU<Matrix> factor(jacobian);
        if (factor.rank() != m)
            throw std::domain_error(
                "Geodesic tangential mesh Jacobian is singular");
        const Vector step = factor.solve(-residual);
        if (!step.allFinite() ||
            (jacobian * step + residual).stableNorm() >
                1e-10 * std::max(1., residual.stableNorm()))
            throw std::domain_error("Unresolved geodesic mesh correction");
        bool accepted = false;
        double scale = 1.;
        for (unsigned trial = 0; trial < 24; ++trial, scale *= .5) {
            auto candidate = current;
            for (Eigen::Index row = 0; row < m; ++row)
                candidate[row + 1] += scale * step[row] * data.tangent[row + 1];
            try {
                auto next = geometry(candidate, weights);
                if ((next.constraint - goal).cwiseAbs().maxCoeff() < error) {
                    current = std::move(candidate);
                    data = std::move(next);
                    accepted = true;
                    break;
                }
            } catch (const std::domain_error&) {
            }
        }
        if (!accepted)
            throw std::domain_error(
                "Geodesic mesh correction does not decrease the constraint");
    }
    throw std::domain_error("Geodesic mesh projection iteration limit");
}
}  // namespace gpr::quantum
