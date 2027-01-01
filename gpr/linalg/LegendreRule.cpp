// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "LegendreRule.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

#include "gpr/ml/RgminAbi.h"

namespace gpr::quadrature {
namespace {

LegendreRule rule(int count, bool endpoints)
{
    if (count < 1 + int(endpoints)) {
        throw std::invalid_argument("too few quadrature nodes");
    }
    rgmin_abi::requireCompatibleLibrary();
    const auto n = static_cast<std::size_t>(count);
    LegendreRule result{Eigen::VectorXd(count), Eigen::VectorXd(count)};
    auto& [nodes, weights] = result;
    if (rgmin_legendre_rule(n, endpoints, nodes.data(), weights.data(), n) !=
        RGMIN_SUCCESS) {
        const char* error = rgmin_last_error();
        throw std::runtime_error(
            error && *error ? error : "rgmin_legendre_rule failed");
    }
    if (!nodes.allFinite() || !weights.allFinite() ||
        (weights.array() <= 0.0).any() ||
        (nodes.tail(count - 1).array() <= nodes.head(count - 1).array())
            .any() ||
        (endpoints ? nodes[0] != -1.0 || nodes[count - 1] != 1.0
                   : nodes[0] <= -1.0 || nodes[count - 1] >= 1.0)) {
        throw std::runtime_error("invalid Legendre nodes or weights");
    }
    return result;
}

}  // namespace

LegendreRule gaussLegendre(int count)
{
    return rule(count, false);
}

Lobatto lobatto(int order)
{
    if (order < 1 || order >= std::numeric_limits<int>::max()) {
        throw std::invalid_argument(
            "Lobatto order must be positive and in range");
    }
    const int count = order + 1;
    const auto n = static_cast<std::size_t>(count);
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(double) / n) {
        throw std::invalid_argument("Lobatto derivative matrix is too large");
    }
    auto [nodes, weights] = rule(count, true);
    // Barycentric weights are proportional to (-1)^j sqrt(w_j). Their
    // common scale cancels, avoiding products of all the node gaps.
    Eigen::VectorXd bary(count);
    for (int i = 0; i < count; ++i) {
        bary[i] = (i % 2 ? -1.0 : 1.0) * std::sqrt(weights[i]);
    }
    Eigen::MatrixXd derivative = Eigen::MatrixXd::Zero(count, count);
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < count; ++j) {
            if (i == j) continue;
            derivative(i, j) = (bary[j] / bary[i]) / (nodes[i] - nodes[j]);
        }
    }
    // At the interior extrema of P_order the diagonal vanishes exactly.
    const double edge = static_cast<double>(order) * count / 4.0;
    derivative(0, 0) = -edge;
    derivative(order, order) = edge;
    if (!derivative.allFinite()) {
        throw std::runtime_error("Lobatto derivative is undefined");
    }
    return {std::move(nodes), std::move(weights), std::move(derivative)};
}

}  // namespace gpr::quadrature
