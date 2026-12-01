// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gpr::quantum {
template <class Constraints>
void validateReflectionEvenBand(const std::vector<Eigen::VectorXd>& path,
                                const std::vector<double>& weights,
                                const Constraints& constraints,
                                double tolerance)
{
    const auto n = path.size();
    if (n < 3 || n % 2 == 0 || weights.size() + 1 != n || !(tolerance > 0) ||
        !std::isfinite(tolerance))
        throw std::invalid_argument(
            "An odd reflected band, matching links and positive tolerance "
            "required");
    const auto d = path.front().size();
    if (d == 0)
        throw std::invalid_argument("Nonempty reflection coordinates required");
    const double roundoff = 128 * std::numeric_limits<double>::epsilon();
    for (std::size_t j = 0; j < n; ++j) {
        const auto& q = path[j];
        const auto& reflected = path[n - 1 - j];
        if (q.size() != d || reflected.size() != d || !q.allFinite() ||
            !reflected.allFinite() ||
            (q - reflected).norm() >
                roundoff * std::max({1., q.norm(), reflected.norm()}))
            throw std::invalid_argument(
                "Native reflection search requires an explicitly reflected CON "
                "seed");
    }
    for (std::size_t j = 0; j < weights.size(); ++j)
        if (!(weights[j] > 0) || !std::isfinite(weights[j]) ||
            std::abs(weights[j] - weights[weights.size() - 1 - j]) >
                roundoff * std::max(1., std::abs(weights[j])))
            throw std::invalid_argument(
                "Reflection search requires palindromic positive "
                "imaginary-time links");
    const auto k = constraints.target.size();
    if (!constraints.target.allFinite() ||
        constraints.target.norm() > tolerance ||
        (k > 0 && constraints.normals.size() != n))
        throw std::invalid_argument(
            "Reflection search requires compatible odd phase constraints");
    if (k > 0)
        for (std::size_t j = 0; j < n; ++j) {
            const auto& a = constraints.normals[j];
            const auto& b = constraints.normals[n - 1 - j];
            if (a.rows() != d || a.cols() != k || b.rows() != d ||
                b.cols() != k || !a.allFinite() || !b.allFinite() ||
                (a + b).norm() > roundoff * std::max({1., a.norm(), b.norm()}))
                throw std::invalid_argument(
                    "Reflection search requires odd phase normals");
        }
}

// Retain the outgoing leg exactly. Its reflected copies share one native
// geometry, while the physical fluctuation operator keeps both parity sectors.
inline double reflectOutgoingBand(std::vector<Eigen::VectorXd>& path)
{
    if (path.size() < 3 || path.size() % 2 == 0)
        throw std::invalid_argument(
            "An odd closed band is required for outgoing reflection");
    double correction = 0;
    for (std::size_t j = 0; j < path.size() / 2; ++j) {
        if (path[j].size() == 0 ||
            path[j].size() != path[path.size() - 1 - j].size() ||
            !path[j].allFinite() || !path[path.size() - 1 - j].allFinite())
            throw std::invalid_argument(
                "Matching finite outgoing and return coordinates required");
        correction =
            std::max(correction, (path[path.size() - 1 - j] - path[j]).norm());
        path[path.size() - 1 - j] = path[j];
    }
    return correction;
}

inline double projectReflectionEvenBand(std::vector<Eigen::VectorXd>& path)
{
    if (path.size() < 3 || path.size() % 2 == 0)
        throw std::invalid_argument(
            "An odd closed band is required for reflection projection");
    const auto d = path.front().size();
    for (const auto& point: path)
        if (d == 0 || point.size() != d || !point.allFinite())
            throw std::invalid_argument(
                "Matching finite reflection coordinates required");
    double correction = 0;
    for (std::size_t j = 0; j < path.size() / 2; ++j) {
        const auto k = path.size() - 1 - j;
        const Eigen::VectorXd average = .5 * path[j] + .5 * path[k];
        correction = std::max({correction, (average - path[j]).stableNorm(),
                               (average - path[k]).stableNorm()});
        if (!std::isfinite(correction))
            throw std::overflow_error(
                "Reflection correction exceeds arithmetic range");
        path[j] = average;
        path[k] = average;
    }
    return correction;
}
}  // namespace gpr::quantum
