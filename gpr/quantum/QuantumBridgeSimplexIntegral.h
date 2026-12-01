// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "QuantumBridgeResidual.h"
namespace quantumbridge::secondcumulantdetail {
using Real = quantumbridge::detail::Real;
using Dual = quantumbridge::detail::Dual;
struct SimplexValue {
    Real value{};
    Real error{};
};
inline Real homogeneous(unsigned degree, Real x, Real y)
{
    Real result = 1;
    Real power = 1;
    for (unsigned k = 1; k <= degree; ++k) {
        power *= y;
        result = x * result + power;
    }
    return result;
}
inline SimplexValue exponentialPair(Real a, Real b, Real duration)
{
    const Real low = std::min(a, b);
    const Real span = std::abs(a - b);
    const Real factor = std::exp(-low * duration);
    const Real scaled = span * duration;
    const Real relative = scaled == 0 ? 1 : -std::expm1(-scaled) / scaled;
    const Real value = factor * duration * relative;
    const Real eps = std::numeric_limits<Real>::epsilon();
    const Real underflow = std::numeric_limits<Real>::denorm_min();
    const Real error =
        64 * eps * (1 + std::abs(low * duration)) * std::abs(value) +
        underflow * duration;
    return {value, error};
}
inline SimplexValue simplexSeries(Real x, Real y)
{
    const Real eps = std::numeric_limits<Real>::epsilon();
    Real sum = 0;
    Real absolute = 0;
    Real factorial = 2;
    for (unsigned n = 0; n <= 128; ++n) {
        const Real term = homogeneous(n, x, y) / factorial;
        sum += n % 2 ? -term : term;
        absolute += term;
        const Real next = homogeneous(n + 1, x, y) / (factorial * (n + 3));
        if (next <= 4 * eps * absolute) {
            const Real operations = 32 + 4 * Real(n + 1) * Real(n + 1);
            return {sum, next + operations * eps * absolute};
        }
        factorial *= n + 3;
    }
    throw std::runtime_error("Simplex integral series did not resolve");
}
inline SimplexValue shiftedSimplex(Real middle, Real high, Real duration)
{
    const Real eps = std::numeric_limits<Real>::epsilon();
    if (high * duration < .5L) {
        const auto series = simplexSeries(high * duration, middle * duration);
        const Real scale = duration * duration;
        return {
            scale * series.value,
            scale * series.error + 64 * eps * scale * std::abs(series.value)};
    }
    const auto first = exponentialPair(0, middle, duration);
    const auto second = exponentialPair(high, middle, duration);
    const Real value = (first.value - second.value) / high;
    const Real error =
        (first.error + second.error +
         64 * eps * (std::abs(first.value) + std::abs(second.value))) /
            high +
        64 * eps * std::abs(value);
    return {value, error};
}
inline SimplexValue simplexValue(const std::array<Real, 3> &rates,
                                 Real duration)
{
    const Real low = rates[0];
    const auto shifted =
        shiftedSimplex(rates[1] - low, rates[2] - low, duration);
    const Real factor = std::exp(-low * duration);
    const Real value = factor * shifted.value;
    const Real eps = std::numeric_limits<Real>::epsilon();
    const Real error =
        factor * shifted.error +
        64 * eps * (1 + std::abs(low * duration)) * std::abs(value) +
        std::numeric_limits<Real>::denorm_min() * duration * duration / 2;
    return {value, error};
}
inline void validateSimplex(Real a, Real b, Real c, Real duration)
{
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) ||
        !std::isfinite(duration) || !std::isgreater(duration, 0.L) ||
        !std::isgreaterequal(a, 0.L) || !std::isgreaterequal(b, 0.L) ||
        !std::isgreaterequal(c, 0.L))
        throw std::invalid_argument(
            "Finite nonnegative simplex rates and positive duration required");
}
inline Dual simplexJet(const std::array<Real, 3> &rates, Real duration,
                       Dual &error)
{
    const auto value = simplexValue(rates, duration);
    const auto pair = exponentialPair(rates[1], rates[2], duration);
    const Real product = rates[0] * value.value;
    const Real derivative = pair.value - product;
    const Real derivativeError = pair.error + rates[0] * value.error +
                                 64 * std::numeric_limits<Real>::epsilon() *
                                     (std::abs(pair.value) + std::abs(product));
    quantumbridge::detail::finite(value.value);
    quantumbridge::detail::finite(derivative);
    quantumbridge::detail::finite(value.error);
    quantumbridge::detail::finite(derivativeError);
    if (std::isless(value.value, -value.error))
        throw std::runtime_error(
            "Simplex integral violates positivity beyond its numerical error");
    error = Dual(value.error, derivativeError);
    return Dual(value.value, derivative);
}
inline Dual simplexIntegral(Real a, Real b, Real c, Real duration, Dual &error)
{
    validateSimplex(a, b, c, duration);
    std::array<Real, 3> rates;
    rates[0] = a;
    rates[1] = b;
    rates[2] = c;
    std::sort(rates.begin(), rates.end());
    return simplexJet(rates, duration, error);
}
}  // namespace quantumbridge::secondcumulantdetail
