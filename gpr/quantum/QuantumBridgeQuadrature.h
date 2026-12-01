// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
namespace quantumbridge::quadrature {
using Real = long double;
using Value = std::vector<Real>;
struct Panel {
    Real left{};
    Real right{};
    Value integral;
    Value error;
};
inline void accumulate(const Value &value, Real wk, Real wg, Value &k, Value &g,
                       Value &absolute)
{
    if (value.size() != k.size())
        throw std::invalid_argument("Quadrature vector dimensions differ");
    for (std::size_t j = 0; j < value.size(); ++j) {
        if (!std::isfinite(value[j]))
            throw std::overflow_error("Nonfinite quadrature integrand");
        k[j] += wk * value[j];
        g[j] += wg * value[j];
        absolute[j] += wk * std::abs(value[j]);
    }
}
inline Panel finish(Real left, Real right, const Value &k, const Value &g,
                    const Value &absolute)
{
    Panel result;
    result.left = left;
    result.right = right;
    result.integral.resize(k.size());
    result.error.resize(k.size());
    const Real half = (right - left) / 2;
    for (std::size_t j = 0; j < k.size(); ++j) {
        result.integral[j] = half * k[j];
        result.error[j] = std::max(
            std::abs(half * (k[j] - g[j])),
            64 * std::numeric_limits<Real>::epsilon() * half * absolute[j]);
    }
    return result;
}
inline constexpr std::array<Real, 8> nodes = {
    .991455371120812639206854697526329L, .949107912342758524526189684047851L,
    .864864423359769072789712788640926L, .741531185599394439863864773280788L,
    .586087235467691130294144838258730L, .405845151377397166906606412076961L,
    .207784955007898467600689403773245L, 0.L};
inline constexpr std::array<Real, 8> kronrod = {
    .022935322010529224963732008058970L, .063092092629978553290700663189204L,
    .104790010322250183839876322541518L, .140653259715525918745189590510238L,
    .169004726639267902826583426598550L, .190350578064785409913256402421014L,
    .204432940075298892414161999234649L, .209482141084727828012999174891714L};
inline constexpr std::array<Real, 4> gauss = {
    .129484966168869693270611432679082L, .279705391489276667901467771423780L,
    .381830050505118944950369775488975L, .417959183673469387755102040816327L};
template <class Function>
Panel panel(Real left, Real right, const Function &function,
            std::size_t &evaluations)
{
    if (!std::isfinite(left) || !std::isfinite(right) ||
        !std::isgreater(right, left))
        throw std::invalid_argument(
            "Finite ordered quadrature endpoints required");
    const Real center = left + (right - left) / 2;
    const Real half = (right - left) / 2;
    const Value value = function(center);
    ++evaluations;
    Value k(value.size(), 0), g(value.size(), 0), absolute(value.size(), 0);
    accumulate(value, kronrod[7], gauss[3], k, g, absolute);
    for (std::size_t i = 0; i < 7; ++i) {
        const Real wg = i % 2 ? gauss[i / 2] : 0;
        accumulate(function(center - half * nodes[i]), kronrod[i], wg, k, g,
                   absolute);
        accumulate(function(center + half * nodes[i]), kronrod[i], wg, k, g,
                   absolute);
        evaluations += 2;
    }
    return finish(left, right, k, g, absolute);
}
}  // namespace quantumbridge::quadrature
