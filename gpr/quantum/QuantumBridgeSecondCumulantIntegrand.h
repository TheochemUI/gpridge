// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once

#include "QuantumBridgeResidual.h"

namespace quantumbridge {
namespace secondcumulantdetail {
using detail::Dual;
using detail::Real;

struct NumericComparison {
    Dual full;
    Dual reference;
    Dual excess;
};
struct NumericMode {
    std::array<NumericComparison, 5> sMoments;
    std::array<NumericComparison, 5> tMoments;
    Dual cross;
};
struct NumericPairFactors {
    NumericComparison disconnected;
    NumericComparison connected;
};

inline NumericComparison numericConstant(Real value)
{
    NumericComparison result;
    result.full = Dual(value);
    result.reference = Dual(value);
    return result;
}
inline NumericComparison numericAdd(const NumericComparison& a,
                                    const NumericComparison& b)
{
    NumericComparison result;
    result.full = a.full + b.full;
    result.reference = a.reference + b.reference;
    result.excess = a.excess + b.excess;
    return result;
}
inline NumericComparison numericMultiply(const NumericComparison& a,
                                         const NumericComparison& b)
{
    NumericComparison result;
    result.full = a.full * b.full;
    result.reference = a.reference * b.reference;
    result.excess = a.excess * b.full + a.reference * b.excess;
    return result;
}
inline NumericComparison numericScale(const NumericComparison& a, Dual scale)
{
    NumericComparison result;
    result.full = a.full * scale;
    result.reference = a.reference * scale;
    result.excess = a.excess * scale;
    return result;
}
inline NumericComparison numericMoment(unsigned power,
                                       const detail::ModalValue& mode)
{
    NumericComparison result;
    result.full = detail::moment(power, mode.mean, mode.covariance);
    result.reference = detail::moment(power, Dual(0), mode.covariance);
    result.excess = detail::excessMoment(power, mode.mean, mode.covariance);
    return result;
}
inline Dual numericCrossCovariance(Real frequency, Real hbar, Real duration,
                                   Real s, Real gap, Real remaining)
{
    const Real z = frequency * duration;
    detail::finite(z);
    const Real denominator = -std::expm1(-2 * z);
    detail::require(denominator > 0,
                    "Resolved positive bridge duration required");
    const Real ql = -std::expm1(-2 * (z * s));
    const Real qr = -std::expm1(-2 * (z * remaining));
    const Real leftRatio = ql / denominator;
    const Real rightRatio = qr / denominator;
    const Real dql = 2 * frequency * s * std::exp(-2 * (z * s));
    const Real dqr = 2 * frequency * remaining * std::exp(-2 * (z * remaining));
    const Real dd = 2 * frequency * std::exp(-2 * z);
    const Real scale = hbar / (2 * frequency) * std::exp(-z * gap);
    const Real value = scale * leftRatio * qr;
    const Real derivative = scale * (dql * rightRatio + leftRatio * dqr -
                                     leftRatio * rightRatio * dd -
                                     frequency * gap * leftRatio * qr);
    detail::finite(value);
    detail::finite(derivative);
    return Dual(value, derivative);
}
inline std::vector<NumericMode> numericModes(const Eigen::VectorXd& frequencies,
                                             Real hbar, Real duration,
                                             const Eigen::VectorXd& left,
                                             const Eigen::VectorXd& right,
                                             Real s, Real gap, Real remaining)
{
    const auto atS =
        detail::modalValues(frequencies, hbar, duration, left, right, s);
    const auto atT = detail::modalValues(frequencies, hbar, duration, right,
                                         left, remaining);
    std::vector<NumericMode> result(atS.size());
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i].cross = numericCrossCovariance(frequencies[i], hbar, duration,
                                                 s, gap, remaining);
        for (unsigned power = 0; power <= 4; ++power) {
            result[i].sMoments[power] = numericMoment(power, atS[i]);
            result[i].tMoments[power] = numericMoment(power, atT[i]);
        }
    }
    return result;
}
inline unsigned numericBinomial(unsigned n, unsigned k)
{
    unsigned result = 1;
    for (unsigned j = 1; j <= k; ++j)
        result = result * (n - j + 1) / j;
    return result;
}
inline Real numericContractionCoefficient(unsigned p, unsigned q, unsigned k)
{
    unsigned result = numericBinomial(p, k) * numericBinomial(q, k);
    for (unsigned j = 2; j <= k; ++j)
        result *= j;
    return Real(result);
}
inline NumericPairFactors numericModeFactors(const NumericMode& mode,
                                             unsigned p, unsigned q)
{
    detail::require(p <= 4 && q <= 4, "Gaussian powers through four required");
    NumericPairFactors result;
    result.disconnected = numericMultiply(mode.sMoments[p], mode.tMoments[q]);
    Dual crossPower(1);
    for (unsigned k = 1; k <= std::min(p, q); ++k) {
        crossPower = crossPower * mode.cross;
        const auto moments =
            numericMultiply(mode.sMoments[p - k], mode.tMoments[q - k]);
        const auto contribution = numericScale(
            moments, Dual(numericContractionCoefficient(p, q, k)) * crossPower);
        result.connected = numericAdd(result.connected, contribution);
    }
    return result;
}
inline NumericComparison numericPairCovariance(
    const std::vector<NumericMode>& modes, const PolynomialTerm& p,
    const PolynomialTerm& q)
{
    const Real coefficient = p.coefficient * q.coefficient;
    detail::finite(coefficient);
    NumericComparison disconnected = numericConstant(coefficient);
    NumericComparison connected;
    for (std::size_t i = 0; i < modes.size(); ++i) {
        const auto factor =
            numericModeFactors(modes[i], p.powers[i], q.powers[i]);
        const auto joint = numericAdd(factor.disconnected, factor.connected);
        connected = numericAdd(numericMultiply(connected, joint),
                               numericMultiply(disconnected, factor.connected));
        disconnected = numericMultiply(disconnected, factor.disconnected);
    }
    return connected;
}
inline void numericAccumulate(detail::Flat& sum, detail::Flat& correction,
                              const NumericComparison& value)
{
    std::array<Real, 6> components;
    components[0] = value.full.value;
    components[1] = value.reference.value;
    components[2] = value.excess.value;
    components[3] = value.full.derivative;
    components[4] = value.reference.derivative;
    components[5] = value.excess.derivative;
    for (std::size_t i = 0; i < components.size(); ++i) {
        detail::finite(components[i]);
        const Real adjusted = components[i] - correction[i];
        const Real next = sum[i] + adjusted;
        correction[i] = (next - sum[i]) - adjusted;
        sum[i] = next;
    }
}
inline detail::Flat numericTriangleScale(const detail::Flat& sum, Real duration,
                                         Real u)
{
    const Dual jacobian(2 * duration * duration * (1 - u),
                        4 * duration * (1 - u));
    detail::Flat result(6, 0);
    for (std::size_t i = 0; i < 3; ++i) {
        const Dual value = Dual(sum[i], sum[i + 3]) * jacobian;
        result[i] = value.value;
        result[i + 3] = value.derivative;
    }
    for (Real value: result)
        detail::finite(value);
    return result;
}
inline void numericValidate(const Eigen::VectorXd& frequencies, Real hbar,
                            Real duration, const Eigen::VectorXd& left,
                            const Eigen::VectorXd& right,
                            const std::vector<PolynomialTerm>& terms, Real u,
                            Real v)
{
    detail::validate(frequencies, hbar, terms);
    detail::require(duration > 0 && std::isfinite(duration),
                    "Finite positive bridge duration required");
    detail::require(left.size() == frequencies.size() &&
                        right.size() == frequencies.size() &&
                        left.allFinite() && right.allFinite(),
                    "Finite matching bridge endpoints required");
    detail::require(std::isfinite(u) && std::isfinite(v) && u >= 0 && u <= 1 &&
                        v >= 0 && v <= 1,
                    "Unit-triangle quadrature coordinates required");
}
// The duration derivative holds endpoints and normalized quadrature coordinates
// fixed. Connected contractions and endpoint excesses avoid disconnected sums.
inline detail::Flat secondCumulantIntegrand(
    const Eigen::VectorXd& frequencies, long double hbar, long double duration,
    const Eigen::VectorXd& left, const Eigen::VectorXd& right,
    const std::vector<PolynomialTerm>& terms, long double u, long double v)
{
    numericValidate(frequencies, hbar, duration, left, right, terms, u, v);
    // The boundary has a deterministic endpoint or a zero triangle Jacobian.
    if (u == 0 || u == 1 || v == 1 || terms.empty()) return detail::Flat(6, 0);
    const Real s = u;
    const Real gap = (1 - u) * v;
    const Real remaining = (1 - u) * (1 - v);
    const auto modes = numericModes(frequencies, hbar, duration, left, right, s,
                                    gap, remaining);
    detail::Flat sum(6, 0);
    detail::Flat correction(6, 0);
    for (const auto& p: terms) {
        if (p.coefficient == 0) continue;
        for (const auto& q: terms) {
            if (q.coefficient == 0) continue;
            numericAccumulate(sum, correction,
                              numericPairCovariance(modes, p, q));
        }
    }
    return numericTriangleScale(sum, duration, u);
}
}  // namespace secondcumulantdetail
}  // namespace quantumbridge
