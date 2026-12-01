// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <sstream>
#include <string>

#include "QuantumBridgeResidual.h"
#include "QuantumBridgeSecondCumulantIntegrand.h"
#include "QuantumBridgeSimplexIntegral.h"
#include "QuantumBridgeTriangleQuadrature.h"

namespace quantumbridge {
struct SecondCumulantResult {
    long double secondCumulant{};
    long double referenceSecondCumulant{};
    long double excessSecondCumulant{};
    long double durationDerivative{};
    long double referenceDurationDerivative{};
    long double excessDurationDerivative{};
    long double secondCumulantErrorEstimate{};
    long double referenceErrorEstimate{};
    long double excessErrorEstimate{};
    long double durationErrorEstimate{};
    bool integrationConverged{};
    bool analytic{true};
    std::string failure;
};

namespace secondcumulantdetail {
using detail::add;
using detail::addTerm;
using detail::Dual;
using detail::finite;
using detail::Key;
using detail::multiply;
using detail::Polynomial;
using detail::Real;
using detail::require;
using detail::scale;
struct Mode {
    Polynomial ms;
    Polynomial mt;
    Polynomial css;
    Polynomial ctt;
    Polynomial cst;
};

inline Polynomial triangleConstant(std::size_t d, Dual value)
{
    Polynomial result;
    result.emplace(Key(3 * d, 0), value);
    return result;
}

inline Polynomial monomial(std::size_t d, std::size_t i, unsigned u, unsigned v,
                           unsigned w, Dual value)
{
    Key key(3 * d, 0);
    key[i] = static_cast<unsigned char>(u);
    key[d + i] = static_cast<unsigned char>(v);
    key[2 * d + i] = static_cast<unsigned char>(w);
    Polynomial result;
    result.emplace(key, value);
    return result;
}

inline Polynomial trianglePower(Polynomial value, unsigned exponent,
                                std::size_t d)
{
    auto result = triangleConstant(d, Dual(1));
    while (exponent--)
        result = multiply(result, value);
    return result;
}

inline Polynomial gaussianMoment(unsigned p, const Polynomial& mean,
                                 const Polynomial& covariance, std::size_t d)
{
    require(p <= 4, "Second cumulant supports Gaussian powers through four");
    std::vector<Polynomial> moments(5);
    moments[0] = triangleConstant(d, Dual(1));
    if (p != 0) moments[1] = mean;
    for (unsigned n = 2; n <= p; ++n)
        moments[n] =
            add(multiply(mean, moments[n - 1]),
                scale(multiply(covariance, moments[n - 2]), Dual(n - 1)));
    return moments[p];
}

struct BridgeCoefficients {
    Dual a;
    Dual b;
    Dual c;
    Dual decay;
};

inline BridgeCoefficients bridgeCoefficients(Real w, Real hbar, Real duration,
                                             Real left, Real right)
{
    const Real r = std::exp(-w * duration);
    const Real denominator = -std::expm1(-2 * w * duration);
    const Dual inverse(1 / denominator,
                       -2 * w * r * r / (denominator * denominator));
    BridgeCoefficients result;
    result.decay = Dual(r, -w * r);
    result.a = (Dual(left) - Dual(right) * result.decay) * inverse;
    result.b = (Dual(right) - Dual(left) * result.decay) * inverse;
    result.c = Dual(hbar / (2 * w)) * inverse;
    return result;
}

inline void bridgeMeans(std::size_t d, std::size_t i,
                        const BridgeCoefficients& c, Mode& result)
{
    result.ms = add(monomial(d, i, 1, 0, 0, c.a), monomial(d, i, 0, 1, 1, c.b));
    result.mt = add(monomial(d, i, 1, 1, 0, c.a), monomial(d, i, 0, 0, 1, c.b));
}

inline void bridgeMarginalCovariances(std::size_t d, std::size_t i,
                                      const BridgeCoefficients& c, Mode& result)
{
    const auto bulk = triangleConstant(d, (Dual(1) + c.decay * c.decay) * c.c);
    result.css = add(add(bulk, monomial(d, i, 2, 0, 0, Dual(0) - c.c)),
                     monomial(d, i, 0, 2, 2, Dual(0) - c.c));
    result.ctt = add(add(bulk, monomial(d, i, 2, 2, 0, Dual(0) - c.c)),
                     monomial(d, i, 0, 0, 2, Dual(0) - c.c));
}

inline Polynomial bridgeCrossCovariance(std::size_t d, std::size_t i, Dual c)
{
    auto result = monomial(d, i, 0, 1, 0, c);
    result = add(result, monomial(d, i, 2, 1, 0, Dual(0) - c));
    result = add(result, monomial(d, i, 0, 1, 2, Dual(0) - c));
    return add(result, monomial(d, i, 2, 1, 2, c));
}

inline Mode bridgeMode(const Eigen::VectorXd& frequencies, Real hbar,
                       Real duration, const Eigen::VectorXd& left,
                       const Eigen::VectorXd& right, std::size_t i)
{
    const auto d = static_cast<std::size_t>(frequencies.size());
    const auto c =
        bridgeCoefficients(frequencies[i], hbar, duration, left[i], right[i]);
    Mode result;
    bridgeMeans(d, i, c, result);
    bridgeMarginalCovariances(d, i, c, result);
    result.cst = bridgeCrossCovariance(d, i, c.c);
    return result;
}

struct Factor {
    Polynomial marginal;
    Polynomial connected;
};

inline unsigned contractionCoefficient(unsigned p, unsigned q, unsigned k)
{
    unsigned result = 1;
    for (unsigned j = 0; j < k; ++j)
        result = result * (p - j) * (q - j) / (j + 1);
    return result;
}

inline Factor modeFactor(const Mode& mode, unsigned p, unsigned q,
                         std::size_t d, bool reference)
{
    const Polynomial ms = reference ? Polynomial() : mode.ms;
    const Polynomial mt = reference ? Polynomial() : mode.mt;
    Factor result;
    result.marginal = multiply(gaussianMoment(p, ms, mode.css, d),
                               gaussianMoment(q, mt, mode.ctt, d));
    for (unsigned k = 1; k <= std::min(p, q); ++k) {
        const auto moments = multiply(gaussianMoment(p - k, ms, mode.css, d),
                                      gaussianMoment(q - k, mt, mode.ctt, d));
        const auto cross = trianglePower(mode.cst, k, d);
        const auto contribution = multiply(cross, moments);
        result.connected =
            add(result.connected,
                scale(contribution, Dual(contractionCoefficient(p, q, k))));
    }
    return result;
}

inline bool sharesMode(const PolynomialTerm& a, const PolynomialTerm& b)
{
    for (std::size_t i = 0; i < a.powers.size(); ++i)
        if (a.powers[i] != 0 && b.powers[i] != 0) return true;
    return false;
}

inline Polynomial connectedContribution(const std::vector<Factor>& factors,
                                        std::size_t selected)
{
    auto result = factors[selected].connected;
    for (std::size_t j = 0; j < factors.size(); ++j) {
        if (j == selected) continue;
        const auto factor = j < selected
                                ? add(factors[j].marginal, factors[j].connected)
                                : factors[j].marginal;
        result = multiply(result, factor);
    }
    return result;
}

inline Polynomial pairCovariance(const PolynomialTerm& a,
                                 const PolynomialTerm& b,
                                 const std::vector<Mode>& modes, bool reference)
{
    std::vector<Factor> factors;
    for (std::size_t i = 0; i < modes.size(); ++i)
        if (a.powers[i] != 0 || b.powers[i] != 0)
            factors.push_back(modeFactor(modes[i], a.powers[i], b.powers[i],
                                         modes.size(), reference));
    Polynomial result;
    for (std::size_t selected = 0; selected < factors.size(); ++selected)
        if (!factors[selected].connected.empty())
            result = add(result, connectedContribution(factors, selected));
    return result;
}

inline std::vector<Mode> bridgeModes(const Eigen::VectorXd& frequencies,
                                     Real hbar, Real duration,
                                     const Eigen::VectorXd& left,
                                     const Eigen::VectorXd& right)
{
    std::vector<Mode> result;
    for (std::size_t i = 0; i < static_cast<std::size_t>(frequencies.size());
         ++i)
        result.push_back(
            bridgeMode(frequencies, hbar, duration, left, right, i));
    return result;
}

struct CovariancePolynomials {
    Polynomial full;
    Polynomial reference;
    Polynomial excess;
};

inline Polynomial gaussianExcessMoment(unsigned p, const Polynomial& mean,
                                       const Polynomial& covariance,
                                       std::size_t d)
{
    require(p <= 4, "Second cumulant supports Gaussian powers through four");
    if (p == 0) return Polynomial();
    if (p == 1) return mean;
    auto result = trianglePower(mean, p, d);
    if (p == 3)
        result = add(result, scale(multiply(mean, covariance), Dual(3)));
    if (p == 4)
        result = add(
            result,
            scale(multiply(trianglePower(mean, 2, d), covariance), Dual(6)));
    return result;
}

inline Polynomial momentProductExcess(unsigned p, unsigned q, const Mode& mode,
                                      std::size_t d)
{
    const auto rs = gaussianMoment(p, Polynomial(), mode.css, d);
    const auto rt = gaussianMoment(q, Polynomial(), mode.ctt, d);
    const auto es = gaussianExcessMoment(p, mode.ms, mode.css, d);
    const auto et = gaussianExcessMoment(q, mode.mt, mode.ctt, d);
    auto result = add(multiply(es, rt), multiply(rs, et));
    return add(result, multiply(es, et));
}

inline Factor modeFactorExcess(const Mode& mode, unsigned p, unsigned q,
                               std::size_t d)
{
    Factor result;
    result.marginal = momentProductExcess(p, q, mode, d);
    for (unsigned k = 1; k <= std::min(p, q); ++k) {
        const auto excess = momentProductExcess(p - k, q - k, mode, d);
        const auto cross = trianglePower(mode.cst, k, d);
        const auto contribution = multiply(cross, excess);
        result.connected =
            add(result.connected,
                scale(contribution, Dual(contractionCoefficient(p, q, k))));
    }
    return result;
}

struct DifferenceProduct {
    Polynomial reference;
    Polynomial excess;
};

inline DifferenceProduct multiplyDifference(const Polynomial& ar,
                                            const Polynomial& ae,
                                            const Polynomial& br,
                                            const Polynomial& be)
{
    DifferenceProduct result;
    result.reference = multiply(ar, br);
    result.excess = add(multiply(ae, br), multiply(ar, be));
    result.excess = add(result.excess, multiply(ae, be));
    return result;
}

inline Polynomial connectedDifferenceContribution(
    const std::vector<Factor>& references, const std::vector<Factor>& excesses,
    std::size_t selected)
{
    DifferenceProduct result;
    result.reference = references[selected].connected;
    result.excess = excesses[selected].connected;
    for (std::size_t j = 0; j < references.size(); ++j) {
        if (j == selected) continue;
        const auto reference =
            j < selected ? add(references[j].marginal, references[j].connected)
                         : references[j].marginal;
        const auto excess =
            j < selected ? add(excesses[j].marginal, excesses[j].connected)
                         : excesses[j].marginal;
        result = multiplyDifference(result.reference, result.excess, reference,
                                    excess);
    }
    return result.excess;
}

inline Polynomial pairCovarianceExcess(const PolynomialTerm& a,
                                       const PolynomialTerm& b,
                                       const std::vector<Mode>& modes)
{
    std::vector<Factor> references;
    std::vector<Factor> excesses;
    for (std::size_t i = 0; i < modes.size(); ++i)
        if (a.powers[i] != 0 || b.powers[i] != 0) {
            references.push_back(modeFactor(modes[i], a.powers[i], b.powers[i],
                                            modes.size(), true));
            excesses.push_back(modeFactorExcess(modes[i], a.powers[i],
                                                b.powers[i], modes.size()));
        }
    Polynomial result;
    for (std::size_t selected = 0; selected < references.size(); ++selected)
        if (!references[selected].connected.empty() ||
            !excesses[selected].connected.empty())
            result = add(result, connectedDifferenceContribution(
                                     references, excesses, selected));
    return result;
}

inline CovariancePolynomials covariancePolynomials(
    const std::vector<PolynomialTerm>& terms, const std::vector<Mode>& modes)
{
    CovariancePolynomials result;
    for (const auto& a: terms)
        for (const auto& b: terms) {
            if (a.coefficient == 0 || b.coefficient == 0 || !sharesMode(a, b))
                continue;
            const Dual coefficient(2 * a.coefficient * b.coefficient);
            const auto full =
                scale(pairCovariance(a, b, modes, false), coefficient);
            const auto reference =
                scale(pairCovariance(a, b, modes, true), coefficient);
            result.full = add(result.full, full);
            result.reference = add(result.reference, reference);
            const auto excess =
                scale(pairCovarianceExcess(a, b, modes), coefficient);
            result.excess = add(result.excess, excess);
        }
    return result;
}

struct Rates {
    Real a{};
    Real b{};
    Real c{};
};

inline Rates rates(const Key& key, const Eigen::VectorXd& frequencies)
{
    const auto d = static_cast<std::size_t>(frequencies.size());
    Rates result;
    for (std::size_t i = 0; i < d; ++i) {
        result.a += key[i] * Real(frequencies[i]);
        result.b += key[d + i] * Real(frequencies[i]);
        result.c += key[2 * d + i] * Real(frequencies[i]);
    }
    return result;
}

inline void accumulateIntegral(Dual coefficient, Dual kernel, Dual kernelError,
                               Dual& value, Dual& error)
{
    const auto term = coefficient * kernel;
    value = value + term;
    const Real epsilon = 512 * std::numeric_limits<Real>::epsilon();
    error.value += std::abs(coefficient.value) * kernelError.value +
                   epsilon * std::abs(term.value);
    error.derivative +=
        std::abs(coefficient.derivative) * kernelError.value +
        std::abs(coefficient.value) * kernelError.derivative +
        epsilon * (std::abs(coefficient.derivative * kernel.value) +
                   std::abs(coefficient.value * kernel.derivative));
}

inline Dual integrateTriangle(const Polynomial& polynomial,
                              const Eigen::VectorXd& frequencies, Real duration,
                              Dual& error)
{
    Dual result;
    error = Dual();
    for (const auto& item: polynomial) {
        const auto& coefficient = item.second;
        if (coefficient.value == 0 && coefficient.derivative == 0) continue;
        finite(coefficient.value);
        finite(coefficient.derivative);
        const auto r = rates(item.first, frequencies);
        Dual kernelError;
        const auto kernel =
            simplexIntegral(r.a, r.b, r.c, duration, kernelError);
        accumulateIntegral(coefficient, kernel, kernelError, result, error);
    }
    finite(result.value);
    finite(result.derivative);
    finite(error.value);
    finite(error.derivative);
    return result;
}

struct IntegratedCovariances {
    Dual full;
    Dual reference;
    Dual excess;
    Dual fullError;
    Dual referenceError;
    Dual excessError;
};

inline IntegratedCovariances integratedCovariances(
    const CovariancePolynomials& polynomials,
    const Eigen::VectorXd& frequencies, Real duration)
{
    IntegratedCovariances result;
    result.full = integrateTriangle(polynomials.full, frequencies, duration,
                                    result.fullError);
    result.reference = integrateTriangle(polynomials.reference, frequencies,
                                         duration, result.referenceError);
    result.excess = integrateTriangle(polynomials.excess, frequencies, duration,
                                      result.excessError);
    return result;
}

inline bool resolved(Dual value, Dual error,
                     const BridgeResidualOptions& options)
{
    return std::isfinite(value.value) && std::isfinite(value.derivative) &&
           std::isfinite(error.value) && std::isfinite(error.derivative) &&
           std::isgreaterequal(error.value, 0.L) &&
           std::isgreaterequal(error.derivative, 0.L) &&
           error.value <=
               options.absoluteTolerance +
                   options.relativeTolerance * std::abs(value.value) &&
           error.derivative <=
               options.absoluteTolerance +
                   options.relativeTolerance * std::abs(value.derivative);
}

inline SecondCumulantResult packSecondCumulant(
    const IntegratedCovariances& data, const BridgeResidualOptions& options,
    bool analytic, bool converged)
{
    SecondCumulantResult result;
    result.secondCumulant = data.full.value;
    result.referenceSecondCumulant = data.reference.value;
    result.excessSecondCumulant = data.excess.value;
    result.durationDerivative = data.full.derivative;
    result.referenceDurationDerivative = data.reference.derivative;
    result.excessDurationDerivative = data.excess.derivative;
    result.secondCumulantErrorEstimate = data.fullError.value;
    result.referenceErrorEstimate = data.referenceError.value;
    result.excessErrorEstimate = data.excessError.value;
    result.durationErrorEstimate =
        std::max(data.fullError.derivative, data.referenceError.derivative);
    result.durationErrorEstimate =
        std::max(result.durationErrorEstimate, data.excessError.derivative);
    result.analytic = analytic;
    result.integrationConverged =
        converged && resolved(data.full, data.fullError, options) &&
        resolved(data.reference, data.referenceError, options) &&
        resolved(data.excess, data.excessError, options) &&
        std::isgreaterequal(data.full.value, 0.L) &&
        std::isgreaterequal(data.reference.value, 0.L);
    if (!result.integrationConverged) {
        std::ostringstream message;
        message.precision(18);
        message << "Second cumulant exceeds requested numerical resolution"
                << "; value=" << data.full.value
                << "; error=" << data.fullError.value
                << "; duration_derivative=" << data.full.derivative
                << "; duration_error=" << data.fullError.derivative
                << "; excess=" << data.excess.value
                << "; excess_error=" << data.excessError.value
                << "; excess_derivative=" << data.excess.derivative
                << "; excess_duration_error=" << data.excessError.derivative;
        result.failure = message.str();
    }
    return result;
}

inline IntegratedCovariances fromFlat(const detail::Flat& values,
                                      const detail::Flat& errors)
{
    require(values.size() == 6 && errors.size() == 6,
            "Second-cumulant quadrature requires six value/error channels");
    IntegratedCovariances result;
    result.full = Dual(values[0], values[3]);
    result.reference = Dual(values[1], values[4]);
    result.excess = Dual(values[2], values[5]);
    result.fullError = Dual(errors[0], errors[3]);
    result.referenceError = Dual(errors[1], errors[4]);
    result.excessError = Dual(errors[2], errors[5]);
    return result;
}

inline SecondCumulantResult secondCumulantFailure(const std::string& message,
                                                  bool analytic)
{
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    const Real infinity = std::numeric_limits<Real>::infinity();
    IntegratedCovariances data;
    data.full = Dual(nan, nan);
    data.reference = data.full;
    data.excess = data.full;
    data.fullError = Dual(infinity, infinity);
    data.referenceError = data.fullError;
    data.excessError = data.fullError;
    auto result =
        packSecondCumulant(data, BridgeResidualOptions(), analytic, false);
    result.failure = message;
    return result;
}

inline SecondCumulantResult analyticSecondCumulant(
    const Eigen::VectorXd& frequencies, Real hbar, Real duration,
    const Eigen::VectorXd& left, const Eigen::VectorXd& right,
    const std::vector<PolynomialTerm>& terms,
    const BridgeResidualOptions& options)
{
    try {
        const auto modes =
            bridgeModes(frequencies, hbar, duration, left, right);
        const auto polynomials = covariancePolynomials(terms, modes);
        const auto data =
            integratedCovariances(polynomials, frequencies, duration);
        return packSecondCumulant(data, options, true, true);
    } catch (const std::overflow_error& error) {
        return secondCumulantFailure(error.what(), true);
    }
}

template <class Function>
inline SecondCumulantResult integratedNumericalCumulant(
    const Function& function, const BridgeResidualOptions& options,
    Real maximumRateTime)
{
    detail::Flat errors;
    std::size_t evaluations = 0;
    std::size_t intervals = 0;
    bool converged = false;
    const auto values =
        triangleQuadrature(function, options, errors, evaluations, intervals,
                           converged, maximumRateTime);
    return packSecondCumulant(fromFlat(values, errors), options, false,
                              converged);
}

inline SecondCumulantResult numericalCumulantCalculation(
    const Eigen::VectorXd& frequencies, Real hbar, Real duration,
    const Eigen::VectorXd& left, const Eigen::VectorXd& right,
    const std::vector<PolynomialTerm>& terms,
    const BridgeResidualOptions& options)
{
    const auto function = [&](Real u, Real v) {
        return secondCumulantIntegrand(frequencies, hbar, duration, left, right,
                                       terms, u, v);
    };
    const Real maximumRateTime = 8 * duration * Real(frequencies.maxCoeff());
    return integratedNumericalCumulant(function, options, maximumRateTime);
}

inline SecondCumulantResult numericalSecondCumulant(
    const Eigen::VectorXd& frequencies, Real hbar, Real duration,
    const Eigen::VectorXd& left, const Eigen::VectorXd& right,
    const std::vector<PolynomialTerm>& terms,
    const BridgeResidualOptions& options)
{
    try {
        return numericalCumulantCalculation(frequencies, hbar, duration, left,
                                            right, terms, options);
    } catch (const std::overflow_error& error) {
        return secondCumulantFailure(error.what(), false);
    }
}

}  // namespace secondcumulantdetail
// Twice the time-ordered integral of connected residual covariance.
// Numerical errors exclude third and higher residual cumulants.
inline SecondCumulantResult integrateQuantumBridgeSecondCumulant(
    const Eigen::VectorXd& frequencies, double hbar, double duration,
    const Eigen::VectorXd& left, const Eigen::VectorXd& right,
    const std::vector<PolynomialTerm>& terms,
    const BridgeResidualOptions& options = BridgeResidualOptions())
{
    detail::validate(frequencies, hbar, terms);
    detail::validateOptions(options);
    detail::validateBridgeEndpoints(frequencies, duration, left, right);
    if (detail::usesAnalyticBridge(frequencies, duration, options)) {
        const auto result = secondcumulantdetail::analyticSecondCumulant(
            frequencies, hbar, duration, left, right, terms, options);
        if (result.integrationConverged) return result;
    }
    return secondcumulantdetail::numericalSecondCumulant(
        frequencies, hbar, duration, left, right, terms, options);
}

}  // namespace quantumbridge
