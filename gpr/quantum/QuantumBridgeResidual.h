// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "QuantumBridgeQuadrature.h"

namespace quantumbridge {

// Frequencies use inverse imaginary time; hbar uses action units. Coordinates
// are normal mass coordinates. The reference is a positive harmonic well.
struct PolynomialTerm {
    long double coefficient{};
    std::vector<unsigned> powers;
};
struct BridgeResidualOptions {
    long double absoluteTolerance{1e-11L};
    long double relativeTolerance{1e-11L};
    long double minimumAnalyticFrequencyTime{1.L};
    std::size_t maximumIntervals{4096};
    bool forceQuadrature{};
};
struct BridgeResidualResult {
    long double firstCumulant{}, referenceFirstCumulant{},
        excessFirstCumulant{};
    long double durationDerivative{}, referenceDurationDerivative{},
        excessDurationDerivative{};
    Eigen::VectorXd endpointGradient;
    Eigen::MatrixXd endpointHessian;
    long double firstCumulantErrorEstimate{}, referenceErrorEstimate{},
        excessErrorEstimate{}, durationErrorEstimate{},
        endpointGradientErrorEstimate{}, endpointHessianErrorEstimate{};
    bool analytic{}, integrationConverged{};
    std::size_t integrationEvaluations{}, integrationIntervals{};
};
struct GroundStateMomentCorrection {
    Eigen::MatrixXd referenceCovariance;
    Eigen::VectorXd meanCorrection;
    Eigen::MatrixXd covarianceCorrection;
};

namespace detail {
using Real = long double;
using Flat = std::vector<Real>;
using Panel = quantumbridge::quadrature::Panel;
inline void require(bool value, const char *message)
{
    if (!value) throw std::invalid_argument(message);
}
inline void finite(Real value)
{
    if (!std::isfinite(value))
        throw std::overflow_error("Unrepresentable quantum bridge quantity");
}
inline double output(Real value)
{
    finite(value);
    const double result = static_cast<double>(value);
    if (!std::isfinite(result))
        throw std::overflow_error(
            "Quantum bridge derivative exceeds output range");
    return result;
}
inline void validateTerm(const PolynomialTerm &term, Eigen::Index dimensions)
{
    require(term.powers.size() == static_cast<std::size_t>(dimensions) &&
                std::isfinite(term.coefficient),
            "Finite polynomial coefficients and matching powers required");
    unsigned degree = 0;
    for (unsigned power: term.powers) {
        require(power <= 4 && degree <= 4 - power,
                "Polynomial residual total degree must not exceed four");
        degree += power;
    }
}
inline void validate(const Eigen::VectorXd &frequencies, Real hbar,
                     const std::vector<PolynomialTerm> &terms)
{
    require(frequencies.size() != 0 && frequencies.allFinite() &&
                std::isgreater(frequencies.minCoeff(), 0.) &&
                std::isgreater(hbar, 0.L) && std::isfinite(hbar),
            "Finite positive modal frequencies and hbar required");
    require(frequencies.size() <= std::numeric_limits<Eigen::Index>::max() / 2,
            "Quantum bridge endpoint dimension overflows");
    for (const auto &term: terms)
        validateTerm(term, frequencies.size());
}
struct Dual {
    Real value{}, derivative{};
    Dual() = default;
    Dual(Real v, Real d = 0) : value(v), derivative(d) { }
};
inline Dual operator+(Dual a, Dual b)
{
    return {a.value + b.value, a.derivative + b.derivative};
}
inline Dual operator-(Dual a, Dual b)
{
    return {a.value - b.value, a.derivative - b.derivative};
}
inline Dual operator*(Dual a, Dual b)
{
    return {a.value * b.value, a.derivative * b.value + a.value * b.derivative};
}
inline Dual power(Dual x, unsigned n)
{
    Dual result(1);
    while (n--)
        result = result * x;
    return result;
}

inline Dual moment(unsigned p, Dual m, Dual c)
{
    switch (p) {
        case 0:
            return Dual(1);
        case 1:
            return m;
        case 2:
            return m * m + c;
        case 3:
            return power(m, 3) + Dual(3) * m * c;
        case 4:
            return power(m, 4) + Dual(6) * m * m * c + Dual(3) * c * c;
    }
    throw std::invalid_argument("Unsupported Gaussian moment");
}
inline Dual excessMoment(unsigned p, Dual m, Dual c)
{
    switch (p) {
        case 0:
            return Dual(0);
        case 1:
            return m;
        case 2:
            return m * m;
        case 3:
            return power(m, 3) + Dual(3) * m * c;
        case 4:
            return power(m, 4) + Dual(6) * m * m * c;
    }
    throw std::invalid_argument("Unsupported Gaussian excess moment");
}

using Key = std::vector<unsigned char>;
using Polynomial = std::map<Key, Dual>;
inline void addTerm(Polynomial &out, const Key &key, Dual value)
{
    auto &entry = out[key];
    entry = entry + value;
}
inline Polynomial constant(std::size_t d, Dual value)
{
    return {{Key(2 * d, 0), value}};
}
inline Polynomial scale(Polynomial p, Dual value)
{
    for (auto &[key, coefficient]: p)
        coefficient = coefficient * value;
    return p;
}
inline Polynomial add(Polynomial a, const Polynomial &b)
{
    for (const auto &[key, value]: b)
        addTerm(a, key, value);
    return a;
}

inline Polynomial multiply(const Polynomial &a, const Polynomial &b)
{
    Polynomial result;
    for (const auto &[ka, va]: a)
        for (const auto &[kb, vb]: b) {
            Key key(ka.size());
            for (std::size_t i = 0; i < key.size(); ++i)
                key[i] = static_cast<unsigned char>(ka[i] + kb[i]);
            addTerm(result, key, va * vb);
        }
    return result;
}
inline Polynomial power(Polynomial x, unsigned p, std::size_t d)
{
    auto result = constant(d, Dual(1));
    while (p--)
        result = multiply(result, x);
    return result;
}
struct ModalPolynomial {
    Polynomial mean;
    Polynomial covariance;
    Polynomial left;
    Polynomial right;
};

inline Polynomial moment(unsigned p, const ModalPolynomial &mode, std::size_t d,
                         bool reference = false, bool excess = false)
{
    const auto m = reference ? constant(d, Dual(0)) : mode.mean;
    if (excess && p == 0) return constant(d, Dual(0));
    if (p == 0) return constant(d, Dual(1));
    if (p == 1) return m;
    auto result = power(m, p, d);
    if (p == 2 && !excess) result = add(result, mode.covariance);
    if (p == 3)
        result = add(result, scale(multiply(m, mode.covariance), Dual(3)));
    if (p == 4) {
        result = add(result,
                     scale(multiply(power(m, 2, d), mode.covariance), Dual(6)));
        if (!excess)
            result =
                add(result,
                    scale(multiply(mode.covariance, mode.covariance), Dual(3)));
    }
    return result;
}

inline std::vector<ModalPolynomial> modalPolynomials(
    const Eigen::VectorXd &frequency, Real hbar, Real duration,
    const Eigen::VectorXd &left, const Eigen::VectorXd &right)
{
    const auto d = static_cast<std::size_t>(frequency.size());
    std::vector<ModalPolynomial> result(d);
    for (std::size_t i = 0; i < d; ++i) {
        const Real w = frequency[i];
        const Real r = std::exp(-w * duration);
        const Real denominator = -std::expm1(-2 * w * duration);
        const Dual inverse(1 / denominator,
                           -2 * w * r * r / (denominator * denominator));
        const Dual decay(r, -w * r);
        Key kl(2 * d, 0);
        Key kr(2 * d, 0);
        kl[i] = 1;
        kr[d + i] = 1;
        Polynomial l;
        l.emplace(kl, Dual(1));
        Polynomial rr;
        rr.emplace(kr, Dual(1));
        auto &mode = result[i];
        mode.left = scale(add(l, scale(rr, Dual(0) - decay)), inverse);
        mode.right = scale(add(rr, scale(l, Dual(0) - decay)), inverse);
        mode.mean = add(scale(mode.left, Dual(left[i])),
                        scale(mode.right, Dual(right[i])));
        mode.covariance = constant(
            d, (Dual(1) + decay * decay) * inverse * Dual(hbar / (2 * w)));
        kl[i] = 2;
        kr[d + i] = 2;
        addTerm(mode.covariance, kl, Dual(-hbar / (2 * w)) * inverse);
        addTerm(mode.covariance, kr, Dual(-hbar / (2 * w)) * inverse);
    }
    return result;
}

inline Dual exponentialIntegral(Real a, Real b, Real duration)
{
    const Real minimum = std::min(a, b);
    const Real difference = std::abs(a - b);
    const Real decay = std::exp(-minimum * duration);
    const Real value =
        difference == 0
            ? duration * decay
            : decay * (-std::expm1(-difference * duration)) / difference;
    return {value, decay * std::exp(-difference * duration) - minimum * value};
}
inline Dual integrate(const Polynomial &polynomial,
                      const Eigen::VectorXd &frequency, Real duration,
                      Dual &roundoff)
{
    const auto d = static_cast<std::size_t>(frequency.size());
    Dual sum;
    Dual magnitude;
    for (const auto &[key, coefficient]: polynomial) {
        Real a = 0;
        Real b = 0;
        for (std::size_t i = 0; i < d; ++i) {
            a += key[i] * Real(frequency[i]);
            b += key[d + i] * Real(frequency[i]);
        }
        const auto term = coefficient * exponentialIntegral(a, b, duration);
        sum = sum + term;
        magnitude.value += std::abs(term.value);
        magnitude.derivative += std::abs(term.derivative);
    }
    finite(sum.value);
    finite(sum.derivative);
    roundoff =
        roundoff + Dual(256 * std::numeric_limits<Real>::epsilon()) * magnitude;
    return sum;
}

inline Polynomial productMoment(const PolynomialTerm &term,
                                const std::vector<ModalPolynomial> &modes,
                                bool reference, int first = -1, int second = -1)
{
    const auto d = modes.size();
    auto out = constant(d, Dual(term.coefficient));
    for (std::size_t i = 0; i < d; ++i) {
        unsigned p = term.powers[i];
        p -= first == static_cast<int>(i);
        p -= second == static_cast<int>(i);
        if (p) out = multiply(out, moment(p, modes[i], d, reference));
    }
    return out;
}

inline Polynomial excessPolynomial(const PolynomialTerm &term,
                                   const std::vector<ModalPolynomial> &modes)
{
    const auto d = modes.size();
    auto result = constant(d, Dual(0));
    for (std::size_t selected = 0; selected < d; ++selected) {
        if (!term.powers[selected]) continue;
        auto contribution = constant(d, Dual(term.coefficient));
        for (std::size_t i = 0; i < d; ++i) {
            const auto p = term.powers[i];
            if (!p) continue;
            contribution =
                multiply(contribution,
                         moment(p, modes[i], d, i > selected, i == selected));
        }
        result = add(result, contribution);
    }
    return result;
}

inline std::size_t flatSize(std::size_t d)
{
    const auto n = 2 * d;
    require(n <= (std::numeric_limits<std::size_t>::max() - 6) / (n + 1),
            "Quantum bridge derivative storage overflows");
    return 6 + n + n * n;
}
inline std::size_t hessianIndex(std::size_t d, std::size_t a, std::size_t b)
{
    return 6 + 2 * d + a * 2 * d + b;
}

inline void accumulateTimedIntegral(const Polynomial &polynomial,
                                    const Eigen::VectorXd &frequencies,
                                    Real duration, Flat &values, Flat &errors,
                                    std::size_t valueIndex,
                                    std::size_t derivativeIndex)
{
    Dual error;
    const auto value = integrate(polynomial, frequencies, duration, error);
    values[valueIndex] += value.value;
    values[derivativeIndex] += value.derivative;
    errors[valueIndex] += error.value;
    errors[derivativeIndex] += error.derivative;
}

inline void accumulateAnalyticEndpoints(
    const PolynomialTerm &term, const std::vector<ModalPolynomial> &modes,
    const Eigen::VectorXd &frequencies, Real duration, Flat &values,
    Flat &errors)
{
    const auto d = modes.size();
    const auto n = 2 * d;
    for (std::size_t a = 0; a < n; ++a) {
        const auto i = a % d;
        if (!term.powers[i]) continue;
        const auto &fa = a < d ? modes[i].left : modes[i].right;
        const auto g =
            scale(multiply(productMoment(term, modes, false, int(i)), fa),
                  Dual(term.powers[i]));
        Dual error;
        const auto integral = integrate(g, frequencies, duration, error);
        values[6 + a] += integral.value;
        errors[6 + a] += error.value;
        for (std::size_t b = a; b < n; ++b) {
            const auto j = b % d;
            if (!term.powers[j]) continue;
            const unsigned factor = term.powers[j] - (i == j);
            if (!factor) continue;
            const auto &fb = b < d ? modes[j].left : modes[j].right;
            const auto h = scale(
                multiply(
                    multiply(productMoment(term, modes, false, int(i), int(j)),
                             fa),
                    fb),
                Dual(Real(term.powers[i]) * factor));
            Dual he;
            const auto value = integrate(h, frequencies, duration, he);
            values[hessianIndex(d, a, b)] += value.value;
            errors[hessianIndex(d, a, b)] += he.value;
            if (a != b) {
                values[hessianIndex(d, b, a)] += value.value;
                errors[hessianIndex(d, b, a)] += he.value;
            }
        }
    }
}

struct ModalValue {
    Dual mean;
    Dual covariance;
    Real left{};
    Real right{};
};

inline std::vector<ModalValue> modalValues(const Eigen::VectorXd &frequencies,
                                           Real hbar, Real duration,
                                           const Eigen::VectorXd &left,
                                           const Eigen::VectorXd &right, Real u)
{
    std::vector<ModalValue> result(frequencies.size());
    for (Eigen::Index i = 0; i < frequencies.size(); ++i) {
        const Real w = frequencies[i];
        const Real z = w * duration;
        const Real el = std::exp(-z * u);
        const Real er = std::exp(-z * (1 - u));
        const Real ql = -std::expm1(-2 * z * u);
        const Real qr = -std::expm1(-2 * z * (1 - u));
        const Real denominator = -std::expm1(-2 * z);
        const Real dd = 2 * w * std::exp(-2 * z);
        const Real dql = 2 * w * u * el * el;
        const Real dqr = 2 * w * (1 - u) * er * er;
        const Real fl = el * qr / denominator;
        const Real fr = er * ql / denominator;
        const Real dfl = (-w * u * el * qr + el * dqr - fl * dd) / denominator;
        const Real dfr =
            (-w * (1 - u) * er * ql + er * dql - fr * dd) / denominator;
        const Real c = hbar / (2 * w) * ql * qr / denominator;
        const Real dc =
            (hbar / (2 * w) * (dql * qr + ql * dqr) - c * dd) / denominator;
        auto &mode = result[i];
        mode.mean =
            Dual(fl * left[i] + fr * right[i], dfl * left[i] + dfr * right[i]);
        mode.covariance = Dual(c, dc);
        mode.left = fl;
        mode.right = fr;
    }
    return result;
}

inline void accumulateAnalyticTerm(const PolynomialTerm &term,
                                   const std::vector<ModalPolynomial> &modes,
                                   const Eigen::VectorXd &frequencies,
                                   Real duration, Flat &values, Flat &errors)
{
    if (term.coefficient == 0) return;
    accumulateTimedIntegral(productMoment(term, modes, false), frequencies,
                            duration, values, errors, 0, 3);
    accumulateTimedIntegral(productMoment(term, modes, true), frequencies,
                            duration, values, errors, 1, 4);
    accumulateTimedIntegral(excessPolynomial(term, modes), frequencies,
                            duration, values, errors, 2, 5);
    accumulateAnalyticEndpoints(term, modes, frequencies, duration, values,
                                errors);
}
inline Flat analyticIntegral(const Eigen::VectorXd &frequencies, Real hbar,
                             Real duration, const Eigen::VectorXd &left,
                             const Eigen::VectorXd &right,
                             const std::vector<PolynomialTerm> &terms,
                             Flat &errors)
{
    const auto modes =
        modalPolynomials(frequencies, hbar, duration, left, right);
    Flat values(flatSize(modes.size()), 0);
    errors.assign(values.size(), 0);
    for (const auto &term: terms)
        accumulateAnalyticTerm(term, modes, frequencies, duration, values,
                               errors);
    return values;
}
inline Dual productMoment(const PolynomialTerm &term,
                          const std::vector<ModalValue> &modes, bool reference,
                          int first = -1, int second = -1)
{
    Dual out(term.coefficient);
    for (std::size_t i = 0; i < modes.size(); ++i) {
        unsigned p = term.powers[i];
        p -= first == static_cast<int>(i);
        p -= second == static_cast<int>(i);
        out = out * moment(p, reference ? Dual(0) : modes[i].mean,
                           modes[i].covariance);
    }
    return out;
}

inline Dual excessValue(const PolynomialTerm &term,
                        const std::vector<ModalValue> &modes)
{
    Dual sum;
    for (std::size_t selected = 0; selected < modes.size(); ++selected) {
        if (!term.powers[selected]) continue;
        Dual value(term.coefficient);
        for (std::size_t i = 0; i < modes.size(); ++i) {
            const unsigned p = term.powers[i];
            value = value *
                    (i == selected
                         ? excessMoment(p, modes[i].mean, modes[i].covariance)
                         : moment(p, selected < i ? Dual(0) : modes[i].mean,
                                  modes[i].covariance));
        }
        sum = sum + value;
    }
    return sum;
}

inline void accumulateNumericEndpoints(const PolynomialTerm &term,
                                       const std::vector<ModalValue> &modes,
                                       Real duration, Flat &values)
{
    const auto d = modes.size();
    const auto n = 2 * d;
    for (std::size_t k = 0; k < n; ++k) {
        const auto i = k % d;
        if (!term.powers[i]) continue;
        const Real fi = k < d ? modes[i].left : modes[i].right;
        values[6 + k] += duration * term.powers[i] * fi *
                         productMoment(term, modes, false, int(i)).value;
        for (std::size_t l = k; l < n; ++l) {
            const auto j = l % d;
            if (!term.powers[j]) continue;
            const unsigned factor = term.powers[j] - (i == j);
            if (!factor) continue;
            const Real fj = l < d ? modes[j].left : modes[j].right;
            const Real value =
                duration * Real(term.powers[i]) * factor * fi * fj *
                productMoment(term, modes, false, int(i), int(j)).value;
            values[hessianIndex(d, k, l)] += value;
            if (k != l) values[hessianIndex(d, l, k)] += value;
        }
    }
}

inline Flat integrand(const Eigen::VectorXd &frequencies, Real hbar,
                      Real duration, const Eigen::VectorXd &left,
                      const Eigen::VectorXd &right,
                      const std::vector<PolynomialTerm> &terms, Real u)
{
    const auto modes = modalValues(frequencies, hbar, duration, left, right, u);
    Flat result(flatSize(modes.size()), 0);
    for (const auto &term: terms) {
        if (term.coefficient == 0) continue;
        const auto a = productMoment(term, modes, false);
        const auto r = productMoment(term, modes, true);
        const auto e = excessValue(term, modes);
        result[0] += duration * a.value;
        result[1] += duration * r.value;
        result[2] += duration * e.value;
        result[3] += a.value + duration * a.derivative;
        result[4] += r.value + duration * r.derivative;
        result[5] += e.value + duration * e.derivative;
        accumulateNumericEndpoints(term, modes, duration, result);
    }
    for (Real x: result)
        finite(x);
    return result;
}

inline Real ratio(const Flat &error, const Flat &value,
                  const BridgeResidualOptions &options)
{
    Real worst = 0;
    for (std::size_t k = 0; k < value.size(); ++k) {
        const Real tolerance = options.absoluteTolerance +
                               options.relativeTolerance * std::abs(value[k]);
        worst = std::max(worst, error[k] / tolerance);
    }
    return worst;
}

inline Flat foldedIntegrand(const Eigen::VectorXd &frequencies, Real hbar,
                            Real duration, const Eigen::VectorXd &left,
                            const Eigen::VectorXd &right,
                            const std::vector<PolynomialTerm> &terms, Real u)
{
    const auto d = static_cast<std::size_t>(frequencies.size());
    const auto n = 2 * d;
    auto forward =
        integrand(frequencies, hbar, duration, left, right, terms, u);
    const auto reverse =
        integrand(frequencies, hbar, duration, right, left, terms, u);
    for (std::size_t k = 0; k < 6; ++k)
        forward[k] += reverse[k];
    for (std::size_t a = 0; a < n; ++a) {
        const auto ra = a < d ? a + d : a - d;
        forward[6 + a] += reverse[6 + ra];
        for (std::size_t b = 0; b < n; ++b) {
            const auto rb = b < d ? b + d : b - d;
            forward[hessianIndex(d, a, b)] += reverse[hessianIndex(d, ra, rb)];
        }
    }
    return forward;
}

inline std::vector<Real> boundaryKnots(const Eigen::VectorXd &frequencies,
                                       Real duration,
                                       const std::vector<PolynomialTerm> &terms)
{
    std::vector<Real> knots;
    knots.push_back(0);
    knots.push_back(.5L);
    std::array<Real, 4> scales;
    scales[0] = 1.L;
    scales[1] = 4.L;
    scales[2] = 16.L;
    scales[3] = 64.L;
    for (std::size_t i = 0; i < static_cast<std::size_t>(frequencies.size());
         ++i) {
        bool used = false;
        for (const auto &term: terms)
            used = used || (term.coefficient != 0 && term.powers[i] != 0);
        if (!used) continue;
        for (Real scale: scales) {
            const Real u = scale / (Real(frequencies[i]) * duration);
            if (std::isgreater(u, 0.L) && u < .5L) knots.push_back(u);
        }
    }
    std::sort(knots.begin(), knots.end());
    knots.erase(std::unique(knots.begin(), knots.end()), knots.end());
    return knots;
}

inline void accumulatePanel(const Panel &panel, Real sign, Flat &values,
                            Flat &errors)
{
    for (std::size_t k = 0; k < values.size(); ++k) {
        values[k] += sign * panel.integral[k];
        errors[k] = std::max(0.L, errors[k] + sign * panel.error[k]);
    }
}

inline std::size_t largestErrorPanel(const std::vector<Panel> &panels,
                                     const Flat &values,
                                     const BridgeResidualOptions &options)
{
    std::size_t selected = 0;
    Real largest = -1;
    for (std::size_t i = 0; i < panels.size(); ++i) {
        const Real score = ratio(panels[i].error, values, options);
        if (std::isgreater(score, largest)) {
            largest = score;
            selected = i;
        }
    }
    return selected;
}

using Panels = std::vector<Panel>;

template <class Function>
inline Panels initialPanels(const std::vector<Real> &knots,
                            const Function &function, std::size_t &evaluations,
                            Flat &values, Flat &errors)
{
    Panels panels;
    for (std::size_t i = 1; i < knots.size(); ++i) {
        panels.push_back(
            quadrature::panel(knots[i - 1], knots[i], function, evaluations));
        accumulatePanel(panels.back(), 1, values, errors);
    }
    return panels;
}

template <class Function>
inline bool refineWorstPanel(Panels &panels, const Function &function,
                             const BridgeResidualOptions &options,
                             std::size_t &evaluations, Flat &values,
                             Flat &errors)
{
    const auto selected = largestErrorPanel(panels, values, options);
    const auto old = panels[selected];
    const Real middle = (old.left + old.right) / 2;
    if (!(old.left < middle && middle < old.right)) return false;
    auto a = quadrature::panel(old.left, middle, function, evaluations);
    auto b = quadrature::panel(middle, old.right, function, evaluations);
    accumulatePanel(old, -1, values, errors);
    accumulatePanel(a, 1, values, errors);
    accumulatePanel(b, 1, values, errors);
    panels[selected] = std::move(a);
    panels.push_back(std::move(b));
    return true;
}

inline Flat quadratureIntegral(const Eigen::VectorXd &frequencies, Real hbar,
                               Real duration, const Eigen::VectorXd &left,
                               const Eigen::VectorXd &right,
                               const std::vector<PolynomialTerm> &terms,
                               const BridgeResidualOptions &options,
                               Flat &errors, std::size_t &evaluations,
                               std::size_t &intervals, bool &converged)
{
    const auto knots = boundaryKnots(frequencies, duration, terms);
    require(knots.size() - 1 <= options.maximumIntervals,
            "Quadrature interval budget cannot resolve modal boundary layers");
    auto function = [&](Real u) {
        return foldedIntegrand(frequencies, hbar, duration, left, right, terms,
                               u);
    };
    Flat values(flatSize(static_cast<std::size_t>(frequencies.size())), 0);
    errors.assign(values.size(), 0);
    auto panels = initialPanels(knots, function, evaluations, values, errors);
    while (std::isgreater(ratio(errors, values, options), 1.L) &&
           panels.size() < options.maximumIntervals) {
        if (!refineWorstPanel(panels, function, options, evaluations, values,
                              errors))
            break;
    }
    intervals = panels.size();
    converged = ratio(errors, values, options) <= 1;
    return values;
}

inline BridgeResidualResult packBridgeResult(const Flat &values,
                                             const Flat &errors, std::size_t d,
                                             bool analytic, bool converged,
                                             std::size_t evaluations,
                                             std::size_t intervals)
{
    for (Real value: values)
        finite(value);
    const auto n = 2 * d;
    BridgeResidualResult result;
    result.firstCumulant = values[0];
    result.referenceFirstCumulant = values[1];
    result.excessFirstCumulant = values[2];
    result.durationDerivative = values[3];
    result.referenceDurationDerivative = values[4];
    result.excessDurationDerivative = values[5];
    result.firstCumulantErrorEstimate = errors[0];
    result.referenceErrorEstimate = errors[1];
    result.excessErrorEstimate = errors[2];
    result.durationErrorEstimate =
        std::max(errors[3], std::max(errors[4], errors[5]));
    result.analytic = analytic;
    result.integrationConverged = converged;
    result.integrationEvaluations = evaluations;
    result.integrationIntervals = intervals;
    result.endpointGradient.resize(n);
    result.endpointHessian.resize(n, n);
    for (std::size_t a = 0; a < n; ++a) {
        result.endpointGradient[a] = output(values[6 + a]);
        result.endpointGradientErrorEstimate =
            std::max(result.endpointGradientErrorEstimate, errors[6 + a]);
        for (std::size_t b = 0; b < n; ++b) {
            result.endpointHessian(a, b) =
                output(values[hessianIndex(d, a, b)]);
            result.endpointHessianErrorEstimate =
                std::max(result.endpointHessianErrorEstimate,
                         errors[hessianIndex(d, a, b)]);
        }
    }
    return result;
}

inline void validateOptions(const BridgeResidualOptions &options)
{
    require(std::isgreater(options.absoluteTolerance, 0.L) &&
                std::isgreaterequal(options.relativeTolerance, 0.L) &&
                std::isfinite(options.absoluteTolerance) &&
                std::isfinite(options.relativeTolerance) &&
                std::isgreater(options.minimumAnalyticFrequencyTime, 0.L) &&
                std::isfinite(options.minimumAnalyticFrequencyTime) &&
                options.maximumIntervals != 0,
            "Finite positive bridge integration controls required");
}

inline void gaussianResidualDerivatives(
    const std::vector<PolynomialTerm> &terms,
    const std::vector<ModalValue> &modes, Flat &gradient, Flat &hessian)
{
    const auto d = modes.size();
    gradient.assign(d, 0);
    hessian.assign(d * d, 0);
    for (const auto &term: terms) {
        if (term.coefficient == 0) continue;
        for (std::size_t i = 0; i < d; ++i) {
            if (!term.powers[i]) continue;
            gradient[i] +=
                term.powers[i] * productMoment(term, modes, true, int(i)).value;
            for (std::size_t j = 0; j < d; ++j) {
                if (!term.powers[j]) continue;
                const unsigned factor = term.powers[j] - (i == j);
                if (factor) {
                    hessian[i * d + j] +=
                        Real(term.powers[i]) * factor *
                        productMoment(term, modes, true, int(i), int(j)).value;
                }
            }
        }
    }
}

inline void validateBridgeEndpoints(const Eigen::VectorXd &frequencies,
                                    double duration,
                                    const Eigen::VectorXd &left,
                                    const Eigen::VectorXd &right)
{
    require(std::isgreater(duration, 0.) && std::isfinite(duration) &&
                left.size() == frequencies.size() &&
                right.size() == frequencies.size() && left.allFinite() &&
                right.allFinite(),
            "Finite matching bridge endpoints and positive duration required");
}

inline bool usesAnalyticBridge(const Eigen::VectorXd &frequencies,
                               double duration,
                               const BridgeResidualOptions &options)
{
    return !options.forceQuadrature &&
           std::isgreaterequal(Real(frequencies.minCoeff()) * Real(duration),
                               options.minimumAnalyticFrequencyTime);
}

inline BridgeResidualResult analyticBridgeResult(
    const Eigen::VectorXd &frequencies, double hbar, double duration,
    const Eigen::VectorXd &left, const Eigen::VectorXd &right,
    const std::vector<PolynomialTerm> &terms,
    const BridgeResidualOptions &options)
{
    Flat errors;
    const auto values = analyticIntegral(frequencies, hbar, duration, left,
                                         right, terms, errors);
    const bool converged = ratio(errors, values, options) <= 1;
    return packBridgeResult(values, errors, frequencies.size(), true, converged,
                            0, 0);
}

inline BridgeResidualResult quadratureBridgeResult(
    const Eigen::VectorXd &frequencies, double hbar, double duration,
    const Eigen::VectorXd &left, const Eigen::VectorXd &right,
    const std::vector<PolynomialTerm> &terms,
    const BridgeResidualOptions &options)
{
    Flat errors;
    std::size_t evaluations = 0;
    std::size_t intervals = 0;
    bool converged = false;
    const auto values =
        quadratureIntegral(frequencies, hbar, duration, left, right, terms,
                           options, errors, evaluations, intervals, converged);
    return packBridgeResult(values, errors, frequencies.size(), false,
                            converged, evaluations, intervals);
}

}  // namespace detail

// First-order perturbative ground-state moments about the harmonic reference.
// A large correction is not projected into a positive Gaussian.
inline GroundStateMomentCorrection firstOrderGroundStateMoments(
    const Eigen::VectorXd &frequencies, double hbar,
    const std::vector<PolynomialTerm> &terms)
{
    detail::validate(frequencies, hbar, terms);
    const auto d = static_cast<std::size_t>(frequencies.size());
    static_cast<void>(detail::flatSize(d));
    GroundStateMomentCorrection result;
    result.referenceCovariance = Eigen::MatrixXd::Zero(d, d);
    result.meanCorrection = Eigen::VectorXd::Zero(d);
    result.covarianceCorrection = Eigen::MatrixXd::Zero(d, d);
    std::vector<detail::ModalValue> modes(d);
    for (std::size_t i = 0; i < d; ++i) {
        modes[i].covariance = detail::Dual(detail::Real(hbar) /
                                           (2 * detail::Real(frequencies[i])));
        result.referenceCovariance(i, i) =
            detail::output(modes[i].covariance.value);
    }
    detail::Flat gradient;
    detail::Flat hessian;
    detail::gaussianResidualDerivatives(terms, modes, gradient, hessian);
    for (std::size_t i = 0; i < d; ++i) {
        const detail::Real wi = frequencies[i];
        result.meanCorrection[i] = detail::output(-gradient[i] / (wi * wi));
        for (std::size_t j = 0; j < d; ++j) {
            const detail::Real wj = frequencies[j];
            result.covarianceCorrection(i, j) =
                detail::output(-detail::Real(hbar) * hessian[i * d + j] /
                               (2 * wi * wj * (wi + wj)));
        }
    }
    return result;
}

// The bridge residual is integrated in the same modal mass coordinates as the
// harmonic reference. Integration error excludes omitted residual cumulants.
inline BridgeResidualResult integrateQuantumBridgeResidual(
    const Eigen::VectorXd &frequencies, double hbar, double duration,
    const Eigen::VectorXd &left, const Eigen::VectorXd &right,
    const std::vector<PolynomialTerm> &terms,
    const BridgeResidualOptions &options = BridgeResidualOptions())
{
    detail::validate(frequencies, hbar, terms);
    detail::validateOptions(options);
    detail::validateBridgeEndpoints(frequencies, duration, left, right);
    if (detail::usesAnalyticBridge(frequencies, duration, options))
        return detail::analyticBridgeResult(frequencies, hbar, duration, left,
                                            right, terms, options);
    return detail::quadratureBridgeResult(frequencies, hbar, duration, left,
                                          right, terms, options);
}

}  // namespace quantumbridge
