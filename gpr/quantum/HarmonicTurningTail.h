// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gpr::quantum {
struct HarmonicTail {
    double action{}, abbreviatedAction{}, energy{}, logEnergy{};
    double logDiagonalKernel{}, logEnergyDerivative{};
    Eigen::VectorXd momentum, turningPoint;
};
class HarmonicTurningTail {
    Eigen::MatrixXd modes_;
    Eigen::VectorXd frequencies_;

public:
    explicit HarmonicTurningTail(const Eigen::MatrixXd& curvature)
    {
        if (curvature.rows() == 0 || curvature.rows() != curvature.cols() ||
            !curvature.allFinite() ||
            (curvature - curvature.transpose()).norm() >
                1e-12 * std::max(1., curvature.norm()))
            throw std::invalid_argument(
                "A finite symmetric harmonic well is required");
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(curvature);
        if (eigen.info() != Eigen::Success ||
            !(eigen.eigenvalues().array() > 0).all())
            throw std::invalid_argument(
                "The harmonic turning tail requires a positive well");
        modes_ = eigen.eigenvectors();
        frequencies_ = eigen.eigenvalues().array().sqrt();
    }
    // q is the mass-coordinate matching displacement from the stationary well.
    // The round trip lasts 2*t and reaches its turning point at time t.
    HarmonicTail evaluate(const Eigen::VectorXd& q, double t, double hbar) const
    {
        if (q.size() != frequencies_.size() || !q.allFinite() ||
            !(t > 0 && hbar > 0) || !std::isfinite(t) || !std::isfinite(hbar))
            throw std::invalid_argument(
                "Invalid harmonic tail geometry or scales");
        const double logTwo = std::log(2.), pi = std::acos(-1.);
        const Eigen::VectorXd modal = modes_.transpose() * q;
        Eigen::VectorXd momentum(q.size()), turn(q.size()), logTerms(q.size()),
            slopes(q.size());
        HarmonicTail result;
        result.logEnergy = -std::numeric_limits<double>::infinity();
        for (Eigen::Index i = 0; i < q.size(); ++i) {
            const double omega = frequencies_[i], x = omega * t;
            if (!(x > 0) || !std::isfinite(2 * x))
                throw std::invalid_argument(
                    "Unresolved harmonic tail duration");
            const double tangent = std::tanh(x),
                         logSech = logTwo - x - std::log1p(std::exp(-2 * x));
            momentum[i] = omega * tangent * modal[i];
            turn[i] = std::exp(logSech) * modal[i];
            result.action += modal[i] * momentum[i];
            const double squared = x < .01 ? x * x : 0;
            const double abbreviated =
                x < .01
                    ? x * squared *
                          (2. / 3 +
                           squared * (-8. / 15 +
                                      squared * (34. / 105 +
                                                 squared * (-496. / 2835 +
                                                            squared * 2764. /
                                                                31185))))
                    : tangent - std::exp(std::log(x) + 2 * logSech);
            result.abbreviatedAction +=
                omega * modal[i] * modal[i] * abbreviated;
            const double logSinh =
                2 * x + std::log(-std::expm1(-4 * x)) - logTwo;
            result.logDiagonalKernel +=
                .5 * (std::log(omega) - logTwo - std::log(pi) - std::log(hbar) -
                      logSinh);
            logTerms[i] = modal[i] == 0
                              ? -std::numeric_limits<double>::infinity()
                              : -logTwo + 2 * std::log(omega) +
                                    2 * std::log(std::abs(modal[i])) +
                                    2 * logSech;
            slopes[i] = -2 * omega * tangent;
            result.logEnergy = std::max(result.logEnergy, logTerms[i]);
        }
        if (std::isfinite(result.logEnergy)) {
            double sum = 0, derivative = 0;
            for (Eigen::Index i = 0; i < q.size(); ++i) {
                const double weight = std::exp(logTerms[i] - result.logEnergy);
                sum += weight;
                derivative += weight * slopes[i];
            }
            result.logEnergy += std::log(sum);
            result.logEnergyDerivative = derivative / sum;
            result.energy = std::exp(result.logEnergy);
        }
        result.logDiagonalKernel -= result.action / hbar;
        result.momentum = modes_ * momentum;
        result.turningPoint = modes_ * turn;
        if (!std::isfinite(result.action) ||
            !std::isfinite(result.abbreviatedAction) ||
            !std::isfinite(result.energy) ||
            !std::isfinite(result.logDiagonalKernel) ||
            !result.momentum.allFinite() || !result.turningPoint.allFinite())
            throw std::invalid_argument("Nonfinite harmonic tail result");
        return result;
    }
    // The monotone equation is solved in log energy, retaining subnormal tails.
    double halfDurationForLogEnergy(const Eigen::VectorXd& q, double logEnergy,
                                    double hbar) const
    {
        if (!std::isfinite(logEnergy) || q.size() != frequencies_.size() ||
            !q.allFinite() || !(q.array() != 0).any())
            throw std::invalid_argument(
                "A nonzero matching point and finite log energy are required");
        const Eigen::VectorXd modal = modes_.transpose() * q;
        Eigen::VectorXd terms(q.size());
        double largest = -std::numeric_limits<double>::infinity();
        for (Eigen::Index i = 0; i < q.size(); ++i) {
            terms[i] = modal[i] == 0
                           ? -std::numeric_limits<double>::infinity()
                           : -std::log(2.) + 2 * std::log(frequencies_[i]) +
                                 2 * std::log(std::abs(modal[i]));
            largest = std::max(largest, terms[i]);
        }
        double sum = 0;
        for (double term: terms)
            sum += std::exp(term - largest);
        const double initialLog = largest + std::log(sum);
        if (!std::isfinite(initialLog) || !(logEnergy < initialLog))
            throw std::invalid_argument(
                "Tail energy must lie below the matching potential");
        double left = 0, right = 1 / frequencies_.minCoeff();
        for (unsigned iteration = 0;
             evaluate(q, right, hbar).logEnergy > logEnergy; ++iteration) {
            if (iteration >= 1024 || !std::isfinite(2 * right))
                throw std::domain_error("Cannot bracket harmonic tail energy");
            right *= 2;
        }
        double t = .5 * right;
        for (unsigned iteration = 0; iteration < 100; ++iteration) {
            const auto state = evaluate(q, t, hbar);
            const double residual = state.logEnergy - logEnergy;
            if (std::abs(residual) <= 2e-13 * std::max(1., std::abs(logEnergy)))
                return t;
            if (residual > 0)
                left = t;
            else
                right = t;
            const double proposed = t - residual / state.logEnergyDerivative;
            t = std::isfinite(proposed) && proposed > left && proposed < right
                    ? proposed
                    : .5 * (left + right);
        }
        throw std::domain_error(
            "Harmonic tail energy inversion did not converge");
    }
};
}  // namespace gpr::quantum
