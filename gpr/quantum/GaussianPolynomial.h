/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once

#include <Eigen/Core>
#include <optional>
#include <vector>

namespace gpr::quantum {

struct GaussianLaw {
    Eigen::VectorXd mean;
    Eigen::MatrixXd covariance;
};

struct PolynomialTerm {
    long double coefficient{};
    std::vector<unsigned> powers;
};
using SparsePolynomial = std::vector<PolynomialTerm>;

struct GaussianMoment {
    long double value{};
    long double absoluteRoundoffBound{};
};

struct GaussianPolynomialMoments {
    GaussianMoment first;
    GaussianMoment second;
    double covarianceSymmetryDefect{};
    double covarianceArithmeticTolerance{};
    bool covarianceHasArithmeticUnresolvedEigenvalues{};
    bool secondMomentArithmeticUnresolved{};
    std::optional<long double> weightedEventAbsoluteBound;
};

// The covariance must represent a symmetric positive-semidefinite Gaussian
// law. Arithmetic-sized validation ambiguities are reported without changing
// the supplied covariance or removing any direction. Conditional feature
// covariance from a constrained Gaussian solve is an ordinary GaussianLaw.
GaussianPolynomialMoments evaluateGaussianPolynomial(
    const GaussianLaw& law, const SparsePolynomial& polynomial,
    std::optional<long double> eventProbabilityBound = std::nullopt);

// For an event with probability at most p, this bounds E[|polynomial| 1_event]
// by sqrt(E[polynomial^2] p), including the second moment's arithmetic
// allowance. The event certificate and the Gaussian-model assumptions belong to
// the caller.
long double weightedEventBound(const GaussianPolynomialMoments& moments,
                               long double probabilityBound);

}  // namespace gpr::quantum
