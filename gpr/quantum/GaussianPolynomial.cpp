#include "GaussianPolynomial.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

namespace gpr::quantum {
namespace {
using Real = long double;
using Powers = std::vector<unsigned>;
constexpr Real epsilon = std::numeric_limits<Real>::epsilon();

Real upward(Real value)
{
    if (!std::isfinite(value))
        throw std::overflow_error(
            "Gaussian polynomial arithmetic is not finite");
    return std::nextafter(value, std::numeric_limits<Real>::infinity());
}

Real addUp(Real a, Real b)
{
    return upward(a + b);
}
Real multiplyUp(Real a, Real b)
{
    return upward(a * b);
}

Real rounding(Real value)
{
    return addUp(multiplyUp(epsilon / (1 - epsilon), std::abs(value)),
                 std::numeric_limits<Real>::denorm_min());
}

GaussianMoment add(GaussianMoment a, GaussianMoment b)
{
    const Real value = a.value + b.value;
    return {value,
            addUp(addUp(a.absoluteRoundoffBound, b.absoluteRoundoffBound),
                  rounding(value))};
}

GaussianMoment multiply(GaussianMoment a, GaussianMoment b)
{
    const Real value = a.value * b.value;
    Real error = addUp(multiplyUp(std::abs(a.value), b.absoluteRoundoffBound),
                       multiplyUp(std::abs(b.value), a.absoluteRoundoffBound));
    error = addUp(error,
                  multiplyUp(a.absoluteRoundoffBound, b.absoluteRoundoffBound));
    return {value, addUp(error, rounding(value))};
}

class Moments {
    const GaussianLaw& law;
    std::map<Powers, GaussianMoment> cache;

public:
    explicit Moments(const GaussianLaw& input) : law(input) { }

    GaussianMoment get(Powers powers)
    {
        if (auto it = cache.find(powers); it != cache.end()) return it->second;
        std::size_t first = 0;
        while (first < powers.size() && !powers[first])
            ++first;
        if (first == powers.size()) return {1, 0};
        --powers[first];
        GaussianMoment value =
            multiply({static_cast<Real>(law.mean[first]), 0}, get(powers));
        for (std::size_t j = 0; j < powers.size(); ++j) {
            if (!powers[j]) continue;
            const auto count = powers[j];
            --powers[j];
            value = add(
                value,
                multiply(
                    multiply({static_cast<Real>(count), 0},
                             {static_cast<Real>(law.covariance(first, j)), 0}),
                    get(powers)));
            ++powers[j];
        }
        ++powers[first];
        cache.emplace(std::move(powers), value);
        return value;
    }
};

void validateLaw(const GaussianLaw& law, GaussianPolynomialMoments& result)
{
    const auto dimension = law.mean.size();
    if (!dimension || law.covariance.rows() != dimension ||
        law.covariance.cols() != dimension || !law.mean.allFinite() ||
        !law.covariance.allFinite())
        throw std::invalid_argument(
            "Expected a finite Gaussian mean and matching covariance");
    const double scale = law.covariance.cwiseAbs().maxCoeff();
    result.covarianceArithmeticTolerance =
        64 * std::numeric_limits<double>::epsilon() * dimension * scale;
    result.covarianceSymmetryDefect =
        (law.covariance - law.covariance.transpose()).cwiseAbs().maxCoeff();
    if (!std::isfinite(result.covarianceArithmeticTolerance) ||
        result.covarianceSymmetryDefect > result.covarianceArithmeticTolerance)
        throw std::invalid_argument(
            "Gaussian covariance is not symmetric to arithmetic precision");
    for (Eigen::Index i = 0; i < dimension; ++i)
        if (law.covariance(i, i) < 0)
            throw std::invalid_argument("Negative Gaussian variance");
    const Eigen::MatrixXd symmetric =
        (.5 * law.covariance + .5 * law.covariance.transpose()).eval();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(symmetric);
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite())
        throw std::runtime_error("Gaussian covariance eigensolve failed");
    const double residual =
        (symmetric * eig.eigenvectors() -
         eig.eigenvectors() * eig.eigenvalues().asDiagonal())
            .norm();
    const double budget = residual + result.covarianceArithmeticTolerance;
    if (!std::isfinite(budget))
        throw std::overflow_error("Gaussian validation residual overflow");
    if (eig.eigenvalues()[0] < -budget)
        throw std::invalid_argument(
            "Gaussian covariance is not positive semidefinite");
    result.covarianceHasArithmeticUnresolvedEigenvalues =
        scale != 0 && eig.eigenvalues()[0] <= budget;
}
}  // namespace

long double weightedEventBound(const GaussianPolynomialMoments& moments,
                               long double probabilityBound)
{
    if (!std::isfinite(probabilityBound) || probabilityBound < 0 ||
        probabilityBound > 1)
        throw std::invalid_argument(
            "Expected an event probability bound between zero and one");
    if (!std::isfinite(moments.second.value) ||
        !std::isfinite(moments.second.absoluteRoundoffBound) ||
        moments.second.absoluteRoundoffBound < 0)
        throw std::invalid_argument(
            "Invalid Gaussian second moment or error allowance");
    const Real upper =
        addUp(moments.second.value, moments.second.absoluteRoundoffBound);
    if (upper < 0)
        throw std::runtime_error("Negative Gaussian polynomial second moment");
    if (probabilityBound == 0) return 0;
    return upward(std::sqrt(multiplyUp(upper, probabilityBound)));
}

GaussianPolynomialMoments evaluateGaussianPolynomial(
    const GaussianLaw& law, const SparsePolynomial& polynomial,
    std::optional<long double> eventProbabilityBound)
{
    if (std::fegetround() != FE_TONEAREST)
        throw std::runtime_error(
            "Gaussian polynomial arithmetic requires round-to-nearest");
    GaussianPolynomialMoments result;
    validateLaw(law, result);
    const auto dimension = static_cast<std::size_t>(law.mean.size());
    for (const auto& term: polynomial) {
        if (!std::isfinite(term.coefficient) || term.powers.size() != dimension)
            throw std::invalid_argument(
                "Polynomial coefficient or multi-index dimension is invalid");
        for (unsigned power: term.powers)
            if (power > std::numeric_limits<unsigned>::max() / 2)
                throw std::overflow_error(
                    "Polynomial square multi-index exceeds its integer range");
    }
    Moments moments(law);
    for (const auto& term: polynomial) {
        if (term.coefficient == 0) continue;
        result.first = add(result.first, multiply({term.coefficient, 0},
                                                  moments.get(term.powers)));
        for (const auto& other: polynomial) {
            if (other.coefficient == 0) continue;
            Powers combined = term.powers;
            for (std::size_t i = 0; i < dimension; ++i)
                combined[i] += other.powers[i];
            result.second =
                add(result.second, multiply(multiply({term.coefficient, 0},
                                                     {other.coefficient, 0}),
                                            moments.get(std::move(combined))));
        }
    }
    if (addUp(result.second.value, result.second.absoluteRoundoffBound) < 0)
        throw std::runtime_error("Negative Gaussian polynomial second moment");
    result.secondMomentArithmeticUnresolved =
        result.second.value < result.second.absoluteRoundoffBound;
    if (eventProbabilityBound)
        result.weightedEventAbsoluteBound =
            weightedEventBound(result, *eventProbabilityBound);
    return result;
}

}  // namespace gpr::quantum
