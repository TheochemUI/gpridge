// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/quantum/QuantumBridgeResidual.h"
#include "gpr/quantum/QuantumBridgeSecondCumulant.h"

using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
using json = nlohmann::json;

namespace {
void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

struct Parameters {
    double hbar = .7, omega = 1.2, cubic = .3, quartic = .8;
};

struct WaveJet {
    double value{}, first{}, second{};
};

WaveJet oscillatorWave(const Vector& coefficients, double x,
                       const Parameters& p)
{
    const Eigen::Index count = coefficients.size();
    Vector phi(count + 2);
    const double pi = std::acos(-1.), xi = std::sqrt(p.omega / p.hbar) * x;
    phi[0] = std::pow(p.omega / (pi * p.hbar), .25) * std::exp(-.5 * xi * xi);
    phi[1] = std::sqrt(2.) * xi * phi[0];
    for (Eigen::Index n = 1; n + 1 < phi.size(); ++n)
        phi[n + 1] = std::sqrt(2. / double(n + 1)) * xi * phi[n] -
                     std::sqrt(double(n) / double(n + 1)) * phi[n - 1];
    const double scale = std::sqrt(p.omega / (2. * p.hbar));
    WaveJet result;
    for (Eigen::Index n = 0; n < count; ++n) {
        const double lower = n > 0 ? std::sqrt(double(n)) * phi[n - 1] : 0.;
        const double lower2 =
            n > 1 ? std::sqrt(double(n * (n - 1))) * phi[n - 2] : 0.;
        result.value += coefficients[n] * phi[n];
        result.first += coefficients[n] * scale *
                        (lower - std::sqrt(double(n + 1)) * phi[n + 1]);
        result.second += coefficients[n] * scale * scale *
                         (lower2 - double(2 * n + 1) * phi[n] +
                          std::sqrt(double((n + 1) * (n + 2))) * phi[n + 2]);
    }
    return result;
}
struct Reference {
    double energy = 0.;
    double mean = 0.;
    double variance = 0.;
    Vector ground;
};
// P x^k P is formed from a padded oscillator matrix. Taking powers of the
// truncated matrix would change the Rayleigh-Ritz boundary matrix elements.
Reference diagonalize(Eigen::Index basis, double epsilon, const Parameters& p)
{
    const Eigen::Index padded = basis + 4;
    Matrix x = Matrix::Zero(padded, padded);
    for (Eigen::Index n = 1; n < padded; ++n)
        x(n - 1, n) = x(n, n - 1) =
            std::sqrt(p.hbar * double(n) / (2. * p.omega));
    const Matrix x2 = x * x, x3 = x2 * x, x4 = x2 * x2;
    Matrix h = epsilon * (p.cubic * x3.topLeftCorner(basis, basis) +
                          .25 * p.quartic * x4.topLeftCorner(basis, basis));
    for (Eigen::Index n = 0; n < basis; ++n)
        h(n, n) += p.hbar * p.omega * (double(n) + .5);
    Eigen::SelfAdjointEigenSolver<Matrix> eigen(h);
    require(eigen.info() == Eigen::Success && eigen.eigenvalues().allFinite(),
            "Independent oscillator eigensolve failed");
    Reference result;
    result.energy = eigen.eigenvalues()[0];
    result.ground = eigen.eigenvectors().col(0);
    result.mean =
        result.ground.dot(x.topLeftCorner(basis, basis) * result.ground);
    const double second =
        result.ground.dot(x2.topLeftCorner(basis, basis) * result.ground);
    result.variance = second - result.mean * result.mean;
    require(result.variance > 0. && result.ground.allFinite(),
            "Independent ground-state moments are invalid");
    return result;
}
struct HermiteRule {
    Vector nodes;
    Vector weights;
};
struct Cumulants {
    quantumbridge::BridgeResidualResult first;
    quantumbridge::SecondCumulantResult second;
};
struct MomentExpansion {
    long double meanFirst = 0;
    long double meanSecond = 0;
    long double varianceZero = 0;
    long double varianceFirst = 0;
    long double varianceSecond = 0;
    json contractions;
};
std::array<double, 3> groundActionJet(const Reference& state, double x,
                                      const Parameters& p)
{
    const auto value = oscillatorWave(state.ground, x, p);
    const auto origin = oscillatorWave(state.ground, 0., p);
    require(value.value * origin.value > 0.,
            "The converged reference ground state has an unresolved node");
    const double logarithmicDerivative = value.first / value.value;
    return {-p.hbar * std::log(value.value / origin.value),
            -p.hbar * logarithmicDerivative,
            -p.hbar * (value.second / value.value -
                       logarithmicDerivative * logarithmicDerivative)};
}
HermiteRule hermiteRule(int count)
{
    require(count > 0, "Positive Hermite rule size required");
    Matrix jacobi = Matrix::Zero(count, count);
    for (int i = 1; i < count; ++i) {
        jacobi(i - 1, i) = std::sqrt(.5 * i);
        jacobi(i, i - 1) = jacobi(i - 1, i);
    }
    Eigen::SelfAdjointEigenSolver<Matrix> eigen(jacobi);
    require(eigen.info() == Eigen::Success,
            "Independent Hermite Jacobi solve failed");
    HermiteRule result;
    result.nodes = eigen.eigenvalues();
    result.weights =
        eigen.eigenvectors().row(0).transpose().array().square().matrix();
    require(std::abs(result.weights.sum() - 1.) < 1e-13,
            "Hermite weights do not normalize");
    return result;
}
Cumulants cumulants(const Parameters& p, long double duration, double left,
                    double right)
{
    const Vector frequency = Vector::Constant(1, p.omega);
    const Vector a = Vector::Constant(1, left);
    const Vector b = Vector::Constant(1, right);
    std::vector<quantumbridge::PolynomialTerm> terms(2);
    terms[0].coefficient = p.cubic;
    terms[0].powers.assign(1, 3);
    terms[1].coefficient = .25L * p.quartic;
    terms[1].powers.assign(1, 4);
    quantumbridge::BridgeResidualOptions options;
    options.absoluteTolerance = 1e-13L;
    options.relativeTolerance = 1e-13L;
    Cumulants result;
    result.first = quantumbridge::integrateQuantumBridgeResidual(
        frequency, p.hbar, duration, a, b, terms, options);
    result.second = quantumbridge::integrateQuantumBridgeSecondCumulant(
        frequency, p.hbar, duration, a, b, terms, options);
    require(result.first.integrationConverged,
            "First cumulant integration did not converge");
    require(result.second.integrationConverged,
            "Second cumulant integration failed: " + result.second.failure);
    return result;
}
MomentExpansion momentExpansion(const Parameters& p, long double duration)
{
    const auto rule = hermiteRule(12);
    const double scale = std::sqrt(p.hbar / p.omega);
    long double z1 = 0;
    long double z2 = 0;
    long double m1 = 0;
    long double m2 = 0;
    long double v1 = 0;
    long double v2 = 0;
    for (Eigen::Index i = 0; i < rule.nodes.size(); ++i) {
        const double x = scale * rule.nodes[i];
        const auto value = cumulants(p, duration, 0., x);
        const long double a = value.first.excessFirstCumulant;
        const long double b = value.second.excessSecondCumulant;
        const long double u1 = -2 * a / p.hbar;
        const long double u2 = (2 * a * a + b) / (p.hbar * p.hbar);
        const long double weight = rule.weights[i];
        z1 += weight * u1;
        z2 += weight * u2;
        m1 += weight * x * u1;
        m2 += weight * x * u2;
        v1 += weight * x * x * u1;
        v2 += weight * x * x * u2;
    }
    MomentExpansion result;
    result.varianceZero = p.hbar / (2 * p.omega);
    result.meanFirst = m1;
    result.meanSecond = m2 - m1 * z1;
    result.varianceFirst = v1 - result.varianceZero * z1;
    result.varianceSecond =
        v2 - v1 * z1 + result.varianceZero * (z1 * z1 - z2) - m1 * m1;
    result.contractions["Z1"] = double(z1);
    result.contractions["Z2"] = double(z2);
    result.contractions["M1"] = double(m1);
    result.contractions["M2"] = double(m2);
    result.contractions["V1"] = double(v1);
    result.contractions["V2"] = double(v2);
    return result;
}
json semigroupCheck(const Parameters& p)
{
    const long double duration = 4.L / p.omega;
    const double left = .7;
    const double right = -.25;
    const auto whole = cumulants(p, duration, left, right);
    const double mean =
        (left + right) / (2 * std::cosh(p.omega * double(duration) / 2));
    const double variance =
        p.hbar * std::tanh(p.omega * double(duration) / 2) / (2 * p.omega);
    json records = json::array();
    for (int count = 8; count <= 12; count += 4) {
        const auto rule = hermiteRule(count);
        long double first = 0;
        long double firstSquared = 0;
        long double conditionalSecond = 0;
        for (Eigen::Index i = 0; i < rule.nodes.size(); ++i) {
            const double midpoint =
                mean + std::sqrt(2 * variance) * rule.nodes[i];
            const auto a = cumulants(p, duration / 2, left, midpoint);
            const auto b = cumulants(p, duration / 2, midpoint, right);
            const long double sum =
                a.first.firstCumulant + b.first.firstCumulant;
            first += rule.weights[i] * sum;
            firstSquared += rule.weights[i] * sum * sum;
            conditionalSecond += rule.weights[i] * (a.second.secondCumulant +
                                                    b.second.secondCumulant);
        }
        const long double midpointVariance = firstSquared - first * first;
        const long double second = conditionalSecond + midpointVariance;
        const long double firstError =
            std::abs(first - whole.first.firstCumulant) /
            std::max(std::abs(first), std::abs(whole.first.firstCumulant));
        const long double secondError =
            std::abs(second - whole.second.secondCumulant) /
            std::max(std::abs(second), std::abs(whole.second.secondCumulant));
        require(midpointVariance > 0,
                "Semigroup midpoint fluctuation term must be nonzero");
        require(firstError < 1e-9L, "First-cumulant semigroup identity failed");
        require(secondError < 1e-9L,
                "Second-cumulant total-variance identity failed");
        json record;
        record["nodes"] = count;
        record["first_full"] = double(whole.first.firstCumulant);
        record["first_composed"] = double(first);
        record["second_full"] = double(whole.second.secondCumulant);
        record["conditional_second"] = double(conditionalSecond);
        record["midpoint_first_cumulant_variance"] = double(midpointVariance);
        record["second_composed"] = double(second);
        record["first_relative_error"] = double(firstError);
        record["second_relative_error"] = double(secondError);
        records.push_back(std::move(record));
    }
    return records;
}
json coefficientChecks(const Parameters& p, const Cumulants& bulk,
                       const MomentExpansion& moments)
{
    const long double e2 =
        -bulk.second.referenceDurationDerivative / (2 * p.hbar);
    const long double expectedE2 =
        -11 * p.cubic * p.cubic * p.hbar * p.hbar / (8 * std::pow(p.omega, 4)) -
        21 * p.quartic * p.quartic * std::pow(p.hbar, 3) /
            (128 * std::pow(p.omega, 5));
    const long double expectedMean2 =
        31 * p.cubic * p.quartic * p.hbar * p.hbar / (8 * std::pow(p.omega, 6));
    const long double expectedVariance2 =
        13 * p.cubic * p.cubic * p.hbar * p.hbar / (4 * std::pow(p.omega, 6)) +
        105 * p.quartic * p.quartic * std::pow(p.hbar, 3) /
            (128 * std::pow(p.omega, 7));
    require(std::abs(e2 - expectedE2) < 1e-8L * std::abs(expectedE2),
            "Independent bulk second-order energy coefficient failed");
    require(std::abs(moments.meanSecond - expectedMean2) <
                1e-8L * std::abs(expectedMean2),
            "Independent second-order mean coefficient failed");
    require(std::abs(moments.varianceSecond - expectedVariance2) <
                1e-8L * std::abs(expectedVariance2),
            "Independent second-order variance coefficient failed");
    json result;
    result["energy_first"] = double(bulk.first.referenceDurationDerivative);
    result["energy_second"] = double(e2);
    result["energy_second_exact"] = double(expectedE2);
    result["energy_second_absolute_error"] = double(std::abs(e2 - expectedE2));
    result["mean_first"] = double(moments.meanFirst);
    result["mean_second"] = double(moments.meanSecond);
    result["mean_second_exact"] = double(expectedMean2);
    result["mean_second_absolute_error"] =
        double(std::abs(moments.meanSecond - expectedMean2));
    result["variance_zero"] = double(moments.varianceZero);
    result["variance_first"] = double(moments.varianceFirst);
    result["variance_second"] = double(moments.varianceSecond);
    result["variance_second_exact"] = double(expectedVariance2);
    result["variance_second_absolute_error"] =
        double(std::abs(moments.varianceSecond - expectedVariance2));
    result["first_duration_error_estimate"] =
        double(bulk.first.durationErrorEstimate);
    result["second_duration_error_estimate"] =
        double(bulk.second.durationErrorEstimate);
    result["gaussian_contractions"] = moments.contractions;
    return result;
}
json endpointComparison(double epsilon, const Parameters& p,
                        const Reference& coarse, const Reference& fine,
                        const std::vector<double>& sites,
                        const std::vector<Cumulants>& values)
{
    require(sites.size() == values.size() && !sites.empty(),
            "Endpoint cumulant cache dimensions differ");
    long double squaredFirst = 0;
    long double squaredSecond = 0;
    double basisDifference = 0;
    json points = json::array();
    for (std::size_t i = 0; i < sites.size(); ++i) {
        const double x = sites[i];
        const double reference64 = groundActionJet(coarse, x, p)[0];
        const double reference96 = groundActionJet(fine, x, p)[0];
        const long double first = .5L * p.omega * x * x +
                                  epsilon * values[i].first.excessFirstCumulant;
        const long double second =
            first - epsilon * epsilon * values[i].second.excessSecondCumulant /
                        (2 * p.hbar);
        squaredFirst += (first - reference96) * (first - reference96);
        squaredSecond += (second - reference96) * (second - reference96);
        basisDifference =
            std::max(basisDifference, std::abs(reference64 - reference96));
        json point;
        point["x"] = x;
        point["reference64"] = reference64;
        point["reference96"] = reference96;
        point["first_order_action"] = double(first);
        point["second_order_action"] = double(second);
        point["first_order_absolute_error"] =
            double(std::abs(first - reference96));
        point["second_order_absolute_error"] =
            double(std::abs(second - reference96));
        point["kappa1_excess"] = double(values[i].first.excessFirstCumulant);
        point["kappa2_excess"] = double(values[i].second.excessSecondCumulant);
        point["kappa1_error_estimate"] =
            double(values[i].first.excessErrorEstimate);
        point["kappa2_error_estimate"] =
            double(values[i].second.excessErrorEstimate);
        points.push_back(std::move(point));
    }
    json result;
    result["action_error"] = double(std::sqrt(squaredSecond / sites.size()));
    result["first_order_action_error"] =
        double(std::sqrt(squaredFirst / sites.size()));
    result["basis_action_difference"] = basisDifference;
    result["endpoints"] = std::move(points);
    return result;
}
json compareEpsilon(double epsilon, const Parameters& p, const Cumulants& bulk,
                    const MomentExpansion& moments,
                    const std::vector<double>& sites,
                    const std::vector<Cumulants>& values)
{
    const auto coarse = diagonalize(64, epsilon, p);
    const auto fine = diagonalize(96, epsilon, p);
    json result = endpointComparison(epsilon, p, coarse, fine, sites, values);
    const long double energyFirst =
        p.hbar * p.omega / 2 + epsilon * bulk.first.referenceDurationDerivative;
    const long double energySecond =
        energyFirst - epsilon * epsilon *
                          bulk.second.referenceDurationDerivative /
                          (2 * p.hbar);
    const long double meanFirst = epsilon * moments.meanFirst;
    const long double meanSecond =
        meanFirst + epsilon * epsilon * moments.meanSecond;
    const long double varianceFirst =
        moments.varianceZero + epsilon * moments.varianceFirst;
    const long double varianceSecond =
        varianceFirst + epsilon * epsilon * moments.varianceSecond;
    double basisDifference = result.at("basis_action_difference").get<double>();
    basisDifference =
        std::max(basisDifference, std::abs(coarse.energy - fine.energy));
    basisDifference =
        std::max(basisDifference, std::abs(coarse.mean - fine.mean));
    basisDifference =
        std::max(basisDifference, std::abs(coarse.variance - fine.variance));
    require(basisDifference < 1e-9,
            "Independent 64/96 Ritz basis comparison failed");
    result["epsilon"] = epsilon;
    result["basis_difference"] = basisDifference;
    result["reference_energy64"] = coarse.energy;
    result["reference_energy96"] = fine.energy;
    result["reference_mean64"] = coarse.mean;
    result["reference_mean96"] = fine.mean;
    result["reference_variance64"] = coarse.variance;
    result["reference_variance96"] = fine.variance;
    result["first_order_energy"] = double(energyFirst);
    result["second_order_energy"] = double(energySecond);
    result["first_order_mean"] = double(meanFirst);
    result["second_order_mean"] = double(meanSecond);
    result["first_order_variance"] = double(varianceFirst);
    result["second_order_variance"] = double(varianceSecond);
    result["energy_error"] = double(std::abs(energySecond - fine.energy));
    result["mean_error"] = double(std::abs(meanSecond - fine.mean));
    result["variance_error"] = double(std::abs(varianceSecond - fine.variance));
    result["first_order_energy_error"] =
        double(std::abs(energyFirst - fine.energy));
    result["first_order_mean_error"] = double(std::abs(meanFirst - fine.mean));
    result["first_order_variance_error"] =
        double(std::abs(varianceFirst - fine.variance));
    return result;
}
json observedOrders(const json& rows)
{
    require(rows.size() == 5, "Five epsilon comparisons required");
    std::vector<std::string> fields;
    fields.emplace_back("action_error");
    fields.emplace_back("energy_error");
    fields.emplace_back("mean_error");
    fields.emplace_back("variance_error");
    json result = json::array();
    for (const auto& field: fields) {
        for (std::size_t i = 3; i < 5; ++i) {
            const double previous = rows[i - 1].at(field).get<double>();
            const double current = rows[i].at(field).get<double>();
            require(previous > 1e-13 && current > 1e-13,
                    "Convergence order is too close to roundoff: " + field);
            const double order = std::log(previous / current) / std::log(2.);
            require(order >= 2.65 && order <= 3.25,
                    "Second-order approximation lacks cubic spectral error: " +
                        field);
            const double first =
                rows[i].at("first_order_" + field).get<double>();
            require(current < first,
                    "Second cumulant does not improve the first-order "
                    "approximation: " +
                        field);
            json record;
            record["quantity"] = field;
            record["epsilon"] = rows[i].at("epsilon");
            record["order"] = order;
            record["improvement_factor"] = first / current;
            result.push_back(std::move(record));
        }
    }
    return result;
}
json linearFallbackCase(const Parameters& p, long double duration)
{
    const long double coupling = .37L;
    const long double omega = p.omega;
    const Vector frequency = Vector::Constant(1, p.omega);
    const Vector left = Vector::Constant(1, .7);
    const Vector right = Vector::Constant(1, -.25);
    std::vector<quantumbridge::PolynomialTerm> terms(1);
    terms[0].coefficient = coupling;
    terms[0].powers.assign(1, 1);
    quantumbridge::BridgeResidualOptions options;
    options.absoluteTolerance = 1e-13L;
    options.relativeTolerance = 1e-13L;
    options.forceQuadrature = true;
    const auto value = quantumbridge::integrateQuantumBridgeSecondCumulant(
        frequency, p.hbar, duration, left, right, terms, options);
    require(
        value.integrationConverged && !value.analytic,
        "Forced linear fallback did not resolve numerically: " + value.failure);
    const long double tangent = std::tanh(omega * duration / 2);
    const long double scale = p.hbar * coupling * coupling / (omega * omega);
    const long double exact = scale * (duration - 2 * tangent / omega);
    const long double exactDerivative = scale * tangent * tangent;
    const long double tolerance = 1e-13L + 1e-10L * std::abs(exact);
    const long double derivativeTolerance =
        1e-13L + 1e-10L * std::abs(exactDerivative);
    require(std::abs(value.secondCumulant - exact) < tolerance,
            "Linear Green-function cumulant identity failed");
    require(std::abs(value.referenceSecondCumulant - exact) < tolerance,
            "Linear reference Green-function cumulant identity failed");
    require(std::abs(value.excessSecondCumulant) < 1e-13L,
            "Linear cumulant has nonzero endpoint excess");
    require(std::abs(value.durationDerivative - exactDerivative) <
                derivativeTolerance,
            "Linear Green-function duration derivative failed");
    require(std::abs(value.referenceDurationDerivative - exactDerivative) <
                derivativeTolerance,
            "Linear reference duration derivative failed");
    require(std::abs(value.excessDurationDerivative) < 1e-13L,
            "Linear duration derivative has nonzero endpoint excess");
    json result;
    result["duration"] = double(duration);
    result["coupling"] = double(coupling);
    result["analytic"] = value.analytic;
    result["integration_converged"] = value.integrationConverged;
    result["exact_second_cumulant"] = double(exact);
    result["second_cumulant"] = double(value.secondCumulant);
    result["reference_second_cumulant"] = double(value.referenceSecondCumulant);
    result["excess_second_cumulant"] = double(value.excessSecondCumulant);
    result["exact_duration_derivative"] = double(exactDerivative);
    result["duration_derivative"] = double(value.durationDerivative);
    result["reference_duration_derivative"] =
        double(value.referenceDurationDerivative);
    result["excess_duration_derivative"] =
        double(value.excessDurationDerivative);
    result["second_absolute_error"] =
        double(std::abs(value.secondCumulant - exact));
    result["duration_absolute_error"] =
        double(std::abs(value.durationDerivative - exactDerivative));
    result["second_error_estimate"] = double(value.secondCumulantErrorEstimate);
    result["duration_error_estimate"] = double(value.durationErrorEstimate);
    result["higher_cumulants_exactly_zero"] = true;
    return result;
}
json polynomialFallbackCheck(const Parameters& p)
{
    const Vector frequency = Vector::Constant(1, p.omega);
    const Vector left = Vector::Constant(1, .7);
    const Vector right = Vector::Constant(1, -.25);
    const long double duration = 4.L / p.omega;
    std::vector<quantumbridge::PolynomialTerm> terms(2);
    terms[0].coefficient = p.cubic;
    terms[0].powers.assign(1, 3);
    terms[1].coefficient = .25L * p.quartic;
    terms[1].powers.assign(1, 4);
    quantumbridge::BridgeResidualOptions options;
    options.absoluteTolerance = 1e-13L;
    options.relativeTolerance = 1e-13L;
    const auto analytic = quantumbridge::integrateQuantumBridgeSecondCumulant(
        frequency, p.hbar, duration, left, right, terms, options);
    options.forceQuadrature = true;
    const auto numerical = quantumbridge::integrateQuantumBridgeSecondCumulant(
        frequency, p.hbar, duration, left, right, terms, options);
    require(analytic.integrationConverged && analytic.analytic,
            "Polynomial analytic comparison did not resolve");
    require(
        numerical.integrationConverged && !numerical.analytic,
        "Polynomial forced quadrature did not resolve: " + numerical.failure);
    std::array<long double, 6> a;
    std::array<long double, 6> b;
    a[0] = analytic.secondCumulant;
    a[1] = analytic.referenceSecondCumulant;
    a[2] = analytic.excessSecondCumulant;
    a[3] = analytic.durationDerivative;
    a[4] = analytic.referenceDurationDerivative;
    a[5] = analytic.excessDurationDerivative;
    b[0] = numerical.secondCumulant;
    b[1] = numerical.referenceSecondCumulant;
    b[2] = numerical.excessSecondCumulant;
    b[3] = numerical.durationDerivative;
    b[4] = numerical.referenceDurationDerivative;
    b[5] = numerical.excessDurationDerivative;
    json components = json::array();
    for (std::size_t i = 0; i < a.size(); ++i) {
        const long double error = std::abs(a[i] - b[i]);
        const long double scale = std::max(std::abs(a[i]), std::abs(b[i]));
        require(
            error < 1e-13L + 1e-9L * scale,
            "Forced polynomial quadrature disagrees with the analytic result");
        json component;
        component["index"] = i;
        component["analytic"] = double(a[i]);
        component["numerical"] = double(b[i]);
        component["absolute_error"] = double(error);
        component["relative_error"] = double(error / std::max(scale, 1e-30L));
        components.push_back(std::move(component));
    }
    json result;
    result["component_order"] =
        "second,reference,excess,duration,reference_duration,excess_duration";
    result["duration"] = double(duration);
    result["components"] = std::move(components);
    return result;
}
}  // namespace
int main()
{
    json report;
    report["rate_claim"] = false;
    report["checks_passed"] = false;
    try {
        const Parameters p;
        const long double duration = 24.L / p.omega;
        report["hbar"] = p.hbar;
        report["omega"] = p.omega;
        report["cubic_coefficient"] = p.cubic;
        report["quartic_parameter"] = p.quartic;
        report["potential_convention"] =
            "omega^2*x^2/2+epsilon*(cubic*x^3+quartic*x^4/4)";
        report["duration"] = double(duration);
        report["reference_basis_small"] = 64;
        report["reference_basis_large"] = 96;
        report["endpoint_moment_hermite_nodes"] = 12;
        report["density_expansion_order"] = 2;
        report["global_second_order_action_exponentiated"] = false;
        report["semigroup_duration"] = 4. / p.omega;
        report["semigroup_left"] = .7;
        report["semigroup_right"] = -.25;
        report["linear_fallback_short"] = linearFallbackCase(p, .12L);
        report["linear_fallback_moderate"] =
            linearFallbackCase(p, 4.L / p.omega);
        report["linear_fallback_extreme_duration"] =
            linearFallbackCase(p, 1e12L);
        report["forced_quadrature_comparison"] = polynomialFallbackCheck(p);
        report["semigroup"] = semigroupCheck(p);
        const auto bulk = cumulants(p, duration, 0., 0.);
        const auto moments = momentExpansion(p, duration);
        report["coefficients"] = coefficientChecks(p, bulk, moments);
        std::vector<double> sites;
        std::vector<Cumulants> endpoints;
        for (int i = 1; i <= 3; ++i) {
            const double x = .5 * i * std::sqrt(p.hbar / p.omega);
            sites.push_back(-x);
            endpoints.push_back(cumulants(p, duration, 0., -x));
            sites.push_back(x);
            endpoints.push_back(cumulants(p, duration, 0., x));
        }
        json rows = json::array();
        for (int i = 0; i < 5; ++i)
            rows.push_back(compareEpsilon(std::ldexp(.08, -i), p, bulk, moments,
                                          sites, endpoints));
        report["comparisons"] = rows;
        report["orders"] = observedOrders(rows);
        report["checks_passed"] = true;
    } catch (const std::exception& error) {
        report["failure"] = error.what();
    }
    std::puts(report.dump(2).c_str());
    return report.at("checks_passed").get<bool>() ? 0 : 1;
}
