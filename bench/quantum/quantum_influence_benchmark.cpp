// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/quantum/QuantumBridgeResidual.h"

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
double phi(double x, const Parameters& p)
{
    return p.cubic *
               (x * x * x / (3. * p.omega) + p.hbar * x / (p.omega * p.omega)) +
           p.quartic * (std::pow(x, 4) / (16. * p.omega) +
                        3. * p.hbar * x * x / (16. * p.omega * p.omega));
}
double phiFirst(double x, const Parameters& p)
{
    return p.cubic * (x * x / p.omega + p.hbar / (p.omega * p.omega)) +
           p.quartic * (x * x * x / (4. * p.omega) +
                        3. * p.hbar * x / (8. * p.omega * p.omega));
}
double phiSecond(double x, const Parameters& p)
{
    return 2. * p.cubic * x / p.omega +
           p.quartic * (3. * x * x / (4. * p.omega) +
                        3. * p.hbar / (8. * p.omega * p.omega));
}
double rms(const std::vector<double>& values)
{
    double sum = 0.;
    for (double value: values)
        sum += value * value;
    return std::sqrt(sum / double(values.size()));
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        require(argc == 1 || argc == 2,
                "Usage: native_quantum_influence_benchmark [NEW_OUTPUT.json]");
        const Parameters p;
        require(p.hbar > 0. && p.omega > 0. && p.quartic > 0.,
                "A positive stable oscillator reference is required");
        const Vector frequencies = Vector::Constant(1, p.omega);
        const Vector origin = Vector::Zero(1);
        const std::vector<quantumbridge::PolynomialTerm> terms{
            {p.cubic, {3}}, {.25L * p.quartic, {4}}};
        quantumbridge::BridgeResidualOptions options;
        options.absoluteTolerance = 1e-13L;
        options.relativeTolerance = 1e-13L;
        const double duration = 24. / p.omega;
        const auto bulk = quantumbridge::integrateQuantumBridgeResidual(
            frequencies, p.hbar, duration, origin, origin, terms, options);
        require(bulk.integrationConverged,
                "The proposed bridge bulk integration is unresolved");
        const auto moments = quantumbridge::firstOrderGroundStateMoments(
            frequencies, p.hbar, terms);
        require(moments.meanCorrection.size() == 1 &&
                    moments.referenceCovariance.rows() == 1 &&
                    moments.referenceCovariance.cols() == 1 &&
                    moments.covarianceCorrection.rows() == 1 &&
                    moments.covarianceCorrection.cols() == 1,
                "The proposed moment correction has the wrong dimension");
        const double energyCorrection =
            3. * p.quartic * p.hbar * p.hbar / (16. * p.omega * p.omega);
        const double meanCorrection =
            -3. * p.cubic * p.hbar / (2. * std::pow(p.omega, 3));
        const double varianceCorrection =
            -3. * p.quartic * p.hbar * p.hbar / (8. * std::pow(p.omega, 4));
        const double referenceVariance = p.hbar / (2. * p.omega);
        require(std::abs(double(bulk.referenceDurationDerivative) -
                         energyCorrection) < 1e-9 &&
                    std::abs(double(bulk.excessDurationDerivative)) < 1e-11,
                "Reference bulk energy or normalized time cancellation fails");
        require(
            std::abs(moments.referenceCovariance(0, 0) - referenceVariance) <
                    1e-12 &&
                std::abs(moments.meanCorrection[0] - meanCorrection) < 1e-12 &&
                std::abs(moments.covarianceCorrection(0, 0) -
                         varianceCorrection) < 1e-12,
            "Physical first-order ground moments disagree with Schrodinger "
            "theory");

        const double length = std::sqrt(p.hbar / p.omega);
        std::array<double, 6> sites;
        sites[0] = -1.5 * length;
        sites[1] = -length;
        sites[2] = -.5 * length;
        sites[3] = .5 * length;
        sites[4] = length;
        sites[5] = 1.5 * length;
        std::vector<std::array<double, 3>> bridgeJets;
        double maximumExcessTimeDerivative = 0.;
        for (double x: sites) {
            const Vector left = Vector::Constant(1, x);
            const auto result = quantumbridge::integrateQuantumBridgeResidual(
                frequencies, p.hbar, duration, left, origin, terms, options);
            require(result.integrationConverged &&
                        result.endpointGradient.size() == 2 &&
                        result.endpointHessian.rows() == 2 &&
                        result.endpointHessian.cols() == 2,
                    "The proposed endpoint bridge integration is unresolved");
            require(std::abs(double(result.excessFirstCumulant) -
                             (phi(x, p) - phi(0., p))) < 1e-9 &&
                        std::abs(result.endpointGradient[0] - phiFirst(x, p)) <
                            1e-9 &&
                        std::abs(result.endpointHessian(0, 0) -
                                 phiSecond(x, p)) < 1e-9,
                    "Normalized cubic/quartic quantum-tail action derivatives "
                    "fail");
            maximumExcessTimeDerivative =
                std::max(maximumExcessTimeDerivative,
                         std::abs(double(result.excessDurationDerivative)));
            std::array<double, 3> jet;
            jet[0] = double(result.excessFirstCumulant);
            jet[1] = result.endpointGradient[0];
            jet[2] = result.endpointHessian(0, 0);
            bridgeJets.push_back(jet);
        }
        require(
            maximumExcessTimeDerivative < 1e-8,
            "The normalized endpoint action retains a bulk time derivative");

        std::array<double, 5> epsilons;
        epsilons[0] = .08;
        epsilons[1] = .04;
        epsilons[2] = .02;
        epsilons[3] = .01;
        epsilons[4] = .005;
        std::array<std::string, 6> names;
        names[0] = "energy";
        names[1] = "mean";
        names[2] = "variance";
        names[3] = "ground_action_rms";
        names[4] = "ground_action_gradient_rms";
        names[5] = "ground_action_hessian_rms";
        std::vector<std::array<double, 6>> errors;
        json rows = json::array();
        double maximumBasisDifference = 0.;
        for (double epsilon: epsilons) {
            const auto coarse = diagonalize(64, epsilon, p);
            const auto exact = diagonalize(96, epsilon, p);
            double basisDifference = std::abs(coarse.energy - exact.energy);
            basisDifference =
                std::max(basisDifference, std::abs(coarse.mean - exact.mean));
            basisDifference = std::max(
                basisDifference, std::abs(coarse.variance - exact.variance));
            std::vector<double> actionErrors, gradientErrors, hessianErrors;
            json actionSites = json::array();
            for (std::size_t j = 0; j < sites.size(); ++j) {
                const auto reference = groundActionJet(exact, sites[j], p);
                const auto smaller = groundActionJet(coarse, sites[j], p);
                for (std::size_t component = 0; component < 3; ++component)
                    basisDifference = std::max(
                        basisDifference,
                        std::abs(reference[component] - smaller[component]));
                std::array<double, 3> predicted;
                predicted[0] = .5 * p.omega * sites[j] * sites[j] +
                               epsilon * bridgeJets[j][0];
                predicted[1] = p.omega * sites[j] + epsilon * bridgeJets[j][1];
                predicted[2] = p.omega + epsilon * bridgeJets[j][2];
                actionErrors.push_back(predicted[0] - reference[0]);
                gradientErrors.push_back(predicted[1] - reference[1]);
                hessianErrors.push_back(predicted[2] - reference[2]);
                json site = json::object();
                site["x"] = sites[j];
                site["reference_action_jet"] = reference;
                site["first_order_action_jet"] = predicted;
                actionSites.push_back(site);
            }
            require(basisDifference < 1e-9,
                    "Independent 64/96 oscillator basis convergence fails");
            maximumBasisDifference =
                std::max(maximumBasisDifference, basisDifference);
            const double predictedEnergy =
                .5 * p.hbar * p.omega +
                epsilon * double(bulk.referenceDurationDerivative);
            const double predictedMean = epsilon * moments.meanCorrection[0];
            const double predictedVariance =
                moments.referenceCovariance(0, 0) +
                epsilon * moments.covarianceCorrection(0, 0);
            std::array<double, 6> row;
            row[0] = std::abs(predictedEnergy - exact.energy);
            row[1] = std::abs(predictedMean - exact.mean);
            row[2] = std::abs(predictedVariance - exact.variance);
            row[3] = rms(actionErrors);
            row[4] = rms(gradientErrors);
            row[5] = rms(hessianErrors);
            errors.push_back(row);
            json errorValues = json::object();
            for (std::size_t j = 0; j < names.size(); ++j)
                errorValues[names[j]] = row[j];
            json record = json::object();
            record["epsilon"] = epsilon;
            record["reference"]["energy"] = exact.energy;
            record["reference"]["mean"] = exact.mean;
            record["reference"]["variance"] = exact.variance;
            record["first_order"]["energy"] = predictedEnergy;
            record["first_order"]["mean"] = predictedMean;
            record["first_order"]["variance"] = predictedVariance;
            record["absolute_errors"] = errorValues;
            record["basis_64_96_maximum_difference"] = basisDifference;
            record["ground_action_sites"] = actionSites;
            rows.push_back(record);
        }
        json orders = json::array();
        for (std::size_t i = errors.size() - 2; i < errors.size(); ++i) {
            json order = json::object();
            order["epsilon_coarse"] = epsilons[i - 1];
            order["epsilon_fine"] = epsilons[i];
            for (std::size_t j = 0; j < names.size(); ++j) {
                require(errors[i - 1][j] > 1e-13 && errors[i][j] > 1e-13,
                        "A claimed perturbation order is below the reference "
                        "resolution");
                const double value = std::log(errors[i - 1][j] / errors[i][j]) /
                                     std::log(epsilons[i - 1] / epsilons[i]);
                order[names[j]] = value;
                require(
                    value > 1.75 && value < 2.25,
                    "First-order error does not approach quadratic order for " +
                        names[j]);
            }
            orders.push_back(order);
        }
        json output = json::object();
        output["verification_passed"] = true;
        output["model"] = "one-dimensional cubic/quartic oscillator";
        output["native_electronic_structure_calls"] = 0;
        output["parameters"]["hbar"] = p.hbar;
        output["parameters"]["omega"] = p.omega;
        output["parameters"]["g3"] = p.cubic;
        output["parameters"]["g4"] = p.quartic;
        output["hamiltonian"] =
            "-hbar^2*d2/2+omega^2*x^2/2+epsilon*(g3*x^3+g4*x^4/4)";
        output["reference"] = "independent Rayleigh-Ritz oscillator projection";
        output["basis_sizes"] = json::array();
        output["basis_sizes"].push_back(64);
        output["basis_sizes"].push_back(96);
        output["basis_maximum_difference"] = maximumBasisDifference;
        output["bridge_duration"] = duration;
        output["kernel_normalization"] = "K(x,0;T)/K(0,0;T)";
        output["ground_action"] = "-hbar*log(psi(x)/psi(0))";
        output["physical_moments"] = "normalized ground-state density";
        output["bulk_first_order_energy"] = energyCorrection;
        output["maximum_normalized_action_time_derivative"] =
            maximumExcessTimeDerivative;
        output["results"] = rows;
        output["observed_error_orders"] = orders;
        output["rate_claim"] = false;
        output["scope"] =
            "first-order open-kernel and ground-state verification";
        if (argc == 2) {
            require(!std::filesystem::exists(argv[1]),
                    "The output path must be new");
            std::ofstream stream(argv[1]);
            require(bool(stream), "Cannot create the benchmark output");
            stream << output.dump(2) << '\n';
            require(bool(stream), "Cannot write the benchmark output");
        } else {
            std::cout << output.dump(2) << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
