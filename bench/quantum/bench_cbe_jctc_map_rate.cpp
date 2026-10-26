// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

#include "MolecularStationarity.h"
#include "gpr/potentials/CbeMethaneOracle.h"
#include "gpr/quantum/MolecularBlockRate.h"

namespace {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
using Json = nlohmann::json;
using namespace gpr::quantum;

void require(bool condition, const char* message)
{
    if (!condition) throw std::invalid_argument(message);
}

std::vector<V> loadPositions(const Json& ring)
{
    std::vector<V> positions;
    const auto& rows = ring.at("positions_bohr");
    positions.reserve(rows.size());
    for (const auto& row: rows) {
        const auto values = row.get<std::vector<double>>();
        require(values.size() == 18,
                "CBE ring frame must contain six Cartesian atoms");
        positions.emplace_back(Eigen::Map<const V>(values.data(), 18));
    }
    require(positions.size() >= 8 && positions.size() % 2 == 0,
            "Even full molecular ring with at least eight beads required");
    return positions;
}

double actionRelativeToSaddle(const std::vector<V>& positions,
                              const std::vector<double>& energies,
                              const V& masses, double beta, double saddleEnergy)
{
    const std::size_t n = positions.size();
    if (energies.size() != n || masses.size() != 18 || !(beta > 0) ||
        !std::isfinite(beta))
        throw std::invalid_argument(
            "Matching ring action inputs and finite period required");
    const double h = beta / double(n);
    const V roots = masses.array().sqrt();
    double action = 0.;
    for (std::size_t bead = 0; bead < n; ++bead) {
        const std::size_t next = (bead + 1) % n;
        const V displacement =
            roots.cwiseProduct(positions[next] - positions[bead]);
        action += h * (energies[bead] - saddleEnergy) +
                  displacement.squaredNorm() / (2 * h);
    }
    if (!std::isfinite(action))
        throw std::runtime_error("JCTC MAP ring action is nonfinite");
    return action;
}

double publishedKappa(double temperature, std::size_t beads)
{
    if (std::abs(temperature - 150.) < 0.1) {
        if (beads == 40) return 4.63e5;
        if (beads == 160) return 9.54e4;
        if (beads == 320) return 8.82e4;
    }
    if (std::abs(temperature - 300.) < 0.1) {
        if (beads == 40) return 11.80;
        if (beads == 160) return 10.01;
        if (beads == 320) return 9.93;
    }
    return 0.;
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        require(argc >= 5 && argc <= 6,
                "Expected CBE-library jctc-map-rate-ring.json benchmark.json "
                "output.json [Hessian-step-bohr]");
        std::ifstream ringFile(argv[2]), benchmarkFile(argv[3]);
        require(static_cast<bool>(ringFile) && static_cast<bool>(benchmarkFile),
                "Cannot open JCTC MAP ring or benchmark metadata");
        const Json ring = Json::parse(ringFile),
                   benchmark = Json::parse(benchmarkFile);
        const std::vector<V> positions = loadPositions(ring);
        const auto massValues =
            benchmark.at("masses_electron").get<std::vector<double>>();
        require(massValues.size() == 18,
                "CBE mass vector must contain six isotropic masses");
        const V masses = Eigen::Map<const V>(massValues.data(), 18);
        const double kb = benchmark.at("boltzmann_Ha_per_K").get<double>();
        const double temperature = ring.at("temperature_K").get<double>();
        const double beta = 1. / (kb * temperature);
        const double hessianStep = argc == 6 ? std::stod(argv[5]) : .01;
        require(temperature > 0 && std::isfinite(temperature) && beta > 0 &&
                    hessianStep > 0 && std::isfinite(hessianStep),
                "Positive finite JCTC temperature and Hessian step required");

        gpr::potentials::CbeMethaneOracle oracle(argv[1]);
        PathPotential potential;
        potential.evaluate = [&](const V& x) { return oracle.evaluate(x); };
        const auto saddleGuess = std::max_element(
            positions.begin(), positions.end(),
            [&](const V& left, const V& right) {
                return oracle.energy(left) < oracle.energy(right);
            });
        const auto saddle = gpr::quantum::bench::refineMolecularStationaryPoint(
            *saddleGuess, masses, potential);
        require(saddle.converged,
                "Native CBE saddle refinement did not converge");
        require((saddle.internalEigenvalues.array() < 0).count() == 1,
                "Native CBE saddle does not have index one");

        std::vector<double> energies;
        energies.reserve(positions.size());
        for (const auto& x: positions)
            energies.push_back(oracle.energy(x));
        const double action = actionRelativeToSaddle(
            positions, energies, masses, beta, saddle.energy);
        std::vector<M> hessians;
        hessians.reserve(positions.size());
        for (const auto& x: positions)
            hessians.push_back(gpr::quantum::bench::nativeForceHessian(
                x, potential, hessianStep));
        const auto fluctuations =
            molecularBlockFluctuations(positions, masses, hessians, beta, 1.);
        const double saddleInertia =
            molecularLogInertiaDeterminant(saddle.x, masses);
        const double logKappa = molecularBlockLogTunnelingFactor(
            fluctuations, saddle.internalEigenvalues, saddleInertia, action,
            beta, 1.);
        const double kappa = std::exp(logKappa);
        require(kappa > 0 && std::isfinite(kappa),
                "Native JCTC MAP tunnelling factor is nonfinite");
        const double reference = publishedKappa(temperature, positions.size());
        Json result{
            {"method",
             "native CBE Hessians on the JCTC constrained-dynamics MAP ring"},
            {"converged", true},
            {"temperature_K", temperature},
            {"beads", positions.size()},
            {"period_atomic_units", beta},
            {"action_relative_to_saddle_over_hbar", action},
            {"native_saddle_energy_Ha", saddle.energy},
            {"native_saddle_gradient_norm_Ha_Bohr", saddle.gradient.norm()},
            {"native_saddle_internal_eigenvalues",
             std::vector<double>(saddle.internalEigenvalues.data(),
                                 saddle.internalEigenvalues.data() +
                                     saddle.internalEigenvalues.size())},
            {"native_physical_hessian_step_bohr", hessianStep},
            {"native_hessian_evaluations", hessians.size()},
            {"kappa", kappa},
            {"native_block_kappa", kappa},
            {"log_kappa", logKappa},
            {"nonphase_negative_modes",
             fluctuations.determinant.inertia.negative},
            {"phase_equation_residual", fluctuations.phaseEquationResidual},
            {"native_energy_calls", oracle.energyCalls()},
            {"native_gradient_calls", oracle.gradientCalls()},
            {"published_reference_kappa",
             reference == 0. ? nullptr : Json(reference)},
            {"relative_error_to_published",
             reference == 0. ? nullptr : Json(kappa / reference - 1.)}};
        std::ofstream output(argv[4]);
        output << result.dump(2) << '\n';
        require(static_cast<bool>(output),
                "Cannot retain native JCTC MAP rate");
        std::cout << result.dump(2) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
