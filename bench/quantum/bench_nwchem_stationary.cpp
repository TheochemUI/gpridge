// SPDX-License-Identifier: MIT
#include <chrono>
#include <iostream>
#include <nlohmann/json.hpp>

#include "MolecularStationarity.h"
#include "ReadconMolecules.h"
#include "gpr/potentials/NwchemGradientOracle.h"
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main(int argc, char** argv)
{
    try {
        if (argc != 8)
            throw std::invalid_argument(
                "Expected NWChem readcon geometry minimum|saddle none|d3 "
                "new-output-directory maximum-iterations");
        const std::string role = argv[4], dispersion = argv[5];
        if ((role != "minimum" && role != "saddle") ||
            (dispersion != "none" && dispersion != "d3"))
            throw std::invalid_argument(
                "Explicit reference role and dispersion required");
        const std::filesystem::path output = argv[6];
        if (!std::filesystem::create_directory(output))
            throw std::invalid_argument(
                "New native stationary reference directory required");
        const auto frames = gpr::quantum::bench::readMolecules(
            argv[2], argv[3], 1 / .529177210903);
        auto molecule =
            role == "minimum" ? frames.back() : frames[frames.size() / 2];
        if (role == "saddle" && frames.size() % 2 == 0) {
            const auto& left = frames[frames.size() / 2 - 1];
            if (left.numbers != molecule.numbers ||
                left.masses != molecule.masses)
                throw std::invalid_argument(
                    "Molecular trajectory identity changes");
            molecule.positions = .5 * (left.positions + molecule.positions);
        }
        std::vector<std::string> elements;
        for (int number: molecule.numbers) {
            if (number == 1)
                elements.emplace_back("H");
            else if (number == 6)
                elements.emplace_back("C");
            else if (number == 7)
                elements.emplace_back("N");
            else if (number == 8)
                elements.emplace_back("O");
            else
                throw std::invalid_argument(
                    "Unsupported native molecular species");
        }
        gpr::potentials::NwchemGradientOracle oracle(
            argv[1], output / "native", elements, dispersion == "d3");
        gpr::quantum::PathPotential potential;
        potential.evaluate = [&](const V& x) { return oracle.evaluate(x); };
        potential.hessian = [&](const V& x) { return oracle.hessian(x); };
        const V masses = 1822.888486209 * molecule.masses;
        const auto start = std::chrono::steady_clock::now();
        auto record =
            [&](const gpr::quantum::bench::MolecularStationaryPoint& point,
                const std::string& name) {
                nlohmann::json hessian = nlohmann::json::array();
                for (Eigen::Index r = 0; r < point.massHessian.rows(); ++r) {
                    nlohmann::json row = nlohmann::json::array();
                    for (Eigen::Index c = 0; c < point.massHessian.cols(); ++c)
                        row.push_back(point.massHessian(r, c));
                    hessian.push_back(row);
                }
                nlohmann::json report{
                    {"reference_role", role},
                    {"dispersion", dispersion},
                    {"functional", "B3LYP"},
                    {"basis", "6-31G* spherical"},
                    {"grid", "huge"},
                    {"charge", 0},
                    {"multiplicity", 1},
                    {"converged", point.converged},
                    {"failure", point.failure},
                    {"energy_Ha", point.energy},
                    {"gradient_norm_Ha_Bohr", point.gradient.norm()},
                    {"force_tolerance_Ha_Bohr", 1e-7},
                    {"positions_bohr",
                     std::vector<double>(point.x.data(),
                                         point.x.data() + point.x.size())},
                    {"atomic_numbers", molecule.numbers},
                    {"masses_electron",
                     std::vector<double>(masses.data(),
                                         masses.data() + masses.size())},
                    {"mass_hessian_atomic_units", hessian},
                    {"native_calls", oracle.calls()},
                    {"analytic_hessian_calls", oracle.hessianCalls()},
                    {"index", (point.internalEigenvalues.array() < 0).count()},
                    {"internal_mass_eigenvalues",
                     std::vector<double>(point.internalEigenvalues.data(),
                                         point.internalEigenvalues.data() +
                                             point.internalEigenvalues.size())},
                    {"iterations", point.iterations},
                    {"native_rate_computed", false},
                    {"seconds", std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - start)
                                    .count()}};
                if (point.converged &&
                    (point.internalEigenvalues.array() < 0).count() == 1)
                    report["crossover_K"] =
                        std::sqrt(-point.internalEigenvalues[0]) /
                        (2 * std::acos(-1.) * 3.166811563455557e-6);
                std::ofstream file(output / name);
                file << report.dump(2) << '\n';
                if (!file)
                    throw std::runtime_error(
                        "Cannot retain native stationary reference");
                return report;
            };
        const auto result = gpr::quantum::bench::refineMolecularStationaryPoint(
            molecule.positions, masses, potential, 1e-7, std::stoul(argv[7]),
            [&](const auto& point) { record(point, "checkpoint.json"); });
        const auto report = record(result, "stationary.json");
        std::cout << report.dump(2) << '\n';
        if (!result.converged) throw std::runtime_error(result.failure);
        if ((result.internalEigenvalues.array() < 0).count() !=
            (role == "saddle" ? 1 : 0))
            throw std::runtime_error(
                "Native reference has the wrong stationary index");
        molecule.positions = result.x;
        gpr::quantum::bench::writeIsolatedMoleculeCon(
            argv[2], output / "stationary.con", molecule, .529177210903);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
