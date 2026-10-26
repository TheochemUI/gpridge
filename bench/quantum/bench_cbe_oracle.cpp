// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <chrono>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

#include "ReadconMolecules.h"
#include "gpr/potentials/CbeMethaneOracle.h"
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main(int argc, char** argv)
{
    try {
        if (argc != 6)
            throw std::invalid_argument(
                "Expected CBE-library readcon-library geometry coordinate-unit "
                "output.json");
        const std::string unit = argv[4];
        if (unit != "angstrom" && unit != "bohr")
            throw std::invalid_argument(
                "Explicit angstrom or bohr coordinates required");
        auto frames = gpr::quantum::bench::readMolecules(
            argv[2], argv[3], unit == "angstrom" ? 1 / .529177210903 : 1.);
        gpr::potentials::CbeMethaneOracle oracle(argv[1]);
        nlohmann::json report{
            {"surface", "Corchado-Bravo-Espinosa-Garcia 2009"},
            {"energy_units", "Hartree"},
            {"coordinate_units", "Bohr"},
            {"native_rate_computed", false},
            {"points", nlohmann::json::array()}};
        const auto started = std::chrono::steady_clock::now();
        for (const auto& frame: frames) {
            if (frame.numbers != std::vector<int>{1, 6, 1, 1, 1, 1})
                throw std::invalid_argument("CBE requires H,C,H,H,H,H order");
            const auto measured = oracle.evaluate(frame.positions);
            double gradientError = 0;
            for (int k = 0; k < 18; ++k) {
                V plus = frame.positions, minus = plus;
                plus[k] += 2e-5;
                minus[k] -= 2e-5;
                gradientError = std::max(
                    gradientError,
                    std::abs((oracle.energy(plus) - oracle.energy(minus)) /
                                 4e-5 -
                             measured.gradient[k]));
            }
            V shifted = frame.positions;
            for (int atom = 0; atom < 6; ++atom)
                shifted.segment<3>(3 * atom) += Eigen::Vector3d(.3, -.2, .1);
            const double translationError =
                std::abs(oracle.energy(shifted) - measured.energy);
            M hessian(18, 18);
            for (int k = 0; k < 18; ++k) {
                V plus = frame.positions, minus = plus;
                plus[k] += 1e-3;
                minus[k] -= 1e-3;
                hessian.col(k) = (oracle.evaluate(plus).gradient -
                                  oracle.evaluate(minus).gradient) /
                                 .002;
            }
            const double asymmetry =
                (hessian - hessian.transpose()).cwiseAbs().maxCoeff();
            const auto symmetric = M(.5 * (hessian + hessian.transpose()));
            Eigen::SelfAdjointEigenSolver<M> spectrum(symmetric);
            if (gradientError > 1e-7 || translationError > 1e-10 ||
                asymmetry > 1e-4 || spectrum.info() != Eigen::Success)
                throw std::runtime_error(
                    "Native CBE derivative or invariance check failed");
            report["points"].push_back(
                {{"energy", measured.energy},
                 {"gradient_norm", measured.gradient.norm()},
                 {"gradient_maximum_step_comparison_error", gradientError},
                 {"translation_energy_error", translationError},
                 {"Hessian_maximum_asymmetry", asymmetry},
                 {"Hessian_eigenvalues",
                  std::vector<double>(spectrum.eigenvalues().data(),
                                      spectrum.eigenvalues().data() + 18)}});
        }
        report["energy_calls"] = oracle.energyCalls();
        report["gradient_calls"] = oracle.gradientCalls();
        report["seconds"] = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - started)
                                .count();
        std::ofstream output(argv[5]);
        output << report.dump(2) << '\n';
        if (!output) throw std::runtime_error("Cannot write CBE evidence");
        std::cout << report.dump(2) << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
