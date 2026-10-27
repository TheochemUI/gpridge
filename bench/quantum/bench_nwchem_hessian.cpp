// SPDX-License-Identifier: MIT
#include <chrono>
#include <iostream>
#include <nlohmann/json.hpp>

#include "ReadconMolecules.h"
#include "gpr/potentials/NwchemGradientOracle.h"
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main(int argc, char** argv)
{
    try {
        if (argc != 7)
            throw std::invalid_argument(
                "Expected NWChem readcon geometry new-work-directory "
                "dispersion[none|d3] output.json");
        const std::string dispersion = argv[5];
        if (dispersion != "none" && dispersion != "d3")
            throw std::invalid_argument(
                "Explicit native dispersion selection required");
        const auto frames = gpr::quantum::bench::readMolecules(
            argv[2], argv[3], 1 / .529177210903);
        const auto& molecule = frames.at(0);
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
        gpr::potentials::NwchemGradientOracle oracle(argv[1], argv[4], elements,
                                                     dispersion == "d3");
        const auto start = std::chrono::steady_clock::now();
        const auto measured = oracle.evaluateWithHessian(molecule.positions);
        const auto& value = measured.first;
        const auto& hessian = measured.second;
        double hessianError = 0;
        nlohmann::json columns = nlohmann::json::array();
        const Eigen::Index d = molecule.positions.size();
        for (Eigen::Index column: {Eigen::Index(0), d / 2, d - 1}) {
            V plus = molecule.positions, minus = plus;
            plus[column] += 1e-3;
            minus[column] -= 1e-3;
            const auto a = oracle.evaluate(plus), b = oracle.evaluate(minus);
            const double error =
                ((a.gradient - b.gradient) / .002 - hessian.col(column))
                    .cwiseAbs()
                    .maxCoeff();
            hessianError = std::max(hessianError, error);
            columns.push_back(
                {{"column", column}, {"maximum_error_Ha_Bohr2", error}});
        }
        V plus = molecule.positions, minus = plus;
        plus[0] += 1e-4;
        minus[0] -= 1e-4;
        const auto a = oracle.evaluate(plus), b = oracle.evaluate(minus);
        const double gradientError =
            std::abs((a.energy - b.energy) / 2e-4 - value.gradient[0]);
        M translations = M::Zero(d, 3);
        for (Eigen::Index atom = 0; atom < d / 3; ++atom)
            translations.block<3, 3>(3 * atom, 0) = Eigen::Matrix3d::Identity();
        const double translationError =
            (hessian * translations).cwiseAbs().maxCoeff();
        nlohmann::json report{
            {"functional", "B3LYP"},
            {"basis", "6-31G* spherical"},
            {"grid", "huge"},
            {"dispersion", dispersion},
            {"energy_Ha", value.energy},
            {"gradient_source", "native full-precision task record"},
            {"hessian_source", "native analytic Cartesian Hessian"},
            {"native_calls", oracle.calls()},
            {"analytic_hessian_calls", oracle.hessianCalls()},
            {"gradient_energy_difference_error_Ha_Bohr", gradientError},
            {"hessian_force_difference_error_Ha_Bohr2", hessianError},
            {"translation_curvature_error_Ha_Bohr2", translationError},
            {"columns", columns},
            {"seconds", std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - start)
                            .count()},
            {"native_rate_computed", false}};
        std::ofstream output(argv[6]);
        output << report.dump(2) << '\n';
        if (!output)
            throw std::runtime_error("Cannot retain native Hessian evidence");
        std::cout << report.dump(2) << '\n';
        if (gradientError > 1e-7 || hessianError > 5e-5 ||
            translationError > 5e-5)
            throw std::runtime_error(
                "Native molecular gradient/Hessian verification failed");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
