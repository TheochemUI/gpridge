// SPDX-License-Identifier: MIT
#include <chrono>
#include <iostream>
#include <nlohmann/json.hpp>

#include "ReadconMolecules.h"
#include "gpr/potentials/NwchemGradientOracle.h"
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
                "Explicit NWChem dispersion selection required");
        auto frames = gpr::quantum::bench::readMolecules(argv[2], argv[3],
                                                         1 / .529177210903);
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
                    "Unsupported native benchmark species");
        }
        gpr::potentials::NwchemGradientOracle oracle(argv[1], argv[4], elements,
                                                     dispersion == "d3");
        const auto start = std::chrono::steady_clock::now();
        const auto value = oracle.evaluate(molecule.positions);
        const double h = 2e-4;
        auto plus = molecule.positions, minus = plus;
        plus[0] += h;
        minus[0] -= h;
        const auto a = oracle.evaluate(plus), b = oracle.evaluate(minus);
        const double derivativeError =
            std::abs((a.energy - b.energy) / (2 * h) - value.gradient[0]);
        if (derivativeError > 1e-5)
            throw std::runtime_error(
                "Native NWChem gradient disagrees with energy differences");
        nlohmann::json report{
            {"functional", "B3LYP"},
            {"basis", "6-31G* spherical"},
            {"grid", "huge"},
            {"dispersion", dispersion},
            {"energy_Ha", value.energy},
            {"gradient_norm_Ha_Bohr", value.gradient.norm()},
            {"native_gradient_step_error", derivativeError},
            {"native_calls", oracle.calls()},
            {"seconds", std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - start)
                            .count()},
            {"native_rate_computed", false}};
        std::ofstream output(argv[6]);
        output << report.dump(2) << '\n';
        if (!output)
            throw std::runtime_error("Cannot retain NWChem benchmark evidence");
        std::cout << report.dump(2) << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
