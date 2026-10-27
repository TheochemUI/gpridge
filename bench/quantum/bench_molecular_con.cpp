// SPDX-License-Identifier: MIT
#include <fstream>
#include <nlohmann/json.hpp>

#include "ReadconMolecules.h"
#include "gpr/potentials/CbeMethaneOracle.h"
int main(int argc, char** argv)
{
    try {
        if (argc != 6)
            throw std::invalid_argument(
                "Expected readcon CBE-library input.xyz output.con "
                "report.json");
        const auto source = gpr::quantum::bench::readMolecules(
            argv[1], argv[3], 1 / .529177210903);
        if (source.size() != 1)
            throw std::invalid_argument(
                "A single CBE molecular frame is required");
        gpr::quantum::bench::writeIsolatedMoleculeCon(argv[1], argv[4],
                                                      source[0], .529177210903);
        const auto restored = gpr::quantum::bench::readMolecules(
            argv[1], argv[4], 1 / .529177210903);
        if (restored.size() != 1 ||
            restored[0].numbers != std::vector<int>{1, 6, 1, 1, 1, 1})
            throw std::runtime_error(
                "CON atom identity or original ordering changes");
        gpr::potentials::CbeMethaneOracle oracle(argv[2]);
        const auto a = oracle.evaluate(source[0].positions),
                   b = oracle.evaluate(restored[0].positions);
        const double energyError = std::abs(a.energy - b.energy),
                     gradientError = (a.gradient - b.gradient).norm();
        nlohmann::json report{
            {"format", "readcon CON"},
            {"atom_identity_preserved",
             restored[0].numbers == source[0].numbers},
            {"energy_error_Ha", energyError},
            {"gradient_error_Ha_Bohr", gradientError},
            {"coordinate_error_Bohr",
             (source[0].positions - restored[0].positions).norm()},
            {"native_rate_computed", false}};
        std::ofstream output(argv[5]);
        output << report.dump(2) << '\n';
        if (!output)
            throw std::runtime_error("Cannot retain native CON verification");
        if (energyError > 1e-12 || gradientError > 1e-9)
            throw std::runtime_error(
                "Native molecular CON conversion changes the Hamiltonian "
                "evaluation");
        std::cout << report.dump(2) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
