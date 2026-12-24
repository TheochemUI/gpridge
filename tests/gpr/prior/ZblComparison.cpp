// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Prints the switched prior mean and rgpot's ZBL potential on homonuclear
// dimers. The two are not required to agree: the prior mean switches on
// covalent radii, and the potential uses the LAMMPS cutoff.

#include <iostream>
#include <string>
#include <vector>

#include "../../../gpr/potentials/PotentialWrapper.h"
#include "../../../gpr/potentials/RgpotFactory.h"
#include "../../../gpr/prior/PotentialPriorMean.h"
#include "../../../gpr/prior/ZBLPriorMean.h"
#include "../../../structures/Structures.h"

namespace {

gpr::AtomsConfiguration homonuclear(int atomic_number, double distance)
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type.setZero();
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs(0, 0) = atomic_number;
    cfg.atomicNrs(0, 1) = atomic_number;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    cfg.positions.resize(1, 6);
    cfg.positions << 0.0, 0.0, 0.0, distance, 0.0, 0.0;
    return cfg;
}

}  // namespace

int main()
{
    const int numbers[] = {1, 6, 8, 29, 78};
    const char* symbols[] = {"H", "C", "O", "Cu", "Pt"};
    std::cout.setf(std::ios::scientific);
    std::cout.precision(8);
    std::cout << "symbol Z distance_A library_eV rgpot_eV difference_eV\n";
    for (int species = 0; species < 5; ++species) {
        double max_abs = 0.0;
        for (int step = 1; step <= 50; ++step) {
            const double distance = 0.1 * step;
            const gpr::AtomsConfiguration cfg =
                homonuclear(numbers[species], distance);
            const gpr::priors::ZBLPriorMean library(cfg);
            const gpr::priors::PotentialPriorMean rgpot_mean(cfg, "zbl");
            const double library_energy = library.energy(cfg.positions);
            const double rgpot_energy = rgpot_mean.energy(cfg.positions);
            const double difference = library_energy - rgpot_energy;
            const double abs_difference =
                difference < 0.0 ? -difference : difference;
            if (abs_difference > max_abs) max_abs = abs_difference;
            std::cout << symbols[species] << " " << numbers[species] << " "
                      << distance << " " << library_energy << " "
                      << rgpot_energy << " " << difference << "\n";
        }
        std::cout << "# " << symbols[species] << " max_abs_difference_eV "
                  << max_abs << "\n";
    }
    return 0;
}
