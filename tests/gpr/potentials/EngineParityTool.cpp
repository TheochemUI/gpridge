// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// Direct against engine in one process. For each frame of each reference file
// the UMA backend compiled into this binary and the UMA engine plugin are
// evaluated on the same geometry with the same torch threading, and the
// energies and forces are compared and tabulated.
//
//   engine_parity --write   FILE...   fill the references from the direct path
//   engine_parity --compare FILE...   report direct vs engine vs stored
//
//   --models DIR    directory holding each file's model
//   --engine LIB    engine library to load
//
// Exit status is nonzero when direct and engine differ at all: one process,
// one set of torch threads, so the two paths must agree exactly.

#include <ATen/Parallel.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include "EngineParityRefs.h"
#include "gpr/potentials/EngineRegistry.h"
#include "rgpot/UmaPot/UmaPot.hpp"

namespace {

struct Evaluation {
    double energy = 0.0;
    std::vector<double> forces;
};

Evaluation direct(rgpot::UmaPot& pot, const parity::Frame& frame)
{
    const std::size_t n = frame.z.size();
    rgpot::types::AtomMatrix positions(n, 3);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t d = 0; d < 3; ++d)
            positions(i, d) = frame.pos[3 * i + d];
    std::array<std::array<double, 3>, 3> cell{};
    for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t c = 0; c < 3; ++c)
            cell[r][c] = frame.box[3 * r + c];
    const auto result = pot(positions, frame.z, cell);
    Evaluation out;
    out.energy = std::get<0>(result);
    const auto& forces = std::get<1>(result);
    out.forces.resize(3 * n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t d = 0; d < 3; ++d)
            out.forces[3 * i + d] = forces(i, d);
    return out;
}

double maxDiff(const std::vector<double>& a, const std::vector<double>& b)
{
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        worst = std::max(worst, std::abs(a[i] - b[i]));
    return worst;
}

}  // namespace

int main(int argc, char** argv)
{
    bool write = false, compare = false;
    std::string models, engine_lib;
    std::vector<std::string> files;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--write")
            write = true;
        else if (a == "--compare")
            compare = true;
        else if (a == "--models" && i + 1 < argc)
            models = argv[++i];
        else if (a == "--engine" && i + 1 < argc)
            engine_lib = argv[++i];
        else
            files.push_back(a);
    }
    if (write == compare || files.empty() || models.empty()) {
        std::cerr << "usage: engine_parity (--write|--compare) --models DIR "
                     "[--engine LIB] FILE...\n";
        return 2;
    }
    // The threading the drivers apply before any UMA evaluation.
    at::set_num_threads(1);
    at::set_num_interop_threads(1);

    int bad = 0;
    std::printf("%-22s %-10s %14s %12s %12s %12s\n", "cell/frame", "atoms",
                "energy (eV)", "dE direct-eng", "dF direct-eng", "dF stored");
    for (const std::string& file: files) {
        parity::Reference ref;
        std::string err;
        if (!parity::read(file, ref, err)) {
            std::cerr << err << "\n";
            return 2;
        }
        rgpot::UmaConfig config;
        config.model_path = models + "/" + ref.model;
        config.charge = ref.charge;
        config.spin = ref.spin;
        rgpot::UmaPot direct_pot(config);
        pot::EngineRequest request;
        request.potential = "uma";
        request.model_path = config.model_path;
        request.charge = ref.charge;
        request.spin = ref.spin;
        request.library = engine_lib;
        auto oracle = pot::openEngine(request, err);
        if (!oracle) {
            std::cerr << file << ": " << err << "\n";
            return 2;
        }
        for (parity::Frame& frame: ref.frames) {
            const Evaluation d = direct(direct_pot, frame);
            Evaluation e;
            e.forces.resize(frame.pos.size());
            const int status = oracle->force(static_cast<long>(frame.z.size()),
                                             frame.pos.data(), frame.z.data(),
                                             frame.box.data(), e.forces.data(),
                                             &e.energy, nullptr);
            if (status != 0) {
                std::cerr << ref.label << "/" << frame.name
                          << ": engine status " << status << "\n";
                return 2;
            }
            const double de = std::abs(d.energy - e.energy);
            const double df = maxDiff(d.forces, e.forces);
            double stored = std::nan("");
            if (compare && !frame.forces.empty()) {
                stored = std::max(maxDiff(frame.forces, e.forces),
                                  std::abs(frame.energy - e.energy));
            }
            std::printf("%-22s %-10zu %14.8f %12.3e %12.3e %12.3e\n",
                        (ref.label + "/" + frame.name).c_str(), frame.z.size(),
                        d.energy, de, df, stored);
            if (de != 0.0 || df != 0.0) ++bad;
            if (write) {
                frame.energy = d.energy;
                frame.forces = d.forces;
            }
        }
        if (write) parity::write(file, ref);
    }
    return bad == 0 ? 0 : 1;
}
