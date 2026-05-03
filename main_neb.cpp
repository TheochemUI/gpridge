// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// gprn :: GP-accelerated NEB chain driver. Sibling to gprd (the dimer
// driver in main.cpp). Reads two .con frames (reactant + product) via
// readcon-core, builds an N-image linear interpolation between them
// (or IDPP if requested), and runs gpr::neb::gpNEB to relax the chain
// against a wrapped potential. Writes the converged path to an HDF5
// file via H5Dumper using the same /<group>/<idx>/{positions,
// energy, gradient} layout gprd uses, so the orchestrator's
// parse_gprd_log.py reads both fixtures uniformly.

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "gpr/Enums.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/neb/NEBPath.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "managers/io/H5Dump.h"
#include "managers/io/ReadConLoader.h"  // brings in structures/Structures.h

#include "rgpot/CuH2/CuH2Pot.hpp"
#include "rgpot/LennardJones/LJPot.hpp"

#ifdef RGPOT_HAS_XTB
#include "rgpot/XTBPot/XTBPot.hpp"
#endif

#ifdef RGPOT_HAS_METATOMIC
#include <ATen/Parallel.h>
#include "rgpot/MetatomicPot/MetatomicPot.hpp"
#endif

#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#endif

#ifdef USE_READCON
#include "readcon-core.h"
#endif


namespace {

#ifdef RGPOT_HAS_METATOMIC
void configureMetatomicTorchThreads()
{
    int intra_threads = 1;
    if (const char* env = std::getenv("OMP_NUM_THREADS"); env != nullptr) {
        const int parsed = std::atoi(env);
        if (parsed > 0) intra_threads = parsed;
    }
    at::set_num_threads(intra_threads);
    at::set_num_interop_threads(1);
}
#endif

struct CliArgs {
    const char* reactant_file = nullptr;   // --reactant r.con
    const char* product_file = nullptr;    // --product p.con
    int n_images = 8;                      // --nimages
    std::string potential = "lj";          // --potential
    const char* model_path = nullptr;      // --model
    std::string nebmode = "aie";           // --nebmode standard|aie|oie
    bool climbing_image = true;            // --climbing-image
    double converged_force = 0.05;         // --converged-force eV/A
    int max_iterations = 200;              // --max-iterations
    double spring_constant = 0.1;          // --spring-constant
    bool use_idpp = true;                  // --idpp
    int evals_per_iter = 1;                // --oie-evals
    unsigned int seed = 42;                // --seed
    const char* output = "gpr_neb_out.h5"; // --output
};

CliArgs parseCli(int argc, char** argv)
{
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        auto next = [&](const char* k) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << k << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        auto bopt = [&](const char* v) {
            return std::strcmp(v, "true") == 0 || std::strcmp(v, "1") == 0
                   || std::strcmp(v, "yes") == 0 || std::strcmp(v, "on") == 0;
        };
        if (std::strcmp(argv[i], "--reactant") == 0)
            a.reactant_file = next("--reactant");
        else if (std::strcmp(argv[i], "--product") == 0)
            a.product_file = next("--product");
        else if (std::strcmp(argv[i], "--nimages") == 0)
            a.n_images = std::atoi(next("--nimages"));
        else if (std::strcmp(argv[i], "--potential") == 0)
            a.potential = next("--potential");
        else if (std::strcmp(argv[i], "--model") == 0)
            a.model_path = next("--model");
        else if (std::strcmp(argv[i], "--nebmode") == 0)
            a.nebmode = next("--nebmode");
        else if (std::strcmp(argv[i], "--climbing-image") == 0)
            a.climbing_image = bopt(next("--climbing-image"));
        else if (std::strcmp(argv[i], "--converged-force") == 0)
            a.converged_force = std::atof(next("--converged-force"));
        else if (std::strcmp(argv[i], "--max-iterations") == 0)
            a.max_iterations = std::atoi(next("--max-iterations"));
        else if (std::strcmp(argv[i], "--spring-constant") == 0)
            a.spring_constant = std::atof(next("--spring-constant"));
        else if (std::strcmp(argv[i], "--idpp") == 0)
            a.use_idpp = bopt(next("--idpp"));
        else if (std::strcmp(argv[i], "--oie-evals") == 0)
            a.evals_per_iter = std::atoi(next("--oie-evals"));
        else if (std::strcmp(argv[i], "--seed") == 0)
            a.seed = static_cast<unsigned int>(std::atoi(next("--seed")));
        else if (std::strcmp(argv[i], "--output") == 0)
            a.output = next("--output");
    }
    if (!a.reactant_file || !a.product_file) {
        std::cerr << "Usage: gprn --reactant <r.con> --product <p.con> "
                     "[--nimages N] --potential <name> [--model path.pt] "
                     "[--nebmode standard|aie|oie] [--converged-force eV/A] "
                     "[--max-iterations N] [--output gpr_neb_out.h5]\n";
        std::exit(1);
    }
    return a;
}


// ---- .con loader -----------------------------------------------------

struct LoadedFrame {
    Eigen::VectorXd positions;       // flat 3*N
    std::vector<int> atomic_numbers; // length N
    std::array<double, 9> box{};     // row-major 3x3
};

#ifdef USE_READCON
LoadedFrame loadCon(const char* path)
{
    readcon::RKRConFrame* frame = readcon::rkr_read_first_frame(path);
    if (!frame) {
        std::cerr << "could not read .con: " << path << "\n";
        std::exit(1);
    }
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    if (!cf) {
        readcon::free_rkr_frame(frame);
        std::cerr << "could not parse frame: " << path << "\n";
        std::exit(1);
    }

    gpr::AtomsConfiguration atoms_config;
    gpr::Coord R_init;
    gpr::InputParameters params;  // defaulted; only the geometry path
                                  // touches it via loadAtomsConfigurationFromFrame.
    gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms_config, R_init, params);

    LoadedFrame out;
    const Eigen::Index n_cols = R_init.cols();
    const Eigen::Index n_atoms = n_cols / 3;
    out.positions.resize(n_cols);
    for (Eigen::Index k = 0; k < n_cols; ++k) out.positions[k] = R_init(0, k);

    out.atomic_numbers.resize(static_cast<size_t>(n_atoms));
    for (Eigen::Index i = 0; i < n_atoms; ++i)
        out.atomic_numbers[static_cast<size_t>(i)] =
            static_cast<int>(atoms_config.atomicNrs(0, i));

    // CFrame.cell is the orthogonal-cell diagonal in Angstrom; angles
    // are degrees (assumed 90 for the dimer + NEB prep paths). Fall back
    // to the 25 A^3 box (Hermes ZBL eOn gh-188 workaround) when the .con
    // omits the cell.
    bool got_cell = (cf->cell[0] > 0.0) && (cf->cell[1] > 0.0)
                    && (cf->cell[2] > 0.0);
    for (int d = 0; d < 3; ++d) {
        out.box[3 * d + d] = got_cell ? cf->cell[d] : 25.0;
    }

    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);
    return out;
}
#endif


// ---- NEB oracle wrapping a PotentialWrapper -------------------------

gpr::neb::NEBOracle makeOracle(pot::PotentialWrapper& pot,
                               const std::vector<int>& atomic_numbers,
                               const std::array<double, 9>& box,
                               int& oracle_call_counter)
{
    return [&, atomic_numbers, box](const Eigen::VectorXd& positions)
        -> std::pair<double, Eigen::VectorXd> {
        const long n_atoms = static_cast<long>(atomic_numbers.size());
        if (positions.size() != 3 * n_atoms) {
            throw std::runtime_error(
                "oracle: positions size mismatch with atom count");
        }
        std::vector<double> R(positions.data(),
                              positions.data() + positions.size());
        std::vector<double> F(static_cast<size_t>(positions.size()), 0.0);
        double U = 0.0;
        double variance = 0.0;
        pot.force(n_atoms, R.data(), atomic_numbers.data(), F.data(), &U,
                  &variance, box.data());
        Eigen::VectorXd grad(positions.size());
        // pot.force writes F = -dE/dR (forces); the NEB oracle expects
        // gradients dE/dR.
        for (Eigen::Index k = 0; k < positions.size(); ++k)
            grad[k] = -F[static_cast<size_t>(k)];
        ++oracle_call_counter;
        return {U, grad};
    };
}


gpr::neb::NEBMode parseNebMode(const std::string& s)
{
    if (s == "standard") return gpr::neb::NEBMode::Standard;
    if (s == "oie") return gpr::neb::NEBMode::OIE;
    return gpr::neb::NEBMode::AIE;  // default
}


// ---- HDF5 writer for the converged path -----------------------------

#ifdef WITH_HDF5
void writePathH5(const std::string& path, const gpr::neb::GPNEBResult& result)
{
    gpr::io::H5Dumper dump(path, gpr::io::H5Dumper::Mode::Overwrite);
    if (!result.path) return;
    const int n = result.path->numImages();
    for (int i = 0; i < n; ++i) {
        const auto& im = result.path->image(i);
        const std::string base = "/converged/" + std::to_string(i);
        dump.dump(base + "/positions",
                  im.positions.data(),
                  static_cast<std::size_t>(im.positions.size()));
        if (im.gradient.size() > 0) {
            dump.dump(base + "/gradient",
                      im.gradient.data(),
                      static_cast<std::size_t>(im.gradient.size()));
        }
        const double e = im.energy;
        dump.dump(base + "/energy", &e, 1);
    }
    const double barrier = result.barrier_energy;
    const double n_outer = static_cast<double>(result.outer_iterations);
    const double n_oracle = static_cast<double>(result.oracle_calls);
    const double conv = result.converged ? 1.0 : 0.0;
    const double max_idx = static_cast<double>(result.max_energy_image);
    dump.dump("/summary/barrier_eV", &barrier, 1);
    dump.dump("/summary/n_outer_iter", &n_outer, 1);
    dump.dump("/summary/oracle_calls", &n_oracle, 1);
    dump.dump("/summary/converged", &conv, 1);
    dump.dump("/summary/max_energy_image", &max_idx, 1);
}
#endif

}  // namespace


// ---- main -----------------------------------------------------------

int main(int argc, char** argv)
{
#ifdef GPR_LINALG_SCALAPACK
    MPI_Init(&argc, &argv);
#endif

    auto cli = parseCli(argc, argv);

#ifndef USE_READCON
    std::cerr << "gprn requires -Duse_readcon=true at build time.\n";
    return 1;
#else
    auto reactant = loadCon(cli.reactant_file);
    auto product = loadCon(cli.product_file);
    if (reactant.positions.size() != product.positions.size()) {
        std::cerr << "reactant and product have different atom counts ("
                  << reactant.positions.size() / 3 << " vs "
                  << product.positions.size() / 3 << ")\n";
        return 1;
    }

    int oracle_calls = 0;
    // pot::PotentialWrapper::from_rgpot captures the rgpot object by
    // reference, so the rgpot instance must outlive the wrapper.
    // Heap-allocate (and leak) the rgpot for the duration of the NEB
    // run; this is a single-shot CLI binary, no leak concern.
    pot::PotentialWrapper potential = [&] {
        if (cli.potential == "lj") {
            auto* p = new rgpot::LJPot();
            return pot::PotentialWrapper::from_rgpot(*p);
        }
        if (cli.potential == "cuh2") {
            auto* p = new rgpot::CuH2Pot();
            return pot::PotentialWrapper::from_rgpot(*p);
        }
#ifdef RGPOT_HAS_XTB
        if (cli.potential == "xtb" || cli.potential == "gfn2") {
            auto* p = new rgpot::XTBPot();
            return pot::PotentialWrapper::from_rgpot(*p);
        }
        if (cli.potential == "gfnff") {
            rgpot::XTBConfig cfg;
            cfg.method = rgpot::GFNMethod::GFNFF;
            auto* p = new rgpot::XTBPot(cfg);
            return pot::PotentialWrapper::from_rgpot(*p);
        }
#endif
#ifdef RGPOT_HAS_METATOMIC
        if (cli.potential == "metatomic") {
            if (!cli.model_path) {
                std::cerr << "--model required for metatomic\n";
                std::exit(1);
            }
            configureMetatomicTorchThreads();
            rgpot::MetatomicConfig mcfg;
            mcfg.model_path = cli.model_path;
            mcfg.device = "cpu";
            auto* p = new rgpot::MetatomicPot(mcfg);
            return pot::PotentialWrapper::from_rgpot(*p);
        }
#endif
        std::cerr << "unknown potential: " << cli.potential << "\n";
        std::exit(1);
    }();

    // Reactant and product share the same atomic-number list (NEB
    // assumption); the oracle bakes that in.
    auto oracle = makeOracle(potential, reactant.atomic_numbers,
                             reactant.box, oracle_calls);

    gpr::neb::GPNEBConfig config;
    config.mode = parseNebMode(cli.nebmode);
    config.conv_tol = cli.converged_force;
    config.max_outer_iter = cli.max_iterations;
    config.spring_constant = cli.spring_constant;
    config.climbing_image = cli.climbing_image;
    config.use_idpp = cli.use_idpp;
    config.evals_per_iter = cli.evals_per_iter;
    config.seed = cli.seed;
    config.n_atoms = static_cast<int>(reactant.atomic_numbers.size());

    auto t_start = std::chrono::steady_clock::now();
    auto result = gpr::neb::gpNEB(oracle, reactant.positions,
                                  product.positions, cli.n_images, config);
    auto t_end = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();

    std::cout << "Elapsed time: " << elapsed_s << "s\n";
    std::cout << "Outer relaxation iteration: " << result.outer_iterations
              << "\n";
    std::cout << "Oracle calls: " << result.oracle_calls << "\n";
    std::cout << "Barrier energy (eV): " << result.barrier_energy << "\n";
    std::cout << "Max-energy image index: " << result.max_energy_image << "\n";
    std::cout << "Converged: " << (result.converged ? "yes" : "no") << "\n";

#ifdef WITH_HDF5
    writePathH5(cli.output, result);
    std::cout << "Path written to: " << cli.output << "\n";
#else
    (void)cli.output;
    std::cout << "(WITH_HDF5 not set; no .h5 output)\n";
#endif

    (void)oracle_calls;

#ifdef GPR_LINALG_SCALAPACK
    MPI_Finalize();
#endif
    return result.converged ? 0 : 2;
#endif  // USE_READCON
}
