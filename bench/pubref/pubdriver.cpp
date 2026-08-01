// Drive the PUBLISHED gpr_optim AtomicDimer (the gprd_zbl repro subrepo,
// commit 5f02b7b) end to end against the in-process NWChem oracle this
// benchmark uses, on the reference run's own displacement.con and
// direction.dat. The point is a ground-truth trace: the published
// algorithm's phase count, call count and hyperparameter trajectory on
// EXACTLY the inputs and oracle of this benchmark, so any difference
// against this tree is attributable to the algorithm and nothing else.
//
// The setup mirrors eOn's AtomicGPDimer::compute and GPRHelpers
// (eon_parameters_to_gpr / eon_matter_to_atmconf) line for line, with the
// parameter values run_eon.py writes into config.ini. The oracle shim
// speaks the eOn Potential::force convention the published
// ProblemSetUp::calculateGeneralPotential expects, forwarding to
// libnwchemc's C ABI with the same units and the same serialized
// NWChemParams message the fleet binary sends (built by mknwparams).
//
// Build (single translation unit against the published sources):
//   g++ -O2 -std=c++14 pubdriver.cpp <published .cpp list> -I<repro>/subrepos/gpr_optim -ldl
//
// Usage:
//   pubdriver <displacement.con> <direction.dat> <nwparams.bin> [prior_nu]
#include <dlfcn.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpr/AtomicDimer.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "structures/Structures.h"

namespace {

constexpr double kHartreeToEv = 27.211386245988;
constexpr double kBohrToAngstrom = 0.529177210903;
constexpr double kHartreeBohrToEvAngstrom = kHartreeToEv / kBohrToAngstrom;

struct ConData {
    std::vector<double> positions;  // 3N, Angstrom
    std::vector<int> atomic_numbers;
    std::vector<int> fixed;
    double box[3] = {0.0, 0.0, 0.0};
};

int symbolToZ(const std::string& sym)
{
    static const std::unordered_map<std::string, int> table = {
        {"H", 1},  {"He", 2}, {"Li", 3}, {"Be", 4}, {"B", 5},  {"C", 6},
        {"N", 7},  {"O", 8},  {"F", 9},  {"Ne", 10}, {"Na", 11}, {"Mg", 12},
        {"Al", 13}, {"Si", 14}, {"P", 15}, {"S", 16}, {"Cl", 17}, {"Ar", 18}};
    const auto it = table.find(sym);
    if (it == table.end()) {
        std::fprintf(stderr, "unknown element symbol %s\n", sym.c_str());
        std::exit(2);
    }
    return it->second;
}

ConData readCon(const std::string& path)
{
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(2);
    }
    ConData out;
    std::string line;
    std::getline(in, line);  // comment
    std::getline(in, line);  // comment / blank
    in >> out.box[0] >> out.box[1] >> out.box[2];
    std::getline(in, line);
    std::getline(in, line);  // angles
    std::getline(in, line);  // blank
    std::getline(in, line);  // blank
    int ntypes = 0;
    in >> ntypes;
    std::getline(in, line);
    std::vector<int> per_type(ntypes, 0);
    for (int t = 0; t < ntypes; ++t) in >> per_type[t];
    std::getline(in, line);
    for (int t = 0; t < ntypes; ++t) {
        double mass;
        in >> mass;
    }
    std::getline(in, line);
    for (int t = 0; t < ntypes; ++t) {
        std::string sym;
        std::getline(in, sym);  // element symbol line
        // trim
        while (!sym.empty() && (sym.back() == '\r' || sym.back() == ' '))
            sym.pop_back();
        const int z = symbolToZ(sym);
        std::getline(in, line);  // "Coordinates of component"
        for (int i = 0; i < per_type[t]; ++i) {
            double x, y, zc;
            int fix, id;
            in >> x >> y >> zc >> fix >> id;
            std::getline(in, line);
            out.positions.push_back(x);
            out.positions.push_back(y);
            out.positions.push_back(zc);
            out.atomic_numbers.push_back(z);
            out.fixed.push_back(fix);
        }
    }
    return out;
}

std::vector<double> readDirection(const std::string& path, std::size_t n_atoms)
{
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(2);
    }
    std::vector<double> out;
    double v;
    while (in >> v) out.push_back(v);
    if (out.size() != 3 * n_atoms) {
        std::fprintf(stderr, "direction has %zu comps, want %zu\n", out.size(),
                     3 * n_atoms);
        std::exit(2);
    }
    return out;
}

// The eOn Potential::force convention the published templated
// calculateGeneralPotential drives: positions Angstrom, energies eV,
// forces (not gradients) eV/Angstrom.
struct NWChemCResultShim {
    int ok;
    double energy_h;
    char message[512];
};

class PubNWChemPot {
public:
    PubNWChemPot(const std::string& engine_path, const std::string& blob_path)
    {
        std::ifstream blob(blob_path, std::ios::binary);
        if (!blob) {
            std::fprintf(stderr, "cannot open %s\n", blob_path.c_str());
            std::exit(2);
        }
        params_.assign(std::istreambuf_iterator<char>(blob),
                       std::istreambuf_iterator<char>());
        int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_DEEPBIND
        flags |= RTLD_DEEPBIND;
#endif
        handle_ = dlopen(engine_path.c_str(), flags);
        if (handle_ == nullptr) {
            std::fprintf(stderr, "dlopen(%s): %s\n", engine_path.c_str(),
                         dlerror());
            std::exit(2);
        }
        energy_gradient_ = reinterpret_cast<EnergyGradientFn>(
            dlsym(handle_, "nwchemc_energy_gradient"));
        if (energy_gradient_ == nullptr) {
            std::fprintf(stderr, "nwchemc_energy_gradient missing\n");
            std::exit(2);
        }
    }

    void force(long n_atoms, const double* positions, const int* atomic_nrs,
               double* forces_out, double* energy_out, double* variance,
               const double* /*box*/)
    {
        (void)variance;
        grad_.resize(static_cast<std::size_t>(3 * n_atoms));
        const NWChemCResultShim res = energy_gradient_(
            static_cast<int>(n_atoms), positions, atomic_nrs, params_.data(),
            params_.size(), grad_.data());
        if (res.ok != 1) {
            std::fprintf(stderr, "nwchem failed: %s\n", res.message);
            std::exit(3);
        }
        *energy_out = res.energy_h * kHartreeToEv;
        for (long i = 0; i < 3 * n_atoms; ++i)
            forces_out[i] = -grad_[static_cast<std::size_t>(i)] *
                            kHartreeBohrToEvAngstrom;
        ++calls;
    }

    int calls = 0;

private:
    using EnergyGradientFn = NWChemCResultShim (*)(int, const double*,
                                                   const int*, const void*,
                                                   std::size_t, double*);
    void* handle_ = nullptr;
    EnergyGradientFn energy_gradient_ = nullptr;
    std::vector<char> params_;
    std::vector<double> grad_;
};

// The values run_eon.py writes into config.ini, mapped through eOn's
// eon_parameters_to_gpr. Everything not named here keeps the published
// Structures.h default, exactly as an eOn run leaves it.
gpr::InputParameters publishedParameters(double prior_nu, const double box[3])
{
    gpr::InputParameters p;
    p.actdist_fro.value = 30.3;
    p.dimer_sep.value = 0.01;
    p.method_rot.value = "lbfgs";
    p.method_trans.value = "lbfgs";
    p.param_trans.value[0] = 0.1;   // convex_region_step_size
    p.param_trans.value[1] = 0.05;  // max_step_size
    p.T_dimer.value = 0.01;         // converged_force
    p.T_anglerot_init.value = 0.0873;
    p.initrot_nogp.value = 1;  // nogp_initial_rotations = true
    p.num_iter_initrot.value = 6;
    p.T_anglerot_gp.value = 0.1;
    p.num_iter_rot_gp.value = 10;
    p.divisor_T_dimer_gp.value = 10;
    p.disp_max.value = 0.5;
    p.ratio_at_limit.value = 0.666666666667;
    p.num_bigiter.value = 300;
    p.num_iter.value = 200;
    p.islarge_num_iter.value = 1;  // has_many_iterations = true
    p.gp_sigma2.value = 1e-7;      // gpr_variance
    p.jitter_sigma2.value = 0.0;
    p.sigma2.value = 1e-5;  // gpr_noise_variance
    p.prior_mu.value = 0.0;
    p.prior_nu.value = prior_nu;
    p.prior_s2.value = 1.0;
    p.optimization_alg.value = "SCG_opt";
    p.check_derivative.value = "false";
    p.max_iter.value = 400;
    p.tolerance_func.value = 1e-2;
    p.tolerance_sol.value = 1e-2;
    p.lambda_limit.value = 1e16;
    p.lambda.value = 100.0;
    p.es_dist_metric.value = DistanceMetricType::EMD;
    p.es_threshold.value = 0.4;
    p.fps_metric.value = DistanceMetricType::EMD;
    p.fps_history.value = 10;
    p.report_level.value = 2;
    p.debug_level.value = 0;
    for (int i = 0; i < 9; ++i) p.cell_dimensions.value[i] = 0.0;
    p.cell_dimensions.value[0] = box[0];
    p.cell_dimensions.value[4] = box[1];
    p.cell_dimensions.value[8] = box[2];
    return p;
}

// eon_matter_to_atmconf, with the Matter accessors replaced by ConData.
gpr::AtomsConfiguration makeAtomsConfiguration(const ConData& con)
{
    gpr::AtomsConfiguration a;
    aux::ProblemSetUp problem_setup;
    const std::size_t n = con.atomic_numbers.size();

    a.clear();
    a.positions.resize(1, static_cast<gpr::Index_t>(3 * n));
    a.is_frozen.resize(static_cast<gpr::Index_t>(n));
    a.id.resize(static_cast<gpr::Index_t>(n));
    a.atomicNrs.resize(static_cast<gpr::Index_t>(n));
    for (std::size_t i = 0; i < n; ++i) {
        a.positions[static_cast<gpr::Index_t>(3 * i)] = con.positions[3 * i];
        a.positions[static_cast<gpr::Index_t>(3 * i + 1)] =
            con.positions[3 * i + 1];
        a.positions[static_cast<gpr::Index_t>(3 * i + 2)] =
            con.positions[3 * i + 2];
        a.atomicNrs[static_cast<gpr::Index_t>(i)] = con.atomic_numbers[i];
        a.is_frozen[static_cast<gpr::Index_t>(i)] = con.fixed[i];
        a.id[static_cast<gpr::Index_t>(i)] = static_cast<gpr::Index_t>(i + 1);
    }

    std::set<int> unique_types(con.atomic_numbers.begin(),
                               con.atomic_numbers.end());
    std::unordered_map<int, int> to_fake;
    int fake = 0;
    for (int z: unique_types) to_fake.emplace(z, fake++);
    const gpr::Index_t n_at = static_cast<gpr::Index_t>(unique_types.size());

    gpr::Index_t n_mov = a.countMovingAtoms();
    gpr::Index_t n_fro = a.is_frozen.getSize() - n_mov;

    if (n_fro > 0 && n_mov > 0) {
        a.atoms_mov.resize(n_mov);
        a.atoms_froz_inactive.resize(n_fro);
        int mc = 0, fc = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (con.fixed[i])
                a.atoms_froz_inactive.type[fc++] =
                    to_fake.at(con.atomic_numbers[i]);
            else
                a.atoms_mov.type[mc++] = to_fake.at(con.atomic_numbers[i]);
        }
        gpr::Index_t cf = 0, cm = 0;
        for (gpr::Index_t i = 0; i < a.is_frozen.getSize(); ++i) {
            if (a.is_frozen[i] == MOVING_ATOM)
                a.atoms_mov.positions.set(0, cm++, a.positions.at(i));
            else
                a.atoms_froz_inactive.positions.set(0, cf++,
                                                    a.positions.at(i));
        }
    } else {
        a.atoms_mov.resize(n_mov);
        int mc = 0;
        for (std::size_t i = 0; i < n; ++i)
            a.atoms_mov.type[mc++] = to_fake.at(con.atomic_numbers[i]);
        gpr::Index_t cm = 0;
        for (gpr::Index_t i = 0; i < a.is_frozen.getSize(); ++i)
            a.atoms_mov.positions.set(0, cm++, a.positions.at(i));
    }

    a.pairtype.resize(n_at, n_at);
    a.pairtype.set(EMPTY);
    a.n_pt = 0;
    problem_setup.setPairtypeForMovingAtoms(a.atoms_mov.type, a.n_pt,
                                            a.pairtype);
    return a;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 4) {
        std::fprintf(
            stderr,
            "usage: %s displacement.con direction.dat nwparams.bin [nu]\n",
            argv[0]);
        return 2;
    }
    const ConData con = readCon(argv[1]);
    const std::size_t n = con.atomic_numbers.size();
    const std::vector<double> dir = readDirection(argv[2], n);
    const double prior_nu = (argc > 4) ? std::atof(argv[4]) : 28.0;

    const char* engine = std::getenv("NWCHEMC_LIBRARY");
    if (engine == nullptr) {
        std::fprintf(stderr, "set NWCHEMC_LIBRARY\n");
        return 2;
    }

    gpr::InputParameters p = publishedParameters(prior_nu, con.box);
    gpr::AtomsConfiguration atoms_config = makeAtomsConfiguration(con);
    aux::ProblemSetUp problem_setup;

    // Free-atom flattened positions, as AtomicGPDimer::compute builds them.
    std::vector<double> free_pos;
    std::vector<double> free_dir;
    for (std::size_t i = 0; i < n; ++i) {
        if (con.fixed[i]) continue;
        for (int k = 0; k < 3; ++k) {
            free_pos.push_back(con.positions[3 * i + k]);
            free_dir.push_back(dir[3 * i + k]);
        }
    }
    gpr::Coord R_init;
    R_init.resize(1, static_cast<gpr::Index_t>(free_pos.size()));
    for (std::size_t i = 0; i < free_pos.size(); ++i)
        R_init[static_cast<gpr::Index_t>(i)] = free_pos[i];

    problem_setup.activateFrozenAtoms(R_init, p.actdist_fro.value,
                                      atoms_config);

    gpr::Coord orient_init;
    orient_init.resize(1, static_cast<gpr::Index_t>(free_dir.size()));
    for (std::size_t i = 0; i < free_dir.size(); ++i)
        orient_init[static_cast<gpr::Index_t>(i)] = free_dir[i];

    gpr::Observation init_observations;
    gpr::Observation init_middle_point;
    init_observations.clear();
    init_middle_point.clear();
    init_middle_point.R = R_init;

    atmd::AtomicDimer atomic_dimer;
    atomic_dimer.initialize(p, init_observations, init_middle_point,
                            orient_init, atoms_config);

    PubNWChemPot pot(engine, argv[3]);
    atomic_dimer.execute(pot);

    std::printf("PUBREF total_force_calls=%d iterations=%d curvature=%.6f\n",
                atomic_dimer.getTotalForceCalls(), atomic_dimer.getIterations(),
                atomic_dimer.getFinalCurvature());
    std::printf("PUBREF oracle_calls_shim=%d\n", pot.calls);
    return 0;
}
