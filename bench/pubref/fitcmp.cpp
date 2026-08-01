// Controlled refit: fit the PUBLISHED GaussianProcessRegression on the
// exact observation sets a run of this tree's binary saw (GPRD_DUMP_DIR
// dumps, one file per relaxation phase), sequentially with the published
// warm-start behaviour, and predict at the geometry that run handed to the
// oracle each phase. Same data, both implementations: if the fitted
// hyperparameters and the predicted force at the handback agree, the GP is
// exonerated and the difference is the data the walks collect; if they
// differ, the defect is in the fit and this pins the phase it appears.
//
// Usage: fitcmp <pos.con> <dumpdir> <last_phase> [prior_nu]
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "structures/Structures.h"

namespace {

struct ConData {
    std::vector<double> positions;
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
    if (it == table.end()) std::exit(2);
    return it->second;
}

ConData readCon(const std::string& path)
{
    std::ifstream in(path);
    if (!in) std::exit(2);
    ConData out;
    std::string line;
    std::getline(in, line);
    std::getline(in, line);
    in >> out.box[0] >> out.box[1] >> out.box[2];
    std::getline(in, line);
    std::getline(in, line);
    std::getline(in, line);
    std::getline(in, line);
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
        std::getline(in, sym);
        while (!sym.empty() && (sym.back() == '\r' || sym.back() == ' '))
            sym.pop_back();
        const int z = symbolToZ(sym);
        std::getline(in, line);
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
        for (int k = 0; k < 3; ++k)
            a.positions[static_cast<gpr::Index_t>(3 * i + k)] =
                con.positions[3 * i + k];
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

gpr::InputParameters publishedParameters(double prior_nu)
{
    gpr::InputParameters p;
    p.gp_sigma2.value = 1e-7;
    p.jitter_sigma2.value = 0.0;
    p.sigma2.value = 1e-5;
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
    p.report_level.value = 0;
    p.debug_level.value = 0;
    p.fps_history.value = 10;
    p.fps_metric.value = DistanceMetricType::EMD;
    return p;
}

bool loadObs(const std::string& path, gpr::Observation& obs)
{
    std::ifstream in(path);
    if (!in) return false;
    gpr::Index_t rows = 0, cols = 0;
    in >> rows >> cols;
    obs.clear();
    obs.R.resize(rows, cols);
    obs.E.resize(rows, 1);
    obs.G.resize(rows, cols);
    for (gpr::Index_t r = 0; r < rows; ++r) {
        for (gpr::Index_t c = 0; c < cols; ++c) in >> obs.R(r, c);
        in >> obs.E(r, 0);
        for (gpr::Index_t c = 0; c < cols; ++c) in >> obs.G(r, c);
    }
    return static_cast<bool>(in);
}

bool loadQuery(const std::string& path, gpr::Index_t cols, gpr::Coord& q)
{
    std::ifstream in(path);
    if (!in) return false;
    q.resize(1, cols);
    for (gpr::Index_t c = 0; c < cols; ++c) in >> q(0, c);
    return static_cast<bool>(in);
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s pos.con dumpdir last_phase [nu]\n",
                     argv[0]);
        return 2;
    }
    const ConData con = readCon(argv[1]);
    const std::string dumpdir = argv[2];
    const int last_phase = std::atoi(argv[3]);
    const double nu = (argc > 4) ? std::atof(argv[4]) : 28.0;

    gpr::AtomsConfiguration atoms_config = makeAtomsConfiguration(con);
    gpr::InputParameters params = publishedParameters(nu);

    gpr::GaussianProcessRegression model;
    model.initialize(params, atoms_config);

    for (int p = 0; p <= last_phase; ++p) {
        gpr::Observation all_obs;
        if (!loadObs(dumpdir + "/obs_p" + std::to_string(p) + ".txt",
                     all_obs))
            continue;

        const bool update_sexpat =
            p < 1 || atoms_config.n_pt > model.getSexpAtCovarianceFunction()
                                             ->getLengthScaleRef()
                                             .getNumCols();
        model.setHyperparameters(all_obs, atoms_config, update_sexpat);
        model.optimize(all_obs);

        const double magn =
            model.getSexpAtCovarianceFunction()->getMagnSigma2();
        auto& ls = model.getSexpAtCovarianceFunction()->getLengthScaleRef();
        std::printf("phase %d N=%d magnSigma2=%.6g ls=[", p,
                    all_obs.R.getNumRows(), magn);
        for (gpr::Index_t k = 0; k < ls.getNumCols(); ++k)
            std::printf("%s%.6g", k ? " " : "", ls(0, k));
        std::printf("]");

        gpr::Coord q;
        if (loadQuery(dumpdir + "/query_p" + std::to_string(p) + ".txt",
                      all_obs.R.getNumCols(), q)) {
            gpr::Observation probe;
            probe.R = q;
            model.calculatePotential(probe);
            double fmax = 0.0;
            for (gpr::Index_t c = 0; c < probe.G.getNumCols(); ++c) {
                const double a = std::abs(probe.G(0, c));
                if (a > fmax) fmax = a;
            }
            std::printf(" pubfit_query_Fmax=%.6g E=%.6g", fmax,
                        probe.E(0, 0));
        }
        std::printf("\n");
    }
    return 0;
}
