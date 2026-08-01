// Twin of fitcmp: fit THIS tree's GaussianProcessRegression on the same
// per-phase observation dumps, sequentially, with the fleet's configuration,
// and predict at the same handback queries. Environment toggles bisect the
// fit-path differences against the published implementation:
//   FIT_FULLREFITS=0   keep the stationarity skip and warm-start cap
//   FIT_REFRESH=1      refresh const-kernel and sqrt-t prior scales per phase
//   FIT_NOFLOOR=1      skip the lengthscale floor the dimer installs
//   FIT_HISTORY=<n>    fps history (default 10, the fleet's)
//
// Usage: fitcmp_ours <pos.con> <dumpdir> <last_phase> [prior_nu]
#include <mpi.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "managers/io/CapnProtoManager.h"
#include "managers/io/ReadConLoader.h"
#include "readcon-core.h"
#include "structures/Structures.h"

namespace {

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

bool envFlag(const char* name, bool fallback)
{
    const char* v = std::getenv(name);
    if (v == nullptr) return fallback;
    return std::string(v) != "0";
}

}  // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    if (argc < 5) {
        std::fprintf(stderr,
                     "usage: %s pos.con params.bin dumpdir last_phase\n",
                     argv[0]);
        return 2;
    }
    const std::string params_bin = argv[2];
    const std::string dumpdir = argv[3];
    const int last_phase = std::atoi(argv[4]);

    gpr::InputParameters params;
    gpr::io::loadParametersFromCapnp(params_bin, params);
    if (const char* hist = std::getenv("FIT_HISTORY"))
        params.fps_history.value = std::atoi(hist);

    readcon::RKRConFrame* frame = readcon::rkr_read_first_frame(argv[1]);
    if (frame == nullptr) return 2;
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    if (cf == nullptr) return 2;
    gpr::AtomsConfiguration atoms_config;
    gpr::Coord R_init;
    gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms_config, R_init,
                                             params);
    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);

    gpr::GaussianProcessRegression model;
    model.initialize(params, atoms_config);
    model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
    model.setUseZBLPriorMean(false);
    // The fleet runs --hyperparameter-mode scg --uncertainty-mode map; the
    // library default is INLA, a different fit path entirely.
    model.setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::SCG);
    if (!envFlag("FIT_PUBCEIL", true)) model.setPublishedMagnCeiling(false);
    if (!envFlag("FIT_NOFLOOR", false)) model.setLengthscaleFloor(0.4);
    if (envFlag("FIT_FULLREFITS", true)) {
        model.setObjectiveStationaritySkipAuto(false);
        model.setWarmStartMaxIterations(0);
    }
    const bool refresh = envFlag("FIT_REFRESH", false);

    for (int p = 0; p <= last_phase; ++p) {
        gpr::Observation all_obs;
        if (!loadObs(dumpdir + "/obs_p" + std::to_string(p) + ".txt",
                     all_obs)) {
            std::fprintf(stderr, "load failed for phase %d\n", p);
            continue;
        }
        std::fprintf(stderr, "loaded phase %d N=%ld\n", p,
                     static_cast<long>(all_obs.R.rows()));

        const bool update_sexpat =
            p < 1 || atoms_config.n_pt >
                         model.getSexpAtCovarianceFunction()
                             .getLengthScaleRef()
                             .cols();
        model.setHyperparameters(all_obs, atoms_config, update_sexpat,
                                 refresh ? true : update_sexpat,
                                 refresh ? true : update_sexpat);
        model.optimize(all_obs);

        const double magn =
            model.getSexpAtCovarianceFunction().getMagnSigma2();
        const auto& ls =
            model.getSexpAtCovarianceFunction().getLengthScaleRef();
        std::printf("phase %d N=%ld magnSigma2=%.6g ls=[", p,
                    static_cast<long>(all_obs.R.rows()), magn);
        for (Eigen::Index k = 0; k < ls.cols(); ++k)
            std::printf("%s%.6g", k ? " " : "", ls(0, k));
        std::printf("]");

        gpr::Coord q;
        if (loadQuery(dumpdir + "/query_p" + std::to_string(p) + ".txt",
                      all_obs.R.cols(), q)) {
            gpr::Observation probe;
            probe.R = q;
            model.calculatePotential(probe);
            double fmax = 0.0;
            for (Eigen::Index c = 0; c < probe.G.cols(); ++c) {
                const double a = std::abs(probe.G(0, c));
                if (a > fmax) fmax = a;
            }
            std::printf(" ourfit_query_Fmax=%.6g E=%.6g", fmax, probe.E(0, 0));
        }
        std::printf("\n");
    }
    MPI_Finalize();
    return 0;
}
