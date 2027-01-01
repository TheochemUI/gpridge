// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "../../../gpr/neb/RgMinMode.h"
#include "../../../gpr/neb/RgSellaMin.h"
#include "../../../gpr/neb/RgSellaSaddle.h"
#include "../../../gpr/neb/RgsaddleBandEngine.h"
#include "../../../gpr/neb/RgsaddleClient.h"
#include "../../../gpr/neb/Session.h"
#include "../../../gpr/potentials/ActiveGP.h"

namespace {

static_assert(std::is_same_v<gpr_rgsaddle_version_t, rgsaddle_version_t>);
static_assert(
    std::is_same_v<gpr_rgsaddle_surface_request_t, rgsaddle_surface_request_t>);
static_assert(std::is_same_v<gpr_rgsaddle_surface_fn, rgsaddle_surface_fn>);
static_assert(
    std::is_same_v<gpr_rgsaddle_band_config_t, rgsaddle_band_config_t>);
static_assert(std::is_same_v<gpr_rgsaddle_report_t, rgsaddle_report_t>);
static_assert(std::is_same_v<gpr_rgsaddle_sella_min_config_t,
                             rgsaddle_sella_min_config_t>);
static_assert(
    std::is_same_v<gpr_rgsaddle_minmode_config_t, rgsaddle_minmode_config_t>);
static_assert(std::is_same_v<gpr_rgsaddle_sella_saddle_config_t,
                             rgsaddle_sella_saddle_config_t>);
static_assert(
    std::is_same_v<gpr_rgsaddle_index1_config_t, rgsaddle_index1_config_t>);
static_assert(
    std::is_same_v<gpr_rgsaddle_kappa_config_t, rgsaddle_kappa_config_t>);
static_assert(
    std::is_same_v<gpr_rgsaddle_kappa_report_t, rgsaddle_kappa_report_t>);
static_assert(std::is_same_v<gpr_rgsaddle_hessian_fn, rgsaddle_hessian_fn>);
static_assert(std::is_same_v<gpr_rgsaddle_topology_config_t,
                             rgsaddle_topology_config_t>);
static_assert(std::is_same_v<gpr_rgsaddle_hvp_fn, rgsaddle_minmode_hvp_fn>);
static_assert(
    std::is_same_v<gpr_rgsaddle_saddle_check_t, rgsaddle_saddle_check_t>);
static_assert(
    std::is_same_v<gpr_rgsaddle_saddle_index_t, rgsaddle_saddle_index_t>);
static_assert(std::is_same_v<gpr_rgsaddle_dlpack_workspace_t,
                             rgsaddle_dlpack_workspace_t>);
static_assert(sizeof(rgsaddle_force_gate_t) == sizeof(int32_t));
static_assert(std::is_same_v<gpr::neb::RgsaddleClient::Band, RgsaddleBand*>);
static_assert(
    std::is_same_v<gpr::neb::RgsaddleClient::SellaMin, RgsaddleSellaMin*>);
static_assert(std::is_same_v<gpr::neb::RgsaddleClient::SellaSaddle,
                             RgsaddleSellaSaddle*>);
static_assert(
    std::is_same_v<gpr::neb::RgsaddleClient::Index1, RgsaddleIndex1*>);
static_assert(
    std::is_same_v<gpr::neb::RgsaddleClient::MinMode, RgsaddleMinMode*>);
static_assert(std::is_same_v<gpr::neb::RgsaddleClient::Irc, RgsaddleIrc*>);
static_assert(std::is_same_v<decltype(&gpr::neb::activeGpRgsaddleSurface),
                             rgsaddle_surface_fn>);
static_assert(std::is_same_v<decltype(&gpr::neb::gprRgsaddleSurface),
                             rgsaddle_surface_fn>);
static_assert(
    std::is_same_v<decltype(&gpr::neb::gprRgsaddleHvp), gpr_rgsaddle_hvp_fn>);

gpr::AtomsConfiguration twoAtomConfig()
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 2;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions << 0.0, 0.0, 0.0, 0.74, 0.0, 0.0;
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(0);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    cfg.atoms_mov.positions.resize(1, 3 * n_atoms);
    cfg.atoms_mov.positions = cfg.positions;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

std::shared_ptr<gpr::neb::ActiveLearningSession> makeSession()
{
    auto session = std::make_shared<gpr::neb::ActiveLearningSession>();
    session->gp_setup = [](gpr::InputParameters& params,
                           gpr::AtomsConfiguration& atoms) {
        atoms = twoAtomConfig();
        params.gp_sigma2.value = 1e-4;
        params.jitter_sigma2.value = 1e-10;
        params.sigma2.value = 1e-8;
        params.magnSigma2.value = 1.0;
        params.report_level.value = 0;
    };
    session->initialise();
    return session;
}

struct MorseOracle {
    int operator()(long n_atoms, const double* R, const int*, const double*,
                   double* energy, double* forces) const
    {
        const double De = 0.1, a = 1.7, re = 0.74;
        const double dx = R[3] - R[0];
        const double dy = R[4] - R[1];
        const double dz = R[5] - R[2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double ex = std::exp(-a * (r - re));
        *energy = De * (1.0 - ex) * (1.0 - ex);
        const double dEdr = 2.0 * De * a * ex * (1.0 - ex);
        for (long i = 0; i < 3 * n_atoms; ++i)
            forces[i] = 0.0;
        if (r > 1e-12) {
            for (int c = 0; c < 3; ++c) {
                const double u = ((c == 0 ? dx : c == 1 ? dy : dz) / r);
                forces[c] = dEdr * u;
                forces[3 + c] = -dEdr * u;
            }
        }
        return 0;
    }
};

const int kZ[2] = {1, 1};
const double kBox[9] = {25.0, 0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0, 25.0};

}  // namespace

TEST(RgMinMode, OciBurstKindIsDimerNotLanczos)
{
    using Kind = gpr::neb::RgMinMode::Kind;
    EXPECT_EQ(gpr::neb::RgMinMode::kOciBurstKind, Kind::Dimer);
    EXPECT_NE(gpr::neb::RgMinMode::kOciBurstKind, Kind::Lanczos);
    EXPECT_EQ(static_cast<int>(Kind::Dimer), 0);
    EXPECT_EQ(static_cast<int>(Kind::Lanczos), 1);
}

TEST(RgMinMode, IndexTestKindDefaultIsLanczosAndDimerIsSelectable)
{
    using Kind = gpr::neb::RgMinMode::Kind;
    EXPECT_EQ(gpr::neb::RgMinMode::indexTestKind(nullptr), Kind::Lanczos);
    EXPECT_EQ(gpr::neb::RgMinMode::indexTestKind(""), Kind::Lanczos);
    EXPECT_EQ(gpr::neb::RgMinMode::indexTestKind("lanczos"), Kind::Lanczos);
    EXPECT_EQ(gpr::neb::RgMinMode::indexTestKind("dimer"), Kind::Dimer);
    EXPECT_EQ(gpr::neb::RgMinMode::indexTestKind("DIMER"), Kind::Lanczos);
}

TEST(RgMinMode, IndexTestUnresolvedUsesSelectedBudget)
{
    // --index-test dimer binds dest's 16-rotation budget;
    // lanczos binds 400. The Index-1 withhold must compare
    // report.rotations against that selected budget, not the
    // Lanczos constant, or a spent dimer prints yes/no from
    // an unconverged rotation.
    std::ifstream in("drivers/gprn/Run.cpp");
    if (!in.good())
        GTEST_SKIP() << "drivers/gprn/Run.cpp not at project_source_root";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("constexpr int kIndexTestRotations = 400;"),
              std::string::npos);
    EXPECT_NE(src.find("constexpr int kIndexTestDimerRotations = 16;"),
              std::string::npos);
    EXPECT_NE(src.find("? kIndexTestDimerRotations"), std::string::npos);
    EXPECT_NE(src.find(": kIndexTestRotations;"), std::string::npos);
    EXPECT_NE(src.find("report.rotations >= index_rotations"),
              std::string::npos)
        << "unresolved check must use the selected index_rotations budget";
    EXPECT_EQ(src.find("report.rotations >= kIndexTestRotations"),
              std::string::npos)
        << "unresolved check must not hard-code the Lanczos 400 budget";
}

TEST(RgsaddleClientTest, SurfaceRefusesNullUser)
{
    rgsaddle_surface_request_t req{};
    req.version.major = RGSADDLE_ABI_MAJOR;
    req.n_images = 1;
    req.n_atoms = 1;
    double pos[3] = {};
    double e[1] = {};
    double g[3] = {};
    req.positions = pos;
    req.energies = e;
    req.gradients = g;
    EXPECT_EQ(gpr::neb::activeGpRgsaddleSurface(nullptr, &req), -1);
    gpr::neb::ActiveGpRgsaddleUser user;
    EXPECT_EQ(gpr::neb::activeGpRgsaddleSurface(&user, &req), -1);
}

TEST(RgsaddleClientTest, ActiveGpSurfaceServesMorseForce)
{
    auto session = makeSession();
    MorseOracle oracle;
    pot::ActiveGP gp(
        session,
        [&oracle](long n, const double* R, const int* Z, const double* box,
                  double* U, double* F) { return oracle(n, R, Z, box, U, F); });
    std::vector<double> R = {0.0, 0.0, 0.0, 0.80, 0.0, 0.0};
    gpr::neb::ActiveGpRgsaddleUser user;
    user.gp = &gp;
    user.atomic_nrs = kZ;
    user.box = kBox;
    rgsaddle_surface_request_t req{};
    req.version.major = RGSADDLE_ABI_MAJOR;
    req.n_images = 1;
    req.n_atoms = 2;
    double e[1] = {0.0};
    double g[6] = {};
    req.positions = R.data();
    req.energies = e;
    req.gradients = g;
    ASSERT_EQ(gpr::neb::activeGpRgsaddleSurface(&user, &req), 0);
    EXPECT_TRUE(std::isfinite(e[0]));
    double F[6] = {};
    double U = 0.0;
    double var = 0.0;
    ASSERT_EQ(gp.force(2, R.data(), kZ, F, &U, &var, kBox), 0);
    EXPECT_NEAR(e[0], U, 1e-12);
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(g[k], -F[k], 1e-12);
}

TEST(RgsaddleClientTest, SurrogateEvaluatesABandInOnePrediction)
{
    auto session = makeSession();
    const double positions[] = {0, 0, 0, 0.72, 0.03, 0.01,
                                0, 0, 0, 0.79, 0.02, 0.06,
                                0, 0, 0, 0.84, 0.05, 0.07};
    for (const int i: {0, 2}) {
        double energy, forces[6];
        const double* row = positions + 6 * i;
        ASSERT_EQ(MorseOracle{}(2, row, kZ, kBox, &energy, forces), 0);
        session->appendObservation(Eigen::Map<const Eigen::VectorXd>(row, 6),
                                   energy,
                                   -Eigen::Map<Eigen::VectorXd>(forces, 6));
    }
    session->refreshCovarianceCache();
    gpr::neb::GprRgsaddleUser user{&session->gp};
    double energies[3] = {};
    double gradients[18] = {};
    rgsaddle_surface_request_t req{};
    req.version.major = RGSADDLE_ABI_MAJOR;
    req.n_images = 3;
    req.n_atoms = 2;
    req.positions = positions;
    req.energies = energies;
    req.gradients = gradients;
    const auto calls = session->gp.getNumberOfPotentialCalls();
    ASSERT_EQ(gpr::neb::gprRgsaddleSurface(&user, &req), RGSADDLE_OK);
    EXPECT_EQ(session->gp.getNumberOfPotentialCalls() - calls, 1u);
    for (int i = 0; i < 3; ++i) {
        gpr::Observation row;
        row.R = Eigen::Map<const Eigen::RowVectorXd>(positions + 6 * i, 6);
        session->gp.calculatePotentialDispatched(row);
        EXPECT_NEAR(energies[i], row.E(0, 0), 1e-12);
        for (int k = 0; k < 6; ++k)
            EXPECT_NEAR(gradients[6 * i + k], row.G(0, k), 1e-12);
    }

    // A per-image request still carries the length of the enclosing band.
    double energy, gradient[6];
    req.flags = RGSADDLE_REQ_ONE_IMAGE;
    req.image = 1;
    req.positions = positions + 6;
    req.energies = &energy;
    req.gradients = gradient;
    ASSERT_EQ(gpr::neb::gprRgsaddleSurface(&user, &req), RGSADDLE_OK);
    EXPECT_NEAR(energy, energies[1], 1e-12);
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(gradient[k], gradients[6 + k], 1e-12);

    req.flags = 0;
    req.n_images = std::numeric_limits<int64_t>::max();
    EXPECT_EQ(gpr::neb::gprRgsaddleSurface(&user, &req), RGSADDLE_SHAPE);
}

TEST(RgsaddleClientTest, InvalidBandCannotAcquireAnObservation)
{
    auto session = makeSession();
    pot::ActiveGP gp(session, MorseOracle{});
    gpr::neb::ActiveGpRgsaddleUser user;
    user.gp = &gp;
    user.atomic_nrs = kZ;
    user.box = kBox;
    double positions[] = {0, 0,   0, 0.8,
                          0, 0,   0, 0,
                          0, 0.9, 0, std::numeric_limits<double>::quiet_NaN()};
    double energies[] = {42, 43};
    double gradients[12] = {};
    rgsaddle_surface_request_t req{};
    req.version.major = RGSADDLE_ABI_MAJOR;
    req.n_images = 2;
    req.n_atoms = 2;
    req.positions = positions;
    req.energies = energies;
    req.gradients = gradients;
    EXPECT_EQ(gpr::neb::activeGpRgsaddleSurface(&user, &req),
              RGSADDLE_NON_FINITE);
    EXPECT_EQ(gp.oracleCalls(), 0);
    EXPECT_EQ(gp.trainingSize(), 0);
    EXPECT_DOUBLE_EQ(energies[0], 42);
    EXPECT_DOUBLE_EQ(energies[1], 43);
    for (double g: gradients)
        EXPECT_DOUBLE_EQ(g, 0);
}

TEST(RgsaddleClientTest, LoadsWhenLibrarySet)
{
    gpr::neb::RgsaddleClient client;
    ASSERT_TRUE(client.load()) << client.lastMessage();
    EXPECT_TRUE(client.loaded());
    EXPECT_EQ(client.abiMajor(), RGSADDLE_ABI_MAJOR);
    EXPECT_GE(client.abiMinor(), gpr::neb::RgsaddleClient::kMinimumAbiMinor);
    ASSERT_TRUE(client.hasKappaDimer());
    const double gradient[3] = {3.0, 0.0, 0.0};
    const double mode[3] = {1.0, 0.0, 0.0};
    const auto hvp = [](void*, int64_t n, const double* v, double* hv) -> int {
        if (n != 3) return -1;
        hv[0] = -4.0 * v[0];
        hv[1] = 2.0 * v[1];
        hv[2] = 6.0 * v[2];
        return 0;
    };
    rgsaddle_kappa_config_t cfg{
        {RGSADDLE_ABI_MAJOR, 13}, 5.0, 1e-6, 100, 12, 14};
    rgsaddle_kappa_report_t report{};
    double force[3] = {};
    ASSERT_EQ(client.kappaDimerForce(&cfg, 3, gradient, mode, 0, nullptr, hvp,
                                     nullptr, force, &report),
              0);
    EXPECT_NEAR(report.kappa, -2.0 / 3.0, 1e-8);
    EXPECT_EQ(report.tangent_dimension, 2);
    EXPECT_GT(force[0], 0.0);

    ASSERT_TRUE(client.hasIndex1());
    const rgsaddle_index1_config_t index_config{
        RGSADDLE_VERSION_INIT, 0, 0, 1, 0.125, 0.0, 1e-4};
    const double position[3] = {0.0, 0.25, 0.0};
    const double hessian[9] = {2.0, 0.0, 0.0, 0.0, -8.0, 0.0, 0.0, 0.0, 45.0};
    const double masses[3] = {1.0, 4.0, 9.0};
    const auto free_session = [&client](RgsaddleIndex1* session) {
        client.index1Free(session);
    };
    std::unique_ptr<RgsaddleIndex1, decltype(free_session)> session(
        client.index1Create(&index_config, 1, position, hessian, masses),
        free_session);
    ASSERT_NE(session.get(), nullptr);
    int calls = 0;
    const rgsaddle_surface_fn surface =
        [](void* user, rgsaddle_surface_request_t* req) -> rgsaddle_status_t {
        if (req == nullptr || req->n_images != 1 || req->n_atoms != 1 ||
            req->positions == nullptr || req->energies == nullptr ||
            req->gradients == nullptr) {
            return RGSADDLE_SHAPE;
        }
        ++*static_cast<int*>(user);
        const double* x = req->positions;
        req->energies[0] =
            2.0 * x[0] * x[0] - 8.0 * x[1] * x[1] + 45.0 * x[2] * x[2];
        req->gradients[0] = 4.0 * x[0];
        req->gradients[1] = -16.0 * x[1];
        req->gradients[2] = 90.0 * x[2];
        return RGSADDLE_OK;
    };
    rgsaddle_report_t index_report{};
    ASSERT_EQ(client.index1Step(session.get(), surface, &calls, &index_report),
              RGSADDLE_OK);
    EXPECT_DOUBLE_EQ(index_report.curvature, -2.0);
    double stepped[3] = {};
    ASSERT_EQ(client.index1Position(session.get(), stepped), RGSADDLE_OK);
    EXPECT_DOUBLE_EQ(stepped[0], 0.0);
    EXPECT_NEAR(stepped[1], 0.125, 1e-14);
    EXPECT_DOUBLE_EQ(stepped[2], 0.0);
    EXPECT_EQ(calls, 2);
    ASSERT_EQ(client.index1Step(session.get(), surface, &calls, &index_report),
              RGSADDLE_OK);
    EXPECT_NEAR(index_report.curvature, -4.0, 1e-12);
    EXPECT_EQ(calls, 3);
}

TEST(RgsaddleClientTest, ProductionGpnebConstructsRgRgsaddle)
{
    // rg-saddle is opt-in. rgmin L-BFGS stays the production default
    // when USE_RGMIN; InternalLbfgs remains the parity construction.
    std::ifstream in("gpr/neb/GPNEB.cpp");
    if (!in.good()) GTEST_SKIP() << "GPNEB.cpp not at project_source_root";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("RgsaddleBandEngine rgsaddle_engine"),
              std::string::npos);
    EXPECT_NE(src.find("BandEngineKind::Rgsaddle"), std::string::npos);
    EXPECT_NE(src.find("RgLbfgsEngine rg_lbfgs_engine"), std::string::npos);
    EXPECT_NE(src.find("InternalLbfgsEngine band_optimizer"),
              std::string::npos);
}

TEST(RgsaddleClientTest, RgsaddleConstructsWithoutUseRgmin)
{
    // rg-saddle needs librgsaddle, not rgmin. The no-rgmin
    // refusal is rg-lbfgs / rg-fire only.
    std::ifstream in("gpr/neb/GPNEB.cpp");
    if (!in.good()) GTEST_SKIP() << "GPNEB.cpp not at project_source_root";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    const auto rg_rgs = src.find("RgsaddleBandEngine rgsaddle_engine");
    const auto rg_fire = src.find("RgFireEngine rg_fire_engine");
    ASSERT_NE(rg_rgs, std::string::npos);
    ASSERT_NE(rg_fire, std::string::npos);
    EXPECT_LT(rg_rgs, rg_fire)
        << "rg-saddle must be constructed outside the rgmin "
           "USE_RGMIN block";
    EXPECT_EQ(src.find("band_engine != GPNEBConfig::BandEngineKind::"
                       "InternalLbfgs"),
              std::string::npos)
        << "no-rgmin refusal must not treat rg-saddle as rgmin";
    EXPECT_NE(src.find("band_engine == GPNEBConfig::BandEngineKind::RgLbfgs"),
              std::string::npos);
    EXPECT_NE(src.find("band_engine == GPNEBConfig::BandEngineKind::RgFire"),
              std::string::npos);
    EXPECT_EQ(src.find("#include \"RgsaddleBandEngine.h\"\n"
                       "#include \"RgsaddleClient.h\"\n#endif"),
              std::string::npos)
        << "Rgsaddle headers must not sit inside #ifdef USE_RGMIN";
}

TEST(RgsaddleClientTest, UnknownBandEngineErrorListsRgRgsaddle)
{
    std::ifstream in("drivers/gprn/NebConfig.cpp");
    if (!in.good())
        GTEST_SKIP() << "drivers/gprn/NebConfig.cpp not at project_source_root";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("unknown --neb-band-engine: "), std::string::npos);
    EXPECT_NE(src.find("(internal-lbfgs|rg-lbfgs|rg-fire|rg-saddle|"
                       "rg-saddle-rtr|rg-saddle-ode12r|"
                       "rg-saddle-ode12r-exp)"),
              std::string::npos);
}

TEST(RgsaddleClientTest, CliReferenceNamesRgRgsaddle)
{
    std::ifstream in("docs/cli_reference.md");
    if (!in.good())
        GTEST_SKIP() << "docs/cli_reference.md not at project_source_root";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("`--neb-band-engine <kind>`"), std::string::npos);
    EXPECT_NE(src.find("rg-saddle (rgsaddle BandSession"), std::string::npos);
    EXPECT_NE(src.find("`--rgsaddle-refine <bool>`"), std::string::npos);
    EXPECT_NE(src.find("`--sella-min <bool>`"), std::string::npos);
    EXPECT_NE(src.find("settle with rgsaddle SellaMin"), std::string::npos);
    EXPECT_EQ(src.find("`rg-fire` is rgmin FIRE2 (eOn's band default; "
                       "the NEB force is non-conservative). `internal-lbfgs` "
                       "is the parity harness."),
              std::string::npos)
        << "--neb-band-engine row must name rg-saddle";
}

TEST(RgsaddleClientTest, BandEngineKindDocstringNamesRgRgsaddle)
{
    std::ifstream in("python/gpridge/_core.cpp");
    if (!in.good()) GTEST_SKIP() << "_core.cpp not at project_source_root";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("BandEngineKind"), std::string::npos);
    EXPECT_NE(src.find(".def_rw(\"band_engine\""), std::string::npos);
    EXPECT_NE(src.find("Rgsaddle is the linked rgsaddle library."),
              std::string::npos);
    EXPECT_EQ(src.find("RgFire is rgmin FIRE2.\")"), std::string::npos)
        << "band_engine field help must name Rgsaddle";
}

TEST(RgsaddleClientTest, RejectedRebindKeepsTheAcceptedPosition)
{
    using namespace gpr::neb;
    RgsaddleClient client;
    ASSERT_TRUE(client.load()) << client.lastMessage();
    const double start[3] = {0.25, 0.0, 0.0};
    const double mode[3] = {1.0, 0.0, 0.0};
    const double masses[3] = {1.0, 1.0, 1.0};
    const auto check = [&](auto& session) {
        double out[3] = {};
        EXPECT_EQ(session.nAtoms(), 1);
        ASSERT_TRUE(session.position(out));
        for (int i = 0; i < 3; ++i)
            EXPECT_EQ(out[i], start[i]);
    };
    const auto sella = [&](auto& session) {
        ASSERT_TRUE(session.bind(client, 1, start, masses, 1e-3));
        EXPECT_FALSE(
            session.bind(client, 1, mode, masses, 1e-3, RGSADDLE_FORCE_MW_L2));
        check(session);
    };
    RgSellaMin minimum;
    RgSellaSaddle saddle;
    sella(minimum);
    sella(saddle);
    RgMinMode dimer;
    ASSERT_TRUE(dimer.bind(client, 1, start, mode, 1e-3));
    EXPECT_FALSE(dimer.bind(client, 1, mode, mode, 1e-3, RgMinMode::Kind::Dimer,
                            RGSADDLE_FORCE_MW_L2));
    check(dimer);
}

TEST(RgsaddleClientTest, EachSearchNormHasAnExplicitForceGate)
{
    using gpr::neb::rgsaddleForceGate;
    EXPECT_EQ(rgsaddleForceGate(ConvergenceNormType::L2_NORM),
              RGSADDLE_FORCE_L2);
    EXPECT_EQ(rgsaddleForceGate(ConvergenceNormType::LINF_NORM),
              RGSADDLE_FORCE_LINF);
    EXPECT_EQ(rgsaddleForceGate(ConvergenceNormType::MAX_FORCE_ON_ATOM),
              RGSADDLE_FORCE_MAX_ATOM);
    EXPECT_THROW(rgsaddleForceGate(static_cast<ConvergenceNormType>(-1)),
                 std::invalid_argument);
}

TEST(RgsaddleClientTest, BandRefusesUnknownMethod)
{
    using Band = gpr::neb::detail::RgsaddleBandEngine;
    gpr::neb::RgsaddleClient client;
    ASSERT_TRUE(client.load()) << client.lastMessage();
    const double positions[9] = {0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.6, 0.0, 0.0};
    Band engine;
    EXPECT_FALSE(
        engine.bind(client, 3, 1, positions, static_cast<Band::Method>(-1)));
    EXPECT_FALSE(
        engine.bind(client, 3, std::numeric_limits<int64_t>::max(), positions));
    EXPECT_FALSE(
        engine.bind(client, 3, 1, std::vector<double>(8), Band::Method::Fire));
}

TEST(RgsaddleClientTest, AppliesTrialThroughStepPositions)
{
    std::ifstream in("gpr/neb/RgsaddleBandEngine.h");
    ASSERT_TRUE(in.good()) << "cannot read gpr/neb/RgsaddleBandEngine.h "
                              "from meson project_source_root workdir";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("objective.stepPositions(before"), std::string::npos)
        << "rgsaddle trial x must go through host stepPositions";
    EXPECT_EQ(src.find("setPositions(after)"), std::string::npos)
        << "rgsaddle must not plant raw rgmin trial x";
}

TEST(RgsaddleClientTest, PeriodicBandProjectsOnlyTheMovingAtoms)
{
    gpr::neb::GPNEBConfig config;
    config.band_engine = gpr::neb::GPNEBConfig::BandEngineKind::Rgsaddle;
    config.spring_constant = 2.5;
    config.moving_atoms = {0, 1};
    config.cell = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    gpr::EigenMatrix images(3, 6);
    images << 0, 2, 0, 9.6, 0, 0, 0, 2, 0, 0.1, 0, 0, 0, 2, 0, 1.6, 0, 0;
    gpr::neb::NEBPath path(images, config.spring_constant);
    path.setPeriodicCell(config.cell);
    path.setMovingAtoms(config.moving_atoms);
    gpr::neb::detail::NEBBandObjective objective(path, [] { return true; });
    gpr::neb::RgsaddleClient client;
    gpr::neb::detail::RgsaddleBandEngine engine;
    ASSERT_TRUE(engine.bind(client, path, config, false));
    engine.setSurface(
        [](void*, rgsaddle_surface_request_t* req) {
            // A force on the fixed substrate cannot enter the band residual.
            for (int64_t i = 0; i < req->n_images; ++i) {
                const double x = req->positions[6 * i + 3];
                const double k = std::acos(-1.0) / 5.0;
                req->energies[i] = std::sin(k * x);
                Eigen::Map<Eigen::VectorXd> g(req->gradients + 6 * i, 6);
                g << 0, 100, 0, k * std::cos(k * x), 0, 0;
            }
            return RGSADDLE_OK;
        },
        nullptr);
    ASSERT_TRUE(engine.step(objective, config.lbfgs_max_move));
    const auto& middle = path.image(1).positions;
    EXPECT_EQ(middle.head<3>(), images.row(1).head<3>().transpose());
    const double x = middle[3];
    EXPECT_GT(x, 0.1);
    // The free atom sees the left endpoint at -0.4 across the cell face.
    EXPECT_NEAR(engine.lastMaxForce(),
                config.spring_constant * ((1.6 - x) - (x + 0.4)), 1e-12);
    EXPECT_EQ(path.image(0).positions, images.row(0).transpose());
    EXPECT_EQ(path.image(2).positions, images.row(2).transpose());
}

TEST(RgsaddleClientTest, HostActivationChangesSpringToClimbingForce)
{
    gpr::neb::GPNEBConfig config;
    config.band_engine = gpr::neb::GPNEBConfig::BandEngineKind::Rgsaddle;
    config.spring_constant = 1.5;
    gpr::EigenMatrix images(3, 3);
    images << -1, 0, 0, 0.2, 0, 0, 2, 0, 0;
    gpr::neb::RgsaddleClient client;
    gpr::neb::detail::RgsaddleBandEngine engine;
    engine.setSurface(
        [](void*, rgsaddle_surface_request_t* req) {
            for (int64_t i = 0; i < req->n_images; ++i) {
                const double x = req->positions[3 * i];
                req->energies[i] = -x * x;
                Eigen::Map<Eigen::Vector3d> g(req->gradients + 3 * i);
                g << -2 * x, 0, 0;
            }
            return RGSADDLE_OK;
        },
        nullptr);
    for (const bool climbing: {false, true}) {
        gpr::neb::NEBPath path(images, config.spring_constant);
        gpr::neb::detail::NEBBandObjective objective(path, [] { return true; });
        ASSERT_TRUE(engine.bind(client, path, config, climbing));
        ASSERT_TRUE(engine.step(objective, config.lbfgs_max_move));
        const double x = path.image(1).positions[0];
        if (climbing) {
            EXPECT_LT(x, 0.2);
            EXPECT_NEAR(engine.lastMaxForce(), 2 * x, 1e-12);
        } else {
            EXPECT_GT(x, 0.2);
            EXPECT_NEAR(engine.lastMaxForce(), 1.5 * (1 - 2 * x), 1e-12);
        }
    }
}

TEST(RgsaddleClientTest, HostRetractsRgTrial)
{
    class Retract : public gpr::neb::detail::GlobalLBFGSObjective {
    public:
        explicit Retract(Eigen::VectorXd x) : x_(std::move(x)), start_(x_) { }
        [[nodiscard]] Eigen::VectorXd positions() const override
        {
            return x_;
        }
        [[nodiscard]] Eigen::VectorXd force() const override
        {
            return -x_;
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            bool from_step = false;
            for (const auto& r: retracted) {
                if (positions.isApprox(r, 1e-14)) {
                    from_step = true;
                    break;
                }
            }
            if (!from_step && !positions.isApprox(start_, 1e-14)) {
                wrote_raw_dest_trial = true;
            }
            x_ = positions;
        }
        bool refresh(bool) override
        {
            return true;
        }
        [[nodiscard]] Eigen::Index imageDof() const override
        {
            return 3;
        }
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            ++step_calls;
            Eigen::VectorXd out = positions + 0.5 * step;
            retracted.push_back(out);
            return out;
        }
        mutable int step_calls = 0;
        mutable std::vector<Eigen::VectorXd> retracted;
        bool wrote_raw_dest_trial = false;

    private:
        Eigen::VectorXd x_;
        Eigen::VectorXd start_;
    };

    gpr::neb::RgsaddleClient client;
    ASSERT_TRUE(client.load()) << client.lastMessage();
    const int64_t n_images = 3;
    const int64_t n_atoms = 1;
    double pos[9] = {0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.6, 0.0, 0.0};
    gpr::neb::detail::RgsaddleBandEngine engine;
    ASSERT_TRUE(engine.bind(client, n_images, n_atoms, pos));
    auto surface = [](void*,
                      rgsaddle_surface_request_t* req) -> rgsaddle_status_t {
        if (req == nullptr || req->positions == nullptr ||
            req->energies == nullptr || req->gradients == nullptr) {
            return RGSADDLE_NULL_SESSION;
        }
        const long n_images = static_cast<long>(req->n_images);
        const long n_atoms = static_cast<long>(req->n_atoms);
        for (long s = 0; s < n_images; ++s) {
            const double* p = req->positions + s * 3 * n_atoms;
            double* g = req->gradients + s * 3 * n_atoms;
            double e = 0.0;
            for (long a = 0; a < n_atoms; ++a) {
                const double x = p[3 * a];
                const double y = p[3 * a + 1];
                const double z = p[3 * a + 2];
                e += 0.5 * (x * x + y * y + z * z);
                g[3 * a] = x;
                g[3 * a + 1] = y;
                g[3 * a + 2] = z;
            }
            req->energies[s] = e;
        }
        return RGSADDLE_OK;
    };
    engine.setSurface(surface, nullptr);
    Retract interiors(Eigen::Map<Eigen::VectorXd>(pos + 3, 3));
    ASSERT_TRUE(engine.step(interiors, 0.2));
    EXPECT_FALSE(interiors.wrote_raw_dest_trial)
        << "rgsaddle planted unretracted rgmin trial x";
    EXPECT_GE(interiors.step_calls, 1);
}

TEST(RgsaddleClientTest, AutoInternalSellaWithAnalyticHvpAndSeed)
{
    gpr::neb::RgsaddleClient client;
    ASSERT_TRUE(client.load()) << client.lastMessage();
    EXPECT_GE(client.abiMinor(), 88u);
    EXPECT_TRUE(client.hasSellaAutoInternal());
    EXPECT_TRUE(client.hasSellaAutoInternalFrozen());
    EXPECT_TRUE(client.hasSaddleIndexModes());
    EXPECT_TRUE(client.hasSaddleIndexBatched());
    EXPECT_TRUE(client.hasDlpackStepping());

    const std::array<double, 9> pos = {0.0,   0.0, 0.0, 0.96, 0.0,
                                       0.0,   -0.24, 0.93, 0.0};
    const std::array<double, 3> masses = {16.0, 1.0, 1.0};
    const std::array<uint8_t, 3> elements = {8, 1, 1};
    gpr_rgsaddle_topology_config_t topo{};
    ASSERT_EQ(client.topologyConfigDefault(&topo), RGSADDLE_OK);

    gpr::neb::RgSellaSaddle saddle;
    ASSERT_TRUE(saddle.bindAutoInternal(client, 3, pos.data(), masses.data(),
                                        elements.data(), 1e-4,
                                        RGSADDLE_FORCE_MAX_ATOM, 1, nullptr,
                                        &topo));
    EXPECT_TRUE(saddle.isInternal());
    EXPECT_EQ(client.orderOneSessionKind(), 1);

    struct QuadSurface {
        std::array<double, 9> ref;
        std::array<double, 9> diag;
        int hvp_calls = 0;
    } ctx{pos, {-1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 2.5, 3.5, 4.5}, 0};

    auto hvp = [](void* user, int64_t n_dof, const double*, const double* v,
                  double* action) -> int {
        auto* q = static_cast<QuadSurface*>(user);
        ++q->hvp_calls;
        for (int64_t i = 0; i < n_dof; ++i)
            action[i] = q->diag[static_cast<std::size_t>(i)] * v[i];
        return RGSADDLE_OK;
    };
    auto surface = [](void* user,
                      rgsaddle_surface_request_t* req) -> rgsaddle_status_t {
        auto* q = static_cast<QuadSurface*>(user);
        for (int64_t s = 0; s < req->n_images; ++s) {
            const double* p = req->positions + s * 9;
            double* g = req->gradients + s * 9;
            double e = 0.0;
            for (int i = 0; i < 9; ++i) {
                const double d =
                    p[i] - q->ref[static_cast<std::size_t>(i)] +
                    (i == 3 ? 0.03 : 0.0);
                e += 0.5 * q->diag[static_cast<std::size_t>(i)] * d * d;
                g[i] = q->diag[static_cast<std::size_t>(i)] * d;
            }
            req->energies[s] = e;
        }
        return RGSADDLE_OK;
    };

    const std::array<double, 9> seed = {1.0, 0.0, 0.0, -1.0, 0.0,
                                        0.0, 0.0, 0.0, 0.0};
    ASSERT_TRUE(saddle.setHvp(hvp, &ctx));
    EXPECT_TRUE(saddle.seedMode(seed.data(), -1.0));

    gpr_rgsaddle_report_t report{};
    ASSERT_TRUE(saddle.step(surface, &ctx, report));
    std::array<double, 9> moved{};
    ASSERT_TRUE(saddle.position(moved.data()));
    EXPECT_GT(ctx.hvp_calls, 0);
}

TEST(RgsaddleClientTest, SaddleIndexWithModesAnalyticHvpZeroGradientCalls)
{
    gpr::neb::RgsaddleClient client;
    ASSERT_TRUE(client.load()) << client.lastMessage();

    const std::array<double, 9> pos = {0.0,  0.0, 0.0, 1.2, 0.1,
                                       0.0,  0.2, 1.1, 0.05};
    const std::array<double, 9> zero_grad = {};
    struct QuadDiag {
        std::array<double, 9> diag;
        int hvp_calls = 0;
    };
    auto hvp = [](void* user, int64_t n_dof, const double*, const double* v,
                  double* action) -> int {
        auto* q = static_cast<QuadDiag*>(user);
        ++q->hvp_calls;
        for (int64_t i = 0; i < n_dof; ++i)
            action[i] = q->diag[static_cast<std::size_t>(i)] * v[i];
        return RGSADDLE_OK;
    };

    gpr_rgsaddle_saddle_check_t check{};
    ASSERT_EQ(client.saddleCheckDefault(&check), RGSADDLE_OK);
    check.lowest = 4;
    check.max_actions = 40;

    QuadDiag index2{{0.0, 0.0, 0.0, -2.0, -0.5, 1.0, 2.0, 3.0, 4.0}, 0};
    const std::array<uint8_t, 3> fixed = {1, 0, 0};
    gpr_rgsaddle_saddle_index_t out{};
    std::array<double, 4> curvatures{};
    std::array<double, 4 * 9> modes{};
    ASSERT_EQ(client.saddleIndexWithModes(
                  &check, 3, pos.data(), zero_grad.data(), nullptr,
                  fixed.data(), nullptr, nullptr, hvp, &index2, &out,
                  curvatures.data(), 4, modes.data(), 4),
              RGSADDLE_OK);
    EXPECT_EQ(out.certified, 1);
    EXPECT_EQ(out.index, 2);
    EXPECT_EQ(out.evaluations, 0);
    EXPECT_GT(index2.hvp_calls, 0);
    EXPECT_NEAR(curvatures[0], -2.0, 1e-4);
    EXPECT_NEAR(curvatures[1], -0.5, 1e-4);
    EXPECT_GT(std::abs(modes[3]), 0.99);
    EXPECT_GT(std::abs(modes[9 + 4]), 0.99);
}

TEST(RgsaddleClientTest, SaddleIndexWithModesBatchedHvpAndSurface)
{
    gpr::neb::RgsaddleClient client;
    ASSERT_TRUE(client.load()) << client.lastMessage();
    ASSERT_TRUE(client.hasSaddleIndexBatched());

    const std::array<double, 9> pos = {0.0,  0.0, 0.0, 1.2, 0.1,
                                       0.0,  0.2, 1.1, 0.05};
    const std::array<double, 9> zero_grad = {};
    const std::array<uint8_t, 3> fixed = {1, 0, 0};

    struct BatchQuad {
        std::array<double, 9> ref;
        std::array<double, 9> diag;
        int batch_calls = 0;
        int max_batch = 0;
        int total_items = 0;
    };

    auto hvp_batch = [](void* user, int64_t n_dirs, int64_t n_dof,
                        const double*, const double* dirs,
                        double* actions) -> int {
        auto* q = static_cast<BatchQuad*>(user);
        ++q->batch_calls;
        if (n_dirs > q->max_batch) q->max_batch = static_cast<int>(n_dirs);
        q->total_items += static_cast<int>(n_dirs);
        for (int64_t k = 0; k < n_dirs; ++k) {
            for (int64_t i = 0; i < n_dof; ++i) {
                actions[k * n_dof + i] =
                    q->diag[static_cast<std::size_t>(i)] * dirs[k * n_dof + i];
            }
        }
        return RGSADDLE_OK;
    };

    auto surface_batch =
        [](void* user, rgsaddle_surface_request_t* req) -> rgsaddle_status_t {
        auto* q = static_cast<BatchQuad*>(user);
        const int64_t n =
            (req->flags & RGSADDLE_REQ_ONE_IMAGE) ? 1 : req->n_images;
        ++q->batch_calls;
        if (n > q->max_batch) q->max_batch = static_cast<int>(n);
        q->total_items += static_cast<int>(n);
        for (int64_t s = 0; s < n; ++s) {
            const double* p = req->positions + s * 9;
            double* g = req->gradients + s * 9;
            double e = 0.0;
            for (int i = 0; i < 9; ++i) {
                const double d = p[i] - q->ref[static_cast<std::size_t>(i)];
                e += 0.5 * q->diag[static_cast<std::size_t>(i)] * d * d;
                g[i] = q->diag[static_cast<std::size_t>(i)] * d;
            }
            req->energies[s] = e;
        }
        return RGSADDLE_OK;
    };

    gpr_rgsaddle_saddle_check_t check{};
    ASSERT_EQ(client.saddleCheckDefault(&check), RGSADDLE_OK);
    check.block = 3;
    check.lowest = 4;
    check.max_actions = 40;

    BatchQuad hvp_ctx{pos, {0.0, 0.0, 0.0, -2.0, -0.5, 1.0, 2.0, 3.0, 4.0},
                      0,   0,
                      0};
    gpr_rgsaddle_saddle_index_t out_hvp{};
    std::array<double, 4> curv_hvp{};
    std::array<double, 4 * 9> modes_hvp{};
    ASSERT_EQ(client.saddleIndexWithModesBatched(
                  &check, 3, pos.data(), zero_grad.data(), nullptr,
                  fixed.data(), nullptr, nullptr, hvp_batch, &hvp_ctx, &out_hvp,
                  curv_hvp.data(), 4, modes_hvp.data(), 4),
              RGSADDLE_OK);
    EXPECT_EQ(out_hvp.certified, 1);
    EXPECT_EQ(out_hvp.index, 2);
    EXPECT_EQ(out_hvp.evaluations, 0);
    EXPECT_GT(hvp_ctx.batch_calls, 0);
    EXPECT_GT(hvp_ctx.max_batch, 1);
    EXPECT_NEAR(curv_hvp[0], -2.0, 1e-4);
    EXPECT_NEAR(curv_hvp[1], -0.5, 1e-4);

    BatchQuad surf_ctx{pos, {0.0, 0.0, 0.0, -2.0, -0.5, 1.0, 2.0, 3.0, 4.0},
                       0,   0,
                       0};
    gpr_rgsaddle_saddle_index_t out_surf{};
    std::array<double, 4> curv_surf{};
    std::array<double, 4 * 9> modes_surf{};
    ASSERT_EQ(client.saddleIndexWithModesBatched(
                  &check, 3, pos.data(), zero_grad.data(), nullptr,
                  fixed.data(), surface_batch, &surf_ctx, nullptr, nullptr,
                  &out_surf, curv_surf.data(), 4, modes_surf.data(), 4),
              RGSADDLE_OK);
    EXPECT_EQ(out_surf.certified, 1);
    EXPECT_EQ(out_surf.index, 2);
    EXPECT_GT(surf_ctx.batch_calls, 0);
    EXPECT_GT(surf_ctx.max_batch, 1);
    EXPECT_NEAR(curv_surf[0], -2.0, 1e-4);
    EXPECT_NEAR(curv_surf[1], -0.5, 1e-4);
}
