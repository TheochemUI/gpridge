// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <system_error>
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

TEST(RgsaddleClientTest, LoadRefusesWithoutPath)
{
    gpr::neb::RgsaddleClient client;
    EXPECT_FALSE(client.load("/nonexistent/librgsaddle.so"));
    EXPECT_FALSE(client.lastMessage().empty());
    EXPECT_FALSE(client.loaded());
}

TEST(RgsaddleClientTest, LoadRefusesANonPlugin)
{
    gpr::neb::RgsaddleClient client;
    const char* libc = "/lib64/libc.so.6";
    if (!std::ifstream(libc).good()) libc = "/lib/x86_64-linux-gnu/libc.so.6";
    if (!std::ifstream(libc).good()) GTEST_SKIP() << "no libc.so to open";
    EXPECT_FALSE(client.load(libc));
    EXPECT_FALSE(client.lastMessage().empty());
    EXPECT_FALSE(client.loaded());
}

TEST(RgsaddleClientTest, RejectsIncompatibleConfigLayoutsBeforeSymbols)
{
    for (const char* variable:
         {"GPR_TEST_RGSADDLE_ABI_13", "GPR_TEST_RGSADDLE_ABI_14"}) {
        const char* library = std::getenv(variable);
        ASSERT_NE(library, nullptr) << variable;
        gpr::neb::RgsaddleClient client;
        EXPECT_FALSE(client.load(library));
        EXPECT_FALSE(client.loaded());
        EXPECT_FALSE(client.hasIndex1());
        EXPECT_FALSE(client.hasMinMode());
        EXPECT_FALSE(client.hasSellaSaddle());
        EXPECT_FALSE(client.hasKappaDimer());
        EXPECT_EQ(client.abiMajor(), 0u);
        EXPECT_EQ(client.abiMinor(), 0u);
        EXPECT_EQ(client.lastMessage(),
                  "rgsaddle requires ABI major 1 and minor 15 or later");
    }
}

TEST(RgsaddleClientTest, BandBindRefusesUnloadedClient)
{
    gpr::neb::RgsaddleClient client;
    gpr::neb::detail::RgsaddleBandEngine engine;
    const double pos[18] = {};
    EXPECT_FALSE(engine.bind(client, 3, 2, pos));
}

TEST(RgsaddleClientTest, SellaMinBindRefusesUnloadedClient)
{
    gpr::neb::RgsaddleClient client;
    gpr::neb::RgSellaMin sess;
    const double pos[6] = {};
    const double masses[2] = {1.0, 1.0};
    EXPECT_FALSE(sess.bind(client, 2, pos, masses, 1e-3));
}

TEST(RgsaddleClientTest, SellaSaddleBindRefusesUnloadedClient)
{
    gpr::neb::RgsaddleClient client;
    gpr::neb::RgSellaSaddle sess;
    const double pos[6] = {};
    const double masses[2] = {1.0, 1.0};
    EXPECT_FALSE(sess.bind(client, 2, pos, masses, 1e-3));
}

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
    std::ifstream in("main_neb.cpp");
    if (!in.good()) GTEST_SKIP() << "main_neb.cpp not at project_source_root";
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

TEST(RgsaddleClientTest, MinModeBindRefusesUnloadedClient)
{
    gpr::neb::RgsaddleClient client;
    gpr::neb::RgMinMode sess;
    const double pos[6] = {};
    const double mode[6] = {1.0, 0.0, 0.0, -1.0, 0.0, 0.0};
    EXPECT_FALSE(sess.bind(client, 2, pos, mode, 1e-3));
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

TEST(RgsaddleClientTest, LoadsWhenLibrarySet)
{
    const char* dest = std::getenv("RGSADDLE_LIBRARY");
    if (dest == nullptr) GTEST_SKIP() << "RGSADDLE_LIBRARY not set";
    gpr::neb::RgsaddleClient client;
    ASSERT_TRUE(client.load(dest)) << client.lastMessage();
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
    std::ifstream in("main_neb.cpp");
    if (!in.good()) GTEST_SKIP() << "main_neb.cpp not at project_source_root";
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
    EXPECT_NE(src.find("rg-saddle (rgsaddle BandSession"),
              std::string::npos);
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
    std::ifstream in("python/gpr_optim/_core.cpp");
    if (!in.good()) GTEST_SKIP() << "_core.cpp not at project_source_root";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("BandEngineKind"), std::string::npos);
    EXPECT_NE(src.find(".def_rw(\"band_engine\""), std::string::npos);
    EXPECT_NE(src.find("Rgsaddle is rgsaddle when rgsaddle_library "
                       "loads."),
              std::string::npos);
    EXPECT_EQ(src.find("RgFire is rgmin FIRE2.\")"), std::string::npos)
        << "band_engine field help must name Rgsaddle";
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

    const char* dest = std::getenv("RGSADDLE_LIBRARY");
    if (dest == nullptr) GTEST_SKIP() << "RGSADDLE_LIBRARY not set";
    gpr::neb::RgsaddleClient client;
    if (!client.load(dest)) GTEST_SKIP() << client.lastMessage();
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

TEST(RgsaddleClientTest, RelativeInvocationDoesNotTryARelativeLibrary)
{
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "gpridge-bofill-origin";
    std::error_code error;
    fs::remove_all(root, error);
    error.clear();
    fs::create_directories(root / "prefix" / "bin", error);
    ASSERT_FALSE(error) << error.message();
    error.clear();
    fs::create_directories(root / "prefix" / "lib", error);
    ASSERT_FALSE(error) << error.message();
    {
        std::ofstream exe(root / "prefix" / "bin" / "gprd");
        ASSERT_TRUE(exe.good());
    }
    fs::create_directory_symlink(root / "prefix" / "bin", root / "relbin",
                                 error);
    ASSERT_FALSE(error) << error.message();

    const fs::path previous = fs::current_path();
    struct RestoreCwd {
        fs::path previous;
        fs::path root;
        ~RestoreCwd()
        {
            std::error_code ec;
            fs::current_path(previous, ec);
            fs::remove_all(root, ec);
        }
    } restore{previous, root};
    const fs::path cwd = fs::weakly_canonical(root);
    fs::current_path(cwd);

    const std::vector<std::string> plain =
        gpr::neb::bofillOriginCandidates("./libgpr_optim.so", "bin/gprd");
    ASSERT_EQ(plain.size(), 3u);
    const fs::path leaf = fs::path(plain[0]).filename();
    EXPECT_TRUE(leaf == "librgsaddle.so" || leaf == "librgsaddle.dylib");
    for (const std::string& path: plain)
        EXPECT_TRUE(fs::path(path).is_absolute()) << path;
    EXPECT_EQ(fs::path(plain[0]).lexically_normal(),
              (cwd / leaf).lexically_normal());
    EXPECT_EQ(fs::path(plain[1]).lexically_normal(),
              (cwd / "bin" / leaf).lexically_normal());
    EXPECT_EQ(fs::path(plain[2]).lexically_normal(),
              (cwd / "lib" / leaf).lexically_normal());

    const std::vector<std::string> linked =
        gpr::neb::bofillOriginCandidates("./libgpr_optim.so", "relbin/gprd");
    ASSERT_EQ(linked.size(), 3u);
    for (const std::string& path: linked)
        EXPECT_TRUE(fs::path(path).is_absolute()) << path;
    const fs::path real_bin = fs::weakly_canonical(cwd / "prefix" / "bin");
    const fs::path real_lib = fs::weakly_canonical(cwd / "prefix" / "lib");
    EXPECT_EQ(fs::path(linked[0]).lexically_normal(),
              (cwd / leaf).lexically_normal());
    EXPECT_EQ(fs::path(linked[1]).lexically_normal(),
              (real_bin / leaf).lexically_normal());
    EXPECT_EQ(fs::path(linked[2]).lexically_normal(),
              (real_lib / leaf).lexically_normal());

    auto reject_relative = [](const std::vector<std::string>& tried,
                              const std::string& loaded_image,
                              const std::string& executable) {
        const std::string image_dir =
            fs::path(loaded_image).parent_path().string();
        const std::string exe_dir = fs::path(executable).parent_path().string();
        const std::string lib_dir =
            (fs::path(exe_dir) / ".." / "lib").lexically_normal().string();
        for (const char* name: {"librgsaddle.so", "librgsaddle.dylib"}) {
            for (const std::string& directory:
                 {image_dir, exe_dir, lib_dir, std::string("."),
                  std::string("lib"), std::string("bin"),
                  std::string("relbin")}) {
                if (directory.empty()) continue;
                const std::string relative =
                    (fs::path(directory) / name).string();
                if (fs::path(relative).is_absolute()) continue;
                EXPECT_EQ(std::find(tried.begin(), tried.end(), relative),
                          tried.end())
                    << relative << " must not be tried";
            }
        }
    };
    reject_relative(plain, "./libgpr_optim.so", "bin/gprd");
    reject_relative(linked, "./libgpr_optim.so", "relbin/gprd");

    EXPECT_TRUE(gpr::neb::bofillOriginCandidates("", "").empty());
    const std::vector<std::string> image_only =
        gpr::neb::bofillOriginCandidates("./libgpr_optim.so", "");
    ASSERT_EQ(image_only.size(), 1u);
    EXPECT_TRUE(fs::path(image_only[0]).is_absolute());
    EXPECT_EQ(fs::path(image_only[0]).lexically_normal(),
              (cwd / leaf).lexically_normal());
    EXPECT_EQ(
        std::find(image_only.begin(), image_only.end(), "./librgsaddle.so"),
        image_only.end());
    EXPECT_EQ(
        std::find(image_only.begin(), image_only.end(), "./librgsaddle.dylib"),
        image_only.end());
}
