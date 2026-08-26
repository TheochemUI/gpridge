// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <vector>

#include "../../../gpr/neb/DestMinMode.h"
#include "../../../gpr/neb/DestRgsaddleBandEngine.h"
#include "../../../gpr/neb/DestRgsaddleClient.h"
#include "../../../gpr/neb/DestSellaMin.h"
#include "../../../gpr/neb/DestSellaSaddle.h"
#include "../../../gpr/neb/Session.h"
#include "../../../gpr/potentials/ActiveGP.h"

namespace {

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
        for (long i = 0; i < 3 * n_atoms; ++i) forces[i] = 0.0;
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

TEST(DestRgsaddleClientTest, LoadRefusesWithoutPath)
{
    gpr::neb::DestRgsaddleClient client;
    EXPECT_FALSE(client.load("/nonexistent/librgsaddle.so"));
    EXPECT_FALSE(client.lastMessage().empty());
    EXPECT_FALSE(client.loaded());
}

TEST(DestRgsaddleClientTest, LoadRefusesANonPlugin)
{
    gpr::neb::DestRgsaddleClient client;
    const char* libc = "/lib64/libc.so.6";
    if (!std::ifstream(libc).good()) libc = "/lib/x86_64-linux-gnu/libc.so.6";
    if (!std::ifstream(libc).good()) GTEST_SKIP() << "no libc.so to open";
    EXPECT_FALSE(client.load(libc));
    EXPECT_FALSE(client.lastMessage().empty());
    EXPECT_FALSE(client.loaded());
}

TEST(DestRgsaddleClientTest, BandBindRefusesUnloadedClient)
{
    gpr::neb::DestRgsaddleClient client;
    gpr::neb::detail::DestRgsaddleBandEngine engine;
    const double pos[18] = {};
    EXPECT_FALSE(engine.bind(client, 3, 2, pos));
}

TEST(DestRgsaddleClientTest, SellaMinBindRefusesUnloadedClient)
{
    gpr::neb::DestRgsaddleClient client;
    gpr::neb::DestSellaMin sess;
    const double pos[6] = {};
    const double masses[2] = {1.0, 1.0};
    EXPECT_FALSE(sess.bind(client, 2, pos, masses, 1e-3));
}

TEST(DestRgsaddleClientTest, SellaSaddleBindRefusesUnloadedClient)
{
    gpr::neb::DestRgsaddleClient client;
    gpr::neb::DestSellaSaddle sess;
    const double pos[6] = {};
    const double masses[2] = {1.0, 1.0};
    EXPECT_FALSE(sess.bind(client, 2, pos, masses, 1e-3));
}

TEST(DestRgsaddleClientTest, MinModeBindRefusesUnloadedClient)
{
    gpr::neb::DestRgsaddleClient client;
    gpr::neb::DestMinMode sess;
    const double pos[6] = {};
    const double mode[6] = {1.0, 0.0, 0.0, -1.0, 0.0, 0.0};
    EXPECT_FALSE(sess.bind(client, 2, pos, mode, 1e-3));
}

TEST(DestRgsaddleClientTest, SurfaceRefusesNullUser)
{
    gpr_rgsaddle_surface_request_t req{};
    req.version.major = GPR_RGSADDLE_ABI_MAJOR;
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

TEST(DestRgsaddleClientTest, ActiveGpSurfaceServesMorseForce)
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
    gpr_rgsaddle_surface_request_t req{};
    req.version.major = GPR_RGSADDLE_ABI_MAJOR;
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
    for (int k = 0; k < 6; ++k) EXPECT_NEAR(g[k], -F[k], 1e-12);
}

TEST(DestRgsaddleClientTest, LoadsWhenLibrarySet)
{
    const char* dest = std::getenv("RGSADDLE_LIBRARY");
    if (dest == nullptr) GTEST_SKIP() << "RGSADDLE_LIBRARY not set";
    gpr::neb::DestRgsaddleClient client;
    ASSERT_TRUE(client.load(dest)) << client.lastMessage();
    EXPECT_TRUE(client.loaded());
    EXPECT_EQ(client.abiMajor(), GPR_RGSADDLE_ABI_MAJOR);
}

TEST(DestRgsaddleClientTest, ProductionGpnebDoesNotConstructDestRgsaddle)
{
    std::ifstream in("gpr/neb/GPNEB.cpp");
    if (!in.good()) GTEST_SKIP() << "GPNEB.cpp not at project_source_root";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_EQ(src.find("DestRgsaddleBandEngine"), std::string::npos);
    EXPECT_NE(src.find("DestLbfgsEngine dest_lbfgs_engine"), std::string::npos);
    EXPECT_NE(src.find("InternalLbfgsEngine band_optimizer"),
              std::string::npos);
}
