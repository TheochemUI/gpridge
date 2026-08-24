// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "../../../gpr/neb/Session.h"
#include "../../../gpr/potentials/ActiveGPPotential.h"

namespace {

using rgpot::types::AtomMatrix;

/// The same Morse bond the raw-pointer tests use, stated as an rgpot
/// potential so the surrogate consumes it through the contract a host
/// would hand it.
class MorsePotential final : public rgpot::PotentialBase {
public:
    MorsePotential() : rgpot::PotentialBase(rgpot::PotType::UNKNOWN) {}

    long calls = 0;

    std::tuple<double, AtomMatrix, double> operator()(
        const AtomMatrix& positions, const std::vector<int>& /*atmtypes*/,
        const std::array<std::array<double, 3>, 3>& /*box*/) override
    {
        ++calls;
        const double De = 0.1, a = 1.7, re = 0.74;
        const double dx = positions(1, 0) - positions(0, 0);
        const double dy = positions(1, 1) - positions(0, 1);
        const double dz = positions(1, 2) - positions(0, 2);
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double ex = std::exp(-a * (r - re));
        const double energy = De * (1.0 - ex) * (1.0 - ex);
        const double dEdr = 2.0 * De * a * ex * (1.0 - ex);

        AtomMatrix forces = AtomMatrix::Zero(2, 3);
        if (r > 1e-12) {
            const double u[3] = {dx / r, dy / r, dz / r};
            for (int c = 0; c < 3; ++c) {
                forces(0, c) = dEdr * u[c];
                forces(1, c) = -dEdr * u[c];
            }
        }
        return {energy, forces, 0.0};
    }
};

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

AtomMatrix geometry(double r)
{
    AtomMatrix m = AtomMatrix::Zero(2, 3);
    m(1, 0) = r;
    return m;
}

const std::vector<int> kZ = {1, 1};
const std::array<std::array<double, 3>, 3> kBox = {
    {{25.0, 0.0, 0.0}, {0.0, 25.0, 0.0}, {0.0, 0.0, 25.0}}};

}  // namespace

// A host that only knows rgpot::PotentialBase gets ground truth on the
// first call, because a cold posterior cannot answer for itself.
TEST(ActiveGPPotentialTest, ColdSurfaceDelegatesThroughTheContract)
{
    auto oracle = std::make_shared<MorsePotential>();
    pot::ActiveGPPotential surface(makeSession(), oracle);

    rgpot::PotentialBase& as_potential = surface;
    const auto [energy, forces, sigma] =
        as_potential(geometry(0.80), kZ, kBox);

    EXPECT_EQ(oracle->calls, 1) << "cold surface answered without the oracle";
    EXPECT_EQ(surface.oracleCalls(), 1);
    EXPECT_EQ(forces.rows(), 2u);
    EXPECT_EQ(forces.cols(), 3u);

    // Delegated answers must equal the oracle's, not a blend of it.
    const auto [ref_e, ref_f, ref_s] = (*oracle)(geometry(0.80), kZ, kBox);
    EXPECT_NEAR(energy, ref_e, 1e-12);
    for (std::size_t a = 0; a < 2; ++a)
        for (std::size_t c = 0; c < 3; ++c)
            EXPECT_NEAR(forces(a, c), ref_f(a, c), 1e-12);

    // Zero on the uncertainty channel marks the oracle path.
    EXPECT_DOUBLE_EQ(sigma, 0.0);
}

// The surrogate is stateful across calls the host makes: once the gate
// admits the posterior, repeating a geometry must not spend the oracle
// again.  The gate is stated explicitly because this fixture's
// likelihood noise is 1e-8, so the default one-sigma gate sits at the
// posterior floor and could never close; a host that wants the GP to
// answer sets a gate it can meet, which is what this configures.
TEST(ActiveGPPotentialTest, LearnedGeometryStopsSpendingTheOracle)
{
    auto oracle = std::make_shared<MorsePotential>();
    pot::ActiveGPPotential::Config config;
    config.sigma_lo_factor = 1e6;
    pot::ActiveGPPotential surface(makeSession(), oracle, config);
    rgpot::PotentialBase& as_potential = surface;

    for (double r: {0.70, 0.74, 0.78, 0.82}) {
        as_potential(geometry(r), kZ, kBox);
    }
    surface.incorporate();
    const long after_training = oracle->calls;
    ASSERT_GT(after_training, 0);

    as_potential(geometry(0.74), kZ, kBox);
    EXPECT_EQ(oracle->calls, after_training)
        << "a geometry already in the training set went to the oracle again";
    EXPECT_GT(surface.trainingSize(), 0);
}

// An incorporation is what moves the surface, so the epoch a host keys
// its caches on must not advance without one.
TEST(ActiveGPPotentialTest, EpochAdvancesOnlyOnIncorporation)
{
    auto oracle = std::make_shared<MorsePotential>();
    pot::ActiveGPPotential surface(makeSession(), oracle);
    rgpot::PotentialBase& as_potential = surface;

    as_potential(geometry(0.70), kZ, kBox);
    const std::uint64_t before = surface.modelState();
    surface.incorporate();
    const std::uint64_t after = surface.modelState();

    EXPECT_GE(after, before);
    const std::uint64_t settled = surface.modelState();
    EXPECT_EQ(settled, after) << "epoch moved without an incorporation";
}

// Refusing to construct without an oracle keeps the failure at the seam
// the host controls rather than at the first force call.
TEST(ActiveGPPotentialTest, RejectsAMissingOracle)
{
    EXPECT_THROW(pot::ActiveGPPotential(makeSession(), nullptr),
                 std::invalid_argument);
}
