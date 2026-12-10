// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "../../../gpr/neb/Session.h"
#include "../../../gpr/potentials/ActiveGPPotential.h"
#include "../../../gpr/potentials/PotentialWrapper.h"

namespace {

using rgpot::types::AtomMatrix;

/// The same Morse bond the raw-pointer tests use, stated as an rgpot
/// potential so the surrogate consumes it through the contract a host
/// would hand it.
class MorsePotential final : public rgpot::PotentialBase {
public:
    MorsePotential() : rgpot::PotentialBase(rgpot::PotType::UNKNOWN) { }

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
    const auto [energy, forces, sigma] = as_potential(geometry(0.80), kZ, kBox);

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

// operator() publishes the posterior energy standard deviation in eV.
// from_rgpot consumes a variance and takes one square root, so the
// wrapper RMS must be that standard deviation, not a fourth root.
TEST(ActiveGPPotentialTest, WrapperPublishesPosteriorStandardDeviation)
{
    auto session = makeSession();
    auto oracle = std::make_shared<MorsePotential>();
    pot::ActiveGPPotential::Config config;
    config.sigma_lo_factor = 1e6;
    auto surface =
        std::make_shared<pot::ActiveGPPotential>(session, oracle, config);
    rgpot::PotentialBase& as_potential = *surface;

    for (double r: {0.70, 0.74, 0.78, 0.82})
        as_potential(geometry(r), kZ, kBox);
    surface->incorporate();
    const long after_training = oracle->calls;
    ASSERT_GT(after_training, 0);

    const auto [energy, forces, published] =
        as_potential(geometry(0.74), kZ, kBox);
    ASSERT_EQ(oracle->calls, after_training);
    (void)forces;

    gpr::Observation query;
    query.R.resize(1, 6);
    query.R << 0.0, 0.0, 0.0, 0.74, 0.0, 0.0;
    ASSERT_TRUE(session->gp.activateMaterializedPosterior());
    Eigen::RowVectorXd gate;
    double variance = 0.0;
    if (session->gp.tryGateEnergyVariance(query, gate) && gate.size() > 0) {
        variance = gate(0);
    } else {
        session->gp.calculateVariance(query);
        ASSERT_GT(query.E.size(), 0);
        variance = query.E(0, 0);
    }
    ASSERT_GT(variance, 0.0);
    const double stddev = std::sqrt(variance);
    ASSERT_GT(std::abs(stddev - variance), 1e-6 * variance)
        << "fixture variance " << variance
        << " is too close to its square root to tell the scales apart";

    // The surface contract is unchanged: the tuple's third element is
    // the standard deviation, not the variance.
    EXPECT_NEAR(published, stddev, 1e-9 * std::max(1.0, stddev))
        << "published " << published << " variance " << variance << " stddev "
        << stddev;

    const double positions[6] = {0.0, 0.0, 0.0, 0.74, 0.0, 0.0};
    const int atomic_numbers[2] = {1, 1};
    const double box[9] = {25.0, 0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0, 25.0};
    const double tol = 1e-9 * std::max(1.0, stddev);

    auto expect_rms = [&](pot::PotentialWrapper& wrapper, const char* path) {
        double forces_out[6] = {};
        double energy_out = 0.0;
        double energy_noise_rms = -1.0;
        wrapper.force(2, positions, atomic_numbers, forces_out, &energy_out,
                      &energy_noise_rms, box);
        EXPECT_EQ(oracle->calls, after_training) << path;
        EXPECT_NEAR(energy_noise_rms, stddev, tol)
            << path << " rms " << energy_noise_rms << " stddev " << stddev
            << " published " << published << " variance " << variance;
        EXPECT_NEAR(energy_out, energy, 1e-12) << path;
    };

    auto direct = pot::PotentialWrapper::from_rgpot(*surface);
    expect_rms(direct, "reference");

    auto owning = pot::PotentialWrapper::from_rgpot(surface);
    expect_rms(owning, "owning");

    auto erased = pot::PotentialWrapper::from_rgpot(
        std::static_pointer_cast<rgpot::PotentialBase>(surface));
    expect_rms(erased, "erased");

    ASSERT_TRUE(erased.hasForceBatchWithUncertainty());
    double batch_forces[6] = {};
    double batch_energy = 0.0;
    double batch_rms = -1.0;
    double batch_force_noise = -1.0;
    erased.forceBatchWithUncertainty(2, 1, positions, atomic_numbers,
                                     batch_forces, &batch_energy, &batch_rms,
                                     &batch_force_noise, box);
    EXPECT_EQ(oracle->calls, after_training);
    EXPECT_NEAR(batch_rms, stddev, tol)
        << "batch rms " << batch_rms << " stddev " << stddev;
    EXPECT_DOUBLE_EQ(batch_force_noise, 0.0);
}

// from_rgpot(PotentialBase&) deduces the base, so the typed square does
// not run. A trained active GP through that overload still publishes the
// standard deviation. An oracle answer stays zero.
TEST(ActiveGPPotentialTest, BaseReferencePublishesPosteriorStandardDeviation)
{
    auto session = makeSession();
    auto oracle = std::make_shared<MorsePotential>();
    pot::ActiveGPPotential::Config config;
    config.sigma_lo_factor = 1e6;
    auto surface =
        std::make_shared<pot::ActiveGPPotential>(session, oracle, config);
    rgpot::PotentialBase& as_potential = *surface;

    for (double r: {0.70, 0.74, 0.78, 0.82})
        as_potential(geometry(r), kZ, kBox);
    surface->incorporate();
    const long after_training = oracle->calls;
    ASSERT_GT(after_training, 0);

    const auto [energy, forces, published] =
        as_potential(geometry(0.74), kZ, kBox);
    ASSERT_EQ(oracle->calls, after_training);
    (void)forces;

    gpr::Observation query;
    query.R.resize(1, 6);
    query.R << 0.0, 0.0, 0.0, 0.74, 0.0, 0.0;
    ASSERT_TRUE(session->gp.activateMaterializedPosterior());
    Eigen::RowVectorXd gate;
    double variance = 0.0;
    if (session->gp.tryGateEnergyVariance(query, gate) && gate.size() > 0) {
        variance = gate(0);
    } else {
        session->gp.calculateVariance(query);
        ASSERT_GT(query.E.size(), 0);
        variance = query.E(0, 0);
    }
    ASSERT_GT(variance, 0.0);
    const double stddev = std::sqrt(variance);
    const double tol = 1e-9 * std::max(1.0, stddev);

    const double positions[6] = {0.0, 0.0, 0.0, 0.74, 0.0, 0.0};
    const int atomic_numbers[2] = {1, 1};
    const double box[9] = {25.0, 0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0, 25.0};

    rgpot::PotentialBase& as_base = *surface;
    auto base_ref = pot::PotentialWrapper::from_rgpot(as_base);
    double forces_out[6] = {};
    double energy_out = 0.0;
    double energy_noise_rms = -1.0;
    base_ref.force(2, positions, atomic_numbers, forces_out, &energy_out,
                   &energy_noise_rms, box);
    EXPECT_EQ(oracle->calls, after_training);
    EXPECT_NEAR(energy_noise_rms, stddev, tol)
        << "base-ref rms " << energy_noise_rms << " stddev " << stddev
        << " published " << published << " variance " << variance;
    EXPECT_NEAR(energy_out, energy, 1e-12);

    auto cold_oracle = std::make_shared<MorsePotential>();
    pot::ActiveGPPotential cold(makeSession(), cold_oracle, config);
    rgpot::PotentialBase& cold_base = cold;
    auto cold_wrap = pot::PotentialWrapper::from_rgpot(cold_base);
    double cold_forces[6] = {};
    double cold_energy = 0.0;
    double cold_rms = -1.0;
    const double cold_pos[6] = {0.0, 0.0, 0.0, 0.80, 0.0, 0.0};
    cold_wrap.force(2, cold_pos, atomic_numbers, cold_forces, &cold_energy,
                    &cold_rms, box);
    EXPECT_DOUBLE_EQ(cold_rms, 0.0);
    EXPECT_EQ(cold_oracle->calls, 1);
}
