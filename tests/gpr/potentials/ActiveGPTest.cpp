// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "../../../gpr/ParameterDefaults.h"
#include "../../../gpr/neb/Session.h"
#include "../../../gpr/potentials/ActiveGP.h"

namespace {

/// Two hydrogens on a Morse-like bond: cheap, smooth, and exactly
/// reproducible, so the surrogate's delegation decisions are the only
/// thing under test.
struct MorseOracle {
    long calls = 0;
    /// Depth of the well and inverse width, in the units of the coordinates.
    double depth = 0.1;
    double width = 1.7;

    static double bond(const double* R)
    {
        const double dx = R[3] - R[0];
        const double dy = R[4] - R[1];
        const double dz = R[5] - R[2];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    int operator()(long n_atoms, const double* R, const int* /*Z*/,
                   const double* /*box*/, double* energy, double* forces)
    {
        ++calls;
        const double re = 0.74;
        const double r = bond(R);
        const double ex = std::exp(-width * (r - re));
        *energy = depth * (1.0 - ex) * (1.0 - ex);
        const double dEdr = 2.0 * depth * width * ex * (1.0 - ex);
        for (long i = 0; i < 3 * n_atoms; ++i)
            forces[i] = 0.0;
        if (r > 1e-12) {
            for (int c = 0; c < 3; ++c) {
                const double u = (R[3 + c] - R[c]) / r;
                forces[c] = dEdr * u;
                forces[3 + c] = -dEdr * u;
            }
        }
        return 0;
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

/// The model of a driver that sets nothing: noise, jitter and optimizer limits
/// are the defaults of the library, and the signal variance has no value.
std::shared_ptr<gpr::neb::ActiveLearningSession> makeDefaultSession()
{
    auto session = std::make_shared<gpr::neb::ActiveLearningSession>();
    session->gp_setup = [](gpr::InputParameters& params,
                           gpr::AtomsConfiguration& atoms) {
        atoms = twoAtomConfig();
        gpr::applyGprdDimerDefaults(params);
        params.report_level.value = 0;
    };
    session->initialise();
    return session;
}

/// The well of the hydrogen molecule, 4.5 eV deep: the forces of the rows stand
/// far above the noise of the default model.
MorseOracle hydrogenMolecule()
{
    MorseOracle oracle;
    oracle.depth = 4.5;
    oracle.width = 1.94;
    return oracle;
}

std::vector<double> geometry(double r)
{
    return {0.0, 0.0, 0.0, r, 0.0, 0.0};
}

const int kZ[2] = {1, 1};
const double kBox[9] = {25.0, 0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0, 25.0};

/// The hydrogen molecule after the default model has learned three bonds.
struct LearnedMolecule {
    std::shared_ptr<gpr::neb::ActiveLearningSession> session =
        makeDefaultSession();
    MorseOracle oracle = hydrogenMolecule();
    /// Bond of every oracle call.
    std::vector<double> asked;
    pot::ActiveGP surrogate;

    explicit LearnedMolecule(pot::ActiveGP::Config config = {})
        : surrogate(
              session,
              [this](long n, const double* R, const int* Z, const double* box,
                     double* U, double* F) {
                  asked.push_back(MorseOracle::bond(R));
                  return oracle(n, R, Z, box, U, F);
              },
              config)
    {
        for (const double r: {0.70, 0.80, 0.90})
            force(r);
        surrogate.incorporate();
        asked.clear();
    }

    /// Call the surrogate; true when the oracle answered.
    bool force(double r)
    {
        const auto R = geometry(r);
        double U = 0.0, var = -1.0;
        std::vector<double> F(6, 0.0);
        const std::size_t before = asked.size();
        EXPECT_EQ(surrogate.force(2, R.data(), kZ, F.data(), &U, &var, kBox),
                  0);
        return asked.size() > before;
    }

    [[nodiscard]] double noise() const
    {
        return std::sqrt(session->gp.getPhysicalTotalDiagonalRegularization());
    }

    /// Latent standard deviations of the energy and of the force component
    /// that is known least. Read them before a call adds a row: the session
    /// conditions on every row it holds.
    struct Deviation {
        double energy;
        double force;
    };
    [[nodiscard]] Deviation deviation(double r) const
    {
        const auto R = geometry(r);
        gpr::Observation probe;
        probe.R = Eigen::Map<const Eigen::RowVectorXd>(R.data(), 6);
        session->observationVarianceAtImage(-1, probe);
        return {std::sqrt(probe.E(0, 0)), std::sqrt(probe.G.maxCoeff())};
    }
};

/// Bonds from the longest learned one outwards.
std::vector<double> stretchedBonds()
{
    std::vector<double> bonds;
    for (int step = 0; step <= 70; ++step)
        bonds.push_back(0.90 + 0.01 * step);
    return bonds;
}

/// The stretched bonds whose energy is resolved and whose forces are not.
std::vector<double> bondsWithOpenForces(const LearnedMolecule& molecule)
{
    const double noise = molecule.noise();
    std::vector<double> bonds;
    for (const double r: stretchedBonds()) {
        const auto open = molecule.deviation(r);
        if (open.energy <= noise && open.force > noise) bonds.push_back(r);
    }
    return bonds;
}

}  // namespace

TEST(ActiveGPTest, ColdModelDelegatesAndLearns)
{
    auto session = makeSession();
    MorseOracle oracle;
    pot::ActiveGP surrogate(
        session,
        [&oracle](long n, const double* R, const int* Z, const double* box,
                  double* U, double* F) { return oracle(n, R, Z, box, U, F); });

    auto R = geometry(0.74);
    double U = 0.0, var = -1.0;
    std::vector<double> F(6, 0.0);
    ASSERT_EQ(surrogate.force(2, R.data(), kZ, F.data(), &U, &var, kBox), 0);

    // A cold model has no posterior: the first call is ground truth
    // and the row is learned.
    EXPECT_EQ(oracle.calls, 1);
    EXPECT_EQ(surrogate.trainingSize(), 1);
    EXPECT_DOUBLE_EQ(var, 0.0);
    EXPECT_NEAR(U, 0.0, 1e-12);  // Morse minimum at re.
}

TEST(ActiveGPTest, ColdPathAcquiresWhenEnergySlotIsNonFinite)
{
    // force() must not read *energy until predict or the oracle writes
    // it. A quiet NaN or infinity left in that slot is not a prediction.
    for (double unread: {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()}) {
        auto session = makeSession();
        MorseOracle oracle;
        pot::ActiveGP surrogate(
            session, [&oracle](long n, const double* R, const int* Z,
                               const double* box, double* U, double* F) {
                return oracle(n, R, Z, box, U, F);
            });
        auto R = geometry(0.74);
        double U = unread;
        double var = -1.0;
        std::vector<double> F(6, unread);
        ASSERT_EQ(surrogate.force(2, R.data(), kZ, F.data(), &U, &var, kBox),
                  0);
        EXPECT_EQ(oracle.calls, 1);
        EXPECT_EQ(surrogate.trainingSize(), 1);
        EXPECT_DOUBLE_EQ(var, 0.0);
        EXPECT_TRUE(std::isfinite(U));
        for (double component: F)
            EXPECT_TRUE(std::isfinite(component));
    }
}

TEST(ActiveGPTest, AcquiredRowsDoNotFitBeforeAnIncorporationBoundary)
{
    auto session = makeSession();
    MorseOracle oracle;
    pot::ActiveGP surrogate(
        session,
        [&oracle](long n, const double* R, const int* Z, const double* box,
                  double* U, double* F) { return oracle(n, R, Z, box, U, F); });
    auto R = geometry(0.80);
    double first_energy = 0.0, second_energy = 0.0, variance = 0.0;
    std::vector<double> first_force(6), second_force(6);
    const auto epoch = surrogate.modelState();
    ASSERT_EQ(surrogate.force(2, R.data(), kZ, first_force.data(),
                              &first_energy, &variance, kBox),
              0);
    ASSERT_EQ(surrogate.force(2, R.data(), kZ, second_force.data(),
                              &second_energy, &variance, kBox),
              0);
    EXPECT_EQ(oracle.calls, 2);
    EXPECT_EQ(surrogate.trainingSize(), 1);
    EXPECT_EQ(surrogate.modelState(), epoch);
    EXPECT_DOUBLE_EQ(first_energy, second_energy);
    for (int k = 0; k < 6; ++k)
        EXPECT_DOUBLE_EQ(first_force[k], second_force[k]);
    surrogate.incorporate();
    EXPECT_GT(surrogate.modelState(), epoch);
}

// A row that is acquired after the first boundary waits like the first ones. Up
// to the next boundary every answer of the model, its variance and the epoch
// stay bit for bit what they were; at the boundary the host hears of one change
// and drops the history it keeps about the surface.
TEST(ActiveGPTest, RowsAcquiredAfterABoundaryWaitForTheNextOne)
{
    auto session = makeDefaultSession();
    MorseOracle oracle = hydrogenMolecule();
    pot::ActiveGP surrogate(
        session,
        [&oracle](long n, const double* R, const int* Z, const double* box,
                  double* U, double* F) { return oracle(n, R, Z, box, U, F); });
    std::vector<std::uint64_t> updates;
    surrogate.setModelUpdateHook(
        [&updates](std::uint64_t epoch) { updates.push_back(epoch); });

    struct Answer {
        double energy = 0.0;
        double variance = -1.0;
        std::vector<double> forces = std::vector<double>(6, 0.0);
    };
    const auto ask = [&surrogate](double r) {
        const auto R = geometry(r);
        Answer answer;
        EXPECT_EQ(surrogate.force(2, R.data(), kZ, answer.forces.data(),
                                  &answer.energy, &answer.variance, kBox),
                  0);
        return answer;
    };

    for (const double r: {0.70, 0.80, 0.90})
        ask(r);
    surrogate.incorporate();
    ASSERT_EQ(updates.size(), 1u);
    const std::uint64_t epoch = surrogate.modelState();
    EXPECT_EQ(updates.back(), epoch);

    const Answer before = ask(0.80);
    ASSERT_EQ(oracle.calls, 3) << "the model has to answer for its own row";
    ask(1.20);
    ASSERT_EQ(oracle.calls, 4) << "the oracle has to answer away from the rows";
    ASSERT_EQ(surrogate.trainingSize(), 4) << "the row has to be stored";
    const Answer after = ask(0.80);
    ASSERT_EQ(oracle.calls, 4);
    EXPECT_EQ(surrogate.modelState(), epoch);
    EXPECT_EQ(after.energy, before.energy);
    EXPECT_EQ(after.variance, before.variance);
    EXPECT_EQ(after.forces, before.forces);
    EXPECT_EQ(updates.size(), 1u);

    surrogate.incorporate();
    EXPECT_GT(surrogate.modelState(), epoch);
    ASSERT_EQ(updates.size(), 2u);
    EXPECT_EQ(updates.back(), surrogate.modelState());
    ask(1.20);
    EXPECT_EQ(oracle.calls, 4) << "the row is part of the model now";
}

TEST(ActiveGPTest, ResolvedPosteriorAnswersWithoutTheOracle)
{
    auto session = makeSession();
    MorseOracle oracle;
    pot::ActiveGP::Config config;
    // A wide gate: the point is that a resolved posterior stops
    // delegating, not where the threshold sits.
    config.sigma_lo_factor = 1e6;
    pot::ActiveGP surrogate(
        session,
        [&oracle](long n, const double* R, const int* Z, const double* box,
                  double* U, double* F) { return oracle(n, R, Z, box, U, F); },
        config);

    auto R = geometry(0.74);
    double U = 0.0, var = 0.0;
    std::vector<double> F(6, 0.0);
    ASSERT_EQ(surrogate.force(2, R.data(), kZ, F.data(), &U, &var, kBox), 0);
    const long after_cold = oracle.calls;
    ASSERT_EQ(after_cold, 1);
    surrogate.incorporate();

    // Same geometry, now inside the training set and under the gate.
    ASSERT_EQ(surrogate.force(2, R.data(), kZ, F.data(), &U, &var, kBox), 0);
    EXPECT_EQ(oracle.calls, after_cold) << "resolved posterior must not "
                                           "delegate";
    EXPECT_GE(var, 0.0);
}

// Zero is a fixed point of the fit of the signal variance: a model that starts
// there answers every geometry with the mean energy, no force and no variance.
TEST(ActiveGPTest, FirstFitSeedsTheSignalVarianceFromTheRows)
{
    auto session = makeDefaultSession();
    ASSERT_DOUBLE_EQ(session->gp.getSexpAtCovarianceFunction().getMagnSigma2(),
                     0.0);
    MorseOracle oracle = hydrogenMolecule();
    pot::ActiveGP::Config config;
    config.sigma_lo_factor = 1e6;
    pot::ActiveGP surrogate(
        session,
        [&oracle](long n, const double* R, const int* Z, const double* box,
                  double* U, double* F) { return oracle(n, R, Z, box, U, F); },
        config);

    double U = 0.0, var = -1.0;
    std::vector<double> F(6, 0.0);
    auto learned = geometry(0.80);
    ASSERT_EQ(surrogate.force(2, learned.data(), kZ, F.data(), &U, &var, kBox),
              0);
    surrogate.incorporate();
    EXPECT_GT(session->gp.getSexpAtCovarianceFunction().getMagnSigma2(), 0.0);

    auto away = geometry(0.95);
    ASSERT_EQ(surrogate.force(2, away.data(), kZ, F.data(), &U, &var, kBox), 0);
    ASSERT_EQ(oracle.calls, 1);
    EXPECT_GT(var, 0.0);
    // The bond is longer than its minimum at both geometries.
    EXPECT_GT(F[0], 0.0);
    EXPECT_LT(F[3], 0.0);
}

// The latent variance of a trained row stays below the noise the posterior
// conditions on, so the default gate lets the model answer what it learned.
// Far from the rows the posterior is the prior and the oracle answers.
TEST(ActiveGPTest, DefaultGateSeparatesLearnedFromUnseenGeometries)
{
    auto session = makeDefaultSession();
    MorseOracle oracle = hydrogenMolecule();
    pot::ActiveGP surrogate(
        session,
        [&oracle](long n, const double* R, const int* Z, const double* box,
                  double* U, double* F) { return oracle(n, R, Z, box, U, F); });

    double U = 0.0, var = -1.0;
    std::vector<double> F(6, 0.0);
    for (const double r: {0.70, 0.80, 0.90}) {
        auto R = geometry(r);
        ASSERT_EQ(surrogate.force(2, R.data(), kZ, F.data(), &U, &var, kBox),
                  0);
    }
    const long learned = oracle.calls;
    ASSERT_EQ(learned, 3);
    surrogate.incorporate();

    for (const double r: {0.70, 0.80, 0.90}) {
        auto R = geometry(r);
        ASSERT_EQ(surrogate.force(2, R.data(), kZ, F.data(), &U, &var, kBox),
                  0);
        EXPECT_EQ(oracle.calls, learned) << "asked again at r = " << r;
        EXPECT_GT(var, 0.0);
    }

    auto unseen = geometry(1.60);
    ASSERT_EQ(surrogate.force(2, unseen.data(), kZ, F.data(), &U, &var, kBox),
              0);
    EXPECT_EQ(oracle.calls, learned + 1);
    EXPECT_DOUBLE_EQ(var, 0.0);
}

// The training diagonal holds the noise divided by the squared output scale.
// Its root is not a standard deviation of the energy: on rows with a small
// spread of energies it is several times the noise, and a gate that takes it
// answers for geometries the rows leave open.
TEST(ActiveGPTest, GateComparesInPhysicalUnits)
{
    LearnedMolecule molecule;
    const double noise = molecule.noise();
    const double training_units =
        std::sqrt(molecule.session->gp.getLikGaussian().getSigma2());
    ASSERT_GT(training_units, 2.0 * noise);

    const std::vector<double> bonds = stretchedBonds();
    std::vector<double> deviations;
    for (const double r: bonds) {
        const auto open = molecule.deviation(r);
        deviations.push_back(std::max(open.energy, open.force));
    }
    int between = 0;
    for (std::size_t i = 0; i < bonds.size(); ++i) {
        EXPECT_EQ(molecule.force(bonds[i]), deviations[i] > noise)
            << "r = " << bonds[i] << ", deviation " << deviations[i];
        if (deviations[i] > noise && deviations[i] < training_units) ++between;
    }
    EXPECT_GT(between, 0);
}

// Close to a row the energy is known to second order in the distance and the
// force to first order. In the shell where only the energy is resolved a driver
// would move on a force the rows leave open.
TEST(ActiveGPTest, ForceComponentsAreGatedWhereTheEnergyIsResolved)
{
    LearnedMolecule molecule;
    const std::vector<double> shell = bondsWithOpenForces(molecule);
    ASSERT_FALSE(shell.empty());
    for (const double r: shell)
        EXPECT_TRUE(molecule.force(r)) << "r = " << r;
}

// With every energy resolved the batch spends its call on the system whose
// force is known least, wherever it stands in the batch.
TEST(ActiveGPTest, BatchAsksForTheForceKnownLeastWhenEveryEnergyIsResolved)
{
    LearnedMolecule molecule;
    const std::vector<double> shell = bondsWithOpenForces(molecule);
    ASSERT_GE(shell.size(), 2u);
    ASSERT_GT(molecule.deviation(shell.back()).force,
              molecule.deviation(shell.front()).force);

    const std::vector<double> bonds = {0.80, shell.back(), shell.front()};
    std::vector<double> R;
    std::vector<double> boxes;
    for (const double r: bonds) {
        const auto g = geometry(r);
        R.insert(R.end(), g.begin(), g.end());
        boxes.insert(boxes.end(), kBox, kBox + 9);
    }
    std::vector<double> F(18, 0.0);
    std::vector<double> U(3, 0.0);
    std::vector<double> var(3, -1.0);
    ASSERT_EQ(molecule.surrogate.forceBatch(3, 2, R.data(), kZ, F.data(),
                                            U.data(), var.data(), boxes.data()),
              0);
    ASSERT_EQ(molecule.asked.size(), 1u);
    EXPECT_NEAR(molecule.asked.front(), shell.back(), 1e-12);
    EXPECT_GT(var[0], 0.0);
    EXPECT_DOUBLE_EQ(var[1], 0.0);
    EXPECT_GT(var[2], 0.0);

    // Nothing is asked for a batch the model has learned.
    molecule.asked.clear();
    ASSERT_EQ(molecule.surrogate.forceBatch(1, 2, R.data(), kZ, F.data(),
                                            U.data(), var.data(), boxes.data()),
              0);
    EXPECT_TRUE(molecule.asked.empty());
}

// A bound on what may be learned withholds rows from the model that knows
// least, so it is off unless the caller sets one. The oracle answers for a
// refused geometry, and the rows stay what they were.
TEST(ActiveGPTest, OnlyABoundKeepsAnAnswerOfTheOracleOutOfTheRows)
{
    const double far = 1.60;
    for (const bool bounded: {false, true}) {
        SCOPED_TRACE(bounded);
        pot::ActiveGP::Config config;
        if (bounded) config.sigma_hi_factor = 20.0;
        LearnedMolecule molecule(config);
        ASSERT_GT(molecule.deviation(far).energy, 20.0 * molecule.noise());
        std::vector<pot::ActiveGP::AcquireReason> reasons;
        molecule.surrogate.setAcquireHook(
            [&reasons](pot::ActiveGP::AcquireReason reason) {
                reasons.push_back(reason);
            });

        EXPECT_TRUE(molecule.force(far));
        ASSERT_EQ(reasons.size(), 1u);
        EXPECT_EQ(reasons.front(),
                  bounded ? pot::ActiveGP::AcquireReason::Reject
                          : pot::ActiveGP::AcquireReason::Variance);
        EXPECT_EQ(molecule.surrogate.trainingSize(), bounded ? 3 : 4);

        const auto R = geometry(far);
        double U = 0.0, var = -1.0;
        std::vector<double> F(6, 0.0);
        ASSERT_EQ(molecule.surrogate.forceBatch(1, 2, R.data(), kZ, F.data(),
                                                &U, &var, kBox),
                  0);
        EXPECT_EQ(molecule.asked.size(), 2u);
        EXPECT_EQ(molecule.surrogate.trainingSize(), bounded ? 3 : 4);
    }
}

TEST(ActiveGPTest, CertifyBelowForceCallsTheOracleUnconditionally)
{
    auto session = makeSession();
    MorseOracle oracle;
    pot::ActiveGP::Config config;
    config.sigma_lo_factor = 1e6;      // never delegate on variance
    config.certify_below_force = 1e3;  // always trip the certificate
    pot::ActiveGP surrogate(
        session,
        [&oracle](long n, const double* R, const int* Z, const double* box,
                  double* U, double* F) { return oracle(n, R, Z, box, U, F); },
        config);

    auto R = geometry(0.74);
    double U = 0.0, var = 0.0;
    std::vector<double> F(6, 0.0);
    ASSERT_EQ(surrogate.force(2, R.data(), kZ, F.data(), &U, &var, kBox), 0);
    surrogate.incorporate();
    const long after_cold = oracle.calls;

    // The surrogate would answer from the posterior, but a force
    // magnitude under the certificate must be oracle-backed.
    ASSERT_EQ(surrogate.force(2, R.data(), kZ, F.data(), &U, &var, kBox), 0);
    EXPECT_EQ(oracle.calls, after_cold + 1);
}

TEST(ActiveGPTest, BatchAcquiresTheLeastResolvedSystem)
{
    auto session = makeSession();
    MorseOracle oracle;
    pot::ActiveGP surrogate(
        session,
        [&oracle](long n, const double* R, const int* Z, const double* box,
                  double* U, double* F) { return oracle(n, R, Z, box, U, F); });

    const long n_systems = 4;
    std::vector<double> R;
    std::vector<double> boxes;
    for (long s = 0; s < n_systems; ++s) {
        auto g = geometry(0.70 + 0.05 * static_cast<double>(s));
        R.insert(R.end(), g.begin(), g.end());
        boxes.insert(boxes.end(), kBox, kBox + 9);
    }
    std::vector<double> F(6 * n_systems, 0.0);
    std::vector<double> U(n_systems, 0.0);
    std::vector<double> var(n_systems, -1.0);

    ASSERT_EQ(surrogate.forceBatch(n_systems, 2, R.data(), kZ, F.data(),
                                   U.data(), var.data(), boxes.data()),
              0);
    // One acquisition per batch: the band is the acquisition channel,
    // not a request for four true evaluations.
    EXPECT_EQ(oracle.calls, 1);
    EXPECT_EQ(surrogate.trainingSize(), 1);
    for (long s = 0; s < n_systems; ++s)
        EXPECT_GE(var[s], 0.0);

    // The batch call is an incorporation boundary: the epoch moves.
    const std::uint64_t epoch = surrogate.modelState();
    ASSERT_EQ(surrogate.forceBatch(n_systems, 2, R.data(), kZ, F.data(),
                                   U.data(), var.data(), boxes.data()),
              0);
    EXPECT_GE(surrogate.modelState(), epoch);
}

TEST(ActiveGPTest, OracleFailurePropagates)
{
    auto session = makeSession();
    pot::ActiveGP surrogate(
        session, [](long, const double*, const int*, const double*, double*,
                    double*) { return 7; });
    auto R = geometry(0.74);
    double U = 0.0, var = 0.0;
    std::vector<double> F(6, 0.0);
    // A cold model must delegate, and a recoverable oracle code
    // reaches the caller unchanged.
    EXPECT_EQ(surrogate.force(2, R.data(), kZ, F.data(), &U, &var, kBox), 7);
    EXPECT_EQ(surrogate.trainingSize(), 0);
}
