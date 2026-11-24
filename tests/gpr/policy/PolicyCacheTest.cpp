// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "gpr/AtomicDimer.h"
#include "gpr/Enums.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/neb/OCINEBController.h"
#include "gpr/optimization/GPMinimizer.h"
#include "gpr/policy/TrainingPolicy.h"
#include "gpr/potentials/AnalyticalPotentials.h"

namespace {

gpr::InputParameters twoAtomParams()
{
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-5;
    params.jitter_sigma2.value = 1e-4;
    params.sigma2.value = 1e-7;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 1;
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.lambda_limit.value = 1e16;
    params.lambda.value = 100.0;
    params.check_derivative.value = "false";
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    return params;
}

gpr::AtomsConfiguration twoAtomAtoms()
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 2;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions << 0.0, 0.0, 0.0, 0.0, 0.0, 1.5;
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    for (gpr::Index_t i = 0; i < n_atoms; ++i)
        gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                        gpr::coord::at(cfg.positions, i));
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

std::pair<double, Eigen::VectorXd> ljAt(const Eigen::VectorXd& x)
{
    const std::vector<double> coords(x.data(), x.data() + x.size());
    const auto [energy, gradient] =
        gpr::potentials::lj_energy_gradient(coords, 1.0, 1.0);
    return {energy, Eigen::Map<const Eigen::VectorXd>(gradient.data(),
                                                      gradient.size())};
}

Eigen::VectorXd pairAt(double distance)
{
    Eigen::VectorXd x(6);
    x << 0.0, 0.0, 0.0, distance, 0.0, 0.0;
    return x;
}

struct EvenFreeze : gpr::policy::TrainingPolicy {
    bool should_retrain_hyperparameters(
        const gpr::policy::SearchState&) const override
    {
        return false;
    }
    bool should_rebuild_factor(const gpr::policy::SearchState&) const override
    {
        return true;
    }
    std::vector<int> retain_training_rows(
        const std::vector<Eigen::VectorXd>& rows) const override
    {
        std::vector<int> keep;
        for (int i = 0; i < static_cast<int>(rows.size()); i += 2)
            keep.push_back(i);
        return keep;
    }
};

struct FixedFreeze : gpr::policy::TrainingPolicy {
    std::vector<int> keep;
    bool should_retrain_hyperparameters(
        const gpr::policy::SearchState&) const override
    {
        return false;
    }
    bool should_rebuild_factor(const gpr::policy::SearchState&) const override
    {
        return true;
    }
    std::vector<int> retain_training_rows(
        const std::vector<Eigen::VectorXd>&) const override
    {
        return keep;
    }
};

gpr::Observation predict(gpr::GaussianProcessRegression& model,
                         const Eigen::VectorXd& x)
{
    gpr::Observation obs;
    obs.R = x.transpose();
    model.calculatePotentialDispatched(obs);
    return obs;
}

template <typename Left, typename Right>
void expectNearDoubles(const Left& left, const Right& right, double tol)
{
    ASSERT_EQ(left.rows(), right.rows());
    ASSERT_EQ(left.cols(), right.cols());
    for (Eigen::Index row = 0; row < left.rows(); ++row) {
        for (Eigen::Index col = 0; col < left.cols(); ++col)
            EXPECT_NEAR(left(row, col), right(row, col), tol);
    }
}

void expectMatchesFresh(gpr::GaussianProcessRegression& live,
                        const gpr::Observation& training,
                        const gpr::InputParameters& params,
                        const gpr::AtomsConfiguration& atoms,
                        const Eigen::VectorXd& theta,
                        const Eigen::VectorXd& query)
{
    const Eigen::VectorXd live_theta = live.packInlaHyperparameters();
    ASSERT_EQ(live_theta.size(), theta.size());
    ASSERT_GT(theta.size(), 0);
    EXPECT_EQ(0, std::memcmp(
                     live_theta.data(), theta.data(),
                     sizeof(double) * static_cast<std::size_t>(theta.size())));
    ASSERT_TRUE(live.isDecomposedSuccessfully());
    gpr::GaussianProcessRegression fresh;
    fresh.initialize(params, atoms);
    fresh.setHyperparameters(training, atoms, false, false, false);
    fresh.setParameters(theta);
    fresh.synchronizeOutputTransformFrom(live);
    (void)fresh.setLikelihoodNoiseVariance(live.likelihoodNoiseVariance(),
                                           training);
    EXPECT_EQ(fresh.outputMean(), live.outputMean());
    EXPECT_EQ(fresh.outputScale(), live.outputScale());
    // A fresh model does not reproduce the likelihood variance bit for bit.
    // The outlier row makes a stale pre-prune factor miss by far more than
    // this tolerance.
    constexpr double tol = 1e-3;
    const gpr::Observation live_query = predict(live, query);
    const gpr::Observation fresh_query = predict(fresh, query);
    expectNearDoubles(live_query.E, fresh_query.E, tol);
    expectNearDoubles(live_query.G, fresh_query.G, tol);
    ASSERT_GT(training.R.rows(), 0);
    const Eigen::VectorXd held = training.R.row(0).transpose();
    const gpr::Observation live_row = predict(live, held);
    const gpr::Observation fresh_row = predict(fresh, held);
    expectNearDoubles(live_row.E, fresh_row.E, tol);
    expectNearDoubles(live_row.G, fresh_row.G, tol);
}

void expectImageMaps(const gpr::neb::ActiveLearningSession& session)
{
    const gpr::Observation& training = session.training_obs;
    ASSERT_EQ(session.training_multiplicity.size(),
              static_cast<std::size_t>(training.R.rows()));
    for (const auto& model: session.image_models) {
        const std::vector<int>& selected = model.selectedIndices();
        const gpr::Observation& local = model.observations();
        ASSERT_EQ(local.R.rows(), static_cast<Eigen::Index>(selected.size()));
        for (std::size_t i = 0; i < selected.size(); ++i) {
            const int row = selected[i];
            ASSERT_GE(row, 0);
            ASSERT_LT(row, training.R.rows());
            for (Eigen::Index col = 0; col < training.R.cols(); ++col) {
                EXPECT_EQ(local.R(static_cast<Eigen::Index>(i), col),
                          training.R(row, col));
            }
        }
        for (const int row: model.directIndices()) {
            ASSERT_GE(row, 0);
            ASSERT_LT(row, training.R.rows());
        }
        EXPECT_EQ(model.directObservationCount(),
                  static_cast<int>(model.directIndices().size()));
    }
}

void prepareSession(gpr::neb::ActiveLearningSession& session, int n_rows,
                    bool with_images)
{
    const gpr::InputParameters params = twoAtomParams();
    const gpr::AtomsConfiguration atoms = twoAtomAtoms();
    session.gp_setup = [params, atoms](gpr::InputParameters& out_params,
                                       gpr::AtomsConfiguration& out_atoms) {
        out_params = params;
        out_atoms = atoms;
    };
    session.initialise();
    if (with_images) session.image_models.resize(2);
    for (int i = 0; i < n_rows; ++i) {
        const Eigen::VectorXd x = pairAt(1.25 + 0.08 * i);
        const auto [energy, gradient] = ljAt(x);
        if (with_images)
            session.appendObservation(i % 2, x, energy, gradient);
        else
            session.appendObservation(x, energy, gradient);
    }
    if (n_rows > 1) {
        session.training_obs.E(1, 0) = 25.0;
        session.training_obs.G.row(1).setZero();
        session.training_obs.G(1, 0) = -5.0;
        session.training_obs.G(1, 3) = 5.0;
    }
    session.refitGP(true);
    ASSERT_TRUE(session.gp.hasBeenOptimized());
}

gpr::neb::GPNEBConfig shortNeb(const gpr::neb::ActiveLearningSession& session)
{
    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::GP_OIE;
    config.use_idpp = false;
    config.sidpp_geodesic = false;
    config.max_outer_iter = 1;
    config.max_inner_iter = 2;
    config.climbing_image = false;
    config.verbose = false;
    config.band_refinement_max = 0;
    config.band_midpoint_certificate = false;
    config.ci_index_certificate = false;
    config.gp_setup = session.gp_setup;
    config.training_search_kind = gpr::policy::SearchKind::Neb;
    return config;
}

}  // namespace

namespace gpr::tests {

class PolicyCacheTest : public ::testing::Test {
public:
    static void pruneAndFreezeDimer();
    static void dimerHonoursShouldRebuildFactorAndPreservesTheta();
    static void dimerCallsRetainOncePerObservationRevision();
};

void PolicyCacheTest::pruneAndFreezeDimer()
{
    atmd::AtomicDimer dimer;
    const gpr::InputParameters params = twoAtomParams();
    dimer.atoms_config = twoAtomAtoms();
    dimer.gpr_model->initialize(params, dimer.atoms_config);
    constexpr int n_rows = 6;
    dimer.all_obs.R.resize(n_rows, 6);
    dimer.all_obs.E.resize(n_rows, 1);
    dimer.all_obs.G.resize(n_rows, 6);
    for (int i = 0; i < n_rows; ++i) {
        const Eigen::VectorXd x = pairAt(1.25 + 0.08 * i);
        const auto [energy, gradient] = ljAt(x);
        dimer.all_obs.R.row(i) = x.transpose();
        dimer.all_obs.E(i, 0) = energy;
        dimer.all_obs.G.row(i) = gradient.transpose();
    }
    dimer.all_obs.E(1, 0) = 25.0;
    dimer.all_obs.G.row(1).setZero();
    dimer.all_obs.G(1, 0) = -5.0;
    dimer.all_obs.G(1, 3) = 5.0;
    dimer.N_obs_init = 3;
    dimer.gpr_model->setHyperparameters(dimer.all_obs, dimer.atoms_config);
    dimer.gpr_model->optimize(dimer.all_obs);
    dimer.markGPRModelOptimizedForObservedData();
    dimer.stop_citeria_dimer.force = 0.05;
    const Eigen::VectorXd theta = dimer.gpr_model->packInlaHyperparameters();
    const gpr::Observation before = predict(*dimer.gpr_model, pairAt(1.55));

    // Initial rows are 0, 1 and 2. Keeping 4 then 0 puts an initial row
    // after a later row, so the harvest prefix cannot be sliced.
    FixedFreeze policy;
    policy.keep = {4, 0, 5};
    dimer.setTrainingPolicy(&policy);
    gpr::Observation witness;
    witness.R = dimer.all_obs.R.row(0);
    witness.E = dimer.all_obs.E.row(0);
    witness.G = dimer.all_obs.G.row(0);
    gpr::Coord axis = gpr::Coord::Zero(1, dimer.all_obs.R.cols());
    axis(0, 3) = 1.0;
    dimer.refitGPRModel(false, witness, axis);

    EXPECT_EQ(dimer.N_obs_init, 0);
    EXPECT_EQ(dimer.all_obs.R.rows(), 3);
    EXPECT_TRUE(dimer.hasOptimizedCurrentObservedData());
    const gpr::Observation after = predict(*dimer.gpr_model, pairAt(1.55));
    EXPECT_GT(std::abs(after.E(0, 0) - before.E(0, 0)), 0.1);
    expectMatchesFresh(*dimer.gpr_model, dimer.all_obs, params,
                       dimer.atoms_config, theta, pairAt(1.55));
    dimer.setTrainingPolicy(nullptr);
}

}  // namespace gpr::tests

TEST(PolicyCacheTest, DimerPruneAndFreezeMatchesAFreshRefit)
{
    gpr::tests::PolicyCacheTest::pruneAndFreezeDimer();
}

TEST(PolicyCacheTest, SessionPruneAndFreezeMatchesAFreshRefit)
{
    gpr::neb::ActiveLearningSession session;
    prepareSession(session, 6, true);
    const gpr::InputParameters params = twoAtomParams();
    const gpr::AtomsConfiguration atoms = twoAtomAtoms();
    const Eigen::VectorXd theta = session.gp.packInlaHyperparameters();
    const gpr::Observation before = predict(session.gp, pairAt(1.55));
    EvenFreeze policy;
    {
        gpr::neb::ActiveLearningSession::PolicyScope scope(
            &session, &policy, gpr::policy::SearchKind::Neb);
        EXPECT_NE(session.activePolicyContext(), nullptr);
        EXPECT_FALSE(session.refitGP(false));
        EXPECT_EQ(session.training_obs.R.rows(), 3);
        EXPECT_EQ(session.image_models[0].selectedIndices().size(), 3u);
        EXPECT_TRUE(session.image_models[1].selectedIndices().empty());
        const gpr::Observation after = predict(session.gp, pairAt(1.55));
        EXPECT_GT(std::abs(after.E(0, 0) - before.E(0, 0)), 0.1);
        expectImageMaps(session);
        expectMatchesFresh(session.gp, session.training_obs, params, atoms,
                           theta, pairAt(1.55));
    }
    EXPECT_EQ(session.activePolicyContext(), nullptr);
}

TEST(PolicyCacheTest, OcinebPruneAndFreezeMatchesAFreshRefit)
{
    gpr::neb::ActiveLearningSession session;
    prepareSession(session, 6, true);
    const Eigen::VectorXd extra = pairAt(1.9);
    const auto [energy, gradient] = ljAt(extra);
    session.appendObservation(0, extra, energy, gradient);
    const gpr::InputParameters params = twoAtomParams();
    const gpr::AtomsConfiguration atoms = twoAtomAtoms();
    const Eigen::VectorXd theta = session.gp.packInlaHyperparameters();
    EvenFreeze policy;
    {
        gpr::neb::ActiveLearningSession::PolicyScope outer_scope(
            &session, &policy, gpr::policy::SearchKind::OciNeb);
        const auto* outer_ctx = session.activePolicyContext();
        ASSERT_NE(outer_ctx, nullptr);
        EXPECT_TRUE(session.refitGPIfTrainingChanged(false));
        EXPECT_LT(session.training_obs.R.rows(), 7);
        expectImageMaps(session);
        expectMatchesFresh(session.gp, session.training_obs, params, atoms,
                           theta, pairAt(1.55));

        gpr::neb::GPNEBConfig config = shortNeb(session);
        config.max_outer_iter = 0;
        config.training_policy = &policy;
        config.training_search_kind = gpr::policy::SearchKind::OciNeb;
        gpr::neb::OCINEBConfig oci;
        oci.use_mmf = false;
        const Eigen::VectorXd initial = pairAt(1.3);
        Eigen::VectorXd final_state = pairAt(1.7);
        (void)gpr::neb::runOCINEB(ljAt, initial, final_state, 3, config, oci,
                                  session);
        // Nested gpNEB scope inside runOCINEB must restore outer_scope's
        // PolicyContext rather than clobbering it to nullptr.
        EXPECT_EQ(session.activePolicyContext(), outer_ctx);
        expectImageMaps(session);
        expectMatchesFresh(session.gp, session.training_obs, params, atoms,
                           theta, pairAt(1.55));
    }
    EXPECT_EQ(session.activePolicyContext(), nullptr);
}

TEST(PolicyCacheTest, GpnebPruneAndFreezeMatchesAFreshRefit)
{
    gpr::neb::ActiveLearningSession session;
    prepareSession(session, 6, true);
    const gpr::InputParameters params = twoAtomParams();
    const gpr::AtomsConfiguration atoms = twoAtomAtoms();
    const Eigen::VectorXd theta = session.gp.packInlaHyperparameters();
    EvenFreeze policy;
    gpr::neb::GPNEBConfig config = shortNeb(session);
    config.training_policy = &policy;
    const Eigen::VectorXd initial = pairAt(1.3);
    const Eigen::VectorXd final_state = pairAt(1.7);
    (void)gpr::neb::gpNEB(ljAt, initial, final_state, 3, config, &session);
    EXPECT_LT(session.training_obs.R.rows(), 6);
    expectImageMaps(session);
    expectMatchesFresh(session.gp, session.training_obs, params, atoms, theta,
                       pairAt(1.55));
}

TEST(PolicyCacheTest, RandomizedPruneAndFreezeMatchesAFreshRefit)
{
    const gpr::InputParameters params = twoAtomParams();
    const gpr::AtomsConfiguration atoms = twoAtomAtoms();
    for (int draw = 0; draw < 12; ++draw) {
        gpr::neb::ActiveLearningSession session;
        prepareSession(session, 6, true);
        const Eigen::VectorXd theta = session.gp.packInlaHyperparameters();
        const int n = static_cast<int>(session.training_obs.R.rows());
        std::mt19937 rng(1000u + static_cast<unsigned>(draw));
        std::vector<int> order(static_cast<std::size_t>(n));
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        const int keep_count =
            2 + static_cast<int>(rng() % static_cast<unsigned>(n - 2));
        order.resize(static_cast<std::size_t>(keep_count));
        FixedFreeze policy;
        policy.keep = order;
        gpr::neb::ActiveLearningSession::PolicyScope scope(
            &session, &policy, gpr::policy::SearchKind::OciNeb);
        EXPECT_FALSE(session.refitGP(false)) << draw;
        EXPECT_EQ(session.training_obs.R.rows(), keep_count) << draw;
        expectImageMaps(session);
        expectMatchesFresh(session.gp, session.training_obs, params, atoms,
                           theta, pairAt(1.55));
    }
}

namespace {

std::size_t incrementalFactorUpdates(const gpr::GaussianProcessRegression& gp)
{
#ifdef GPR_LINALG_SCALAPACK
    return gp.distributedFactorAppendsForTesting();
#else
    return gp.incrementalCholeskyUpdatesForTesting();
#endif
}

std::size_t fullFactorBuilds(const gpr::GaussianProcessRegression& gp)
{
#ifdef GPR_LINALG_SCALAPACK
    return gp.distributedTrainingCovarianceAssemblyCallsForTesting() -
           gp.distributedFactorAppendsForTesting();
#else
    return gp.fullCholeskyFactorizationsForTesting();
#endif
}

struct RebuildTogglePolicy : gpr::policy::TrainingPolicy {
    int freeze_after_refits = 0;
    bool rebuild = true;
    mutable int rebuild_queries = 0;
    mutable std::size_t baseline_incremental = 0;
    mutable std::size_t baseline_full = 0;
    mutable std::size_t observed_incremental = 0;
    mutable std::size_t observed_full = 0;

    bool should_retrain_hyperparameters(
        const gpr::policy::SearchState& state) const override
    {
        if (state.gp != nullptr && rebuild_queries > 0) {
            observed_incremental =
                incrementalFactorUpdates(*state.gp) - baseline_incremental;
            observed_full = fullFactorBuilds(*state.gp) - baseline_full;
        }
        if (state.hyperparameter_refits < freeze_after_refits) {
            return true;
        }
        return false;
    }

    bool should_rebuild_factor(
        const gpr::policy::SearchState& state) const override
    {
        if (rebuild_queries == 0 && state.gp != nullptr) {
            baseline_incremental = incrementalFactorUpdates(*state.gp);
            baseline_full = fullFactorBuilds(*state.gp);
        }
        ++rebuild_queries;
        return rebuild;
    }

    bool should_call_oracle(
        const gpr::policy::SearchState& state) const override
    {
        if (state.gp != nullptr && rebuild_queries > 0) {
            observed_incremental =
                incrementalFactorUpdates(*state.gp) - baseline_incremental;
            observed_full = fullFactorBuilds(*state.gp) - baseline_full;
        }
        return state.engine_would_call_oracle;
    }
};

}  // namespace

namespace gpr::tests {

void PolicyCacheTest::dimerHonoursShouldRebuildFactorAndPreservesTheta()
{
    for (const bool rebuild_flag: {false, true}) {
        atmd::AtomicDimer dimer;
        const gpr::InputParameters params = twoAtomParams();
        dimer.atoms_config = twoAtomAtoms();
        dimer.gpr_model->initialize(params, dimer.atoms_config);
        dimer.gpr_model->setHssvdBackend(false);
        constexpr int n_init = 4;
        dimer.all_obs.R.resize(n_init, 6);
        dimer.all_obs.E.resize(n_init, 1);
        dimer.all_obs.G.resize(n_init, 6);
        for (int i = 0; i < n_init; ++i) {
            const Eigen::VectorXd x = pairAt(1.25 + 0.08 * i);
            const auto [energy, gradient] = ljAt(x);
            dimer.all_obs.R.row(i) = x.transpose();
            dimer.all_obs.E(i, 0) = energy;
            dimer.all_obs.G.row(i) = gradient.transpose();
        }
        dimer.N_obs_init = n_init;
        dimer.stop_citeria_dimer.force = 0.05;
        dimer.gpr_model->setHyperparameters(dimer.all_obs, dimer.atoms_config);
        dimer.gpr_model->optimize(dimer.all_obs);
        dimer.applyLikelihoodNoiseFloorAfterRefit();
        dimer.markGPRModelOptimizedForObservedData();

        // Enable stationarity skip as well to verify a freeze never leaves
        // a reseeded theta or altered output normalization behind.
        dimer.gpr_model->setObjectiveStationaritySkipAuto(true);
        dimer.gpr_model->setLaplaceSkipScgThreshold(1e12);

        const Eigen::VectorXd theta_before =
            dimer.gpr_model->packInlaHyperparameters();
        const double noise_before = dimer.gpr_model->likelihoodNoiseVariance();
        const double mean_before = dimer.gpr_model->outputMean();
        const double scale_before = dimer.gpr_model->outputScale();

        // Append one new row so the cached 4-row factor is a strict prefix.
        const Eigen::VectorXd extra = pairAt(1.25 + 0.08 * n_init);
        const auto [e_extra, g_extra] = ljAt(extra);
        dimer.all_obs.R.conservativeResize(n_init + 1, 6);
        dimer.all_obs.E.conservativeResize(n_init + 1, 1);
        dimer.all_obs.G.conservativeResize(n_init + 1, 6);
        dimer.all_obs.R.row(n_init) = extra.transpose();
        dimer.all_obs.E(n_init, 0) = e_extra;
        dimer.all_obs.G.row(n_init) = g_extra.transpose();

        RebuildTogglePolicy policy;
        policy.freeze_after_refits = 0;
        policy.rebuild = rebuild_flag;
        dimer.setTrainingPolicy(&policy);

        gpr::Observation witness;
        witness.R = dimer.all_obs.R.row(0);
        witness.E = dimer.all_obs.E.row(0);
        witness.G = dimer.all_obs.G.row(0);
        gpr::Coord axis = gpr::Coord::Zero(1, 6);
        axis(0, 3) = 1.0;

        // Pass reinitialize=true and restricted_refit candidates: freeze must
        // still keep theta_before and output transform bit-for-bit intact.
        dimer.refitGPRModel(true, witness, axis);
        EXPECT_EQ(policy.rebuild_queries, 1);
        const std::size_t inc_delta =
            incrementalFactorUpdates(*dimer.gpr_model) -
            policy.baseline_incremental;
        const std::size_t full_delta =
            fullFactorBuilds(*dimer.gpr_model) - policy.baseline_full;
        if (rebuild_flag) {
            EXPECT_EQ(inc_delta, 0u);
            EXPECT_EQ(full_delta, 1u);
        } else {
            EXPECT_EQ(inc_delta, 1u);
            EXPECT_EQ(full_delta, 0u);
        }
        const Eigen::VectorXd theta_after =
            dimer.gpr_model->packInlaHyperparameters();
        ASSERT_EQ(theta_after.size(), theta_before.size());
        EXPECT_EQ(0, std::memcmp(theta_after.data(), theta_before.data(),
                                 sizeof(double) * static_cast<std::size_t>(
                                                      theta_before.size())));
        EXPECT_DOUBLE_EQ(dimer.gpr_model->likelihoodNoiseVariance(),
                         noise_before);
        EXPECT_DOUBLE_EQ(dimer.gpr_model->outputMean(), mean_before);
        EXPECT_DOUBLE_EQ(dimer.gpr_model->outputScale(), scale_before);

        // Also check restricted_refit=true (reinitialize=false) with
        // stationarity skip active.
        const Eigen::VectorXd extra2 = pairAt(1.25 + 0.08 * (n_init + 1));
        const auto [e_extra2, g_extra2] = ljAt(extra2);
        dimer.all_obs.R.conservativeResize(n_init + 2, 6);
        dimer.all_obs.E.conservativeResize(n_init + 2, 1);
        dimer.all_obs.G.conservativeResize(n_init + 2, 6);
        dimer.all_obs.R.row(n_init + 1) = extra2.transpose();
        dimer.all_obs.E(n_init + 1, 0) = e_extra2;
        dimer.all_obs.G.row(n_init + 1) = g_extra2.transpose();
        dimer.refitGPRModel(false, witness, axis);
        EXPECT_EQ(policy.rebuild_queries, 2);
        const Eigen::VectorXd theta_after2 =
            dimer.gpr_model->packInlaHyperparameters();
        EXPECT_EQ(0, std::memcmp(theta_after2.data(), theta_before.data(),
                                 sizeof(double) * static_cast<std::size_t>(
                                                      theta_before.size())));
        EXPECT_DOUBLE_EQ(dimer.gpr_model->outputMean(), mean_before);
        EXPECT_DOUBLE_EQ(dimer.gpr_model->outputScale(), scale_before);
        dimer.setTrainingPolicy(nullptr);
    }
}

}  // namespace gpr::tests

TEST(PolicyCacheTest, DimerHonoursShouldRebuildFactorAndPreservesTheta)
{
    gpr::tests::PolicyCacheTest::
        dimerHonoursShouldRebuildFactorAndPreservesTheta();
}

TEST(PolicyCacheTest, SessionHonoursShouldRebuildFactor)
{
    for (const bool rebuild_flag: {false, true}) {
        gpr::neb::ActiveLearningSession session;
        const gpr::InputParameters params = twoAtomParams();
        const gpr::AtomsConfiguration atoms = twoAtomAtoms();
        session.gp_setup = [params, atoms](gpr::InputParameters& out_params,
                                           gpr::AtomsConfiguration& out_atoms) {
            out_params = params;
            out_atoms = atoms;
        };
        session.initialise();
        session.gp.setHssvdBackend(false);
        for (int i = 0; i < 4; ++i) {
            const Eigen::VectorXd x = pairAt(1.25 + 0.08 * i);
            const auto [e, g] = ljAt(x);
            session.appendObservation(x, e, g);
        }
        session.refitGP(true);
        const Eigen::VectorXd extra = pairAt(1.25 + 0.08 * 4);
        const auto [energy, gradient] = ljAt(extra);
        session.appendObservation(extra, energy, gradient);

        RebuildTogglePolicy policy;
        policy.freeze_after_refits = 0;
        policy.rebuild = rebuild_flag;
        {
            gpr::neb::ActiveLearningSession::PolicyScope scope(
                &session, &policy, gpr::policy::SearchKind::Neb);

            EXPECT_FALSE(session.refitGP(false));
            EXPECT_EQ(policy.rebuild_queries, 1);
            const std::size_t inc_delta = incrementalFactorUpdates(session.gp) -
                                          policy.baseline_incremental;
            const std::size_t full_delta =
                fullFactorBuilds(session.gp) - policy.baseline_full;
            if (rebuild_flag) {
                EXPECT_EQ(inc_delta, 0u);
                EXPECT_EQ(full_delta, 1u);
            } else {
                EXPECT_EQ(inc_delta, 1u);
                EXPECT_EQ(full_delta, 0u);
            }
        }
        EXPECT_EQ(session.activePolicyContext(), nullptr);
    }
}

TEST(PolicyCacheTest, MinimizerHonoursShouldRebuildFactor)
{
    const gpr::AtomsConfiguration atoms = twoAtomAtoms();
    gpr::optim::MinimizationConfig config;
    config.max_iter = 3;
    config.max_oracle_calls = 10;
    config.gp_train_iter = 4;
    config.n_initial_perturb = 1;
    config.trust_radius = 1e-4;
    config.max_move = 0.05;
    config.conv_tol = 1e-8;
    config.use_hssvd_solver = false;
    config.verbose = false;
    config.seed = 42;
    const Eigen::VectorXd start = pairAt(1.4);

    for (const bool rebuild_flag: {false, true}) {
        RebuildTogglePolicy policy;
        policy.freeze_after_refits = 1;
        policy.rebuild = rebuild_flag;
        const auto res =
            gpr::optim::gp_minimize(ljAt, start, atoms, config, &policy);
        EXPECT_TRUE(std::isfinite(res.e_final));
        EXPECT_EQ(policy.rebuild_queries, 2);
        if (rebuild_flag) {
            EXPECT_EQ(policy.observed_incremental, 0u);
            EXPECT_EQ(policy.observed_full, 2u);
        } else {
            EXPECT_EQ(policy.observed_incremental, 2u);
            EXPECT_EQ(policy.observed_full, 0u);
        }
    }
}

TEST(PolicyCacheTest, NonSessionGpnebHonoursShouldRebuildFactor)
{
    gpr::neb::ActiveLearningSession template_session;
    prepareSession(template_session, 2, false);
    for (const bool rebuild_flag: {false, true}) {
        gpr::neb::GPNEBConfig config = shortNeb(template_session);
        config.attach_manifold_chart = false;
        config.use_hssvd_solver = false;
        config.principled_nugget = false;
        config.conv_tol = 1e-12;
        config.max_outer_iter = 2;
        RebuildTogglePolicy policy;
        policy.freeze_after_refits = 1;
        policy.rebuild = rebuild_flag;
        config.training_policy = &policy;
        const Eigen::VectorXd initial = pairAt(1.3);
        const Eigen::VectorXd final_state = pairAt(1.7);
        const auto res =
            gpr::neb::gpNEB(ljAt, initial, final_state, 3, config, nullptr);
        EXPECT_EQ(res.hyperparameter_refits, 1);
        EXPECT_EQ(policy.rebuild_queries, 2);
        if (rebuild_flag) {
            EXPECT_EQ(policy.observed_incremental, 0u);
            EXPECT_EQ(policy.observed_full, 1u);
        } else {
            EXPECT_EQ(policy.observed_incremental, 1u);
            EXPECT_EQ(policy.observed_full, 0u);
        }
    }
}

TEST(PolicyCacheTest, GpnebCallsRetainOncePerOuterStepOnSessionAndNonSession)
{
    struct DropTailEachCallPolicy : gpr::policy::TrainingPolicy {
        mutable int retain_calls = 0;
        mutable std::vector<int> input_sizes;

        std::vector<int> retain_training_rows(
            const std::vector<Eigen::VectorXd>& rows) const override
        {
            ++retain_calls;
            const int n = static_cast<int>(rows.size());
            input_sizes.push_back(n);
            const int target = n > 2 ? n - 1 : n;
            std::vector<int> keep(static_cast<std::size_t>(target));
            for (int i = 0; i < target; ++i)
                keep[static_cast<std::size_t>(i)] = i;
            return keep;
        }
    };

    gpr::neb::ActiveLearningSession template_session;
    prepareSession(template_session, 2, false);
    const Eigen::VectorXd initial = pairAt(1.3);
    const Eigen::VectorXd final_state = pairAt(1.7);

    gpr::neb::GPNEBConfig non_session_cfg = shortNeb(template_session);
    non_session_cfg.conv_tol = 1e-12;
    non_session_cfg.max_outer_iter = 3;
    DropTailEachCallPolicy non_session_policy;
    non_session_cfg.training_policy = &non_session_policy;
    (void)gpr::neb::gpNEB(ljAt, initial, final_state, 3, non_session_cfg,
                          nullptr);
    EXPECT_EQ(non_session_policy.retain_calls, 3);
    const std::vector<int> expected_inputs{3, 3, 3};
    EXPECT_EQ(non_session_policy.input_sizes, expected_inputs);

    gpr::neb::ActiveLearningSession session;
    session.gp_setup = template_session.gp_setup;
    gpr::neb::GPNEBConfig session_cfg = shortNeb(template_session);
    session_cfg.conv_tol = 1e-12;
    session_cfg.max_outer_iter = 3;
    DropTailEachCallPolicy session_policy;
    session_cfg.training_policy = &session_policy;
    (void)gpr::neb::gpNEB(ljAt, initial, final_state, 3, session_cfg, &session);
    // A cold session has the two endpoint rows before outer zero.
    // Retain that revision once, then retain each new outer-step revision.
    EXPECT_EQ(session_policy.retain_calls, 4);
    const std::vector<int> expected_session_inputs{2, 3, 3, 3};
    EXPECT_EQ(session_policy.input_sizes, expected_session_inputs);
    EXPECT_EQ(session.training_obs.R.rows(), 2);

    gpr::tests::PolicyCacheTest::dimerCallsRetainOncePerObservationRevision();
}

namespace {

struct DropLastRowPolicy : gpr::policy::TrainingPolicy {
    mutable int retain_calls = 0;
    mutable std::vector<int> input_sizes;

    std::vector<int> retain_training_rows(
        const std::vector<Eigen::VectorXd>& rows) const override
    {
        ++retain_calls;
        const int n = static_cast<int>(rows.size());
        input_sizes.push_back(n);
        std::vector<int> keep(static_cast<std::size_t>(n > 2 ? n - 1 : n));
        std::iota(keep.begin(), keep.end(), 0);
        return keep;
    }
};

struct KeepEveryRowPolicy : gpr::policy::TrainingPolicy {
    mutable int retain_calls = 0;

    std::vector<int> retain_training_rows(
        const std::vector<Eigen::VectorXd>& rows) const override
    {
        ++retain_calls;
        std::vector<int> keep(rows.size());
        std::iota(keep.begin(), keep.end(), 0);
        return keep;
    }
};

}  // namespace

TEST(PolicyCacheTest, AcceptedRecoveryGrowthRowIsRetainedUnderThePolicy)
{
    gpr::neb::ActiveLearningSession session;
    prepareSession(session, 3, true);
    const Eigen::VectorXd recovery_row = pairAt(1.9);
    const auto [energy, gradient] = ljAt(recovery_row);
    ASSERT_FALSE(
        gpr::neb::detail::hasPosition(session.training_obs, recovery_row));

    DropLastRowPolicy policy;
    const bool pruned = gpr::neb::detail::admitRecoveryGrowthObservation(
        session, &policy, 1, recovery_row, energy, gradient,
        /*admitted_this_outer_step=*/false);

    EXPECT_TRUE(pruned);
    EXPECT_EQ(policy.retain_calls, 1);
    EXPECT_EQ(policy.input_sizes, std::vector<int>{4});
    EXPECT_EQ(session.training_obs.R.rows(), 3);
    EXPECT_FALSE(
        gpr::neb::detail::hasPosition(session.training_obs, recovery_row));
    expectImageMaps(session);
}

TEST(PolicyCacheTest, ReadmittedRecoveryGrowthRowIsRetainedOncePerOuterStep)
{
    gpr::neb::ActiveLearningSession session;
    prepareSession(session, 3, true);
    DropLastRowPolicy policy;
    gpr::neb::ActiveLearningSession::PolicyScope scope(
        &session, &policy, gpr::policy::SearchKind::Neb);
    const Eigen::VectorXd recovery_row = pairAt(1.9);
    const auto [energy, gradient] = ljAt(recovery_row);

    // The acquisition batch admits the measured row and the outer step
    // retains it. The policy drops it.
    session.appendObservation(1, recovery_row, energy, gradient);
    ASSERT_TRUE(session.retainTrainingRowsForPolicy(policy));
    ASSERT_EQ(policy.retain_calls, 1);
    ASSERT_EQ(session.training_obs.R.rows(), 3);

    // The accepted recovery step admits the same observation again.
    EXPECT_FALSE(gpr::neb::detail::admitRecoveryGrowthObservation(
        session, &policy, 1, recovery_row, energy, gradient,
        /*admitted_this_outer_step=*/true));
    EXPECT_EQ(policy.retain_calls, 1);
    EXPECT_TRUE(session.hasCurrentChainCertificate(1, recovery_row));

    // The refit that closes the outer step must not ask in its place.
    session.refitGP(false);
    EXPECT_EQ(policy.retain_calls, 1);
}

TEST(PolicyCacheTest, KeptRecoveryGrowthRowIsCertifiedAndNotAppendedAgain)
{
    gpr::neb::ActiveLearningSession session;
    prepareSession(session, 3, true);
    KeepEveryRowPolicy policy;
    gpr::neb::ActiveLearningSession::PolicyScope scope(
        &session, &policy, gpr::policy::SearchKind::Neb);
#ifdef USE_READCON_DB
    std::array<double, 9> box{};
    box[0] = box[4] = box[8] = 25.0;
    const std::string archive_dir =
        ::testing::TempDir() + "/policy-kept-recovery-row";
    std::filesystem::remove_all(archive_dir);
    gpr::neb::ObservationArchive archive(archive_dir, {1, 1}, box);
    session.setObservationArchive(&archive);
#endif
    const Eigen::VectorXd recovery_row = pairAt(1.9);
    const auto [energy, gradient] = ljAt(recovery_row);

    // The acquisition batch admits the measured row and the outer step
    // retains it. The policy keeps every row.
    session.appendObservation(1, recovery_row, energy, gradient);
    ASSERT_FALSE(session.retainTrainingRowsForPolicy(policy));
    ASSERT_EQ(session.training_obs.R.rows(), 4);
    ASSERT_TRUE(
        gpr::neb::detail::hasPosition(session.training_obs, recovery_row));
    ASSERT_EQ(policy.retain_calls, 1);
    const std::uint64_t revision = session.trainingRevision();
    const int direct_draws = session.image_models[1].directObservationCount();
#ifdef USE_READCON_DB
    const auto archived = archive.size();
#endif

    // The accepted recovery step admits the same oracle result again. The
    // row survived retention, so only its certificate is recorded.
    EXPECT_FALSE(gpr::neb::detail::admitRecoveryGrowthObservation(
        session, &policy, 1, recovery_row, energy, gradient,
        /*admitted_this_outer_step=*/true));

    EXPECT_EQ(session.training_obs.R.rows(), 4);
    // A repeated draw would have raised the row's multiplicity to two.
    const auto row_index = static_cast<std::size_t>(3);
    const int draws = row_index < session.training_multiplicity.size()
                          ? session.training_multiplicity[row_index]
                          : 1;
    EXPECT_EQ(draws, 1);
    EXPECT_EQ(session.trainingRevision(), revision);
    EXPECT_EQ(session.image_models[1].directObservationCount(), direct_draws);
#ifdef USE_READCON_DB
    EXPECT_EQ(archive.size(), archived);
#endif
    EXPECT_TRUE(session.hasCurrentChainCertificate(1, recovery_row));
    EXPECT_EQ(policy.retain_calls, 1);
#ifdef USE_READCON_DB
    session.setObservationArchive(nullptr);
#endif
}

TEST(PolicyCacheTest, AdmittedRecoveryGrowthRowWithoutAPolicyIsNotAppendedAgain)
{
    gpr::neb::ActiveLearningSession session;
    prepareSession(session, 3, true);
#ifdef USE_READCON_DB
    std::array<double, 9> box{};
    box[0] = box[4] = box[8] = 25.0;
    const std::string archive_dir =
        ::testing::TempDir() + "/policy-admitted-recovery-row-no-policy";
    std::filesystem::remove_all(archive_dir);
    gpr::neb::ObservationArchive archive(archive_dir, {1, 1}, box);
    session.setObservationArchive(&archive);
#endif
    const Eigen::VectorXd recovery_row = pairAt(1.9);
    const auto [energy, gradient] = ljAt(recovery_row);

    // The acquisition batch admits the measured row. No policy retains it.
    session.appendObservation(1, recovery_row, energy, gradient);
    ASSERT_EQ(session.training_obs.R.rows(), 4);
    const std::uint64_t revision = session.trainingRevision();
    const int direct_draws = session.image_models[1].directObservationCount();
#ifdef USE_READCON_DB
    const auto archived = archive.size();
#endif

    EXPECT_FALSE(gpr::neb::detail::admitRecoveryGrowthObservation(
        session, nullptr, 1, recovery_row, energy, gradient,
        /*admitted_this_outer_step=*/false));

    EXPECT_EQ(session.training_obs.R.rows(), 4);
    const auto row_index = static_cast<std::size_t>(3);
    const int draws = row_index < session.training_multiplicity.size()
                          ? session.training_multiplicity[row_index]
                          : 1;
    EXPECT_EQ(draws, 1);
    EXPECT_EQ(session.trainingRevision(), revision);
    EXPECT_EQ(session.image_models[1].directObservationCount(), direct_draws);
#ifdef USE_READCON_DB
    EXPECT_EQ(archive.size(), archived);
#endif
    EXPECT_TRUE(session.hasCurrentChainCertificate(1, recovery_row));
#ifdef USE_READCON_DB
    session.setObservationArchive(nullptr);
#endif
}

TEST(PolicyCacheTest, DroppedRecoveryGrowthRowIsAdmittedOnceAndArchivedOnce)
{
    gpr::neb::ActiveLearningSession session;
    prepareSession(session, 3, true);
    DropLastRowPolicy policy;
    gpr::neb::ActiveLearningSession::PolicyScope scope(
        &session, &policy, gpr::policy::SearchKind::Neb);
#ifdef USE_READCON_DB
    std::array<double, 9> box{};
    box[0] = box[4] = box[8] = 25.0;
    const std::string archive_dir =
        ::testing::TempDir() + "/policy-dropped-recovery-row";
    std::filesystem::remove_all(archive_dir);
    gpr::neb::ObservationArchive archive(archive_dir, {1, 1}, box);
    session.setObservationArchive(&archive);
    const auto archive_start = archive.size();
#endif
    const Eigen::VectorXd recovery_row = pairAt(1.9);
    const auto [energy, gradient] = ljAt(recovery_row);

    // The acquisition batch admits and archives the measured row, and the
    // outer step's retention drops it.
    session.appendObservation(1, recovery_row, energy, gradient);
    ASSERT_TRUE(session.retainTrainingRowsForPolicy(policy));
    ASSERT_EQ(policy.retain_calls, 1);
    ASSERT_EQ(session.training_obs.R.rows(), 3);
    const std::uint64_t revision = session.trainingRevision();
#ifdef USE_READCON_DB
    ASSERT_EQ(archive.size(), archive_start + 1);
#endif

    // The accepted step admits the row again for its certificate. That is a
    // new training row, but not a new oracle result.
    EXPECT_FALSE(gpr::neb::detail::admitRecoveryGrowthObservation(
        session, &policy, 1, recovery_row, energy, gradient,
        /*admitted_this_outer_step=*/true));

    EXPECT_EQ(session.training_obs.R.rows(), 4);
    const auto row_index = static_cast<std::size_t>(3);
    const int draws = row_index < session.training_multiplicity.size()
                          ? session.training_multiplicity[row_index]
                          : 1;
    EXPECT_EQ(draws, 1);
    EXPECT_EQ(session.trainingRevision(), revision + 1);
    EXPECT_EQ(policy.retain_calls, 1);
    EXPECT_TRUE(session.hasCurrentChainCertificate(1, recovery_row));
#ifdef USE_READCON_DB
    EXPECT_EQ(archive.size(), archive_start + 1);
    session.setObservationArchive(nullptr);
#endif
}

TEST(PolicyCacheTest, AcceptedRecoveryGrowthRowWithoutAPolicyIsOnlyAppended)
{
    gpr::neb::ActiveLearningSession session;
    prepareSession(session, 3, true);
    const Eigen::VectorXd recovery_row = pairAt(1.9);
    const auto [energy, gradient] = ljAt(recovery_row);

    EXPECT_FALSE(gpr::neb::detail::admitRecoveryGrowthObservation(
        session, nullptr, 1, recovery_row, energy, gradient,
        /*admitted_this_outer_step=*/false));

    EXPECT_EQ(session.training_obs.R.rows(), 4);
    EXPECT_TRUE(
        gpr::neb::detail::hasPosition(session.training_obs, recovery_row));
    EXPECT_TRUE(session.hasCurrentChainCertificate(1, recovery_row));
}

namespace gpr::tests {

void PolicyCacheTest::dimerCallsRetainOncePerObservationRevision()
{
    struct DropTailEachCallPolicy : gpr::policy::TrainingPolicy {
        mutable int retain_calls = 0;
        mutable std::vector<int> input_sizes;
        std::vector<int> retain_training_rows(
            const std::vector<Eigen::VectorXd>& rows) const override
        {
            ++retain_calls;
            const int n = static_cast<int>(rows.size());
            input_sizes.push_back(n);
            const int keep_n = n > 2 ? n - 1 : n;
            std::vector<int> keep(static_cast<std::size_t>(keep_n));
            std::iota(keep.begin(), keep.end(), 0);
            return keep;
        }
    };

    atmd::AtomicDimer dimer;
    const gpr::InputParameters params = twoAtomParams();
    dimer.atoms_config = twoAtomAtoms();
    dimer.gpr_model->initialize(params, dimer.atoms_config);
    constexpr int n_init = 4;
    dimer.all_obs.R.resize(n_init, 6);
    dimer.all_obs.E.resize(n_init, 1);
    dimer.all_obs.G.resize(n_init, 6);
    for (int i = 0; i < n_init; ++i) {
        const Eigen::VectorXd x = pairAt(1.25 + 0.08 * i);
        const auto [energy, gradient] = ljAt(x);
        dimer.all_obs.R.row(i) = x.transpose();
        dimer.all_obs.E(i, 0) = energy;
        dimer.all_obs.G.row(i) = gradient.transpose();
    }
    dimer.N_obs_init = n_init;
    dimer.markObservedDataChanged();

    DropTailEachCallPolicy policy;
    dimer.setTrainingPolicy(&policy);

    gpr::Observation witness;
    witness.R = dimer.all_obs.R.row(0);
    witness.E = dimer.all_obs.E.row(0);
    witness.G = dimer.all_obs.G.row(0);
    gpr::Coord axis = gpr::Coord::Zero(1, 6);
    axis(0, 3) = 1.0;

    dimer.refitGPRModel(true, witness, axis);
    EXPECT_EQ(policy.retain_calls, 1);
    EXPECT_EQ(dimer.all_obs.R.rows(), 3);

    // A second refit without new admitted observations (e.g. a rejected
    // trial refit or higher-order saddle restart) must not re-run a
    // non-idempotent retain_training_rows on the already-retained set.
    dimer.refitGPRModel(false, witness, axis, true);
    EXPECT_EQ(policy.retain_calls, 1);
    EXPECT_EQ(dimer.all_obs.R.rows(), 3);

    // Admitting a new row advances all_obs_revision_, so the next refit
    // invokes retain_training_rows exactly once more.
    const Eigen::VectorXd extra = pairAt(1.65);
    const auto [e_extra, g_extra] = ljAt(extra);
    dimer.all_obs.R.conservativeResize(4, 6);
    dimer.all_obs.E.conservativeResize(4, 1);
    dimer.all_obs.G.conservativeResize(4, 6);
    dimer.all_obs.R.row(3) = extra.transpose();
    dimer.all_obs.E(3, 0) = e_extra;
    dimer.all_obs.G.row(3) = g_extra.transpose();
    dimer.markObservedDataChanged();

    dimer.refitGPRModel(false, witness, axis);
    EXPECT_EQ(policy.retain_calls, 2);
    const std::vector<int> expected_inputs{4, 4};
    EXPECT_EQ(policy.input_sizes, expected_inputs);
    EXPECT_EQ(dimer.all_obs.R.rows(), 3);
}

}  // namespace gpr::tests

TEST(PolicyCacheTest, NonSessionGpnebRetainImmediatelyUpdatesGpAndDeduplicates)
{
    const gpr::InputParameters params = twoAtomParams();
    const gpr::AtomsConfiguration atoms = twoAtomAtoms();
    gpr::neb::ActiveLearningSession template_session;
    template_session.gp_setup = [params, atoms](
                                    gpr::InputParameters& out_params,
                                    gpr::AtomsConfiguration& out_atoms) {
        out_params = params;
        out_atoms = atoms;
    };

    const Eigen::VectorXd initial = pairAt(1.3);
    const Eigen::VectorXd final_state = pairAt(1.7);

    auto run_with_keep = [&](bool with_duplicates, bool& checked_pre_refit) {
        int call_index = 0;
        std::vector<Eigen::VectorXd> measured_r;
        std::vector<double> measured_e;
        std::vector<Eigen::VectorXd> measured_g;

        auto poisoned_oracle = [&](const Eigen::VectorXd& x)
            -> std::pair<double, Eigen::VectorXd> {
            ++call_index;
            auto [e, g] = ljAt(x);
            if (call_index == 3) {
                // First interior measurement (outer 0): inject a huge spike
                // so a stale pre-prune factor is unmistakable.
                e = 50.0;
                g.setZero();
                g(0) = -10.0;
                g(3) = 10.0;
            }
            measured_r.push_back(x);
            measured_e.push_back(e);
            measured_g.push_back(g);
            return {e, g};
        };

        struct ImmediateCheckPolicy : gpr::policy::TrainingPolicy {
            bool duplicates = false;
            const gpr::InputParameters* params_ptr = nullptr;
            const gpr::AtomsConfiguration* atoms_ptr = nullptr;
            const std::vector<Eigen::VectorXd>* r_log = nullptr;
            const std::vector<double>* e_log = nullptr;
            const std::vector<Eigen::VectorXd>* g_log = nullptr;
            mutable bool* checked = nullptr;

            std::vector<int> retain_training_rows(
                const std::vector<Eigen::VectorXd>& rows) const override
            {
                if (rows.size() <= 3) return {0, 1, 2};
                if (duplicates) return {0, 1, 3, 1, -4, 99, 0};
                return {0, 1, 3};
            }

            bool should_retrain_hyperparameters(
                const gpr::policy::SearchState& state) const override
            {
                if (state.iteration == 0 && state.oracle_calls == 2) {
                    return true;
                }
                if (state.iteration == 0) {
                    // Train on {r0, r1, r2_poisoned} at the end of outer 0.
                    return true;
                }
                if (state.iteration == 1 && state.gp != nullptr) {
                    // Called inside optimizeUnlessPolicy BEFORE any refit or
                    // conditioning in optimizeUnlessPolicy runs: state.gp must
                    // ALREADY reflect the pruned {0, 1, 3} rows from
                    // retainTrainingObservation.
                    EXPECT_EQ(state.training_size, 3);
                    EXPECT_TRUE(state.gp->isDecomposedSuccessfully());
                    if (r_log->size() >= 4 &&
                        state.gp->isDecomposedSuccessfully()) {
                        gpr::Observation retained;
                        retained.R.resize(3, 6);
                        retained.E.resize(3, 1);
                        retained.G.resize(3, 6);
                        const int indices[3] = {0, 1, 3};
                        for (int out = 0; out < 3; ++out) {
                            const std::size_t idx =
                                static_cast<std::size_t>(indices[out]);
                            retained.R.row(out) = (*r_log)[idx].transpose();
                            retained.E(out, 0) = (*e_log)[idx];
                            retained.G.row(out) = (*g_log)[idx].transpose();
                        }

                        auto* live_gp =
                            const_cast<gpr::GaussianProcessRegression*>(
                                state.gp);
                        const Eigen::VectorXd dropped_pos = (*r_log)[2];
                        expectMatchesFresh(
                            *live_gp, retained, *params_ptr, *atoms_ptr,
                            live_gp->packInlaHyperparameters(), dropped_pos);
                        const gpr::Observation live_at_dropped =
                            predict(*live_gp, dropped_pos);
                        EXPECT_LT(std::abs(live_at_dropped.E(0, 0)), 5.0);
                        *checked = true;
                    }
                    return false;
                }
                return false;
            }
        };

        gpr::neb::GPNEBConfig cfg = shortNeb(template_session);
        cfg.use_hssvd_solver = false;
        cfg.conv_tol = 1e-12;
        cfg.max_outer_iter = 2;
        ImmediateCheckPolicy policy;
        policy.duplicates = with_duplicates;
        policy.params_ptr = &params;
        policy.atoms_ptr = &atoms;
        policy.r_log = &measured_r;
        policy.e_log = &measured_e;
        policy.g_log = &measured_g;
        policy.checked = &checked_pre_refit;
        cfg.training_policy = &policy;
        return gpr::neb::gpNEB(poisoned_oracle, initial, final_state, 3, cfg,
                               nullptr);
    };

    bool checked_dup = false;
    bool checked_clean = false;
    const auto dup_res = run_with_keep(true, checked_dup);
    const auto clean_res = run_with_keep(false, checked_clean);
    EXPECT_TRUE(checked_dup);
    EXPECT_TRUE(checked_clean);
    ASSERT_NE(dup_res.path, nullptr);
    ASSERT_NE(clean_res.path, nullptr);
    ASSERT_EQ(dup_res.path->numImages(), clean_res.path->numImages());
    EXPECT_EQ(dup_res.oracle_calls, clean_res.oracle_calls);
    for (int i = 0; i < dup_res.path->numImages(); ++i) {
        const auto& a = dup_res.path->image(i);
        const auto& b = clean_res.path->image(i);
        EXPECT_EQ(0, std::memcmp(&a.energy, &b.energy, sizeof(double)));
        ASSERT_EQ(a.positions.size(), b.positions.size());
        EXPECT_EQ(0, std::memcmp(a.positions.data(), b.positions.data(),
                                 sizeof(double) * static_cast<std::size_t>(
                                                      a.positions.size())));
    }

    // Pruning all rows in non-session gpNEB must immediately invalidate the
    // stale factor cache without crashing.
    struct EmptyRetainPolicy : gpr::policy::TrainingPolicy {
        mutable bool checked_empty = false;
        std::vector<int> retain_training_rows(
            const std::vector<Eigen::VectorXd>&) const override
        {
            return {};
        }
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            if (state.iteration == 0 && state.oracle_calls == 2) return true;
            if (state.gp != nullptr && state.training_size == 0) {
                EXPECT_FALSE(state.gp->isDecomposedSuccessfully());
                checked_empty = true;
            }
            return false;
        }
    } empty_policy;
    gpr::neb::GPNEBConfig empty_cfg = shortNeb(template_session);
    empty_cfg.use_hssvd_solver = false;
    empty_cfg.conv_tol = 1e-12;
    empty_cfg.max_outer_iter = 1;
    empty_cfg.training_policy = &empty_policy;
    (void)gpr::neb::gpNEB(ljAt, initial, final_state, 3, empty_cfg, nullptr);
    EXPECT_TRUE(empty_policy.checked_empty);
}

TEST(PolicyCacheTest, PolicyScopeRestoresNestedAndUnwoundContexts)
{
    gpr::neb::ActiveLearningSession session;
    EXPECT_EQ(session.activePolicyContext(), nullptr);

    gpr::policy::DefaultTrainingPolicy outer_policy;
    gpr::policy::FreezeHyperparametersPolicy inner_policy(1);
    {
        gpr::neb::ActiveLearningSession::PolicyScope outer(
            &session, &outer_policy, gpr::policy::SearchKind::OciNeb);
        ASSERT_NE(session.activePolicyContext(), nullptr);
        EXPECT_EQ(session.activePolicyContext()->policy, &outer_policy);
        EXPECT_EQ(session.activePolicyContext()->kind,
                  gpr::policy::SearchKind::OciNeb);
        outer.publishProgress(3, 9, 2, 7);
        EXPECT_EQ(session.activePolicyContext()->iteration, 3);
        EXPECT_EQ(session.activePolicyContext()->oracle_calls, 9);

        try {
            gpr::neb::ActiveLearningSession::PolicyScope inner(
                &session, &inner_policy, gpr::policy::SearchKind::Neb);
            ASSERT_NE(session.activePolicyContext(), nullptr);
            EXPECT_EQ(session.activePolicyContext()->policy, &inner_policy);
            EXPECT_EQ(session.activePolicyContext()->kind,
                      gpr::policy::SearchKind::Neb);
            throw std::runtime_error("unwind nested scope");
        } catch (const std::runtime_error&) {
        }

        // Unwinding inner must restore outer's context intact.
        ASSERT_NE(session.activePolicyContext(), nullptr);
        EXPECT_EQ(session.activePolicyContext()->policy, &outer_policy);
        EXPECT_EQ(session.activePolicyContext()->kind,
                  gpr::policy::SearchKind::OciNeb);
        EXPECT_EQ(session.activePolicyContext()->iteration, 3);
        EXPECT_EQ(session.activePolicyContext()->oracle_calls, 9);
    }
    EXPECT_EQ(session.activePolicyContext(), nullptr);
}
