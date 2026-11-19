// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "gpr/AtomicDimer.h"
#include "gpr/Enums.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/neb/OCINEBController.h"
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
    gpr::policy::PolicyContext context;
    context.policy = &policy;
    context.kind = gpr::policy::SearchKind::Neb;
    session.policy_context = &context;
    EXPECT_FALSE(session.refitGP(false));
    EXPECT_EQ(session.training_obs.R.rows(), 3);
    EXPECT_EQ(session.image_models[0].selectedIndices().size(), 3u);
    EXPECT_TRUE(session.image_models[1].selectedIndices().empty());
    const gpr::Observation after = predict(session.gp, pairAt(1.55));
    EXPECT_GT(std::abs(after.E(0, 0) - before.E(0, 0)), 0.1);
    expectImageMaps(session);
    expectMatchesFresh(session.gp, session.training_obs, params, atoms, theta,
                       pairAt(1.55));
    session.policy_context = nullptr;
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
    gpr::policy::PolicyContext context;
    context.policy = &policy;
    context.kind = gpr::policy::SearchKind::OciNeb;
    session.policy_context = &context;
    EXPECT_TRUE(session.refitGPIfTrainingChanged(false));
    EXPECT_LT(session.training_obs.R.rows(), 7);
    expectImageMaps(session);
    expectMatchesFresh(session.gp, session.training_obs, params, atoms, theta,
                       pairAt(1.55));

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
    expectImageMaps(session);
    expectMatchesFresh(session.gp, session.training_obs, params, atoms, theta,
                       pairAt(1.55));
    session.policy_context = nullptr;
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
        gpr::policy::PolicyContext context;
        context.policy = &policy;
        context.kind = gpr::policy::SearchKind::OciNeb;
        session.policy_context = &context;
        EXPECT_FALSE(session.refitGP(false)) << draw;
        EXPECT_EQ(session.training_obs.R.rows(), keep_count) << draw;
        expectImageMaps(session);
        expectMatchesFresh(session.gp, session.training_obs, params, atoms,
                           theta, pairAt(1.55));
        session.policy_context = nullptr;
    }
}
