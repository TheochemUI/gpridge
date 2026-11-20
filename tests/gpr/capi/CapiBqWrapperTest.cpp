// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The C++ wrapper reaches every gpr_bq_* function. The scenario is one
// noiseless observation (x0 = 0.3, y = 1.5) of a squared-exponential process
// with signal variance 2 and length scale 0.5; the constants match the C
// coverage test.

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <tuple>
#include <utility>
#include <vector>

#include "gpr/capi/gpr_optim.hpp"

namespace {

using gpr::capi::BayesianQuadrature;
using gpr::capi::BqBasis;
using gpr::capi::BqConfig;
using gpr::capi::BqHyperMode;
using gpr::capi::BqMeasure;
using gpr::capi::Error;

constexpr double kClosedForm = 1e-10;

BqConfig scenarioConfig()
{
    BqConfig config = gpr_bq_config_defaults();
    config.dimension = 1;
    config.kernel = GPR_BQ_KERNEL_SE;
    config.hyper_mode = GPR_BQ_HYPER_FIXED;
    config.magn_sigma2 = 2.0;
    config.lengthscale = 0.5;
    config.use_prior_mean = 0;
    return config;
}

BayesianQuadrature scenario()
{
    BayesianQuadrature bq = BayesianQuadrature::create(scenarioConfig());
    bq.train({0.3}, {1.5}, {0.0}, 1, 1);
    return bq;
}

int statusOf(const std::function<void()>& call)
{
    try {
        call();
    } catch (const Error& e) {
        return e.status();
    }
    return GPR_SUCCESS;
}

}  // namespace

TEST(CapiBqWrapper, ClosedFormsThroughEveryMethod)
{
    BqConfig ard = scenarioConfig();
    ard.dimension = 3;
    ard.ard = 1;
    BayesianQuadrature many = BayesianQuadrature::create(ard);
    EXPECT_EQ(many.dimension(), 3);
    EXPECT_EQ(many.n_lengthscales(), 3);
    EXPECT_EQ(many.n_observations(), 0);
    ard.dimension = 0;
    EXPECT_THROW((void)BayesianQuadrature::create(ard), Error);

    BayesianQuadrature bq = scenario();
    EXPECT_EQ(bq.n_observations(), 1);
    auto at = bq.predict({0.3}, 1, 1);
    EXPECT_NEAR(at.first[0], 1.5, kClosedForm);
    EXPECT_NEAR(at.second[0], 0.0, kClosedForm);
    auto away = bq.predict({0.8}, 1, 1);
    EXPECT_NEAR(away.first[0], 0.9097959895689501, kClosedForm);
    EXPECT_NEAR(away.second[0], 1.2642411176571153, kClosedForm);
    EXPECT_NEAR(bq.kernel_mean({0.0}, {1.0}, {0.3}, 1, 1)[0],
                1.6167507298728494, kClosedForm);
    EXPECT_NEAR(bq.kernel_double_integral({0.0}, {1.0}, 1), 1.527911309881829,
                kClosedForm);

    EXPECT_EQ(bq.magn_sigma2(), 2.0);
    EXPECT_EQ(bq.extra_sigma2(), 0.0);
    EXPECT_EQ(bq.lengthscales(), std::vector<double>{0.5});
    bq.set_lengthscales({0.25});
    EXPECT_EQ(bq.lengthscales(), std::vector<double>{0.25});
    EXPECT_EQ(bq.magn_sigma2(), 2.0);
    EXPECT_NEAR(bq.predict({0.8}, 1, 1).first[0], 0.20300292485491905,
                kClosedForm);
    bq.set_magn_sigma2(3.0);
    EXPECT_EQ(bq.lengthscales(), std::vector<double>{0.25});
    EXPECT_NEAR(bq.predict({0.8}, 1, 1).second[0], 2.9450530833337973,
                kClosedForm);
    bq.set_extra_sigma2(0.5);
    auto pinned = bq.predict({0.3}, 1, 1);
    EXPECT_NEAR(pinned.first[0], 1.2857142857142858, kClosedForm);
    EXPECT_NEAR(pinned.second[0], 0.4285714285714284, kClosedForm);
    EXPECT_EQ(statusOf([&] { bq.set_lengthscales({-1.0}); }),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(statusOf([&] { bq.set_magn_sigma2(0.0); }), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(statusOf([&] { bq.set_extra_sigma2(-0.5); }),
              GPR_ERR_INVALID_ARG);

    BqConfig two = scenarioConfig();
    two.dimension = 2;
    two.ard = 1;
    bq.reset(two);
    EXPECT_EQ(bq.n_observations(), 0);
    EXPECT_EQ(bq.dimension(), 2);
    EXPECT_EQ(bq.n_lengthscales(), 2);
    EXPECT_EQ(statusOf([&] {
                  (void)bq.integrate({0.0, 0.0}, {1.0, 1.0}, 2);
              }),
              GPR_ERR_NOT_TRAINED);
}

TEST(CapiBqWrapper, BasisMeasuresAndFitting)
{
    BayesianQuadrature bq = scenario();
    EXPECT_EQ(bq.basis(), BqBasis::FollowConfig);
    for (BqBasis wanted:
         {BqBasis::Constant, BqBasis::None, BqBasis::FollowConfig}) {
        bq.set_basis(wanted);
        EXPECT_EQ(bq.basis(), wanted);
    }
    EXPECT_EQ(statusOf([&] { bq.set_basis(BqBasis::Affine); }),
              GPR_ERR_INVALID_ARG);

    BqConfig constant = scenarioConfig();
    constant.use_prior_mean = 1;
    BayesianQuadrature flat = BayesianQuadrature::create(constant);
    flat.train({0.2, 0.5, 0.8}, {3.7, 3.7, 3.7}, {0.0, 0.0, 0.0}, 3, 1);
    auto gaussian = flat.integrate_measure(BqMeasure::Gaussian, {0.0}, {2.0},
                                           {0.4}, {0.09}, 1);
    EXPECT_NEAR(std::get<0>(gaussian), 3.7, 1e-12);
    EXPECT_EQ(std::get<2>(gaussian), 1.0);
    auto lebesgue =
        flat.integrate_measure(BqMeasure::LebesgueBox, {0.0}, {2.0}, {}, {}, 1);
    EXPECT_NEAR(std::get<0>(lebesgue), 7.4, 1e-12);
    EXPECT_EQ(std::get<2>(lebesgue), 2.0);
    auto uniform =
        flat.integrate_measure(BqMeasure::UniformBox, {0.0}, {2.0}, {}, {}, 1);
    EXPECT_NEAR(std::get<0>(uniform), 3.7, 1e-12);
    auto uncertainty = flat.integrate_uncertainty(BqMeasure::Gaussian, {0.0},
                                                  {2.0}, {0.4}, {0.09}, 1);
    EXPECT_NEAR(uncertainty.mean, 3.7, 1e-12);
    EXPECT_EQ(uncertainty.measure_mass, 1.0);

    BayesianQuadrature affine = BayesianQuadrature::create(scenarioConfig());
    affine.set_basis(BqBasis::Affine);
    affine.train({0.1, 0.4, 0.9}, {1.3, 1.9, 2.9}, {0.0, 0.0, 0.0}, 3, 1);
    EXPECT_NEAR(std::get<0>(affine.integrate_measure(BqMeasure::Gaussian, {0.0},
                                                     {1.0}, {0.5}, {0.04}, 1)),
                2.1, 1e-12);

    BqConfig fit = scenarioConfig();
    fit.magn_sigma2 = 1.0;
    fit.lengthscale = 0.4;
    BayesianQuadrature grown = BayesianQuadrature::create(fit);
    grown.train({0.0, 0.3, 0.6}, {0.0, 0.09, 0.36}, {1e-8, 1e-8, 1e-8}, 3, 1);
    grown.append({0.9, 1.0}, {0.81, 1.0}, {1e-8, 1e-8}, 2, 1, false);
    EXPECT_EQ(grown.n_observations(), 5);
    EXPECT_EQ(grown.lengthscales(), std::vector<double>{0.4});
    auto fitted = grown.fit_hyperparameters(BqHyperMode::Ml);
    EXPECT_EQ(fitted.first.n_lengthscales, 1);
    EXPECT_EQ(fitted.first.failed_trials, 0);
    EXPECT_EQ(fitted.second, grown.lengthscales());
    EXPECT_EQ(fitted.first.signal_variance, grown.magn_sigma2());
}

TEST(CapiBqWrapper, ReportsSelectionAndCalibration)
{
    BqConfig config = scenarioConfig();
    config.use_prior_mean = 1;
    BayesianQuadrature pick = BayesianQuadrature::create(config);
    pick.train({0.1, 0.9}, {0.2, 0.4}, {1e-6, 1e-6}, 2, 1);
    const std::vector<double> candidates{0.15, 0.5, 0.52, 0.95};
    auto reductions =
        pick.candidate_variance_reduction({0.0}, {1.0}, candidates, {}, 4, 1);
    auto selected =
        pick.select_batch_candidates({0.0}, {1.0}, candidates, {}, 4, 1, 2);
    std::size_t best = 0;
    for (std::size_t i = 1; i < reductions.size(); ++i)
        if (reductions[i] > reductions[best]) best = i;
    EXPECT_EQ(static_cast<std::size_t>(selected.first[0]), best);
    EXPECT_NEAR(selected.second[0], reductions[best], 1e-12);
    EXPECT_NE(selected.first[0], selected.first[1]);

    BayesianQuadrature bq = BayesianQuadrature::create(config);
    bq.train({0.0, 0.25, 0.5, 0.75, 1.0}, {-0.6, -0.1, 0.4, 0.9, 1.4},
             {0.0, 1e-4, 2e-4, 1e-4, 0.0}, 5, 1);
    auto integral = bq.integrate({0.0}, {1.0}, 1);
    EXPECT_EQ(bq.integrate_report({0.0}, {1.0}, 1).mean, integral.first);
    const std::vector<double> limits{0.25, 0.75, 1.0};
    auto cumulative = bq.integrate_cumulative({0.0}, limits, 3, 1);
    EXPECT_NEAR(cumulative.second[8], integral.second, 1e-10);
    auto draws = bq.sample_cumulative({0.0}, limits, 3, 1, 4, 7);
    EXPECT_EQ(draws, bq.sample_cumulative({0.0}, limits, 3, 1, 4, 7));
    EXPECT_EQ(bq.calibrate_loo(0.9).components, 5u);
    auto scores = bq.calibrate_loo_scores(0.9);
    EXPECT_EQ(scores.first.z_score_count, 5u);
    EXPECT_EQ(scores.second.size(), 5u);

    BayesianQuadrature bounded = BayesianQuadrature::create(scenarioConfig());
    bounded.train_bounded({0.2, 0.5, 0.8}, {1.0, 1.4, 1.1}, {1e-6, 1e-6, 1e-6},
                          {0.0}, {1.0}, 3, 1);
    EXPECT_EQ(bounded.n_observations(), 3);
}

TEST(CapiBqWrapper, OwnershipAndMovedFromWrapper)
{
    BayesianQuadrature bq = scenario();
    EXPECT_TRUE(static_cast<bool>(bq));
    EXPECT_TRUE(bq.owns());
    EXPECT_FALSE(static_cast<bool>(BayesianQuadrature()));

    BayesianQuadrature moved = std::move(bq);
    EXPECT_FALSE(static_cast<bool>(bq));
    EXPECT_FALSE(bq.owns());
    EXPECT_TRUE(moved.owns());
    EXPECT_EQ(statusOf([&] { (void)bq.dimension(); }), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(statusOf([&] { (void)bq.n_observations(); }),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(statusOf([&] { (void)bq.n_lengthscales(); }),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(moved.dimension(), 1);

    gpr_bq_t raw = moved.release();
    EXPECT_NE(raw, nullptr);
    EXPECT_FALSE(moved.owns());
    EXPECT_FALSE(static_cast<bool>(moved));
    EXPECT_EQ(statusOf([&] { (void)moved.dimension(); }), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_dimension(raw), 1);

    {
        BayesianQuadrature borrowed(raw, gpr::capi::borrow);
        EXPECT_FALSE(borrowed.owns());
        EXPECT_TRUE(static_cast<bool>(borrowed));
        EXPECT_EQ(borrowed.dimension(), 1);
    }
    EXPECT_EQ(gpr_bq_dimension(raw), 1);
    gpr_bq_destroy(raw);
}

// The C count queries return 0 both for an empty model and for a destroyed
// handle, and only the second leaves a failure in the status.
TEST(CapiBqWrapper, CountsTellAnEmptyModelFromADestroyedHandle)
{
    BayesianQuadrature empty = BayesianQuadrature::create(scenarioConfig());
    EXPECT_EQ(statusOf([&] { (void)empty.predict({0.4}, 1, 1); }),
              GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(empty.n_observations(), 0);

    const BqConfig config = scenarioConfig();
    gpr_bq_t raw = gpr_bq_create(&config);
    ASSERT_NE(raw, nullptr);
    BayesianQuadrature borrowed(raw, gpr::capi::borrow);
    EXPECT_EQ(borrowed.n_observations(), 0);
    gpr_bq_destroy(raw);
    EXPECT_EQ(statusOf([&] { (void)borrowed.dimension(); }),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(statusOf([&] { (void)borrowed.n_observations(); }),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(statusOf([&] { (void)borrowed.n_lengthscales(); }),
              GPR_ERR_NULL_HANDLE);
}

// The wrapper sizes its output buffers from the counts before the checked
// call. A negative count must be an invalid argument, not a std::size_t that
// wraps to a huge allocation.
TEST(CapiBqWrapper, NegativeCountsAreInvalidArguments)
{
    BayesianQuadrature bq = scenario();
    const std::vector<double> limits{0.5, 1.0};
    const std::vector<double> candidates{0.1, 0.9};
    const std::vector<std::pair<const char*, std::function<void()>>> calls{
        {"n_queries must be non-negative",
         [&] { (void)bq.predict({0.4}, -1, 1); }},
        {"n_points must be non-negative",
         [&] { (void)bq.kernel_mean({0.0}, {1.0}, {0.3}, -1, 1); }},
        {"n_limits must be non-negative",
         [&] { (void)bq.integrate_cumulative({0.0}, limits, -2, 1); }},
        {"n_limits must be non-negative",
         [&] { (void)bq.sample_cumulative({0.0}, limits, -2, 1, 3, 7); }},
        {"n_draws must be non-negative",
         [&] { (void)bq.sample_cumulative({0.0}, limits, 2, 1, -3, 7); }},
        {"n_candidates must be non-negative",
         [&] {
             (void)bq.candidate_variance_reduction({0.0}, {1.0}, candidates, {},
                                                   -2, 1);
         }},
        {"batch_size must be non-negative",
         [&] {
             (void)bq.select_batch_candidates({0.0}, {1.0}, candidates, {}, 2,
                                              1, -1);
         }},
    };
    for (const auto& [message, call]: calls) {
        try {
            call();
            ADD_FAILURE() << "no error for " << message;
        } catch (const Error& e) {
            EXPECT_EQ(e.status(), GPR_ERR_INVALID_ARG) << message;
            EXPECT_STREQ(e.what(), message);
        }
    }
    EXPECT_EQ(bq.n_observations(), 1);
}

// A cleared vector keeps its allocation, so data() is not NULL even though the
// buffer is absent. The wrapper must pass NULL with length 0, as the C
// contract for an optional buffer says.
TEST(CapiBqWrapper, AClearedVectorIsAnAbsentOptionalBuffer)
{
    const std::vector<double> x = {0.2, 0.5, 0.8};
    const std::vector<double> y = {1.0, 1.4, 1.1};
    std::vector<double> cleared = {1e-3, 2e-3, 3e-3};
    cleared.clear();
    ASSERT_NE(cleared.data(), nullptr);
    ASSERT_EQ(cleared.size(), 0u);

    BayesianQuadrature never_allocated =
        BayesianQuadrature::create(scenarioConfig());
    never_allocated.train(x, y, {}, 3, 1);
    BayesianQuadrature trained = BayesianQuadrature::create(scenarioConfig());
    trained.train(x, y, cleared, 3, 1);
    EXPECT_EQ(trained.n_observations(), 3);
    EXPECT_EQ(trained.predict({0.4}, 1, 1),
              never_allocated.predict({0.4}, 1, 1));

    BayesianQuadrature bounded = BayesianQuadrature::create(scenarioConfig());
    bounded.train_bounded(x, y, cleared, {0.0}, {1.0}, 3, 1);
    EXPECT_EQ(bounded.n_observations(), 3);

    BayesianQuadrature grown = BayesianQuadrature::create(scenarioConfig());
    grown.train({0.2, 0.5}, {1.0, 1.4}, cleared, 2, 1);
    grown.append({0.8}, {1.1}, cleared, 1, 1, false);
    EXPECT_EQ(grown.n_observations(), 3);
    EXPECT_EQ(grown.predict({0.4}, 1, 1), never_allocated.predict({0.4}, 1, 1));

    std::vector<double> no_points = {0.3};
    no_points.clear();
    ASSERT_NE(no_points.data(), nullptr);
    EXPECT_EQ(trained.kernel_mean({0.0}, {1.0}, no_points, 3, 1),
              trained.kernel_mean({0.0}, {1.0}, {}, 3, 1));

    std::vector<double> no_noise = {0.5};
    no_noise.clear();
    const std::vector<double> candidates = {0.1, 0.9};
    EXPECT_EQ(trained.candidate_variance_reduction({0.0}, {1.0}, candidates,
                                                   no_noise, 2, 1),
              trained.candidate_variance_reduction({0.0}, {1.0}, candidates, {},
                                                   2, 1));
}
