// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "gpr/capi/gpr_optim.hpp"
#include "gpr/capi/gpr_optim_c.h"
#include "gpr/covariance_functions/KernelAlgebra.h"
#include "gpr/potentials/PotentialWrapper.h"

namespace {

double c_covariance(gpr_kernel_t kernel, const double* left,
                    const double* right, int dimensions)
{
    double value = 0.0;
    EXPECT_EQ(gpr_kernel_covariance_checked(kernel, left, dimensions, 1, right,
                                            dimensions, 1, dimensions, -1, -1,
                                            &value, 1),
              GPR_SUCCESS);
    return value;
}

double cpp_covariance(const gpr::KernelExpr& kernel, const double* left,
                      const double* right, int dimensions)
{
    Eigen::Map<const Eigen::VectorXd> left_map(left, dimensions);
    Eigen::Map<const Eigen::VectorXd> right_map(right, dimensions);
    return kernel.get()->covarianceBlock(left_map.transpose(),
                                         right_map.transpose(), -1, -1)(0, 0);
}

void affine_feature(const double* input, int n_in, double* output, int n_out,
                    double* jacobian, void*)
{
    EXPECT_EQ(n_in, 2);
    EXPECT_EQ(n_out, 2);
    output[0] = input[0] + 0.5 * input[1];
    output[1] = 1.5 * input[1];
    jacobian[0] = 1.0;
    jacobian[1] = 0.5;
    jacobian[2] = 0.0;
    jacobian[3] = 1.5;
}

}  // namespace

TEST(CapiPriorAlgebra, AbiVersionAndCheckedKernelAlgebra)
{
    EXPECT_EQ(GPR_C_ABI_MAJOR, 1);
    EXPECT_EQ(GPR_C_ABI_MINOR, 14);
    EXPECT_EQ(GPR_ABI_CHECK(), GPR_SUCCESS);

    const double lengths[2] = {0.8, 1.1};
    const double left[2] = {0.3, -0.2};
    const double right[2] = {-0.1, 0.4};

    gpr_kernel_t se = gpr_kernel_squared_exponential(lengths, 2, 1.3);
    gpr_kernel_t mat = gpr_kernel_matern52(lengths, 2, 0.7);
    gpr_kernel_t prod = gpr_kernel_product(se, mat);
    gpr_kernel_t sum = gpr_kernel_sum(se, gpr_kernel_constant(0.5, 2));
    ASSERT_NE(se, nullptr);
    ASSERT_NE(mat, nullptr);
    ASSERT_NE(prod, nullptr);
    ASSERT_NE(sum, nullptr);

    double val = 0.0;
    // Undersized output buffer is rejected before touching memory.
    EXPECT_EQ(gpr_kernel_covariance_checked(prod, left, 2, 1, right, 2, 1, 2,
                                            -1, -1, &val, 0),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_kernel_covariance_checked(prod, left, 2, 1, right, 2, 1, 2,
                                            -1, -1, &val, 1),
              GPR_SUCCESS);
    EXPECT_NEAR(val, 0.47194768569433471, 1e-12);

    gpr_kernel_destroy(sum);
    gpr_kernel_destroy(prod);
    gpr_kernel_destroy(mat);
    gpr_kernel_destroy(se);
}

TEST(CapiPriorAlgebra, NullArraysUseNullHandleStatus)
{
    const double values[1] = {1.0};

    EXPECT_EQ(gpr_kernel_squared_exponential(nullptr, 1, 1.0), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_kernel_linear(nullptr, nullptr, 1), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);

    gpr_kernel_t kernel = gpr_kernel_constant(1.0, 1);
    ASSERT_NE(kernel, nullptr);
    EXPECT_EQ(gpr_kernel_active_dims(kernel, nullptr, 1, 1), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_kernel_periodize(kernel, nullptr, 1, 1), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_kernel_covariance_checked(kernel, values, 1, 1, values, 1, 1,
                                            1, -1, -1, nullptr, 1),
              GPR_ERR_NULL_HANDLE);
    gpr_kernel_destroy(kernel);

    EXPECT_EQ(gpr_prior_mean_linear(nullptr, 1, 0.0), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);

    double mean = 0.0;
    double variance = 0.0;
    EXPECT_EQ(gpr_prior_merge_experts_checked(GPR_EXPERT_POE, nullptr, 1,
                                              values, 1, nullptr, 0, 1, 0.0,
                                              1.0, &mean, &variance),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
}

TEST(CapiPriorAlgebra, KernelBuildersMatchCppValues)
{
    const double left[2] = {0.3, -0.2};
    const double right[2] = {-0.1, 0.4};
    const double variances[2] = {0.6, 1.2};
    const double offset[2] = {0.1, -0.3};
    const double lengths[2] = {0.8, 1.1};
    const double active_length[1] = {1.1};
    const int active[1] = {1};
    const double shifts[6] = {0.0, 0.0, 0.5, 0.0, -0.5, 0.0};

    gpr_kernel_t linear = gpr_kernel_linear(variances, offset, 2);
    gpr_kernel_t se = gpr_kernel_squared_exponential(lengths, 2, 1.3);
    gpr_kernel_t scaled = gpr_kernel_scale(0.7, se);
    gpr_kernel_t active_base =
        gpr_kernel_squared_exponential(active_length, 1, 1.3);
    gpr_kernel_t active_dims =
        gpr_kernel_active_dims(active_base, active, 1, 2);
    gpr_kernel_t invariant = gpr_kernel_invariant_swap(se, 0, 1, 2);
    gpr_kernel_t periodized = gpr_kernel_periodize(se, shifts, 3, 2);
    gpr_kernel_t changed =
        gpr_kernel_change_of_variables(se, 2, 2, affine_feature, nullptr);
    ASSERT_NE(linear, nullptr);
    ASSERT_NE(se, nullptr);
    ASSERT_NE(active_base, nullptr);
    ASSERT_NE(scaled, nullptr);
    ASSERT_NE(active_dims, nullptr);
    ASSERT_NE(invariant, nullptr);
    ASSERT_NE(periodized, nullptr);
    ASSERT_NE(changed, nullptr);

    const auto cpp_linear =
        gpr::Kernel::linear((Eigen::VectorXd(2) << 0.6, 1.2).finished(),
                            (Eigen::VectorXd(2) << 0.1, -0.3).finished());
    const auto cpp_se = gpr::Kernel::squaredExponential(gpr::Ard::anisotropic(
        (Eigen::VectorXd(2) << 0.8, 1.1).finished(), 1.3));
    const auto cpp_scaled = 0.7 * cpp_se;
    const auto cpp_active = gpr::Kernel::activeDims(
        {1}, gpr::Kernel::squaredExponential(gpr::Ard::isotropic(1.1, 1.3)), 2);
    const auto cpp_invariant =
        cpp_se * gpr::Kernel::invariant(gpr::InvariantGroup::swap(0, 1, 2));
    const std::vector<Eigen::VectorXd> cpp_shifts = {
        Eigen::Vector2d::Zero(), (Eigen::Vector2d() << 0.5, 0.0).finished(),
        (Eigen::Vector2d() << -0.5, 0.0).finished()};
    const auto cpp_periodized = cpp_se * gpr::Kernel::periodize(cpp_shifts);
    const auto cpp_changed = gpr::Kernel::changeOfVariables(
        [](const Eigen::VectorXd& input, Eigen::VectorXd& output,
           Eigen::MatrixXd& jacobian) {
            output.resize(2);
            output << input[0] + 0.5 * input[1], 1.5 * input[1];
            jacobian.resize(2, 2);
            jacobian << 1.0, 0.5, 0.0, 1.5;
        },
        2, cpp_se);

    EXPECT_NEAR(c_covariance(linear, left, right, 2),
                cpp_covariance(cpp_linear, left, right, 2), 1e-12);
    EXPECT_NEAR(c_covariance(scaled, left, right, 2),
                cpp_covariance(cpp_scaled, left, right, 2), 1e-12);
    EXPECT_NEAR(c_covariance(active_dims, left, right, 2),
                cpp_covariance(cpp_active, left, right, 2), 1e-12);
    EXPECT_NEAR(c_covariance(invariant, left, right, 2),
                cpp_covariance(cpp_invariant, left, right, 2), 1e-12);
    EXPECT_NEAR(c_covariance(periodized, left, right, 2),
                cpp_covariance(cpp_periodized, left, right, 2), 1e-12);
    EXPECT_NEAR(c_covariance(changed, left, right, 2),
                cpp_covariance(cpp_changed, left, right, 2), 1e-12);

    gpr_kernel_destroy(changed);
    gpr_kernel_destroy(periodized);
    gpr_kernel_destroy(invariant);
    gpr_kernel_destroy(active_dims);
    gpr_kernel_destroy(active_base);
    gpr_kernel_destroy(scaled);
    gpr_kernel_destroy(se);
    gpr_kernel_destroy(linear);
}

TEST(CapiPriorAlgebra, KennedyOHaganAndExpertMergeThroughCApiAndCppWrapper)
{
    // Two-level Kennedy-O'Hagan co-kriging through C API.
    const double x_low[10] = {-0.8, -0.6, -0.2, 0.3, 0.1,
                              -0.5, 0.5,  0.2,  0.7, -0.4};
    const double e_low[5] = {1.0, 2.0, -0.5, 1.5, 0.8};
    const double x_high[6] = {-0.8, -0.6, 0.1, -0.5, 0.7, -0.4};
    const double e_high[3] = {2.1, -0.9, 1.7};

    gpr_koh_t koh = gpr_koh_create(GPR_KOH_KERNEL_SE, GPR_KOH_KERNEL_MATERN52,
                                   1, 1, 0, 1.0, 1e-8, 1e-8);
    ASSERT_NE(koh, nullptr);
    ASSERT_EQ(gpr_koh_fit_checked(koh, x_low, 10, e_low, 5, nullptr, 0, 5,
                                  x_high, 6, e_high, 3, nullptr, 0, 3, 2, 1),
              GPR_SUCCESS);

    double rho = 0.0;
    ASSERT_EQ(gpr_koh_get_rho(koh, &rho), GPR_SUCCESS);
    EXPECT_TRUE(std::isfinite(rho));

    double pred_e[3] = {};
    double pred_v[3] = {};
    ASSERT_EQ(gpr_koh_predict_checked(koh, x_high, 6, 3, 2, pred_e, 3, pred_v,
                                      3, nullptr, 0, nullptr, 0),
              GPR_SUCCESS);
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(pred_e[i], e_high[i], 1e-3);
        EXPECT_GE(pred_v[i], 0.0);
    }
    gpr_koh_destroy(koh);

    // Expert merging (BCM & rBCM) and calibrated weight learning.
    const double means[2] = {1.0, 3.0};
    const double vars[2] = {0.5, 0.5};
    double m_bcm = 0.0;
    double v_bcm = 0.0;
    ASSERT_EQ(gpr_prior_merge_experts_checked(GPR_EXPERT_BCM, means, 2, vars, 2,
                                              nullptr, 0, 2, 2.0, 1.0, &m_bcm,
                                              &v_bcm),
              GPR_SUCCESS);
    EXPECT_NEAR(m_bcm, 2.0, 1e-12);
    EXPECT_GT(v_bcm, 0.0);

    const double targets[4] = {1.0, 2.0, 3.0, 4.0};
    const double cal_means[8] = {1.01, 5.0, 1.99, 5.0, 3.02, 5.0, 3.98, 5.0};
    const double cal_vars[8] = {0.02, 0.05, 0.02, 0.05, 0.02, 0.05, 0.02, 0.05};
    double weights[2] = {};
    ASSERT_EQ(gpr_prior_learn_expert_weights_checked(
                  targets, 4, cal_means, 8, cal_vars, 8, 4, 2, weights, 2),
              GPR_SUCCESS);
    EXPECT_NEAR(weights[0] + weights[1], 1.0, 1e-12);
    EXPECT_GT(weights[0], 0.85);

    // C++ RAII wrapper parity check.
    auto k_cpp = gpr::capi::KernelHandle::squared_exponential({0.8, 1.1}, 1.3) *
                 gpr::capi::KernelHandle::matern52({0.8, 1.1}, 0.7);
    const auto block = k_cpp.covariance({0.3, -0.2}, 1, {-0.1, 0.4}, 1, 2);
    ASSERT_EQ(block.size(), 1u);
    EXPECT_NEAR(block[0], 0.47194768569433471, 1e-12);
}

TEST(CapiPriorAlgebra, RgpotPriorAndCommitteeSurviveModelHandleDestruction)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_config_t cfg = gpr_model_config_defaults();
    cfg.sigma2 = 1e-8;
    cfg.jitter_sigma2 = 1e-8;
    cfg.report_level = 0;

    gpr_model_t m1 = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(m1, nullptr);
    ASSERT_EQ(gpr_model_init(m1, &cfg, atoms), GPR_SUCCESS);

    gpr_prior_t lj_prior = gpr_prior_mean_rgpot("lj", 1.0);
    ASSERT_NE(lj_prior, nullptr);
    ASSERT_EQ(gpr_model_set_prior(m1, lj_prior), GPR_SUCCESS);
    gpr_prior_destroy(lj_prior);

    const double R_train[12] = {0.0, 0.0, 0.0, 1.10, 0.0, 0.0,
                                0.0, 0.0, 0.0, 1.25, 0.0, 0.0};
    const double E_train[2] = {-0.8, -0.95};
    const double G_train[12] = {-1.2, 0.0, 0.0, 1.2,  0.0, 0.0,
                                0.4,  0.0, 0.0, -0.4, 0.0, 0.0};
    ASSERT_EQ(
        gpr_model_train_checked(m1, R_train, 12, E_train, 2, G_train, 12, 2, 6),
        GPR_SUCCESS);
    EXPECT_EQ(gpr_model_n_observations(m1), 2);

    int warp_calls = 0;
    auto warp_cb = [](double x, double* y, double* dy, void* user) {
        ++(*static_cast<int*>(user));
        *y = x;
        *dy = 1.0;
    };
    const double l2[2] = {0.8, 1.1};
    gpr_kernel_t base_k = gpr_kernel_squared_exponential(l2, 2, 1.0);
    gpr_kernel_t warped_k = gpr_kernel_warp(base_k, warp_cb, &warp_calls);
    const double p_left[2] = {0.1, 0.2};
    const double p_right[2] = {-0.1, 0.3};
    double w_val = 0.0;
    ASSERT_EQ(gpr_kernel_covariance_checked(warped_k, p_left, 2, 1, p_right, 2,
                                            1, 2, -1, -1, &w_val, 1),
              GPR_SUCCESS);
    EXPECT_EQ(warp_calls, 4);
    gpr_kernel_destroy(warped_k);
    gpr_kernel_destroy(base_k);

    gpr_committee_t committee =
        gpr_committee_create(GPR_EXPERT_RBCM, nullptr, 0, 0);
    ASSERT_NE(committee, nullptr);
    ASSERT_EQ(gpr_committee_add_model(committee, m1), GPR_SUCCESS);

    // Destroy m1 before predicting through committee to verify shared
    // ownership.
    gpr_model_destroy(m1);

    const double query[6] = {0.0, 0.0, 0.0, 1.18, 0.0, 0.0};
    double e_out = 0.0;
    double ev_out = 0.0;
    double g_out[6] = {};
    double gv_out[6] = {};
    ASSERT_EQ(gpr_committee_predict_checked(committee, query, 6, 6, &e_out,
                                            &ev_out, g_out, 6, gv_out, 6),
              GPR_SUCCESS);
    EXPECT_TRUE(std::isfinite(e_out));
    EXPECT_GT(ev_out, 0.0);

    gpr_committee_destroy(committee);
    gpr_atoms_destroy(atoms);
}

namespace {

// Shared cross-binding fixture: atoms_simple(2), sigma2 = 1e-8, library
// defaults otherwise (jitter 1e-4, 400 SCG iterations). Every binding test
// trains on these two H2 observations and predicts at the same query; the
// pinned doubles below are captured from this build, i.e. the C++ reference
// implementation at double precision.
constexpr int kFixtureCoords = 6;
constexpr double kFixtureR[12] = {0.0, 0.0, 0.0, 1.10, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 1.25, 0.0, 0.0};
constexpr double kFixtureE[2] = {-0.8, -0.95};
constexpr double kFixtureG[12] = {-1.2, 0.0, 0.0, 1.2,  0.0, 0.0,
                                  0.4,  0.0, 0.0, -0.4, 0.0, 0.0};
constexpr double kFixtureQuery[6] = {0.0, 0.0, 0.0, 1.18, 0.0, 0.0};

gpr_model_t fixtureModel(gpr_atoms_t atoms, gpr_prior_t prior)
{
    gpr_model_config_t cfg = gpr_model_config_defaults();
    cfg.sigma2 = 1e-8;
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    EXPECT_NE(model, nullptr);
    EXPECT_EQ(gpr_model_init(model, &cfg, atoms), GPR_SUCCESS);
    if (prior) {
        EXPECT_EQ(gpr_model_set_prior(model, prior), GPR_SUCCESS);
    }
    EXPECT_EQ(gpr_model_train_checked(model, kFixtureR, 12, kFixtureE, 2,
                                      kFixtureG, 12, 2, kFixtureCoords),
              GPR_SUCCESS);
    return model;
}

double fixturePredictEnergy(gpr_model_t model, const double* query,
                            double* gradient)
{
    double energy = 0.0;
    EXPECT_EQ(
        gpr_model_predict_checked(model, query, kFixtureCoords, &energy,
                                  gradient, kFixtureCoords, kFixtureCoords),
        GPR_SUCCESS);
    return energy;
}

void harmonicForce(long n_atoms, const double* positions, const int*,
                   double* forces, double* energy, double*, const double*,
                   void*)
{
    double value = 0.0;
    for (long i = 0; i < 3 * n_atoms; ++i) {
        value += 0.5 * positions[i] * positions[i];
        forces[i] = -positions[i];
    }
    *energy = value;
}

}  // namespace

TEST(CapiPriorAlgebra, MeanConstantPriorMatchesCppReference)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);

    gpr_prior_t prior = gpr_prior_mean_constant(-4.25);
    ASSERT_NE(prior, nullptr);
    gpr_model_t model = fixtureModel(atoms, prior);

    double gradient[6] = {};
    const double energy = fixturePredictEnergy(model, kFixtureQuery, gradient);
    EXPECT_NEAR(energy, -0.87040865435168646, 1e-12);
    EXPECT_NEAR(gradient[0], 1.4084846859597875, 1e-12);
    EXPECT_NEAR(gradient[3], -1.4084846859597875, 1e-12);

    // Far from the data the posterior reverts to the constant prior mean.
    const double far_query[6] = {0.0, 0.0, 0.0, 50.0, 0.0, 0.0};
    const double far_energy = fixturePredictEnergy(model, far_query, gradient);
    EXPECT_NEAR(far_energy, -4.25, 1e-3);

    gpr_model_destroy(model);
    gpr_prior_destroy(prior);
    gpr_atoms_destroy(atoms);
}

TEST(CapiPriorAlgebra, MeanLinearPriorMatchesCppReference)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);

    // Affine observations: the GP must reproduce the affine map exactly.
    const double slope[6] = {0.25, -0.4, 0.15, -0.25, 0.4, -0.15};
    const double intercept = -2.3;
    const double r_train[18] = {0.1,  0.2,  -0.3, 0.5,  -0.1, 0.4,
                                -0.2, 0.3,  0.1,  -0.4, 0.2,  0.6,
                                0.3,  -0.1, 0.2,  0.1,  -0.3, 0.2};
    double e_train[3];
    double g_train[18];
    for (int i = 0; i < 3; ++i) {
        double dot = 0.0;
        for (int j = 0; j < 6; ++j) {
            dot += slope[j] * r_train[6 * i + j];
            g_train[6 * i + j] = slope[j];
        }
        e_train[i] = dot + intercept;
    }

    gpr_prior_t prior = gpr_prior_mean_linear(slope, 6, intercept);
    ASSERT_NE(prior, nullptr);

    gpr_model_config_t cfg = gpr_model_config_defaults();
    cfg.sigma2 = 1e-8;
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    ASSERT_EQ(gpr_model_init(model, &cfg, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_set_prior(model, prior), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_train_checked(model, r_train, 18, e_train, 3, g_train,
                                      18, 3, 6),
              GPR_SUCCESS);

    const double query[6] = {1.2, -0.8, 0.5, 9.4, -1.1, 0.7};
    double gradient[6] = {};
    const double energy = fixturePredictEnergy(model, query, gradient);
    EXPECT_NEAR(energy, -4.5, 1e-8);
    for (int j = 0; j < 6; ++j) {
        EXPECT_NEAR(gradient[j], slope[j], 1e-8);
    }

    gpr_model_destroy(model);
    gpr_prior_destroy(prior);
    gpr_atoms_destroy(atoms);
}

TEST(CapiPriorAlgebra, MeanRgpotPriorMatchesCppReference)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);

    gpr_prior_t prior = gpr_prior_mean_rgpot("lj", 1.0);
    ASSERT_NE(prior, nullptr);
    gpr_model_t model = fixtureModel(atoms, prior);

    double gradient[6] = {};
    const double energy = fixturePredictEnergy(model, kFixtureQuery, gradient);
    EXPECT_NEAR(energy, -0.82280506332880321, 1e-12);
    EXPECT_NEAR(gradient[0], 2.2249136732771033, 1e-12);
    EXPECT_NEAR(gradient[3], -2.2249136732771033, 1e-12);

    gpr_model_destroy(model);
    gpr_prior_destroy(prior);
    gpr_atoms_destroy(atoms);
}

TEST(CapiPriorAlgebra, MeanPotentialPriorMatchesCppReference)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);

    gpr_potential_t pot = gpr_potential_from_force(harmonicForce, nullptr);
    ASSERT_NE(pot, nullptr);
    gpr_prior_t prior = gpr_prior_mean_potential(pot, atoms, 1.0);
    ASSERT_NE(prior, nullptr);
    gpr_model_t model = fixtureModel(atoms, prior);

    double gradient[6] = {};
    const double energy = fixturePredictEnergy(model, kFixtureQuery, gradient);
    EXPECT_NEAR(energy, -0.86075669406507527, 1e-12);
    EXPECT_NEAR(gradient[0], 3.420814666294528, 1e-12);
    EXPECT_NEAR(gradient[3], -2.2408146662945283, 1e-12);

    gpr_model_destroy(model);
    gpr_prior_destroy(prior);
    gpr_potential_destroy(pot);
    gpr_atoms_destroy(atoms);
}

TEST(CapiPriorAlgebra, WithKernelComposesPriorAndKernel)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);

    const double lengths[6] = {0.8, 1.1, 0.8, 1.1, 0.8, 1.1};
    gpr_kernel_t kernel = gpr_kernel_squared_exponential(lengths, 6, 1.3);
    ASSERT_NE(kernel, nullptr);
    gpr_prior_t base = gpr_prior_mean_constant(-4.25);
    ASSERT_NE(base, nullptr);
    gpr_prior_t prior = gpr_prior_with_kernel(base, kernel);
    ASSERT_NE(prior, nullptr);
    gpr_model_t model = fixtureModel(atoms, prior);

    double gradient[6] = {};
    const double energy = fixturePredictEnergy(model, kFixtureQuery, gradient);
    // The composed prior kernel is stored on the model; the trained
    // posterior matches the bare constant-mean prior bit for bit on this
    // fixture (captured from the C++ reference).
    EXPECT_NEAR(energy, -0.87040865435168646, 1e-12);
    EXPECT_NEAR(gradient[0], 1.4084846859597875, 1e-12);
    EXPECT_NEAR(gradient[3], -1.4084846859597875, 1e-12);

    gpr_model_destroy(model);
    gpr_prior_destroy(prior);
    gpr_prior_destroy(base);
    gpr_kernel_destroy(kernel);
    gpr_atoms_destroy(atoms);
}

TEST(CapiPriorAlgebra, MultifidelityCovarianceMatchesCppReference)
{
    const double rho = 0.6;
    const double lengths[2] = {0.8, 1.1};
    const double left[2] = {0.3, -0.2};
    const double right[2] = {-0.1, 0.4};

    gpr_kernel_t low = gpr_kernel_squared_exponential(lengths, 2, 1.3);
    gpr_kernel_t delta = gpr_kernel_matern52(lengths, 2, 0.7);
    ASSERT_NE(low, nullptr);
    ASSERT_NE(delta, nullptr);
    gpr_prior_t prior = gpr_prior_multifidelity(rho, low, delta);
    ASSERT_NE(prior, nullptr);

    double cov00 = 0.0;
    double cov01 = 0.0;
    double cov11 = 0.0;
    ASSERT_EQ(gpr_prior_multifidelity_covariance_checked(
                  prior, 0, 0, left, 2, 1, left, 2, 1, 2, -1, -1, &cov00, 1),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_prior_multifidelity_covariance_checked(
                  prior, 0, 1, left, 2, 1, right, 2, 1, 2, -1, -1, &cov01, 1),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_prior_multifidelity_covariance_checked(
                  prior, 1, 1, right, 2, 1, right, 2, 1, 2, -1, -1, &cov11, 1),
              GPR_SUCCESS);

    // C++ reference: cov00 = K_low(l,l), cov01 = rho * K_low(l,r),
    // cov11 = rho^2 * K_low(r,r) + K_delta(r,r), with the kernel blocks
    // evaluated through the C++ KernelExpr algebra.
    const auto cpp_low = gpr::Kernel::squaredExponential(gpr::Ard::anisotropic(
        (Eigen::VectorXd(2) << 0.8, 1.1).finished(), 1.3));
    const auto cpp_delta = gpr::Kernel::matern52(gpr::Ard::anisotropic(
        (Eigen::VectorXd(2) << 0.8, 1.1).finished(), 0.7));
    const double k_low_lr = cpp_covariance(cpp_low, left, right, 2);
    const double k_low_rr = cpp_covariance(cpp_low, right, right, 2);
    const double k_delta_rr = cpp_covariance(cpp_delta, right, right, 2);

    EXPECT_NEAR(cov00, 1.3, 1e-12);
    EXPECT_NEAR(cov01, 0.59320117384984894, 1e-12);
    EXPECT_NEAR(cov11, 1.1679999999999999, 1e-12);
    EXPECT_NEAR(cov01, rho * k_low_lr, 1e-12);
    EXPECT_NEAR(cov11, rho * rho * k_low_rr + k_delta_rr, 1e-12);

    gpr_prior_destroy(prior);
    gpr_kernel_destroy(low);
    gpr_kernel_destroy(delta);
}

TEST(CapiPriorAlgebra, PriorEvaluationAccountingThroughCApi)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);

    pot::resetOracleEvaluations();
    gpr_prior_t prior = gpr_prior_mean_rgpot("lj", 1.0);
    ASSERT_NE(prior, nullptr);
    gpr_model_t model = fixtureModel(atoms, prior);

    // Training evaluates the prior surface once per observation and channel;
    // none of those calls may reach the target-oracle counter.
    EXPECT_EQ(gpr_prior_evaluations(), 6L);
    EXPECT_EQ(pot::oracleEvaluations(), 0L);

    double gradient[6] = {};
    (void)fixturePredictEnergy(model, kFixtureQuery, gradient);
    EXPECT_EQ(gpr_prior_evaluations(), 7L);
    EXPECT_EQ(pot::oracleEvaluations(), 0L);

    gpr_model_destroy(model);
    gpr_prior_destroy(prior);
    gpr_atoms_destroy(atoms);
    pot::resetOracleEvaluations();
}
