// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "gpridge/CapiWrapper.h"

namespace capi = gpr::capi;

static_assert(sizeof(gpr_model_config_t) == 120,
              "gpr_model_config_t must remain 120 bytes since ABI 1.19");
static_assert(offsetof(gpr_model_config_t, use_hssvd_backend) == 112,
              "use_hssvd_backend must stay at offset 112");

namespace {

void lj_oracle(int n_coords, const double* positions, double* energy,
               double* gradient, void* user_data)
{
    capi::oracle_lj(n_coords, positions, energy, gradient, user_data);
}

// Pairwise Morse dimer potential with separate uncertainty channels
// (rgpot force-with-uncertainty contract).
void morse_force_with_uncertainty(long n_atoms, const double* R,
                                  const int* /*atomic_nrs*/, double* F,
                                  double* energy, double* energy_noise_rms,
                                  double* force_noise_rms,
                                  const double* /*box*/, void* user_data)
{
    if (user_data) ++(*static_cast<int*>(user_data));
    if (n_atoms < 2) {
        *energy = 0.0;
        return;
    }
    const double D = 0.5;
    const double a = 1.5;
    const double r0 = 2.5;
    const double dx = R[3] - R[0];
    const double dy = R[4] - R[1];
    const double dz = R[5] - R[2];
    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
    const double ex = std::exp(-a * (r - r0));
    const double one_minus = 1.0 - ex;
    *energy = D * one_minus * one_minus - D;
    const double dE_dr = 2.0 * D * a * one_minus * ex;
    const double inv_r = r > 0.0 ? 1.0 / r : 0.0;
    const double fx = dE_dr * dx * inv_r;
    const double fy = dE_dr * dy * inv_r;
    const double fz = dE_dr * dz * inv_r;
    F[0] = fx;
    F[1] = fy;
    F[2] = fz;
    F[3] = -fx;
    F[4] = -fy;
    F[5] = -fz;
    if (energy_noise_rms) *energy_noise_rms = 1e-4;
    if (force_noise_rms) *force_noise_rms = 2e-4;
}

// Flat-plateau Morse force callback beyond cutoff to exercise
// GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP when the force is zero without a
// saddle.
void flat_morse_plateau_force(long n_atoms, const double* /*R*/,
                              const int* /*atomic_nrs*/, double* F,
                              double* energy, double* energy_noise_rms,
                              const double* /*box*/, void* /*user_data*/)
{
    *energy = 0.0;
    for (long i = 0; i < 3 * n_atoms; ++i)
        F[i] = 0.0;
    if (energy_noise_rms) *energy_noise_rms = 0.0;
}

}  // namespace

TEST(CapiCppWrapper, AbiAndIntrospection)
{
    capi::check_abi();
    EXPECT_FALSE(capi::version().empty());
    const auto [maj, min, pat] = capi::version_components();
    EXPECT_TRUE(maj > 0 || (maj == 0 && min >= 7)) << maj << "." << min;
    EXPECT_GE(min, 0);
    EXPECT_GE(pat, 0);
    const auto [abi_maj, abi_min] = capi::abi_version();
    EXPECT_EQ(abi_maj, capi::kAbiMajor);
    EXPECT_GE(abi_min, capi::kAbiMinor);
    EXPECT_FALSE(capi::backend_name().empty());
    EXPECT_GE(capi::omp_max_threads(), 1);
    EXPECT_THROW(capi::check_abi(1, 29), capi::Error);
    EXPECT_THROW(capi::set_linalg_threads(0), capi::Error);
}

TEST(CapiCppWrapper, ModelHvpSupportRffAndConditioning)
{
    auto atoms = capi::Atoms::simple(2);
    EXPECT_EQ(atoms.n_moving(), 2);
    EXPECT_EQ(atoms.n_pairtypes(), 1);

    auto model = capi::Model::create(capi::ModelType::Gp);
    EXPECT_EQ(model.type(), capi::ModelType::Gp);
    auto cfg = capi::model_config_defaults();
    cfg.max_iter = 25;
    cfg.report_level = 0;
    model.init(cfg, atoms);
    EXPECT_TRUE(model.hssvd_backend());
    model.set_hssvd_backend(false);
    EXPECT_FALSE(model.hssvd_backend());
    model.set_hssvd_backend(true);

    // Before training: prediction_supported must report false.
    const std::vector<double> q0 = {0.0, 0.0, 0.0, 1.2, 0.0, 0.0};
    EXPECT_FALSE(model.prediction_supported(q0));

    // LJ observations along the dimer bond.
    constexpr int n_obs = 5;
    constexpr int n_coords = 6;
    std::vector<double> R(n_obs * n_coords, 0.0);
    std::vector<double> E(n_obs, 0.0);
    std::vector<double> G(n_obs * n_coords, 0.0);
    for (int i = 0; i < n_obs; ++i) {
        std::vector<double> x = {0.0, 0.0, 0.0, 1.0 + 0.12 * i, 0.04 * i, 0.0};
        auto [e, g] = capi::potential_lj(x, 2);
        std::copy(x.begin(), x.end(), R.begin() + i * n_coords);
        E[i] = e;
        std::copy(g.begin(), g.end(), G.begin() + i * n_coords);
    }

    capi::train_phase_reset();
    model.train(R, E, G, n_obs, n_coords);
    EXPECT_EQ(model.n_observations(), n_obs);
    // rgmin: 18 SCG plus L-BFGS fallback steps, ended by the library.
    EXPECT_EQ(model.fit_iterations(), 18);
    EXPECT_EQ(model.fit_stop_reason(), "library");
    EXPECT_EQ(model.fit_restarts(), 0);

    double f_s = 0, s_s = 0, e_s = 0, k_s = 0, h_s = 0;
    capi::train_phase_read(&f_s, &s_s, &e_s, &k_s, &h_s);
    double setup_s = 0, desc_s = 0, post_s = 0, sub_s = 0, obj_s = 0;
    double cond_s = 0, cache_s = 0, curv_s = 0, en_s = 0, sched_s = 0;
    capi::train_phase_read_leaves(&setup_s, &desc_s, &post_s, &sub_s, &obj_s,
                                  &cond_s, &cache_s, &curv_s, &en_s, &sched_s);
    EXPECT_GE(cond_s, 0.0);

    // Query support inside vs far outside training support.
    EXPECT_TRUE(model.prediction_supported(q0));
    const std::vector<double> q_far = {0.0, 0.0, 0.0, 20.0, 0.0, 0.0};
    EXPECT_FALSE(model.prediction_supported(q_far));

    // Mean Hessian and HVP agreement.
    const std::vector<double> H = model.predict_hessian(q0);
    const std::vector<double> v = {0.1, -0.2, 0.3, 0.7, -0.4, 0.2};
    const std::vector<double> Hv = model.predict_hessian_action(q0, v);
    for (int i = 0; i < n_coords; ++i) {
        double dot = 0.0;
        for (int j = 0; j < n_coords; ++j) {
            dot += H[static_cast<std::size_t>(i) * n_coords + j] * v[j];
        }
        EXPECT_NEAR(dot, Hv[i], 1e-8);
    }
    std::vector<double> v_long = v;
    v_long.push_back(1.0e6);
    EXPECT_THROW(model.predict_hessian_action(q0, v_long), capi::Error);
    const std::vector<double> v_short = {0.1, -0.2, 0.3};
    EXPECT_THROW(model.predict_hessian_action(q0, v_short), capi::Error);

    // Prediction factors.
    double pf_e = 0.0, pf_scale = 0.0, pf_mean = 0.0;
    const int cap = n_obs * (1 + n_coords);
    std::vector<double> kstar(cap, 0.0), weights(cap, 0.0);
    const int order =
        model.prediction_factors(q0.data(), n_coords, &pf_e, &pf_scale,
                                 &pf_mean, kstar.data(), weights.data(), cap);
    EXPECT_GT(order, 0);
    EXPECT_TRUE(std::isfinite(pf_e));

    // Certified variance interval and the noise it certifies.
    const auto [interval_lo, interval_hi] =
        model.predict_energy_variance_interval(q0, n_coords);
    ASSERT_EQ(interval_lo.size(), 1u);
    ASSERT_EQ(interval_hi.size(), 1u);
    EXPECT_LE(interval_lo[0], interval_hi[0]);
    double short_lo[1] = {0.0};
    double short_hi[1] = {0.0};
    EXPECT_THROW(
        model.predict_energy_variance_interval(
            q0.data(), q0.size() - 1, short_lo, 1, short_hi, 1, 1, n_coords),
        capi::Error);
    const capi::NoiseFloorReport noise = model.noise_floor_report();
    EXPECT_GE(noise.sigma2_floored, noise.sigma2_requested);
    EXPECT_GE(noise.sigma2_interval, noise.sigma2_floored);

    // RFF feature selection report.
    model.set_rff_features(0, 0.0);
    const auto rff = model.rff_selection();
    EXPECT_EQ(rff.automatic, 0);

    // Sigma2 and lengthscale accessors.
    model.set_sigma2(1e-4);
    EXPECT_DOUBLE_EQ(model.sigma2(), 1e-4);
    EXPECT_GT(model.jitter(), 0.0);
    EXPECT_EQ(static_cast<int>(model.alpha(cap).size()), cap);

    // Rigid-null deflation getter/setter (ABI 1.22).
    EXPECT_FALSE(model.rigid_null_deflation());
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_THROW(model.set_rigid_null_deflation(true), capi::Error);
    EXPECT_FALSE(model.rigid_null_deflation());
#else
    model.set_rigid_null_deflation(true);
    EXPECT_TRUE(model.rigid_null_deflation());
    model.set_rigid_null_deflation(false);
    EXPECT_FALSE(model.rigid_null_deflation());
#endif

    // Observations of the hyperparameter fit (ABI 1.29).
    EXPECT_EQ(model.fit_rows(), 5);
    model.set_fit_rows(0);
    EXPECT_THROW(model.set_fit_rows(-1), capi::Error);
    EXPECT_EQ(model.fit_rows(), 0);
    model.set_fit_rows(5);
    EXPECT_EQ(model.fit_rows(), 5);
}

TEST(CapiCppWrapper, PotentialWithUncertaintyAndUncertifiedDimerStop)
{
    int calls = 0;
    auto pot = capi::Potential::from_force_with_uncertainty(
        morse_force_with_uncertainty, &calls);
    const std::vector<double> R = {0.0, 0.0, 0.0, 2.7, 0.0, 0.0};
    const int z[2] = {29, 29};
    double F[6] = {};
    double energy = 0.0, e_rms = 0.0, f_rms = 0.0;
    pot.force_with_uncertainty(2, R.data(), z, F, &energy, &e_rms, &f_rms);
    EXPECT_EQ(calls, 1);
    EXPECT_NEAR(e_rms, 1e-4, 1e-12);
    EXPECT_NEAR(f_rms, 2e-4, 1e-12);

    // Uncertified force stop on flat Morse plateau.
    auto plateau =
        capi::Potential::from_force(flat_morse_plateau_force, nullptr);
    auto atoms = capi::Atoms::simple(2);
    auto dcfg = capi::dimer_config_defaults();
    dcfg.report_level = 0;
    dcfg.T_dimer = 0.1;
    std::vector<double> saddle(6, 0.0), orient_out(6, 0.0);
    const double orient[6] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    double e_sad = 0.0;
    auto report = capi::make_dimer_report(50, 0.0);
    capi::dimer_search_report(plateau, atoms, R.data(), orient, dcfg, nullptr,
                              nullptr, nullptr, 0, saddle.data(), &e_sad,
                              orient_out.data(), report);
    EXPECT_EQ(report.converged, 0);
    EXPECT_EQ(report.stop, GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP);
    EXPECT_EQ(report.certified, 0);
    EXPECT_GT(report.n_certificate_calls, 0);
}

TEST(CapiCppWrapper, MinimizeAndNebOnLj)
{
    auto atoms = capi::Atoms::simple(2);
    capi::LjParams lj{2, 1.0, 1.0};
    auto mcfg = capi::minimize_config_defaults();
    mcfg.verbose = 0;
    mcfg.conv_tol = 1e-2;
    mcfg.max_oracle_calls = 30;
    const std::vector<double> r0 = {0.0, 0.0, 0.0, 1.35, 0.0, 0.0};
    std::vector<double> r_final(6, 0.0), g_final(6, 0.0);
    double e_final = 0.0;
    int converged = 0, n_calls = 0;
    capi::minimize(lj_oracle, &lj, r0.data(), 6, atoms, mcfg, r_final.data(),
                   &e_final, g_final.data(), &converged, &n_calls);
    EXPECT_GT(n_calls, 0);
    EXPECT_LE(n_calls, 30);

    // Local band with index certificate requested.
    capi::neb_request_index_certificate(true, 0.0);
    const std::vector<double> r1 = {0.0, 0.0, 0.0, 1.05, 0.0, 0.0};
    auto ncfg = capi::neb_config_defaults();
    ncfg.verbose = 0;
    ncfg.max_outer_iter = 2;
    ncfg.conv_tol = 2.0;
    auto lcfg = capi::local_band_config_defaults();
    lcfg.initial_sweep = 0;
    lcfg.inner_max = 1;
    lcfg.window = 4;
    auto res = capi::neb_search_local(lj_oracle, &lj, nullptr, nullptr,
                                      r0.data(), r1.data(), 6, 1, &ncfg, &lcfg);
    const auto rep = res.report();
    EXPECT_GE(rep.oracle_calls,
              rep.oracle_calls_to_convergence + rep.n_certificate_calls);
}

TEST(CapiCppWrapper, OwnershipBorrowAdoptAndRelease)
{
    static_assert(!std::is_constructible_v<capi::Atoms, gpr_atoms_t>,
                  "raw gpr_atoms_t must not silently adopt ownership");
    static_assert(!std::is_constructible_v<capi::Potential, gpr_potential_t>,
                  "raw gpr_potential_t must not silently adopt ownership");
    static_assert(!std::is_constructible_v<capi::Model, gpr_model_t>,
                  "raw gpr_model_t must not silently adopt ownership");
    static_assert(!std::is_constructible_v<capi::NebResult, gpr_neb_t>,
                  "raw gpr_neb_t must not silently adopt ownership");

    // Borrow does not destroy the underlying handle when the borrower exits.
    auto owner = capi::Atoms::simple(2);
    EXPECT_TRUE(owner.owns());
    {
        capi::Atoms borrowed(owner.handle(), capi::borrow);
        EXPECT_FALSE(borrowed.owns());
        EXPECT_EQ(borrowed.handle(), owner.handle());
        EXPECT_EQ(borrowed.n_moving(), 2);
    }
    EXPECT_TRUE(static_cast<bool>(owner));
    EXPECT_EQ(owner.n_moving(), 2);

    // Release transfers ownership out cleanly for adopt.
    gpr_atoms_t raw = owner.release();
    EXPECT_FALSE(static_cast<bool>(owner));
    EXPECT_FALSE(owner.owns());
    EXPECT_EQ(owner.handle(), nullptr);
    capi::Atoms adopted(raw, capi::adopt);
    EXPECT_TRUE(adopted.owns());
    EXPECT_EQ(adopted.n_moving(), 2);

    // Borrow + release + adopt on Model, Potential, NebResult.
    auto model = capi::Model::create(capi::ModelType::Gp);
    {
        capi::Model mb(model.handle(), capi::borrow);
        EXPECT_FALSE(mb.owns());
        EXPECT_EQ(mb.type(), capi::ModelType::Gp);
    }
    capi::Model ma(model.release(), capi::adopt);
    EXPECT_FALSE(static_cast<bool>(model));
    EXPECT_TRUE(ma.owns());

    auto pot = capi::Potential::from_force(flat_morse_plateau_force, nullptr);
    {
        capi::Potential pb(pot.handle(), capi::borrow);
        EXPECT_FALSE(pb.owns());
    }
    capi::Potential pa(pot.release(), capi::adopt);
    EXPECT_FALSE(static_cast<bool>(pot));
    EXPECT_TRUE(pa.owns());

    capi::LjParams lj{2, 1.0, 1.0};
    const std::vector<double> r0 = {0.0, 0.0, 0.0, 1.35, 0.0, 0.0};
    const std::vector<double> r1 = {0.0, 0.0, 0.0, 1.05, 0.0, 0.0};
    auto ncfg = capi::neb_config_defaults();
    ncfg.verbose = 0;
    ncfg.max_outer_iter = 1;
    ncfg.conv_tol = 2.0;
    auto lcfg = capi::local_band_config_defaults();
    lcfg.initial_sweep = 0;
    lcfg.inner_max = 1;
    auto neb = capi::neb_search_local(lj_oracle, &lj, nullptr, nullptr,
                                      r0.data(), r1.data(), 6, 1, &ncfg, &lcfg);
    {
        capi::NebResult nb(neb.handle(), capi::borrow);
        EXPECT_FALSE(nb.owns());
        EXPECT_EQ(nb.n_images(), 3);
    }
    capi::NebResult na(neb.release(), capi::adopt);
    EXPECT_FALSE(static_cast<bool>(neb));
    EXPECT_TRUE(na.owns());
    EXPECT_EQ(na.n_images(), 3);
}

TEST(CapiCppWrapper, TpReinitPreservesSubtypeAndHyperpriors)
{
    auto atoms = capi::Atoms::simple(2);
    constexpr int n_obs = 5;
    constexpr int n_coords = 6;
    std::vector<double> R(n_obs * n_coords, 0.0);
    std::vector<double> E(n_obs, 0.0);
    std::vector<double> G(n_obs * n_coords, 0.0);
    for (int i = 0; i < n_obs; ++i) {
        std::vector<double> x = {0.0, 0.0, 0.0, 1.0 + 0.12 * i, 0.04 * i, 0.0};
        auto [e, g] = capi::potential_lj(x, 2);
        std::copy(x.begin(), x.end(), R.begin() + i * n_coords);
        E[i] = e;
        std::copy(g.begin(), g.end(), G.begin() + i * n_coords);
    }
    const std::vector<double> query = {0.0, 0.0, 0.0, 1.07, 0.03, 0.0};

    auto cfg = capi::model_config_defaults();
    cfg.max_iter = 25;
    cfg.report_level = 0;
    cfg.tp_hyperprior_a = 3.5;
    cfg.tp_hyperprior_b = 2.5;

    auto flat_cfg = cfg;
    flat_cfg.tp_hyperprior_a = 1e-20;
    flat_cfg.tp_hyperprior_b = 1e-20;

    auto fresh = capi::Model::create(capi::ModelType::Tp);
    fresh.init(cfg, atoms);
    fresh.train(R, E, G, n_obs, n_coords);

    auto flat = capi::Model::create(capi::ModelType::Tp);
    flat.init(flat_cfg, atoms);
    flat.train(R, E, G, n_obs, n_coords);
    EXPECT_NE(fresh.tp_prefactor(), flat.tp_prefactor());

    auto reused = capi::Model::create(capi::ModelType::Tp);
    reused.init(flat_cfg, atoms);
    reused.train(R, E, G, n_obs, n_coords);
    reused.set_sigma2(3.0e-3);
    reused.init(cfg, atoms);

    EXPECT_EQ(reused.type(), capi::ModelType::Tp);
    EXPECT_EQ(reused.n_observations(), 0);
    EXPECT_THROW((void)reused.tp_prefactor(), capi::Error);

    reused.train(R, E, G, n_obs, n_coords);
    EXPECT_EQ(reused.type(), capi::ModelType::Tp);
    EXPECT_EQ(reused.tp_prefactor(), fresh.tp_prefactor());
    EXPECT_EQ(reused.lengthscales(), fresh.lengthscales());
    EXPECT_EQ(reused.magn_sigma2(), fresh.magn_sigma2());
    const int cap = n_obs * (1 + n_coords);
    EXPECT_EQ(reused.alpha(cap), fresh.alpha(cap));

    double e_reused = 0.0, ve_reused = 0.0;
    double e_fresh = 0.0, ve_fresh = 0.0;
    double e_flat = 0.0, ve_flat = 0.0;
    std::vector<double> g_reused(n_coords, 0.0), vg_reused(n_coords, 0.0);
    std::vector<double> g_fresh(n_coords, 0.0), vg_fresh(n_coords, 0.0);
    std::vector<double> g_flat(n_coords, 0.0), vg_flat(n_coords, 0.0);
    reused.predict_full(query.data(), query.size(), &e_reused, g_reused.data(),
                        g_reused.size(), &ve_reused, vg_reused.data(),
                        vg_reused.size(), n_coords);
    fresh.predict_full(query.data(), query.size(), &e_fresh, g_fresh.data(),
                       g_fresh.size(), &ve_fresh, vg_fresh.data(),
                       vg_fresh.size(), n_coords);
    flat.predict_full(query.data(), query.size(), &e_flat, g_flat.data(),
                      g_flat.size(), &ve_flat, vg_flat.data(), vg_flat.size(),
                      n_coords);
    EXPECT_EQ(e_reused, e_fresh);
    EXPECT_EQ(ve_reused, ve_fresh);
    EXPECT_EQ(g_reused, g_fresh);
    EXPECT_EQ(vg_reused, vg_fresh);
    EXPECT_NE(ve_reused, ve_flat);
}

TEST(CapiCppWrapper, DerivativesAndPrefactorsOnLjDimer)
{
    auto atoms = capi::Atoms::simple(2);
    auto model = capi::Model::create(capi::ModelType::Gp);
    auto cfg = capi::model_config_defaults();
    cfg.max_iter = 25;
    model.init(cfg, atoms);
    constexpr int n_obs = 7;
    constexpr int n_coords = 6;
    const double r_min = std::pow(2.0, 1.0 / 6.0);
    std::vector<double> R, E, G;
    for (int i = 0; i < n_obs; ++i) {
        const std::vector<double> x = {
            0.0, 0.0, 0.0, r_min + 0.03 * (i - 3), 0.01 * i, 0.0};
        auto [e, g] = capi::potential_lj(x, 2);
        R.insert(R.end(), x.begin(), x.end());
        E.push_back(e);
        G.insert(G.end(), g.begin(), g.end());
    }
    model.train(R, E, G, n_obs, n_coords);

    const std::vector<double> x0 = {0.0, 0.0, 0.0, r_min, 0.0, 0.0};
    auto report = capi::make_derivative_report();
    std::vector<double> residuals;
    const std::vector<double> H =
        model.mean_hessian_batch(x0, n_coords, nullptr, &residuals, &report);
    ASSERT_EQ(H.size(), 36u);
    ASSERT_EQ(residuals.size(), 6u);
    EXPECT_EQ(report.n_points, 1);
    EXPECT_EQ(report.energy_unit, GPR_ENERGY_UNIT_NATIVE);
    const std::vector<double> v = {0.1, -0.2, 0.3, 0.7, -0.4, 0.2};
    const std::vector<double> Hv =
        model.mean_hessian_action_batch(x0, n_coords, v, 1);
    for (int i = 0; i < n_coords; ++i) {
        double dot = 0.0;
        for (int j = 0; j < n_coords; ++j)
            dot += H[static_cast<std::size_t>(i * n_coords + j)] * v[j];
        EXPECT_NEAR(Hv[i], dot, 1e-12 * std::abs(dot) + 1e-12);
    }
    const auto [var_E, var_G] = model.posterior_variance_batch(x0, n_coords);
    ASSERT_EQ(var_E.size(), 1u);
    ASSERT_EQ(var_G.size(), 6u);
    const std::vector<double> joint =
        model.posterior_covariance_batch(x0, n_coords);
    ASSERT_EQ(joint.size(), 49u);
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < i; ++j)
            EXPECT_EQ(joint[static_cast<std::size_t>(7 * i + j)],
                      joint[static_cast<std::size_t>(7 * j + i)]);
    std::vector<double> A(36, 0.0);
    A[21] = 1.0;
    const std::vector<double> e3 = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    const auto trace = model.hessian_trace_variance(x0, n_coords, A);
    const auto cov =
        model.hessian_bilinear_covariance(x0, n_coords, e3, 1, e3, 1);
    ASSERT_EQ(cov.size(), 1u);
    EXPECT_NEAR(cov[0], trace[0], 1e-10 * cov[0]);

    auto strict = capi::derivative_options_defaults();
    strict.max_energy_std = 1e-12;
    auto refused = capi::make_derivative_report();
    const std::vector<double> far = {0.0, 0.0, 0.0, 3.0, 0.0, 0.0};
    try {
        (void)model.mean_hessian_batch(far, n_coords, &strict, nullptr,
                                       &refused);
        ADD_FAILURE() << "expected GPR_ERR_OUT_OF_SUPPORT";
    } catch (const capi::Error& err) {
        EXPECT_EQ(err.status(), GPR_ERR_OUT_OF_SUPPORT);
        EXPECT_GT(refused.max_energy_std, 1e-12);
    }

    // The dimer has one vibration: the stretch, k = 72 / r_min^2 for LJ.
    const auto surrogate =
        capi::htst_half_from_hessian(H, x0, capi::HtstKind::Minimum);
    EXPECT_EQ(surrogate.info.n_modes, 1);
    EXPECT_EQ(surrogate.info.n_projected, 5);
    // A caller's Hessian measures every vibrational mode; the flags follow
    // the order of the frequencies.
    ASSERT_EQ(surrogate.measured.size(), x0.size());
    EXPECT_EQ(surrogate.info.n_measured, 1);
    EXPECT_EQ(
        std::count(surrogate.measured.begin(), surrogate.measured.end(), 1),
        surrogate.info.n_measured);
    EXPECT_EQ(surrogate.measured.front(), 1);
    auto measured_options = capi::htst_options_defaults();
    measured_options.mode = GPR_HTST_MEASURED;
    capi::LjParams lj{2, 1.0, 1.0};
    const auto measured =
        capi::htst_half(nullptr, lj_oracle, &lj, x0, capi::HtstKind::Minimum,
                        &measured_options);
    EXPECT_EQ(measured.info.oracle_calls, 12);
    const double k = 72.0 / (r_min * r_min);
    const double analytic = std::log(std::sqrt(2.0 * k) / (2.0 * M_PI));
    // Central differences with h = 1e-3 on the LJ well: O(h^2) truncation.
    EXPECT_NEAR(measured.info.ln_sum, analytic, 1e-4);
    const auto refined =
        capi::htst_half(&model, lj_oracle, &lj, x0, capi::HtstKind::Minimum);
    EXPECT_EQ(refined.info.source, GPR_HTST_SOURCE_REFINED);
    EXPECT_NEAR(refined.info.ln_sum, analytic, 1e-3);

    // The minimizer reports its half through the thread's last search.
    capi::request_prefactor();
    auto mcfg = capi::minimize_config_defaults();
    mcfg.verbose = 0;
    mcfg.conv_tol = 1e-3;
    const std::vector<double> r0 = {0.0, 0.0, 0.0, 1.2, 0.0, 0.0};
    std::vector<double> r_final(6), g_final(6);
    double e_final = 0.0;
    int converged = 0, n_calls = 0;
    capi::minimize(lj_oracle, &lj, r0.data(), 6, atoms, mcfg, r_final.data(),
                   &e_final, g_final.data(), &converged, &n_calls);
    const auto half = capi::search_prefactor(capi::HtstPoint::Reactant, 6);
    EXPECT_EQ(half.info.kind, GPR_HTST_MINIMUM);
    EXPECT_EQ(half.info.oracle_calls, 0);
    EXPECT_THROW((void)capi::search_prefactor(capi::HtstPoint::Transition, 6),
                 capi::Error);
    const capi::NebResult no_band;
    for (const int n_coords: {-1, std::numeric_limits<int>::min()}) {
        try {
            (void)capi::search_prefactor(capi::HtstPoint::Reactant, n_coords);
            ADD_FAILURE() << "search_prefactor accepted n_coords " << n_coords;
        } catch (const capi::Error& e) {
            EXPECT_EQ(e.status(), GPR_ERR_INVALID_ARG);
        }
        try {
            (void)no_band.prefactor(capi::HtstPoint::Reactant, n_coords);
            ADD_FAILURE() << "NebResult::prefactor accepted n_coords "
                          << n_coords;
        } catch (const capi::Error& e) {
            EXPECT_EQ(e.status(), GPR_ERR_INVALID_ARG);
        }
    }

    // Condition with an exact Hessian (and fail-before on asymmetry).
    auto [e0, g0] = capi::potential_lj(x0, 2);
    std::vector<double> H_exact(36, 0.0);
    H_exact[0] = k;
    H_exact[3] = -k;
    H_exact[18] = -k;
    H_exact[21] = k;
    std::vector<double> H_asym = H_exact;
    H_asym[1] = 1.0;
    const int obs_before = model.n_observations();
    EXPECT_THROW(
        (void)model.condition_fixed(x0, {e0}, g0, H_asym, x0, n_coords),
        capi::Error);
    EXPECT_EQ(model.n_observations(), obs_before);
    const auto cond =
        model.condition_fixed(x0, {e0}, g0, H_exact, x0, n_coords);
    EXPECT_EQ(model.n_observations(), obs_before + 1);
    ASSERT_EQ(cond.energy.size(), 1u);
    const auto exact_half =
        capi::htst_half(&model, nullptr, nullptr, x0, capi::HtstKind::Minimum);
    EXPECT_EQ(exact_half.info.source, GPR_HTST_SOURCE_CONDITIONED);
    EXPECT_EQ(exact_half.info.oracle_calls, 0);
    EXPECT_NEAR(exact_half.info.ln_sum, analytic, 1e-12);
}

// gpr_model_n_lengthscales is 0 before model_init. gpr_model_get_lengthscales
// returns GPR_ERR_INVALID_ARG for that model, and GPR_ERR_NULL_HANDLE for a
// null handle.
TEST(CapiCppWrapper, UninitialisedModelLengthscalesAreInvalid)
{
    for (const capi::ModelType type:
         {capi::ModelType::Gp, capi::ModelType::Tp}) {
        auto model = capi::Model::create(type);
        EXPECT_EQ(model.n_lengthscales(), 0);
        try {
            const std::vector<double> scales = model.lengthscales();
            ADD_FAILURE() << "uninitialised model returned " << scales.size()
                          << " length scales";
        } catch (const capi::Error& err) {
            EXPECT_EQ(err.status(), GPR_ERR_INVALID_ARG);
            EXPECT_STREQ(err.status_name(), "GPR_ERR_INVALID_ARG");
            EXPECT_NE(std::strstr(err.what(), "gpr_model_get_lengthscales"),
                      nullptr)
                << err.what();
            EXPECT_STREQ(err.what(), gpr_last_error_message());
        }
    }

    capi::Model missing;
    EXPECT_EQ(missing.n_lengthscales(), 0);
    try {
        (void)missing.lengthscales();
        ADD_FAILURE() << "a null model returned length scales";
    } catch (const capi::Error& err) {
        EXPECT_EQ(err.status(), GPR_ERR_NULL_HANDLE);
        EXPECT_NE(std::strstr(err.what(), "gpr_model_get_lengthscales"),
                  nullptr)
            << err.what();
    }

    auto atoms = capi::Atoms::simple(2);
    auto ready = capi::Model::create(capi::ModelType::Gp);
    ready.init(capi::model_config_defaults(), atoms);
    const std::vector<double> scales = ready.lengthscales();
    EXPECT_EQ(static_cast<int>(scales.size()), ready.n_lengthscales());
    EXPECT_GT(ready.n_lengthscales(), 0);
    for (const double value: scales)
        EXPECT_TRUE(std::isfinite(value));
}

// gpr_neb_result_n_images is 0 for a null handle, a handle that is not
// live, and a live result with no path. gpr_neb_result_all_energies
// returns GPR_ERR_NULL_HANDLE for each of those, and does not write
// through a non-null buffer when the count is zero.
TEST(CapiCppWrapper, NullNebResultEnergiesAreNullHandle)
{
    capi::NebResult missing;
    EXPECT_EQ(missing.n_images(), 0);
    try {
        const std::vector<double> energies = missing.all_energies();
        ADD_FAILURE() << "a null NEB result returned " << energies.size()
                      << " energies";
    } catch (const capi::Error& err) {
        EXPECT_EQ(err.status(), GPR_ERR_NULL_HANDLE);
        EXPECT_STREQ(err.status_name(), "GPR_ERR_NULL_HANDLE");
        EXPECT_NE(std::strstr(err.what(), "gpr_neb_result_all_energies"),
                  nullptr)
            << err.what();
        EXPECT_STREQ(err.what(), gpr_last_error_message());
    }

    int token = 0;
    capi::NebResult stale(reinterpret_cast<gpr_neb_t>(&token), capi::borrow);
    EXPECT_EQ(stale.n_images(), 0);
    try {
        const std::vector<double> energies = stale.all_energies();
        ADD_FAILURE() << "a NEB result that is not live returned "
                      << energies.size() << " energies";
    } catch (const capi::Error& err) {
        EXPECT_EQ(err.status(), GPR_ERR_NULL_HANDLE);
        EXPECT_NE(std::strstr(err.what(), "gpr_neb_result_all_energies"),
                  nullptr)
            << err.what();
        EXPECT_STREQ(err.what(), gpr_last_error_message());
    }

    double sentinel = 17.0;
    EXPECT_EQ(gpr_neb_result_all_energies(nullptr, &sentinel, 0),
              GPR_ERR_NULL_HANDLE);
    EXPECT_DOUBLE_EQ(sentinel, 17.0);
    sentinel = 19.0;
    EXPECT_EQ(gpr_neb_result_all_energies(reinterpret_cast<gpr_neb_t>(&token),
                                          &sentinel, 0),
              GPR_ERR_NULL_HANDLE);
    EXPECT_DOUBLE_EQ(sentinel, 19.0);

    capi::LjParams lj{2, 1.0, 1.0};
    const std::vector<double> r0 = {0.0, 0.0, 0.0, 1.35, 0.0, 0.0};
    const std::vector<double> r1 = {0.0, 0.0, 0.0, 1.05, 0.0, 0.0};
    auto ncfg = capi::neb_config_defaults();
    ncfg.verbose = 0;
    ncfg.max_outer_iter = 1;
    ncfg.conv_tol = 2.0;
    auto lcfg = capi::local_band_config_defaults();
    lcfg.initial_sweep = 0;
    lcfg.inner_max = 1;
    auto band =
        capi::neb_search_local(lj_oracle, &lj, nullptr, nullptr, r0.data(),
                               r1.data(), 6, 1, &ncfg, &lcfg);
    const int n = band.n_images();
    ASSERT_EQ(n, 3);
    const std::vector<double> energies = band.all_energies();
    ASSERT_EQ(static_cast<int>(energies.size()), n);
    for (int image = 0; image < n; ++image) {
        EXPECT_DOUBLE_EQ(energies[static_cast<std::size_t>(image)],
                         band.image_energy(image));
    }
}
