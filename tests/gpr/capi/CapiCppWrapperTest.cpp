// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <type_traits>
#include <vector>

#include "gpr_optim/CapiWrapper.h"

namespace capi = gpr::capi;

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
    EXPECT_GE(maj, 0);
    EXPECT_GE(min, 7);
    EXPECT_GE(pat, 0);
    const auto [abi_maj, abi_min] = capi::abi_version();
    EXPECT_EQ(abi_maj, capi::kAbiMajor);
    EXPECT_GE(abi_min, capi::kAbiMinor);
    EXPECT_FALSE(capi::backend_name().empty());
    EXPECT_GE(capi::omp_max_threads(), 1);
    EXPECT_EQ(capi::linalg_mode(), "reproducible");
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
    EXPECT_GE(model.fit_iterations(), 0);
    EXPECT_EQ(model.fit_restarts(), 0);
    EXPECT_FALSE(model.fit_stop_reason().empty());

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
}

// The marginal-likelihood fit of the dimer fixture depends on the optimizer
// that runs it, the rgmin L-BFGS or the compatibility solver of a
// -Duse_rgmin=disabled build. Each configuration pins its own exact values.
struct WrapperGateGolden {
    double fit_objective;
    double fit_lengthscale;
    double evidence[3];
    double warm_lengthscale;
    double warm_magn_sigma2;
    double warm_sigma2;
};

#ifdef USE_RGMIN
constexpr WrapperGateGolden kWrapperGateGolden = {
    -63.886233910142352,
    0.35135591328207877,
    {0.12789377938937518, 0.12789377938937518, 61.789256859723736},
    0.088198301822012604,
    0.50355465417169354,
    6.9126995841268274e-09};
#else
constexpr WrapperGateGolden kWrapperGateGolden = {
    -63.852198069838373,
    0.35205096458692481,
    {0.12355774151481569, 0.12355774151481569, 61.431833043998495},
    0.060673582744928414,
    0.50424828495584673,
    3.789690485835498e-07};
#endif

// The evidence gate through the wrapper: the verdict and evidence of each
// incoming row, one append and one warm refit, and the oracle calls paid.
TEST(CapiCppWrapper, RowsAgreeAppendAndWarmRefit)
{
    constexpr int n_coords = 6;
    constexpr int n_train = 5;
    constexpr int n_incoming = 3;
    constexpr double value_tolerance = 1.0e-9;
    // The gate observed no sigma2 spread across GCC 13/15, its BLAS kernels
    // or Highway setting. Use a tight relative comparison at this scale.
    constexpr double sigma2_relative_tolerance = 1.0e-12;
    const double distances[n_train + n_incoming] = {0.95, 1.05, 1.2, 1.4,
                                                    1.7,  1.3,  1.5, 0.8};
    const capi::RowsVerdict expected_verdict[n_incoming] = {
        capi::RowsVerdict::Consistent, capi::RowsVerdict::Consistent,
        capi::RowsVerdict::Contradicted};
    // The running total since the last fit: the append of row 1 keeps it.
    constexpr WrapperGateGolden golden = kWrapperGateGolden;
    const double* const expected_evidence = golden.evidence;

    int oracle_calls = 0;
    std::vector<double> R, E, G;
    const auto evaluate = [&](double distance) {
        const std::vector<double> x = {0.0, 0.0, 0.0, distance, 0.0, 0.0};
        auto [e, g] = capi::potential_lj(x, 2);
        ++oracle_calls;
        R.insert(R.end(), x.begin(), x.end());
        E.push_back(e);
        G.insert(G.end(), g.begin(), g.end());
    };
    for (int i = 0; i < n_train; ++i)
        evaluate(distances[i]);
    ASSERT_EQ(oracle_calls, n_train);

    auto atoms = capi::Atoms::simple(2);
    auto model = capi::Model::create(capi::ModelType::Gp);
    auto cfg = capi::model_config_defaults();
    cfg.max_iter = 100;
    model.init(cfg, atoms);
    const auto [report, lengthscales] =
        model.train_marginal_likelihood(R, E, G, n_train, n_coords);
    EXPECT_NEAR(report.objective, golden.fit_objective, value_tolerance);
    ASSERT_EQ(lengthscales.size(), 1u);
    EXPECT_NEAR(lengthscales[0], golden.fit_lengthscale, value_tolerance);

    int n_rows = n_train;
    int appends = 0;
    int warm_refits = 0;
    for (int incoming = 0; incoming < n_incoming; ++incoming) {
        evaluate(distances[n_train + incoming]);
        const std::size_t first = static_cast<std::size_t>(n_rows) * n_coords;
        const std::vector<double> row_R(R.begin() + first, R.end());
        const std::vector<double> row_G(G.begin() + first, G.end());
        const capi::RowsAgreement agreement = model.rows_agree(
            row_R, {E.back()}, row_G, 1, n_coords, capi::ConvNorm::L2);
        EXPECT_EQ(agreement.verdict, expected_verdict[incoming]);
        EXPECT_EQ(agreement.verdict == capi::RowsVerdict::Contradicted,
                  agreement.evidence_nats >= 1.0);
        EXPECT_NEAR(agreement.evidence_nats, expected_evidence[incoming],
                    value_tolerance);
        EXPECT_EQ(model.n_observations(), n_rows);
        ++n_rows;
        if (agreement.verdict == capi::RowsVerdict::Consistent) {
            model.append_fixed(row_R, {E.back()}, row_G, 1, n_coords);
            ++appends;
        } else {
            model.train_warm(R, E, G, n_rows, n_coords);
            ++warm_refits;
        }
        EXPECT_EQ(model.n_observations(), n_rows);
    }
    EXPECT_EQ(appends, 2);
    EXPECT_EQ(warm_refits, 1);
    EXPECT_EQ(oracle_calls, n_train + n_incoming);
    EXPECT_NEAR(model.lengthscales()[0], golden.warm_lengthscale,
                value_tolerance);
    EXPECT_NEAR(model.magn_sigma2(), golden.warm_magn_sigma2, value_tolerance);
    EXPECT_NEAR(model.sigma2(), golden.warm_sigma2,
                sigma2_relative_tolerance * golden.warm_sigma2);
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
