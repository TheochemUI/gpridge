// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// The API-audit gaps: the local band is a C entry with an opaque handle
// and gpr_last_error_message, the C dimer defaults are the unflagged gprd
// block, and the band report carries the certificate apart from the search.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>

#include "gpr/ParameterDefaults.h"
#include "gpr/capi/gpridge_c.h"
#include "gpr/neb/GPNEB.h"

namespace {

void bowl(int n_coords, const double* x, double* energy, double* gradient,
          void* /*user_data*/)
{
    double e = 0.0;
    for (int i = 0; i < n_coords; ++i) {
        e += 0.5 * x[i] * x[i];
        gradient[i] = x[i];
    }
    *energy = e;
}

}  // namespace

TEST(CapiAudit, LocalBandIsAnOpaqueEntry)
{
    const double reactant[3] = {0.3, 0.0, 0.0};
    const double product[3] = {-0.2, 0.0, 0.0};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.verbose = 0;
    config.max_outer_iter = 2;
    config.conv_tol = 1.0;
    gpr_local_band_config_t local = gpr_local_band_config_defaults();
    local.initial_sweep = 0;
    local.inner_max = 1;
    local.refit_iters = 0;
    local.window = 4;

    EXPECT_EQ(gpr_neb_search_local(nullptr, nullptr, nullptr, nullptr, reactant,
                                   product, 3, 1, &config, &local),
              nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_STRNE(gpr_last_error_message(), "");
    EXPECT_STREQ(gpr_last_error_message(), gpr_last_error());

    gpr_neb_t path =
        gpr_neb_search_local(bowl, nullptr, nullptr, nullptr, reactant, product,
                             3, 1, &config, &local);
    ASSERT_NE(path, nullptr) << gpr_last_error_message();
    EXPECT_GT(gpr_neb_result_n_images(path), 0);
    gpr_neb_report_t report{};
    report.struct_size = sizeof(report);
    ASSERT_EQ(gpr_neb_result_report(path, &report), GPR_SUCCESS);
    EXPECT_EQ(report.gp_used, 1);
    EXPECT_GE(report.n_certificate_calls, 0);
    EXPECT_GE(report.oracle_calls,
              report.oracle_calls_to_convergence + report.n_certificate_calls);
    gpr_neb_result_destroy(path);

    config.mode = GPR_NEB_GP_LOCAL;
    EXPECT_EQ(gpr_neb_search(bowl, nullptr, reactant, product, 3, 1, &config),
              nullptr);
    EXPECT_NE(
        std::string(gpr_last_error_message()).find("gpr_neb_search_local"),
        std::string::npos)
        << gpr_last_error_message();
}

TEST(CapiAudit, DimerDefaultsMatchGprd)
{
    gpr::InputParameters gprd;
    gpr::applyGprdDimerDefaults(gprd);
    const gpr_dimer_config_t c = gpr_dimer_config_defaults();

    EXPECT_DOUBLE_EQ(c.dimer_sep, gprd.dimer_sep.value);
    EXPECT_DOUBLE_EQ(c.T_dimer, gprd.T_dimer.value);
    EXPECT_EQ(c.conv_norm, gprd.convergence_force_norm.value);
    EXPECT_DOUBLE_EQ(c.T_anglerot_init, gprd.T_anglerot_init.value);
    EXPECT_EQ(c.num_iter_initrot, gprd.num_iter_initrot.value);
    EXPECT_DOUBLE_EQ(c.T_anglerot_gp, gprd.T_anglerot_gp.value);
    EXPECT_EQ(c.num_iter_rot_gp, gprd.num_iter_rot_gp.value);
    EXPECT_DOUBLE_EQ(c.step_length, gprd.param_trans.value[0]);
    EXPECT_DOUBLE_EQ(c.max_step_length, gprd.param_trans.value[1]);
    EXPECT_DOUBLE_EQ(c.disp_max, gprd.disp_max.value);
    EXPECT_DOUBLE_EQ(c.ratio_at_limit, gprd.ratio_at_limit.value);
    EXPECT_EQ(c.num_bigiter, gprd.num_bigiter.value);
    EXPECT_EQ(c.num_iter, gprd.num_iter.value);
    EXPECT_EQ(c.num_bigiter_initloc, gprd.num_bigiter_initloc.value);
    EXPECT_EQ(c.num_bigiter_initparam, gprd.num_bigiter_initparam.value);
    EXPECT_EQ(c.islarge_num_iter, gprd.islarge_num_iter.value);
    EXPECT_EQ(c.divisor_T_dimer_gp, gprd.divisor_T_dimer_gp.value);
    EXPECT_EQ(c.nprune_vals, gprd.nprune_vals.value);
    EXPECT_DOUBLE_EQ(c.gp_sigma2, gprd.gp_sigma2.value);
    EXPECT_DOUBLE_EQ(c.gp_jitter, gprd.jitter_sigma2.value);
    EXPECT_EQ(c.gp_max_iter, gprd.max_iter.value);
    EXPECT_EQ(c.report_level, gprd.report_level.value);
    EXPECT_EQ(c.report_level, gpr::gprdUnflaggedDimerOptions().report_level);

    // Channels the C struct does not carry stay on the shared block, which
    // is where the search starts.
    EXPECT_EQ(gprd.method_rot.value, "LBFGS_alg");
    EXPECT_EQ(gprd.method_trans.value, "LBFGS_alg");
    EXPECT_DOUBLE_EQ(gprd.sigma2.value, 1e-4);
    EXPECT_DOUBLE_EQ(gprd.tolerance_func.value, 1e-3);
    EXPECT_DOUBLE_EQ(gprd.tolerance_sol.value, 1e-3);
}

TEST(CapiAudit, LocalBandDefaultsMatchTheLibrary)
{
    const gpr::neb::GPNEBConfig native;
    const gpr_local_band_config_t c = gpr_local_band_config_defaults();
    EXPECT_DOUBLE_EQ(c.fraction, native.gp_local_fraction);
    EXPECT_EQ(c.window, native.gp_local_window);
    EXPECT_DOUBLE_EQ(c.pair_cutoff, native.gp_local_pair_cutoff);
    EXPECT_EQ(c.phase, native.gp_local_phase ? 1 : 0);
    EXPECT_EQ(c.force_stop_certificate, 0);
    EXPECT_DOUBLE_EQ(c.certificate_step, 0.0);
}

TEST(CapiAudit, BandCertificateIsSeparateFromTheSearch)
{
    const double reactant[3] = {0.4, 0.0, 0.0};
    const double product[3] = {-0.1, 0.0, 0.0};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_STANDARD;
    config.verbose = 0;
    config.max_outer_iter = 8;
    config.conv_tol = 10.0;
    config.climbing_image = 1;

    ASSERT_EQ(gpr_neb_request_index_certificate(1, 0.0), GPR_SUCCESS);
    gpr_neb_t path =
        gpr_neb_search(bowl, nullptr, reactant, product, 3, 3, &config);
    ASSERT_NE(path, nullptr) << gpr_last_error_message();
    gpr_neb_report_t report{};
    report.struct_size = sizeof(report);
    ASSERT_EQ(gpr_neb_result_report(path, &report), GPR_SUCCESS);
    EXPECT_GE(report.oracle_calls,
              report.oracle_calls_to_convergence + report.n_certificate_calls);
    EXPECT_EQ(report.converged, 1) << gpr_last_error_message();
    EXPECT_GT(report.n_certificate_calls, 0);
    EXPECT_LT(report.oracle_calls_to_convergence, report.oracle_calls);
    EXPECT_GE(report.index, 0);
    EXPECT_TRUE(report.certified == 0 || report.certified == 1);
    gpr_neb_result_destroy(path);

    // A request is consumed by the search that follows it.
    gpr_neb_t quiet =
        gpr_neb_search(bowl, nullptr, reactant, product, 3, 2, &config);
    ASSERT_NE(quiet, nullptr) << gpr_last_error_message();
    gpr_neb_report_t second{};
    second.struct_size = sizeof(second);
    ASSERT_EQ(gpr_neb_result_report(quiet, &second), GPR_SUCCESS);
    EXPECT_EQ(second.n_certificate_calls, 0);
    EXPECT_EQ(second.certified, 0);
    gpr_neb_result_destroy(quiet);
}

TEST(CapiAudit, NebImageReadersRequireTheFullImage)
{
    const double reactant[3] = {0.4, 0.0, 0.0};
    const double product[3] = {-0.1, 0.0, 0.0};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_STANDARD;
    config.verbose = 0;
    config.max_outer_iter = 4;
    config.conv_tol = 10.0;

    gpr_neb_t path =
        gpr_neb_search(bowl, nullptr, reactant, product, 3, 1, &config);
    ASSERT_NE(path, nullptr) << gpr_last_error_message();
    const int n_images = gpr_neb_result_n_images(path);
    ASSERT_EQ(n_images, 3);

    double positions[6];
    for (double& value: positions)
        value = 7.5;
    EXPECT_EQ(gpr_neb_result_image_positions(path, 0, positions, 2),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_neb_result_image_positions(path, 0, positions, 4),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_neb_result_image_positions(path, 0, positions, -1),
              GPR_ERR_INVALID_ARG);
    for (double value: positions)
        EXPECT_DOUBLE_EQ(value, 7.5);

    ASSERT_EQ(gpr_neb_result_image_positions(path, 0, positions, 3),
              GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(positions[0], reactant[0]);
    EXPECT_DOUBLE_EQ(positions[1], reactant[1]);
    EXPECT_DOUBLE_EQ(positions[2], reactant[2]);

    double energies[5];
    for (double& value: energies)
        value = -3.0;
    EXPECT_EQ(gpr_neb_result_all_energies(path, energies, n_images - 1),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_neb_result_all_energies(path, energies, n_images + 1),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_neb_result_all_energies(path, energies, -1),
              GPR_ERR_INVALID_ARG);
    for (double value: energies)
        EXPECT_DOUBLE_EQ(value, -3.0);

    ASSERT_EQ(gpr_neb_result_all_energies(path, energies, n_images),
              GPR_SUCCESS);
    double interior = 0.0;
    ASSERT_EQ(gpr_neb_result_image_energy(path, 1, &interior), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(energies[1], interior);
    gpr_neb_result_destroy(path);
}

// gpr_neb_search_local_potential is documented to fail as
// gpr_neb_search_local: non-finite endpoints and an atoms handle with no
// moving atom are GPR_ERR_INVALID_ARG before the potential is evaluated.
void counting_bowl_force(long n_atoms, const double* positions,
                         const int* /*atomic_nrs*/, double* forces,
                         double* energy, double* energy_noise_rms,
                         const double* /*box*/, void* user_data)
{
    auto* calls = static_cast<int*>(user_data);
    if (calls) ++(*calls);
    const long n_coords = 3 * n_atoms;
    *energy = 0.0;
    for (long i = 0; i < n_coords; ++i) {
        *energy += 0.5 * positions[i] * positions[i];
        forces[i] = -positions[i];
    }
    if (energy_noise_rms) *energy_noise_rms = 0.0;
}

gpr_neb_config_t quiet_local_config()
{
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.verbose = 0;
    config.max_outer_iter = 0;
    config.conv_tol = 1.0;
    return config;
}

gpr_local_band_config_t short_local_band()
{
    gpr_local_band_config_t local = gpr_local_band_config_defaults();
    local.initial_sweep = 0;
    local.inner_max = 1;
    local.refit_iters = 0;
    local.window = 4;
    return local;
}

TEST(CapiAudit, LocalPotentialRejectsNonFiniteEndpoints)
{
    int calls = 0;
    gpr_potential_t pot = gpr_potential_from_force(counting_bowl_force, &calls);
    ASSERT_NE(pot, nullptr);
    const int atomic_nrs[1] = {1};
    double initial[3] = {0.4, 0.0, 0.0};
    const double final_state[3] = {-0.1, 0.0, 0.0};
    gpr_neb_config_t config = quiet_local_config();
    const gpr_local_band_config_t local = short_local_band();

    initial[0] = std::numeric_limits<double>::quiet_NaN();
    gpr_neb_t nan_path = gpr_neb_search_local_potential(
        pot, atomic_nrs, nullptr, nullptr, initial, final_state, 3, 1, &config,
        &local);
    EXPECT_EQ(nan_path, nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("finite"), std::string::npos)
        << gpr_last_error();
    EXPECT_EQ(calls, 0);
    gpr_neb_result_destroy(nan_path);

    initial[0] = std::numeric_limits<double>::infinity();
    gpr_neb_t inf_path = gpr_neb_search_local_potential(
        pot, atomic_nrs, nullptr, nullptr, initial, final_state, 3, 1, &config,
        &local);
    EXPECT_EQ(inf_path, nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("finite"), std::string::npos)
        << gpr_last_error();
    EXPECT_EQ(calls, 0);

    initial[0] = 0.4;
    gpr_neb_t path = gpr_neb_search_local_potential(
        pot, atomic_nrs, nullptr, nullptr, initial, final_state, 3, 1, &config,
        &local);
    ASSERT_NE(path, nullptr) << gpr_last_error();
    EXPECT_GT(calls, 0);
    gpr_neb_result_destroy(path);
    gpr_potential_destroy(pot);
}

TEST(CapiAudit, LocalPotentialRejectsAtomsWithNoMovingAtom)
{
    int calls = 0;
    gpr_potential_t pot = gpr_potential_from_force(counting_bowl_force, &calls);
    ASSERT_NE(pot, nullptr);
    const int frozen[1] = {1};
    gpr_atoms_config_t atoms_config = gpr_atoms_config_defaults();
    atoms_config.n_atoms_total = 1;
    atoms_config.is_frozen = frozen;
    gpr_atoms_t atoms = gpr_atoms_create(&atoms_config);
    ASSERT_NE(atoms, nullptr);
    EXPECT_EQ(gpr_atoms_n_moving(atoms), 0);

    const double initial[3] = {0.4, 0.0, 0.0};
    const double final_state[3] = {-0.1, 0.0, 0.0};
    gpr_neb_config_t config = quiet_local_config();
    const gpr_local_band_config_t local = short_local_band();
    gpr_neb_t path =
        gpr_neb_search_local_potential(pot, nullptr, nullptr, atoms, initial,
                                       final_state, 3, 1, &config, &local);
    EXPECT_EQ(path, nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("no moving atom"),
              std::string::npos)
        << gpr_last_error();
    EXPECT_EQ(calls, 0);

    gpr_atoms_destroy(atoms);
    gpr_potential_destroy(pot);
}
