// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/// The C GP-NEB and OCINEB entry points must train with the solver named
/// by gpr_model_config_t::use_hssvd_backend. The proof is the factorization
/// counter, not the getter.

#include <gtest/gtest.h>

#include <cmath>

#include "gpr/capi/gpr_optim.hpp"

namespace {

void harmonicOracle(int n_coords, const double* positions, double* energy,
                    double* gradient, void* /*user*/)
{
    const double dx = positions[3] - positions[0];
    const double dy = positions[4] - positions[1];
    const double dz = positions[5] - positions[2];
    const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    const double delta = dist - 1.0;
    *energy = 0.5 * delta * delta;
    for (int i = 0; i < n_coords; ++i)
        gradient[i] = 0.0;
    const double scale = dist > 1e-12 ? delta / dist : 0.0;
    gradient[0] = -scale * dx;
    gradient[1] = -scale * dy;
    gradient[2] = -scale * dz;
    gradient[3] = scale * dx;
    gradient[4] = scale * dy;
    gradient[5] = scale * dz;
}

gpr_model_config_t modelConfig(int backend)
{
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 1;
    config.sigma2 = 1e-4;
    config.jitter_sigma2 = 1e-4;
    config.magn_sigma2 = 1.0;
    config.tol_func = 1e-2;
    config.tol_sol = 1e-2;
    config.use_hssvd_backend = backend;
    return config;
}

gpr_neb_config_t nebConfig()
{
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_GP_OIE;
    config.max_outer_iter = 2;
    config.max_inner_iter = 2;
    config.max_inner_iter_gp = 1;
    config.use_idpp = 0;
    config.verbose = 0;
    return config;
}

gpr::capi::NebPosteriorFactorizations runGp(int backend)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    const gpr_model_config_t model = modelConfig(backend);
    const gpr_neb_config_t neb = nebConfig();
    const double initial[6] = {0, 0, 0, 1.40, 0, 0};
    const double final_state[6] = {0, 0, 0, 0.90, 0, 0};
    gpr_neb_t result = gpr_neb_search_gp(harmonicOracle, nullptr, atoms, &model,
                                         initial, final_state, 6, 1, &neb);
    EXPECT_NE(result, nullptr) << gpr_last_error();
    const auto counts = gpr::capi::neb_posterior_factorizations(result);
    gpr_neb_result_destroy(result);
    gpr_atoms_destroy(atoms);
    return counts;
}

gpr::capi::NebPosteriorFactorizations runOci(int backend)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    const gpr_model_config_t model = modelConfig(backend);
    const gpr_neb_config_t neb = nebConfig();
    gpr_ocineb_config_t oci = gpr_ocineb_config_defaults();
    oci.max_steps = 1;
    oci.dimer_max_phases = 1;
    oci.dimer_max_inner_iter = 1;
    oci.dimer_max_rot_iter = 1;
    const double initial[6] = {0, 0, 0, 1.40, 0, 0};
    const double final_state[6] = {0, 0, 0, 0.90, 0, 0};
    gpr_neb_t result =
        gpr_ocineb_search(harmonicOracle, nullptr, atoms, &model, initial,
                          final_state, 6, 1, &neb, &oci);
    EXPECT_NE(result, nullptr) << gpr_last_error();
    const auto counts = gpr::capi::neb_posterior_factorizations(result);
    gpr_neb_result_destroy(result);
    gpr_atoms_destroy(atoms);
    return counts;
}

}  // namespace

TEST(CapiHssvdNeb, GpNebTrainsWithTheNamedSolver)
{
    const auto unset = runGp(GPR_HSSVD_BACKEND_DEFAULT);
    const auto on = runGp(GPR_HSSVD_BACKEND_HSSVD);
    const auto off = runGp(GPR_HSSVD_BACKEND_CHOLESKY);

    EXPECT_GT(unset.hssvd, 0);
    EXPECT_GT(on.hssvd, 0);
    EXPECT_EQ(off.hssvd, 0);
    EXPECT_GT(off.cholesky, 0);
}

TEST(CapiHssvdNeb, OcinebTrainsWithTheNamedSolver)
{
    const auto on = runOci(GPR_HSSVD_BACKEND_HSSVD);
    const auto off = runOci(GPR_HSSVD_BACKEND_CHOLESKY);

    EXPECT_GT(on.hssvd, 0);
    EXPECT_EQ(off.hssvd, 0);
    EXPECT_GT(off.cholesky, 0);
}
