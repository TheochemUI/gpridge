// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// A hyperparameter fit that keeps its length scales, a potential named
// through the registry, a band restarted from a gp-state, the kernel-tile
// thread count and the build report.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "gpr/capi/gpridge_c.h"

namespace {

struct Model {
    gpr_atoms_t atoms = nullptr;
    gpr_model_t handle = nullptr;
    explicit Model(int atoms_n)
        : atoms(gpr_atoms_create_simple(atoms_n)),
          handle(gpr_model_create(GPR_MODEL_GP))
    {
    }
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model()
    {
        gpr_model_destroy(handle);
        gpr_atoms_destroy(atoms);
    }
};

gpr_model_config_t tight_noise()
{
    gpr_model_config_t config = gpr_model_config_defaults();
    config.sigma2 = 1e-8;
    config.jitter_sigma2 = 0.0;
    config.max_iter = 1;
    config.tol_func = 1e-18;
    config.tol_sol = 1e-18;
    config.report_level = 0;
    return config;
}

void init_all_rows(Model& model, const gpr_model_config_t& config)
{
    ASSERT_EQ(gpr_model_init(model.handle, &config, model.atoms), GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_set_fit_rows(model.handle, 0), GPR_SUCCESS)
        << gpr_last_error();
}

struct Kept {
    int failed = -1;
    const char* reason = nullptr;
    double likelihood = 0.0;
    std::vector<double> scales;
};

Kept read_kept(gpr_model_t model)
{
    Kept kept;
    const int n = gpr_model_n_lengthscales(model);
    kept.scales.assign(static_cast<std::size_t>(n), 0.0);
    EXPECT_EQ(gpr_model_fit_kept(model, &kept.failed, &kept.reason,
                                 &kept.likelihood, kept.scales.data(), n),
              GPR_SUCCESS)
        << gpr_last_error();
    return kept;
}

void expect_scales_match_model(gpr_model_t model, const Kept& kept)
{
    std::vector<double> stored(kept.scales.size());
    ASSERT_EQ(gpr_model_get_lengthscales(model, stored.data()), GPR_SUCCESS);
    ASSERT_EQ(stored.size(), kept.scales.size());
    for (std::size_t i = 0; i < stored.size(); ++i)
        EXPECT_DOUBLE_EQ(stored[i], kept.scales[i]);
}

}  // namespace

TEST(CapiFitKept, ContradictingGeometriesReportTheKeptFit)
{
    Model model(1);
    const gpr_model_config_t config = tight_noise();
    init_all_rows(model, config);
    const int n = gpr_model_n_lengthscales(model.handle);
    ASSERT_GT(n, 0);
    std::vector<double> before(static_cast<std::size_t>(n));
    ASSERT_EQ(gpr_model_get_lengthscales(model.handle, before.data()),
              GPR_SUCCESS);
    const double positions[6] = {0.2, -0.3, 0.4, 0.2, -0.3, 0.4};
    const double energy[2] = {0.0, 1.0};
    const double gradient[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    ASSERT_EQ(gpr_model_train(model.handle, positions, energy, gradient, 2, 3),
              GPR_SUCCESS)
        << gpr_last_error();
    const Kept kept = read_kept(model.handle);
    EXPECT_EQ(kept.failed, 1);
    ASSERT_NE(kept.reason, nullptr);
    EXPECT_STRNE(kept.reason, "unset");
    EXPECT_STRNE(kept.reason, "missing");
    expect_scales_match_model(model.handle, kept);
    if (std::strcmp(kept.reason, "non-finite marginal likelihood") == 0) {
        for (int i = 0; i < n; ++i)
            EXPECT_DOUBLE_EQ(kept.scales[static_cast<std::size_t>(i)],
                             before[static_cast<std::size_t>(i)]);
        EXPECT_FALSE(std::isfinite(kept.likelihood));
    }
}

TEST(CapiFitKept, ConstantEnergyReportsTheKeptFit)
{
    Model model(1);
    init_all_rows(model, tight_noise());
    const double positions[6] = {0.0, 0.0, 0.0, 0.4, -0.2, 0.1};
    const double energy[2] = {0.5, 0.5};
    const double gradient[6] = {};
    ASSERT_EQ(gpr_model_train(model.handle, positions, energy, gradient, 2, 3),
              GPR_SUCCESS)
        << gpr_last_error();
    const Kept kept = read_kept(model.handle);
    EXPECT_EQ(kept.failed, 1);
    ASSERT_NE(kept.reason, nullptr);
    EXPECT_STRNE(kept.reason, "unset");
    expect_scales_match_model(model.handle, kept);
}

TEST(CapiFitKept, UpdateKeepsAFailedFit)
{
    Model model(1);
    gpr_model_config_t config = tight_noise();
    init_all_rows(model, config);
    const double first_r[6] = {0.0, 0.0, 0.0, 0.3, 0.1, -0.2};
    const double first_e[2] = {0.1, 0.4};
    const double first_g[6] = {0.1, 0.0, 0.0, -0.1, 0.2, 0.0};
    ASSERT_EQ(gpr_model_train(model.handle, first_r, first_e, first_g, 2, 3),
              GPR_SUCCESS)
        << gpr_last_error();
    const double same[6] = {0.2, -0.3, 0.4, 0.2, -0.3, 0.4};
    const double clash[2] = {0.0, 1.0};
    const double flat[6] = {};
    ASSERT_EQ(gpr_model_set_sigma2(model.handle, 1e-8), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_update(model.handle, same, clash, flat, 2, 3),
              GPR_SUCCESS)
        << gpr_last_error();
    const Kept kept = read_kept(model.handle);
    EXPECT_EQ(kept.failed, 1);
    ASSERT_NE(kept.reason, nullptr);
    EXPECT_STRNE(kept.reason, "unset");
    expect_scales_match_model(model.handle, kept);
}

TEST(CapiFitKept, NonFiniteObservationIsRejectedBeforeTheFit)
{
    Model model(1);
    init_all_rows(model, tight_noise());
    const double positions[6] = {0.2, -0.3, 0.4, 0.2, -0.3, 0.4};
    const double energy[2] = {0.0, std::numeric_limits<double>::quiet_NaN()};
    const double gradient[6] = {};
    EXPECT_EQ(gpr_model_train(model.handle, positions, energy, gradient, 2, 3),
              GPR_ERR_INVALID_ARG);
    const char* message = gpr_last_error();
    ASSERT_NE(message, nullptr);
    EXPECT_NE(std::strstr(message, "finite joint observations"), nullptr);
    int failed = 7;
    const char* reason = "sentinel";
    double likelihood = 3.0;
    double scale = 4.0;
    EXPECT_EQ(gpr_model_fit_kept(model.handle, &failed, &reason, &likelihood,
                                 &scale, 1),
              GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(failed, 7);
    EXPECT_STREQ(reason, "sentinel");
    EXPECT_DOUBLE_EQ(likelihood, 3.0);
    EXPECT_DOUBLE_EQ(scale, 4.0);
}

TEST(CapiPotentialName, RejectedMeanLeavesThePosteriorUsable)
{
    Model model(2);
    auto config = tight_noise();
    config.use_zbl_prior_mean = 0;
    config.use_ff_prior_mean = 0;
    init_all_rows(model, config);
    ASSERT_EQ(gpr_model_set_prior_mean_potential(model.handle, "lj"),
              GPR_SUCCESS) << gpr_last_error();
    const double x[12] = {0, 0, 0, 1.2, 0, 0, 0, 0, 0, 1.4, 0, 0};
    const double e[2] = {-0.4, -0.2};
    const double g[12] = {};
    ASSERT_EQ(gpr_model_train(model.handle, x, e, g, 2, 6), GPR_SUCCESS)
        << gpr_last_error();
    const double query[6] = {0, 0, 0, 1.3, 0, 0};
    double before, after, gb[6], ga[6];
    ASSERT_EQ(gpr_model_predict_checked(model.handle, query, 6, &before, gb,
                                        6, 6),
              GPR_SUCCESS) << gpr_last_error();
    EXPECT_EQ(gpr_model_set_prior_mean_potential(model.handle, "lj:u0=bad"),
              GPR_ERR_INVALID_ARG);
    ASSERT_EQ(gpr_model_set_prior_mean_potential(model.handle, "lj"),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_model_predict_checked(model.handle, query, 6, &after, ga,
                                        6, 6),
              GPR_SUCCESS) << gpr_last_error();
    EXPECT_EQ(before, after);
    for (int i = 0; i < 6; ++i) EXPECT_EQ(gb[i], ga[i]);
}

TEST(CapiPotentialName, RefuseDuplicateOrIgnoredParameters)
{
    for (const char* fields: {"De=1 De=2", "De=1.0junk", "extra=1",
                              "oracle=unregistered", "a=\"1.5"}) {
        EXPECT_EQ(gpr_potential_from_name("morse", fields), nullptr)
            << fields;
        EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG) << fields;
        EXPECT_NE(gpr_last_error()[0], '\0') << fields;
    }
}

TEST(CapiPotentialName, LennardJonesAndMorseAndAMissingEngine)
{
    gpr_potential_t lj = gpr_potential_from_name("lj", nullptr);
    ASSERT_NE(lj, nullptr) << gpr_last_error();
    const int z[1] = {1};
    const double box[9] = {20, 0, 0, 0, 20, 0, 0, 0, 20};
    const double r[3] = {0.0, 0.0, 0.0};
    double force[3] = {};
    double energy = 0.0;
    ASSERT_EQ(gpr_potential_force(lj, 1, r, z, force, &energy, nullptr, box),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_TRUE(std::isfinite(energy));

    gpr_potential_t morse_a =
        gpr_potential_from_name("morse", "De=1 a=1.5 re=1.0 cutoff=8");
    gpr_potential_t morse_b =
        gpr_potential_from_name("morse", "De=2 a=1.5 re=1.0 cutoff=8");
    ASSERT_NE(morse_a, nullptr) << gpr_last_error();
    ASSERT_NE(morse_b, nullptr) << gpr_last_error();
    const int pair_z[2] = {1, 1};
    const double pair[6] = {0, 0, 0, 1.2, 0, 0};
    const double wide[9] = {40, 0, 0, 0, 40, 0, 0, 0, 40};
    double fa[6] = {}, fb[6] = {};
    double ea = 0.0, eb = 0.0;
    ASSERT_EQ(
        gpr_potential_force(morse_a, 2, pair, pair_z, fa, &ea, nullptr, wide),
        GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(
        gpr_potential_force(morse_b, 2, pair, pair_z, fb, &eb, nullptr, wide),
        GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_NE(ea, eb);

    gpr_potential_t missing = gpr_potential_from_name("not-a-potential", "");
    EXPECT_EQ(missing, nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_NE(gpr_last_error()[0], '\0');

    gpr_potential_t engine =
        gpr_potential_from_name("nwchem", "library=libnwchemc.so");
    EXPECT_EQ(engine, nullptr);
    EXPECT_NE(gpr_last_status(), GPR_SUCCESS);
    EXPECT_NE(gpr_last_error()[0], '\0');

    gpr_atoms_t atoms = gpr_atoms_create_simple(1);
    gpr_minimize_config_t min_cfg = gpr_minimize_config_defaults();
    min_cfg.max_iter = 1;
    min_cfg.max_oracle_calls = 2;
    min_cfg.n_initial_perturb = 0;
    min_cfg.verbose = 0;
    double final_r[3] = {};
    double final_e = 0.0;
    double final_g[3] = {};
    int converged = 0;
    int calls = 0;
    const int min_status =
        gpr_minimize_potential(lj, z, box, r, 3, atoms, &min_cfg, final_r,
                               &final_e, final_g, &converged, &calls);
    EXPECT_TRUE(min_status == GPR_SUCCESS ||
                min_status == GPR_ERR_NOT_CONVERGED)
        << gpr_last_error();
    if (min_status == GPR_SUCCESS) {
        EXPECT_GT(calls, 0);
    }

    gpr_neb_config_t neb = gpr_neb_config_defaults();
    neb.mode = GPR_NEB_STANDARD;
    neb.max_outer_iter = 1;
    neb.verbose = 0;
    const double product[3] = {0.3, 0.0, 0.0};
    gpr_neb_t band =
        gpr_neb_search_potential(lj, z, box, r, product, 3, 1, &neb);
    EXPECT_NE(band, nullptr) << gpr_last_error();
    gpr_neb_result_destroy(band);

    gpr_dimer_config_t dimer = gpr_dimer_config_defaults();
    dimer.num_bigiter = 1;
    dimer.num_iter = 1;
    dimer.num_iter_initrot = 0;
    dimer.report_level = 0;
    const double orient[3] = {1.0, 0.0, 0.0};
    double saddle[3] = {}, orient_out[3] = {};
    double saddle_e = 0.0, curvature = 0.0;
    int force_calls = 0, gp_calls = 0;
    const int dimer_status = gpr_dimer_search_potential(
        lj, atoms, r, orient, &dimer, nullptr, nullptr, nullptr, 0, saddle,
        &saddle_e, orient_out, &curvature, &force_calls, &gp_calls);
    EXPECT_TRUE(dimer_status == GPR_SUCCESS ||
                dimer_status == GPR_ERR_NOT_CONVERGED ||
                dimer_status == GPR_ERR_ORACLE)
        << gpr_last_error();

    gpr_atoms_destroy(atoms);
    gpr_potential_destroy(lj);
    gpr_potential_destroy(morse_a);
    gpr_potential_destroy(morse_b);
}

TEST(CapiNebRequest, RgminMethodRestartAndUnknownMode)
{
    EXPECT_EQ(gpr_neb_request_rgmin_method("lbfgs"), GPR_SUCCESS);
    EXPECT_EQ(gpr_neb_request_rgmin_method("newton"), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_neb_request_rgmin_method("lbfgs"), GPR_SUCCESS);
    EXPECT_EQ(gpr_neb_request_restart(""), GPR_SUCCESS);
    EXPECT_EQ(gpr_neb_request_restart("no-such-gp-state-directory"),
              GPR_ERR_INVALID_ARG);

    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "gpridge-capi-restart";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directory(dir);
    {
        std::ofstream out(dir / "gp-state.npz");
        out << "not a gp state";
    }
    EXPECT_EQ(gpr_neb_request_restart(dir.string().c_str()), GPR_SUCCESS);
    gpr_potential_t lj = gpr_potential_from_name("lj", nullptr);
    ASSERT_NE(lj, nullptr) << gpr_last_error();
    gpr_neb_config_t neb = gpr_neb_config_defaults();
    neb.mode = GPR_NEB_GP_OIE;
    neb.max_outer_iter = 1;
    neb.verbose = 0;
    const int z[1] = {1};
    const double box[9] = {20, 0, 0, 0, 20, 0, 0, 0, 20};
    const double r[3] = {0, 0, 0};
    const double product[3] = {0.2, 0, 0};
    gpr_neb_t band =
        gpr_neb_search_potential(lj, z, box, r, product, 3, 1, &neb);
    EXPECT_EQ(band, nullptr);
    EXPECT_NE(gpr_last_error()[0], '\0');
    gpr_potential_destroy(lj);
    std::filesystem::remove_all(dir);

    lj = gpr_potential_from_name("lj", nullptr);
    ASSERT_NE(lj, nullptr);
    // A C caller can store an integer the enumeration does not name. The
    // bits are written without a typed store of that integer as the
    // enumeration, which this translation unit would reject.
    const int unknown_mode = 9;
    static_assert(sizeof(neb.hyperparameter_mode) == sizeof(unknown_mode),
                  "the hyperparameter mode is an int-sized enumeration");
    std::memcpy(&neb.hyperparameter_mode, &unknown_mode, sizeof(unknown_mode));
    band = gpr_neb_search_potential(lj, z, box, r, product, 3, 1, &neb);
    EXPECT_EQ(band, nullptr);
    EXPECT_NE(std::strstr(gpr_last_error(), "unknown hyperparameter mode"),
              nullptr);
    gpr_potential_destroy(lj);
}

TEST(CapiTileThreads, RequestIsReportedAndAZeroCountIsRejected)
{
    const int previous = gpr_tile_threads();
    ASSERT_EQ(gpr_set_tile_threads(3), GPR_SUCCESS);
    EXPECT_EQ(gpr_tile_threads(), 3);
    EXPECT_EQ(gpr_set_tile_threads(0), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_tile_threads(), 3);
    ASSERT_EQ(gpr_set_tile_threads(previous > 0 ? previous : 1), GPR_SUCCESS);
}

TEST(CapiBuildReport, NamesTheLibraryVersion)
{
    const char* report = gpr_build_report();
    ASSERT_NE(report, nullptr);
    const char* version = gpr_version();
    ASSERT_NE(version, nullptr);
    EXPECT_NE(std::strstr(report, version), nullptr);
    EXPECT_NE(std::strstr(report, "eigen "), nullptr);
    EXPECT_NE(std::strstr(report, "rgmin "), nullptr);
}
