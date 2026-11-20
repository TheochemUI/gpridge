// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Smoke test: gpr_dimer_config_t defaults expose every uncertainty
// mode and PSIS / INLA-Delta switch the C-API surface promises. This
// is not a full FFI integration test (no real PET-MAD model is loaded
// here -- that would require the metatomic backend), but it pins:
//   - the version is in sync with meson.build's project() block
//   - the defaults helper writes to every documented field with the
//     promised values (production-safe MAP / no-gate, opt-in PSIS /
//     delta toggles)
//   - the gpr_uncertainty_mode_t enum has the LAPLACE_SLICE = 5 entry
//     that the rebuild added and that the C++ enum now defines
//
// Mirrors the eOn / Python ctypes consumer pattern: callers always
// initialise via gpr_dimer_config_defaults() then mutate fields,
// never zero-init manually. Fields added at the end of the struct are
// ABI-compatible only when the caller follows that pattern.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>

#include "gpr/capi/gpr_optim_c.h"
#include "gpr/neb/GPNEB.h"

namespace {

struct CapiModelHandles {
    gpr_atoms_t atoms = nullptr;
    gpr_model_t model = nullptr;

    ~CapiModelHandles()
    {
        gpr_model_destroy(model);
        gpr_atoms_destroy(atoms);
    }
};

void initializeTwoAtomModel(CapiModelHandles& handles)
{
    handles.atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(handles.atoms, nullptr);
    handles.model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(handles.model, nullptr);

    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 1;
    ASSERT_EQ(gpr_model_init(handles.model, &config, handles.atoms),
              GPR_SUCCESS);
}

// The version declared in meson.build's project() block, read from the
// source root (the test working directory); empty when it is not there.
std::string mesonProjectVersion()
{
    std::ifstream in("meson.build");
    if (!in.good()) return {};
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    const std::string key = "version: '";
    const auto start = src.find(key);
    if (start == std::string::npos) return {};
    const auto end = src.find('\'', start + key.size());
    if (end == std::string::npos) return {};
    return src.substr(start + key.size(), end - start - key.size());
}

TEST(CapiUqDispatch, VersionMatchesMesonProjectVersion)
{
    const std::string expected = mesonProjectVersion();
    if (expected.empty()) GTEST_SKIP() << "meson.build not at source root";
    int major = -1, minor = -1, patch = -1;
    gpr_version_components(&major, &minor, &patch);
    EXPECT_EQ(std::to_string(major) + "." + std::to_string(minor) + "." +
                  std::to_string(patch),
              expected);
    EXPECT_STREQ(gpr_version(), expected.c_str());
    // GPR_UQ_LAPLACE_SLICE and use_delta_method arrived in 0.3.0;
    // callers gate on minor >= 3 for them.
    EXPECT_EQ(major, 0);
    EXPECT_GE(minor, 3);
}

TEST(CapiUqDispatch, DimerConfigDefaultsAreMapAndNoGate)
{
    const gpr_dimer_config_t c = gpr_dimer_config_defaults();
    EXPECT_EQ(c.uncertainty_mode, GPR_UQ_MAP);
    EXPECT_EQ(c.uncertainty_mode, 0);
    // Both gate thresholds default to 0.0 (gate off, MAP-equivalent).
    EXPECT_DOUBLE_EQ(c.variance_accept_tau, 0.0);
    EXPECT_DOUBLE_EQ(c.variance_accept_tau_relative, 0.0);
    // PSIS / INLA-Delta toggles default to off so LAPLACE_SLICE
    // (when selected explicitly) runs the doubling slice sampler --
    // the validated baseline. use_psis_deterministic defaults to
    // true but only fires when use_psis_laplace is also set, so
    // the default state is bit-identical to the slice path.
    EXPECT_EQ(c.use_psis_laplace, 0);
    EXPECT_EQ(c.use_psis_deterministic, 1);
    EXPECT_EQ(c.use_delta_method, 0);
    EXPECT_EQ(c.use_zbl_prior_mean, 0);
    EXPECT_EQ(c.use_ff_prior_mean, 0);
    // Unflagged gprd. The shared default block is the source.
    EXPECT_EQ(c.report_level, 2);
}

TEST(CapiUqDispatch, ModelConfigDefaultsDisableZblPriorMean)
{
    const gpr_model_config_t c = gpr_model_config_defaults();
    EXPECT_EQ(c.use_zbl_prior_mean, 0);
    EXPECT_EQ(c.use_ff_prior_mean, 0);
}

TEST(CapiUqDispatch, Sigma2SetterRejectsInvalidPhysicalVariance)
{
    CapiModelHandles handles;
    initializeTwoAtomModel(handles);

    double initial_sigma2 = 0.0;
    ASSERT_EQ(gpr_model_get_sigma2(handles.model, &initial_sigma2),
              GPR_SUCCESS);

    EXPECT_EQ(gpr_model_set_sigma2(handles.model,
                                   std::numeric_limits<double>::quiet_NaN()),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_set_sigma2(handles.model,
                                   std::numeric_limits<double>::infinity()),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_set_sigma2(handles.model, 0.0), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_set_sigma2(handles.model, -1.0), GPR_ERR_INVALID_ARG);

    double sigma2 = 0.0;
    ASSERT_EQ(gpr_model_get_sigma2(handles.model, &sigma2), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(sigma2, initial_sigma2);
}

TEST(CapiUqDispatch, Sigma2SetterRebuildsTrainedPosterior)
{
    CapiModelHandles handles;
    initializeTwoAtomModel(handles);

    constexpr int n_obs = 2;
    constexpr int n_coords = 6;
    const double positions[n_obs * n_coords] = {
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0,
    };
    const double energies[n_obs] = {-1.0, 1.0};
    const double gradients[n_obs * n_coords] = {};
    ASSERT_EQ(gpr_model_train(handles.model, positions, energies, gradients,
                              n_obs, n_coords),
              GPR_SUCCESS);

    double energy_before = 0.0;
    double gradient_before[n_coords] = {};
    ASSERT_EQ(gpr_model_predict(handles.model, positions, &energy_before,
                                gradient_before, n_coords),
              GPR_SUCCESS);
    ASSERT_TRUE(std::isfinite(energy_before));
    ASSERT_GT(std::abs(energy_before), 0.1);

    constexpr double physical_sigma2 = 1.0e6;
    ASSERT_EQ(gpr_model_set_sigma2(handles.model, physical_sigma2),
              GPR_SUCCESS);

    double reported_sigma2 = 0.0;
    ASSERT_EQ(gpr_model_get_sigma2(handles.model, &reported_sigma2),
              GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(reported_sigma2, physical_sigma2);

    double energy_after = 0.0;
    double gradient_after[n_coords] = {};
    ASSERT_EQ(gpr_model_predict(handles.model, positions, &energy_after,
                                gradient_after, n_coords),
              GPR_SUCCESS);
    ASSERT_TRUE(std::isfinite(energy_after));
    EXPECT_LT(std::abs(energy_after), 0.1 * std::abs(energy_before));
}

TEST(CapiUqDispatch, DimerConfigDefaultsUseFixedEmdTrust)
{
    const gpr_dimer_config_t c = gpr_dimer_config_defaults();
    EXPECT_EQ(c.es_use_adaptive_threshold, 0);
    EXPECT_DOUBLE_EQ(c.es_threshold, 1.2);
    EXPECT_DOUBLE_EQ(c.es_adaptive_A, 1.3);
    EXPECT_DOUBLE_EQ(c.es_adaptive_floor, 0.25);
    EXPECT_DOUBLE_EQ(c.es_t_min, 0.15);
    EXPECT_DOUBLE_EQ(c.es_delta_explore, 0.35);
    EXPECT_EQ(c.es_half_life, 50);
}

TEST(CapiUqDispatch, UncertaintyModeEnumIncludesLaplaceSlice)
{
    // Pin the enum values: callers depend on the integer encoding to
    // pass via gpr_dimer_config_t.uncertainty_mode (a plain int).
    EXPECT_EQ(static_cast<int>(GPR_UQ_MAP), 0);
    EXPECT_EQ(static_cast<int>(GPR_UQ_BMA), 1);
    EXPECT_EQ(static_cast<int>(GPR_UQ_LAPLACE), 2);
    EXPECT_EQ(static_cast<int>(GPR_UQ_EB), 3);
    EXPECT_EQ(static_cast<int>(GPR_UQ_SVGD), 4);
    EXPECT_EQ(static_cast<int>(GPR_UQ_LAPLACE_SLICE), 5);
}

TEST(CapiUqDispatch, NebConfigDefaultsUseFixedEmdTrust)
{
    const gpr_neb_config_t c = gpr_neb_config_defaults();
    EXPECT_EQ(c.trust_metric, GPR_DIST_EMD);
    EXPECT_EQ(c.use_adaptive_trust, 0);
    EXPECT_DOUBLE_EQ(c.trust_radius, 0.5);
    EXPECT_DOUBLE_EQ(c.trust_adaptive_A, 1.3);
    EXPECT_DOUBLE_EQ(c.trust_adaptive_floor, 0.25);
    EXPECT_DOUBLE_EQ(c.trust_t_min, 0.15);
    EXPECT_DOUBLE_EQ(c.trust_delta_explore, 0.35);
    EXPECT_EQ(c.trust_half_life, 50);
    EXPECT_DOUBLE_EQ(c.trust_ratio_at_limit, 0.4);
    EXPECT_EQ(c.scalapack_block_size, 0);
    EXPECT_EQ(c.scalapack_nprow, 0);
    EXPECT_EQ(c.use_zbl_prior_mean, 0);
    EXPECT_EQ(c.use_ff_prior_mean, 0);
}

TEST(CapiUqDispatch, NebConfigModelProfileIsAppendedAndDefaultsToNative)
{
    const gpr_neb_config_t c = gpr_neb_config_defaults();
    const gpr::neb::GPNEBConfig native;
    EXPECT_EQ(c.model_profile, GPR_PROFILE_EXTENDED);
    EXPECT_EQ(native.model_profile, gpr::GPModelProfile::EXTENDED);
    EXPECT_EQ(static_cast<int>(GPR_PROFILE_EXTENDED), 0);
    EXPECT_EQ(offsetof(gpr_neb_config_t, model_profile),
              offsetof(gpr_neb_config_t, use_ff_prior_mean) + sizeof(int));
}

TEST(CapiUqDispatch, NebConfigDefaultCiActivationMatchesNativeConfig)
{
    const gpr_neb_config_t c = gpr_neb_config_defaults();
    const gpr::neb::GPNEBConfig native;
    EXPECT_EQ(c.mode, GPR_NEB_GP_OIE);
    EXPECT_EQ(native.mode, gpr::neb::NEBMode::GP_OIE);
    EXPECT_DOUBLE_EQ(c.conv_tol, native.conv_tol);
    EXPECT_DOUBLE_EQ(c.conv_tol, 0.05);
    EXPECT_EQ(c.max_outer_iter, native.max_outer_iter);
    EXPECT_EQ(c.max_outer_iter, 200);
    EXPECT_EQ(c.use_idpp, static_cast<int>(native.use_idpp));
    EXPECT_EQ(c.use_idpp, 0);
    EXPECT_EQ(c.acquisition, GPR_ACQ_TPE);
    EXPECT_EQ(native.acquisition, gpr::neb::AcquisitionType::TPE);
    EXPECT_TRUE(native.use_sidpp);
    EXPECT_DOUBLE_EQ(native.hssvd_dual_chop_tol, 1e-6);
    EXPECT_TRUE(native.hssvd_dual_lapack_rrr);
    EXPECT_DOUBLE_EQ(c.ci_activation_tol, native.ci_activation_tol);
    EXPECT_DOUBLE_EQ(c.spring_constant, native.spring_constant);
    EXPECT_DOUBLE_EQ(c.spring_constant, 5.0);
    EXPECT_EQ(c.max_inner_iter_gp, native.max_inner_iter_gp);
    EXPECT_DOUBLE_EQ(c.lbfgs_max_move, native.lbfgs_max_move);
    EXPECT_DOUBLE_EQ(c.lbfgs_max_move, 0.1);
    EXPECT_EQ(c.lbfgs_distance_reset,
              static_cast<int>(native.lbfgs_distance_reset));
}

std::string readRepoFile(const char* path)
{
    std::ifstream in(path);
    if (!in.good()) return {};
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
}

std::string catalogueDefault(const std::string& catalogue,
                             const std::string& key)
{
    const std::string marker = "key = \"" + key + "\"";
    const auto begin = catalogue.find(marker);
    if (begin == std::string::npos) return {};
    const auto next = catalogue.find("[[option]]", begin + marker.size());
    const auto value = catalogue.find("default = \"", begin);
    if (value == std::string::npos ||
        (next != std::string::npos && value > next))
        return {};
    const auto first = value + std::string("default = \"").size();
    const auto last = catalogue.find('"', first);
    if (last == std::string::npos) return {};
    std::string result = catalogue.substr(first, last - first);
    if (result.size() >= 2 && result.front() == '`' && result.back() == '`')
        result = result.substr(1, result.size() - 2);
    return result;
}

TEST(CapiUqDispatch, NativeAndBindingDefaultsMatchOptionCatalogue)
{
    const std::string catalogue = readRepoFile("schema/option_surfaces.toml");
    ASSERT_FALSE(catalogue.empty());
    const auto number = [&](const char* key) {
        const auto value = catalogueDefault(catalogue, key);
        EXPECT_FALSE(value.empty()) << key;
        return std::stod(value);
    };
    const gpr::neb::GPNEBConfig native;
    const gpr_neb_config_t c = gpr_neb_config_defaults();
    const gpr_dimer_config_t dimer = gpr_dimer_config_defaults();
    const gpr_model_config_t model = gpr_model_config_defaults();

    EXPECT_DOUBLE_EQ(native.conv_tol, number("band.converged_force"));
    EXPECT_DOUBLE_EQ(c.conv_tol, number("band.converged_force"));
    EXPECT_DOUBLE_EQ(dimer.T_dimer, 0.1);
    EXPECT_EQ(native.model_profile, gpr::GPModelProfile::EXTENDED);
    EXPECT_EQ(catalogueDefault(catalogue, "gp.model_profile"), "extended");
    EXPECT_EQ(native.max_outer_iter,
              static_cast<int>(number("band.max_iterations")));
    EXPECT_EQ(c.max_outer_iter,
              static_cast<int>(number("band.max_iterations")));
    EXPECT_EQ(native.use_idpp,
              catalogueDefault(catalogue, "band.idpp") == "true");
    EXPECT_EQ(c.use_idpp, native.use_idpp);
    EXPECT_EQ(native.use_sidpp,
              catalogueDefault(catalogue, "band.sidpp") == "true");
    EXPECT_DOUBLE_EQ(native.hssvd_dual_chop_tol,
                     number("gp.hssvd.dual_chop_tol"));
    EXPECT_EQ(
        native.hssvd_dual_lapack_rrr,
        catalogueDefault(catalogue, "gp.hssvd.dual_lapack_rrr") == "true");
    EXPECT_EQ(native.use_adaptive_trust,
              catalogueDefault(catalogue, "trust.use_adaptive") == "true");
    EXPECT_EQ(c.use_adaptive_trust, native.use_adaptive_trust);
    EXPECT_DOUBLE_EQ(dimer.gp_sigma2, number("gp.gp_sigma2"));
    EXPECT_DOUBLE_EQ(dimer.gp_jitter, number("gp.jitter_sigma2"));
    EXPECT_EQ(dimer.gp_max_iter, static_cast<int>(number("gp.max_iter")));
    EXPECT_DOUBLE_EQ(model.sigma2, number("gp.noise_sigma2"));
    EXPECT_DOUBLE_EQ(model.jitter_sigma2, number("gp.jitter_sigma2"));
    EXPECT_EQ(model.max_iter, static_cast<int>(number("gp.max_iter")));
    EXPECT_DOUBLE_EQ(model.tol_func, number("gp.tol_func"));
    EXPECT_DOUBLE_EQ(model.tol_sol, number("gp.tol_sol"));
}

TEST(CapiUqDispatch, FortranBindCTypesMatchCAbi)
{
    const std::string src = readRepoFile("fortran/gpr_optim.f90");
    if (src.empty()) GTEST_SKIP() << "fortran/gpr_optim.f90 not at source root";
    EXPECT_NE(src.find("use_zbl_prior_mean"), std::string::npos);
    EXPECT_NE(src.find("GPR_NEB_GP_OIE"), std::string::npos);
    EXPECT_NE(src.find("GPR_ACQ_TPE"), std::string::npos);
    EXPECT_NE(src.find("GPR_UQ_LAPLACE_SLICE"), std::string::npos);
    EXPECT_NE(src.find("uncertainty_mode"), std::string::npos);
    EXPECT_NE(src.find("trust_metric"), std::string::npos);
    EXPECT_NE(src.find("lbfgs_distance_reset"), std::string::npos);
    EXPECT_NE(src.find("reparam_tol"), std::string::npos);
    EXPECT_NE(src.find("mode = 4"), std::string::npos);
    EXPECT_NE(src.find("max_outer_iter = 200"), std::string::npos);
    EXPECT_NE(src.find("use_idpp = 0"), std::string::npos);
    EXPECT_NE(src.find("acquisition = 7"), std::string::npos);
    EXPECT_NE(src.find("use_adaptive_trust = 0"), std::string::npos);
    EXPECT_NE(src.find("conv_tol = 0.05d0"), std::string::npos);
    EXPECT_NE(src.find("spring_constant = 5.0d0"), std::string::npos);
}

TEST(CapiUqDispatch, ConfigurationDocDoesNotCiteRemovedCusolverGetenv)
{
    const std::string src = readRepoFile("docs/configuration.md");
    if (src.empty()) GTEST_SKIP() << "docs/configuration.md not at source root";
    EXPECT_EQ(src.find("exactly one"), std::string::npos);
    EXPECT_EQ(src.find("CusolverEigh.cpp` reads"), std::string::npos);
    EXPECT_NE(src.find("RGSADDLE_LIBRARY"), std::string::npos);
    EXPECT_NE(src.find("GPR_EON_RELAX_ENGINE"), std::string::npos);
}

TEST(CapiUqDispatch, PythonStubDistanceMetricMatchesNanobind)
{
    const std::string src = readRepoFile("python/gpr_optim/_core.pyi");
    if (src.empty()) GTEST_SKIP() << "_core.pyi not at source root";
    EXPECT_NE(src.find("MAX_1D_LOG"), std::string::npos);
    EXPECT_NE(src.find("RMSD"), std::string::npos);
    EXPECT_EQ(src.find("EUCLIDEAN"), std::string::npos);
    EXPECT_EQ(src.find("PERIODIC"), std::string::npos);
    EXPECT_NE(src.find("INLA_opt"), std::string::npos);
    EXPECT_NE(src.find("DEBUG_L3"), std::string::npos);
    const std::string core = readRepoFile("python/gpr_optim/_core.cpp");
    if (core.empty()) GTEST_SKIP() << "_core.cpp not at source root";
    EXPECT_NE(core.find(".value(\"INLA_opt\", INLA_opt)"), std::string::npos);
}

TEST(CapiUqDispatch, PythonStubSetHyperparametersKwargsMatchNanobind)
{
    const std::string src = readRepoFile("python/gpr_optim/_core.pyi");
    const std::string core = readRepoFile("python/gpr_optim/_core.cpp");
    if (src.empty()) GTEST_SKIP() << "_core.pyi not at source root";
    if (core.empty()) GTEST_SKIP() << "_core.cpp not at source root";
    EXPECT_EQ(src.find("update_sqrt_prior"), std::string::npos);
    EXPECT_EQ(src.find("all_obs"), std::string::npos);
    EXPECT_EQ(src.find("conf_info"), std::string::npos);
    EXPECT_NE(src.find("update_prior: bool = True"), std::string::npos);
    EXPECT_NE(src.find("observations: Observation"), std::string::npos);
    EXPECT_NE(src.find("atoms_config: AtomsConfiguration"), std::string::npos);
    EXPECT_NE(core.find("\"update_prior\"_a"), std::string::npos);
    EXPECT_NE(core.find("\"observations\"_a"), std::string::npos);
    EXPECT_NE(core.find("\"atoms_config\"_a"), std::string::npos);
    EXPECT_NE(src.find("def optimize(self, observations: Observation)"),
              std::string::npos);
    EXPECT_NE(
        src.find("def calculate_potential(self, observation: Observation)"),
        std::string::npos);
    EXPECT_NE(src.find("def set_use_alpha_k_predict_mean(self, enabled: bool)"),
              std::string::npos);
    EXPECT_NE(src.find("def set_rff_features_requested(self, n_features: int)"),
              std::string::npos);
    EXPECT_NE(core.find("\"n_features\"_a"), std::string::npos);
    EXPECT_NE(core.find("\"enabled\"_a"), std::string::npos);
}

TEST(CapiUqDispatch, PythonParityLockReadsNanobindSignature)
{
    const std::string src =
        readRepoFile("python/tests/test_python_binding_parity.py");
    if (src.empty())
        GTEST_SKIP() << "test_python_binding_parity.py not at source root";
    EXPECT_EQ(src.find("inspect.signature("), std::string::npos);
    EXPECT_NE(src.find("__nb_signature__"), std::string::npos);
    EXPECT_NE(src.find("_nanobind_param_names"), std::string::npos);
}

TEST(CapiUqDispatch, GprnHelpTableDocumentsQuietVerboseAndUaProjection)
{
    const std::string help = readRepoFile("main_neb.cpp");
    if (help.empty()) GTEST_SKIP() << "main_neb.cpp not at source root";
    const auto table_begin = help.find("constexpr FlagDoc kFlagDocs[]");
    const auto table_end = help.find("void printGroupedHelp", table_begin);
    ASSERT_NE(table_begin, std::string::npos);
    ASSERT_NE(table_end, std::string::npos);
    const std::string table = help.substr(table_begin, table_end - table_begin);
    EXPECT_NE(table.find("--uncertainty-aware-projection"), std::string::npos);
    EXPECT_NE(table.find("\"--quiet\""), std::string::npos);
    EXPECT_NE(table.find("\"--verbose\""), std::string::npos);
}

TEST(CapiUqDispatch, GprnNimagesHelpCountsIntermediates)
{
    const std::string help = readRepoFile("main_neb.cpp");
    const std::string docs = readRepoFile("docs/cli_reference.md");
    if (help.empty()) GTEST_SKIP() << "main_neb.cpp not at source root";
    if (docs.empty())
        GTEST_SKIP() << "docs/cli_reference.md not at source root";
    EXPECT_EQ(help.find("including endpoints"), std::string::npos);
    EXPECT_NE(help.find("intermediate NEB images (excluding endpoints)"),
              std::string::npos);
    EXPECT_EQ(docs.find("including endpoints"), std::string::npos);
    EXPECT_NE(docs.find("intermediate NEB images (excluding endpoints)"),
              std::string::npos);
}

TEST(CapiUqDispatch, KappaMaxHelpDoesNotClaimZeroDisablesCap)
{
    const std::string help = readRepoFile("main_neb.cpp");
    const std::string docs = readRepoFile("docs/cli_reference.md");
    if (help.empty()) GTEST_SKIP() << "main_neb.cpp not at source root";
    if (docs.empty())
        GTEST_SKIP() << "docs/cli_reference.md not at source root";
    EXPECT_EQ(help.find("0 disables the cap"), std::string::npos);
    EXPECT_NE(help.find("principledKappaMaxDefault"), std::string::npos);
    EXPECT_NE(
        help.find("--principled-nugget false turns the nugget and cap off"),
        std::string::npos);
    EXPECT_EQ(docs.find("0 disables the cap"), std::string::npos);
    EXPECT_NE(docs.find("principledKappaMaxDefault"), std::string::npos);
    EXPECT_NE(
        docs.find("`--principled-nugget` false turns the nugget and cap off"),
        std::string::npos);
}

}  // namespace
