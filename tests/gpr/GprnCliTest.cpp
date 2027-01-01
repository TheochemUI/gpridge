#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../../drivers/gprn/FlagDocs.h"
#include "../../drivers/gprn/Gprn.h"

using namespace gprn::driver;

namespace {

int gprn_main_for_test(int argc, char** argv)
{
    return driverMain(argc, argv);
}

}  // namespace

#ifdef GPRN_HAS_RGPOT_NWCHEM
#include <capnp/serialize.h>
#endif

TEST(GprnCliTest, ExplicitForceNormIsParsedAndReported)
{
    std::array<char*, 8> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--convergence-force-norm"),
        const_cast<char*>("l2"),
        nullptr,
    };
    EXPECT_EQ(parseCli(5, argv.data()).convergence_force_norm, "auto");
    const auto cli = parseCli(7, argv.data());
    EXPECT_EQ(cli.convergence_force_norm, "l2");
    EXPECT_EQ(gpr::parseForceNorm(cli.convergence_force_norm),
              ConvergenceNormType::L2_NORM);
    EXPECT_THROW(gpr::parseForceNorm("invalid"), std::invalid_argument);
}

TEST(GprnCliTest, CanonicalizesAndValidatesForceNormFlags)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--convergence-force-norm"),
        const_cast<char*>("maxComponentLinf"),
    };
    EXPECT_EQ(parseCli(argv.size(), argv.data()).convergence_force_norm,
              "linf");
    argv.back() = const_cast<char*>("rmsAtom");
    EXPECT_EXIT((void)parseCli(argv.size(), argv.data()),
                ::testing::ExitedWithCode(1), "--convergence-force-norm");
}

TEST(GprnCliTest, AllMovingBandHasNoFrozenContacts)
{
    Eigen::VectorXd positions(6);
    positions << 0, 0, 0, 1, 0, 0;
    for (const std::vector<int>& moving: {std::vector<int>{}, {0, 1}}) {
        gpr::neb::GPNEBConfig config;
        config.frozen_positions = positions;
        config.frozen_atomic_numbers = {1, 1};
        configureFrozenBandContacts(config, positions, {1, 1}, moving);
        EXPECT_EQ(config.frozen_positions.size(), 0);
        EXPECT_TRUE(config.frozen_atomic_numbers.empty());
    }
}

TEST(GprnCliTest, PackedBandContactsContainOnlyTheFixedAtoms)
{
    Eigen::VectorXd positions(12), expected(6);
    positions << 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11;
    expected << 3, 4, 5, 9, 10, 11;
    gpr::neb::GPNEBConfig config;
    configureFrozenBandContacts(config, positions, {1, 8, 6, 14}, {0, 2});
    EXPECT_EQ(config.frozen_atomic_numbers, (std::vector<int>{8, 14}));
    ASSERT_EQ(config.frozen_positions.size(), expected.size());
    EXPECT_TRUE((config.frozen_positions.array() == expected.array()).all());
}

TEST(GprnCliTest, DefaultDoesNotPruneObservations)
{
    std::array<char*, 5> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
    };

    const CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_FALSE(cli.use_prune);
}

TEST(GprnCliTest, CovalentLengthScaleFloorRequiresExplicitSelection)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--gp-ls-seed-chemical-floor"),
        const_cast<char*>("true"),
    };
    EXPECT_FALSE(parseCli(5, argv.data()).ls_seed_chemical_floor);
    EXPECT_FALSE(gpr::neb::GPNEBConfig{}.ls_seed_chemical_floor);
    EXPECT_TRUE(parseCli(argv.size(), argv.data()).ls_seed_chemical_floor);
}

TEST(GprnCliTest, CiConvergenceRequiresExplicitPathForceCertificate)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--band-certificate-force-scale"),
        const_cast<char*>("1.2"),
    };
    const auto defaults = parseCli(5, argv.data());
    EXPECT_TRUE(defaults.climbing_image_converged_only);
    EXPECT_DOUBLE_EQ(defaults.band_certificate_force_scale, 0.0);
    EXPECT_FALSE(defaults.ci_index_certificate);
    EXPECT_DOUBLE_EQ(
        parseCli(argv.size(), argv.data()).band_certificate_force_scale, 1.2);
}

TEST(GprnCliTest, AdditionalSaddleCertificatesAreExplicit)
{
    std::array<char*, 9> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--ci-index-certificate"),
        const_cast<char*>("true"),
        const_cast<char*>("--band-midpoint-certificate"),
        const_cast<char*>("true"),
    };
    const auto defaults = parseCli(5, argv.data());
    EXPECT_FALSE(defaults.ci_index_certificate);
    EXPECT_FALSE(defaults.band_midpoint_certificate);
    const auto selected = parseCli(argv.size(), argv.data());
    EXPECT_TRUE(selected.ci_index_certificate);
    EXPECT_TRUE(selected.band_midpoint_certificate);
}

// The force-stop certificate is spent on request only. The library default
// is off, the driver default follows it, and the flag turns it on.
TEST(GprnCliTest, ForceStopCertificateIsOffUnlessAsked)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--force-stop-certificate"),
        const_cast<char*>("true"),
    };
    EXPECT_FALSE(gpr::neb::GPNEBConfig{}.force_stop_certificate);
    EXPECT_FALSE(parseCli(5, argv.data()).force_stop_certificate);
    EXPECT_TRUE(parseCli(argv.size(), argv.data()).force_stop_certificate);
}

TEST(GprnCliTest, AdaptiveHandoffCanLeaseTheFirstGpDimerRefinement)
{
    EXPECT_EXIT(
        ([] {
            std::array<char*, 7> argv = {
                const_cast<char*>("gprn"),
                const_cast<char*>("--reactant"),
                const_cast<char*>("r.con"),
                const_cast<char*>("--product"),
                const_cast<char*>("p.con"),
                const_cast<char*>("--mmf-handoff-policy"),
                const_cast<char*>("adaptive"),
            };
            const auto selected = parseCli(argv.size(), argv.data());
            gpr::neb::OCINEBConfig config;
            config.use_mmf = true;
            config.force_tolerance = 0.05;
            config.handoff_policy = gpr::neb::detail::resolveMmfHandoffPolicy(
                selected.mmf_handoff_policy, gpr::neb::NEBMode::GP_OIE);
            gpr::neb::OCINEBController controller(config);
            controller.recordMmfHandoffForce(7.19854, true);
            const bool trigger =
                controller.shouldTrigger(0.25, true, 6, 18, true, false, 32,
                                         true, false, true, false, true);
            std::_Exit(trigger ? 0 : 2);
        }()),
        ::testing::ExitedWithCode(0), "");
}

TEST(GprnCliTest, MmfHandoffSelectionRejectsUnknownPolicies)
{
    EXPECT_EXIT(([] {
                    std::array<char*, 7> argv = {
                        const_cast<char*>("gprn"),
                        const_cast<char*>("--reactant"),
                        const_cast<char*>("r.con"),
                        const_cast<char*>("--product"),
                        const_cast<char*>("p.con"),
                        const_cast<char*>("--mmf-handoff-policy"),
                        const_cast<char*>("unrecognized"),
                    };
                    (void)parseCli(argv.size(), argv.data());
                    std::_Exit(0);
                }()),
                ::testing::ExitedWithCode(1), "--mmf-handoff-policy");
}

TEST(GprnCliTest, PairCutoffOptionsRetainAnUnboundedDefault)
{
    std::array<char*, 9> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"), const_cast<char*>("--gp-pair-cutoff"),
        const_cast<char*>("5.0"),   const_cast<char*>("--gp-pair-cutoff-width"),
        const_cast<char*>("0.8"),
    };
    const auto selected = parseCli(argv.size(), argv.data());
    EXPECT_DOUBLE_EQ(selected.gp_pair_cutoff, 5.0);
    EXPECT_DOUBLE_EQ(selected.gp_pair_cutoff_width, 0.8);
    const auto defaults = parseCli(5, argv.data());
    EXPECT_DOUBLE_EQ(defaults.gp_pair_cutoff, 0.0);
    EXPECT_DOUBLE_EQ(defaults.gp_pair_cutoff_width, 0.0);
}

TEST(GprnCliTest, EnvironmentResidualsAreSelectable)
{
    std::array<char*, 9> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--gp-environment-residuals"),
        const_cast<char*>("true"),
        const_cast<char*>("--gp-environment-residual-descriptor"),
        const_cast<char*>("ace"),
    };
    const auto defaults = parseCli(5, argv.data());
    EXPECT_FALSE(defaults.gp_environment_residuals);
    EXPECT_EQ(defaults.gp_environment_residual_descriptor, "soap");
    const auto selected = parseCli(argv.size(), argv.data());
    EXPECT_TRUE(selected.gp_environment_residuals);
    EXPECT_EQ(selected.gp_environment_residual_descriptor, "ace");
    const auto lines = cliArgLines(selected);
    EXPECT_NE(std::find(lines.begin(), lines.end(),
                        "gp_environment_residual_descriptor=ace"),
              lines.end());
    LoadedFrame frame;
    gpr::neb::GPNEBConfig config;
    applyCliToNebConfig(selected, frame, frame, config);
    EXPECT_EQ(config.environment_residual_descriptor, "ace");

    auto invalid = selected;
    invalid.gp_environment_residual_descriptor = "unknown";
    EXPECT_THROW(applyCliToNebConfig(invalid, frame, frame, config),
                 std::invalid_argument);
}

TEST(GprnCliTest, MetricKernelIsSelectable)
{
    std::array<char*, 9> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--gp-metric-kernel"),
        const_cast<char*>("soap"),
        const_cast<char*>("--gp-metric-kernel-only"),
        const_cast<char*>("true"),
    };
    const auto selected = parseCli(argv.size(), argv.data());
    EXPECT_EQ(selected.gp_metric_kernel, "soap");
    EXPECT_TRUE(selected.gp_metric_kernel_only);
    const auto defaults = parseCli(5, argv.data());
    EXPECT_EQ(defaults.gp_metric_kernel, "off");
    EXPECT_FALSE(defaults.gp_metric_kernel_only);
}

TEST(GprnCliTest, AtomicEnvironmentsAreExplicitAndRecorded)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--gp-atomic-environments"),
        const_cast<char*>("true"),
    };
    EXPECT_FALSE(parseCli(5, argv.data()).gp_atomic_environments);
    EXPECT_FALSE(gpr::neb::GPNEBConfig{}.atomic_environments);
    const auto selected = parseCli(argv.size(), argv.data());
    EXPECT_TRUE(selected.gp_atomic_environments);
    const auto provenance = cliArgLines(selected);
    EXPECT_NE(std::find(provenance.begin(), provenance.end(),
                        "gp_atomic_environments=true"),
              provenance.end());
    argv.back() = const_cast<char*>("false");
    EXPECT_FALSE(parseCli(argv.size(), argv.data()).gp_atomic_environments);
}

TEST(GprnCliTest, RelativeNeighborhoodGraphIsExplicitlyOptIn)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--relative-neighborhood-graph"),
        const_cast<char*>("true"),
    };

    const CliArgs enabled =
        parseCli(static_cast<int>(argv.size()), argv.data());
    EXPECT_TRUE(enabled.use_relative_neighborhood_graph);

    std::array<char*, 5> default_argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
    };
    const CliArgs defaults =
        parseCli(static_cast<int>(default_argv.size()), default_argv.data());
    EXPECT_FALSE(defaults.use_relative_neighborhood_graph);
}

TEST(GprnCliTest, RestrictedVarianceAcquisitionIsExplicitlyOptIn)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--restricted-variance-acquisition"),
        const_cast<char*>("true"),
    };

    const CliArgs enabled =
        parseCli(static_cast<int>(argv.size()), argv.data());
    EXPECT_TRUE(enabled.restricted_variance_acquisition);

    std::array<char*, 5> default_argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
    };
    const CliArgs defaults =
        parseCli(static_cast<int>(default_argv.size()), default_argv.data());
    EXPECT_FALSE(defaults.restricted_variance_acquisition);
}

TEST(GprnCliTest, GeodesicImagePriorIsExplicitlyOptIn)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--gp-geodesic-image-prior"),
        const_cast<char*>("true"),
    };

    const CliArgs enabled =
        parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_TRUE(enabled.use_geodesic_image_prior);

    std::array<char*, 5> default_argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
    };
    const CliArgs defaults =
        parseCli(static_cast<int>(default_argv.size()), default_argv.data());
    EXPECT_FALSE(defaults.use_geodesic_image_prior);
}

TEST(GprnCliTest, RemovedPruningOptionWarnsAndStaysDisabled)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"), const_cast<char*>("--use-prune"),
        const_cast<char*>("true"),
    };

    testing::internal::CaptureStderr();
    const CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());
    const std::string warning = testing::internal::GetCapturedStderr();

    EXPECT_FALSE(cli.use_prune);
    EXPECT_NE(warning.find("--use-prune is deprecated"), std::string::npos);
}

TEST(GprnCliTest, MaxForceAcquisitionMatchesTomlAndPython)
{
    EXPECT_EQ(parseAcquisitionType("max_force"),
              gpr::neb::AcquisitionType::MaxForce);
}

TEST(GprnCliTest, BooleanOptionsRejectUnknownValues)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),    const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),   const_cast<char*>("--product"),
        const_cast<char*>("p.con"),   const_cast<char*>("--gp-nonperiodic"),
        const_cast<char*>("perhaps"),
    };
    try {
        (void)parseCli(argv.size(), argv.data());
        FAIL() << "unknown Boolean value was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("--gp-nonperiodic"),
                  std::string::npos);
    }
}

TEST(GprnCliTest, NumericOptionsRequireACompleteNumber)
{
    auto parsed = [](const char* flag, const char* value) {
        std::array<char*, 7> argv = {
            const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
            const_cast<char*>("r.con"), const_cast<char*>("--product"),
            const_cast<char*>("p.con"), const_cast<char*>(flag),
            const_cast<char*>(value),
        };
        return parseCli(static_cast<int>(argv.size()), argv.data());
    };

    EXPECT_DOUBLE_EQ(parsed("--converged-force", "1e-2").converged_force, 0.01);
    EXPECT_DOUBLE_EQ(parsed("--converged-force", " 0.05 ").converged_force,
                     0.05);
    EXPECT_DOUBLE_EQ(parsed("--spring-constant-min", "-1").spring_constant_min,
                     -1.0);
    EXPECT_EQ(parsed("--max-iterations", "0").max_iterations, 0);
    EXPECT_DOUBLE_EQ(parsed("--gp-opt-tol", "1e-4").gp_opt_tol, 1e-4);
    EXPECT_EQ(parsed("--nimages", "+8").n_images, 8);
    EXPECT_EQ(parsed("--seed", "-1").seed, static_cast<unsigned int>(-1));
    EXPECT_EQ(parsed("--nwchem-charge", "-1").nwchem_charge, -1);

    const std::pair<const char*, const char*> rejected[] = {
        {"--converged-force", "0.05eV/A"}, {"--converged-force", "0.05 eV/A"},
        {"--converged-force", "eV/A"},     {"--gp-opt-tol", "1e-3eV"},
        {"--nimages", "8images"},          {"--max-iterations", "10steps"},
        {"--spring-constant", "5.0eV/A"},
    };
    for (const auto& [flag, bad]: rejected) {
        SCOPED_TRACE(std::string(flag) + " " + bad);
        try {
            (void)parsed(flag, bad);
            FAIL() << "trailing text was accepted";
        } catch (const std::invalid_argument& error) {
            const std::string message = error.what();
            EXPECT_NE(message.find(flag), std::string::npos);
            EXPECT_NE(message.find(bad), std::string::npos);
        }
    }
}

TEST(GprnCliTest, StablePosteriorVarianceAcceptsBareFlag)
{
    std::array<char*, 6> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--stable-posterior-variance"),
    };
    EXPECT_FALSE(parseCli(5, argv.data()).stable_posterior_variance);
    EXPECT_TRUE(parseCli(static_cast<int>(argv.size()), argv.data())
                    .stable_posterior_variance);
}

TEST(GprnCliTest, UnknownModelProfileNamesTheFlag)
{
    EXPECT_EXIT((void)parseModelProfile("typo"), ::testing::ExitedWithCode(1),
                "--gp-model-profile");
}

TEST(GprnCliTest, NegativeMaxIterationsAreRejected)
{
    EXPECT_EXIT(([] {
                    std::array<char*, 8> argv = {
                        const_cast<char*>("gprn"),
                        const_cast<char*>("--reactant"),
                        const_cast<char*>("r.con"),
                        const_cast<char*>("--product"),
                        const_cast<char*>("p.con"),
                        const_cast<char*>("--max-iterations"),
                        const_cast<char*>("-1"),
                        const_cast<char*>("--dump-cli-args"),
                    };
                    (void)parseCli(argv.size(), argv.data());
                }()),
                ::testing::ExitedWithCode(1),
                "--max-iterations must be nonnegative");
}

TEST(GprnCliTest, ZeroMaxIterationsIsAccepted)
{
    std::array<char*, 8> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"), const_cast<char*>("--max-iterations"),
        const_cast<char*>("0"),     const_cast<char*>("--dump-cli-args"),
    };
    EXPECT_EQ(parseCli(argv.size(), argv.data()).max_iterations, 0);
}

TEST(GprnCliTest, NewtonAgreementRejectsNegativeAndNonFinite)
{
    auto parsed = [](const char* value) {
        std::array<char*, 8> argv = {
            const_cast<char*>("gprn"),
            const_cast<char*>("--reactant"),
            const_cast<char*>("r.con"),
            const_cast<char*>("--product"),
            const_cast<char*>("p.con"),
            const_cast<char*>("--neb-lbfgs-newton-agreement"),
            const_cast<char*>(value),
            const_cast<char*>("--dump-cli-args"),
        };
        return parseCli(static_cast<int>(argv.size()), argv.data());
    };
    for (const char* bad: {"-1", "nan"}) {
        SCOPED_TRACE(bad);
        EXPECT_THROW(parsed(bad), std::invalid_argument);
    }
    EXPECT_DOUBLE_EQ(parsed("0").lbfgs_newton_agreement, 0.0);
    EXPECT_DOUBLE_EQ(parsed("1.25").lbfgs_newton_agreement, 1.25);
}

TEST(GprnCliTest, NewtonAgreementRoundTrip)
{
    std::array<char*, 8> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--neb-lbfgs-newton-agreement"),
        const_cast<char*>("1.25"),
        const_cast<char*>("--dump-cli-args"),
    };
    const auto cli = parseCli(static_cast<int>(argv.size()), argv.data());
    EXPECT_DOUBLE_EQ(cli.lbfgs_newton_agreement, 1.25);
    bool printed = false;
    for (const auto& line: cliArgLines(cli)) {
        if (line == "lbfgs_newton_agreement=1.25") printed = true;
    }
    EXPECT_TRUE(printed);
}

#ifndef USE_CAPNP
TEST(GprnCliTest, ConfigIsRejectedBeforeDumpWithoutCapnp)
{
    EXPECT_EXIT(([] {
                    std::array<char*, 4> argv = {
                        const_cast<char*>("gprn"),
                        const_cast<char*>("--config"),
                        const_cast<char*>("run.toml"),
                        const_cast<char*>("--dump-cli-args"),
                    };
                    (void)parseCli(argv.size(), argv.data());
                }()),
                ::testing::ExitedWithCode(1), "use_capnp=true");
}
#endif

TEST(GprnCliTest, DefaultMmfPhaseBudgetMatchesController)
{
    std::array<char*, 5> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
    };

    const CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_EQ(cli.mmf_max_phases, 0);
}

TEST(GprnCliTest, DefaultMmfInnerRelaxationIsConditionDriven)
{
    std::array<char*, 5> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
    };

    const CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_EQ(cli.mmf_max_inner_iter, 0);
}

TEST(GprnCliTest, FixedPointReparamCanBeDisabled)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--oie-fixed-point-reparam"),
        const_cast<char*>("false"),
    };

    const CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_FALSE(cli.oie_fixed_point_reparam);
}

TEST(GprnCliTest, FixedPointMeasuredStepCanBeDisabledIndependently)
{
    std::array<char*, 9> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--oie-fixed-point-measured-step"),
        const_cast<char*>("false"),
        const_cast<char*>("--oie-fixed-point-reparam"),
        const_cast<char*>("true"),
    };

    const CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_FALSE(cli.oie_fixed_point_measured_step);
    EXPECT_TRUE(cli.oie_fixed_point_reparam);
}

TEST(GprnCliTest, NwchemScfBasisOptionsAreParsed)
{
    std::array<char*, 13> argv = {
        const_cast<char*>("gprn"),   const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),  const_cast<char*>("--product"),
        const_cast<char*>("p.con"),  const_cast<char*>("--potential"),
        const_cast<char*>("nwchem"), const_cast<char*>("--nwchem-basis"),
        const_cast<char*>("6-31g"),  const_cast<char*>("--nwchem-theory"),
        const_cast<char*>("scf"),    const_cast<char*>("--nwchem-scf-type"),
        const_cast<char*>("rhf"),
    };

    const CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_EQ(cli.potential, "nwchem");
    EXPECT_EQ(cli.nwchem_basis, "6-31g");
    EXPECT_EQ(cli.nwchem_theory, "scf");
    EXPECT_EQ(cli.nwchem_scf_type, "rhf");
}

TEST(GprnCliTest, NwchemDftBenchmarkOptionsAreParsed)
{
    std::array<char*, 19> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--potential"),
        const_cast<char*>("nwchem"),
        const_cast<char*>("--nwchem-basis"),
        const_cast<char*>("def2-tzvp"),
        const_cast<char*>("--nwchem-theory"),
        const_cast<char*>("dft"),
        const_cast<char*>("--nwchem-dft-xc"),
        const_cast<char*>("hyb_gga_xc_wb97x_v"),
        const_cast<char*>("--nwchem-dft-energy-convergence"),
        const_cast<char*>("1e-6"),
        const_cast<char*>("--nwchem-charge"),
        const_cast<char*>("-1"),
        const_cast<char*>("--nwchem-multiplicity"),
        const_cast<char*>("2"),
    };

    const CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_EQ(cli.nwchem_basis, "def2-tzvp");
    EXPECT_EQ(cli.nwchem_theory, "dft");
    EXPECT_EQ(cli.nwchem_dft_xc, "hyb_gga_xc_wb97x_v");
    EXPECT_DOUBLE_EQ(cli.nwchem_dft_energy_convergence, 1e-6);
    EXPECT_EQ(cli.nwchem_charge, -1);
    EXPECT_EQ(cli.nwchem_multiplicity, 2);
}

TEST(GprnCliTest, UmaOmolOptionsAreParsed)
{
    std::array<char*, 15> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--potential"),
        const_cast<char*>("uma"),
        const_cast<char*>("--model"),
        const_cast<char*>("bench_data/uma/uma-s-1p1-omol.pt"),
        const_cast<char*>("--task-name"),
        const_cast<char*>("omol"),
        const_cast<char*>("--uma-charge"),
        const_cast<char*>("-1"),
        const_cast<char*>("--uma-spin"),
        const_cast<char*>("2"),
    };

    const CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_EQ(cli.potential, "uma");
    EXPECT_STREQ(cli.model_path, "bench_data/uma/uma-s-1p1-omol.pt");
    EXPECT_EQ(cli.task_name, "omol");
    EXPECT_EQ(cli.uma_charge, -1);
    EXPECT_EQ(cli.uma_spin, 2);
}

#ifdef GPRN_HAS_RGPOT_NWCHEM
TEST(GprnCliTest, NwchemDftBenchmarkParamsRoundTripThroughSchema)
{
    std::array<char*, 19> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--potential"),
        const_cast<char*>("nwchem"),
        const_cast<char*>("--nwchem-basis"),
        const_cast<char*>("def2-tzvp"),
        const_cast<char*>("--nwchem-theory"),
        const_cast<char*>("dft"),
        const_cast<char*>("--nwchem-dft-xc"),
        const_cast<char*>("hyb_gga_xc_wb97x_v"),
        const_cast<char*>("--nwchem-dft-energy-convergence"),
        const_cast<char*>("1e-6"),
        const_cast<char*>("--nwchem-charge"),
        const_cast<char*>("-1"),
        const_cast<char*>("--nwchem-multiplicity"),
        const_cast<char*>("2"),
    };
    const CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    ::capnp::MallocMessageBuilder message;
    auto params = message.initRoot<::NWChemParams>();
    populateNwchemParams(params, makeNwchemPotentialConfig(cli));

    auto words = ::capnp::messageToFlatArray(message);
    const kj::ArrayPtr<const ::capnp::word> serialized(words.begin(),
                                                       words.size());
    ::capnp::FlatArrayMessageReader reader(serialized);
    const auto restored = reader.getRoot<::NWChemParams>();

    EXPECT_EQ(std::string(restored.getTheory().cStr()), "dft");
    EXPECT_EQ(std::string(restored.getBasis().cStr()), "def2-tzvp");
    EXPECT_EQ(std::string(restored.getScfType().cStr()), "hyb_gga_xc_wb97x_v");
    EXPECT_EQ(restored.getCharge(), -1);
    EXPECT_EQ(restored.getMultiplicity(), 2);

    // DFT recipe is a raw inputBlocks stanza so XC + iterations + odft
    // reach libnwchemc (typed inputStanzas alone were not enough).
    const auto blocks = restored.getInputBlocks();
    ASSERT_EQ(blocks.size(), 1u);
    const std::string block(blocks[0].cStr());
    EXPECT_NE(block.find("xc hyb_gga_xc_wb97x_v"), std::string::npos);
    EXPECT_NE(block.find("iterations 200"), std::string::npos);
    EXPECT_NE(block.find("odft"), std::string::npos);
    EXPECT_NE(block.find("convergence energy"), std::string::npos);
}
#endif

TEST(GprnCliTest, OracleSurfaceTransitionInstallsFinitePathCheckpoint)
{
    gpr::neb::GPNEBConfig config;
    gpr::neb::NEBOracleSessionCheckpoint checkpoint;
    checkpoint.positions.resize(4, 6);
    checkpoint.focal_image_index = 2;
    for (Eigen::Index i = 0; i < checkpoint.positions.rows(); ++i) {
        for (Eigen::Index j = 0; j < checkpoint.positions.cols(); ++j) {
            checkpoint.positions(i, j) = static_cast<double>(10 * i + j);
        }
    }

    EXPECT_TRUE(installOracleSessionPathCheckpoint(config, checkpoint));
    EXPECT_TRUE(config.has_initial_path);
    EXPECT_TRUE(config.initial_path.isApprox(checkpoint.positions));
    EXPECT_EQ(config.oracle_transition_focal_image, 2);

    auto invalid = checkpoint;
    invalid.positions(1, 2) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(installOracleSessionPathCheckpoint(config, invalid));
    EXPECT_TRUE(config.initial_path.isApprox(checkpoint.positions));
    EXPECT_EQ(config.oracle_transition_focal_image, 2);
}

TEST(GprnCliTest, OracleSurfaceTransitionRetainsInitializedPath)
{
    gpr::neb::NEBOracleSessionCheckpoint initialized;
    initialized.positions = gpr::EigenMatrix::Zero(4, 6);
    initialized.focal_image_index = 1;

    auto optimized = initialized;
    optimized.positions.row(1).array() = 3.0;
    optimized.focal_image_index = 2;

    OracleSurfaceTransitionPath transition_path;
    EXPECT_TRUE(transition_path.observe(initialized));
    EXPECT_FALSE(transition_path.observe(optimized));

    const auto* checkpoint = transition_path.checkpoint();
    ASSERT_NE(checkpoint, nullptr);
    EXPECT_TRUE(checkpoint->positions.isApprox(initialized.positions));
    EXPECT_EQ(checkpoint->focal_image_index, -1);
}

TEST(GprnCliTest, NimagesHelpCountsIntermediates)
{
    bool found = false;
    for (const FlagDoc& doc: kFlagDocs) {
        if (std::string_view(doc.spec) != "--nimages N") continue;
        found = true;
        const std::string_view desc(doc.desc);
        EXPECT_NE(desc.find("intermediate NEB images (excluding endpoints)"),
                  std::string_view::npos);
        EXPECT_EQ(desc.find("including endpoints"), std::string_view::npos);
    }
    EXPECT_TRUE(found);
}

TEST(GprnCliTest, HelpTableDocumentsQuietVerboseAndUaProjection)
{
    bool found_ua = false;
    bool found_quiet = false;
    bool found_verbose = false;
    for (const FlagDoc& doc: kFlagDocs) {
        const std::string_view spec(doc.spec);
        if (spec.starts_with("--uncertainty-aware-projection")) found_ua = true;
        if (spec == "--quiet") found_quiet = true;
        if (spec == "--verbose") found_verbose = true;
    }
    EXPECT_TRUE(found_ua);
    EXPECT_TRUE(found_quiet);
    EXPECT_TRUE(found_verbose);
}

TEST(GprnCliTest, HelpTableContainsNoStaleUnitsFormatsOrUnsourcedNumbers)
{
    std::string help;
    for (const FlagDoc& doc: kFlagDocs) {
        help += doc.desc;
        help += '\n';
    }
    for (const char* stale:
         {"threaded BLAS", "outer iterations. Default 50", "spec-v2", "con-v2",
          "about 91%", "about five points", "112 vs 29", "112 of 136",
          "falls back to extended"}) {
        EXPECT_EQ(help.find(stale), std::string::npos) << stale;
    }
    EXPECT_NE(help.find("appended training rows. Default 50"),
              std::string::npos);
    EXPECT_NE(help.find("multi-frame readcon spec-v3"), std::string::npos);
    EXPECT_NE(help.find("Unknown values exit with an error"),
              std::string::npos);
}

TEST(GprnCliTest, KappaMaxHelpDoesNotClaimZeroDisablesCap)
{
    bool found = false;
    for (const FlagDoc& doc: kFlagDocs) {
        if (std::string_view(doc.spec) != "--kappa-max <k>") continue;
        found = true;
        const std::string_view desc(doc.desc);
        EXPECT_EQ(desc.find("0 disables the cap"), std::string_view::npos);
        EXPECT_NE(desc.find("principledKappaMaxDefault"),
                  std::string_view::npos);
        EXPECT_NE(
            desc.find("--principled-nugget false turns the nugget and cap off"),
            std::string_view::npos);
    }
    EXPECT_TRUE(found);
}

TEST(GprnCliTest, MolecularBoundaryReachesTheBandConfiguration)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"), const_cast<char*>("--gp-nonperiodic"),
        const_cast<char*>("true"),
    };
    const auto cli = parseCli(argv.size(), argv.data());
    ASSERT_TRUE(cli.gp_nonperiodic);
    EXPECT_FALSE(parseCli(5, argv.data()).gp_nonperiodic);
    LoadedFrame reactant;
    reactant.has_cell = true;
    for (const int i: {0, 4, 8})
        reactant.box[i] = 30.0;
    gpr::neb::GPNEBConfig config;
    config.cell = reactant.box;
    applyCliToNebConfig(cli, reactant, reactant, config);
    for (const double entry: config.cell)
        EXPECT_DOUBLE_EQ(entry, 0.0);
    auto periodic = cli;
    periodic.gp_nonperiodic = false;
    applyCliToNebConfig(periodic, reactant, reactant, config);
    EXPECT_DOUBLE_EQ(config.cell[0], 30.0);
}

TEST(GprnCliTest, MolecularRigidMotionPolicyRespectsThePhysicalFrame)
{
    std::array<char*, 5> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
    };
    auto cli = parseCli(argv.size(), argv.data());
    LoadedFrame molecule;
    molecule.atomic_numbers = {1, 8, 1};
    molecule.moving_atoms = {1, 1, 1};
    gpr::neb::GPNEBConfig config;
    EXPECT_FALSE(config.remove_molecular_rigid_motion);
    // The policy is opt-in: the physical frame alone does not enable it.
    applyCliToNebConfig(cli, molecule, molecule, config);
    EXPECT_FALSE(config.remove_molecular_rigid_motion);
    cli.remove_molecular_rigid_motion = true;
    applyCliToNebConfig(cli, molecule, molecule, config);
    EXPECT_TRUE(config.remove_molecular_rigid_motion);

    molecule.has_cell = true;
    for (const int axis: {0, 4, 8})
        molecule.box[axis] = 30.0;
    applyCliToNebConfig(cli, molecule, molecule, config);
    EXPECT_FALSE(config.remove_molecular_rigid_motion);
    cli.gp_nonperiodic = true;
    applyCliToNebConfig(cli, molecule, molecule, config);
    EXPECT_TRUE(config.remove_molecular_rigid_motion);

    molecule.any_fixed = true;
    molecule.moving_atoms[0] = 0;
    applyCliToNebConfig(cli, molecule, molecule, config);
    EXPECT_FALSE(config.remove_molecular_rigid_motion);
}

TEST(GprnCliTest, ChemicalTypesPreserveTheSelectedChartAndHeatComponents)
{
    std::array<char*, 11> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--gp-environment-types"),
        const_cast<char*>("environments.json"),
        const_cast<char*>("--gp-manifold-chart"),
        const_cast<char*>("true"),
        const_cast<char*>("--gp-geodesic-prior"),
        const_cast<char*>("true"),
    };
    const auto cli = parseCli(argv.size(), argv.data());
    ASSERT_STREQ(cli.gp_environment_types, "environments.json");
    ASSERT_TRUE(cli.gp_manifold_chart);
    ASSERT_TRUE(cli.gp_geodesic_prior);
    LoadedFrame reactant;
    gpr::neb::GPNEBConfig config;
    applyCliToNebConfig(cli, reactant, reactant, config);
    EXPECT_TRUE(config.attach_manifold_chart);
    EXPECT_TRUE(config.use_geodesic_prior);
}

TEST(GprnCliTest, InitialLogMoveIsSelectableAndReachesTheConfig)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"), const_cast<char*>("--gp-initial-log-move"),
        const_cast<char*>("0.25"),
    };
    const auto defaults = parseCli(5, argv.data());
    EXPECT_DOUBLE_EQ(defaults.gp_initial_log_move, 1.0);
    const auto selected = parseCli(argv.size(), argv.data());
    EXPECT_DOUBLE_EQ(selected.gp_initial_log_move, 0.25);
    LoadedFrame reactant;
    gpr::neb::GPNEBConfig config;
    applyCliToNebConfig(selected, reactant, reactant, config);
    EXPECT_DOUBLE_EQ(config.rgmin_initial_log_move, 0.25);
    EXPECT_TRUE(config.rgmin_initial_log_move_whole_session);
}

TEST(GprnCliTest, InitialLogMoveScopeSelectsTheFirstStepOnly)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--gp-initial-log-move-scope"),
        const_cast<char*>("first-step"),
    };
    EXPECT_TRUE(parseCli(5, argv.data()).gp_initial_log_move_session);
    LoadedFrame reactant;
    gpr::neb::GPNEBConfig config;
    applyCliToNebConfig(parseCli(argv.size(), argv.data()), reactant, reactant,
                        config);
    EXPECT_FALSE(config.rgmin_initial_log_move_whole_session);
}

TEST(GprnCliTest, KappaDimerSwitchingLengthIsSelectable)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"), const_cast<char*>("--dimer-kappa-beta"),
        const_cast<char*>("5.0"),
    };
    EXPECT_DOUBLE_EQ(parseCli(argv.size(), argv.data()).dimer_kappa_beta, 5.0);
    EXPECT_DOUBLE_EQ(parseCli(5, argv.data()).dimer_kappa_beta, 0.0);
}

#ifdef GPR_LINALG_SCALAPACK
TEST(GprnCliTest, NativeEntryPreservesBorrowedMpi)
{
    gpr::linalg::DistributedState::instance().initialize();
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--dump-cli-args"),
        nullptr,
    };
    ASSERT_EQ(gprn_main_for_test(argv.size() - 1, argv.data()), 0);
    int finalized = 0;
    ASSERT_EQ(MPI_Finalized(&finalized), MPI_SUCCESS);
    ASSERT_EQ(finalized, 0);
    int size = 0;
    ASSERT_EQ(MPI_Comm_size(MPI_COMM_WORLD, &size), MPI_SUCCESS);
    EXPECT_GE(size, 1);
}
#endif

namespace {

CliArgs parseConfigArgs(std::vector<std::string> arguments)
{
    std::vector<char*> argv;
    for (auto& argument: arguments)
        argv.push_back(argument.data());
    return parseCli(static_cast<int>(argv.size()), argv.data());
}

}  // namespace

#ifdef USE_CAPNP
#include <capnp/serialize.h>

namespace {

struct NebConfigFixture {
    std::filesystem::path directory;

    NebConfigFixture()
    {
        char pattern[] = "/tmp/gprn-config-XXXXXX";
        const char* created = mkdtemp(pattern);
        if (!created)
            throw std::runtime_error("could not create config fixture");
        directory = created;
    }

    ~NebConfigFixture()
    {
        std::filesystem::remove_all(directory);
    }

    std::string write(const char* name, const std::string& contents) const
    {
        const auto path = (directory / name).string();
        std::ofstream output(path, std::ios::binary);
        output << contents;
        if (!output) throw std::runtime_error("could not write config fixture");
        return path;
    }
};

}  // namespace

TEST(GprnCliTest, TomlBaselineYieldsToExplicitFlagsInEitherOrder)
{
    NebConfigFixture fixture;
    const auto path = fixture.write("run.toml", R"toml(
[run]
reactant = "file-r.con"
product = "file-p.con"
output = "file-result.h5"
[band]
nimages = 13
converged_force = 0.125
spring_constant = 7.25
[band.mmf]
use_mmf = true
max_steps = 19
rg_minmode_dimer = true
[gp]
hyperparameter_objective = "local-loo"
max_iter = 27
gp_sigma2 = 0.0
tol_func = 0.006
tol_sol = 0.007
)toml");
    const auto baseline = parseConfigArgs({"gprn", "--config", path});
    EXPECT_STREQ(baseline.reactant_file, "file-r.con");
    EXPECT_STREQ(baseline.product_file, "file-p.con");
    EXPECT_STREQ(baseline.output, "file-result.h5");
    EXPECT_EQ(baseline.n_images, 13);
    EXPECT_DOUBLE_EQ(baseline.converged_force, 0.125);
    EXPECT_DOUBLE_EQ(baseline.spring_constant, 7.25);
    EXPECT_EQ(baseline.mmf_max_steps, 19);
    EXPECT_TRUE(baseline.rg_minmode_dimer);
    EXPECT_STREQ(baseline.hyperparameter_objective, "local_loo");

    const std::vector<std::string> flags = {
        "--nimages",       "5",         "--converged-force", "0.025",
        "--reactant",      "cli-r.con", "--gp-opt-tol",      "0.0004",
        "--mmf-max-steps", "3"};
    for (const bool config_first: {false, true}) {
        SCOPED_TRACE(config_first);
        std::vector<std::string> arguments = {"gprn"};
        if (config_first) arguments.insert(arguments.end(), {"--config", path});
        arguments.insert(arguments.end(), flags.begin(), flags.end());
        if (!config_first)
            arguments.insert(arguments.end(), {"--config", path});
        const auto cli = parseConfigArgs(arguments);
        EXPECT_STREQ(cli.reactant_file, "cli-r.con");
        EXPECT_STREQ(cli.product_file, "file-p.con");
        EXPECT_EQ(cli.n_images, 5);
        EXPECT_DOUBLE_EQ(cli.converged_force, 0.025);
        EXPECT_DOUBLE_EQ(cli.spring_constant, 7.25);
        EXPECT_EQ(cli.mmf_max_steps, 3);
        gpr::InputParameters parameters;
        parameters.gp_sigma2.value = 0.125;
        parameters.jitter_sigma2.value = 0.25;
        cli.gp_initialization.apply(parameters);
        EXPECT_DOUBLE_EQ(parameters.gp_sigma2.value, 0.0);
        EXPECT_DOUBLE_EQ(parameters.jitter_sigma2.value, 0.25);
        EXPECT_EQ(parameters.max_iter.value, 27);
        EXPECT_DOUBLE_EQ(parameters.tolerance_func.value, 0.0004);
        EXPECT_DOUBLE_EQ(parameters.tolerance_sol.value, 0.0004);
    }
}

TEST(GprnCliTest, BinaryConfigKeepsRunSetupOnTheCommandLine)
{
    NebConfigFixture fixture;
    const auto source_path =
        fixture.write("source.toml",
                      "[run]\nreactant = 'file-r.con'\nproduct = 'file-p.con'\n"
                      "[band]\nnimages = 11\nspring_constant = 7.25\n");
    gpr::io::UnifiedConfigMessage source_message(source_path);
    capnp::MallocMessageBuilder copy;
    copy.setRoot(source_message.reader());
    const auto words = capnp::messageToFlatArray(copy);
    const auto bytes = words.asBytes();
    const auto binary_path = fixture.write(
        "params.bin", std::string(reinterpret_cast<const char*>(bytes.begin()),
                                  bytes.size()));
    const auto cli =
        parseConfigArgs({"gprn", "--reactant", "cli-r.con", "--product",
                         "cli-p.con", "--nimages", "4", "--spring-constant",
                         "2.0", "--config=" + binary_path});
    EXPECT_FALSE(cli.config_is_toml);
    EXPECT_EQ(cli.n_images, 4);
    EXPECT_DOUBLE_EQ(cli.spring_constant, 2.0);
    EXPECT_STREQ(cli.reactant_file, "cli-r.con");
    EXPECT_STREQ(cli.product_file, "cli-p.con");
    gpr::neb::GPNEBConfig config;
    config.spring_constant = cli.spring_constant;
    gpr::io::loadNebConfigFromCapnp(cli.config_file, config);
    EXPECT_DOUBLE_EQ(config.spring_constant, 7.25);
}

TEST(GprnCliTest, RepeatedTomlParsesKeepConfigurationStrings)
{
    NebConfigFixture fixture;
    const auto first_path = fixture.write(
        "first.TOML",
        "[run]\nreactant = 'input-a.con'\nproduct = 'output-a.con'\n");
    const auto first = parseConfigArgs({"gprn", "--config=" + first_path});
    EXPECT_TRUE(first.config_is_toml);
    EXPECT_STREQ(first.reactant_file, "input-a.con");
    const auto second_path = fixture.write(
        "second.toml",
        "[run]\nreactant = 'input-b.con'\nproduct = 'output-b.con'\n");
    const auto second = parseConfigArgs({"gprn", "--config", second_path});
    EXPECT_STREQ(second.reactant_file, "input-b.con");
    EXPECT_STREQ(first.reactant_file, "input-a.con");
    EXPECT_STREQ(first.product_file, "output-a.con");
}

TEST(GprnCliTest, FrozenSelectionControlsReachLoadedEnvironmentAndFitParameters)
{
    NebConfigFixture fixture;
    const auto geometry =
        fixture.write("substrate.con",
                      "Local substrate\n0\n10 10 10\n90 90 90\n0 0\n0 0 0\n"
                      "1\n4\n195.084\nPt\nCoordinates of Component 1\n"
                      "0.1 0 0 0 0\n9.9 0 0 1 1\n1 0 0 1 2\n5 0 0 1 3\n");
    for (const std::string policy:
         {"--radius-only", "--evict-frozen", "--nn-frozen"}) {
        SCOPED_TRACE(policy);
        std::vector<std::string> args = {
            "gprn",      "--reactant", geometry,
            "--product", geometry,     "--gp-frozen-activation-distance",
            "0.4",       policy};
        if (policy == "--nn-frozen") args.push_back("2");
        const auto cli = parseConfigArgs(args);
        auto setup = makeGpSetup(cli.reactant_file, nullptr, false, 64, 0,
                                 false, false, false, 1e-3, 0, nullptr, false,
                                 false, {}, cli.gp_frozen_activation_distance,
                                 cli.nn_frozen, cli.nn_auto, cli.evict_frozen);
        gpr::InputParameters parameters;
        gpr::AtomsConfiguration atoms;
        setup(parameters, atoms);
        EXPECT_DOUBLE_EQ(parameters.actdist_fro.value, 0.4);
        EXPECT_EQ(parameters.nn_frozen.value, cli.nn_frozen);
        EXPECT_EQ(parameters.nn_auto.value, cli.nn_auto);
        EXPECT_EQ(parameters.evict_frozen.value, cli.evict_frozen);
        EXPECT_EQ(atoms.nn_frozen, cli.nn_frozen);
        EXPECT_EQ(atoms.evict_frozen, cli.evict_frozen);
        ASSERT_EQ(atoms.atoms_froz_active.type.size(),
                  policy == "--nn-frozen" ? 2 : 1);
        EXPECT_DOUBLE_EQ(atoms.atoms_froz_active.positions(0, 0), 9.9);
    }
}

TEST(GprnCliTest, EmptyGpTableKeepsClassicProfileOptimizerDefaults)
{
    NebConfigFixture fixture;
    const auto path = fixture.write(
        "empty.toml", "[run]\nreactant = 'r.con'\nproduct = 'p.con'\n[gp]\n");
    const auto cli = parseConfigArgs(
        {"gprn", "--config", path, "--gp-model-profile", "gprd_zbl"});
    EXPECT_EQ(cli.hyperparameter_mode, nullptr);
    EXPECT_EQ(cli.hyperparameter_objective, nullptr);
    LoadedFrame frame;
    gpr::neb::GPNEBConfig config;
    applyCliToNebConfig(cli, frame, frame, config);
    EXPECT_EQ(config.hyperparameter_mode,
              gpr::HyperparameterOptimizationMode::SCG);
    EXPECT_FALSE(config.hyperparameter_objective_explicit);
    EXPECT_EQ(config.max_inner_iter_gp, 0);
    EXPECT_DOUBLE_EQ(config.spring_constant, 5.0);
    EXPECT_TRUE(config.principled_nugget);
    EXPECT_TRUE(config.use_ls_prior);
}

TEST(GprnCliTest, ExplicitDefaultFileChoicesOverrideTheClassicProfile)
{
    NebConfigFixture fixture;
    const auto path =
        fixture.write("selected.toml",
                      "[run]\nreactant = 'r.con'\nproduct = 'p.con'\n"
                      "[gp]\nhyperparameter_mode = 'inla'\n"
                      "hyperparameter_objective = 'nlml'\n");
    const auto cli = parseConfigArgs(
        {"gprn", "--config", path, "--gp-model-profile", "gprd_zbl"});
    LoadedFrame frame;
    gpr::neb::GPNEBConfig config;
    applyCliToNebConfig(cli, frame, frame, config);
    EXPECT_EQ(config.hyperparameter_mode,
              gpr::HyperparameterOptimizationMode::INLA);
    EXPECT_EQ(config.hyperparameter_objective,
              gpr::HyperparameterObjectiveMode::NLML);
    EXPECT_TRUE(config.hyperparameter_objective_explicit);
}

TEST(GprnCliTest, ExplicitFileGpValuesReachTheInitializationCallback)
{
    NebConfigFixture fixture;
    const auto geometry =
        fixture.write("pos.con",
                      "Configured GP\n0\n30 30 30\n90 90 90\n0 0\n0 0 0\n"
                      "2\n1 2\n12.011 1.008\nC\nCoordinates of Component 1\n"
                      "0 0 0 0 0\nH\nCoordinates of Component 2\n"
                      "1.3 0 0 0 1\n-1.5 0 0 0 2\n");
    const auto path =
        fixture.write("initialization.toml",
                      "[gp]\ngp_sigma2 = 0.0\nnoise_sigma2 = 0.002\n"
                      "max_iter = 17\ntol_func = 0.0006\n");
    const auto cli = parseConfigArgs({"gprn", "--reactant", geometry,
                                      "--product", geometry, "--config", path});
    auto setup = makeGpSetup(
        cli.reactant_file, nullptr, cli.use_prune, cli.scalapack_block_size,
        cli.scalapack_nprow, cli.profile_predict_mean, cli.profile_energy_split,
        cli.profile_gradient_split, cli.gp_opt_tol, cli.gp_report_level,
        nullptr, false, false,
        [overrides = cli.gp_initialization](auto& parameters) {
            overrides.apply(parameters);
        });
    gpr::InputParameters parameters;
    gpr::AtomsConfiguration atoms;
    setup(parameters, atoms);
    EXPECT_DOUBLE_EQ(parameters.gp_sigma2.value, 0.0);
    EXPECT_DOUBLE_EQ(parameters.sigma2.value, 0.002);
    EXPECT_DOUBLE_EQ(parameters.jitter_sigma2.value, 1e-4);
    EXPECT_EQ(parameters.max_iter.value, 17);
    EXPECT_DOUBLE_EQ(parameters.tolerance_func.value, 0.0006);
    EXPECT_DOUBLE_EQ(parameters.tolerance_sol.value, 1e-3);
    EXPECT_EQ(atoms.positions.cols(), 9);
}
#endif

TEST(GprnCliTest, UnsetHyperparameterModeIsRgminLbfgs)
{
    // An omitted --hyperparameter-mode on the extended profile must not
    // select INLA. That Newton Hessian is the stall on the larger cells.
    // The omission is rgmin L-BFGS.
    std::array<char*, 5> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
    };
    const auto cli = parseCli(argv.size(), argv.data());
    EXPECT_EQ(cli.hyperparameter_mode, nullptr);
    EXPECT_EQ(cli.model_profile, "extended");
    LoadedFrame frame;
    gpr::neb::GPNEBConfig config;
    applyCliToNebConfig(cli, frame, frame, config);
    EXPECT_EQ(config.hyperparameter_mode,
              gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    EXPECT_TRUE(config.rgmin_method_set);
    EXPECT_EQ(config.rgmin_method, RGMIN_LBFGS);
}

// An exception that escapes the driver (here the refusal of parallel kernel
// blocks next to threaded dense algebra) ends the process with its message
// and exit status 1. Without the handler std::terminate aborts with SIGABRT.
TEST(GprnCliTest, EscapingExceptionExitsWithItsMessage)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    // argv ends in a null pointer, as the C runtime passes it; MPI_Init
    // reads up to it.
    std::array<char*, 10> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"), const_cast<char*>("--kernel-threads"),
        const_cast<char*>("2"),     const_cast<char*>("--linalg-threads"),
        const_cast<char*>("2"),     nullptr,
    };
    EXPECT_EXIT(
        std::exit(
            gprn_main_for_test(static_cast<int>(argv.size()) - 1, argv.data())),
        ::testing::ExitedWithCode(1),
        "gprn: error: parallel kernel blocks require --linalg-threads 1");
}

namespace {

std::map<std::string, std::vector<std::string>> canonicalArgvSections()
{
    std::ifstream input("bench/uma/canonical_argv");
    EXPECT_TRUE(input) << "bench/uma/canonical_argv";
    std::map<std::string, std::vector<std::string>> sections;
    std::string section = "shared";
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (line == "@set") {
            std::getline(input, section);
            continue;
        }
        std::istringstream words(line);
        std::string word;
        while (words >> word)
            sections[section].push_back(word);
    }
    return sections;
}

std::string flagValue(const std::vector<std::string>& tokens,
                      const std::string& name)
{
    for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
        if (tokens[i] == name) return tokens[i + 1];
    }
    return {};
}

}  // namespace

TEST(GprnCliTest, AnnealStageIsCompiledByDefault)
{
#ifdef USE_ANNEAL
    SUCCEED();
#else
    FAIL() << "auto use_anneal follows use_rgmin; this build has rgmin";
#endif
}

TEST(GprnCliTest, IrcCertificateIsOnUnlessSkipped)
{
    std::array<char*, 5> defaults = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
    };
    EXPECT_TRUE(parseCli(static_cast<int>(defaults.size()), defaults.data())
                    .irc_certificate);

    std::array<char*, 7> off = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"), const_cast<char*>("--irc-certificate"),
        const_cast<char*>("off"),
    };
    EXPECT_FALSE(
        parseCli(static_cast<int>(off.size()), off.data()).irc_certificate);

    off.back() = const_cast<char*>("on");
    EXPECT_TRUE(
        parseCli(static_cast<int>(off.size()), off.data()).irc_certificate);
}

TEST(GprnCliTest, IrcSaddleHessianDefaultsToMeasured)
{
    std::array<char*, 5> defaults = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
    };
    EXPECT_EQ(parseCli(static_cast<int>(defaults.size()), defaults.data())
                  .irc_saddle_hessian,
              "measured");

    std::array<char*, 7> chosen = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"), const_cast<char*>("--irc-saddle-hessian"),
        const_cast<char*>("model"),
    };
    EXPECT_EQ(parseCli(static_cast<int>(chosen.size()), chosen.data())
                  .irc_saddle_hessian,
              "model");
    chosen.back() = const_cast<char*>("measured");
    EXPECT_EQ(parseCli(static_cast<int>(chosen.size()), chosen.data())
                  .irc_saddle_hessian,
              "measured");
    chosen.back() = const_cast<char*>("surrogate");
    EXPECT_THROW(parseCli(static_cast<int>(chosen.size()), chosen.data()),
                 std::invalid_argument);
}

TEST(GprnCliTest, CanonicalArgvIsThePublicationBand)
{
    const auto sections = canonicalArgvSections();
    ASSERT_TRUE(sections.count("shared"));
    ASSERT_TRUE(sections.count("baker"));
    ASSERT_TRUE(sections.count("birkholz"));
    const auto& shared = sections.at("shared");
    EXPECT_EQ(flagValue(shared, "--nebmode"), "gp_oie");
    EXPECT_EQ(flagValue(shared, "--nimages"), "18");
    EXPECT_EQ(flagValue(shared, "--hyperparameter-mode"), "rgmin:lbfgs");
    EXPECT_EQ(flagValue(shared, "--neb-band-engine"), "rg-lbfgs");
    EXPECT_EQ(flagValue(shared, "--seed"), "42");
    EXPECT_EQ(flagValue(shared, "--gp-hssvd"), "false");
    EXPECT_EQ(flagValue(shared, "--gp-adaptive-prune-max"), "128");
    EXPECT_TRUE(flagValue(shared, "--linalg-mode").empty());
    EXPECT_EQ(flagValue(shared, "--linalg-threads"), "1");
    EXPECT_EQ(flagValue(shared, "--kernel-threads"), "1");
    EXPECT_EQ(flagValue(shared, "--gp-observation-archive"), "off");
    EXPECT_EQ(flagValue(shared, "--max-wall-seconds"), "600");
    EXPECT_EQ(flagValue(shared, "--converged-force"), "0.0514221");
    EXPECT_EQ(flagValue(sections.at("baker"), "--max-iterations"), "1000");
    EXPECT_EQ(flagValue(sections.at("baker"), "--band-refinements"), "1");
    EXPECT_EQ(flagValue(sections.at("birkholz"), "--max-iterations"), "200");
    EXPECT_EQ(flagValue(sections.at("birkholz"), "--gp-anneal-stage"), "true");
    EXPECT_EQ(flagValue(sections.at("birkholz"), "--band-refinements"), "0");

    auto parse_set = [&](const std::string& set_name) {
        std::vector<std::string> arguments = {"gprn", "--reactant", "r.con",
                                              "--product", "p.con"};
        arguments.insert(arguments.end(), shared.begin(), shared.end());
        const auto& extra = sections.at(set_name);
        arguments.insert(arguments.end(), extra.begin(), extra.end());
        return parseConfigArgs(arguments);
    };
    const CliArgs baker = parse_set("baker");
    const CliArgs birkholz = parse_set("birkholz");
    EXPECT_EQ(baker.n_images, 18);
    EXPECT_STREQ(baker.hyperparameter_mode, "rgmin:lbfgs");
    EXPECT_EQ(baker.band_engine, "rg-lbfgs");
    EXPECT_EQ(baker.seed, 42);
    EXPECT_FALSE(baker.use_hssvd_solver);
    EXPECT_EQ(baker.gp_adaptive_prune_max, 128);
    EXPECT_EQ(baker.linalg_threads, 1);
    EXPECT_EQ(baker.kernel_threads, 1);
    EXPECT_EQ(baker.gp_observation_archive, "off");
    EXPECT_DOUBLE_EQ(baker.max_wall_seconds, 600.0);
    EXPECT_DOUBLE_EQ(baker.converged_force, 0.0514221);
    EXPECT_EQ(baker.max_iterations, 1000);
    EXPECT_EQ(birkholz.max_iterations, 200);
    EXPECT_TRUE(birkholz.gp_anneal_stage);
    EXPECT_FALSE(baker.gp_anneal_stage);
    EXPECT_TRUE(baker.irc_certificate);
    EXPECT_TRUE(birkholz.irc_certificate);

    LoadedFrame frame;
    gpr::neb::GPNEBConfig config;
    applyCliToNebConfig(baker, frame, frame, config);
    EXPECT_EQ(config.hyperparameter_mode,
              gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    EXPECT_EQ(config.rgmin_method, RGMIN_LBFGS);
    EXPECT_EQ(config.band_engine,
              gpr::neb::GPNEBConfig::BandEngineKind::RgLbfgs);
    EXPECT_FALSE(config.use_hssvd_solver);
    EXPECT_EQ(config.adaptive_prune_max_observations, 128);
}

TEST(GprnCliTest, RgminAliasReachesTheNebConfig)
{
    auto cliFor = [](const char* mode) {
        std::array<char*, 7> argv = {
            const_cast<char*>("gprn"),
            const_cast<char*>("--reactant"),
            const_cast<char*>("r.con"),
            const_cast<char*>("--product"),
            const_cast<char*>("p.con"),
            const_cast<char*>("--hyperparameter-mode"),
            const_cast<char*>(mode),
        };
        return parseCli(static_cast<int>(argv.size()), argv.data());
    };
    LoadedFrame frame;
    gpr::neb::GPNEBConfig admitted;
    applyCliToNebConfig(cliFor("rgmin:sd"), frame, frame, admitted);
    EXPECT_EQ(admitted.hyperparameter_mode,
              gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    EXPECT_TRUE(admitted.rgmin_method_set);
    EXPECT_EQ(admitted.rgmin_method, RGMIN_STEEPEST);

    gpr::neb::GPNEBConfig refused;
    EXPECT_THROW(
        applyCliToNebConfig(cliFor("rgmin:newton"), frame, frame, refused),
        std::runtime_error);
    EXPECT_FALSE(refused.rgmin_method_set);
}

TEST(GprnCliTest, RejectsRigidNullDeflationWithDefaultPrincipledNugget)
{
    // Enabling --gp-rigid-null-deflation without disabling --principled-nugget
    // must fail loudly rather than silently turning deflation off.
    EXPECT_THROW(
        parseConfigArgs({"gprn", "--reactant", "r.con", "--product", "p.con",
                         "--gp-rigid-null-deflation", "true"}),
        std::invalid_argument);

    // Explicit --principled-nugget false allows rigid-null deflation (except
    // on ScaLAPACK where rigid-null deflation is unsupported).
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_THROW(parseConfigArgs({"gprn", "--reactant", "r.con", "--product",
                                  "p.con", "--gp-rigid-null-deflation", "true",
                                  "--principled-nugget", "false"}),
                 std::invalid_argument);
#else
    const auto ok_cli = parseConfigArgs(
        {"gprn", "--reactant", "r.con", "--product", "p.con",
         "--gp-rigid-null-deflation", "true", "--principled-nugget", "false"});
    EXPECT_TRUE(ok_cli.use_rigid_null_deflation);
    EXPECT_FALSE(ok_cli.principled_nugget);
#endif
}

#ifdef USE_CAPNP
TEST(GprnCliTest, TomlRigidNullDeflationRejectsCliPrincipledNugget)
{
    NebConfigFixture fixture;
    // Valid TOML overridden on the CLI back to principled-nugget=true fails.
    const auto toml_path = fixture.write(
        "deflated.toml",
        "[run]\nreactant = 'r.con'\nproduct = 'p.con'\n"
        "[gp]\nuse_rigid_null_deflation = true\nprincipled_nugget = false\n");
    EXPECT_THROW(parseConfigArgs({"gprn", "--config", toml_path,
                                  "--principled-nugget", "true"}),
                 std::invalid_argument);
}

TEST(GprnCliTest, TomlAndCliRigidNullDeflationOverridePrecedence)
{
    NebConfigFixture fixture;

    // Direction 1: TOML turns rigid-null deflation on (leaving
    // principled_nugget at its default true or explicitly true), and CLI turns
    // --principled-nugget false -> ACCEPTED after CLI overrides are merged.
    const auto toml_deflation_on = fixture.write(
        "deflation_on.toml",
        "[run]\nreactant = 'r.con'\nproduct = 'p.con'\n"
        "[gp]\nuse_rigid_null_deflation = true\nprincipled_nugget = true\n");
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_THROW(parseConfigArgs({"gprn", "--config", toml_deflation_on,
                                  "--principled-nugget", "false"}),
                 std::invalid_argument);
#else
    const auto accepted =
        parseConfigArgs({"gprn", "--config", toml_deflation_on,
                         "--principled-nugget", "false"});
    EXPECT_TRUE(accepted.use_rigid_null_deflation);
    EXPECT_FALSE(accepted.principled_nugget);
#endif

    // Without the CLI override, the merged configuration is still rejected.
    EXPECT_THROW(parseConfigArgs({"gprn", "--config", toml_deflation_on}),
                 std::invalid_argument);

    // Direction 2: TOML turns principled_nugget on, and CLI turns
    // --gp-rigid-null-deflation true -> REJECTED.
    const auto toml_nugget_on =
        fixture.write("nugget_on.toml",
                      "[run]\nreactant = 'r.con'\nproduct = 'p.con'\n"
                      "[gp]\nprincipled_nugget = true\n");
    EXPECT_THROW(parseConfigArgs({"gprn", "--config", toml_nugget_on,
                                  "--gp-rigid-null-deflation", "true"}),
                 std::invalid_argument);
}
#endif

TEST(GprnCliTest, NoCiteFlagIsParsedReportedAndSuppressesCitations)
{
    std::array<char*, 6> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"), const_cast<char*>("--no-cite"),
    };
    const auto default_cli = parseCli(5, argv.data());
    EXPECT_FALSE(default_cli.no_cite);

    const auto silent_cli = parseCli(6, argv.data());
    EXPECT_TRUE(silent_cli.no_cite);

    const auto lines = cliArgLines(silent_cli);
    EXPECT_NE(std::find(lines.begin(), lines.end(), "no_cite=true"),
              lines.end());

    // Ensure the flag appears in gprn --help output.
    bool documented = false;
    for (const FlagDoc& doc: kFlagDocs) {
        if (std::string_view(doc.spec) == "--no-cite") {
            documented = true;
            break;
        }
    }
    EXPECT_TRUE(documented);

    // Ensure the suppression contract matches gpr::cite::emit_citations.
    gpr::cite::please_cite(gpr::cite::CiteKey::CiNeb);
    std::ostringstream suppressed;
    gpr::cite::emit_citations(suppressed, {}, silent_cli.no_cite);
    EXPECT_TRUE(suppressed.str().empty());

    // When neither --no-cite nor suppression env vars are set, citations emit.
    if (!gpr::cite::Registry::is_suppressed(false)) {
        std::ostringstream emitted;
        gpr::cite::emit_citations(emitted, {}, default_cli.no_cite);
        EXPECT_NE(emitted.str().find("--no-cite"), std::string::npos);
        EXPECT_NE(emitted.str().find("GPRIDGE_NO_CITE=1"), std::string::npos);
    }
}

TEST(GprnCliTest, RecordsLocalFitScheduleAndSmallOracleThresholds)
{
    std::array<char*, 9> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--gp-local-window"),
        const_cast<char*>("12"),
        const_cast<char*>("--gp-local-refit-every"),
        const_cast<char*>("6"),
    };
    auto cli = parseCli(argv.size(), argv.data());
    cli.cp2k_eps_scf = 2.75e-11;
    const auto fields = resolvedCliFields(cli, false);
    const auto field = [&](const char* name) {
        return std::find_if(fields.begin(), fields.end(),
                            [&](const auto& item) { return item.key == name; });
    };
    const auto window = field("gp_local_window");
    const auto cadence = field("gp_local_refit_every");
    const auto threshold = field("cp2k_eps_scf");
    ASSERT_NE(window, fields.end());
    ASSERT_NE(cadence, fields.end());
    ASSERT_NE(threshold, fields.end());
    EXPECT_EQ(window->value, "12");
    EXPECT_EQ(window->origin, "cli");
    EXPECT_EQ(cadence->value, "6");
    EXPECT_EQ(cadence->origin, "cli");
    EXPECT_EQ(std::stod(threshold->value), cli.cp2k_eps_scf);
}

TEST(GprnCliTest, ResolvedFieldsNameTheStageThatSetEachValue)
{
    std::array<char*, 12> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--seed"),
        const_cast<char*>("7"),
        const_cast<char*>("--gp-model-profile"),
        const_cast<char*>("gprd_zbl"),
        const_cast<char*>("--gp-prior-mean-potential"),
        const_cast<char*>("morse"),
        nullptr,
    };
    const CliArgs cli = parseCli(11, argv.data());
    const auto fields = resolvedCliFields(cli, false);
    const auto find = [&](const char* key) -> const gpr::cli::ResolvedField* {
        for (const auto& field: fields)
            if (field.key == key) return &field;
        return nullptr;
    };
    const auto* seed = find("seed");
    ASSERT_NE(seed, nullptr);
    EXPECT_EQ(seed->value, "7");
    EXPECT_EQ(seed->origin, "cli");
    const auto* profile = find("model_profile");
    ASSERT_NE(profile, nullptr);
    EXPECT_EQ(profile->value, "gprd_zbl");
    EXPECT_EQ(profile->origin, "profile");
    const auto* prior = find("gp_prior_mean_potential");
    ASSERT_NE(prior, nullptr);
    EXPECT_EQ(prior->value, "morse");
    EXPECT_EQ(prior->origin, "cli");
    const auto* images = find("n_images");
    ASSERT_NE(images, nullptr);
    EXPECT_EQ(images->origin, "default");

    const auto replay = resolvedCliFields(cli, true);
    for (const auto& field: replay)
        EXPECT_EQ(field.origin, "params");
}
