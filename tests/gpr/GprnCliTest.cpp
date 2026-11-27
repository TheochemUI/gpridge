#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#define main gprn_main_for_test
#include "../../main_neb.cpp"
#undef main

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

TEST(GprnCliTest, AllMovingBandHasNoFrozenContacts)
{
    Eigen::VectorXd positions(6);
    positions << 0, 0, 0, 1, 0, 0;
    for (const std::vector<int> moving: {std::vector<int>{}, {0, 1}}) {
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
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--gp-environment-residuals"),
        const_cast<char*>("true"),
    };
    const auto selected = parseCli(argv.size(), argv.data());
    EXPECT_TRUE(selected.gp_environment_residuals);
    EXPECT_FALSE(parseCli(5, argv.data()).gp_environment_residuals);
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
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--gp-nonperiodic"),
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

TEST(GprnCliTest, LinalgThreadsRejectsZeroAndNegative)
{
    auto parsed = [](const char* value) {
        std::array<char*, 8> argv = {
            const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
            const_cast<char*>("r.con"), const_cast<char*>("--product"),
            const_cast<char*>("p.con"), const_cast<char*>("--linalg-threads"),
            const_cast<char*>(value),   const_cast<char*>("--dump-cli-args"),
        };
        return parseCli(static_cast<int>(argv.size()), argv.data());
    };
    for (const char* bad: {"0", "-1"}) {
        SCOPED_TRACE(bad);
        try {
            parsed(bad);
            FAIL() << bad;
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(error.what(), "linalg.threads must be at least 1");
        }
    }
    EXPECT_EQ(parsed("1").linalg_threads, 1);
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
         {"threaded BLAS", "outer iterations. Default 50", "spec-v2",
          "con-v2", "about 91%", "about five points", "112 vs 29",
          "112 of 136", "falls back to extended"}) {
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
#ifdef USE_READCON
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
#endif
}

#ifdef USE_READCON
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
#endif

#ifdef USE_READCON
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
#endif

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

    // The binary form of a TOML file, as --print-resolved-config writes it.
    std::string writeBinary(const char* name,
                            const std::string& toml_path) const
    {
        gpr::io::UnifiedConfigMessage source(toml_path);
        capnp::MallocMessageBuilder copy;
        copy.setRoot(source.reader());
        const auto words = capnp::messageToFlatArray(copy);
        const auto bytes = words.asBytes();
        return write(name,
                     std::string(reinterpret_cast<const char*>(bytes.begin()),
                                 bytes.size()));
    }
};

std::string runGprnCapturingStdout(std::vector<std::string> arguments,
                                   int expected_status = 0)
{
    std::vector<char*> argv;
    for (auto& argument: arguments)
        argv.push_back(argument.data());
    argv.push_back(nullptr);
    testing::internal::CaptureStdout();
    const int status =
        gprn_main_for_test(static_cast<int>(arguments.size()), argv.data());
    std::string output = testing::internal::GetCapturedStdout();
    EXPECT_EQ(status, expected_status);
    return output;
}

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

TEST(GprnCliTest, PrintResolvedConfigRoundTripsThroughBinaryConfig)
{
    NebConfigFixture fixture;
    const auto source_path = fixture.write(
        "run.toml",
        "[run]\nreactant = 'file-r.con'\nproduct = 'file-p.con'\n"
        "[band]\nmode = 'gp_oie'\nnimages = 17\nspring_constant = 7.25\n");
    const auto dump_path = fixture.write("resolved.bin", "");
    std::array<char*, 9> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--config"),
        const_cast<char*>(source_path.c_str()),
        const_cast<char*>("--nebmode"),
        const_cast<char*>("standard"),
        const_cast<char*>("--nimages"),
        const_cast<char*>("11"),
        const_cast<char*>("--print-resolved-config"),
        nullptr,
    };
    std::string first_binary;
    {
        testing::internal::CaptureStdout();
        EXPECT_EQ(gprn_main_for_test(8, argv.data()), 0);
        first_binary = testing::internal::GetCapturedStdout();
        std::ofstream output(dump_path, std::ios::binary);
        output.write(first_binary.data(),
                     static_cast<std::streamsize>(first_binary.size()));
        ASSERT_TRUE(output);
    }
    gpr::io::UnifiedConfigMessage resolved(dump_path);
    const auto reader = resolved.reader();
    EXPECT_EQ(reader.getMethod().getNeb().getMode(),
              gpr::schema::NebMode::STANDARD);
    EXPECT_EQ(reader.getMethod().getNeb().getNImages(), 11);
    EXPECT_DOUBLE_EQ(reader.getMethod().getNeb().getSpringConstant(), 7.25);
    EXPECT_EQ(std::string(reader.getReactant().cStr()), "file-r.con");
    EXPECT_EQ(std::string(reader.getProduct().cStr()), "file-p.con");

    gpr::neb::GPNEBConfig loaded_neb;
    gpr::io::loadNebConfigFromCapnp(dump_path, loaded_neb);
    EXPECT_EQ(loaded_neb.mode, gpr::neb::NEBMode::Standard);

    capnp::MallocMessageBuilder stable;
    stable.setRoot(reader);
    const auto words = capnp::messageToFlatArray(stable);
    const auto bytes = words.asBytes();
    const auto rerun_path = fixture.write("resolved-rerun.bin", "");
    {
        std::ofstream output(rerun_path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(bytes.begin()),
                     static_cast<std::streamsize>(bytes.size()));
        ASSERT_TRUE(output);
    }
    gpr::io::UnifiedConfigMessage rerun_resolved(rerun_path);
    const auto rerun_reader = rerun_resolved.reader();
    EXPECT_EQ(rerun_reader.getMethod().getNeb().getMode(),
              reader.getMethod().getNeb().getMode());
    EXPECT_EQ(rerun_reader.getMethod().getNeb().getNImages(),
              reader.getMethod().getNeb().getNImages());
    EXPECT_DOUBLE_EQ(rerun_reader.getMethod().getNeb().getSpringConstant(),
                     reader.getMethod().getNeb().getSpringConstant());
    EXPECT_EQ(std::string(rerun_reader.getReactant().cStr()),
              std::string(reader.getReactant().cStr()));
    EXPECT_EQ(std::string(rerun_reader.getProduct().cStr()),
              std::string(reader.getProduct().cStr()));
}

TEST(GprnCliTest, PrintResolvedConfigPreservesBinaryValuesWithoutCliOverrides)
{
    NebConfigFixture fixture;
    const auto source_path = fixture.write(
        "source.toml",
        "[run]\nreactant = 'file-r.con'\nproduct = 'file-p.con'\n"
        "[band]\nmode = 'gp_oie'\nnimages = 17\nspring_constant = 7.25\n");
    gpr::io::UnifiedConfigMessage source_message(source_path);
    capnp::MallocMessageBuilder source_copy;
    source_copy.setRoot(source_message.reader());
    const auto source_words = capnp::messageToFlatArray(source_copy);
    const auto source_bytes = source_words.asBytes();
    const auto binary_path = fixture.write(
        "source.bin",
        std::string(reinterpret_cast<const char*>(source_bytes.begin()),
                    source_bytes.size()));
    std::array<char*, 5> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--config"),
        const_cast<char*>(binary_path.c_str()),
        const_cast<char*>("--print-resolved-config"),
        nullptr,
    };

    testing::internal::CaptureStdout();
    EXPECT_EQ(gprn_main_for_test(4, argv.data()), 0);
    const std::string binary = testing::internal::GetCapturedStdout();
    const auto resolved_path = fixture.write("resolved.bin", binary);
    gpr::io::UnifiedConfigMessage resolved(resolved_path);
    const auto neb = resolved.reader().getMethod().getNeb();
    EXPECT_EQ(neb.getMode(), gpr::schema::NebMode::GP_OIE);
    EXPECT_EQ(neb.getNImages(), 17);
    EXPECT_DOUBLE_EQ(neb.getSpringConstant(), 7.25);
}

TEST(GprnCliTest, ExplicitVarianceArmReplacesTheFileArmInEitherFormat)
{
    NebConfigFixture fixture;
    const auto toml_path =
        fixture.write("delta.toml",
                      "[run]\nreactant = 'file-r.con'\nproduct = 'file-p.con'\n"
                      "[uncertainty]\nvariance_arm = 'delta_method'\n");
    const auto binary_path = fixture.writeBinary("delta.bin", toml_path);
    for (const auto& config_path: {toml_path, binary_path}) {
        SCOPED_TRACE(config_path);
        const std::vector<std::string> arguments = {
            "gprn", "--config", config_path, "--use-psis-deterministic",
            "true"};
        const auto cli = parseConfigArgs(arguments);
        EXPECT_TRUE(cli.use_psis_deterministic);
        EXPECT_FALSE(cli.use_delta_method);
        EXPECT_FALSE(cli.use_psis_laplace);

        auto dump_args = arguments;
        dump_args.push_back("--print-resolved-config");
        const auto resolved_path =
            fixture.write("resolved.bin", runGprnCapturingStdout(dump_args));
        gpr::io::UnifiedConfigMessage resolved(resolved_path);
        EXPECT_EQ(resolved.reader().getUncertainty().getVarianceArm(),
                  gpr::schema::VarianceArm::PSIS_DETERMINISTIC);
    }
}

#ifdef USE_READCON
TEST(GprnCliTest, RunUsesTheResolvedConfigForEitherFormat)
{
    NebConfigFixture fixture;
    const auto output_path = (fixture.directory / "run.h5").string();
    const auto toml_path = fixture.write(
        "run.toml",
        "[run]\n"
        "reactant = 'examples/lj-pentamer/reactant.con'\n"
        "product = 'examples/lj-pentamer/product.con'\n"
        "[oracle]\npotential = 'lj'\n"
        "[band]\nmode = 'standard'\nnimages = 3\nmax_iterations = 3\n"
        "converged_force = 1e-12\n");
    const auto binary_path = fixture.writeBinary("run.bin", toml_path);
    for (const auto& config_path: {toml_path, binary_path}) {
        SCOPED_TRACE(config_path);
        const std::vector<std::string> arguments = {
            "gprn", "--config", config_path, "--max-iterations",
            "1",    "--output", output_path};

        auto dump_args = arguments;
        dump_args.push_back("--print-resolved-config");
        const auto resolved_path =
            fixture.write("resolved.bin", runGprnCapturingStdout(dump_args));
        gpr::io::UnifiedConfigMessage resolved(resolved_path);
        const auto dumped =
            resolved.reader().getMethod().getNeb().getMaxIterations();
        EXPECT_EQ(dumped, 1);

        // A search stopped by the iteration limit is unconverged and exits 2.
        const auto report = runGprnCapturingStdout(arguments, 2);
        EXPECT_NE(report.find("Outer relaxation iterations: " +
                              std::to_string(dumped) + " "),
                  std::string::npos)
            << report;
    }
}
#endif

TEST(GprnCliTest, PrintResolvedConfigRoundTripsAllConfigBackedCliFlags)
{
    NebConfigFixture fixture;
    const std::string baseline_text =
        "[run]\n"
        "reactant = 'file-r.con'\n"
        "product = 'file-p.con'\n"
        "output = 'file-out.h5'\n"
        "con_output = 'file-band.con'\n"
        "seed = 11\n"
        "trace_band_history = true\n"
        "trace_con_output = 'file-trace.con'\n"
        "[band]\n"
        "mode = 'gp_oie'\n"
        "nimages = 9\n"
        "converged_force = 0.05\n"
        "convergence_force_norm = 'auto'\n"
        "max_iterations = 50\n"
        "max_inner_iter = 10\n"
        "spring_constant = 5.0\n"
        "spring_constant_min = 0.5\n"
        "geometric_spring = false\n"
        "climbing_image = true\n"
        "climbing_image_converged_only = false\n"
        "ci_activation_tol = 0.5\n"
        "ci_activation_factor = 3.0\n"
        "idpp = false\n"
        "sidpp = true\n"
        "sidpp_alpha = 0.5\n"
        "sidpp_geodesic = true\n"
        "geodesic_image_prior = false\n"
        "endpoint_assign = true\n"
        "endpoint_assign_kmax = 1.5\n"
        "midrun_realign = false\n"
        "reparam_period = 0\n"
        "reparam_tol = 0.0\n"
        "eon_inner_mode = false\n"
        "irc_saddle_hessian = 'measured'\n"
        "[band.lbfgs]\n"
        "max_move = 0.1\n"
        "memory = 20\n"
        "inverse_curvature = 0.01\n"
        "finite_difference = 0.01\n"
        "auto_scale = true\n"
        "angle_reset = true\n"
        "distance_reset = true\n"
        "sketch_history = 0\n"
        "sketch_seed = 0\n"
        "sketch_h0_rank = 0\n"
        "sketch_h0_eps = 1e-3\n"
        "newton_agreement = 0.5\n"
        "[band.mmf]\n"
        "use_mmf = false\n"
        "rg_minmode_dimer = false\n"
        "trigger_force = 0.5\n"
        "trigger_factor = 2.0\n"
        "max_steps = 10\n"
        "angle_tol = 0.95\n"
        "max_phases = 2\n"
        "max_inner_iter = 20\n"
        "max_rot_iter = 10\n"
        "eval_image1 = false\n"
        "perturb = 0.01\n"
        "keep_improving = false\n"
        "imspe_soft_threshold = 0.0\n"
        "[acquisition]\n"
        "kind = 'tpe'\n"
        "three_phase_picker = true\n"
        "seed_full_chain = true\n"
        "oie_evals = 1\n"
        "per_image_min_train = 0\n"
        "per_image_knn = 0\n"
        "imspe_refit_skip_relative_tol = 0.0\n"
        "theta_shift_skip_tol = 0.0\n"
        "theta_shift_skip_auto = false\n"
        "[uncertainty]\n"
        "mode = 'map'\n"
        "variance_arm = 'psis_deterministic'\n"
        "rff_features = 0\n"
        "rff_force_tol_fraction = 0.0\n"
        "accept_tau = 0.02\n"
        "accept_tau_relative = 0.1\n"
        "inner_unc_relative = 0.5\n"
        "[gp]\n"
        "no_output_norm = false\n"
        "zbl_prior_mean = false\n"
        "profile_predict_mean = false\n"
        "profile_energy_split = false\n"
        "profile_gradient_split = false\n"
        "hyperparameter_mode = 'scg'\n"
        "hyperparameter_objective = 'nlml'\n"
        "ls_prior = true\n"
        "principled_nugget = true\n"
        "kappa_max = 1e7\n"
        "scalapack_block_size = 64\n"
        "scalapack_nprow = 0\n"
        "[gp.hssvd]\n"
        "use_solver = true\n"
        "use_objective_contractions = true\n"
        "dual_chop_tol = 1e-10\n"
        "dual_randomized_sketch = 0\n"
        "dual_lapack_rrr = true\n"
        "local_active_set_size = 0\n"
        "local_posterior_active_set_size = 0\n"
        "[trust]\n"
        "metric = 'emd'\n"
        "use_adaptive = false\n"
        "radius = 0.2\n"
        "adaptive_A = 1.0\n"
        "adaptive_floor = 0.1\n"
        "t_min = 0.05\n"
        "delta_explore = 0.05\n"
        "half_life = 4\n"
        "ratio_at_limit = 0.5\n"
        "[oracle]\n"
        "potential = 'morse'\n"
        "[oracle.metatomic]\n"
        "model = 'base-model.pt'\n"
        "device = 'cpu'\n"
        "rotations = 1\n"
        "so3_probe = false\n"
        "so3_policy = 'raw'\n"
        "uncertainty_threshold = 10.0\n"
        "[linalg]\n"
        "mode = 'reproducible'\n"
        "threads = 2\n"
        "training_product = 'scheme2:fp64'\n";
    // sidpp or sidpp_geodesic turns idpp on, and geodesic turns sidpp
    // back on. --idpp and --sidpp need a baseline that rule does not
    // already satisfy, or the flag matches the resolved table.
    auto seeding_text = [](std::string text, const char* sidpp,
                           const char* geodesic) {
        auto set_line = [&](const std::string& key, const char* value) {
            const auto at = text.find(key + " = ");
            if (at == std::string::npos)
                throw std::runtime_error("missing " + key);
            const auto end = text.find('\n', at);
            text.replace(at, end - at, key + " = " + value);
        };
        set_line("idpp", "false");
        set_line("sidpp", sidpp);
        set_line("sidpp_geodesic", geodesic);
        return text;
    };
    const auto source_path = fixture.write("baseline.toml", baseline_text);
    const auto idpp_source = fixture.write(
        "idpp-baseline.toml", seeding_text(baseline_text, "false", "false"));
    const auto sidpp_source = fixture.write(
        "sidpp-baseline.toml", seeding_text(baseline_text, "true", "false"));

    const auto strip_transient = [](const CliArgs& args) {
        CliArgs clean = args;
        clean.config_file = nullptr;
        clean.config_is_toml = false;
        clean.print_resolved_config = false;
        clean.potential_config.clear();
        return cliArgLines(clean);
    };

    const auto binary_path = fixture.writeBinary("baseline.bin", source_path);
    const auto idpp_binary =
        fixture.writeBinary("idpp-baseline.bin", idpp_source);
    const auto sidpp_binary =
        fixture.writeBinary("sidpp-baseline.bin", sidpp_source);

    const std::vector<std::vector<std::string>> flag_cases = {
        {"--reactant", "cli-r.con"},
        {"--product", "cli-p.con"},
        {"--output", "cli-out.h5"},
        {"--write-con", "cli-band.con"},
        {"--con-output", "cli-band-alias.con"},
        {"--seed", "77"},
        {"--trace-band-history", "false"},
        {"--no-trace-band-history"},
        {"--trace-con", "cli-trace.con"},
        {"--nebmode", "aie"},
        {"--nimages", "13"},
        {"--converged-force", "0.031"},
        {"--convergence-force-norm", "linf"},
        {"--max-iterations", "144"},
        {"--neb-max-inner-iter", "27"},
        {"--spring-constant", "6.25"},
        {"--spring-constant-min", "0.625"},
        {"--geometric-spring", "true"},
        {"--climbing-image", "false"},
        {"--climbing-image-converged-only", "true"},
        {"--ci-activation-tol", "0.42"},
        {"--ci-activation-factor", "2.5"},
        {"--idpp", "true"},
        {"--sidpp", "false"},
        {"--sidpp-alpha", "0.77"},
        {"--sidpp-geodesic", "false"},
        {"--gp-geodesic-image-prior", "true"},
        {"--endpoint-assign", "false"},
        {"--endpoint-assign-kmax", "1.75"},
        {"--midrun-realign", "true"},
        {"--neb-reparam-period", "4"},
        {"--neb-reparam-tol", "0.08"},
        {"--neb-eon-inner-mode", "true"},
        {"--irc-saddle-hessian", "model"},
        {"--neb-lbfgs-max-move", "0.18"},
        {"--neb-lbfgs-memory", "12"},
        {"--neb-lbfgs-inverse-curvature", "0.03"},
        {"--neb-lbfgs-finite-difference", "0.004"},
        {"--neb-lbfgs-auto-scale", "false"},
        {"--neb-lbfgs-angle-reset", "false"},
        {"--neb-lbfgs-distance-reset", "false"},
        {"--neb-lbfgs-sketch-history", "5"},
        {"--neb-lbfgs-sketch-seed", "99"},
        {"--neb-lbfgs-sketch-h0-rank", "3"},
        {"--neb-lbfgs-sketch-h0-eps", "0.002"},
        {"--neb-lbfgs-newton-agreement", "1.25"},
        {"--use-mmf", "true"},
        {"--rg-minmode-dimer", "true"},
        {"--mmf-trigger-force", "0.35"},
        {"--mmf-trigger-factor", "1.8"},
        {"--mmf-max-steps", "19"},
        {"--mmf-angle-tol", "0.92"},
        {"--mmf-max-phases", "4"},
        {"--mmf-max-inner-iter", "15"},
        {"--mmf-max-rot-iter", "9"},
        {"--mmf-eval-image1", "true"},
        {"--mmf-perturb", "0.025"},
        {"--mmf-keep-improving", "true"},
        {"--mmf-imspe-soft-threshold", "0.45"},
        {"--acquisition", "ucb"},
        {"--three-phase-picker", "false"},
        {"--no-three-phase-picker"},
        {"--seed-full-chain", "false"},
        {"--no-seed-full-chain"},
        {"--oie-evals", "3"},
        {"--neb-per-image-min-train", "6"},
        {"--neb-per-image-knn", "9"},
        {"--imspe-refit-skip-relative-tol", "0.12"},
        {"--theta-shift-skip-tol", "0.23"},
        {"--theta-shift-skip-auto", "true"},
        {"--uncertainty-mode", "laplace"},
        {"--use-psis-laplace", "true"},
        {"--use-psis-deterministic", "false"},
        {"--use-delta-method", "true"},
        {"--rff-features", "32"},
        {"--rff-features", "auto"},
        {"--rff-force-tol-fraction", "0.15"},
        {"--variance-accept-tau", "0.07"},
        {"--variance-accept-tau-relative", "0.22"},
        {"--inner-unc-relative", "0.35"},
        {"--gp-no-output-norm", "true"},
        {"--gp-zbl-prior-mean", "true"},
        {"--profile-predict-mean", "true"},
        {"--profile-energy-split", "true"},
        {"--profile-gradient-split", "true"},
        {"--hyperparameter-mode", "map_lbfgs"},
        {"--hyperparameter-objective", "loo"},
        {"--gp-opt-tol", "0.0004"},
        {"--ls-prior", "false"},
        {"--principled-nugget", "false"},
        {"--kappa-max", "250000.0"},
        {"--gp-hssvd", "false"},
        {"--gp-hssvd-objective-contractions", "false"},
        {"--gp-hssvd-dual-chop-tol", "1e-7"},
        {"--gp-hssvd-dual-randomized-sketch", "24"},
        {"--gp-hssvd-dual-lapack-rrr", "false"},
        {"--gp-hssvd-local-active-set-size", "32"},
        {"--gp-hssvd-local-posterior-active-set-size", "48"},
        {"--scalapack-block-size", "16"},
        {"--scalapack-nprow", "2"},
        {"--trust-metric", "rmsd"},
        {"--use-adaptive-trust", "true"},
        {"--trust-radius", "0.65"},
        {"--trust-adaptive-A", "1.4"},
        {"--trust-adaptive-floor", "0.05"},
        {"--trust-t-min", "0.12"},
        {"--trust-delta-explore", "0.09"},
        {"--trust-half-life", "6"},
        {"--trust-ratio-at-limit", "0.85"},
        {"--potential", "lj"},
        {"--model", "override-model.pt"},
        {"--device", "cuda"},
        {"--metatomic-rotations", "6"},
        {"--metatomic-so3-probe", "true"},
        {"--metatomic-so3-policy", "always"},
        {"--metatomic-uncertainty", "123.5"},
        {"--linalg-mode", "library"},
        {"--linalg-threads", "1"},
        {"--training-product-library", "scheme2:int8"},
        {"--vibrational-stencil", "vibrational"},
        {"--stable-posterior-variance"},
        {"--gp-rigid-null-deflation", "true", "--principled-nugget", "false"},
        {"--potential-library", "libcli_engine.so"},
        {"--potential-params", "cli-engine.params"},
    };

    const auto dump_path = fixture.write("resolved-table.bin", "");
    std::deque<std::string> storage;
    for (const auto& config_path: {source_path, binary_path}) {
        SCOPED_TRACE(config_path);
        const bool is_binary = config_path == binary_path;
        const std::string& idpp_path = is_binary ? idpp_binary : idpp_source;
        const std::string& sidpp_path = is_binary ? sidpp_binary : sidpp_source;
        const auto baseline_lines =
            strip_transient(parseConfigArgs({"gprn", "--config", config_path}));
        const auto idpp_baseline =
            strip_transient(parseConfigArgs({"gprn", "--config", idpp_path}));
        const auto sidpp_baseline =
            strip_transient(parseConfigArgs({"gprn", "--config", sidpp_path}));
        for (const auto& tokens: flag_cases) {
            SCOPED_TRACE(tokens.front());
            const std::string* active = &config_path;
            const std::vector<std::string>* expect = &baseline_lines;
            if (tokens.front() == "--idpp") {
                active = &idpp_path;
                expect = &idpp_baseline;
            } else if (tokens.front() == "--sidpp") {
                active = &sidpp_path;
                expect = &sidpp_baseline;
            }
            std::vector<std::string> parse_args = {"gprn", "--config", *active};
            parse_args.insert(parse_args.end(), tokens.begin(), tokens.end());
            const auto direct = parseConfigArgs(parse_args);
            const auto direct_lines = strip_transient(direct);
            EXPECT_NE(direct_lines, *expect);

            std::vector<std::string> dump_args = parse_args;
            dump_args.push_back("--print-resolved-config");
            const auto binary = runGprnCapturingStdout(dump_args);
            {
                std::ofstream output(dump_path,
                                     std::ios::binary | std::ios::trunc);
                output.write(binary.data(),
                             static_cast<std::streamsize>(binary.size()));
                ASSERT_TRUE(output);
            }

            gpr::io::UnifiedConfigMessage resolved(dump_path);
            CliArgs round_tripped;
            applyConfigFileToCliArgs(resolved, round_tripped, storage);
            EXPECT_EQ(strip_transient(round_tripped), direct_lines);
        }
    }

    capnp::MallocMessageBuilder pot_builder;
    pot_builder.initRoot<::PotentialConfig>().initMorse().setCutoff(6.5);
    const auto pot_words = capnp::messageToFlatArray(pot_builder);
    const auto pot_bytes = pot_words.asBytes();
    const auto pot_path = fixture.write(
        "override-potential.bin",
        std::string(reinterpret_cast<const char*>(pot_bytes.begin()),
                    pot_bytes.size()));
    std::array<char*, 7> pot_argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--config"),
        const_cast<char*>(source_path.c_str()),
        const_cast<char*>("--potential-config"),
        const_cast<char*>(pot_path.c_str()),
        const_cast<char*>("--print-resolved-config"),
        nullptr,
    };
    testing::internal::CaptureStdout();
    EXPECT_EQ(gprn_main_for_test(6, pot_argv.data()), 0);
    const std::string pot_binary = testing::internal::GetCapturedStdout();
    {
        std::ofstream output(dump_path, std::ios::binary | std::ios::trunc);
        output.write(pot_binary.data(),
                     static_cast<std::streamsize>(pot_binary.size()));
        ASSERT_TRUE(output);
    }
    gpr::io::UnifiedConfigMessage pot_resolved(dump_path);
    EXPECT_DOUBLE_EQ(
        pot_resolved.reader().getPotentialConfig().getMorse().getCutoff(), 6.5);
}

TEST(GprnCliTest, PrintResolvedConfigRoundTripsPluginNameBesideCliOverrides)
{
    NebConfigFixture fixture;
    const auto source_path =
        fixture.write("plugin.toml",
                      "[run]\nreactant = 'r.con'\nproduct = 'p.con'\n"
                      "[oracle.plugin]\n"
                      "plugin_name = \"orca\"\n"
                      "library_path = \"libfrom.so\"\n"
                      "params_path = \"from.params\"\n");
    const auto binary = runGprnCapturingStdout(
        {"gprn", "--config", source_path, "--potential-library", "libcli.so",
         "--potential-params", "cli.params", "--print-resolved-config"});
    const auto dump_path = fixture.write("resolved.bin", binary);
    gpr::io::UnifiedConfigMessage resolved(dump_path);
    const auto plugin = resolved.reader().getOraclePlugin();
    EXPECT_EQ(std::string(plugin.getPluginName().cStr()), "orca");
    EXPECT_EQ(std::string(plugin.getLibraryPath().cStr()), "libcli.so");
    EXPECT_EQ(std::string(plugin.getParamsPath().cStr()), "cli.params");

    std::deque<std::string> storage;
    CliArgs round_tripped;
    applyConfigFileToCliArgs(resolved, round_tripped, storage);
    EXPECT_EQ(round_tripped.plugin_name, "orca");
    EXPECT_EQ(round_tripped.potential_library, "libcli.so");
    EXPECT_EQ(round_tripped.potential_params, "cli.params");
}

TEST(GprnCliTest, PrintResolvedConfigRoundTripsNewtonAgreement)
{
    NebConfigFixture fixture;
    const auto source_path =
        fixture.write("newton.toml",
                      "[run]\nreactant = 'r.con'\nproduct = 'p.con'\n"
                      "[band.lbfgs]\nnewton_agreement = 0.5\n");
    const auto binary = runGprnCapturingStdout(
        {"gprn", "--config", source_path, "--neb-lbfgs-newton-agreement",
         "1.25", "--print-resolved-config"});
    const auto dump_path = fixture.write("resolved-newton.bin", binary);
    gpr::io::UnifiedConfigMessage resolved(dump_path);
    EXPECT_DOUBLE_EQ(
        resolved.reader().getMethod().getNeb().getLbfgs().getNewtonAgreement(),
        1.25);
    std::deque<std::string> storage;
    CliArgs round_tripped;
    applyConfigFileToCliArgs(resolved, round_tripped, storage);
    EXPECT_DOUBLE_EQ(round_tripped.lbfgs_newton_agreement, 1.25);
}

TEST(GprnCliTest, PrintResolvedConfigReturnsFailureWhenStdoutFlushFails)
{
    NebConfigFixture fixture;
    const auto source_path = fixture.write(
        "run.toml", "[run]\nreactant = 'file-r.con'\nproduct = 'file-p.con'\n");
    std::array<char*, 5> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--config"),
        const_cast<char*>(source_path.c_str()),
        const_cast<char*>("--print-resolved-config"),
        nullptr,
    };

    const int old_stdout = dup(STDOUT_FILENO);
    ASSERT_GE(old_stdout, 0);
    const int sink = open("/dev/full", O_WRONLY);
    ASSERT_GE(sink, 0);
    ASSERT_EQ(dup2(sink, STDOUT_FILENO), STDOUT_FILENO);
    close(sink);
    std::cout.clear();
    EXPECT_EQ(gprn_main_for_test(4, argv.data()), 1);
    std::cout.clear();
    ASSERT_EQ(dup2(old_stdout, STDOUT_FILENO), STDOUT_FILENO);
    close(old_stdout);
}

#ifdef USE_READCON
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
#endif

TEST(GprnCliTest, UnsetHyperparameterModeIsRgminLbfgs)
{
    // An omitted --hyperparameter-mode on the extended profile must not
    // select INLA. That Newton Hessian is the stall on the larger cells.
    // With rgmin the publication command is rgmin:lbfgs. Without it the
    // omission is builtin SCG, the solver that build has.
    std::array<char*, 5> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
    };
    const auto cli = parseCli(argv.size(), argv.data());
    EXPECT_EQ(cli.hyperparameter_mode, nullptr);
    EXPECT_EQ(cli.model_profile, "extended");
    LoadedFrame frame;
    gpr::neb::GPNEBConfig config;
    applyCliToNebConfig(cli, frame, frame, config);
#ifdef USE_RGMIN
    EXPECT_EQ(config.hyperparameter_mode,
              gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    EXPECT_TRUE(config.rgmin_method_set);
    EXPECT_EQ(config.rgmin_method, RGMIN_LBFGS);
#else
    EXPECT_EQ(config.hyperparameter_mode,
              gpr::HyperparameterOptimizationMode::SCG);
#endif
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
        while (words >> word) sections[section].push_back(word);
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
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--irc-certificate"),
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
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--irc-saddle-hessian"),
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
    EXPECT_EQ(flagValue(shared, "--linalg-mode"), "library");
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
#ifdef USE_RGMIN
    EXPECT_EQ(config.hyperparameter_mode,
              gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    EXPECT_EQ(config.rgmin_method, RGMIN_LBFGS);
    EXPECT_EQ(config.band_engine,
              gpr::neb::GPNEBConfig::BandEngineKind::RgLbfgs);
#endif
    EXPECT_FALSE(config.use_hssvd_solver);
    EXPECT_EQ(config.adaptive_prune_max_observations, 128);
}

TEST(GprnCliTest, RejectsRigidNullDeflationWithDefaultPrincipledNugget)
{
    // Enabling --gp-rigid-null-deflation without disabling --principled-nugget
    // must fail loudly rather than silently turning deflation off.
    EXPECT_THROW(
        parseConfigArgs({"gprn", "--reactant", "r.con", "--product", "p.con",
                         "--gp-rigid-null-deflation", "true"}),
        std::invalid_argument);

    // Explicit --principled-nugget false allows rigid-null deflation.
    const auto ok_cli = parseConfigArgs(
        {"gprn", "--reactant", "r.con", "--product", "p.con",
         "--gp-rigid-null-deflation", "true", "--principled-nugget", "false"});
    EXPECT_TRUE(ok_cli.use_rigid_null_deflation);
    EXPECT_FALSE(ok_cli.principled_nugget);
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
    const auto accepted =
        parseConfigArgs({"gprn", "--config", toml_deflation_on,
                         "--principled-nugget", "false"});
    EXPECT_TRUE(accepted.use_rigid_null_deflation);
    EXPECT_FALSE(accepted.principled_nugget);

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
