#include <gtest/gtest.h>

#include <array>

#define main gprn_main_for_test
#include "../../main_neb.cpp"
#undef main

#ifdef GPRN_HAS_RGPOT_NWCHEM
#include <capnp/serialize.h>
#endif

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

TEST(GprnCliTest, PruningRemainsExplicitlyOptIn)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),  const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"), const_cast<char*>("--product"),
        const_cast<char*>("p.con"), const_cast<char*>("--use-prune"),
        const_cast<char*>("true"),
    };

    const CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_TRUE(cli.use_prune);
}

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

TEST(GprnCliTest, KappaSaddleRefinementThresholdIsSelectable)
{
    std::array<char*, 7> argv = {
        const_cast<char*>("gprn"),
        const_cast<char*>("--reactant"),
        const_cast<char*>("r.con"),
        const_cast<char*>("--product"),
        const_cast<char*>("p.con"),
        const_cast<char*>("--dimer-kappa-refine-force"),
        const_cast<char*>("0"),
    };
    EXPECT_DOUBLE_EQ(
        parseCli(argv.size(), argv.data()).dimer_kappa_refine_force, 0.0);
    EXPECT_DOUBLE_EQ(parseCli(5, argv.data()).dimer_kappa_refine_force, 0.1);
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
