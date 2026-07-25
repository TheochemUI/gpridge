#include <gtest/gtest.h>

#include <array>
#include <string>

#define main gprd_main_for_test
#include "../../main.cpp"
#undef main

TEST(GprdCliTest, ParserOwnsStringOptionValues)
{
    std::array<char*, 11> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--config"),
        const_cast<char*>("params.bin"),
        const_cast<char*>("--orient"),
        const_cast<char*>("direction.dat"),
        const_cast<char*>("--hyperparameter-mode"),
        const_cast<char*>("scg"),
        const_cast<char*>("--uncertainty-mode"),
        const_cast<char*>("map"),
    };

    CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_EQ(cli.pos_file, "pos.con");
    EXPECT_EQ(cli.config_file, "params.bin");
    EXPECT_EQ(cli.orient_file, "direction.dat");
    EXPECT_EQ(cli.hyperparameter_mode, "scg");
    EXPECT_EQ(cli.uncertainty_mode, "map");
    EXPECT_STREQ(cli.hyperparameter_mode.c_str(), "scg");
    EXPECT_STREQ(cli.uncertainty_mode.c_str(), "map");
}

TEST(GprdCliTest, NwchemCliOptionsAreParsed)
{
    std::array<char*, 17> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
        const_cast<char*>("--potential"),
        const_cast<char*>("nwchem"),
        const_cast<char*>("--nwchem-basis"),
        const_cast<char*>("sto-3g"),
        const_cast<char*>("--nwchem-theory"),
        const_cast<char*>("dft"),
        const_cast<char*>("--nwchem-dft-xc"),
        const_cast<char*>("b3lyp"),
        const_cast<char*>("--nwchem-charge"),
        const_cast<char*>("0"),
        const_cast<char*>("--nwchem-multiplicity"),
        const_cast<char*>("2"),
        const_cast<char*>("--gp-hssvd-dual-lapack-rrr"),
        const_cast<char*>("true"),
    };

    CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_EQ(cli.potential, "nwchem");
    EXPECT_EQ(cli.nwchem_basis, "sto-3g");
    EXPECT_EQ(cli.nwchem_theory, "dft");
    EXPECT_EQ(cli.nwchem_dft_xc, "b3lyp");
    EXPECT_EQ(cli.nwchem_charge, 0);
    EXPECT_EQ(cli.nwchem_multiplicity, 2);
    EXPECT_TRUE(cli.hssvd_dual_lapack_rrr);

    applyNwchemSafeGpDefaults(cli);
    EXPECT_FALSE(cli.hssvd_dual_lapack_rrr);
}

TEST(GprdCliTest, NwchemDftRecipePromotesXcIntoScfTypeAndEmitsInputBlock)
{
    CliArgs cli;
    cli.nwchem_theory = "dft";
    cli.nwchem_scf_type = "uhf";  // wrong for DFT XC; XC must win
    cli.nwchem_dft_xc = "b3lyp";
    cli.nwchem_multiplicity = 2;
    cli.nwchem_dft_energy_convergence = 1e-6;

    const NwchemNormalizedRecipe recipe = normalizeNwchemRecipe(cli);

    EXPECT_EQ(recipe.theory, "dft");
    EXPECT_EQ(recipe.scf_type, "b3lyp");
    EXPECT_EQ(recipe.xc, "b3lyp");
    ASSERT_FALSE(recipe.dft_input_block.empty());
    EXPECT_NE(recipe.dft_input_block.find("xc b3lyp"), std::string::npos);
    EXPECT_NE(recipe.dft_input_block.find("iterations 200"), std::string::npos);
    EXPECT_NE(recipe.dft_input_block.find("odft"), std::string::npos);
    EXPECT_NE(recipe.dft_input_block.find("convergence energy"),
              std::string::npos);
}

TEST(GprdCliTest, NwchemScfTheoryWithXcPromotesToDft)
{
    CliArgs cli;
    cli.nwchem_theory = "scf";
    cli.nwchem_scf_type = "rhf";
    cli.nwchem_dft_xc = "blyp";
    cli.nwchem_multiplicity = 1;

    const NwchemNormalizedRecipe recipe = normalizeNwchemRecipe(cli);

    EXPECT_EQ(recipe.theory, "dft");
    EXPECT_EQ(recipe.scf_type, "blyp");
    EXPECT_EQ(recipe.xc, "blyp");
    EXPECT_EQ(recipe.dft_input_block.find("odft"), std::string::npos);
}

// Closed-shell HF emits an scf stanza rather than a dft one, and carries the
// same raised iteration cap the DFT branch uses: NWChem's default of 30 is
// exhausted by dimer geometries away from equilibrium, and libnwchemc answers
// a non-convergent SCF with MPI_ABORT, taking the whole search with it.
TEST(GprdCliTest, NwchemClosedShellHfEmitsScfBlockWithRaisedMaxiter)
{
    CliArgs cli;
    cli.nwchem_theory = "scf";
    cli.nwchem_scf_type = "rhf";
    cli.nwchem_multiplicity = 1;

    const NwchemNormalizedRecipe recipe = normalizeNwchemRecipe(cli);

    EXPECT_EQ(recipe.theory, "scf");
    EXPECT_EQ(recipe.scf_type, "rhf");
    EXPECT_NE(recipe.dft_input_block.find("scf"), std::string::npos);
    EXPECT_NE(recipe.dft_input_block.find("maxiter 200"), std::string::npos);
    EXPECT_EQ(recipe.dft_input_block.find("xc "), std::string::npos);
    EXPECT_EQ(recipe.dft_input_block.find("uhf"), std::string::npos);
}

TEST(GprdCliTest, NwchemOpenShellHfEmitsUhfWithNopen)
{
    CliArgs cli;
    cli.nwchem_theory = "scf";
    cli.nwchem_scf_type = "";
    cli.nwchem_multiplicity = 2;

    const NwchemNormalizedRecipe recipe = normalizeNwchemRecipe(cli);

    EXPECT_NE(recipe.dft_input_block.find("maxiter 200"), std::string::npos);
    EXPECT_NE(recipe.dft_input_block.find("uhf"), std::string::npos);
    EXPECT_NE(recipe.dft_input_block.find("nopen 1"), std::string::npos);
}

// NWChem reals must survive the round trip: std::to_string uses %f, so a
// 1e-8 threshold renders as "0.000000" and the engine reads zero, which
// fails the SCF rather than tightening it.
TEST(GprdCliTest, NwchemSmallRealsSurviveInputFormatting)
{
    CliArgs cli;
    cli.nwchem_theory = "scf";
    cli.nwchem_scf_type = "rhf";
    cli.nwchem_multiplicity = 1;
    cli.nwchem_scf_thresh = 1e-8;

    const NwchemNormalizedRecipe recipe = normalizeNwchemRecipe(cli);

    EXPECT_NE(recipe.dft_input_block.find("thresh 1e-08"), std::string::npos)
        << recipe.dft_input_block;
    EXPECT_EQ(recipe.dft_input_block.find("0.000000"), std::string::npos)
        << recipe.dft_input_block;
}

TEST(GprdCliTest, NwchemMaxiterIsConfigurableOnBothTheories)
{
    CliArgs scf_cli;
    scf_cli.nwchem_theory = "scf";
    scf_cli.nwchem_maxiter = 77;
    EXPECT_NE(normalizeNwchemRecipe(scf_cli).dft_input_block.find("maxiter 77"),
              std::string::npos);

    CliArgs dft_cli;
    dft_cli.nwchem_theory = "dft";
    dft_cli.nwchem_dft_xc = "b3lyp";
    dft_cli.nwchem_maxiter = 77;
    EXPECT_NE(
        normalizeNwchemRecipe(dft_cli).dft_input_block.find("iterations 77"),
        std::string::npos);
}

// The published Hermes comparison is HF/3-21G at thresh 1e-8, maxiter 200,
// with uhf + nopen on the doublets. The CLI has to express all of it.
TEST(GprdCliTest, NwchemReproducesPublishedHermesRecipe)
{
    CliArgs cli;
    cli.nwchem_theory = "scf";
    cli.nwchem_basis = "3-21G";
    cli.nwchem_scf_thresh = 1e-8;
    cli.nwchem_maxiter = 200;
    cli.nwchem_multiplicity = 2;

    const std::string block = normalizeNwchemRecipe(cli).dft_input_block;

    EXPECT_NE(block.find("maxiter 200"), std::string::npos) << block;
    EXPECT_NE(block.find("thresh 1e-08"), std::string::npos) << block;
    EXPECT_NE(block.find("uhf"), std::string::npos) << block;
    EXPECT_NE(block.find("nopen 1"), std::string::npos) << block;
}
