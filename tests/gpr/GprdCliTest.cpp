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

TEST(GprdCliTest, NwchemClosedShellHfHasNoDftBlock)
{
    CliArgs cli;
    cli.nwchem_theory = "scf";
    cli.nwchem_scf_type = "rhf";
    cli.nwchem_multiplicity = 1;

    const NwchemNormalizedRecipe recipe = normalizeNwchemRecipe(cli);

    EXPECT_EQ(recipe.theory, "scf");
    EXPECT_EQ(recipe.scf_type, "rhf");
    EXPECT_TRUE(recipe.dft_input_block.empty());
}

// gprd defaults to the classic joint [E, F] profile named for it. EXTENDED
// leaves the independent solver/normalization knobs alone and carries a
// per-refit output transform, so it has to be asked for by name.
TEST(GprdCliTest, ModelProfileDefaultsToGprdZbl)
{
    EXPECT_EQ(parseModelProfile(""), gpr::GPModelProfile::GPRD_ZBL);
    EXPECT_EQ(parseModelProfile("not_a_profile"),
              gpr::GPModelProfile::GPRD_ZBL);
    EXPECT_EQ(parseModelProfile("gprd_zbl"), gpr::GPModelProfile::GPRD_ZBL);
    EXPECT_EQ(parseModelProfile("zbl"), gpr::GPModelProfile::GPRD_ZBL);

    EXPECT_EQ(parseModelProfile("extended"), gpr::GPModelProfile::EXTENDED);
    EXPECT_EQ(parseModelProfile("EXTENDED"), gpr::GPModelProfile::EXTENDED);
    EXPECT_EQ(parseModelProfile("chemgp"), gpr::GPModelProfile::CHEMGP);
}

TEST(GprdCliTest, ModelProfileCliDefaultMatchesParser)
{
    std::array<char*, 3> argv = {
        const_cast<char*>("gprd"),
        const_cast<char*>("--pos"),
        const_cast<char*>("pos.con"),
    };

    CliArgs cli = parseCli(static_cast<int>(argv.size()), argv.data());

    EXPECT_EQ(parseModelProfile(cli.model_profile),
              gpr::GPModelProfile::GPRD_ZBL);
}
