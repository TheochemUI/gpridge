#include <gtest/gtest.h>

#include <array>

#define main gprn_main_for_test
#include "../../main_neb.cpp"
#undef main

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

    EXPECT_EQ(cli.mmf_max_phases, 30);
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
