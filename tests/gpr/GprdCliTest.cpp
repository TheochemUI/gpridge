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
