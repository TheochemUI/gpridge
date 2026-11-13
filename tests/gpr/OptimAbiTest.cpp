// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include "gpr/OptimAbi.h"

TEST(OptimAbiTest, LoadedLibraryMatchesThisBuild)
{
    const auto driver = gpr::optim_abi::compiledResultLayout();
    const auto library = gpr::optim_abi::libraryResultLayout();
    EXPECT_EQ(driver.version, gpr::optim_abi::kResultLayoutVersion);
    EXPECT_GT(driver.gpneb_result_bytes, 0u);
    EXPECT_GT(driver.ocineb_result_bytes, driver.gpneb_result_bytes);
    EXPECT_TRUE(gpr::optim_abi::resultLayoutMismatch(driver, library).empty());
    EXPECT_NO_THROW(gpr::optim_abi::requireResultLayout());
}

TEST(OptimAbiTest, MismatchedStampIsRefused)
{
    const auto driver = gpr::optim_abi::compiledResultLayout();
    EXPECT_TRUE(
        gpr::optim_abi::resultLayoutMismatch(driver, driver).empty());

    auto stale = driver;
    stale.ocineb_result_bytes += 24;
    const std::string grown =
        gpr::optim_abi::resultLayoutMismatch(driver, stale);
    EXPECT_NE(grown.find("OCINEBResult " +
                         std::to_string(driver.ocineb_result_bytes)),
              std::string::npos)
        << grown;
    EXPECT_NE(grown.find("OCINEBResult " +
                         std::to_string(stale.ocineb_result_bytes)),
              std::string::npos)
        << grown;
    EXPECT_NE(grown.find("Rebuild gprn and gprd"), std::string::npos)
        << grown;
    EXPECT_THROW(gpr::optim_abi::refuseMismatchedResultLayout(driver, stale),
                 std::runtime_error);

    auto reordered = driver;
    reordered.version += 1;
    const std::string version =
        gpr::optim_abi::resultLayoutMismatch(driver, reordered);
    EXPECT_NE(version.find("layout " + std::to_string(driver.version)),
              std::string::npos)
        << version;
    EXPECT_NE(version.find("layout " + std::to_string(reordered.version)),
              std::string::npos)
        << version;
    EXPECT_THROW(
        gpr::optim_abi::refuseMismatchedResultLayout(reordered, driver),
        std::runtime_error);
}
