// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

#include "gpr/SearchFactors.h"

namespace {

std::string writeFactors(const std::string& body)
{
    const std::string path = "search-factors-test.txt";
    std::ofstream out(path);
    out << body;
    return path;
}

}  // namespace

TEST(SearchFactors, UnflaggedValuesAreTheDerivations)
{
    const gpr::SearchFactors& factors = gpr::searchFactors();
    // Recoverable posterior curvature halves at half a noise-scaled length.
    EXPECT_DOUBLE_EQ(factors.resolution, 0.5);
    // The prediction kernel's support is one correlation length.
    EXPECT_DOUBLE_EQ(factors.kernel_support, 1.0);
    // One nat of Gaussian evidence is the refit.
    EXPECT_DOUBLE_EQ(factors.refit_evidence_nats, 1.0);
    // Difference of two independent equal posterior spreads.
    EXPECT_DOUBLE_EQ(factors.barrierSpread(), std::sqrt(2.0));
    // A rotation stops at one curvature resolution.
    EXPECT_DOUBLE_EQ(factors.rotation_resolution, 1.0);
    EXPECT_LT(factors.unc_convergence, 0.0);

    gpr::loadSearchFactors(writeFactors(
        "# comment\n"
        "resolution=0.25\n"
        "unc_convergence=0.02\n"));
    EXPECT_DOUBLE_EQ(gpr::searchFactors().resolution, 0.25);
    EXPECT_DOUBLE_EQ(gpr::searchFactors().kernel_support, 1.0);
    EXPECT_DOUBLE_EQ(gpr::searchFactors().unc_convergence, 0.02);
    EXPECT_DOUBLE_EQ(gpr::searchFactors().barrierSpread(), std::sqrt(2.0));

    EXPECT_THROW(gpr::loadSearchFactors(writeFactors("not-a-factor=1\n")),
                 std::runtime_error);
    EXPECT_DOUBLE_EQ(gpr::searchFactors().resolution, 0.25);
    EXPECT_THROW(gpr::loadSearchFactors(writeFactors("resolution=0\n")),
                 std::runtime_error);
    EXPECT_DOUBLE_EQ(gpr::searchFactors().resolution, 0.25);

    gpr::loadSearchFactors(writeFactors(
        "resolution=0.5\n"
        "kernel_support=1\n"
        "refit_evidence_nats=1\n"
        "rotation_resolution=1\n"));
    EXPECT_DOUBLE_EQ(gpr::searchFactors().resolution, 0.5);
    EXPECT_LT(gpr::searchFactors().unc_convergence, 0.0);
}
