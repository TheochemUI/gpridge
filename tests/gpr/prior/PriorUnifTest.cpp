// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "PriorUnifTest.h"

#include <cmath>

namespace gpr {
namespace tests {

TEST_F(PriorUnifTest, lp_returns_zero)
{
    gpr::FieldMatrixd x;
    x.resize(1, 2);
    x(0, 0) = 1.5;
    x(0, 1) = -0.3;

    double lp = prior.calculateLogPrior(x);

    EXPECT_DOUBLE_EQ(lp, 0.0)
        << "Uniform prior log-prior should always be zero.";
}

TEST_F(PriorUnifTest, lp_zero_for_any_input)
{
    gpr::FieldMatrixd x;
    x.resize(1, 3);
    x(0, 0) = 1e6;
    x(0, 1) = -1e6;
    x(0, 2) = 0.0;

    EXPECT_DOUBLE_EQ(prior.calculateLogPrior(x), 0.0);
}

TEST_F(PriorUnifTest, lpg_returns_zero_vector)
{
    gpr::FieldMatrixd x;
    x.resize(1, 2);
    x(0, 0) = 888.953211438594e-006;
    x(0, 1) = 888.953211438594e-006;

    gpr::FieldMatrixd lpg = prior.calculateLogPriorGradient(x);

    EXPECT_EQ(lpg.rows(), x.rows());
    EXPECT_EQ(lpg.cols(), x.cols());
    EXPECT_DOUBLE_EQ(*(lpg.data() + 0), 0.0)
        << "Uniform prior gradient should be zero.";
    EXPECT_DOUBLE_EQ(*(lpg.data() + 1), 0.0)
        << "Uniform prior gradient should be zero.";
}

TEST_F(PriorUnifTest, lpg_shape_matches_input)
{
    gpr::FieldMatrixd x;
    x.resize(2, 3);
    x.setRandom();

    gpr::FieldMatrixd lpg = prior.calculateLogPriorGradient(x);

    EXPECT_EQ(lpg.rows(), 2);
    EXPECT_EQ(lpg.cols(), 3);
    for (Eigen::Index i = 0; i < lpg.size(); ++i) {
        EXPECT_DOUBLE_EQ(*(lpg.data() + i), 0.0);
    }
}

} /* namespace tests */
} /* namespace gpr */
