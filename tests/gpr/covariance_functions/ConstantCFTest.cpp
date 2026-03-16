// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ConstantCFTest.h"

#include <cmath>

namespace gpr {
namespace tests {

TEST_F(ConstantCFTest, default_constSigma2_is_zero)
{
    EXPECT_DOUBLE_EQ(cf.getConstSigma2(), 0.0);
}

TEST_F(ConstantCFTest, set_and_get_constSigma2)
{
    cf.setConstSigma2(3.14);
    EXPECT_DOUBLE_EQ(cf.getConstSigma2(), 3.14);
}

TEST_F(ConstantCFTest, calculateCovarianceMatrix_fills_constant)
{
    cf.setConstSigma2(2.5);

    Coord x1(3, 4);
    x1.setRandom();
    Coord x2(5, 4);
    x2.setRandom();

    FieldMatrixd C;
    cf.calculateCovarianceMatrix(x1, x2, C);

    EXPECT_EQ(C.rows(), 3);
    EXPECT_EQ(C.cols(), 5);
    for (Eigen::Index i = 0; i < C.size(); ++i) {
        EXPECT_DOUBLE_EQ(*(C.data() + i), 2.5)
            << "Constant covariance matrix should be filled with constSigma2.";
    }
}

TEST_F(ConstantCFTest, calculateCovarianceMatrix_zero_sigma)
{
    cf.setConstSigma2(0.0);

    Coord x1(2, 3);
    x1.setOnes();
    Coord x2(4, 3);
    x2.setOnes();

    FieldMatrixd C;
    cf.calculateCovarianceMatrix(x1, x2, C);

    EXPECT_EQ(C.rows(), 2);
    EXPECT_EQ(C.cols(), 4);
    for (Eigen::Index i = 0; i < C.size(); ++i) {
        EXPECT_DOUBLE_EQ(*(C.data() + i), 0.0);
    }
}

TEST_F(ConstantCFTest, calculateLogPrior_is_zero)
{
    cf.setConstSigma2(5.0);
    EXPECT_DOUBLE_EQ(cf.calculateLogPrior(), 0.0);
}

TEST_F(ConstantCFTest, calculateLogPriorGradient_is_empty)
{
    cf.setConstSigma2(5.0);
    FieldMatrixd grad = cf.calculateLogPriorGradient();
    EXPECT_EQ(grad.size(), 0);
}

TEST_F(ConstantCFTest, ginput2_returns_zero_matrices)
{
    Coord x1(3, 4);
    x1.setRandom();
    Coord x2(5, 4);
    x2.setRandom();

    FieldMatrixIdx dims(1, 2);
    dims(0, 0) = 1;
    dims(0, 1) = 2;

    std::vector<FieldMatrixd> DKff;
    cf.ginput2(x1, x2, dims, DKff);

    EXPECT_EQ(DKff.size(), static_cast<size_t>(dims.size()));
    for (const auto& m : DKff) {
        EXPECT_EQ(m.rows(), 3);
        EXPECT_EQ(m.cols(), 5);
        EXPECT_TRUE(m.isZero()) << "ginput2 should return zero matrices.";
    }
}

TEST_F(ConstantCFTest, ginput3_returns_zero_matrices)
{
    Coord x1(2, 3);
    x1.setRandom();
    Coord x2(4, 3);
    x2.setRandom();

    FieldMatrixIdx dims1(1, 1);
    dims1(0, 0) = 1;
    FieldMatrixIdx dims2(1, 1);
    dims2(0, 0) = 2;

    std::vector<FieldMatrixd> DKff;
    cf.ginput3(x1, x2, dims1, dims2, DKff);

    EXPECT_EQ(DKff.size(), static_cast<size_t>(dims1.size() * dims2.size()));
    for (const auto& m : DKff) {
        EXPECT_EQ(m.rows(), 2);
        EXPECT_EQ(m.cols(), 4);
        EXPECT_TRUE(m.isZero()) << "ginput3 should return zero matrices.";
    }
}

TEST_F(ConstantCFTest, ginput4_returns_zero_matrices)
{
    Coord x1(3, 4);
    x1.setRandom();
    Coord x2(2, 4);
    x2.setRandom();

    FieldMatrixIdx dims(1, 1);
    dims(0, 0) = 1;

    std::vector<FieldMatrixd> DKff;
    cf.ginput4(x1, x2, dims, DKff);

    EXPECT_EQ(DKff.size(), static_cast<size_t>(dims.size()));
    for (const auto& m : DKff) {
        EXPECT_EQ(m.rows(), 3);
        EXPECT_EQ(m.cols(), 2);
        EXPECT_TRUE(m.isZero()) << "ginput4 should return zero matrices.";
    }
}

TEST_F(ConstantCFTest, combineParameters_returns_empty)
{
    cf.setConstSigma2(7.77);
    Eigen::VectorXd w = cf.combineParameters();
    EXPECT_EQ(w.size(), 0)
        << "ConstantCF parameters are not optimized, so combineParameters "
           "should return an empty vector.";
}

TEST_F(ConstantCFTest, setParameters_is_noop)
{
    cf.setConstSigma2(3.0);
    Eigen::VectorXd w(1);
    w(0) = 99.0;
    cf.setParameters(w);
    EXPECT_DOUBLE_EQ(cf.getConstSigma2(), 3.0)
        << "setParameters should be a no-op for ConstantCF.";
}

} /* namespace tests */
} /* namespace gpr */
