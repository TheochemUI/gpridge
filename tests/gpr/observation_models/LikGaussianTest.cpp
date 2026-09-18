/*
 * LikGaussianTest.cpp
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "LikGaussianTest.h"

namespace gpr {
namespace tests {

LikGaussianTest::LikGaussianTest()
{
    threshold = 1e3 * DBL_EPSILON;  // The reference values in F_rot_ref
                                    // are taken from the Matlab code.
                                    // Due to difference in the precision
                                    // between C++ and Matlab, we are
                                    // scaling the threshold by 1e3.
}

LikGaussianTest::~LikGaussianTest() { }

TEST_F(LikGaussianTest, trcov)
{
    gpr::LikGaussian lik_gaussian;
    gpr::Coord x;
    gpr::FieldMatrixd C;
    double sigma2 = 10.0000000000000e-009;

    x.resize(14, 2 * 3);

    lik_gaussian.setSigma2(sigma2);

    lik_gaussian.evaluateTrainingCovarianceMatrix(x, C);

    for (gpr::Index_t i = 0; i < C.rows(); ++i) {
        for (gpr::Index_t j = 0; j < C.cols(); ++j) {
            if (i == j) {
                EXPECT_LE(fabs(C(i, j) - sigma2), threshold)
                    << "Value of `C` is not equal to the expected one.";
            } else {
                EXPECT_LE(fabs(C(i, j)), threshold)
                    << "Value of `C` is not equal to the expected one.";
            }
        }
    }
}

TEST_F(LikGaussianTest, DiagonalRetainsPermutedVirtualAndRobustChannels)
{
    gpr::Coord geometries(2, 3);
    geometries << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;
    gpr::Coord rows(5, 4);
    rows << 4, 5, 6, 2, 1, 2, 3, 0, 1, 2, 3, 1,
        0, 0, 0, 0, 4, 5, 6, 0;
    lik_gaussian.setSigma2(0.125);
    lik_gaussian.setGeometryExtraNoise(geometries,
                                       (Eigen::Vector2d() << 0.5, 0.75).finished());
    lik_gaussian.setVirtualGeometryNoise(geometries.topRows(1), 0.25);
    Eigen::VectorXd expected(5);
    expected << 0.875, 1000000.625, 0.875, 0.125, 0.875;
    EXPECT_EQ(lik_gaussian.evaluateTrainingVariance(rows), expected);
    gpr::FieldMatrixd matrix;
    lik_gaussian.evaluateTrainingCovarianceMatrix(rows, matrix);
    EXPECT_EQ(matrix, Eigen::MatrixXd(expected.asDiagonal()));

    EXPECT_EQ(lik_gaussian.evaluateTrainingVariance(rows.topRows(1)),
              expected.head(1));
    EXPECT_EQ(lik_gaussian.evaluateTrainingVariance(gpr::Coord(0, 4)).size(), 0);
}

} /* namespace tests */
} /* namespace gpr */
