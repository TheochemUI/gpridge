// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>

#include "../../../gpr/linalg/Backend.h"

namespace {

gpr::EigenMatrix physicalLower(const gpr::EigenMatrix& factor)
{
#ifdef GPR_LINALG_SCALAPACK
    auto& state = gpr::linalg::DistributedState::instance();
    const int n = state.cached_n();
    gpr::EigenMatrix result =
        state.gather(state.cached_L(), state.cached_L_desc(), n, n, true);
    result.triangularView<Eigen::StrictlyUpper>().setZero();
    return result;
#else
    return factor;
#endif
}

}  // namespace

TEST(CovarianceEquilibration, HandlesTheFullPositiveBinary64DiagonalRange)
{
    Eigen::VectorXd diagonal(6);
    diagonal << std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::min(), std::ldexp(1.0, -101), 1.0,
        std::ldexp(1.0, 101), std::numeric_limits<double>::max();
    gpr::linalg::CovarianceEquilibration scaling;
    ASSERT_TRUE(scaling.compute(diagonal));
    for (Eigen::Index i = 0; i < diagonal.size(); ++i) {
        const double normalized = scaling.covariance(diagonal(i), i, i);
        EXPECT_GE(normalized, 1.0);
        EXPECT_LT(normalized, 4.0);
        const double root = scaling.physicalFactor(std::sqrt(normalized), i);
        EXPECT_DOUBLE_EQ(root, std::sqrt(diagonal(i)));
    }
}

TEST(CovarianceEquilibration, RejectsNonpositiveAndNonfiniteDiagonal)
{
    for (double value: {0.0, -1.0, std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::quiet_NaN()}) {
        const Eigen::VectorXd diagonal = Eigen::VectorXd::Constant(2, value);
        gpr::linalg::CovarianceEquilibration scaling;
        EXPECT_FALSE(scaling.compute(diagonal));
    }
}

TEST(CovarianceEquilibration,
     PreservesPhysicalPosteriorWithZeroEnergyAndLargeForces)
{
    constexpr int n = 7;
    const std::array<int, n> units = {-450, 450, -200, 200, -100, 100, 0};
    const Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(n, 0.1, 0.7);
    const gpr::EigenMatrix base =
        2.0 * gpr::EigenMatrix::Identity(n, n) + v * v.transpose();
    Eigen::VectorXd target(n);
    target << 0.0, 1.0, -2.0, 3.0, -4.0, 5.0, -6.0;
    const Eigen::VectorXd cross = 0.25 * v;
    gpr::EigenMatrix covariance(n, n);
    Eigen::VectorXd physical_target(n), physical_cross(n);
    for (int j = 0; j < n; ++j) {
        physical_target(j) = std::scalbn(target(j), units[j]);
        physical_cross(j) = std::scalbn(cross(j), units[j]);
        for (int i = 0; i < n; ++i)
            covariance(i, j) = std::scalbn(base(i, j), units[i] + units[j]);
    }

    gpr::EigenMatrix factor;
    ASSERT_TRUE(gpr::linalg::cholesky(covariance, factor));
    const Eigen::VectorXd alpha = gpr::linalg::back_solve(
        factor, gpr::linalg::forward_solve(factor, physical_target));
    const Eigen::VectorXd projection =
        gpr::linalg::forward_solve(factor, physical_cross);
    const Eigen::LLT<gpr::EigenMatrix> reference(base);
    ASSERT_EQ(reference.info(), Eigen::Success);
    EXPECT_NEAR(physical_cross.dot(alpha), cross.dot(reference.solve(target)),
                2e-13);
    EXPECT_NEAR(1.0 - projection.squaredNorm(),
                1.0 - cross.dot(reference.solve(cross)), 2e-13);
    EXPECT_NEAR(physical_target.dot(alpha), target.dot(reference.solve(target)),
                2e-12);

    gpr::EigenMatrix lower = physicalLower(factor);
    const double physical_logdet = lower.diagonal().array().log().sum();
    double log_units = 0.0;
    for (int i = 0; i < n; ++i) {
        log_units += units[i] * std::log(2.0);
        for (int j = 0; j <= i; ++j)
            lower(i, j) = std::scalbn(lower(i, j), -units[i]);
    }
    EXPECT_LT((lower * lower.transpose() - base).cwiseAbs().maxCoeff(), 2e-13);
    EXPECT_NEAR(
        physical_logdet,
        reference.matrixLLT().diagonal().array().log().sum() + log_units,
        2e-12);
}
