// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <memory>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/Matern52.h"
#include "../../../gpr/covariance_functions/SpectralMaternPullbackKernel.h"

namespace {

/// Smooth nonlinear rank-deficient descriptor chart on R^3 -> R^2:
/// Phi(x) = [r^2, sin(x0) + 0.5*x1^2] so ker(DPhi) is non-trivial everywhere.
class NonlinearRankDeficientChart final
    : public gpr::geometry::CoordinateChart {
public:
    NonlinearRankDeficientChart()
        : anchor_(Eigen::Vector3d(0.4, -0.3, 0.7)),
          basis_(Eigen::MatrixXd::Identity(3, 2)),
          projector_(basis_ * basis_.transpose())
    {
    }

    [[nodiscard]] Eigen::Index rank() const noexcept override
    {
        return 2;
    }
    [[nodiscard]] const Eigen::VectorXd& anchor() const noexcept override
    {
        return anchor_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentBasis() const noexcept override
    {
        return basis_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentProjector()
        const noexcept override
    {
        return projector_;
    }
    [[nodiscard]] Eigen::VectorXd coordinates(
        const Eigen::VectorXd& cartesian) const override
    {
        Eigen::VectorXd z(2);
        z(0) = cartesian.squaredNorm();
        z(1) = std::sin(cartesian(0)) + 0.5 * cartesian(1) * cartesian(1);
        return z;
    }
    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd& cartesian) const override
    {
        Eigen::MatrixXd j(2, 3);
        j(0, 0) = 2.0 * cartesian(0);
        j(0, 1) = 2.0 * cartesian(1);
        j(0, 2) = 2.0 * cartesian(2);
        j(1, 0) = std::cos(cartesian(0));
        j(1, 1) = cartesian(1);
        j(1, 2) = 0.0;
        return j;
    }

private:
    Eigen::VectorXd anchor_;
    Eigen::MatrixXd basis_;
    Eigen::MatrixXd projector_;
};

std::shared_ptr<const gpr::geometry::AffineCoordinateChart> identityChart3D()
{
    Eigen::VectorXd anchor = Eigen::VectorXd::Zero(3);
    Eigen::MatrixXd constraints(0, 3);
    return std::make_shared<gpr::geometry::AffineCoordinateChart>(anchor,
                                                                  constraints);
}

Eigen::MatrixXd samplePositions3D()
{
    Eigen::MatrixXd pos(4, 3);
    pos << 0.40, -0.30, 0.70, 0.65, 0.10, 0.45, -0.25, 0.55, 0.80, 0.15, -0.60,
        0.20;
    return pos;
}

}  // namespace

TEST(SpectralMaternPullbackKernelTest, MatchesMatern52WhenUnscaledAndNoResidual)
{
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D();

    gpr::SpectralMaternPullbackKernel::Config cfg;
    cfg.magnitude_variance = 1.9;
    cfg.length_scale = 0.85;
    cfg.smoothness = gpr::SpectralMaternPullbackKernel::Smoothness::Matern52;
    cfg.chart_scale = 1.0;
    cfg.residual_variance = 0.0;

    const gpr::SpectralMaternPullbackKernel spectral(chart, cfg);
    const gpr::Matern52 ref(chart, cfg.magnitude_variance, cfg.length_scale);

    const Eigen::MatrixXd k_spec = spectral.jointEnergyGradientCovariance(pos);
    const Eigen::MatrixXd k_ref = ref.jointEnergyGradientCovariance(pos);
    EXPECT_TRUE(k_spec.isApprox(k_ref, 1.0e-12));
}

TEST(SpectralMaternPullbackKernelTest,
     JointTensorsAreSymmetricPsdAndNullspaceResidualRestoresFullRank)
{
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D();

    // Pure pullback on rank-2 chart in R^3 has singular single-point force
    // block
    gpr::SpectralMaternPullbackKernel::Config pure_cfg;
    pure_cfg.magnitude_variance = 2.0;
    pure_cfg.length_scale = 0.75;
    pure_cfg.smoothness =
        gpr::SpectralMaternPullbackKernel::Smoothness::Matern72;
    pure_cfg.residual_variance = 0.0;

    const gpr::SpectralMaternPullbackKernel pure_kernel(chart, pure_cfg);
    const Eigen::MatrixXd g_pure =
        pure_kernel.localGradientMetric(pos.row(0).transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_pure(g_pure);
    ASSERT_EQ(es_pure.info(), Eigen::Success);
    EXPECT_NEAR(es_pure.eigenvalues()(0), 0.0, 1.0e-12);
    EXPECT_GT(es_pure.eigenvalues()(1), 1.0e-4);

    // Adding nullspace-completing residual makes the local metric & full Gram
    // SPD
    gpr::SpectralMaternPullbackKernel::Config reg_cfg = pure_cfg;
    reg_cfg.residual_variance = 0.15;
    reg_cfg.residual_length_scale = 1.2;

    const gpr::SpectralMaternPullbackKernel reg_kernel(chart, reg_cfg);
    const Eigen::MatrixXd g_reg =
        reg_kernel.localGradientMetric(pos.row(0).transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_reg(g_reg);
    ASSERT_EQ(es_reg.info(), Eigen::Success);
    EXPECT_GT(es_reg.eigenvalues()(0), 0.1);
    EXPECT_GT(reg_kernel.effectiveMetricRegularization(), 0.0);

    // Full joint [E; G] covariance is symmetric strictly positive definite
    const Eigen::MatrixXd k_joint =
        reg_kernel.jointEnergyGradientCovariance(pos);
    EXPECT_TRUE(k_joint.isApprox(k_joint.transpose(), 1.0e-12));
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_joint(k_joint);
    ASSERT_EQ(es_joint.info(), Eigen::Success);
    EXPECT_GT(es_joint.eigenvalues()(0), 1.0e-6);

    // Physical [E; F] tensor matches sign flip of E-G / G-E blocks
    const Eigen::MatrixXd k_ef = reg_kernel.jointEnergyForceCovariance(pos);
    EXPECT_TRUE(k_ef.isApprox(k_ef.transpose(), 1.0e-12));
    EXPECT_TRUE(k_ef.topLeftCorner(4, 4).isApprox(k_joint.topLeftCorner(4, 4)));
    EXPECT_TRUE(
        k_ef.topRightCorner(4, 12).isApprox(-k_joint.topRightCorner(4, 12)));
}

TEST(SpectralMaternPullbackKernelTest,
     DifferentialBlocksMatchCartesianFiniteDifferences)
{
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd left = samplePositions3D().topRows(2);
    const Eigen::MatrixXd right = samplePositions3D().bottomRows(2);
    const double h = 1.0e-6;

    for (const auto smooth:
         {gpr::SpectralMaternPullbackKernel::Smoothness::Matern52,
          gpr::SpectralMaternPullbackKernel::Smoothness::Matern72}) {
        gpr::SpectralMaternPullbackKernel::Config cfg;
        cfg.magnitude_variance = 1.6;
        cfg.length_scale = 0.9;
        cfg.smoothness = smooth;
        cfg.residual_variance = 0.2;
        cfg.residual_length_scale = 1.1;
        const gpr::SpectralMaternPullbackKernel kernel(chart, cfg);

        for (Eigen::Index d = 0; d < 3; ++d) {
            Eigen::MatrixXd rp = right;
            Eigen::MatrixXd rm = right;
            rp.col(d).array() += h;
            rm.col(d).array() -= h;
            const Eigen::MatrixXd fd_eg =
                (kernel.covarianceBlock(left, rp, -1, -1) -
                 kernel.covarianceBlock(left, rm, -1, -1)) /
                (2.0 * h);
            EXPECT_TRUE(kernel.covarianceBlock(left, right, -1, d)
                            .isApprox(fd_eg, 1.0e-6));

            for (Eigen::Index d2 = 0; d2 < 3; ++d2) {
                Eigen::MatrixXd lp = left;
                Eigen::MatrixXd lm = left;
                lp.col(d2).array() += h;
                lm.col(d2).array() -= h;
                const Eigen::MatrixXd fd_gg =
                    (kernel.covarianceBlock(lp, right, -1, d) -
                     kernel.covarianceBlock(lm, right, -1, d)) /
                    (2.0 * h);
                EXPECT_TRUE(kernel.covarianceBlock(left, right, d2, d)
                                .isApprox(fd_gg, 1.0e-6));
            }
        }
    }
}

TEST(SpectralMaternPullbackKernelTest,
     ExactLogHyperparameterDerivativesMatchFiniteDifferences)
{
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D();
    const double eps = 1.0e-6;

    for (const auto smooth:
         {gpr::SpectralMaternPullbackKernel::Smoothness::Matern52,
          gpr::SpectralMaternPullbackKernel::Smoothness::Matern72}) {
        gpr::SpectralMaternPullbackKernel::Config cfg;
        cfg.magnitude_variance = 1.8;
        cfg.length_scale = 0.72;
        cfg.smoothness = smooth;
        cfg.residual_variance = 0.12;
        cfg.residual_length_scale = 1.3;

        gpr::SpectralMaternPullbackKernel kernel(chart, cfg);

        // 1. dK / d(log sigma_f^2)
        kernel.setDerivative(gpr::SpectralMaternPullbackKernel::Derivative::
                                 LogMagnitudeVariance);
        const Eigen::MatrixXd dk_dlogsf2 =
            kernel.jointEnergyGradientCovariance(pos);

        gpr::SpectralMaternPullbackKernel kp(chart, cfg);
        gpr::SpectralMaternPullbackKernel km(chart, cfg);
        kp.setMagnitudeVariance(cfg.magnitude_variance * std::exp(eps));
        km.setMagnitudeVariance(cfg.magnitude_variance * std::exp(-eps));
        const Eigen::MatrixXd fd_sf2 = (kp.jointEnergyGradientCovariance(pos) -
                                        km.jointEnergyGradientCovariance(pos)) /
                                       (2.0 * eps);
        EXPECT_TRUE(dk_dlogsf2.isApprox(fd_sf2, 1.0e-6));

        // 2. dK / d(log ell) across ALL [E; G] blocks including diagonal q = 0!
        kernel.setDerivative(
            gpr::SpectralMaternPullbackKernel::Derivative::LogLengthScale);
        const Eigen::MatrixXd dk_dlogl =
            kernel.jointEnergyGradientCovariance(pos);

        gpr::SpectralMaternPullbackKernel lp(chart, cfg);
        gpr::SpectralMaternPullbackKernel lm(chart, cfg);
        lp.setLengthScale(cfg.length_scale * std::exp(eps));
        lm.setLengthScale(cfg.length_scale * std::exp(-eps));
        const Eigen::MatrixXd fd_l = (lp.jointEnergyGradientCovariance(pos) -
                                      lm.jointEnergyGradientCovariance(pos)) /
                                     (2.0 * eps);
        EXPECT_TRUE(dk_dlogl.isApprox(fd_l, 1.0e-6));

        // 3. dK / d(log sigma_perp^2)
        kernel.setDerivative(
            gpr::SpectralMaternPullbackKernel::Derivative::LogResidualVariance);
        const Eigen::MatrixXd dk_dlogrsf2 =
            kernel.jointEnergyGradientCovariance(pos);

        gpr::SpectralMaternPullbackKernel rp(chart, cfg);
        gpr::SpectralMaternPullbackKernel rm(chart, cfg);
        rp.setResidualVariance(cfg.residual_variance * std::exp(eps));
        rm.setResidualVariance(cfg.residual_variance * std::exp(-eps));
        const Eigen::MatrixXd fd_rsf2 =
            (rp.jointEnergyGradientCovariance(pos) -
             rm.jointEnergyGradientCovariance(pos)) /
            (2.0 * eps);
        EXPECT_TRUE(dk_dlogrsf2.isApprox(fd_rsf2, 1.0e-6));
        EXPECT_TRUE(kernel.energyDiagonal(pos).isApprox(
            Eigen::VectorXd::Constant(pos.rows(), cfg.residual_variance),
            1.0e-12));

        // 4. dK / d(log ell_perp)
        kernel.setDerivative(gpr::SpectralMaternPullbackKernel::Derivative::
                                 LogResidualLengthScale);
        const Eigen::MatrixXd dk_dlogrl =
            kernel.jointEnergyGradientCovariance(pos);

        gpr::SpectralMaternPullbackKernel rlp(chart, cfg);
        gpr::SpectralMaternPullbackKernel rlm(chart, cfg);
        rlp.setResidualLengthScale(cfg.residual_length_scale * std::exp(eps));
        rlm.setResidualLengthScale(cfg.residual_length_scale * std::exp(-eps));
        const Eigen::MatrixXd fd_rl = (rlp.jointEnergyGradientCovariance(pos) -
                                       rlm.jointEnergyGradientCovariance(pos)) /
                                      (2.0 * eps);
        EXPECT_TRUE(dk_dlogrl.isApprox(fd_rl, 1.0e-6));
        EXPECT_TRUE(kernel.energyDiagonal(pos).isZero(1.0e-12));

        // 5. Vectorized joint cross-covariance matches scalar covarianceBlock
        //    across all 5 derivative modes.
        const Eigen::MatrixXd left = pos.topRows(2);
        const Eigen::MatrixXd right = pos.bottomRows(2);
        for (const auto mode:
             {gpr::SpectralMaternPullbackKernel::Derivative::Value,
              gpr::SpectralMaternPullbackKernel::Derivative::
                  LogMagnitudeVariance,
              gpr::SpectralMaternPullbackKernel::Derivative::LogLengthScale,
              gpr::SpectralMaternPullbackKernel::Derivative::
                  LogResidualVariance,
              gpr::SpectralMaternPullbackKernel::Derivative::
                  LogResidualLengthScale}) {
            kernel.setDerivative(mode);
            const Eigen::MatrixXd joint =
                kernel.jointEnergyGradientCrossCovariance(left, right);
            for (Eigen::Index lc = 0; lc < 4; ++lc) {
                for (Eigen::Index rc = 0; rc < 4; ++rc) {
                    const Eigen::MatrixXd scalar =
                        kernel.covarianceBlock(left, right, lc - 1, rc - 1);
                    EXPECT_TRUE(joint.block(lc * 2, rc * 2, 2, 2)
                                    .isApprox(scalar, 1.0e-12));
                }
            }
        }
    }
}

TEST(SpectralMaternPullbackKernelTest, OasResidualVarianceIsPositiveAndFinite)
{
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const double v52 = gpr::SpectralMaternPullbackKernel::oasResidualVariance(
        *chart, 2.0, 0.8, 1.2,
        gpr::SpectralMaternPullbackKernel::Smoothness::Matern52, 2);
    const double v72 = gpr::SpectralMaternPullbackKernel::oasResidualVariance(
        *chart, 2.0, 0.8, 1.2,
        gpr::SpectralMaternPullbackKernel::Smoothness::Matern72, 2);
    EXPECT_TRUE(std::isfinite(v52) && v52 > 0.0);
    EXPECT_TRUE(std::isfinite(v72) && v72 > 0.0);
    // Scaling magnitude_variance by 3 scales OAS residual variance by 3
    // exactly.
    const double v52_3x =
        gpr::SpectralMaternPullbackKernel::oasResidualVariance(
            *chart, 6.0, 0.8, 1.2,
            gpr::SpectralMaternPullbackKernel::Smoothness::Matern52, 2);
    EXPECT_NEAR(v52_3x, 3.0 * v52, 1.0e-12 * v52_3x);
}

TEST(SpectralMaternPullbackKernelTest,
     BochnerStudentTRandomFourierFeaturesConvergeToExactJointCovariance)
{
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D().topRows(3);

    for (const auto smooth:
         {gpr::SpectralMaternPullbackKernel::Smoothness::Matern52,
          gpr::SpectralMaternPullbackKernel::Smoothness::Matern72}) {
        gpr::SpectralMaternPullbackKernel::Config cfg;
        cfg.magnitude_variance = 1.5;
        cfg.length_scale = 0.85;
        cfg.smoothness = smooth;
        cfg.residual_variance = 0.25;
        cfg.residual_length_scale = 1.0;

        const gpr::SpectralMaternPullbackKernel kernel(chart, cfg);
        const Eigen::MatrixXd k_exact =
            kernel.jointEnergyGradientCovariance(pos);

        const Eigen::MatrixXd psi_coarse =
            kernel.spectralFeatureMatrix(pos, 512, 12345);
        const Eigen::MatrixXd psi_fine =
            kernel.spectralFeatureMatrix(pos, 16384, 12345);

        const double err_coarse =
            (psi_coarse * psi_coarse.transpose() - k_exact).norm() /
            k_exact.norm();
        const double err_fine =
            (psi_fine * psi_fine.transpose() - k_exact).norm() / k_exact.norm();

        EXPECT_LT(err_fine, 0.035);
        EXPECT_LT(err_fine, err_coarse);
    }
}

TEST(SpectralMaternPullbackKernelTest, RejectsInvalidConfigurationAndChannels)
{
    const auto chart = identityChart3D();
    gpr::SpectralMaternPullbackKernel::Config bad;
    bad.magnitude_variance = 0.0;
    EXPECT_THROW(gpr::SpectralMaternPullbackKernel(chart, bad),
                 std::invalid_argument);

    bad = gpr::SpectralMaternPullbackKernel::Config{};
    bad.length_scale = -1.0;
    EXPECT_THROW(gpr::SpectralMaternPullbackKernel(chart, bad),
                 std::invalid_argument);

    bad = gpr::SpectralMaternPullbackKernel::Config{};
    bad.residual_variance = -0.1;
    EXPECT_THROW(gpr::SpectralMaternPullbackKernel(chart, bad),
                 std::invalid_argument);

    const gpr::SpectralMaternPullbackKernel ok(
        chart, gpr::SpectralMaternPullbackKernel::Config{});
    Eigen::MatrixXd p = Eigen::MatrixXd::Zero(1, 3);
    EXPECT_THROW((void)ok.covarianceBlock(p, p, -2, 0), std::invalid_argument);
    EXPECT_THROW((void)ok.covarianceBlock(p, p, 0, 3), std::invalid_argument);
    EXPECT_THROW((void)ok.spectralFeatureMatrix(p, 0), std::invalid_argument);
}
