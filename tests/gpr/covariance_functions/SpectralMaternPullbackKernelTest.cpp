// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <utility>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/Matern52.h"
#include "../../../gpr/covariance_functions/RgdescPullbackChart.h"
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

/// Instrumenting wrapper counting every coordinate and Jacobian evaluation.
class CountingChart final : public gpr::geometry::CoordinateChart {
public:
    explicit CountingChart(
        std::shared_ptr<const gpr::geometry::CoordinateChart> inner)
        : inner_(std::move(inner))
    {
    }

    void resetCounts() const noexcept
    {
        coord_calls_.store(0, std::memory_order_relaxed);
        jacobian_calls_.store(0, std::memory_order_relaxed);
    }

    [[nodiscard]] std::size_t coordinateCalls() const noexcept
    {
        return coord_calls_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::size_t jacobianCalls() const noexcept
    {
        return jacobian_calls_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] Eigen::Index rank() const noexcept override
    {
        return inner_->rank();
    }
    [[nodiscard]] const Eigen::VectorXd& anchor() const noexcept override
    {
        return inner_->anchor();
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentBasis() const noexcept override
    {
        return inner_->tangentBasis();
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentProjector()
        const noexcept override
    {
        return inner_->tangentProjector();
    }
    [[nodiscard]] Eigen::VectorXd coordinates(
        const Eigen::VectorXd& cartesian) const override
    {
        coord_calls_.fetch_add(1, std::memory_order_relaxed);
        return inner_->coordinates(cartesian);
    }
    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd& cartesian) const override
    {
        jacobian_calls_.fetch_add(1, std::memory_order_relaxed);
        return inner_->jacobian(cartesian);
    }

private:
    std::shared_ptr<const gpr::geometry::CoordinateChart> inner_;
    mutable std::atomic<std::size_t> coord_calls_{0};
    mutable std::atomic<std::size_t> jacobian_calls_{0};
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

Eigen::VectorXd sampleTargetsEnergyForce()
{
    Eigen::VectorXd y(16);
    y << 0.85, -0.42, 1.15, -0.18, -0.64, 0.31, 0.72, -0.95, 0.48, -0.53, 0.27,
        0.81, -0.39, 0.66, -0.24, 0.55;
    return y;
}

Eigen::MatrixXd samplePositions3D12()
{
    Eigen::MatrixXd pos(12, 3);
    pos << 0.40, -0.30, 0.70, 0.65, 0.10, 0.45, -0.25, 0.55, 0.80, 0.15, -0.60,
        0.20, -0.70, -0.25, -0.35, 0.50, 0.65, -0.20, -0.45, 0.15, -0.75, 0.25,
        -0.45, -0.55, 0.80, -0.10, 0.10, -0.15, 0.75, -0.15, -0.60, -0.50, 0.50,
        0.05, 0.20, -0.85;
    return pos;
}

/// Smooth conservative PES combining a dominant NonlinearRankDeficientChart
/// pullback potential with a smaller nullspace-sensitive Cartesian term, packed
/// in physical [E; F] observation order (F = -grad E).
Eigen::VectorXd evaluateNonlinearConservativePes(
    const Eigen::MatrixXd& positions, double amplitude,
    double energy_noise_amp = 0.0, double force_noise_amp = 0.0)
{
    const Eigen::Index n = positions.rows();
    const Eigen::Index dim = positions.cols();
    Eigen::VectorXd y((1 + dim) * n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double x0 = positions(i, 0);
        const double x1 = positions(i, 1);
        const double x2 = positions(i, 2);
        const double phi0 = x0 * x0 + x1 * x1 + x2 * x2;
        const double phi1 = std::sin(x0) + 0.5 * x1 * x1;

        const double e_val =
            amplitude * (1.8 * std::cos(0.9 * phi0) +
                         1.2 * std::sin(1.1 * phi1) + 0.25 * std::sin(1.4 * x2));
        const double dphi0_coeff = -1.8 * 0.9 * std::sin(0.9 * phi0);
        const double dphi1_coeff = 1.2 * 1.1 * std::cos(1.1 * phi1);
        const double g0 =
            amplitude * (dphi0_coeff * 2.0 * x0 + dphi1_coeff * std::cos(x0));
        const double g1 =
            amplitude * (dphi0_coeff * 2.0 * x1 + dphi1_coeff * x1);
        const double g2 =
            amplitude * (dphi0_coeff * 2.0 * x2 + 0.25 * 1.4 * std::cos(1.4 * x2));

        const double e_noise =
            energy_noise_amp * std::sin(3.7 * static_cast<double>(i + 1));
        y(i) = e_val + e_noise;
        const double g_vec[3] = {g0, g1, g2};
        for (Eigen::Index d = 0; d < dim; ++d) {
            const Eigen::Index row = (1 + d) * n + i;
            const double f_noise =
                force_noise_amp *
                std::cos(2.9 * static_cast<double>(row + 1));
            y(row) = -g_vec[d] + f_noise;
        }
    }
    return y;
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

TEST(SpectralMaternPullbackKernelTest,
     PreparedJointEvaluatesChartOnceAndZeroTimesAcrossHyperparameterSweeps)
{
    const auto base_chart = std::make_shared<NonlinearRankDeficientChart>();
    const auto counting_chart = std::make_shared<CountingChart>(base_chart);
    const Eigen::MatrixXd pos = samplePositions3D();
    const Eigen::VectorXd targets = sampleTargetsEnergyForce();

    gpr::SpectralMaternPullbackKernel::Config cfg;
    cfg.magnitude_variance = 1.6;
    cfg.length_scale = 0.85;
    cfg.smoothness = gpr::SpectralMaternPullbackKernel::Smoothness::Matern52;
    cfg.residual_variance = 0.14;
    cfg.residual_length_scale = 1.1;

    const gpr::SpectralMaternPullbackKernel kernel(counting_chart, cfg);
    // Construction evaluates anchor Jacobian once for scale/OAS calibration.
    EXPECT_EQ(counting_chart->coordinateCalls(), 0U);
    EXPECT_EQ(counting_chart->jacobianCalls(), 1U);

    counting_chart->resetCounts();
    const auto prepared = kernel.prepareJoint(pos);

    ASSERT_TRUE(prepared.valid());
    EXPECT_EQ(prepared.n, pos.rows());
    EXPECT_EQ(prepared.dim, pos.cols());
    EXPECT_EQ(prepared.chart_dim, base_chart->rank());
    EXPECT_DOUBLE_EQ(prepared.chart_scale, kernel.chartScale());
    EXPECT_GT(prepared.anchor_oas_residual, 0.0);
    EXPECT_EQ(prepared.pairs.size(), static_cast<std::size_t>(pos.rows()) *
                                         static_cast<std::size_t>(pos.rows() + 1) /
                                         2U);
    // prepareJoint evaluates coordinates and jacobian exactly n times.
    EXPECT_EQ(counting_chart->coordinateCalls(),
              static_cast<std::size_t>(pos.rows()));
    EXPECT_EQ(counting_chart->jacobianCalls(),
              static_cast<std::size_t>(pos.rows()));

    // Repeated hyperparameter sweeps via withHyperparameters make ZERO extra
    // chart evaluations across fused covariance, single covariance, OAS, and
    // analytical NLML calls.
    const double sf2_grid[] = {0.7, 1.9, 3.4};
    const double ell_grid[] = {0.45, 0.95, 1.8};
    const double rsf2_grid[] = {0.0, 0.08, 0.25};
    const double rell_grid[] = {0.6, 1.25, 2.1};

    for (std::size_t idx = 0; idx < 3U; ++idx) {
        const auto swept = kernel.withHyperparameters(
            sf2_grid[idx], ell_grid[idx], rsf2_grid[idx], rell_grid[idx]);
        EXPECT_DOUBLE_EQ(swept.chartScale(), kernel.chartScale());

        const auto fused =
            swept.jointEnergyForceCovarianceAndDerivatives(prepared);
        EXPECT_EQ(fused.value.rows(), (1 + pos.cols()) * pos.rows());
        EXPECT_EQ(fused.d_log_sf2.rows(), fused.value.rows());
        EXPECT_EQ(fused.d_log_ell.rows(), fused.value.rows());
        EXPECT_EQ(fused.d_log_residual_sf2.rows(), fused.value.rows());
        EXPECT_EQ(fused.d_log_residual_ell.rows(), fused.value.rows());

        const Eigen::MatrixXd k_eg =
            swept.jointEnergyGradientCovariance(prepared);
        const Eigen::MatrixXd k_ef = swept.jointEnergyForceCovariance(prepared);
        EXPECT_EQ(k_eg.rows(), fused.value.rows());
        EXPECT_EQ(k_ef.rows(), fused.value.rows());

        const auto nlml =
            swept.evaluateNlmlAndGradient(prepared, targets, 1.0e-3, 2.0e-3);
        EXPECT_TRUE(nlml.spd);
        EXPECT_TRUE(std::isfinite(nlml.nlml));
        EXPECT_TRUE(nlml.grad.allFinite());

        const double oas_cached =
            gpr::SpectralMaternPullbackKernel::oasResidualVariance(
                prepared, sf2_grid[idx], ell_grid[idx], rell_grid[idx],
                swept.smoothness());
        EXPECT_TRUE(std::isfinite(oas_cached) && oas_cached > 0.0);
    }

    EXPECT_EQ(counting_chart->coordinateCalls(),
              static_cast<std::size_t>(pos.rows()));
    EXPECT_EQ(counting_chart->jacobianCalls(),
              static_cast<std::size_t>(pos.rows()));

    // Mismatched chart_scale or invalid prepared cache must throw
    // std::invalid_argument.
    gpr::SpectralMaternPullbackKernel::Config mismatch_cfg = cfg;
    mismatch_cfg.chart_scale = kernel.chartScale() * 2.0;
    const gpr::SpectralMaternPullbackKernel mismatched_kernel(base_chart,
                                                              mismatch_cfg);
    EXPECT_THROW((void)mismatched_kernel.jointEnergyGradientCovariance(prepared),
                 std::invalid_argument);
    EXPECT_THROW((void)mismatched_kernel.jointEnergyForceCovariance(prepared),
                 std::invalid_argument);
    EXPECT_THROW(
        (void)mismatched_kernel.jointEnergyForceCovarianceAndDerivatives(
            prepared),
        std::invalid_argument);
    EXPECT_THROW((void)mismatched_kernel.evaluateNlmlAndGradient(
                     prepared, targets, 1.0e-3, 2.0e-3),
                 std::invalid_argument);

    const gpr::SpectralMaternPullbackKernel::PreparedPullbackJoint empty_cache;
    EXPECT_FALSE(empty_cache.valid());
    EXPECT_THROW((void)kernel.jointEnergyForceCovariance(empty_cache),
                 std::invalid_argument);
    EXPECT_THROW(
        (void)kernel.jointEnergyForceCovarianceAndDerivatives(empty_cache),
        std::invalid_argument);

    // Zero-row position matrix prepares cleanly and evaluates to 0x0.
    const Eigen::MatrixXd zero_pos(0, 3);
    const auto prepared_zero = kernel.prepareJoint(zero_pos);
    EXPECT_TRUE(prepared_zero.valid());
    EXPECT_EQ(kernel.jointEnergyForceCovariance(prepared_zero).rows(), 0);
    const auto nlml_zero = kernel.evaluateNlmlAndGradient(
        prepared_zero, Eigen::VectorXd(0), 1.0e-3, 1.0e-3);
    EXPECT_TRUE(nlml_zero.spd);
    EXPECT_DOUBLE_EQ(nlml_zero.nlml, 0.0);
    EXPECT_TRUE(nlml_zero.grad.isZero(0.0));
}

TEST(SpectralMaternPullbackKernelTest,
     PreparedAndFusedAssemblyMatchUncachedAcrossAllDerivativesAndSmoothness)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D();

    for (const auto smooth:
         {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
        for (const double residual_var: {0.17, 0.0}) {
            Kernel::Config cfg;
            cfg.magnitude_variance = 1.85;
            cfg.length_scale = 0.74;
            cfg.smoothness = smooth;
            cfg.residual_variance = residual_var;
            cfg.residual_length_scale = 1.22;

            Kernel kernel(chart, cfg);
            const auto prepared = kernel.prepareJoint(pos);
            const auto fused =
                kernel.jointEnergyForceCovarianceAndDerivatives(prepared);

            // Set stateful derivative_ to a non-Value mode to verify cached
            // methods default to Derivative::None (Value) independently.
            kernel.setDerivative(Kernel::Derivative::LogLengthScale);

            const Kernel::Derivative modes[] = {
                Kernel::Derivative::None,
                Kernel::Derivative::LogMagnitudeVariance,
                Kernel::Derivative::LogLengthScale,
                Kernel::Derivative::LogResidualVariance,
                Kernel::Derivative::LogResidualLengthScale,
            };
            const Eigen::MatrixXd* fused_ptrs[] = {
                &fused.value,
                &fused.d_log_sf2,
                &fused.d_log_ell,
                &fused.d_log_residual_sf2,
                &fused.d_log_residual_ell,
            };

            for (std::size_t k = 0; k < 5U; ++k) {
                Kernel uncached(chart, cfg);
                uncached.setDerivative(modes[k]);
                const Eigen::MatrixXd k_eg_uncached =
                    uncached.jointEnergyGradientCovariance(pos);
                const Eigen::MatrixXd k_ef_uncached =
                    uncached.jointEnergyForceCovariance(pos);

                const Eigen::MatrixXd k_eg_cached =
                    (k == 0U)
                        ? kernel.jointEnergyGradientCovariance(prepared)
                        : kernel.jointEnergyGradientCovariance(prepared,
                                                               modes[k]);
                const Eigen::MatrixXd k_ef_cached =
                    (k == 0U)
                        ? kernel.jointEnergyForceCovariance(prepared)
                        : kernel.jointEnergyForceCovariance(prepared, modes[k]);

                EXPECT_LT((k_eg_cached - k_eg_uncached).cwiseAbs().maxCoeff(),
                          1.0e-13);
                EXPECT_LT((k_ef_cached - k_ef_uncached).cwiseAbs().maxCoeff(),
                          1.0e-13);
                EXPECT_LT((*fused_ptrs[k] - k_ef_uncached).cwiseAbs().maxCoeff(),
                          1.0e-13);

                EXPECT_LT(
                    (k_eg_cached - k_eg_cached.transpose()).cwiseAbs().maxCoeff(),
                    1.0e-14);
                EXPECT_LT(
                    (k_ef_cached - k_ef_cached.transpose()).cwiseAbs().maxCoeff(),
                    1.0e-14);
                EXPECT_LT((*fused_ptrs[k] - fused_ptrs[k]->transpose())
                              .cwiseAbs()
                              .maxCoeff(),
                          1.0e-14);
            }
        }
    }
}

TEST(SpectralMaternPullbackKernelTest,
     EvaluateNlmlAndGradientMatchesCentralFiniteDifferences)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D();
    const Eigen::VectorXd y = sampleTargetsEnergyForce();
    const double energy_noise_var = 2.5e-3;
    const double force_noise_var = 6.0e-3;

    for (const auto smooth:
         {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
        Kernel::Config cfg;
        cfg.magnitude_variance = 1.75;
        cfg.length_scale = 0.82;
        cfg.smoothness = smooth;
        cfg.residual_variance = 0.19;
        cfg.residual_length_scale = 1.15;

        const Kernel kernel(chart, cfg);
        const auto prepared = kernel.prepareJoint(pos);
        const auto eval = kernel.evaluateNlmlAndGradient(
            prepared, y, energy_noise_var, force_noise_var);

        ASSERT_TRUE(eval.spd);
        EXPECT_TRUE(std::isfinite(eval.nlml));
        EXPECT_TRUE(std::isfinite(eval.log_det));
        EXPECT_TRUE(eval.grad.allFinite());

        // Cross-check exact NLML value against independent Eigen LLT solve.
        Eigen::MatrixXd k_ref = kernel.jointEnergyForceCovariance(pos);
        k_ref.diagonal().head(pos.rows()).array() += energy_noise_var;
        k_ref.diagonal().tail(y.size() - pos.rows()).array() += force_noise_var;
        const Eigen::LLT<Eigen::MatrixXd> llt_ref(k_ref);
        ASSERT_EQ(llt_ref.info(), Eigen::Success);
        const double log_det_ref =
            2.0 * llt_ref.matrixLLT().diagonal().array().log().sum();
        const double nlml_ref =
            0.5 * (y.dot(llt_ref.solve(y)) + log_det_ref +
                   static_cast<double>(y.size()) *
                       std::log(2.0 * std::numbers::pi_v<double>));
        EXPECT_NEAR(eval.log_det, log_det_ref, 1.0e-12);
        EXPECT_NEAR(eval.nlml, nlml_ref, 1.0e-12);

        // 4th-order Richardson-extrapolated central finite differences wrt
        // (log_sf2, log_ell, log_rsf2, log_rell) eliminate O(eps^2) truncation
        // on the stiff Cholesky data-fit term while avoiding 1/eps roundoff.
        const auto eval_at = [&](double sf2, double ell, double rsf2,
                                 double rell) {
            return kernel.withHyperparameters(sf2, ell, rsf2, rell)
                .evaluateNlmlAndGradient(prepared, y, energy_noise_var,
                                         force_noise_var)
                .nlml;
        };
        const auto richardson_fd = [&](auto&& eval_scaled) {
            const double h = 1.0e-4;
            const double h2 = 0.5 * h;
            const double d_h =
                (eval_scaled(std::exp(h)) - eval_scaled(std::exp(-h))) /
                (2.0 * h);
            const double d_h2 =
                (eval_scaled(std::exp(h2)) - eval_scaled(std::exp(-h2))) /
                (2.0 * h2);
            return (4.0 * d_h2 - d_h) / 3.0;
        };

        const double fd_sf2 = richardson_fd([&](double s) {
            return eval_at(cfg.magnitude_variance * s, cfg.length_scale,
                           cfg.residual_variance, cfg.residual_length_scale);
        });
        const double fd_ell = richardson_fd([&](double s) {
            return eval_at(cfg.magnitude_variance, cfg.length_scale * s,
                           cfg.residual_variance, cfg.residual_length_scale);
        });
        const double fd_rsf2 = richardson_fd([&](double s) {
            return eval_at(cfg.magnitude_variance, cfg.length_scale,
                           cfg.residual_variance * s,
                           cfg.residual_length_scale);
        });
        const double fd_rell = richardson_fd([&](double s) {
            return eval_at(cfg.magnitude_variance, cfg.length_scale,
                           cfg.residual_variance,
                           cfg.residual_length_scale * s);
        });

        EXPECT_NEAR(eval.grad(0), fd_sf2,
                    1.0e-7 * std::max(1.0, std::abs(fd_sf2)));
        EXPECT_NEAR(eval.grad(1), fd_ell,
                    1.0e-7 * std::max(1.0, std::abs(fd_ell)));
        EXPECT_NEAR(eval.grad(2), fd_rsf2,
                    1.0e-7 * std::max(1.0, std::abs(fd_rsf2)));
        EXPECT_NEAR(eval.grad(3), fd_rell,
                    1.0e-7 * std::max(1.0, std::abs(fd_rell)));

        // Zero-residual regime: residual gradients vanish identically and
        // pullback gradients still match Richardson central finite differences.
        const auto no_res = kernel.withHyperparameters(
            cfg.magnitude_variance, cfg.length_scale, 0.0,
            cfg.residual_length_scale);
        const auto eval_no_res = no_res.evaluateNlmlAndGradient(
            prepared, y, energy_noise_var, force_noise_var);
        ASSERT_TRUE(eval_no_res.spd);
        EXPECT_DOUBLE_EQ(eval_no_res.grad(2), 0.0);
        EXPECT_DOUBLE_EQ(eval_no_res.grad(3), 0.0);
        const double fd_no_res_sf2 = richardson_fd([&](double s) {
            return eval_at(cfg.magnitude_variance * s, cfg.length_scale, 0.0,
                           cfg.residual_length_scale);
        });
        const double fd_no_res_ell = richardson_fd([&](double s) {
            return eval_at(cfg.magnitude_variance, cfg.length_scale * s, 0.0,
                           cfg.residual_length_scale);
        });
        EXPECT_NEAR(eval_no_res.grad(0), fd_no_res_sf2,
                    1.0e-7 * std::max(1.0, std::abs(fd_no_res_sf2)));
        EXPECT_NEAR(eval_no_res.grad(1), fd_no_res_ell,
                    1.0e-7 * std::max(1.0, std::abs(fd_no_res_ell)));
    }

    // Non-SPD detection and input validation.
    Kernel::Config singular_cfg;
    singular_cfg.magnitude_variance = 1.5;
    singular_cfg.length_scale = 0.8;
    singular_cfg.residual_variance = 0.0;
    const Kernel singular_kernel(chart, singular_cfg);
    const auto prepared_sing = singular_kernel.prepareJoint(pos);
    const auto non_spd =
        singular_kernel.evaluateNlmlAndGradient(prepared_sing, y, 0.0, 0.0);
    EXPECT_FALSE(non_spd.spd);
    EXPECT_FALSE(std::isfinite(non_spd.nlml));

    EXPECT_THROW((void)singular_kernel.evaluateNlmlAndGradient(
                     prepared_sing, Eigen::VectorXd::Zero(3), 1.0e-3, 1.0e-3),
                 std::invalid_argument);
    EXPECT_THROW((void)singular_kernel.evaluateNlmlAndGradient(
                     prepared_sing, y, -1.0e-3, 1.0e-3),
                 std::invalid_argument);
    EXPECT_THROW((void)singular_kernel.evaluateNlmlAndGradient(
                     prepared_sing, y, 1.0e-3, -1.0e-3),
                 std::invalid_argument);
    Eigen::VectorXd bad_y = y;
    bad_y(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)singular_kernel.evaluateNlmlAndGradient(
                     prepared_sing, bad_y, 1.0e-3, 1.0e-3),
                 std::invalid_argument);
}

TEST(SpectralMaternPullbackKernelTest,
     OasResidualInitializationProducesFullRankSpdGramOnRankDeficientChart)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = samplePositions3D();
    const Eigen::VectorXd y = sampleTargetsEnergyForce();

    for (const auto smooth:
         {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
        Kernel::Config pure_cfg;
        pure_cfg.magnitude_variance = 2.1;
        pure_cfg.length_scale = 0.85;
        pure_cfg.smoothness = smooth;
        pure_cfg.residual_variance = 0.0;
        pure_cfg.residual_length_scale = 1.15;

        const Kernel pure_kernel(chart, pure_cfg);
        const auto prepared = pure_kernel.prepareJoint(pos);

        // Pure pullback on rank-2 chart in R^3 has an n-dimensional force
        // nullspace (ker(J(x_i)) != {0} at every configuration i).
        const Eigen::MatrixXd k_pure =
            pure_kernel.jointEnergyForceCovariance(prepared);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_pure(k_pure);
        ASSERT_EQ(es_pure.info(), Eigen::Success);
        EXPECT_LE(es_pure.eigenvalues()(0), 1.0e-11);
        EXPECT_LE(es_pure.eigenvalues()(pos.rows() - 1), 1.0e-11);

        // Parameter-free OAS residual initialization matches prepared-cache
        // OAS helper identically and restores a strictly SPD full-rank Gram
        // matrix even with zero observation noise.
        const double oas_var = Kernel::oasResidualVariance(
            *chart, pure_cfg.magnitude_variance, pure_cfg.length_scale,
            pure_cfg.residual_length_scale, smooth);
        const double oas_var_cached = Kernel::oasResidualVariance(
            prepared, pure_cfg.magnitude_variance, pure_cfg.length_scale,
            pure_cfg.residual_length_scale, smooth);
        EXPECT_GT(oas_var, 0.0);
        EXPECT_NEAR(oas_var_cached, oas_var, 1.0e-14 * oas_var);

        const Kernel oas_kernel = pure_kernel.withHyperparameters(
            pure_cfg.magnitude_variance, pure_cfg.length_scale, oas_var,
            pure_cfg.residual_length_scale);
        const Eigen::MatrixXd k_oas_ef =
            oas_kernel.jointEnergyForceCovariance(prepared);
        const Eigen::MatrixXd k_oas_eg =
            oas_kernel.jointEnergyGradientCovariance(prepared);

        EXPECT_TRUE(k_oas_ef.isApprox(k_oas_ef.transpose(), 1.0e-13));
        EXPECT_TRUE(k_oas_eg.isApprox(k_oas_eg.transpose(), 1.0e-13));

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_oas(k_oas_ef);
        ASSERT_EQ(es_oas.info(), Eigen::Success);
        EXPECT_GT(es_oas.eigenvalues()(0), 1.0e-5);

        const Eigen::LLT<Eigen::MatrixXd> llt_oas(k_oas_ef);
        EXPECT_EQ(llt_oas.info(), Eigen::Success);

        const auto nlml_noiseless =
            oas_kernel.evaluateNlmlAndGradient(prepared, y, 0.0, 0.0);
        EXPECT_TRUE(nlml_noiseless.spd);
        EXPECT_TRUE(std::isfinite(nlml_noiseless.nlml));
        EXPECT_TRUE(std::isfinite(nlml_noiseless.log_det));
        EXPECT_TRUE(nlml_noiseless.grad.allFinite());
    }
}

TEST(SpectralMaternPullbackKernelTest,
     LooPredictionsMatchBruteForceLeaveOneOutRefit)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    const auto base_chart = std::make_shared<NonlinearRankDeficientChart>();
    const auto counting_chart = std::make_shared<CountingChart>(base_chart);
    const Eigen::MatrixXd pos = samplePositions3D();
    const Eigen::VectorXd y = sampleTargetsEnergyForce();
    const Eigen::Index n = pos.rows();
    const Eigen::Index m = y.size();
    const double energy_noise_var = 2.5e-3;
    const double force_noise_var = 6.0e-3;

    for (const auto smooth:
         {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
        Kernel::Config cfg;
        cfg.magnitude_variance = 1.75;
        cfg.length_scale = 0.82;
        cfg.smoothness = smooth;
        cfg.residual_variance = 0.19;
        cfg.residual_length_scale = 1.15;

        const Kernel kernel(counting_chart, cfg);
        counting_chart->resetCounts();
        const auto prepared = kernel.prepareJoint(pos);
        EXPECT_EQ(counting_chart->coordinateCalls(),
                  static_cast<std::size_t>(n));
        EXPECT_EQ(counting_chart->jacobianCalls(),
                  static_cast<std::size_t>(n));

        const auto loo = kernel.evaluateLooPredictions(
            prepared, y, energy_noise_var, force_noise_var);
        ASSERT_TRUE(loo.valid);
        ASSERT_EQ(loo.loo_mean.size(), m);
        ASSERT_EQ(loo.loo_variance.size(), m);
        EXPECT_TRUE((loo.loo_variance.array() > 0.0).all());
        // Zero extra chart evaluations during closed-form LOO.
        EXPECT_EQ(counting_chart->coordinateCalls(),
                  static_cast<std::size_t>(n));
        EXPECT_EQ(counting_chart->jacobianCalls(),
                  static_cast<std::size_t>(n));

        // Explicit brute-force leave-one-out GP conditioning for every single
        // energy (0..n-1) and force component (n..m-1).
        Eigen::MatrixXd k_y = kernel.jointEnergyForceCovariance(prepared);
        k_y.diagonal().head(n).array() += energy_noise_var;
        k_y.diagonal().tail(m - n).array() += force_noise_var;

        Eigen::VectorXd bf_mean(m);
        Eigen::VectorXd bf_var(m);
        double bf_lpd = 0.0;
        const double log_two_pi = std::log(2.0 * std::numbers::pi_v<double>);

        for (Eigen::Index leave = 0; leave < m; ++leave) {
            Eigen::MatrixXd k_sub(m - 1, m - 1);
            Eigen::VectorXd k_col(m - 1);
            Eigen::VectorXd y_sub(m - 1);
            Eigen::Index r_dst = 0;
            for (Eigen::Index r = 0; r < m; ++r) {
                if (r == leave) {
                    continue;
                }
                k_col(r_dst) = k_y(r, leave);
                y_sub(r_dst) = y(r);
                Eigen::Index c_dst = 0;
                for (Eigen::Index c = 0; c < m; ++c) {
                    if (c == leave) {
                        continue;
                    }
                    k_sub(r_dst, c_dst) = k_y(r, c);
                    ++c_dst;
                }
                ++r_dst;
            }
            const Eigen::LLT<Eigen::MatrixXd> llt_sub(k_sub);
            ASSERT_EQ(llt_sub.info(), Eigen::Success);
            bf_mean(leave) = k_col.dot(llt_sub.solve(y_sub));
            bf_var(leave) = k_y(leave, leave) - k_col.dot(llt_sub.solve(k_col));
            ASSERT_GT(bf_var(leave), 0.0);

            EXPECT_NEAR(loo.loo_mean(leave), bf_mean(leave), 1.0e-10);
            EXPECT_NEAR(loo.loo_variance(leave), bf_var(leave), 1.0e-10);

            const double err = y(leave) - bf_mean(leave);
            bf_lpd += -0.5 * (std::log(bf_var(leave)) + log_two_pi +
                              err * err / bf_var(leave));
        }

        const Eigen::VectorXd bf_err = y - bf_mean;
        const double bf_e_mae = bf_err.head(n).cwiseAbs().mean();
        const double bf_e_rmse =
            std::sqrt(bf_err.head(n).squaredNorm() / static_cast<double>(n));
        const double bf_f_mae = bf_err.tail(m - n).cwiseAbs().mean();
        const double bf_f_rmse = std::sqrt(
            bf_err.tail(m - n).squaredNorm() / static_cast<double>(m - n));

        EXPECT_NEAR(loo.energy_mae, bf_e_mae, 1.0e-10);
        EXPECT_NEAR(loo.energy_rmse, bf_e_rmse, 1.0e-10);
        EXPECT_NEAR(loo.force_mae, bf_f_mae, 1.0e-10);
        EXPECT_NEAR(loo.force_rmse, bf_f_rmse, 1.0e-10);
        EXPECT_NEAR(loo.loo_log_predictive_density, bf_lpd, 1.0e-10);

        const auto nlml_ref = kernel.evaluateNlmlAndGradient(
            prepared, y, energy_noise_var, force_noise_var);
        ASSERT_TRUE(nlml_ref.spd);
        EXPECT_NEAR(loo.nlml, nlml_ref.nlml, 1.0e-12);
    }

    // Non-SPD detection, empty cache, and input validation.
    Kernel::Config sing_cfg;
    sing_cfg.residual_variance = 0.0;
    const Kernel sing_kernel(base_chart, sing_cfg);
    const auto prepared_sing = sing_kernel.prepareJoint(pos);
    const auto loo_sing =
        sing_kernel.evaluateLooPredictions(prepared_sing, y, 0.0, 0.0);
    EXPECT_FALSE(loo_sing.valid);

    const auto prepared_zero = sing_kernel.prepareJoint(Eigen::MatrixXd(0, 3));
    const auto loo_zero = sing_kernel.evaluateLooPredictions(
        prepared_zero, Eigen::VectorXd(0), 1.0e-3, 1.0e-3);
    EXPECT_TRUE(loo_zero.valid);
    EXPECT_EQ(loo_zero.loo_mean.size(), 0);
    EXPECT_DOUBLE_EQ(loo_zero.nlml, 0.0);

    EXPECT_THROW((void)sing_kernel.evaluateLooPredictions(
                     prepared_sing, Eigen::VectorXd::Zero(3), 1.0e-3, 1.0e-3),
                 std::invalid_argument);
    EXPECT_THROW((void)sing_kernel.evaluateLooPredictions(prepared_sing, y,
                                                          -1.0e-3, 1.0e-3),
                 std::invalid_argument);
    EXPECT_THROW((void)sing_kernel.evaluateLooPredictions(prepared_sing, y,
                                                          1.0e-3, -1.0e-3),
                 std::invalid_argument);
}

TEST(SpectralMaternPullbackKernelTest,
     OptimizeHyperparametersReducesNlmlAndConvergesWithZeroChartEvals)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    const auto base_chart = std::make_shared<NonlinearRankDeficientChart>();
    const auto counting_chart = std::make_shared<CountingChart>(base_chart);
    const Eigen::MatrixXd pos = samplePositions3D12();
    const Eigen::Index n = pos.rows();
    const Eigen::VectorXd y = evaluateNonlinearConservativePes(pos, 1.0);
    const double energy_noise_var = 1.0e-3;
    const double force_noise_var = 2.0e-3;

    for (const auto smooth:
         {Kernel::Smoothness::Matern52, Kernel::Smoothness::Matern72}) {
        // Deliberately poor starting hyperparameters so optimization must
        // perform substantive descent in all 4 log-hyperparameters.
        Kernel::Config init_cfg;
        init_cfg.magnitude_variance = 12.0;
        init_cfg.length_scale = 0.22;
        init_cfg.smoothness = smooth;
        init_cfg.residual_variance = 2.5;
        init_cfg.residual_length_scale = 0.25;

        const Kernel kernel(counting_chart, init_cfg);
        counting_chart->resetCounts();
        const auto prepared = kernel.prepareJoint(pos);
        ASSERT_EQ(counting_chart->coordinateCalls(),
                  static_cast<std::size_t>(n));
        ASSERT_EQ(counting_chart->jacobianCalls(),
                  static_cast<std::size_t>(n));

        const auto loo_before = kernel.evaluateLooPredictions(
            prepared, y, energy_noise_var, force_noise_var);
        ASSERT_TRUE(loo_before.valid);

        Kernel::HyperparameterOptimizationConfig opt_cfg;
        opt_cfg.max_iterations = 80;
        opt_cfg.lbfgs_memory = 8;
        opt_cfg.optimize_residual = true;
        opt_cfg.auto_initialize_from_data = false;

        const auto opt = kernel.optimizeHyperparameters(
            prepared, y, energy_noise_var, force_noise_var, opt_cfg);

        // Zero extra chart evaluations across the entire optimization loop.
        EXPECT_EQ(counting_chart->coordinateCalls(),
                  static_cast<std::size_t>(n));
        EXPECT_EQ(counting_chart->jacobianCalls(),
                  static_cast<std::size_t>(n));

        EXPECT_TRUE(opt.converged);
        EXPECT_GT(opt.iterations, 0);
        EXPECT_GT(opt.function_evaluations, 0);
        EXPECT_TRUE(std::isfinite(opt.initial_nlml));
        EXPECT_TRUE(std::isfinite(opt.final_nlml));
        EXPECT_LT(opt.final_nlml, opt.initial_nlml - 1.0);
        EXPECT_LT(opt.grad_inf_norm, 1.0e-5);

        const Kernel opt_kernel =
            kernel.withHyperparameters(opt.best_hyperparameters);
        const auto loo_after = opt_kernel.evaluateLooPredictions(
            prepared, y, energy_noise_var, force_noise_var);
        ASSERT_TRUE(loo_after.valid);
        EXPECT_NEAR(loo_after.nlml, opt.final_nlml, 1.0e-12);
        EXPECT_LT(loo_after.energy_mae, loo_before.energy_mae);
        EXPECT_LT(loo_after.force_mae, loo_before.force_mae);
        EXPECT_GT(loo_after.loo_log_predictive_density,
                  loo_before.loo_log_predictive_density);

        // 2D mode (!optimize_residual) keeps fixed OAS residual and converges
        // with zero extra chart evaluations.
        Kernel::HyperparameterOptimizationConfig opt_2d_cfg;
        opt_2d_cfg.max_iterations = 80;
        opt_2d_cfg.optimize_residual = false;
        opt_2d_cfg.auto_initialize_from_data = true;

        const auto opt_2d = kernel.optimizeHyperparameters(
            prepared, y, energy_noise_var, force_noise_var, opt_2d_cfg);
        EXPECT_TRUE(opt_2d.converged);
        EXPECT_LE(opt_2d.final_nlml, opt_2d.initial_nlml);
        EXPECT_LT(opt_2d.grad_inf_norm, 1.0e-5);
        EXPECT_GT(opt_2d.best_hyperparameters.residual_variance, 0.0);

        // Confirm zero chart calls even after withHyperparameters, LOO, and
        // 2D opt.
        EXPECT_EQ(counting_chart->coordinateCalls(),
                  static_cast<std::size_t>(n));
        EXPECT_EQ(counting_chart->jacobianCalls(),
                  static_cast<std::size_t>(n));
    }
}

TEST(SpectralMaternPullbackKernelTest,
     AutoInitializedOptimizationBeatsFixedDefaultsOnNoisyNonlinearPes)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;
    const auto chart = std::make_shared<NonlinearRankDeficientChart>();
    const Eigen::MatrixXd pos = 1.4 * samplePositions3D12();
    const double energy_noise_var = 1.0e-2;
    const double force_noise_var = 2.25e-2;
    const Eigen::VectorXd y_noisy = evaluateNonlinearConservativePes(
        pos, 15.0, std::sqrt(energy_noise_var), std::sqrt(force_noise_var));

    // Uncalibrated default Config{}: sf2 = 1.0, ell = 1.0, residual_var = 0.0.
    const Kernel default_kernel(chart, Kernel::Config{});
    const auto prepared = default_kernel.prepareJoint(pos);

    const double default_oas = Kernel::oasResidualVariance(
        prepared, default_kernel.magnitudeVariance(),
        default_kernel.lengthScale(), default_kernel.residualLengthScale(),
        default_kernel.smoothness());
    const Kernel fixed_default_kernel = default_kernel.withHyperparameters(
        default_kernel.magnitudeVariance(), default_kernel.lengthScale(),
        default_oas, default_kernel.residualLengthScale());
    const auto loo_default = fixed_default_kernel.evaluateLooPredictions(
        prepared, y_noisy, energy_noise_var, force_noise_var);
    ASSERT_TRUE(loo_default.valid);

    // Parameter-free auto-initialized optimization (no manual initial guesses).
    const auto opt = default_kernel.optimizeHyperparameters(
        prepared, y_noisy, energy_noise_var, force_noise_var);
    EXPECT_TRUE(opt.converged);
    EXPECT_LT(opt.grad_inf_norm, 1.0e-5);
    EXPECT_LT(opt.final_nlml, opt.initial_nlml);
    EXPECT_LT(opt.final_nlml, loo_default.nlml - 10.0);
    EXPECT_GT(opt.best_hyperparameters.magnitude_variance, 1.0);
    EXPECT_GT(opt.best_hyperparameters.length_scale, 0.0);
    EXPECT_GT(opt.best_hyperparameters.residual_variance, 0.0);
    EXPECT_GT(opt.best_hyperparameters.residual_length_scale, 0.0);

    const Kernel opt_kernel =
        default_kernel.withHyperparameters(opt.best_hyperparameters);
    const auto loo_opt = opt_kernel.evaluateLooPredictions(
        prepared, y_noisy, energy_noise_var, force_noise_var);
    ASSERT_TRUE(loo_opt.valid);
    EXPECT_LT(loo_opt.energy_mae, loo_default.energy_mae);
    EXPECT_LT(loo_opt.force_mae, loo_default.force_mae);
    EXPECT_GT(loo_opt.loo_log_predictive_density,
              loo_default.loo_log_predictive_density);

    // Degenerate-energy fallback: constant energy offset with nonzero forces
    // must initialize sf2 from trace-matched force variance and converge.
    Eigen::VectorXd y_const_e = y_noisy;
    y_const_e.head(pos.rows()).setConstant(-42.5);
    const auto opt_degen = default_kernel.optimizeHyperparameters(
        prepared, y_const_e, energy_noise_var, force_noise_var);
    EXPECT_TRUE(std::isfinite(opt_degen.final_nlml));
    EXPECT_LE(opt_degen.final_nlml, opt_degen.initial_nlml);
    EXPECT_GT(opt_degen.best_hyperparameters.magnitude_variance, 0.0);
}

#ifdef GPR_HAS_RGDESC
namespace {

template <typename PlanT>
concept RgdescPlanHasSecondOrder =
    requires(const PlanT& p) { p.supports_second_order(); };

}  // namespace

TEST(SpectralMaternPullbackKernelTest,
     RgdescPullbackChartEndToEndOptimizationAndLoo)
{
    using Kernel = gpr::SpectralMaternPullbackKernel;

    // 3-atom H2O anchor configuration (9 Cartesian DOFs).
    Eigen::VectorXd anchor(9);
    anchor << 0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0;

    // 8 distinct internal water geometries with small rigid 3D tilts.
    const double geom_specs[8][4] = {
        {0.96, 0.96, 104.5, 0.00}, {1.04, 0.94, 108.0, 0.12},
        {0.89, 1.03, 101.0, -0.15}, {1.08, 1.06, 98.0, 0.22},
        {0.92, 0.91, 112.0, -0.20}, {1.01, 0.98, 95.0, 0.18},
        {0.95, 1.09, 106.5, -0.10}, {1.12, 0.92, 115.0, 0.25},
    };
    const Eigen::Index n = 8;
    const Eigen::Index dim = 9;
    Eigen::MatrixXd positions(n, dim);
    Eigen::VectorXd targets((1 + dim) * n);

    for (Eigen::Index i = 0; i < n; ++i) {
        const double r1 = geom_specs[i][0];
        const double r2 = geom_specs[i][1];
        const double theta =
            geom_specs[i][2] * std::numbers::pi_v<double> / 180.0;
        const double tilt = geom_specs[i][3];

        Eigen::Vector3d p0(0.0, 0.0, 0.0);
        Eigen::Vector3d p1(r1, 0.0, 0.0);
        Eigen::Vector3d p2(r2 * std::cos(theta),
                           r2 * std::sin(theta) * std::cos(tilt),
                           r2 * std::sin(theta) * std::sin(tilt));

        Eigen::VectorXd x(9);
        x << p0, p1, p2;
        positions.row(i) = x.transpose();

        // Smooth SE(3)-invariant Morse O-H + harmonic H-H PES with exact
        // analytical forces F = -grad E.
        double energy = 0.0;
        Eigen::VectorXd grad = Eigen::VectorXd::Zero(9);
        auto add_morse = [&](int a, int b, const Eigen::Vector3d& ra,
                             const Eigen::Vector3d& rb, double de, double alpha,
                             double re) {
            const Eigen::Vector3d d = rb - ra;
            const double r = d.norm();
            const double ex = std::exp(-alpha * (r - re));
            const double term = 1.0 - ex;
            energy += de * term * term;
            const double de_dr = 2.0 * de * term * alpha * ex;
            const Eigen::Vector3d g = (de_dr / r) * d;
            grad.segment<3>(3 * b) += g;
            grad.segment<3>(3 * a) -= g;
        };
        add_morse(0, 1, p0, p1, 4.5, 1.8, 0.96);
        add_morse(0, 2, p0, p2, 4.5, 1.8, 0.96);

        const Eigen::Vector3d d12 = p2 - p1;
        const double r12 = d12.norm();
        energy += 0.5 * 2.0 * (r12 - 1.52) * (r12 - 1.52);
        const Eigen::Vector3d g12 = (2.0 * (r12 - 1.52) / r12) * d12;
        grad.segment<3>(6) += g12;
        grad.segment<3>(3) -= g12;

        targets(i) = energy;
        for (Eigen::Index d = 0; d < dim; ++d) {
            targets((1 + d) * n + i) = -grad(d);
        }
    }

    auto verify_chart_fd = [](const gpr::geometry::CoordinateChart& chart,
                              const Eigen::VectorXd& x, double tol) {
        const Eigen::MatrixXd jac = chart.jacobian(x);
        ASSERT_EQ(jac.rows(), chart.rank());
        ASSERT_EQ(jac.cols(), x.size());
        const double h = 1.0e-6;
        for (Eigen::Index col = 0; col < x.size(); ++col) {
            Eigen::VectorXd xp = x;
            Eigen::VectorXd xm = x;
            xp(col) += h;
            xm(col) -= h;
            const Eigen::VectorXd fd =
                (chart.coordinates(xp) - chart.coordinates(xm)) / (2.0 * h);
            EXPECT_LT((jac.col(col) - fd).norm(),
                      tol * std::max(1.0, fd.norm()));
        }
    };

    const double energy_noise_var = 1.0e-3;
    const double force_noise_var = 1.0e-3;

    // 1. Morse pairwise coordinate pullback chart end-to-end.
    gpr::RgdescPullbackChart::SystemSpec morse_spec;
    morse_spec.anchor_positions = anchor;
    morse_spec.atomic_numbers = {8, 1, 1};
    const auto morse_chart = gpr::RgdescPullbackChart::morse(morse_spec);
    ASSERT_TRUE(morse_chart->valid());
    EXPECT_EQ(morse_chart->rank(), 3);
    EXPECT_EQ(morse_chart->anchor().size(), dim);
    EXPECT_EQ(morse_chart->effectiveAnchorRank(), 3);
    verify_chart_fd(*morse_chart, positions.row(1).transpose(), 1.0e-6);

    // Exact analytic second-order directional Jacobian matches central FD
    // when compiled against rgdesc with second-order support (v0.1.3+).
    if constexpr (RgdescPlanHasSecondOrder<rgdesc::Plan>) {
        ASSERT_TRUE(morse_chart->providesDirectionalJacobian());
        const Eigen::VectorXd x_eval = positions.row(1).transpose();
        Eigen::VectorXd dir(dim);
        dir << 0.11, -0.07, 0.05, -0.08, 0.13, -0.04, 0.06, -0.09, 0.12;
        const Eigen::MatrixXd dj = morse_chart->directionalJacobian(x_eval, dir);
        ASSERT_EQ(dj.rows(), morse_chart->rank());
        ASSERT_EQ(dj.cols(), dim);
        const double h_d = 1.0e-6;
        const Eigen::MatrixXd dj_fd =
            (morse_chart->jacobian(x_eval + h_d * dir) -
             morse_chart->jacobian(x_eval - h_d * dir)) /
            (2.0 * h_d);
        EXPECT_LT((dj - dj_fd).norm(), 1.0e-6 * std::max(1.0, dj_fd.norm()));
    } else {
        EXPECT_FALSE(morse_chart->providesDirectionalJacobian());
        EXPECT_EQ(morse_chart
                      ->directionalJacobian(positions.row(1).transpose(),
                                            Eigen::VectorXd::Ones(dim))
                      .size(),
                  0);
    }

    const auto counting_morse = std::make_shared<CountingChart>(morse_chart);
    const Kernel morse_kernel(counting_morse, Kernel::Config{});
    counting_morse->resetCounts();
    const auto morse_prepared = morse_kernel.prepareJoint(positions);
    ASSERT_EQ(counting_morse->coordinateCalls(), static_cast<std::size_t>(n));
    ASSERT_EQ(counting_morse->jacobianCalls(), static_cast<std::size_t>(n));

    Kernel::HyperparameterOptimizationConfig opt_cfg;
    opt_cfg.max_iterations = 150;
    const auto morse_opt = morse_kernel.optimizeHyperparameters(
        morse_prepared, targets, energy_noise_var, force_noise_var, opt_cfg);
    EXPECT_EQ(counting_morse->coordinateCalls(), static_cast<std::size_t>(n));
    EXPECT_EQ(counting_morse->jacobianCalls(), static_cast<std::size_t>(n));
    EXPECT_TRUE(morse_opt.converged);
    EXPECT_LT(morse_opt.final_nlml, morse_opt.initial_nlml);
    EXPECT_LT(morse_opt.grad_inf_norm, 1.0e-5);

    const auto morse_loo =
        morse_kernel.withHyperparameters(morse_opt.best_hyperparameters)
            .evaluateLooPredictions(morse_prepared, targets, energy_noise_var,
                                    force_noise_var);
    ASSERT_TRUE(morse_loo.valid);
    EXPECT_TRUE((morse_loo.loo_variance.array() > 0.0).all());
    EXPECT_TRUE(std::isfinite(morse_loo.energy_mae));
    EXPECT_TRUE(std::isfinite(morse_loo.force_mae));
    EXPECT_LT(morse_loo.energy_mae, 0.05);
    EXPECT_LT(morse_loo.force_mae, 0.1);
    EXPECT_TRUE(std::isfinite(morse_loo.loo_log_predictive_density));

    // 2. Species-resolved SOAP pullback chart end-to-end.
    gpr::RgdescPullbackChart::SystemSpec soap_spec;
    soap_spec.anchor_positions = anchor;
    soap_spec.atomic_numbers = {8, 1, 1};
    rgdesc_soap_config_t soap_cfg = rgdesc_soap_config_default();
    soap_cfg.cutoff = 4.0;
    soap_cfg.max_radial = 4u;
    soap_cfg.max_angular = 3u;
    soap_cfg.aggregation = RGDESC_AGG_PER_ATOM;
    soap_cfg.normalization = RGDESC_NORM_CONTRACTIVE_L2;
    const auto soap_chart = gpr::RgdescPullbackChart::soap(soap_spec, soap_cfg);
    ASSERT_TRUE(soap_chart->valid());
    EXPECT_GT(soap_chart->rank(), 0);
    EXPECT_EQ(soap_chart->anchor().size(), dim);
    EXPECT_EQ(soap_chart->effectiveAnchorRank(), 3);
    verify_chart_fd(*soap_chart, positions.row(1).transpose(), 1.0e-5);

    const auto counting_soap = std::make_shared<CountingChart>(soap_chart);
    const Kernel soap_kernel(counting_soap, Kernel::Config{});
    counting_soap->resetCounts();
    const auto soap_prepared = soap_kernel.prepareJoint(positions);
    ASSERT_EQ(counting_soap->coordinateCalls(), static_cast<std::size_t>(n));
    ASSERT_EQ(counting_soap->jacobianCalls(), static_cast<std::size_t>(n));

    const auto soap_opt = soap_kernel.optimizeHyperparameters(
        soap_prepared, targets, energy_noise_var, force_noise_var, opt_cfg);
    EXPECT_EQ(counting_soap->coordinateCalls(), static_cast<std::size_t>(n));
    EXPECT_EQ(counting_soap->jacobianCalls(), static_cast<std::size_t>(n));
    EXPECT_TRUE(soap_opt.converged);
    EXPECT_LT(soap_opt.final_nlml, soap_opt.initial_nlml);
    EXPECT_LT(soap_opt.grad_inf_norm, 1.0e-5);

    const auto soap_loo =
        soap_kernel.withHyperparameters(soap_opt.best_hyperparameters)
            .evaluateLooPredictions(soap_prepared, targets, energy_noise_var,
                                    force_noise_var);
    ASSERT_TRUE(soap_loo.valid);
    EXPECT_TRUE((soap_loo.loo_variance.array() > 0.0).all());
    EXPECT_TRUE(std::isfinite(soap_loo.energy_mae));
    EXPECT_TRUE(std::isfinite(soap_loo.force_mae));
    EXPECT_TRUE(std::isfinite(soap_loo.loo_log_predictive_density));

    // 3. Frozen-atom moving_mask support with InvDist chart.
    gpr::RgdescPullbackChart::SystemSpec frozen_spec;
    frozen_spec.anchor_positions = anchor;
    frozen_spec.atomic_numbers = {8, 1, 1};
    frozen_spec.moving_mask = {0u, 1u, 1u};
    const auto inv_chart = gpr::RgdescPullbackChart::invdist(frozen_spec);
    ASSERT_TRUE(inv_chart->valid());
    EXPECT_EQ(inv_chart->anchor().size(), 6);
    verify_chart_fd(*inv_chart, inv_chart->anchor(), 1.0e-6);
}
#endif  // GPR_HAS_RGDESC
