// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <memory>
#include <vector>

#include "../../../gpr/covariance_functions/AdditivePairKernel.h"
#include "../../../structures/Structures.h"

namespace {

// Three moving atoms of two types (0, 0, 1) and one active frozen atom of
// type 1: pair types 0 (0-0), 1 (0-1) and 2 (1-1), all active.
gpr::AtomsConfiguration makeConfiguration()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 3);
    cfg.atoms_mov.type << 0, 0, 1;
    cfg.atomicNrs.resize(1, 4);
    cfg.atomicNrs << 6, 6, 1, 1;
    cfg.atoms_froz_active.type.resize(1, 1);
    cfg.atoms_froz_active.type << 1;
    cfg.atoms_froz_active.positions.resize(1, 3);
    cfg.atoms_froz_active.positions << 2.0, 1.5, -0.3;
    cfg.pairtype.resize(2, 2);
    cfg.pairtype << 0, 1, 1, 2;
    cfg.n_pt = 3;
    return cfg;
}

Eigen::VectorXd lengths()
{
    Eigen::VectorXd l(3);
    l << 0.3, 0.45, 0.6;
    return l;
}

Eigen::MatrixXd samplePositions()
{
    Eigen::MatrixXd x(3, 9);
    x.row(0) << 0.0, 0.0, 0.0, 1.1, 0.2, 0.0, 0.3, 1.4, 0.5;
    x.row(1) << 0.1, -0.1, 0.05, 1.3, 0.1, 0.2, 0.2, 1.2, 0.7;
    x.row(2) << -0.2, 0.1, 0.0, 0.9, 0.3, -0.1, 0.5, 1.6, 0.4;
    return x;
}

}  // namespace

TEST(AdditivePairKernel, EnumeratesEveryActivePairOfTheConfiguration)
{
    const auto cfg = makeConfiguration();
    const auto pairs = gpr::AdditivePairKernel::enumeratePairs(cfg, 3);
    // Three moving pairs and three moving-frozen pairs.
    ASSERT_EQ(pairs.size(), 6u);
    EXPECT_EQ(pairs[0].type, 0);  // atoms 0-1: types 0-0
    EXPECT_EQ(pairs[1].type, 1);  // atoms 0-2: types 0-1
    EXPECT_EQ(pairs[2].type, 1);  // atoms 1-2
    EXPECT_EQ(pairs[3].type, 1);  // atom 0 with the frozen type-1 atom
    EXPECT_EQ(pairs[5].type, 2);  // atom 2 (type 1) with the frozen atom
    EXPECT_LT(pairs[3].second, 0);
    EXPECT_EQ(pairs[3].frozen, 0);
    // Without a length scale for type 2 that pair is inactive.
    EXPECT_EQ(gpr::AdditivePairKernel::enumeratePairs(cfg, 2).size(), 5u);
}

TEST(AdditivePairKernel, ReportsAnExactMeanCurvature)
{
    const gpr::AdditivePairKernel kernel(makeConfiguration(), lengths(), 0.8);
    EXPECT_EQ(kernel.meanCurvature(),
              gpr::KernelOperator::MeanCurvature::Exact);
}

TEST(AdditivePairKernel, JointCovarianceIsSymmetricAndPositiveSemidefinite)
{
    const gpr::AdditivePairKernel kernel(makeConfiguration(), lengths(), 0.8);
    const Eigen::MatrixXd x = samplePositions();
    const Eigen::MatrixXd joint = kernel.jointEnergyGradientCovariance(x);
    ASSERT_EQ(joint.rows(), 30);
    EXPECT_LT((joint - joint.transpose()).norm(), 1e-12 * joint.norm());
    const Eigen::MatrixXd cross =
        kernel.jointEnergyGradientCrossCovariance(x, x);
    EXPECT_LT((joint - cross).norm(), 1e-12 * joint.norm());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(joint);
    EXPECT_GT(solver.eigenvalues().minCoeff(), -1e-9 * joint.norm());
    // The energy diagonal counts every same-type pair of pairs at zero
    // separation and is what the joint matrix carries on its E block.
    const Eigen::VectorXd diagonal = kernel.energyDiagonal(x);
    for (Eigen::Index i = 0; i < x.rows(); ++i)
        EXPECT_NEAR(diagonal(i), joint(i, i), 1e-12 * diagonal(i));
}

TEST(AdditivePairKernel, GradientBlocksMatchFiniteDifferencesOfTheEnergyBlock)
{
    const gpr::AdditivePairKernel kernel(makeConfiguration(), lengths(), 0.8);
    const Eigen::MatrixXd x = samplePositions();
    const Eigen::MatrixXd left = x.topRows(1), right = x.bottomRows(1);
    const Eigen::MatrixXd joint =
        kernel.jointEnergyGradientCrossCovariance(left, right);
    const double h = 1e-5;
    const auto energy = [&](const Eigen::MatrixXd& a,
                            const Eigen::MatrixXd& b) {
        return kernel.jointEnergyGradientCrossCovariance(a, b)(0, 0);
    };
    for (Eigen::Index d = 0; d < 9; ++d) {
        Eigen::MatrixXd plus = left, minus = left;
        plus(0, d) += h;
        minus(0, d) -= h;
        const double fd =
            (energy(plus, right) - energy(minus, right)) / (2 * h);
        EXPECT_NEAR(joint(1 + d, 0), fd, 1e-6) << "left channel " << d;
        Eigen::MatrixXd rplus = right, rminus = right;
        rplus(0, d) += h;
        rminus(0, d) -= h;
        const double rfd =
            (energy(left, rplus) - energy(left, rminus)) / (2 * h);
        EXPECT_NEAR(joint(0, 1 + d), rfd, 1e-6) << "right channel " << d;
    }
    // Gradient-gradient block: differentiate the right gradient row.
    for (Eigen::Index d = 0; d < 9; ++d) {
        Eigen::MatrixXd plus = left, minus = left;
        plus(0, d) += h;
        minus(0, d) -= h;
        const Eigen::MatrixXd jp =
            kernel.jointEnergyGradientCrossCovariance(plus, right);
        const Eigen::MatrixXd jm =
            kernel.jointEnergyGradientCrossCovariance(minus, right);
        for (Eigen::Index e = 0; e < 9; ++e) {
            const double fd = (jp(0, 1 + e) - jm(0, 1 + e)) / (2 * h);
            EXPECT_NEAR(joint(1 + d, 1 + e), fd, 1e-5) << d << " " << e;
        }
    }
}

TEST(AdditivePairKernel, LogLengthDerivativesMatchFiniteDifferences)
{
    const auto cfg = makeConfiguration();
    const Eigen::VectorXd l = lengths();
    const gpr::AdditivePairKernel kernel(cfg, l, 0.8);
    const Eigen::MatrixXd x = samplePositions();
    const auto features = kernel.rowFeatures(x);
    const std::vector<Eigen::Index> types{0, 1, 2};
    const auto derivatives =
        gpr::AdditivePairKernel::jointWithLogLengthDerivatives(
            features, kernel.pairs(), 9, l, 0.8, types);
    ASSERT_EQ(derivatives.size(), 4u);
    EXPECT_LT(
        (derivatives.front() - kernel.jointEnergyGradientCovariance(x)).norm(),
        1e-12);
    const double h = 1e-6;
    for (std::size_t t = 0; t < types.size(); ++t) {
        Eigen::VectorXd lp = l, lm = l;
        lp(types[t]) *= std::exp(h);
        lm(types[t]) *= std::exp(-h);
        const Eigen::MatrixXd fd =
            (gpr::AdditivePairKernel::jointWithLogLengthDerivatives(
                 features, kernel.pairs(), 9, lp, 0.8, {})
                 .front() -
             gpr::AdditivePairKernel::jointWithLogLengthDerivatives(
                 features, kernel.pairs(), 9, lm, 0.8, {})
                 .front()) /
            (2 * h);
        EXPECT_LT((derivatives[t + 1] - fd).norm(), 1e-6 * (1.0 + fd.norm()))
            << "type " << types[t];
    }
}

TEST(AdditivePairKernel, ContractedDerivativesMatchDenseBlocksAndDifferences)
{
    const auto cfg = makeConfiguration();
    const auto scales = lengths();
    const gpr::AdditivePairKernel kernel(cfg, scales, 0.8);
    const auto positions = samplePositions();
    const auto features = kernel.rowFeatures(positions);
    const Eigen::Index size = positions.rows() * (1 + positions.cols());
    Eigen::MatrixXd weight(size, size);
    for (Eigen::Index i = 0; i < size; ++i)
        for (Eigen::Index j = 0; j < size; ++j)
            weight(i, j) = std::sin(0.3 * i + 0.7 * j);
    for (const std::vector<Eigen::Index>& types:
         {std::vector<Eigen::Index>{2, 0, 1}, std::vector<Eigen::Index>{1},
          std::vector<Eigen::Index>{}}) {
        const auto dense =
            gpr::AdditivePairKernel::jointWithLogLengthDerivatives(
                features, kernel.pairs(), positions.cols(), scales, 0.8, types);
        const auto products =
            gpr::AdditivePairKernel::contractJointLogLengthDerivatives(
                features, kernel.pairs(), positions.cols(), scales, 0.8, types,
                weight);
        ASSERT_EQ(products.size(), static_cast<Eigen::Index>(dense.size()));
        for (Eigen::Index i = 0; i < products.size(); ++i) {
            const double expected = (weight.array() * dense[i].array()).sum();
            EXPECT_NEAR(products(i), expected,
                        1e-11 * (1.0 + std::abs(expected)));
        }
        for (std::size_t i = 0; i < types.size(); ++i) {
            Eigen::VectorXd plus = scales, minus = scales;
            const double step = 1e-6;
            plus(types[i]) *= std::exp(step);
            minus(types[i]) *= std::exp(-step);
            const Eigen::MatrixXd difference =
                (gpr::AdditivePairKernel(cfg, plus, 0.8)
                     .jointEnergyGradientCovariance(positions) -
                 gpr::AdditivePairKernel(cfg, minus, 0.8)
                     .jointEnergyGradientCovariance(positions)) /
                (2.0 * step);
            const double finite_difference =
                (weight.array() * difference.array()).sum();
            EXPECT_NEAR(products(static_cast<Eigen::Index>(i) + 1),
                        finite_difference,
                        1e-6 * (1.0 + std::abs(finite_difference)));
        }
    }
}

TEST(AdditivePairKernel, FittedMeanMatchesTheCrossCovarianceProduct)
{
    const gpr::AdditivePairKernel kernel(makeConfiguration(), lengths(), 0.8);
    const Eigen::MatrixXd training = samplePositions();
    Eigen::VectorXd weights(training.rows() * 10);
    for (Eigen::Index i = 0; i < weights.size(); ++i)
        weights(i) = std::sin(0.7 * static_cast<double>(i) + 0.3);
    Eigen::MatrixXd query(2, 9);
    query.row(0) << 0.05, 0.02, -0.01, 1.2, 0.15, 0.1, 0.35, 1.3, 0.6;
    query.row(1) << -0.1, 0.2, 0.1, 1.0, 0.4, 0.0, 0.4, 1.5, 0.3;
    const Eigen::VectorXd mean = kernel.prepareMean(training, weights)(query);
    const Eigen::VectorXd expected =
        kernel.jointEnergyGradientCrossCovariance(query, training) * weights;
    ASSERT_EQ(mean.size(), expected.size());
    EXPECT_LT((mean - expected).norm(), 1e-10 * (1.0 + expected.norm()));
    const Eigen::VectorXd applied =
        kernel.applyJointCrossCovariance(query, training, weights);
    EXPECT_LT((applied - expected).norm(), 1e-10 * (1.0 + expected.norm()));
    const Eigen::MatrixXd cross =
        kernel.prepareCrossCovariance(training)(query);
    EXPECT_LT(
        (cross - kernel.jointEnergyGradientCrossCovariance(query, training))
            .norm(),
        1e-12);
}

TEST(AdditivePairKernel, HessianActionMatchesFiniteDifferencesOfTheMeanGradient)
{
    const gpr::AdditivePairKernel kernel(makeConfiguration(), lengths(), 0.8);
    const Eigen::MatrixXd training = samplePositions();
    Eigen::VectorXd weights(training.rows() * 10);
    for (Eigen::Index i = 0; i < weights.size(); ++i)
        weights(i) = std::cos(0.4 * static_cast<double>(i) - 0.2);
    const auto mean = kernel.prepareMean(training, weights);
    Eigen::VectorXd position(9);
    position << 0.05, 0.02, -0.01, 1.2, 0.15, 0.1, 0.35, 1.3, 0.6;
    Eigen::VectorXd direction(9);
    direction << 0.3, -0.2, 0.5, 0.1, 0.7, -0.4, -0.6, 0.2, 0.9;
    Eigen::VectorXd action;
    ASSERT_TRUE(kernel.meanHessianVector(training, weights, position, direction,
                                         action));
    const double h = 1e-5;
    const auto gradient = [&](const Eigen::VectorXd& x) {
        return Eigen::VectorXd(mean(x.transpose()).tail(9));
    };
    const Eigen::VectorXd fd = (gradient(position + h * direction) -
                                gradient(position - h * direction)) /
                               (2 * h);
    EXPECT_LT((action - fd).norm(), 1e-5 * (1.0 + fd.norm()));

    const auto prepared_hvp =
        kernel.prepareMeanHessianVector(training, weights);
    Eigen::VectorXd prepared_vec_action;
    ASSERT_TRUE(prepared_hvp(position, direction, prepared_vec_action));
    EXPECT_LT((prepared_vec_action - action).norm(),
              1e-14 * (1.0 + action.norm()));

    const auto prepared_hessian =
        kernel.prepareMeanHessian(training, weights)(position);
    ASSERT_TRUE(static_cast<bool>(prepared_hessian));
    Eigen::VectorXd prepared_action;
    ASSERT_TRUE(prepared_hessian(direction, prepared_action));
    EXPECT_LT((prepared_action - action).norm(), 1e-14 * (1.0 + action.norm()));

    Eigen::MatrixXd full_hessian(9, 9);
    for (Eigen::Index col = 0; col < 9; ++col) {
        Eigen::VectorXd basis = Eigen::VectorXd::Unit(9, col);
        Eigen::VectorXd col_action;
        ASSERT_TRUE(prepared_hessian(basis, col_action));
        full_hessian.col(col) = col_action;
    }
    EXPECT_LT((full_hessian - full_hessian.transpose()).norm(),
              1e-13 * (1.0 + full_hessian.norm()));
}

TEST(AdditivePairKernel, OneCompressedPairInformsEveryPairOfItsType)
{
    // Two type-0 bonds (atoms 0-1 and 0-2 with all three atoms of type 0).
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 3);
    cfg.atoms_mov.type.setZero();
    cfg.atomicNrs.resize(1, 3);
    cfg.atomicNrs.setConstant(6);
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    Eigen::VectorXd l(1);
    l << 0.2;
    const gpr::AdditivePairKernel kernel(cfg, l, 1.0);
    // Training: the relaxed geometry (residual zero) and a geometry whose
    // 0-1 bond is compressed (residual +1). Weights of a noise-free fit.
    Eigen::MatrixXd training(2, 9);
    training.row(0) << 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.5, 0.0;
    training.row(1) << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.5, 0.0;
    Eigen::VectorXd targets = Eigen::VectorXd::Zero(20);
    targets(1) = 1.0;
    const Eigen::MatrixXd joint =
        kernel.jointEnergyGradientCovariance(training);
    const Eigen::VectorXd weights =
        (joint + 1e-8 * Eigen::MatrixXd::Identity(20, 20))
            .ldlt()
            .solve(targets);
    // Query: the OTHER bond (0-2) compressed by the same amount.
    Eigen::MatrixXd query(1, 9);
    query << 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.1, 0.0;
    const Eigen::VectorXd prediction =
        kernel.prepareMean(training, weights)(query);
    EXPECT_GT(prediction(0), 0.5);
}
