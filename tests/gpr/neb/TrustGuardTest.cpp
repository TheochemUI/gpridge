// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <vector>

#include "../../../gpr/neb/TrustGuard.h"

namespace {

gpr::AtomsConfiguration twoAtomConfig()
{
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;
    return atoms_config;
}

TEST(GPNEBTrustGuardTest, RejectsAndRestoresStepOutsideEmdTrust)
{
    Eigen::VectorXd reactant(6);
    reactant << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    Eigen::VectorXd product(6);
    product << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;

    gpr::neb::NEBPath path(reactant, product, 1);
    std::vector<Eigen::VectorXd> accepted(path.numImages());
    for (int i = 0; i < path.numImages(); ++i) {
        accepted[i] = path.image(i).positions;
    }

    gpr::EigenMatrix training(1, 6);
    training.row(0) = accepted[1].transpose();

    gpr::TrustRadius trust;
    trust.setTrainingData(training);
    trust.setAtomsConfiguration(twoAtomConfig());
    trust.setDistanceMetric(DistanceMetricType::EMD);

    path.image(1).positions(3) = 3.0;
    const int offending =
        gpr::neb::rejectUntrustedStep(path, accepted, trust, 0.2);

    EXPECT_EQ(offending, 1);
    EXPECT_LT((path.image(1).positions - accepted[1]).norm(), 1e-12);
}

TEST(GPNEBTrustGuardTest, KeepsStepInsideEmdTrust)
{
    Eigen::VectorXd reactant(6);
    reactant << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    Eigen::VectorXd product(6);
    product << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;

    gpr::neb::NEBPath path(reactant, product, 1);
    std::vector<Eigen::VectorXd> accepted(path.numImages());
    for (int i = 0; i < path.numImages(); ++i) {
        accepted[i] = path.image(i).positions;
    }

    gpr::EigenMatrix training(1, 6);
    training.row(0) = accepted[1].transpose();

    gpr::TrustRadius trust;
    trust.setTrainingData(training);
    trust.setAtomsConfiguration(twoAtomConfig());
    trust.setDistanceMetric(DistanceMetricType::EMD);

    path.image(1).positions(3) += 0.01;
    const Eigen::VectorXd candidate = path.image(1).positions;
    const int offending =
        gpr::neb::rejectUntrustedStep(path, accepted, trust, 0.2);

    EXPECT_EQ(offending, -1);
    EXPECT_LT((path.image(1).positions - candidate).norm(), 1e-12);
}

TEST(GPNEBTrustGuardTest, RejectsAcceptedPositionCountMismatch)
{
    Eigen::VectorXd reactant(6);
    reactant << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    Eigen::VectorXd product(6);
    product << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;

    gpr::neb::NEBPath path(reactant, product, 1);
    std::vector<Eigen::VectorXd> accepted(path.numImages() - 1);

    gpr::EigenMatrix training(1, 6);
    training.row(0) = path.image(1).positions.transpose();

    gpr::TrustRadius trust;
    trust.setTrainingData(training);
    trust.setAtomsConfiguration(twoAtomConfig());
    trust.setDistanceMetric(DistanceMetricType::EMD);

    EXPECT_THROW(
        gpr::neb::rejectUntrustedStep(path, accepted, trust, 0.2),
        std::invalid_argument);
}

TEST(GPNEBTrustGuardTest, RestoresEveryInteriorImageWhenOneIsOutsideTrust)
{
    Eigen::VectorXd reactant(6);
    reactant << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    Eigen::VectorXd product(6);
    product << 0.0, 0.0, 0.0, 1.6, 0.0, 0.0;

    gpr::neb::NEBPath path(reactant, product, 3);
    std::vector<Eigen::VectorXd> accepted(path.numImages());
    for (int i = 0; i < path.numImages(); ++i) {
        accepted[i] = path.image(i).positions;
    }

    gpr::EigenMatrix training(3, 6);
    for (int i = 1; i < path.numImages() - 1; ++i) {
        training.row(i - 1) = accepted[i].transpose();
    }

    gpr::TrustRadius trust;
    trust.setTrainingData(training);
    trust.setAtomsConfiguration(twoAtomConfig());
    trust.setDistanceMetric(DistanceMetricType::EMD);

    path.image(1).positions(3) += 0.01;
    path.image(2).positions(3) = 3.0;
    path.image(3).positions(3) += 0.01;

    const int offending =
        gpr::neb::rejectUntrustedStep(path, accepted, trust, 0.2);

    EXPECT_EQ(offending, 2);
    for (int i = 1; i < path.numImages() - 1; ++i) {
        EXPECT_LT((path.image(i).positions - accepted[i]).norm(), 1e-12)
            << "image " << i << " was not restored";
    }
}

TEST(GPNEBTrustGuardTest, DoesNotRejectOrRestoreEndpointDisplacements)
{
    Eigen::VectorXd reactant(6);
    reactant << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    Eigen::VectorXd product(6);
    product << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;

    gpr::neb::NEBPath path(reactant, product, 1);
    std::vector<Eigen::VectorXd> accepted(path.numImages());
    for (int i = 0; i < path.numImages(); ++i) {
        accepted[i] = path.image(i).positions;
    }

    gpr::EigenMatrix training(1, 6);
    training.row(0) = accepted[1].transpose();

    gpr::TrustRadius trust;
    trust.setTrainingData(training);
    trust.setAtomsConfiguration(twoAtomConfig());
    trust.setDistanceMetric(DistanceMetricType::EMD);

    path.image(0).positions(3) = 5.0;
    path.image(2).positions(3) = 6.0;
    path.image(1).positions(3) += 0.01;
    const Eigen::VectorXd moved_reactant = path.image(0).positions;
    const Eigen::VectorXd moved_product = path.image(2).positions;
    const Eigen::VectorXd moved_inner = path.image(1).positions;

    const int offending =
        gpr::neb::rejectUntrustedStep(path, accepted, trust, 0.2);

    EXPECT_EQ(offending, -1);
    EXPECT_LT((path.image(0).positions - moved_reactant).norm(), 1e-12);
    EXPECT_LT((path.image(1).positions - moved_inner).norm(), 1e-12);
    EXPECT_LT((path.image(2).positions - moved_product).norm(), 1e-12);
}

}  // namespace
