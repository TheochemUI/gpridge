// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <utility>

#include "gpr/auxiliary/InverseDistanceDescriptor.h"
#include "gpr/auxiliary/PairCutoff.h"
#include "gpr/covariance_functions/SexpatCF.h"

namespace {

gpr::AtomsConfiguration configuration()
{
    gpr::AtomsConfiguration conf{};
    conf.n_pt = 3;
    conf.pairtype.resize(2, 2);
    conf.pairtype << 0, 1, 1, 2;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type << 0, 1;
    conf.atoms_mov.positions.resize(1, 6);
    conf.atoms_mov.positions << 0.0, 0.0, 0.0, 1.6, 0.2, -0.4;
    conf.atoms_froz_active.type.resize(1, 5);
    conf.atoms_froz_active.type << 0, 1, 0, 1, 0;
    conf.atoms_froz_active.positions.resize(1, 15);
    conf.atoms_froz_active.positions << 2.5, -0.2, 0.7, -7.0, 2.0, 1.0, 1.0,
        8.0, 2.0, 2.0, 1.0, 9.0, 9.0, 3.0, -2.0;
    return conf;
}

TEST(FarFieldDescriptor, ZeroRadiusPreservesEveryDescriptorResult)
{
    auto conf = configuration();
    const gpr::Coord x = conf.atoms_mov.positions;
    conf.atoms_mov.positions.resize(0, 0);
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(6, -0.4, 0.7);
    Eigen::VectorXd exact, radius_zero;
    gpr::EigenMatrix exact_j, exact_h, radius_j, radius_h;
    gpr::InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
        x, conf, direction, exact, exact_j, exact_h);
    gpr::InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
        x, conf, direction, radius_zero, radius_j, radius_h, 0.0);
    EXPECT_EQ((exact - radius_zero).norm(), 0.0);
    EXPECT_EQ((exact_j - radius_j).norm(), 0.0);
    EXPECT_EQ((exact_h - radius_h).norm(), 0.0);
    EXPECT_EQ(gpr::InverseDistanceDescriptor::featurePairtypes(conf),
              gpr::InverseDistanceDescriptor::featurePairtypes(conf, 0.0));
    EXPECT_EQ(gpr::InverseDistanceDescriptor::featureDimension(conf),
              gpr::InverseDistanceDescriptor::featureDimension(conf, 0.0));
}

TEST(FarFieldDescriptor, FeatureMetricMatchesTheDenseKernel)
{
    for (const bool periodic: {false, true}) {
        auto conf = configuration();
        if (periodic) conf.cell[0] = conf.cell[4] = conf.cell[8] = 24.0;
        gpr::Coord left = conf.atoms_mov.positions;
        gpr::Coord right = left;
        left(0, 0) += 0.3;
        right(0, 1) -= 0.4;
        right(0, 3) += 0.2;
        if (periodic) right(0, 0) += 24.0;
        gpr::FieldMatrixd lengths(1, 3);
        lengths << 0.4, 0.7, 1.1;
        gpr::SexpatCF kernel;
        kernel.setConfInfo(conf);
        kernel.getLengthScaleRef() = lengths;
        kernel.setMagnSigma2(1.7);
        kernel.setFarFieldRadius(4.0);
        gpr::FieldMatrixd covariance;
        kernel.calculateCovarianceMatrix(left, right, covariance);
        Eigen::VectorXd a, b;
        gpr::InverseDistanceDescriptor::compute(left, conf, a, 4.0);
        gpr::InverseDistanceDescriptor::compute(right, conf, b, 4.0);
        const auto types =
            gpr::InverseDistanceDescriptor::featurePairtypes(conf, 4.0);
        ASSERT_EQ(a.size(), static_cast<Eigen::Index>(types.size()));
        ASSERT_EQ(a.size(), b.size());
        EXPECT_EQ(a.size(),
                  gpr::InverseDistanceDescriptor::featureDimension(conf, 4.0));
        double squared = 0.0;
        for (Eigen::Index i = 0; i < a.size(); ++i) {
            const double delta = (a(i) - b(i)) / lengths(types[i]);
            squared += delta * delta;
        }
        EXPECT_NEAR(covariance(0, 0), 1.7 * std::exp(-squared), 2e-13);
    }
}

TEST(FarFieldDescriptor, MixedFeatureDerivativesMatchFiniteDifferences)
{
    const auto conf = configuration();
    gpr::Coord x = conf.atoms_mov.positions;
    x(0, 0) += 0.2;
    x(0, 4) -= 0.3;
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(6, -0.4, 0.7);
    Eigen::VectorXd values;
    gpr::EigenMatrix jacobian, hessian, separate_hessian;
    gpr::InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
        x, conf, direction, values, jacobian, hessian, 4.0);
    gpr::InverseDistanceDescriptor::computeDirectionalHessian(
        x, conf, direction, separate_hessian, 4.0);
    EXPECT_EQ((hessian - separate_hessian).norm(), 0.0);
    constexpr double step = 1e-5;
    for (Eigen::Index coordinate = 0; coordinate < x.cols(); ++coordinate) {
        gpr::Coord plus = x, minus = x;
        plus(0, coordinate) += step;
        minus(0, coordinate) -= step;
        Eigen::VectorXd a, b;
        gpr::InverseDistanceDescriptor::compute(plus, conf, a, 4.0);
        gpr::InverseDistanceDescriptor::compute(minus, conf, b, 4.0);
        EXPECT_LT(((a - b) / (2 * step) - jacobian.col(coordinate))
                      .cwiseAbs()
                      .maxCoeff(),
                  1e-10);
    }
    const gpr::Coord plus = x + step * direction.transpose();
    const gpr::Coord minus = x - step * direction.transpose();
    Eigen::VectorXd a, b;
    gpr::EigenMatrix ja, jb;
    gpr::InverseDistanceDescriptor::computeWithJacobian(plus, conf, a, ja, 4.0);
    gpr::InverseDistanceDescriptor::computeWithJacobian(minus, conf, b, jb,
                                                        4.0);
    EXPECT_LT(((ja - jb) / (2 * step) - hessian).cwiseAbs().maxCoeff(), 1e-10);
}

TEST(FarFieldDescriptor, DistantFrozenFeaturesRemainLinearAcrossTheRadius)
{
    auto conf = configuration();
    conf.atoms_mov.type = gpr::FieldMatrixIdx::Zero(1, 1);
    conf.atoms_mov.positions = gpr::Coord::Zero(1, 3);
    conf.atoms_froz_active.type = gpr::FieldMatrixIdx::Zero(1, 1);
    conf.atoms_froz_active.positions.resize(1, 3);
    conf.atoms_froz_active.positions << 7.0, 3.0, 1.0;
    const gpr::Coord reference = conf.atoms_mov.positions;
    gpr::Coord moved(1, 3);
    moved << 6.0, 2.0, 0.5;
    const Eigen::VectorXd direction = Eigen::Vector3d(0.3, -0.4, 0.2);
    Eigen::VectorXd a, b;
    gpr::EigenMatrix ja, jb, hessian;
    gpr::InverseDistanceDescriptor::computeWithJacobian(reference, conf, a, ja,
                                                        4.0);
    gpr::InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
        moved, conf, direction, b, jb, hessian, 4.0);
    ASSERT_EQ(a.size(), 3);
    EXPECT_EQ((ja - jb).norm(), 0.0);
    EXPECT_EQ(hessian.norm(), 0.0);
    EXPECT_LT((b - a - ja * (moved - reference).transpose()).norm(), 1e-15);
    EXPECT_THROW(gpr::InverseDistanceDescriptor::compute(
                     moved, conf, a, std::numeric_limits<double>::quiet_NaN()),
                 std::invalid_argument);
    conf.pair_cutoff = 5.0;
    EXPECT_THROW(gpr::InverseDistanceDescriptor::compute(moved, conf, a, 4.0),
                 std::invalid_argument);
}

// Descriptor row k is the radial feature featurePairs names: its gradient on
// the first atom, the negative on a moving second atom, and a zero row when
// a cutoff leaves the pair out.
TEST(FarFieldDescriptor, FeaturePairsNameTheJacobianRows)
{
    for (const auto& [cutoff, radius]:
         {std::pair{0.0, 0.0}, std::pair{2.0, 0.0}, std::pair{0.0, 4.0}}) {
        SCOPED_TRACE(cutoff);
        SCOPED_TRACE(radius);
        auto conf = configuration();
        conf.pair_cutoff = cutoff;
        conf.pair_cutoff_width = cutoff > 0.0 ? 0.5 : 0.0;
        const gpr::Coord x = conf.atoms_mov.positions;
        const Eigen::Index moving = conf.atoms_mov.type.size();
        Eigen::VectorXd phi;
        gpr::EigenMatrix jacobian;
        gpr::InverseDistanceDescriptor::computeWithJacobian(x, conf, phi,
                                                            jacobian, radius);
        const auto pairs =
            gpr::InverseDistanceDescriptor::featurePairs(conf, radius);
        ASSERT_EQ(static_cast<Eigen::Index>(pairs.size()), jacobian.rows());
        ASSERT_EQ(
            static_cast<int>(pairs.size()),
            gpr::InverseDistanceDescriptor::featureDimension(conf, radius));

        std::map<std::pair<Eigen::Index, Eigen::Index>,
                 const gpr::CutoffPairFeature*>
            present;
        const auto rows = gpr::radialPairFeatures(x, conf, radius);
        for (const auto& feature: rows.front())
            present[{feature.first, feature.second}] = &feature;
        std::size_t absent = 0;
        for (std::size_t k = 0; k < pairs.size(); ++k) {
            Eigen::VectorXd expected = Eigen::VectorXd::Zero(3 * moving);
            const auto found = present.find(pairs[k]);
            if (found == present.end()) {
                ++absent;
            } else {
                const auto& feature = *found->second;
                expected.segment<3>(3 * feature.first) = feature.gradient;
                if (feature.second < moving)
                    expected.segment<3>(3 * feature.second) = -feature.gradient;
                present.erase(found);
            }
            EXPECT_LE((jacobian.row(static_cast<Eigen::Index>(k)).transpose() -
                       expected)
                          .norm(),
                      1e-14 * std::max(1.0, expected.norm()))
                << k;
        }
        EXPECT_TRUE(present.empty()) << "a present feature has no row";
        EXPECT_EQ(absent > 0, cutoff > 0.0);
    }
}

}  // namespace
