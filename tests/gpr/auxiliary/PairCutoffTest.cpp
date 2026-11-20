// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>
#include <linkcell.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "gpr/auxiliary/CutoffNeighbors.h"
#include "gpr/auxiliary/Distance.h"
#include "gpr/auxiliary/InverseDistanceDescriptor.h"
#include "gpr/auxiliary/MinImage.h"
#include "gpr/auxiliary/PairCutoff.h"
#include "gpr/covariance_functions/KernelOperator.h"
#include "gpr/covariance_functions/SexpatCF.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/ml/gp/PairLocalKernel.h"

namespace {

TEST(CutoffNeighborsTest, ImagePairsMatchLatticeEnumeration)
{
    const std::array<double, 9> cell{2.0, 0.0, 0.0, 0.7, 2.5,
                                     0.0, 0.3, 0.4, 3.0};
    const Eigen::Vector3d a(2.0, 0.0, 0.0), b(0.7, 2.5, 0.0), c(0.3, 0.4, 3.0);
    using Key = std::tuple<std::size_t, std::size_t, int, int, int>;
    const auto canonical = [](std::size_t i, std::size_t j, int x, int y,
                              int z) {
        return std::min(Key{i, j, x, y, z}, Key{j, i, -x, -y, -z});
    };
    for (const std::array<bool, 3> periodic:
         {std::array<bool, 3>{true, true, true},
          std::array<bool, 3>{true, true, false},
          std::array<bool, 3>{false, false, false}}) {
        for (const int translation: {-2, 0, 2}) {
            SCOPED_TRACE(translation);
            std::array<Eigen::Vector3d, 3> points{
                Eigen::Vector3d(0.1, 0.2, 0.3), Eigen::Vector3d(1.4, 1.9, 2.7),
                Eigen::Vector3d(0.6, 0.7, 1.2)};
            points[1] += translation * (a - b + c);
            std::array<double, 9> packed{};
            for (std::size_t i = 0; i < points.size(); ++i)
                for (int k = 0; k < 3; ++k)
                    packed[3 * i + k] = points[i](k);
            constexpr double cutoff = 3.4;
            std::set<Key> expected;
            for (std::size_t i = 0; i < points.size(); ++i)
                for (std::size_t j = 0; j < points.size(); ++j)
                    for (int x = -5; x <= 5; ++x)
                        for (int y = -5; y <= 5; ++y)
                            for (int z = -5; z <= 5; ++z) {
                                if ((!periodic[0] && x != 0) ||
                                    (!periodic[1] && y != 0) ||
                                    (!periodic[2] && z != 0))
                                    continue;
                                if (i == j && x == 0 && y == 0 && z == 0)
                                    continue;
                                const Eigen::Vector3d delta =
                                    points[j] - points[i] + x * a + y * b +
                                    z * c;
                                if (delta.squaredNorm() < cutoff * cutoff)
                                    expected.insert(canonical(i, j, x, y, z));
                            }
            std::set<Key> actual;
            for (const auto& pair: gpr::geometry::cutoffNeighbors(
                     packed.data(), points.size(), cell, periodic, cutoff)) {
                const auto key =
                    canonical(pair.first, pair.second, pair.shift[0],
                              pair.shift[1], pair.shift[2]);
                EXPECT_TRUE(actual.insert(key).second);
            }
            EXPECT_EQ(actual, expected);
        }
    }
}

// The band contact check asks for this list on every trial step: one
// image, an open cell, and a cutoff of about a bond length. Padding that
// cell into a periodic box rebuilt the partner stencil 267 times across
// 400 moves. The first open list builds the occupied-bin stencil. Those
// 400 moves stay inside it, so `lc_stencil_builds` does not move. The
// list is still the strict Cartesian half; a wall-clock bound flakes.
TEST(CutoffNeighborsTest, OpenBoundaryDoesNotRebuildThePartnerStencil)
{
    constexpr int count = 27;
    constexpr int calls = 400;
    std::vector<double> positions(3 * count);
    for (int i = 0; i < count; ++i) {
        positions[3 * i] = 0.4 * (i % 3);
        positions[3 * i + 1] = 0.5 * ((i / 3) % 3);
        positions[3 * i + 2] = 0.6 * (i / 9);
    }
    const std::array<double, 9> cell{};
    constexpr double cutoff = 1.2825;
    const auto cartesian = [&](const std::vector<double>& xyz) {
        std::size_t n = 0;
        for (int i = 0; i < count; ++i)
            for (int j = i + 1; j < count; ++j) {
                double squared = 0.0;
                for (int k = 0; k < 3; ++k) {
                    const double delta = xyz[3 * j + k] - xyz[3 * i + k];
                    squared += delta * delta;
                }
                if (squared < cutoff * cutoff) ++n;
            }
        return n;
    };
    (void)gpr::geometry::cutoffNeighbors(
        positions.data(), count, cell, {false, false, false}, cutoff);
    const std::uint64_t before = lc_stencil_builds();
    for (int call = 0; call < calls; ++call) {
        positions[0] = 0.4 * (call % 3) + 1e-3 * call;
        const auto pairs = gpr::geometry::cutoffNeighbors(
            positions.data(), count, cell, {false, false, false}, cutoff);
        ASSERT_EQ(pairs.size(), cartesian(positions));
        for (const auto& pair: pairs) {
            EXPECT_LT(pair.first, pair.second);
            EXPECT_EQ(pair.shift, (std::array<int, 3>{0, 0, 0}));
        }
    }
    EXPECT_EQ(lc_stencil_builds(), before);
}

// A 300 Å cell and a 1 Å cutoff ask for 300 bins on each axis. That mesh
// is past the library's cell cap, which reports the mesh as too fine.
// Doubling the bin edge keeps the pairs inside the cutoff.
TEST(CutoffNeighborsTest, FineCutoffOnALargeCellReturnsTheClosePairs)
{
    const std::array<double, 9> cell{300.0, 0.0, 0.0, 0.0, 300.0,
                                     0.0, 0.0, 0.0, 300.0};
    const double points[] = {0.0, 0.0, 0.0, 0.4, 0.0, 0.0,
                             10.0, 0.0, 0.0, 10.2, 0.0, 0.0};
    const auto pairs = gpr::geometry::cutoffNeighbors(
        points, 4, cell, {true, true, true}, 1.0);
    ASSERT_EQ(pairs.size(), 2u);
    std::set<std::pair<std::size_t, std::size_t>> seen;
    for (const auto& pair: pairs) {
        EXPECT_EQ(pair.shift, (std::array<int, 3>{0, 0, 0}));
        seen.emplace(pair.first, pair.second);
    }
    EXPECT_EQ(seen, (std::set<std::pair<std::size_t, std::size_t>>{{0, 1}, {2, 3}}));
}

TEST(CutoffNeighborsTest, CutoffIsStrictAndZeroShiftSelfPairsAreAbsent)
{
    const std::array<double, 9> cell{2.0, 0.0, 0.0, 0.0, 2.0,
                                     0.0, 0.0, 0.0, 2.0};
    const double points[] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    EXPECT_TRUE(
        gpr::geometry::cutoffNeighbors(points, 2, cell, {true, true, true}, 1.0)
            .empty());
    EXPECT_TRUE(gpr::geometry::cutoffNeighbors(nullptr, 0, cell,
                                               {true, true, true}, 1.0)
                    .empty());
}

TEST(CutoffNeighborsTest, PeriodicGridRetainsEveryNearestNeighbour)
{
    constexpr int side = 8;
    constexpr int count = side * side * side;
    std::vector<double> positions(3 * count);
    for (int i = 0; i < count; ++i) {
        positions[3 * i] = i % side;
        positions[3 * i + 1] = (i / side) % side;
        positions[3 * i + 2] = i / (side * side);
    }
    const std::array<double, 9> cell{side, 0, 0, 0, side, 0, 0, 0, side};
    const auto pairs = gpr::geometry::cutoffNeighbors(
        positions.data(), count, cell, {true, true, true}, 1.01);
    ASSERT_EQ(pairs.size(), 3 * count);
    std::vector<int> degree(count, 0);
    using Key = std::tuple<std::size_t, std::size_t, std::array<int, 3>>;
    std::set<Key> seen;
    for (const auto& pair: pairs) {
        const Key key{pair.first, pair.second, pair.shift};
        EXPECT_TRUE(seen.insert(key).second);
        EXPECT_EQ(key, *seen.rbegin());
        double squared = 0.0;
        for (int k = 0; k < 3; ++k) {
            const double delta = positions[3 * pair.second + k] -
                                 positions[3 * pair.first + k] +
                                 side * pair.shift[k];
            squared += delta * delta;
        }
        EXPECT_DOUBLE_EQ(squared, 1.0);
        ++degree[pair.first];
        ++degree[pair.second];
    }
    for (const int neighbours: degree)
        EXPECT_EQ(neighbours, 6);
}

gpr::AtomsConfiguration configuration()
{
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.positions = gpr::Coord::Zero(1, 6);
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type << 0, 1;
    conf.atoms_froz_active.positions.resize(1, 3);
    conf.atoms_froz_active.positions << 0.0, 1.1, 0.2;
    conf.atoms_froz_active.type = gpr::FieldMatrixIdx::Ones(1, 1);
    conf.pairtype.resize(2, 2);
    conf.pairtype << 0, 1, 1, 2;
    conf.n_pt = 3;
    conf.cell[0] = conf.cell[4] = conf.cell[8] = 20.0;
    conf.pair_cutoff = 5.0;
    conf.pair_cutoff_width = 1.0;
    return conf;
}

gpr::Coord positions(double separation)
{
    gpr::Coord result(1, 6);
    result << 0.0, 0.0, 0.0, separation, 0.1, 0.0;
    return result;
}

gpr::SexpatCF covariance(const gpr::AtomsConfiguration& conf)
{
    gpr::SexpatCF result;
    result.setConfInfo(conf);
    result.setMagnSigma2(1.2);
    result.getLengthScaleRef().resize(1, 3);
    result.getLengthScaleRef() << 0.3, 0.4, 0.5;
    return result;
}

TEST(PairCutoffTest, RadialFeatureMatchesValueSlopeAndCurvature)
{
    const gpr::PairCutoff cutoff(5.0, 1.0);
    const auto inner = cutoff(4.0), outer = cutoff(5.0);
    EXPECT_DOUBLE_EQ(inner.value, 0.25);
    EXPECT_DOUBLE_EQ(inner.first, -0.0625);
    EXPECT_DOUBLE_EQ(inner.second, 0.03125);
    EXPECT_DOUBLE_EQ(outer.value, 0.0);
    EXPECT_DOUBLE_EQ(outer.first, 0.0);
    EXPECT_DOUBLE_EQ(outer.second, 0.0);
    constexpr double step = 1e-5;
    for (double radius: {4.1, 4.5, 4.9}) {
        const auto center = cutoff(radius), plus = cutoff(radius + step),
                   minus = cutoff(radius - step);
        EXPECT_NEAR(center.first, (plus.value - minus.value) / (2 * step),
                    1e-8);
        EXPECT_NEAR(center.second, (plus.first - minus.first) / (2 * step),
                    1e-8);
    }
}

TEST(PairCutoffTest, HermiteHessianIsLinearWithFrozenAndPeriodicPairs)
{
    for (const double cutoff: {0.0, 5.0}) {
        auto conf = configuration();
        conf.pair_cutoff = cutoff;
        const auto primitive = covariance(conf);
        const gpr::Sexpat kernel(primitive);
        gpr::Coord training(3, 6);
        training.row(0) = positions(4.3);
        training.row(1) = positions(4.7);
        training.row(2) = positions(5.2);
        const Eigen::VectorXd weights =
            Eigen::VectorXd::LinSpaced(21, -2.0, 3.0);
        Eigen::VectorXd x = positions(4.6).transpose(), v(6), action;
        v << -0.3, 0.7, 0.2, 0.4, -0.5, 0.9;
        for (const bool wrapped: {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << "cutoff=" << cutoff << " wrapped=" << wrapped);
            if (wrapped) x(3) += 20.0;
            Eigen::MatrixXd hessian(6, 6);
            for (Eigen::Index d = 0; d < 6; ++d) {
                ASSERT_TRUE(kernel.meanHessianVector(
                    training, weights, x, Eigen::VectorXd::Unit(6, d), action));
                hessian.col(d) = action;
            }
            EXPECT_LT((hessian - hessian.transpose()).norm(),
                      1e-12 * hessian.norm());
            ASSERT_TRUE(
                kernel.meanHessianVector(training, weights, x, v, action));
            EXPECT_LT((action - hessian * v).norm(), 1e-12 * hessian.norm());
            const gpr::Coord plus = (x + 1e-5 * v).transpose();
            const gpr::Coord minus = (x - 1e-5 * v).transpose();
            const Eigen::VectorXd reference =
                ((kernel.jointEnergyGradientCrossCovariance(plus, training) -
                  kernel.jointEnergyGradientCrossCovariance(minus, training)) *
                 weights)
                    .tail(6) /
                2e-5;
            EXPECT_LT((action - reference).norm(), 2e-7 * hessian.norm());
        }
    }
}

TEST(PairCutoffTest, MeanProductUsesSparseFrozenAndPeriodicPairContractions)
{
    struct CountingKernel : gpr::Sexpat {
        using Sexpat::Sexpat;
        mutable int dense_products = 0;
        Eigen::MatrixXd jointEnergyGradientCrossCovariance(
            const Eigen::MatrixXd& left,
            const Eigen::MatrixXd& right) const override
        {
            ++dense_products;
            return Sexpat::jointEnergyGradientCrossCovariance(left, right);
        }
    };
    for (const double cutoff: {0.0, 5.0}) {
        auto conf = configuration();
        conf.pair_cutoff = cutoff;
        const auto primitive = covariance(conf);
        const gpr::Sexpat reference(primitive);
        const CountingKernel kernel(primitive);
        gpr::Coord training(3, 6), query(2, 6);
        training.row(0) = positions(4.3);
        training.row(1) = positions(4.7);
        training.row(2) = positions(5.2);
        query.row(0) = positions(4.6);
        query.row(1) = positions(5.1);
        query(1, 3) += 20.0;
        const Eigen::VectorXd weights =
            Eigen::VectorXd::LinSpaced(21, -2.0, 3.0);
        const Eigen::VectorXd expected =
            reference.jointEnergyGradientCrossCovariance(query, training) *
            weights;
        const auto actual =
            kernel.applyJointCrossCovariance(query, training, weights);
        EXPECT_LT((actual - expected).norm(),
                  2e-12 * std::max(1.0, expected.norm()));
        EXPECT_EQ(kernel.dense_products, 0);
    }
}

TEST(PairCutoffTest, JointCovarianceMatchesIndependentChannelBlocks)
{
    for (const double cutoff: {0.0, 5.0}) {
        auto conf = configuration();
        conf.pair_cutoff = cutoff;
        const auto primitive = covariance(conf);
        const gpr::Sexpat kernel(primitive);
        gpr::Coord left(3, 6), right(2, 6);
        left.row(0) = positions(4.3);
        left.row(1) = positions(4.7);
        left.row(2) = positions(5.2);
        right.row(0) = positions(4.6);
        right.row(1) = positions(5.1);
        right(1, 3) += 20.0;
        const Eigen::MatrixXd joint =
            kernel.jointEnergyGradientCrossCovariance(left, right);
        ASSERT_EQ(joint.rows(), 21);
        ASSERT_EQ(joint.cols(), 14);
        for (Eigen::Index a = -1; a < 6; ++a) {
            for (Eigen::Index b = -1; b < 6; ++b) {
                SCOPED_TRACE(::testing::Message()
                             << "cutoff=" << cutoff << " channels=" << a << ","
                             << b);
                const auto reference =
                    kernel.covarianceBlock(left, right, a, b);
                EXPECT_LT(
                    (joint.block((a + 1) * 3, (b + 1) * 2, 3, 2) - reference)
                        .norm(),
                    1e-12 * std::max(1.0, reference.norm()));
            }
        }
        EXPECT_LT(
            (joint -
             kernel.jointEnergyGradientCrossCovariance(right, left).transpose())
                .norm(),
            1e-12 * joint.norm());
    }
}

TEST(PairCutoffTest, CachedGeometryMatchesJointCovariance)
{
    const auto primitive = covariance(configuration());
    const gpr::Sexpat kernel(primitive);
    gpr::Coord left(3, 6), right(2, 6);
    left.row(0) = positions(3.8);
    left.row(1) = positions(4.7);
    left.row(2) = positions(5.2);
    right.row(0) = positions(4.6);
    right.row(1) = positions(5.1);
    right(1, 3) += 20.0;
    const Eigen::MatrixXd joint =
        kernel.jointEnergyGradientCrossCovariance(left, right);
    Eigen::VectorXd theta(4);
    theta << std::log(1.2), std::log(0.3), std::log(0.4), std::log(0.5);
    for (Eigen::Index a = -1; a < 6; ++a) {
        for (Eigen::Index b = -1; b < 6; ++b) {
            SCOPED_TRACE(::testing::Message() << "channels=" << a << "," << b);
            const bool transpose = a == -1 && b >= 0;
            gpr::FieldMatrixIdx dims1(1, 1), dims2(1, 1);
            dims1(0, 0) = transpose ? b + 1 : a + 1;
            dims2(0, 0) = b + 1;
            const uint8_t options =
                a >= 0 && b >= 0
                    ? OptionsForGradCalculation::D1 |
                          OptionsForGradCalculation::D2 |
                          OptionsForGradCalculation::D12
                    : (a >= 0 || b >= 0 ? OptionsForGradCalculation::D1 : 0);
            gpr::SexpatCF::CrossBlockGeometry geometry;
            ASSERT_TRUE(primitive.buildCrossBlockGeometry(
                transpose ? right : left, transpose ? left : right, options,
                dims1, dims2, geometry));
            gpr::FieldMatrixd actual;
            ASSERT_TRUE(
                primitive.evaluateCrossBlockGeometry(geometry, theta, actual));
            if (transpose) actual = actual.transpose().eval();
            const Eigen::MatrixXd expected =
                joint.block((a + 1) * 3, (b + 1) * 2, 3, 2);
            EXPECT_LT((actual - expected).norm(),
                      1e-12 * std::max(1.0, expected.norm()));
        }
    }
}

TEST(PairCutoffTest,
     PairLocalTilesMatchPeriodicFrozenKernelAndLengthDerivatives)
{
    const auto conf = configuration();
    gpr::Coord left(3, 6), right(2, 6);
    left.row(0) = positions(3.8);
    left.row(1) = positions(4.7);
    left.row(2) = positions(5.2);
    right.row(0) = positions(4.6);
    right.row(1) = positions(5.1);
    right(1, 3) += 20.0;
    gpr::pairlocal::Geometry a, b;
    ASSERT_TRUE(gpr::pairlocal::buildGeometry(conf, left, a));
    ASSERT_TRUE(gpr::pairlocal::buildGeometry(conf, right, b));
    ASSERT_EQ(a.pairs.size(), b.pairs.size());
    const auto primitive = covariance(conf);
    const gpr::Sexpat kernel(primitive);
    const Eigen::MatrixXd reference =
        kernel.jointEnergyGradientCrossCovariance(left, right);
    Eigen::VectorXd theta(4);
    theta << std::log(1.2), std::log(0.3), std::log(0.4), std::log(0.5);
    const auto weights = gpr::pairlocal::weightsFromLogParameters(theta, 3);
    gpr::pairlocal::TileEvaluator evaluator(a, b, weights);
    for (Eigen::Index i = 0; i < left.rows(); ++i) {
        for (Eigen::Index j = 0; j < right.rows(); ++j) {
            evaluator.prepare(i, j);
            Eigen::MatrixXd value;
            evaluator.tile(0, value);
            for (Eigen::Index r = 0; r < 7; ++r)
                for (Eigen::Index c = 0; c < 7; ++c)
                    EXPECT_NEAR(value(r, c), reference(r * 3 + i, c * 2 + j),
                                1e-12);
            for (Eigen::Index p = 1; p < theta.size(); ++p) {
                Eigen::VectorXd plus = theta, minus = theta;
                plus(p) += 1e-5;
                minus(p) -= 1e-5;
                const auto upper =
                    gpr::pairlocal::weightsFromLogParameters(plus, 3);
                const auto lower =
                    gpr::pairlocal::weightsFromLogParameters(minus, 3);
                gpr::pairlocal::TileEvaluator ep(a, b, upper), em(a, b, lower);
                ep.prepare(i, j);
                em.prepare(i, j);
                Eigen::MatrixXd kp, km, derivative;
                ep.tile(0, kp);
                em.tile(0, km);
                evaluator.tile(p, derivative);
                const Eigen::MatrixXd finite = (kp - km) / 2e-5;
                EXPECT_LT((derivative - finite).norm(),
                          2e-8 * std::max(1.0, finite.norm()));
            }
        }
    }
}

TEST(PairCutoffTest, InfiniteLengthRemovesOnlyTheMaskedPairType)
{
    auto primitive = covariance(configuration());
    primitive.getLengthScaleRef()(1) = std::numeric_limits<double>::infinity();
    const gpr::Sexpat kernel(primitive);
    const auto left = positions(4.4), right = positions(4.7);
    const Eigen::MatrixXd joint =
        kernel.jointEnergyGradientCrossCovariance(left, right);
    const Eigen::MatrixXd reference =
        kernel.gpr::KernelOperator::jointEnergyGradientCrossCovariance(left,
                                                                       right);
    EXPECT_LT((joint - reference).norm(), 1e-12 * reference.norm());
    EXPECT_EQ(joint.middleRows(1, 3).norm(), 0.0);
    EXPECT_EQ(joint.middleCols(1, 3).norm(), 0.0);
    EXPECT_GT(joint.bottomRightCorner(3, 3).norm(), 0.0);
}

TEST(PairCutoffTest, ConfigurationCopyPreservesCutoffAndFrozenPolicies)
{
    auto source = configuration();
    source.evict_frozen = true;
    source.nn_frozen = 4;
    source.nn_auto = false;
    gpr::AtomsConfiguration copied;
    copied.copy(source);
    EXPECT_DOUBLE_EQ(copied.pair_cutoff, source.pair_cutoff);
    EXPECT_DOUBLE_EQ(copied.pair_cutoff_width, source.pair_cutoff_width);
    EXPECT_EQ(copied.evict_frozen, source.evict_frozen);
    EXPECT_EQ(copied.nn_frozen, source.nn_frozen);
    EXPECT_EQ(copied.nn_auto, source.nn_auto);
    copied.clear();
    EXPECT_DOUBLE_EQ(copied.pair_cutoff, 0.0);
    EXPECT_DOUBLE_EQ(copied.pair_cutoff_width, 0.0);
}

TEST(PairCutoffTest, SparseListsDropRemotePairsAndPreserveMinimumImages)
{
    const auto conf = configuration();
    auto x = positions(7.0);
    const auto far = gpr::cutoffPairFeatures(x, conf);
    ASSERT_EQ(far.size(), 1);
    ASSERT_EQ(far[0].size(), 1);
    EXPECT_EQ(far[0][0].first, 0);
    EXPECT_EQ(far[0][0].second, 2);
    x = positions(19.5);
    auto wrapped = x;
    wrapped(0, 3) -= 20.0;
    const auto a = gpr::cutoffPairFeatures(x, conf);
    const auto b = gpr::cutoffPairFeatures(wrapped, conf);
    ASSERT_EQ(a[0].size(), b[0].size());
    for (std::size_t i = 0; i < a[0].size(); ++i) {
        EXPECT_NEAR(a[0][i].value, b[0][i].value, 1e-12);
        EXPECT_LT((a[0][i].gradient - b[0][i].gradient).norm(), 1e-12);
    }
}

TEST(PairCutoffTest, InteriorDistancesMatchTheUnboundedKernel)
{
    auto bounded = configuration(), unbounded = bounded;
    unbounded.pair_cutoff = 0.0;
    const auto left = positions(0.74), right = positions(0.91);
    auto kernel = covariance(bounded);
    const auto lengths = kernel.getLengthScaleRef();
    aux::Distance distance;
    gpr::FieldMatrixd actual, expected;
    distance.dist_at(left, right, bounded, lengths, actual);
    distance.dist_at(left, right, unbounded, lengths, expected);
    EXPECT_LT((actual - expected).norm(), 1e-12);
    std::vector<gpr::FieldMatrixd> parts;
    distance.dist_at_vec(left, right, bounded, lengths, parts);
    double squared = 0.0;
    for (const auto& part: parts)
        squared -= part(0, 0);
    EXPECT_NEAR(squared, actual(0, 0) * actual(0, 0), 1e-12);
    distance.cacheInverseDistances(left, right, unbounded);
    distance.dist_at_cached_sq(left, right, bounded, lengths, actual);
    EXPECT_NEAR(actual(0, 0), squared, 1e-12);
    gpr::Coord tagged_left(1, 8), tagged_right(1, 8);
    tagged_left << left, 3.0, 9.0;
    tagged_right << right, 1.0, 7.0;
    distance.dist_at(tagged_left, tagged_right, bounded, lengths, actual);
    EXPECT_LT((actual - expected).norm(), 1e-12);
    gpr::FactoredTrainingGeometry factors;
    ASSERT_TRUE(
        gpr::buildFactoredTrainingGeometry(bounded, tagged_left, factors));
    EXPECT_EQ(factors.J.size(), 6U);
    Eigen::VectorXd phi;
    gpr::InverseDistanceDescriptor::compute(left, bounded, phi);
    EXPECT_LT((factors.Q.row(0).transpose() - phi).norm(), 1e-14);
}

TEST(PairCutoffTest, CoordinateRangeMatchesExpandedGradientRowsExactly)
{
    for (const double cutoff: {0.0, 5.0}) {
        auto conf = configuration();
        conf.pair_cutoff = cutoff;
        const auto primitive = covariance(conf);
        const auto lengths = primitive.getLengthScaleRef();
        gpr::Coord expanded(21, 8);
        for (Eigen::Index row = 0; row < expanded.rows(); ++row) {
            expanded.row(row).head(6) = positions(3.8 + 0.7 * (row % 3));
            expanded(row, 6) = 1.0 + row % 6;
            expanded(row, 7) = row;
        }
        // This distinct geometry occurs only in a gradient-tagged row.
        expanded(20, 3) = 6.2;
        aux::Distance distance;
        gpr::FieldMatrixd full;
        distance.dist_at(expanded, expanded, conf, lengths, full);
        EXPECT_DOUBLE_EQ(distance.range_at(expanded, conf, lengths),
                         full.maxCoeff());
        EXPECT_DOUBLE_EQ(distance.range_at(gpr::Coord(0, 6), conf, lengths),
                         0.0);
    }
}

TEST(PairCutoffTest, CoordinateRangeDoesNotExpandRepeatedPairFeatures)
{
    const auto conf = configuration();
    gpr::FieldMatrixd lengths(1, 1);
    lengths.setOnes();
    gpr::Coord unique(3, 6);
    for (Eigen::Index row = 0; row < unique.rows(); ++row)
        unique.row(row) = positions(3.8 + 0.7 * row);
    gpr::Coord repeated(12000, 7);
    for (Eigen::Index row = 0; row < repeated.rows(); ++row) {
        repeated.row(row).head(6) = unique.row(row % 3);
        repeated(row, 6) = row;
    }
    aux::Distance distance;
    gpr::FieldMatrixd full;
    distance.dist_at(unique, unique, conf, lengths, full);
    EXPECT_DOUBLE_EQ(distance.range_at(repeated, conf, lengths),
                     full.maxCoeff());
}

TEST(PairCutoffTest, JointCovarianceDifferentiatesAcrossPairCutoffs)
{
    auto primitive = covariance(configuration());
    gpr::Sexpat kernel(primitive);
    const auto left = positions(4.4), right = positions(5.2);
    constexpr double step = 1e-5;
    for (Eigen::Index dimension = 0; dimension < 6; ++dimension) {
        auto plus = left, minus = left;
        plus(0, dimension) += step;
        minus(0, dimension) -= step;
        const double numerical =
            (kernel.covarianceBlock(plus, right, -1, -1)(0, 0) -
             kernel.covarianceBlock(minus, right, -1, -1)(0, 0)) /
            (2 * step);
        EXPECT_NEAR(kernel.covarianceBlock(left, right, dimension, -1)(0, 0),
                    numerical, 1e-7);
        for (Eigen::Index other = 0; other < 6; ++other) {
            const double mixed =
                (kernel.covarianceBlock(plus, right, -1, other)(0, 0) -
                 kernel.covarianceBlock(minus, right, -1, other)(0, 0)) /
                (2 * step);
            EXPECT_NEAR(
                kernel.covarianceBlock(left, right, dimension, other)(0, 0),
                mixed, 1e-7);
        }
    }
    gpr::Coord rows(3, 6);
    rows << positions(3.8), positions(4.4), positions(5.2);
    const Eigen::MatrixXd joint = kernel.jointEnergyGradientCovariance(rows);
    EXPECT_LT((joint - joint.transpose()).norm(), 1e-12);
    EXPECT_GT(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(joint)
                  .eigenvalues()
                  .minCoeff(),
              -1e-10);
}

TEST(PairCutoffTest, DenseDescriptorUsesTheSameCutoffAndCartesianDerivatives)
{
    const auto conf = configuration();
    const auto x = positions(4.4);
    Eigen::VectorXd phi;
    gpr::EigenMatrix jacobian, hessian;
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(6, -0.2, 0.3);
    gpr::InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
        x, conf, direction, phi, jacobian, hessian);
    const double radius = (x.block<1, 3>(0, 3) - x.block<1, 3>(0, 0)).norm();
    EXPECT_NEAR(phi(0), gpr::PairCutoff(5.0, 1.0)(radius).value, 1e-13);
    constexpr double step = 1e-5;
    const gpr::Coord plus = x + step * direction.transpose();
    const gpr::Coord minus = x - step * direction.transpose();
    Eigen::VectorXd a, b;
    gpr::EigenMatrix ja, jb;
    gpr::InverseDistanceDescriptor::computeWithJacobian(plus, conf, a, ja);
    gpr::InverseDistanceDescriptor::computeWithJacobian(minus, conf, b, jb);
    EXPECT_LT((jacobian * direction - (a - b) / (2 * step)).norm(), 1e-8);
    EXPECT_LT((hessian - (ja - jb) / (2 * step)).norm(), 1e-8);
}

TEST(PairCutoffTest, PreparedPredictionMatchesJointCovariance)
{
    auto primitive = covariance(configuration());
    gpr::Sexpat kernel(primitive);
    gpr::Coord training(2, 6), query(2, 6);
    training << positions(4.3), positions(5.2);
    query << positions(3.9), positions(5.3);
    Eigen::VectorXd alpha = Eigen::VectorXd::LinSpaced(14, -0.8, 1.2);
    const Eigen::VectorXd alpha_energy = alpha.head(2);
    alpha.head(2).setZero();
    Eigen::VectorXd energy = Eigen::VectorXd::Zero(2);
    gpr::FieldMatrixd gradient = gpr::FieldMatrixd::Zero(2, 6);
    kernel.predictMeanAlphaK(training, query, alpha_energy, alpha, energy,
                             gradient);
    alpha.head(2) = alpha_energy;
    const Eigen::VectorXd expected =
        kernel.jointEnergyGradientCrossCovariance(query, training) * alpha;
    EXPECT_LT((energy - expected.head(2)).norm(), 1e-11);
    for (Eigen::Index d = 0; d < 6; ++d)
        EXPECT_LT((gradient.col(d) - expected.segment(2 * (d + 1), 2)).norm(),
                  1e-11);
}

TEST(PairCutoffTest, PreparedMapGradientDifferentiatesTheJointKernel)
{
    auto primitive = covariance(configuration());
    gpr::Sexpat kernel(primitive);
    gpr::Coord training(2, 6);
    training << positions(4.3), positions(5.2);
    Eigen::VectorXd alpha = Eigen::VectorXd::LinSpaced(14, -0.8, 1.2);
    const Eigen::VectorXd alpha_energy = alpha.head(2);
    const Eigen::VectorXd theta = primitive.combineParameters();
    Eigen::VectorXd quadratic = Eigen::VectorXd::Zero(theta.size());
    kernel.trainingGradientAlphaK(training, alpha_energy, alpha, quadratic);
    const auto evaluate = [&](const Eigen::VectorXd& parameters) {
        primitive.setParameters(parameters);
        return alpha.dot(kernel.jointEnergyGradientCovariance(training) *
                         alpha);
    };
    constexpr double step = 1e-5;
    for (Eigen::Index i = 0; i < theta.size(); ++i) {
        Eigen::VectorXd plus = theta, minus = theta;
        plus(i) += step;
        minus(i) -= step;
        EXPECT_NEAR(quadratic(i),
                    (evaluate(plus) - evaluate(minus)) / (2 * step), 1e-7);
    }
}

TEST(PairCutoffTest, SparseDirectionalScoresMatchTheDenseJacobian)
{
    const auto conf = configuration();
    const auto x = positions(5.2);
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(6, -0.2, 0.3);
    Eigen::VectorXd dense, sparse, rates;
    gpr::EigenMatrix jacobian;
    std::vector<int> sparse_types;
    gpr::InverseDistanceDescriptor::computeWithJacobian(x, conf, dense,
                                                        jacobian);
    const auto dense_types =
        gpr::InverseDistanceDescriptor::featurePairtypes(conf);
    gpr::InverseDistanceDescriptor::computeDirectionalFeatures(
        x, conf, direction, sparse, rates, sparse_types);
    ASSERT_LT(sparse.size(), dense.size());
    const Eigen::VectorXd dense_rates = jacobian * direction;
    Eigen::VectorXd expected = Eigen::VectorXd::Zero(conf.n_pt);
    Eigen::VectorXd actual = Eigen::VectorXd::Zero(conf.n_pt);
    for (Eigen::Index i = 0; i < dense.size(); ++i)
        expected(dense_types[i]) += dense_rates(i) * dense_rates(i);
    for (Eigen::Index i = 0; i < sparse.size(); ++i)
        actual(sparse_types[i]) += rates(i) * rates(i);
    EXPECT_LT((actual - expected).norm(), 1e-14);
}

TEST(PairCutoffTest, CartesianGradientNormsIncludeMovingAndFrozenAtoms)
{
    for (const double cutoff: {0.0, 5.0}) {
        auto conf = configuration();
        conf.pair_cutoff = cutoff;
        for (const double separation: {1.4, 4.5, 5.2, 19.5}) {
            const auto x = positions(separation);
            const Eigen::VectorXd direction =
                Eigen::VectorXd::LinSpaced(6, -0.2, 0.3).normalized();
            Eigen::VectorXd dense, sparse, rates, norms;
            gpr::EigenMatrix jacobian;
            std::vector<int> types;
            gpr::InverseDistanceDescriptor::computeWithJacobian(x, conf, dense,
                                                                jacobian);
            const auto dense_types =
                gpr::InverseDistanceDescriptor::featurePairtypes(conf);
            gpr::InverseDistanceDescriptor::computeDirectionalFeatures(
                x, conf, direction, sparse, rates, types, &norms);
            ASSERT_EQ(norms.size(), sparse.size());
            Eigen::VectorXd expected = Eigen::VectorXd::Zero(conf.n_pt);
            Eigen::VectorXd actual = Eigen::VectorXd::Zero(conf.n_pt);
            for (Eigen::Index i = 0; i < dense.size(); ++i)
                expected(dense_types[i]) += jacobian.row(i).squaredNorm();
            for (Eigen::Index i = 0; i < sparse.size(); ++i) {
                actual(types[i]) += norms(i) * norms(i);
                EXPECT_LE(std::abs(rates(i)), norms(i) + 1e-14);
            }
            EXPECT_LT((actual - expected).norm(), 1e-12);
        }
    }
}

TEST(PairCutoffTest, SparseMotionScalesIncludeAbsentPairsAsZeros)
{
    auto conf = configuration();
    gpr::Coord rows(5, 6);
    rows << positions(6.3), positions(4.4), positions(5.8), positions(3.9),
        positions(5.2);
    for (const double cutoff: {0.0, 5.0}) {
        conf.pair_cutoff = cutoff;
        const auto types =
            gpr::InverseDistanceDescriptor::featurePairtypes(conf);
        Eigen::MatrixXd values(rows.rows(), types.size());
        for (Eigen::Index row = 0; row < rows.rows(); ++row) {
            Eigen::VectorXd phi;
            gpr::InverseDistanceDescriptor::compute(rows.row(row), conf, phi);
            values.row(row) = phi.transpose();
        }
        const Eigen::RowVectorXd mean = values.colwise().mean();
        const Eigen::RowVectorXd variance =
            (values.rowwise() - mean).array().square().colwise().mean();
        Eigen::VectorXd expected = Eigen::VectorXd::Zero(conf.n_pt), actual;
        for (std::size_t i = 0; i < types.size(); ++i)
            expected(types[i]) += variance(i);
        expected = expected.array().sqrt();
        EXPECT_EQ(gpr::InverseDistanceDescriptor::pairtypeMotionScales(
                      rows, conf, actual),
                  (expected.array() > 0.0).all());
        EXPECT_LT((actual - expected).norm(), 1e-14);
    }
}

TEST(PairCutoffTest, FittedCartesianHessiansDifferentiateCutoffPredictions)
{
    auto conf = configuration();
    conf.atoms_mov.positions = positions(4.3);
    gpr::Observation training;
    training.R.resize(3, 6);
    training.R << positions(3.9), positions(4.5), positions(5.2);
    training.E.resize(1, 3);
    training.G = gpr::Coord::Zero(3, 6);
    for (Eigen::Index i = 0; i < 3; ++i) {
        const double displacement = training.R(i, 3) - 4.4;
        training.E(0, i) = 0.5 * displacement * displacement;
        training.G(i, 0) = -displacement;
        training.G(i, 3) = displacement;
    }
    gpr::InputParameters parameters;
    parameters.sigma2.value = 1e-6;
    parameters.jitter_sigma2.value = 0.0;
    gpr::GaussianProcessRegression model;
    model.initialize(parameters, conf);
    model.setHssvdBackend(true);
    model.setDisableOutputNormalization(true);
    model.setHyperparameters(training, conf);
    model.getSexpAtCovarianceFunction().setMagnSigma2(1.2);
    model.getSexpAtCovarianceFunction().getLengthScaleRef() << 0.3, 0.4, 0.5;
    model.updateModelWithFullData(training);
    ASSERT_TRUE(model.hasReusableHssvdPosterior());
    const Eigen::VectorXd direction =
        Eigen::VectorXd::LinSpaced(6, -0.2, 0.3).normalized();
    for (const double separation: {4.4, 4.9, 5.2}) {
        SCOPED_TRACE(separation);
        const auto query = positions(separation);
        Eigen::VectorXd actual;
        ASSERT_TRUE(
            model.calculateMeanHessianVectorHssvd(query, direction, actual));
        constexpr double step = 1e-6;
        gpr::Observation plus, minus;
        plus.R = query + step * direction.transpose();
        minus.R = query - step * direction.transpose();
        model.calculatePotentialDispatched(plus);
        model.calculatePotentialDispatched(minus);
        const Eigen::VectorXd expected =
            ((plus.G - minus.G) / (2 * step)).transpose();
        const double tolerance = 1e-6 * std::max(1.0, expected.norm());
        EXPECT_LT((actual - expected).norm(), tolerance);
        gpr::GaussianProcessRegression::PreparedHssvdHessianVector prepared;
        ASSERT_TRUE(model.prepareMeanHessianVectorHssvd(query, prepared));
        Eigen::MatrixXd hessian;
        ASSERT_TRUE(model.applyMeanHessianBlockHssvd(
            prepared, Eigen::MatrixXd::Identity(6, 6), hessian));
        EXPECT_LT((hessian * direction - expected).norm(), tolerance);
    }
}

TEST(PairCutoffTest,
     PeriodicCutoffBeyondUniqueImageRadiusIsSmoothAndMatchesAllBackends)
{
    // Narrow 2D periodic cell: Lx = Ly = 4.0 A (uniqueImageRadius = 2.0 A),
    // open z, and pair_cutoff = 5.0 A > uniqueImageRadius. One moving atom
    // moves across the Wigner-Seitz boundary x = Lx / 2 = 2.0 A past a frozen
    // substrate atom at the origin.
    gpr::AtomsConfiguration conf;
    conf.cell[0] = 4.0;
    conf.cell[4] = 4.0;
    conf.pair_cutoff = 5.0;
    conf.pair_cutoff_width = 1.0;
    conf.n_pt = 1;
    conf.pairtype.resize(1, 1);
    conf.pairtype.setZero();
    conf.atoms_mov.resize(1);
    conf.atoms_mov.type.setZero();
    conf.atoms_mov.positions << 1.8, 0.3, 1.5;
    conf.atoms_froz_active.resize(1);
    conf.atoms_froz_active.type.setZero();
    conf.atoms_froz_active.positions << 0.0, 0.0, 0.0;

    // 1. C^2 smoothness across the Wigner-Seitz face x = 2.0 A and exact
    // invariance under periodic coordinate wrapping.
    constexpr double h = 1e-6;
    for (const double x0: {1.999, 2.0, 2.001}) {
        SCOPED_TRACE(x0);
        gpr::Coord center(1, 3);
        center << x0, 0.35, 1.4;
        const auto feat = gpr::cutoffPairFeatures(center, conf).at(0);
        ASSERT_EQ(feat.size(), 1U);

        // Wrapping the moving atom by (-2 * Lx, +3 * Ly, 0) leaves value,
        // gradient, and Hessian unchanged.
        gpr::Coord wrapped = center;
        wrapped(0, 0) -= 8.0;
        wrapped(0, 1) += 12.0;
        const auto feat_wrapped = gpr::cutoffPairFeatures(wrapped, conf).at(0);
        ASSERT_EQ(feat_wrapped.size(), 1U);
        EXPECT_NEAR(feat[0].value, feat_wrapped[0].value, 1e-13);
        EXPECT_LT((feat[0].gradient - feat_wrapped[0].gradient).norm(), 1e-13);
        EXPECT_LT((feat[0].hessian - feat_wrapped[0].hessian).norm(), 1e-13);

        Eigen::Vector3d fd_grad = Eigen::Vector3d::Zero();
        Eigen::Matrix3d fd_hess = Eigen::Matrix3d::Zero();
        for (int d = 0; d < 3; ++d) {
            gpr::Coord plus = center, minus = center;
            plus(0, d) += h;
            minus(0, d) -= h;
            const auto fp = gpr::cutoffPairFeatures(plus, conf).at(0).at(0);
            const auto fm = gpr::cutoffPairFeatures(minus, conf).at(0).at(0);
            fd_grad(d) = (fp.value - fm.value) / (2.0 * h);
            fd_hess.col(d) = (fp.gradient - fm.gradient) / (2.0 * h);
        }
        EXPECT_LT((feat[0].gradient - fd_grad).norm(), 1e-8);
        EXPECT_LT((feat[0].hessian - fd_hess).norm(), 1e-7);
    }

    // At the exact symmetry plane (x = 2.0, y = 0.0), opposing +-x and +-y
    // images cancel in the x/y gradient while curvature stays nonzero.
    gpr::Coord sym(1, 3);
    sym << 2.0, 0.0, 1.4;
    const auto sym_feat = gpr::cutoffPairFeatures(sym, conf).at(0).at(0);
    EXPECT_NEAR(sym_feat.gradient.x(), 0.0, 1e-14);
    EXPECT_NEAR(sym_feat.gradient.y(), 0.0, 1e-14);
    EXPECT_GT(std::abs(sym_feat.hessian(0, 0)), 1e-3);

    // 2. Across the boundary SexpatOperator (PairCutoff) and the
    // PairLocalKernel tiles give the same joint covariance, and the direct
    // and HSSVD posteriors the same prediction. HSSVD never takes the Kokkos
    // device posterior, so KokkosMolecularPosterior is compared here only in
    // a Kokkos build whose direct posterior takes it.
    gpr::SexpatCF primitive;
    primitive.setConfInfo(conf);
    primitive.setMagnSigma2(1.1);
    primitive.getLengthScaleRef().resize(1, 1);
    primitive.getLengthScaleRef().setConstant(0.8);
    gpr::Sexpat kernel(primitive);

    gpr::Coord rows(3, 3);
    rows << 1.85, 0.25, 1.45, 2.00, 0.30, 1.40, 2.15, 0.35, 1.38;
    const Eigen::MatrixXd joint = kernel.jointEnergyGradientCovariance(rows);

    gpr::pairlocal::Geometry pl_geom;
    ASSERT_TRUE(gpr::pairlocal::buildGeometry(conf, rows, pl_geom));
    Eigen::VectorXd theta(2);
    theta << std::log(1.1), std::log(0.8);
    const auto weights = gpr::pairlocal::weightsFromLogParameters(theta, 1);
    ASSERT_TRUE(weights.valid);
    gpr::pairlocal::TileEvaluator tiles(pl_geom, weights);
    Eigen::MatrixXd tiled_joint(12, 12), block;
    // Reorder tiled [E, G] blocks into channel-grouped [E_all, Gx, Gy, Gz].
    for (Eigen::Index i = 0; i < 3; ++i) {
        for (Eigen::Index j = 0; j < 3; ++j) {
            tiles.prepare(i, j);
            tiles.tile(0, block);
            tiled_joint(i, j) = block(0, 0);
            for (Eigen::Index d = 0; d < 3; ++d) {
                tiled_joint(i, 3 + 3 * d + j) = block(0, 1 + d);
                tiled_joint(3 + 3 * d + i, j) = block(1 + d, 0);
                for (Eigen::Index e = 0; e < 3; ++e) {
                    tiled_joint(3 + 3 * d + i, 3 + 3 * e + j) =
                        block(1 + d, 1 + e);
                }
            }
        }
    }
    EXPECT_LT((joint - tiled_joint).cwiseAbs().maxCoeff(), 1e-12);

    gpr::Observation train;
    train.R = rows.topRows(2);
    train.E.resize(2, 1);
    train.E << 0.42, 0.51;
    train.G.resize(2, 3);
    train.G << 0.12, -0.04, 0.08, 0.01, -0.03, 0.07;

    gpr::InputParameters params;
    params.sigma2.value = 1e-6;
    params.jitter_sigma2.value = 1e-8;

    gpr::GaussianProcessRegression gp_default, gp_hssvd;
    gp_default.initialize(params, conf);
    gp_default.setDisableOutputNormalization(true);
    gp_default.setHyperparameters(train, conf);
    gp_default.getSexpAtCovarianceFunction().setMagnSigma2(1.1);
    gp_default.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(
        0.8);
    gp_default.updateModelWithFullData(train);

    gp_hssvd.initialize(params, conf);
    gp_hssvd.setHssvdBackend(true);
    gp_hssvd.setDisableOutputNormalization(true);
    gp_hssvd.setHyperparameters(train, conf);
    gp_hssvd.getSexpAtCovarianceFunction().setMagnSigma2(1.1);
    gp_hssvd.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(0.8);
    gp_hssvd.updateModelWithFullData(train);

    gpr::Observation q_def, q_hssvd;
    q_def.R = rows.bottomRows(1);
    q_hssvd.R = rows.bottomRows(1);
    gp_default.calculatePotentialDispatched(q_def);
    gp_hssvd.calculatePotentialDispatched(q_hssvd);
    EXPECT_NEAR(q_def.E(0, 0), q_hssvd.E(0, 0), 1e-10);
    EXPECT_LT((q_def.G - q_hssvd.G).norm(), 1e-10);
}

TEST(PairCutoffTest, NarrowFcc100SlabRetainsFullMovingForceGramRankAcrossBand)
{
    // 2x2x2 Cu fcc(100) slab (a = 3.61 A, d_NN = a / sqrt(2) = 2.552655 A,
    // Lx = Ly = 2 * d_NN = 5.105311 A, open z) with 8 frozen substrate atoms
    // and 1 moving Cu adatom hopping from fourfold hollow across the twofold
    // bridge site.
    const double a = 3.61;
    const double d_nn = a / std::sqrt(2.0);
    const double lx = 2.0 * d_nn;
    const double z_bot = 6.0;
    const double z_top = z_bot + 0.5 * a;
    const double z_ads = z_top + 1.8;

    gpr::AtomsConfiguration base;
    base.cell[0] = lx;
    base.cell[4] = lx;
    base.n_pt = 1;
    base.pairtype.resize(1, 1);
    base.pairtype.setZero();
    base.atoms_mov.resize(1);
    base.atoms_mov.type.setZero();
    base.atoms_froz_active.resize(8);
    base.atoms_froz_active.type.setZero();
    const double sub[8][3] = {
        {0.5 * d_nn, 0.5 * d_nn, z_bot},
        {1.5 * d_nn, 0.5 * d_nn, z_bot},
        {0.5 * d_nn, 1.5 * d_nn, z_bot},
        {1.5 * d_nn, 1.5 * d_nn, z_bot},
        {0.0, 0.0, z_top},
        {d_nn, 0.0, z_top},
        {0.0, d_nn, z_top},
        {d_nn, d_nn, z_top},
    };
    for (int i = 0; i < 8; ++i) {
        for (int d = 0; d < 3; ++d) {
            base.atoms_froz_active.positions(0, 3 * i + d) = sub[i][d];
        }
    }

    const double r_unique = gpr::geometry::uniqueImageRadius(base.cell);
    ASSERT_NEAR(r_unique, d_nn, 1e-12);

    const std::array<Eigen::Vector3d, 3> path_sites = {
        Eigen::Vector3d(0.5 * d_nn, 0.5 * d_nn, z_ads),   // hollow
        Eigen::Vector3d(0.75 * d_nn, 0.5 * d_nn, z_ads),  // quarter-path
        Eigen::Vector3d(d_nn, 0.5 * d_nn, z_ads),         // bridge saddle
    };

    const auto gram_eigs = [&](double cutoff, double width,
                               const Eigen::Vector3d& pos) -> Eigen::Vector3d {
        auto conf = base;
        conf.pair_cutoff = cutoff;
        conf.pair_cutoff_width = width;
        conf.atoms_mov.positions = pos.transpose();
        gpr::Coord x(1, 3);
        x = pos.transpose();
        Eigen::VectorXd phi;
        gpr::EigenMatrix j_phi;
        gpr::InverseDistanceDescriptor::computeWithJacobian(x, conf, phi,
                                                            j_phi);
        const Eigen::Matrix3d gram = j_phi.transpose() * j_phi;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(gram);
        return eig.eigenvalues();
    };

    // Single-image uniqueImageRadius cutoff loses x-force span (rank 2) at
    // quarter-path and bridge because only 2 coplanar neighbours lie inside
    // r_unique = d_NN.
    for (std::size_t idx: {1U, 2U}) {
        const Eigen::Vector3d eigs = gram_eigs(r_unique, 0.0, path_sites[idx]);
        EXPECT_LT(eigs(0), 1e-14 * eigs(2));
        EXPECT_GT(eigs(1), 1.0);
    }

    // The lattice-summed 6.0 A cutoff, which bandPairCutoff gives this cell
    // (GPNEBConfigTest checks it), keeps full rank 3 and condition number
    // < 10 across every site.
    for (const auto& site: path_sites) {
        const Eigen::Vector3d eigs = gram_eigs(6.0, 1.0, site);
        EXPECT_GT(eigs(0), 0.04);
        const double cond = eigs(2) / eigs(0);
        EXPECT_LT(cond, 10.0);
    }

    // Even at an atop site (rank 1 under uniqueImageRadius because only the
    // single atom directly underneath lies inside d_NN), the 6.0 A lattice sum
    // retains full rank 3.
    const Eigen::Vector3d atop(0.0, 0.0, z_ads);
    const Eigen::Vector3d atop_before = gram_eigs(r_unique, 0.0, atop);
    EXPECT_LT(atop_before(1), 1e-14 * atop_before(2));
    const Eigen::Vector3d atop_after = gram_eigs(6.0, 1.0, atop);
    EXPECT_GT(atop_after(0), 0.01);
    EXPECT_LT(atop_after(2) / atop_after(0), 25.0);
}

// A wire, a skewed slab, a slab periodic along its first and third rows, and
// a triclinic bulk cell, every height between 2.6 and 3.1 A.
const std::array<std::array<double, 9>, 4> kSkewCells{{
    {2.6, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {3.0, 0.0, 0.0, 1.1, 2.6, 0.0, 0.0, 0.0, 0.0},
    {3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.0, 2.7},
    {3.1, 0.0, 0.0, 0.9, 2.8, 0.0, 0.6, -0.7, 2.9},
}};
const std::array<int, 4> kSkewRanks{1, 2, 2, 3};

// Every image of q - p strictly inside the cutoff, from lattice shifts of up
// to 12 along each periodic row, which covers the cells above.
std::vector<Eigen::Vector3d> bruteForceImages(const std::array<double, 9>& cell,
                                              const Eigen::Vector3d& p,
                                              const Eigen::Vector3d& q,
                                              double cutoff)
{
    std::vector<Eigen::Vector3d> rows;
    for (int r = 0; r < 3; ++r) {
        const Eigen::Vector3d row(cell[3 * r], cell[3 * r + 1],
                                  cell[3 * r + 2]);
        if (row.squaredNorm() > 0.0) rows.push_back(row);
    }
    int span[3]{};
    for (std::size_t r = 0; r < rows.size(); ++r)
        span[r] = 12;
    std::vector<Eigen::Vector3d> images;
    for (int i = -span[0]; i <= span[0]; ++i)
        for (int j = -span[1]; j <= span[1]; ++j)
            for (int k = -span[2]; k <= span[2]; ++k) {
                const int shift[3]{i, j, k};
                Eigen::Vector3d image = q - p;
                for (std::size_t r = 0; r < rows.size(); ++r)
                    image -= shift[r] * rows[r];
                const double norm2 = image.squaredNorm();
                if (norm2 > 0.0 && norm2 < cutoff * cutoff)
                    images.push_back(image);
            }
    return images;
}

TEST(PeriodicLatticeTest, ImagesMatchBruteForceOnWireSkewSlabAndTriclinicCells)
{
    const double cutoff = 6.0;
    for (std::size_t c = 0; c < kSkewCells.size(); ++c) {
        SCOPED_TRACE(c);
        const auto& cell = kSkewCells[c];
        const gpr::geometry::PeriodicLattice lattice(cell);
        EXPECT_EQ(lattice.rank(), kSkewRanks[c]);
        EXPECT_NEAR(lattice.minHeight(),
                    2.0 * gpr::geometry::uniqueImageRadius(cell), 1e-12);
        const Eigen::Vector3d a(cell[0], cell[1], cell[2]);
        const Eigen::Vector3d p(0.3, -0.2, 0.1);
        const Eigen::Vector3d q(1.7, 2.9, -0.4);
        // The same atom, a partner, and that partner seven rows away.
        for (const Eigen::Vector3d& partner:
             {Eigen::Vector3d(p), Eigen::Vector3d(q),
              Eigen::Vector3d(q + 7.0 * a)}) {
            std::vector<Eigen::Vector3d> found;
            ASSERT_TRUE(lattice.forEachWithinCutoff(
                p, partner, cutoff,
                [&](const Eigen::Vector3d& image, double r) {
                    EXPECT_DOUBLE_EQ(r, image.norm());
                    found.push_back(image);
                }));
            const auto expected = bruteForceImages(cell, p, partner, cutoff);
            EXPECT_GT(expected.size(), 1U);
            ASSERT_EQ(found.size(), expected.size());
            for (const auto& image: expected)
                EXPECT_TRUE(std::any_of(found.begin(), found.end(),
                                        [&](const Eigen::Vector3d& other) {
                                            return (other - image).norm() <
                                                   1e-12;
                                        }))
                    << image.transpose();
        }
    }
}

TEST(PeriodicLatticeTest, PairCutoffAndPairLocalFeaturesAgreeOnSkewCells)
{
    for (std::size_t c = 0; c < kSkewCells.size(); ++c) {
        SCOPED_TRACE(c);
        gpr::AtomsConfiguration conf;
        std::copy(kSkewCells[c].begin(), kSkewCells[c].end(), conf.cell);
        conf.pair_cutoff = 5.0;
        conf.pair_cutoff_width = 1.0;
        conf.n_pt = 1;
        conf.pairtype.resize(1, 1);
        conf.pairtype.setZero();
        conf.atoms_mov.resize(1);
        conf.atoms_mov.type.setZero();
        conf.atoms_mov.positions << 0.4, 0.3, 1.2;
        conf.atoms_froz_active.resize(2);
        conf.atoms_froz_active.type.setZero();
        conf.atoms_froz_active.positions << 0.0, 0.0, 0.0, 1.4, 1.1, 0.2;
        gpr::Coord rows(2, 3);
        rows << 0.4, 0.3, 1.2, 1.9, -0.6, 1.0;

        // radialPairFeatures sums the images that linkcell lists, and
        // PairLocalKernel the images of PeriodicLattice.
        const auto features = gpr::cutoffPairFeatures(rows, conf);
        gpr::pairlocal::Geometry geometry;
        ASSERT_TRUE(gpr::pairlocal::buildGeometry(conf, rows, geometry));
        ASSERT_EQ(geometry.pairs.size(), 2U);
        for (Eigen::Index row = 0; row < rows.rows(); ++row) {
            ASSERT_EQ(features[row].size(), 2U);
            for (std::size_t f = 0; f < geometry.pairs.size(); ++f) {
                const auto& pair = geometry.pairs[f];
                // Frozen atom i is -1 - i here and moving + i in PairCutoff.
                ASSERT_LT(pair.second, 0);
                const Eigen::Index second = 1 + (-1 - pair.second);
                const auto match =
                    std::find_if(features[row].begin(), features[row].end(),
                                 [&](const gpr::CutoffPairFeature& feature) {
                                     return feature.first == pair.first &&
                                            feature.second == second;
                                 });
                ASSERT_NE(match, features[row].end());
                const auto index = static_cast<Eigen::Index>(f);
                EXPECT_NEAR(geometry.q(row, index), match->value, 1e-12);
                EXPECT_LT(
                    (geometry.grad.block(row, 3 * index, 1, 3).transpose() -
                     match->gradient)
                        .norm(),
                    1e-12);
            }
        }
    }
}

TEST(PeriodicLatticeTest, ImageSumRefusesACutoffFarBeyondTheCell)
{
    // A unit cube visits (floor(2 R) + 2)^3 shifts per pair.
    const double unit[3]{1.0, 1.0, 1.0};
    EXPECT_EQ(gpr::geometry::periodicImageShifts(3, unit, 49.9),
              101.0 * 101.0 * 101.0);
    EXPECT_NO_THROW(gpr::geometry::requirePeriodicImageBudget(3, unit, 49.9));
    EXPECT_THROW(gpr::geometry::requirePeriodicImageBudget(3, unit, 50.0),
                 std::invalid_argument);
    EXPECT_NO_THROW(gpr::geometry::requirePeriodicImageBudget(0, unit, 1e30));

    const auto expect_refused = [](const auto& call) {
        try {
            call();
            ADD_FAILURE() << "the cutoff was not refused";
        } catch (const std::invalid_argument& error) {
            EXPECT_NE(std::string(error.what()).find("lattice images per pair"),
                      std::string::npos)
                << error.what();
        }
    };
    const std::array<double, 9> cube{1.0, 0.0, 0.0, 0.0, 1.0,
                                     0.0, 0.0, 0.0, 1.0};
    const gpr::geometry::PeriodicLattice lattice(cube);
    expect_refused([&] {
        (void)lattice.forEachWithinCutoff(
            Eigen::Vector3d::Zero(), Eigen::Vector3d(0.3, 0.2, 0.1), 50.0,
            [](const Eigen::Vector3d&, double) {});
    });

    // A 0.5 A cube under a 30 A cutoff needs 122^3 shifts per pair.
    gpr::AtomsConfiguration conf;
    conf.cell[0] = conf.cell[4] = conf.cell[8] = 0.5;
    conf.pair_cutoff = 30.0;
    conf.pair_cutoff_width = 1.0;
    conf.n_pt = 1;
    conf.pairtype.resize(1, 1);
    conf.pairtype.setZero();
    conf.atoms_mov.resize(1);
    conf.atoms_mov.type.setZero();
    conf.atoms_mov.positions << 0.1, 0.2, 0.3;
    conf.atoms_froz_active.resize(1);
    conf.atoms_froz_active.type.setZero();
    conf.atoms_froz_active.positions << 0.0, 0.0, 0.0;
    gpr::Coord x(1, 3);
    x << 0.1, 0.2, 0.3;
    expect_refused([&] { (void)gpr::cutoffPairFeatures(x, conf); });
    gpr::pairlocal::Geometry geometry;
    expect_refused(
        [&] { (void)gpr::pairlocal::buildGeometry(conf, x, geometry); });
}

}  // namespace
