// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <cmath>
#include <cstdint>
#include <impl/Kokkos_Profiling.hpp>
#include <string_view>

#include "gpr/linalg/KokkosMolecularPosterior.h"
#include "structures/Structures.h"

namespace {
using namespace gpr;
using gpr::linalg::KokkosMolecularPosterior;
AtomsConfiguration configuration()
{
    AtomsConfiguration conf;
    conf.n_pt = 1;
    conf.pairtype = FieldMatrixi::Zero(1, 1);
    conf.atoms_mov.type = FieldMatrixIdx::Zero(1, 2);
    conf.atoms_mov.positions = Coord::Zero(1, 6);
    conf.atoms_froz_active.type.resize(1, 0);
    conf.atoms_froz_active.positions.resize(1, 0);
    return conf;
}
struct Observations {
    EigenMatrix rows;
    Eigen::VectorXd channels;
};
Observations observations()
{
    EigenMatrix points(2, 6);
    points << 0., 0., 0., 1.2, .2, -.1, .1, .2, -.3, 1.5, -.1, .4;
    Observations data{EigenMatrix(14, 6), Eigen::VectorXd(14)};
    for (int c = 0; c < 7; ++c) {
        data.rows.middleRows(2 * c, 2) = points;
        data.channels.segment(2 * c, 2).setConstant(c);
    }
    return data;
}
struct Feature {
    double q, jacobian;
};
Feature feature(const EigenMatrix& x, int row, int channel)
{
    const Eigen::Vector3d dr =
        x.row(row).head(3).transpose() - x.row(row).tail(3).transpose();
    const double radius = dr.norm();
    double slope = 0.;
    if (channel)
        slope = (channel <= 3 ? -1. : 1.) * dr((channel - 1) % 3) /
                (radius * radius * radius);
    return {1. / radius, slope};
}
EigenMatrix kernel(const Observations& left, const Observations& right,
                   double magnitude, double constant, double length)
{
    EigenMatrix result(left.rows.rows(), right.rows.rows());
    for (Eigen::Index i = 0; i < result.rows(); ++i)
        for (Eigen::Index j = 0; j < result.cols(); ++j) {
            const auto a = feature(left.rows, i, left.channels(i));
            const auto b = feature(right.rows, j, right.channels(j));
            const double delta = a.q - b.q, s = 1. / (length * length),
                         k = magnitude * std::exp(-delta * delta * s);
            if (left.channels(i) == 0 && right.channels(j) == 0)
                result(i, j) = k + constant;
            else if (right.channels(j) == 0)
                result(i, j) = -2 * k * delta * a.jacobian * s;
            else if (left.channels(i) == 0)
                result(i, j) = 2 * k * delta * b.jacobian * s;
            else
                result(i, j) = k * (2 * s - 4 * delta * delta * s * s) *
                               a.jacobian * b.jacobian;
        }
    return result;
}
double nll(const EigenMatrix& c, const Eigen::VectorXd& y)
{
    const Eigen::LLT<EigenMatrix> factor(c);
    const EigenMatrix L = factor.matrixL();
    return L.diagonal().array().log().sum() + .5 * y.dot(factor.solve(y)) +
           .5 * y.size() * std::log(2 * std::acos(-1.));
}
}  // namespace

TEST(KokkosMolecularPosterior, FitsAndPredictsFromCompactDeviceDescriptors)
{
    KokkosMolecularPosterior model(configuration());
    const auto data = observations();
    const Eigen::VectorXd y = Eigen::VectorXd::LinSpaced(14, -.2, .3);
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(14, .02, .04);
    const double m = 1.7, c = .3, l = .9, eta = 1e-7, jitter = 1e-8;
    auto covariance = kernel(data, data, m, c, l);
    covariance.diagonal().array() *= 1 + eta;
    covariance.diagonal() += noise;
    covariance.diagonal().array() += jitter;
    const double actual =
        model.condition(data.rows, data.channels, y, noise,
                        Eigen::VectorXd::Constant(1, l), m, c, eta, jitter);
    ASSERT_TRUE(model.valid());
    EXPECT_NEAR(actual, nll(covariance, y), 1e-11);
    EXPECT_EQ(model.stats().descriptor_entries, 8u);
    const auto factor = model.factorHandle();
    ASSERT_TRUE(factor);
    EXPECT_EQ(factor->transferStats().factor_uploads, 0u);
    const Eigen::LLT<EigenMatrix> ll(covariance);
    const EigenMatrix dense_factor = ll.matrixL();
    EXPECT_LT((model.downloadFactor() - dense_factor).norm(), 1e-11);
    EXPECT_LT((model.downloadAlpha() - ll.solve(y)).norm(), 1e-10);
    const EigenMatrix rhs = EigenMatrix::Identity(14, 3);
    EXPECT_LT((factor->solve(rhs) - ll.solve(rhs)).norm(), 1e-10);
    Eigen::VectorXd mean, variance;
    model.predict(data.rows, data.channels, &mean, &variance);
    const EigenMatrix cross = kernel(data, data, m, c, l);
    EXPECT_LT((mean - cross.transpose() * ll.solve(y)).norm(), 1e-10);
    const Eigen::VectorXd expected_variance =
        cross.diagonal() - (cross.array() * ll.solve(cross).array())
                               .colwise()
                               .sum()
                               .transpose()
                               .matrix();
    EXPECT_LT((variance - expected_variance).norm(), 1e-10);
    const auto before = model.stats();
    model.predict(data.rows, data.channels, nullptr, &variance);
    EXPECT_EQ(model.stats().input_bytes, before.input_bytes);
    EXPECT_EQ(model.stats().descriptor_builds, before.descriptor_builds);
    EXPECT_EQ(model.stats().output_bytes - before.output_bytes,
              14 * sizeof(double));
    const Eigen::VectorXd gradient = model.gradient();
    const double h = 1e-5;
    for (int parameter = 0; parameter < 2; ++parameter) {
        auto evaluate = [&](double sign) {
            const double magnitude =
                m * std::exp(parameter == 0 ? sign * h : 0.0);
            const double length = l * std::exp(parameter == 1 ? sign * h : 0.0);
            auto matrix = kernel(data, data, magnitude, c, length);
            matrix.diagonal().array() *= 1 + eta;
            matrix.diagonal() += noise;
            matrix.diagonal().array() += jitter;
            return nll(matrix, y);
        };
        EXPECT_NEAR(gradient(parameter), (evaluate(1) - evaluate(-1)) / (2 * h),
                    2e-7);
    }
    const auto factor_count = model.stats().factorizations;
    const Eigen::VectorXd shifted = y.array() + .2;
    model.setTargets(shifted);
    model.predict(data.rows, data.channels, &mean, nullptr);
    EXPECT_LT((mean - cross.transpose() * ll.solve(shifted)).norm(), 1e-10);
    EXPECT_EQ(model.stats().factorizations, factor_count);
}

TEST(KokkosMolecularPosterior, StableVarianceIsCheckedAgainstTheFactorAllowance)
{
    KokkosMolecularPosterior model(configuration());
    const auto data = observations();
    const Eigen::VectorXd y = Eigen::VectorXd::LinSpaced(14, -.2, .3);
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(14, .02, .04);
    model.condition(data.rows, data.channels, y, noise,
                    Eigen::VectorXd::Constant(1, .9), 1.7, .3, 1e-7, 1e-8);
    ASSERT_TRUE(model.valid());

    Eigen::VectorXd plain, stable, again;
    model.predict(data.rows, data.channels, nullptr, &plain, false);
    EXPECT_NO_THROW(
        model.predict(data.rows, data.channels, nullptr, &stable, true));
    EXPECT_TRUE(stable.allFinite());
    EXPECT_GE(stable.minCoeff(), 0.0);
    EXPECT_LT((stable - plain).cwiseAbs().maxCoeff(), 1e-10);
    const double relative = model.factorHandle()->schurRelativeError();
    EXPECT_GT(relative, 0.0);
    EXPECT_LT(relative, 1e-6);
    EXPECT_NO_THROW(
        model.predict(data.rows, data.channels, nullptr, &again, true));
    EXPECT_EQ(again.size(), stable.size());
}

TEST(KokkosMolecularPosterior,
     RefitsWithoutRebuildingDescriptorsAndKeepsModelsIndependent)
{
    const auto conf = configuration();
    KokkosMolecularPosterior first(conf), second(conf);
    const auto data = observations();
    const Eigen::VectorXd y = Eigen::VectorXd::Ones(14),
                          noise = Eigen::VectorXd::Constant(14, .01),
                          lengths = Eigen::VectorXd::Constant(1, .8);
    ASSERT_TRUE(std::isfinite(first.condition(data.rows, data.channels, y,
                                              noise, lengths, 1., .2, 0., 0.)));
    ASSERT_TRUE(std::isfinite(second.condition(
        data.rows, data.channels, 2 * y, noise, lengths, 1., .2, 0., 0.)));
    Eigen::VectorXd original, other, again;
    first.predict(data.rows, data.channels, &original, nullptr);
    second.predict(data.rows, data.channels, &other, nullptr);
    EXPECT_LT((other - 2 * original).norm(), 1e-9);
    const auto before = first.stats();
    ASSERT_TRUE(std::isfinite(first.condition(
        data.rows, data.channels, y, noise, lengths, 1.2, .2, 0., 0.)));
    EXPECT_EQ(first.stats().descriptor_builds, before.descriptor_builds);
    second.predict(data.rows, data.channels, &again, nullptr);
    EXPECT_EQ((again - other).norm(), 0.);
}

namespace {
struct TransferAudit {
    decltype(Kokkos::Tools::Experimental::get_callbacks()) saved;
    std::uint64_t largest_download = 0, matrix_uploads = 0,
                  matrix_downloads = 0;
    static TransferAudit* active;
    TransferAudit() : saved(Kokkos::Tools::Experimental::get_callbacks())
    {
        active = this;
        Kokkos::Tools::Experimental::set_begin_deep_copy_callback(copy);
    }
    ~TransferAudit()
    {
        Kokkos::Tools::Experimental::set_callbacks(saved);
        active = nullptr;
    }
    static void copy(Kokkos::Tools::SpaceHandle destination, const char* dl,
                     const void* dp, Kokkos::Tools::SpaceHandle source,
                     const char* sl, const void* sp, std::uint64_t bytes)
    {
        auto& audit = *active;
        const bool from_host = std::string_view(source.name) == "HostSpace";
        const bool to_host = std::string_view(destination.name) == "HostSpace";
        if (to_host && !from_host) {
            audit.largest_download = std::max(audit.largest_download, bytes);
            if (bytes == 14 * 14 * sizeof(double)) ++audit.matrix_downloads;
        }
        if (from_host && !to_host && bytes == 14 * 14 * sizeof(double))
            ++audit.matrix_uploads;
        if (audit.saved.begin_deep_copy)
            audit.saved.begin_deep_copy(destination, dl, dp, source, sl, sp,
                                        bytes);
    }
};
TransferAudit* TransferAudit::active = nullptr;
}  // namespace

TEST(KokkosMolecularPosterior, RuntimeCopiesExcludeIntermediateMatrices)
{
    KokkosMolecularPosterior model(configuration());
    const auto data = observations();
    const Eigen::VectorXd y = Eigen::VectorXd::Ones(14),
                          noise = Eigen::VectorXd::Constant(14, .01),
                          lengths = Eigen::VectorXd::Constant(1, .8);
    TransferAudit copies;
    ASSERT_TRUE(std::isfinite(model.condition(data.rows, data.channels, y,
                                              noise, lengths, 1., .2, 0., 0.)));
    const auto gradient = model.gradient();
    EXPECT_TRUE(gradient.allFinite());
    Eigen::VectorXd mean, variance;
    model.predict(data.rows, data.channels, &mean, &variance);
    EXPECT_TRUE(mean.allFinite());
    EXPECT_TRUE(variance.allFinite());
    EXPECT_EQ(copies.matrix_uploads, 0u);
    EXPECT_EQ(copies.matrix_downloads, 0u);
    EXPECT_LE(copies.largest_download, 14 * sizeof(double));
    EXPECT_EQ(model.factorHandle()->transferStats().factor_uploads, 0u);
}

TEST(KokkosMolecularPosterior,
     BordersFixedHyperparametersAndPreservesRejectedAppend)
{
    KokkosMolecularPosterior model(configuration());
    const auto old = observations();
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(14, .02),
                          y = Eigen::VectorXd::LinSpaced(14, -.2, .3),
                          lengths = Eigen::VectorXd::Constant(1, .9);
    ASSERT_TRUE(std::isfinite(model.condition(old.rows, old.channels, y, noise,
                                              lengths, 1.7, .3, 0., 1e-8)));
    Observations extended{EigenMatrix(21, 6), Eigen::VectorXd(21)};
    extended.rows.topRows(14) = old.rows;
    extended.channels.head(14) = old.channels;
    const Eigen::RowVectorXd point =
        (Eigen::RowVectorXd(6) << -.1, .2, .1, 1.7, .3, -.2).finished();
    for (int c = 0; c < 7; ++c) {
        extended.rows.row(14 + c) = point;
        extended.channels(14 + c) = c;
    }
    Eigen::VectorXd targets = Eigen::VectorXd::LinSpaced(21, -.2, .4);
    targets.head(14) = y;
    const Eigen::VectorXd extended_noise = Eigen::VectorXd::Constant(21, .02);
    const auto before = model.stats();
    const double result =
        model.condition(extended.rows, extended.channels, targets,
                        extended_noise, lengths, 1.7, .3, 0., 1e-8, true);
    ASSERT_TRUE(std::isfinite(result));
    EXPECT_EQ(model.stats().factorizations, before.factorizations);
    EXPECT_EQ(model.stats().appends, before.appends + 1);
    auto covariance = kernel(extended, extended, 1.7, .3, .9);
    covariance.diagonal().array() += .02 + 1e-8;
    const Eigen::LLT<EigenMatrix> reference(covariance);
    const EigenMatrix expected_factor = reference.matrixL();
    EXPECT_NEAR(result, nll(covariance, targets), 1e-10);
    EXPECT_LT((model.downloadFactor() - expected_factor).norm(), 1e-10);
    EXPECT_LT((model.downloadAlpha() - reference.solve(targets)).norm(), 1e-9);
    Eigen::VectorXd mean, variance;
    model.predict(extended.rows, extended.channels, &mean, &variance);
    const auto saved = mean;
    const double refused =
        model.condition(extended.rows, extended.channels, targets,
                        extended_noise, lengths, 2., .3, 0., 1e-8, true);
    EXPECT_FALSE(std::isfinite(refused));
    ASSERT_TRUE(model.valid());
    model.predict(extended.rows, extended.channels, &mean, nullptr);
    EXPECT_EQ((mean - saved).norm(), 0.);
}

// setTargets stores the new observations in s.targets. A later
// hyperparameter condition rebuilds the factor and must still read those
// targets. MALLOC_PERTURB_ fills a recycled allocation, so a dangling
// alias cannot match the host objective.
TEST(KokkosMolecularPosterior, RefreshedTargetsSurviveTheNextCondition)
{
    KokkosMolecularPosterior model(configuration());
    const auto data = observations();
    const Eigen::VectorXd y = Eigen::VectorXd::LinSpaced(14, -.2, .3);
    const Eigen::VectorXd shifted = y.array() + 0.2;
    const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(14, .02, .04);
    const double m = 1.7, c = .3, l = .9, eta = 1e-7, jitter = 1e-8;
    const Eigen::VectorXd lengths = Eigen::VectorXd::Constant(1, l);
    ASSERT_TRUE(std::isfinite(model.condition(
        data.rows, data.channels, y, noise, lengths, m, c, eta, jitter)));
    model.setTargets(shifted);
    const double refreshed =
        model.condition(data.rows, data.channels, shifted, noise, lengths,
                        m * 1.1, c, eta, jitter);
    ASSERT_TRUE(std::isfinite(refreshed));
    auto covariance = kernel(data, data, m * 1.1, c, l);
    covariance.diagonal().array() *= 1 + eta;
    covariance.diagonal() += noise;
    covariance.diagonal().array() += jitter;
    EXPECT_NEAR(refreshed, nll(covariance, shifted), 1e-10);
}
