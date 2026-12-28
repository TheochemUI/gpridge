// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <rgsafemath_exact.hpp>
#include <stdexcept>
#include <vector>

#include "../../../gpr/linalg/CompensatedSum.h"
#include "../../../gpr/linalg/ExactSum.h"
#include "../../../gpr/linalg/OzakiScheme.h"
#include "../../../gpr/linalg/OzakiSchemeII.h"
#include "gpr/auxiliary/PairCutoff.h"
#include "gpr/covariance_functions/SexpatCF.h"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/linalg/LocalExecutor.h"
#include "gpr/ml/GaussianProcessRegression.h"

namespace {

double throughSum(const double* left, const double* right, int length)
{
    gpr::linalg::CompensatedSum sum;
    for (int i = 0; i < length; ++i)
        sum.addProduct(left[i], right[i]);
    return sum.value();
}

// Column (2^54, 1, -2^54). A plain product with (1, 1, 1) loses the 1.
struct CancellationColumn {
    void calculateCovarianceMatrix(const gpr::Coord& left, gpr::Coord&,
                                   gpr::FieldMatrixd& covariance) const
    {
        covariance.resize(left.rows(), 1);
        covariance.setZero();
        if (left.rows() != 3) return;
        covariance(0, 0) = 0x1p54;
        covariance(1, 0) = 1.0;
        covariance(2, 0) = -0x1p54;
    }

    void ginput2(const gpr::Coord& left, gpr::Coord& right,
                 gpr::FieldMatrixIdx&,
                 std::vector<gpr::FieldMatrixd>& blocks) const
    {
        blocks.resize(1);
        blocks[0] = gpr::FieldMatrixd::Zero(left.rows(), right.rows());
    }

    void ginput3(const gpr::Coord& left, gpr::Coord& right,
                 gpr::FieldMatrixIdx&, gpr::FieldMatrixIdx&,
                 std::vector<gpr::FieldMatrixd>& blocks) const
    {
        blocks.resize(1);
        blocks[0] = gpr::FieldMatrixd::Zero(left.rows(), right.rows());
    }

    void ginput4(const gpr::Coord& left, gpr::Coord& right,
                 gpr::FieldMatrixIdx&,
                 std::vector<gpr::FieldMatrixd>& blocks) const
    {
        blocks.resize(1);
        blocks[0] = gpr::FieldMatrixd::Zero(left.rows(), right.rows());
    }
};

class StoredProductMean final : public gpr::GaussianProcessRegression {
public:
    void installCancelledWeights()
    {
        setHssvdBackend(false);
        getConstantCovarianceFunction().setConstSigma2(1.0);
        getSexpAtCovarianceFunction().setMagnSigma2(0.0);
        R_matrix = gpr::EigenMatrix::Zero(3, 1);
        R_indices = Eigen::VectorXd::Zero(3);
        a.resize(3);
        a << 0x1p54, 1.0, -0x1p54;
    }

    double predictEnergy()
    {
        gpr::Observation query;
        query.R = gpr::Coord::Zero(1, 1);
        calculatePotential(query);
        return query.E(0, 0);
    }

    double crossCovariance()
    {
        CancellationColumn covariance;
        const gpr::EigenMatrix train = gpr::EigenMatrix::Zero(3, 1);
        const gpr::EigenMatrix query = gpr::EigenMatrix::Zero(1, 1);
        const Eigen::VectorXd train_index = Eigen::VectorXd::Zero(3);
        const Eigen::VectorXd query_index = Eigen::VectorXd::Zero(1);
        Eigen::VectorXd train_unique, query_unique;
        extractUniqueIndices(train_index, train_unique);
        extractUniqueIndices(query_index, query_unique);
        Eigen::VectorXd weights(3);
        weights << 1.0, 1.0, 1.0;
        Eigen::VectorXd output;
        accumulateCrossCovarianceMatVecLocal(
            train, query, train_index, train_unique, query_index, query_unique,
            covariance, weights, output, false, true);
        return output(0);
    }
};

gpr::AtomsConfiguration cancellationConfiguration()
{
    gpr::AtomsConfiguration configuration;
    configuration.atoms_mov.positions = gpr::Coord::Zero(1, 6);
    configuration.atoms_mov.type = gpr::FieldMatrixIdx::Zero(1, 2);
    configuration.pairtype = gpr::FieldMatrixi::Zero(1, 1);
    configuration.n_pt = 1;
    configuration.pair_cutoff = 5.0;
    configuration.pair_cutoff_width = 1.0;
    configuration.cell[0] = configuration.cell[4] = configuration.cell[8] =
        20.0;
    return configuration;
}

gpr::Coord cancellationGeometry()
{
    gpr::Coord geometry(1, 6);
    geometry << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    return geometry;
}

// Identical geometries make every kernel 1. Energy coefficients are the
// cancellation triple. Length 1 and a unit separation along x turn the
// gradient weights 2^53, 1/2, -2^53 into that same triple on one Cartesian
// slot and its negative on the other atom.
void sexpatCancelledMean(double& energy, double& gradient, double& opposite)
{
    const gpr::AtomsConfiguration configuration = cancellationConfiguration();
    gpr::SexpatCF primitive;
    primitive.setConfInfo(configuration);
    primitive.setMagnSigma2(1.0);
    primitive.setLengthScale(1.0);
    const gpr::Sexpat kernel(primitive);
    const gpr::Coord geometry = cancellationGeometry();
    gpr::Coord training(3, 6);
    training.row(0) = geometry.row(0);
    training.row(1) = geometry.row(0);
    training.row(2) = geometry.row(0);
    Eigen::VectorXd alpha_energy(3);
    alpha_energy << 0x1p54, 1.0, -0x1p54;
    Eigen::VectorXd alpha_gradient = Eigen::VectorXd::Zero(21);
    alpha_gradient(3) = 0x1p53;
    alpha_gradient(4) = 0.5;
    alpha_gradient(5) = -0x1p53;
    Eigen::VectorXd mu_energy = Eigen::VectorXd::Zero(1);
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        mu_gradient = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                    Eigen::RowMajor>::Zero(1, 6);
    kernel.predictMeanAlphaK(training, geometry, alpha_energy, alpha_gradient,
                             mu_energy, mu_gradient);
    energy = mu_energy(0);
    gradient = mu_gradient(0, 0);
    opposite = mu_gradient(0, 3);
}

}  // namespace

// OpenBLAS GEMM and Eigen's own product disagree in the hyperparameter
// Newton step. On the published ethane band that last-digit gap changes
// the inner exit and the oracle count. The shared path therefore does
// not compile with EIGEN_USE_BLAS. OpenBLAS stays linked for the
// explicit LAPACK symbols.
TEST(PredictProduct, GpAlgebraDoesNotContractThroughVendorBlas)
{
#ifdef EIGEN_USE_BLAS
    FAIL() << "EIGEN_USE_BLAS is set; band oracle counts follow the BLAS "
              "library";
#else
    SUCCEED();
#endif
}

TEST(PredictProduct, SelectorMatchesCompensatedAndNamesEachMode)
{
    // 2^54 + 1 - 2^54. A plain dot returns 0. The compensated sum returns 1.
    const double left[] = {0x1p54, 1.0, -0x1p54};
    const double right[] = {1.0, 1.0, 1.0};
    const int length = 3;
    std::cout << std::setprecision(17);
    gpr::linalg::CompensatedSum neumaier;
    for (int i = 0; i < length; ++i)
        neumaier.addProduct(left[i], right[i]);
    const double expected = neumaier.value();
    const auto features = gpr::cutoffPairFeatures(cancellationGeometry(),
                                                  cancellationConfiguration());
    ASSERT_EQ(features.size(), 1u);
    ASSERT_EQ(features[0].size(), 1u);
    ASSERT_DOUBLE_EQ(features[0][0].gradient(0), 1.0);

    StoredProductMean model;
    model.installCancelledWeights();
    const auto evaluate = [&](const char* label) {
        const double result = gpr::linalg::evaluateStoredProduct(
            left, right, length, gpr::linalg::productMode());
        const double predict_energy = model.predictEnergy();
        const double gpr_result = model.crossCovariance();
        double sexpat_energy = 0.0;
        double sexpat_gradient = 0.0;
        double sexpat_opposite = 0.0;
        sexpatCancelledMean(sexpat_energy, sexpat_gradient, sexpat_opposite);
        std::cout << label << result << " predict_energy=" << predict_energy
                  << " gpr_result=" << gpr_result
                  << " sexpat_energy=" << sexpat_energy
                  << " sexpat_gradient=" << sexpat_gradient
                  << " sexpat_opposite=" << sexpat_opposite << std::endl;
        EXPECT_EQ(predict_energy, expected);
        EXPECT_EQ(gpr_result, expected);
        EXPECT_EQ(sexpat_energy, expected);
        EXPECT_EQ(sexpat_gradient, expected);
        EXPECT_EQ(sexpat_opposite, -expected);
        return result;
    };

    ASSERT_TRUE(gpr::linalg::selectPredictProduct(nullptr));
    EXPECT_EQ(gpr::linalg::productMode(),
              gpr::linalg::ProductMode::Compensated);
    const double unset = evaluate("unset_mode=compensated unset_result=");
    EXPECT_EQ(unset, expected);

    ASSERT_TRUE(gpr::linalg::selectPredictProduct("scheme1"));
    EXPECT_EQ(gpr::linalg::productMode(), gpr::linalg::ProductMode::SchemeI);
    EXPECT_EQ(evaluate("scheme1_result="), expected);

    ASSERT_TRUE(gpr::linalg::selectPredictProduct("scheme2"));
    EXPECT_EQ(gpr::linalg::productMode(), gpr::linalg::ProductMode::SchemeII);
    EXPECT_EQ(evaluate("scheme2_result="), expected);

    // kernel_float needs its device library; a host without it refuses the
    // selection and leaves the previous product in place.
    if (gpr::linalg::kernelFloatProductAvailable()) {
        ASSERT_TRUE(gpr::linalg::selectPredictProduct("kernel_float"));
        EXPECT_EQ(gpr::linalg::productMode(),
                  gpr::linalg::ProductMode::KernelFloat);
        EXPECT_EQ(evaluate("kernel_float_result="), expected);
    } else {
        EXPECT_FALSE(gpr::linalg::selectPredictProduct("kernel_float"));
        EXPECT_EQ(gpr::linalg::productMode(),
                  gpr::linalg::ProductMode::SchemeII);
        std::cout << "kernel_float_result=refused_no_device_library"
                  << std::endl;
    }

    EXPECT_FALSE(gpr::linalg::selectPredictProduct("no-such-product"));
    ASSERT_TRUE(gpr::linalg::selectPredictProduct("compensated"));
    EXPECT_EQ(gpr::linalg::productMode(),
              gpr::linalg::ProductMode::Compensated);
    EXPECT_EQ(evaluate("compensated_result="), expected);
    EXPECT_EQ(unset, expected);
}

TEST(PredictProduct, TrainingPartsRemainValidInEveryPredictionMode)
{
    for (const char* mode:
         {"compensated", "scheme1", "scheme2", "kernel_float"}) {
        if (std::strcmp(mode, "kernel_float") == 0 &&
            !gpr::linalg::kernelFloatProductAvailable()) {
            EXPECT_FALSE(gpr::linalg::selectPredictProduct(mode));
            continue;
        }
        ASSERT_TRUE(gpr::linalg::selectPredictProduct(mode));
        gpr::linalg::CompensatedSum first, second, combined;
        first.addProduct(0x1.0000000000001p0, 0x1.ffffffffffffep-1);
        second.addProduct(-1.0, 1.0);
        combined.add(first.sum);
        combined.add(second.sum);
        combined.add(first.corr);
        combined.add(second.corr);
        EXPECT_EQ(first.sum, 1.0) << mode;
        EXPECT_EQ(first.corr, -0x1p-104) << mode;
        EXPECT_EQ(combined.value(), -0x1p-104) << mode;
    }
    ASSERT_TRUE(gpr::linalg::selectPredictProduct(nullptr));
}

TEST(PredictProduct, ExplicitCompensatedEvaluationIgnoresPredictionSelector)
{
    const double left[] = {1.0, 2.0};
    const double right[] = {3.0, 4.0};
    ASSERT_TRUE(gpr::linalg::selectPredictProduct("scheme2"));
    EXPECT_EQ(gpr::linalg::evaluateStoredProduct(
                  left, right, 2, gpr::linalg::ProductMode::Compensated),
              11.0);
    ASSERT_TRUE(gpr::linalg::selectPredictProduct(nullptr));
}

TEST(PredictProduct, PredictionCapturesModeAndRetainsProductResiduals)
{
    for (const char* mode: {"scheme1", "scheme2"}) {
        ASSERT_TRUE(gpr::linalg::selectPredictProduct(mode));
        gpr::linalg::PredictProduct product;
        product.addProduct(0x1.0000000000001p0, 0x1.ffffffffffffep-1);
        product.addProduct(-1.0, 1.0);
        ASSERT_TRUE(gpr::linalg::selectPredictProduct(nullptr));
        EXPECT_EQ(product.value(), -0x1p-104) << mode;
        product.clear();
        product.addProduct(2.0, 3.0);
        EXPECT_EQ(product.value(), 6.0) << mode;
    }
}

TEST(PredictProduct, BatchesKeepIndependentLengthsAndCancellation)
{
    using namespace gpr::linalg;
    const double a[] = {0x1p54, 1.0, -0x1p54};
    const double b[] = {1.0, 1.0, 1.0};
    const double c[] = {2.0, 4.0};
    const double d[] = {3.0, 5.0};
    const StoredProduct inputs[] = {
        {a, b, 3}, {nullptr, nullptr, 0}, {c, d, 2}};
    for (auto mode: {ProductMode::Compensated, ProductMode::SchemeI,
                     ProductMode::SchemeII}) {
        double values[] = {-10.0, -20.0, -30.0};
        evaluateStoredProducts(inputs, 3, mode, values);
        EXPECT_EQ(values[0], 1.0);
        EXPECT_EQ(values[1], 0.0);
        EXPECT_EQ(values[2], 26.0);
    }
}

TEST(PredictProduct, BatchedPredictionsPreserveEachSelectedArithmetic)
{
    using namespace gpr::linalg;
    PredictProduct compensated(ProductMode::Compensated),
        exact(ProductMode::SchemeII);
    for (auto* product: {&compensated, &exact}) {
        product->addProduct(0x1.0000000000001p0, 0x1.ffffffffffffep-1);
        product->addProduct(-1.0, 1.0);
    }
    std::vector<double> values;
    PredictProduct::evaluateTogether({&compensated, &exact}, values);
    ASSERT_EQ(values.size(), 2);
    // Both keep the FMA residual. Summing only fl(a*b) returned 0.
    EXPECT_EQ(values[0], -0x1p-104);
    EXPECT_EQ(values[1], -0x1p-104);
    PredictProduct::evaluateTogether({}, values);
    EXPECT_TRUE(values.empty());
}

TEST(PredictProduct, InvalidBatchDoesNotOverwriteOutputs)
{
    using namespace gpr::linalg;
    const double a[] = {2.0};
    const StoredProduct inputs[] = {{a, a, 1}, {nullptr, a, 1}};
    double values[] = {11.0, 13.0};
    EXPECT_THROW(
        evaluateStoredProducts(inputs, 2, ProductMode::SchemeII, values),
        std::invalid_argument);
    EXPECT_EQ(values[0], 11.0);
    EXPECT_EQ(values[1], 13.0);
    EXPECT_THROW(
        evaluateStoredProducts(nullptr, -1, ProductMode::SchemeII, values),
        std::invalid_argument);
}

TEST(PredictProduct, RoundingCertificateAcceptsAnInteriorResult)
{
    const double a[] = {0x1.0000000000001p0, 1.0};
    const double b[] = {0x1.ffffffffffffep-1, 1.0};
    double result = -123.0;
    ASSERT_TRUE(rgsafemath::portable::try_certified_dot(a, b, 2, result));
    EXPECT_EQ(result, 2.0);
}

TEST(PredictProduct, RoundingCertificateLeavesMidpointsToExactReconstruction)
{
    const double a[] = {0x1.0000000000001p0, 1.5};
    const double b[] = {0x1.0000000000001p0, 2.0};
    double result = -123.0;
    EXPECT_FALSE(rgsafemath::portable::try_certified_dot(a, b, 2, result));
    EXPECT_EQ(result, -123.0);
    for (auto mode: {gpr::linalg::ProductMode::SchemeI,
                     gpr::linalg::ProductMode::SchemeII})
        EXPECT_EQ(gpr::linalg::evaluateStoredProduct(a, b, 2, mode),
                  0x1.0000000000001p2);
}

TEST(PredictProduct, RoundingCertificateRejectsWideExponents)
{
    const double a[] = {0x1p1023, -0x1p1023, 0x1p-537, 0x1p-537};
    const double b[] = {0x1p1023, 0x1p1023, 0x1p-538, 0x1p-538};
    double result = -123.0;
    EXPECT_FALSE(rgsafemath::portable::try_certified_dot(a, b, 4, result));
    EXPECT_EQ(result, -123.0);
    for (auto mode: {gpr::linalg::ProductMode::SchemeI,
                     gpr::linalg::ProductMode::SchemeII})
        EXPECT_EQ(gpr::linalg::evaluateStoredProduct(a, b, 4, mode), 0x1p-1074);
}

namespace {

double nativeBinary64Dot(const double* left, const double* right, int length)
{
    double native = left[0] * right[0];
    for (int i = 1; i < length; ++i)
        native += left[i] * right[i];
    return native;
}

std::uint64_t doubleBits(double value)
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void expectBinary64Product(const char* label, const double* left,
                           const double* right, int length)
{
    const double got = gpr::linalg::evaluateStoredProduct(
        left, right, length, gpr::linalg::productMode());
    const double native = nativeBinary64Dot(left, right, length);
    std::cout << label << "=0x" << std::hex << doubleBits(got) << " native=0x"
              << doubleBits(native) << std::dec << std::endl;
    if (std::isnan(native)) {
        EXPECT_TRUE(std::isnan(got));
        return;
    }
    EXPECT_EQ(doubleBits(got), doubleBits(native));
}

}  // namespace

TEST(PredictProduct, DeviceModesKeepCancellationAndBinary64Exceptions)
{
    const double finite_left[] = {0x1p54, 1.0, -0x1p54};
    const double finite_right[] = {1.0, 1.0, 1.0};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    const double nan_left[] = {nan, 1.0};
    const double nan_right[] = {1.0, 1.0};
    const double inf_left[] = {infinity, 1.0};
    const double inf_right[] = {1.0, 1.0};
    const double overflow_left[] = {0x1p1023, 1.0};
    const double overflow_right[] = {0x1p1023, 1.0};
    const double zero_left[] = {-0.0};
    const double zero_right[] = {1.0};
    const char* modes[] = {"scheme1", "scheme2", "kernel_float"};
    std::cout << std::setprecision(17);
    for (const char* mode: modes) {
        if (std::strcmp(mode, "kernel_float") == 0 &&
            !gpr::linalg::kernelFloatProductAvailable()) {
            EXPECT_FALSE(gpr::linalg::selectPredictProduct(mode));
            std::cout << mode << "_finite=refused_no_device_library"
                      << std::endl;
            continue;
        }
        ASSERT_TRUE(gpr::linalg::selectPredictProduct(mode));
        const double finite = gpr::linalg::evaluateStoredProduct(
            finite_left, finite_right, 3, gpr::linalg::productMode());
        std::cout << mode << "_finite=" << finite << std::endl;
        EXPECT_EQ(finite, 1.0);
        char label[64];
        std::snprintf(label, sizeof label, "%s_nan", mode);
        expectBinary64Product(label, nan_left, nan_right, 2);
        std::snprintf(label, sizeof label, "%s_infinity", mode);
        expectBinary64Product(label, inf_left, inf_right, 2);
        std::snprintf(label, sizeof label, "%s_overflow", mode);
        expectBinary64Product(label, overflow_left, overflow_right, 2);
        std::snprintf(label, sizeof label, "%s_signed_zero", mode);
        expectBinary64Product(label, zero_left, zero_right, 1);
    }
    ASSERT_TRUE(gpr::linalg::selectPredictProduct(nullptr));
}

TEST(PredictProduct, SchemeIRawKeepsAWideExponentSpan)
{
    constexpr int length = 73;
    double left[length];
    double right[length];
    for (int i = 0; i < length; ++i) {
        left[i] = std::ldexp(1.0, -900 + 25 * i);
        right[i] = 1.0;
    }
    const double expected = 0x1.0000008000004p+900;
    const double raw = gpr::linalg::schemeIProductRaw(left, right, length);
    std::cout << "scheme_i_raw_wide=" << std::hexfloat << raw
              << std::defaultfloat << std::endl;
    EXPECT_EQ(raw, expected);
    ASSERT_TRUE(gpr::linalg::selectPredictProduct("scheme1"));
    const double shipped = gpr::linalg::evaluateStoredProduct(
        left, right, length, gpr::linalg::productMode());
    std::cout << "scheme1_wide=" << std::hexfloat << shipped
              << std::defaultfloat << std::endl;
    EXPECT_EQ(shipped, expected);
    ASSERT_TRUE(gpr::linalg::selectPredictProduct(nullptr));
}

TEST(PredictProduct, EmptyKernelFloatBatchIsZero)
{
    const gpr::linalg::StoredProduct empty{nullptr, nullptr, 0};
    double stored = 1.0;
    gpr::linalg::evaluateStoredProducts(
        &empty, 1, gpr::linalg::ProductMode::KernelFloat, &stored);
    EXPECT_EQ(stored, 0.0);
    gpr::linalg::PredictProduct product(gpr::linalg::ProductMode::KernelFloat);
    const std::vector<const gpr::linalg::PredictProduct*> batch{&product};
    std::vector<double> values{1.0};
    gpr::linalg::PredictProduct::evaluateTogether(batch, values);
    ASSERT_EQ(values.size(), 1u);
    EXPECT_EQ(values[0], 0.0);
    std::cout << "empty_kernel_float=" << stored << " together=" << values[0]
              << std::endl;
}

TEST(PredictProduct, CompleteColumnsKeepEveryBitAcrossWorkerCounts)
{
    using namespace gpr::linalg;
    constexpr int rows = 127;
    constexpr int cols = 83;
    std::vector<double> matrix(rows * cols), weights(rows, 1.0);
    std::vector<double> expected(cols), result(cols);
    for (int j = 0; j < cols; ++j) {
        auto* data = matrix.data() + rows * j;
        data[0] = 0x1p55;
        data[1] = std::ldexp(j - 41.0, -7);
        data[2] = -0x1p55;
        for (int i = 3; i < rows; ++i)
            data[i] = std::ldexp(i - j, -5 * (i % 17));
        ExactSum sum;
        for (int i = 0; i < rows; ++i)
            sum.addProduct(data[i], weights[i]);
        expected[j] = sum.value();
    }

    const int saved = configuredLinalgThreads();
    for (int team: {1, 2, 4, 8}) {
        if (team > 1 && !LocalExecutor::parallelAvailable()) break;
        configureLinalgThreads(team);
        for (auto mode: {ProductMode::Compensated, ProductMode::SchemeI,
                         ProductMode::SchemeII}) {
            std::fill(result.begin(), result.end(),
                      std::numeric_limits<double>::quiet_NaN());
            contractPredictionMatrix(matrix.data(), rows, cols, weights.data(),
                                     result.data(), mode);
            for (int j = 0; j < cols; ++j)
                EXPECT_EQ(std::bit_cast<std::uint64_t>(result[j]),
                          std::bit_cast<std::uint64_t>(expected[j]))
                    << "team " << team << " column " << j;
        }
    }
    configureLinalgThreads(saved);
}

TEST(PredictProduct, CompensatedProductKeepsCancelledResiduals)
{
    const auto dot = [](const double* left, const double* right, int length) {
        gpr::linalg::PredictProduct product(
            gpr::linalg::ProductMode::Compensated);
        gpr::linalg::ExactSum exact;
        __float128 wide = 0;
        for (int i = 0; i < length; ++i) {
            product.addProduct(left[i], right[i]);
            exact.addProduct(left[i], right[i]);
            wide += static_cast<__float128>(left[i]) *
                    static_cast<__float128>(right[i]);
        }
        const double got = product.value();
        const double scheme =
            gpr::linalg::schemeIIProductRaw(left, right, length);
        const double rounded = exact.value();
        const double stored = gpr::linalg::evaluateStoredProduct(
            left, right, length, gpr::linalg::ProductMode::Compensated);
        double kka = 0.0;
        gpr::linalg::contractPredictionMatrix(
            left, length, 1, right, &kka,
            gpr::linalg::ProductMode::Compensated);
        EXPECT_EQ(scheme, rounded);
        EXPECT_EQ(got, scheme);
        EXPECT_EQ(stored, scheme);
        EXPECT_EQ(kka, scheme);
        const double wide64 = static_cast<double>(wide);
        if (wide64 == scheme) EXPECT_EQ(got, wide64);
        return got;
    };

    const double fma_left[] = {0x1.0000000000001p0, -1.0};
    const double fma_right[] = {0x1.ffffffffffffep-1, 1.0};
    EXPECT_EQ(dot(fma_left, fma_right, 2), -0x1p-104);

    const double column_left[] = {0x1p54, 1.0, -0x1p54};
    const double column_right[] = {1.0, 1.0, 1.0};
    EXPECT_EQ(dot(column_left, column_right, 3), 1.0);

    const double dot53_left[] = {0x1p53, 1.0, -0x1p53};
    EXPECT_EQ(dot(dot53_left, column_right, 3), 1.0);

    const double low_left[] = {0x1p120, 0x1p-60, -0x1p120};
    EXPECT_EQ(dot(low_left, column_right, 3), 0x1p-60);

    const double window_left[] = {1.0,       -1.0,     0x1.0000000000001p-119,
                                  -0x1p-119, 0x1p-223, 0x1p-300};
    const double window_right[] = {1.0, 1.0, 0x1.ffffffffffffep-1,
                                   1.0, 1.0, 1.0};
    EXPECT_EQ(dot(window_left, window_right, 6), 0x1p-300);

    const double overflow_left[] = {0x1p1023, -0x1p1023, 0x1p-537, 0x1p-537};
    const double overflow_right[] = {0x1p1023, 0x1p1023, 0x1p-538, 0x1p-538};
    EXPECT_EQ(dot(overflow_left, overflow_right, 4), 0x1p-1074);
}
