// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * Integration test for OpenMP thread scaling with real atomistic data.
 *
 * Unlike unit tests (ParallelCorrectnessTest), this test uses actual CuH2
 * configurations and the full GP pipeline to verify that parallelization
 * produces correct results in realistic conditions.
 *
 * This is an INTEGRATION test - it exercises multiple components together
 * with real input data.
 */

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>

#include "../../../gpr/covariance_functions/SexpatCF.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../managers/io/FileManager.h"

#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace gpr {
namespace tests {

class ThreadScalingIntegrationTest : public ::testing::Test {
protected:
    gpr::Coord x1;
    gpr::Coord x2;
    gpr::AtomsConfiguration conf_info;
    gpr::io::FileManager io_manager;

    void SetUp() override
    {
        // Load real CuH2 data (same pattern as SexpatCFTest)
        x1.resize(2, 2 * 3);
        x2.resize(2, 2 * 3);
        conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
        conf_info.atoms_froz_active.type.resize(1, 26);
        conf_info.atoms_mov.type.resize(1, 2);
        conf_info.pairtype.resize(2, 2);

        // Sample positions from CuH2 system
        x1(0, 0) = 8.98237316483057e+000;
        x1(0, 1) = 9.93723083577204e+000;
        x1(0, 2) = 7.89441632385049e+000;
        x1(0, 3) = 7.65248322727496e+000;
        x1(0, 4) = 9.95590549457398e+000;
        x1(0, 5) = 7.87787958998366e+000;

        x1(1, 0) = 8.97856277303058e+000;
        x1(1, 1) = 9.93211628067229e+000;
        x1(1, 2) = 7.89882761414426e+000;
        x1(1, 3) = 7.64888749663556e+000;
        x1(1, 4) = 9.95517051512886e+000;
        x1(1, 5) = 7.87274215046670e+000;

        x2(0, 0) = 8.98237316483057e+000;
        x2(0, 1) = 9.93723083577204e+000;
        x2(0, 2) = 7.89441632385049e+000;
        x2(0, 3) = 7.65248322727496e+000;
        x2(0, 4) = 9.95590549457398e+000;
        x2(0, 5) = 7.87787958998366e+000;

        x2(1, 0) = 8.97856277303058e+000;
        x2(1, 1) = 9.93211628067229e+000;
        x2(1, 2) = 7.89882761414426e+000;
        x2(1, 3) = 7.64888749663556e+000;
        x2(1, 4) = 9.95517051512886e+000;
        x2(1, 5) = 7.87274215046670e+000;

        io_manager.readFromPlainFile(
            "tests/reference/gpr/covariance_functions/ConfigurationFrozen.dat",
            conf_info.atoms_froz_active.positions);

        conf_info.atoms_mov.type.setConstant(0);
        conf_info.atoms_froz_active.type.setConstant(1);

        conf_info.pairtype(0, 0) = 0;
        conf_info.pairtype(0, 1) = 1;
        conf_info.pairtype(1, 0) = 1;
        conf_info.pairtype(1, 1) = EMPTY;

        conf_info.n_pt = 2;
    }

    void setThreads(int n)
    {
#ifdef USE_OPENMP
        omp_set_num_threads(n);
#else
        (void)n;
#endif
    }
};

TEST_F(ThreadScalingIntegrationTest, SexpatCFGradientDeterministicWithCuH2)
{
    // Test that SexpatCF gradient computation produces identical results
    // across thread counts using real CuH2 configuration data

    gpr::SexpatCF sexpat;
    gpr::PriorBase parameters;

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);
    sexpat.setMagnSigma2(6.93874748072254e-009);
    sexpat.setConfInfo(conf_info);

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);

    sexpat.setPriorParametersGaussian(parameters);
    sexpat.setPriorParametersSqrtt(parameters);

    // Compute with 1 thread
    setThreads(1);
    std::vector<gpr::FieldMatrixd> DKff_1t;
    sexpat.calculateGradOfCovMatrix(x1, x2, DKff_1t);

    // Compute with 4 threads
    setThreads(4);
    std::vector<gpr::FieldMatrixd> DKff_4t;
    sexpat.calculateGradOfCovMatrix(x1, x2, DKff_4t);

    // Compute with 8 threads
    setThreads(8);
    std::vector<gpr::FieldMatrixd> DKff_8t;
    sexpat.calculateGradOfCovMatrix(x1, x2, DKff_8t);

    // Results must be identical
    ASSERT_EQ(DKff_1t.size(), DKff_4t.size());
    ASSERT_EQ(DKff_1t.size(), DKff_8t.size());

    const double tol = 1e-14;
    for (size_t i = 0; i < DKff_1t.size(); ++i) {
        EXPECT_EQ(DKff_1t[i].rows(), DKff_4t[i].rows());
        EXPECT_EQ(DKff_1t[i].cols(), DKff_4t[i].cols());
        EXPECT_EQ(DKff_1t[i].rows(), DKff_8t[i].rows());
        EXPECT_EQ(DKff_1t[i].cols(), DKff_8t[i].cols());

        for (gpr::Index_t r = 0; r < DKff_1t[i].rows(); ++r) {
            for (gpr::Index_t c = 0; c < DKff_1t[i].cols(); ++c) {
                EXPECT_NEAR(DKff_1t[i](r, c), DKff_4t[i](r, c), tol)
                    << "DKff[" << i << "](" << r << "," << c
                    << ") differs (1t vs 4t)";
                EXPECT_NEAR(DKff_1t[i](r, c), DKff_8t[i](r, c), tol)
                    << "DKff[" << i << "](" << r << "," << c
                    << ") differs (1t vs 8t)";
            }
        }
    }
}

TEST_F(ThreadScalingIntegrationTest, SexpatCFGradientRepeatedRunsConsistent)
{
    // Stress test: run 5 times with high thread count
    gpr::SexpatCF sexpat;
    gpr::PriorBase parameters;

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);
    sexpat.setMagnSigma2(6.93874748072254e-009);
    sexpat.setConfInfo(conf_info);

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);

    sexpat.setPriorParametersGaussian(parameters);
    sexpat.setPriorParametersSqrtt(parameters);

    setThreads(8);

    std::vector<gpr::FieldMatrixd> baseline;
    sexpat.calculateGradOfCovMatrix(x1, x2, baseline);

    for (int run = 0; run < 5; ++run) {
        std::vector<gpr::FieldMatrixd> result;
        sexpat.calculateGradOfCovMatrix(x1, x2, result);

        ASSERT_EQ(baseline.size(), result.size())
            << "Run " << run << ": size mismatch";

        const double tol = 1e-14;
        for (size_t i = 0; i < baseline.size(); ++i) {
            for (gpr::Index_t r = 0; r < baseline[i].rows(); ++r) {
                for (gpr::Index_t c = 0; c < baseline[i].cols(); ++c) {
                    EXPECT_NEAR(baseline[i](r, c), result[i](r, c), tol)
                        << "Run " << run << ": DKff[" << i << "](" << r << ","
                        << c << ") differs";
                }
            }
        }
    }
}

TEST_F(ThreadScalingIntegrationTest, CovarianceMatrixDeterministicAcrossThreads)
{
    // Test that full covariance matrix computation is deterministic
    gpr::SexpatCF sexpat;
    gpr::PriorBase parameters;

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);
    sexpat.setMagnSigma2(6.93874748072254e-009);
    sexpat.setConfInfo(conf_info);

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);

    sexpat.setPriorParametersGaussian(parameters);
    sexpat.setPriorParametersSqrtt(parameters);

    // Compute covariance with 1 thread
    setThreads(1);
    gpr::FieldMatrixd K_1t;
    sexpat.calculateCovarianceMatrix(x1, x2, K_1t);

    // Compute covariance with 4 threads
    setThreads(4);
    gpr::FieldMatrixd K_4t;
    sexpat.calculateCovarianceMatrix(x1, x2, K_4t);

    // Compute covariance with 8 threads
    setThreads(8);
    gpr::FieldMatrixd K_8t;
    sexpat.calculateCovarianceMatrix(x1, x2, K_8t);

    EXPECT_EQ(K_1t.rows(), K_4t.rows());
    EXPECT_EQ(K_1t.cols(), K_4t.cols());
    EXPECT_EQ(K_1t.rows(), K_8t.rows());
    EXPECT_EQ(K_1t.cols(), K_8t.cols());

    const double tol = 1e-14;
    for (gpr::Index_t r = 0; r < K_1t.rows(); ++r) {
        for (gpr::Index_t c = 0; c < K_1t.cols(); ++c) {
            EXPECT_NEAR(K_1t(r, c), K_4t(r, c), tol)
                << "K(" << r << "," << c << ") differs (1t vs 4t)";
            EXPECT_NEAR(K_1t(r, c), K_8t(r, c), tol)
                << "K(" << r << "," << c << ") differs (1t vs 8t)";
        }
    }
}

}  // namespace tests
}  // namespace gpr
