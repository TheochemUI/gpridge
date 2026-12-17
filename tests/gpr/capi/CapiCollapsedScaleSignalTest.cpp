// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Two energies that differ by 1e-12 collapse the output scale. A force of
// 1e4 then leaves the unit signal variance where the MAP gradient sits just
// above the solver tolerance, and a fit that returns success predicts about
// 1e-19 of the force. The retry raises that scale with the gradient-implied
// floor. Fits the baseline already predicts stay bit-identical.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/capi/gpridge_c.h"
#include "gpr/capi/gpridge_testing.h"
#include "gpr/linalg/CompensatedSum.h"
#include "gpr/ml/GaussianProcessRegression.h"

namespace {

constexpr int kAtoms = 2;
constexpr int kCoords = 6;
constexpr int kObs = 2;
constexpr double kJitter = 1e-4;

struct Fit {
    gpr_atoms_t atoms = nullptr;
    gpr_model_t model = nullptr;

    explicit Fit(int max_iter = 0)
    {
        atoms = gpr_atoms_create_simple(kAtoms);
        model = gpr_model_create(GPR_MODEL_GP);
        gpr_model_config_t cfg = gpr_model_config_defaults();
        if (max_iter > 0) cfg.max_iter = max_iter;
        const int init = gpr_model_init(model, &cfg, atoms);
        if (atoms == nullptr || model == nullptr || init != GPR_SUCCESS)
            throw std::runtime_error("model setup failed");
    }
    ~Fit()
    {
        gpr_model_destroy(model);
        gpr_atoms_destroy(atoms);
    }
    Fit(const Fit&) = delete;
    Fit& operator=(const Fit&) = delete;
};

struct Outcome {
    int train = -1;
    int predict = -1;
    int factors = -1;
    int iterations = -1;
    int restarts = -1;
    std::string stop;
    double magn = std::numeric_limits<double>::quiet_NaN();
    double scale = std::numeric_limits<double>::quiet_NaN();
    double energy = std::numeric_limits<double>::quiet_NaN();
    double gradient[kCoords] = {};
};

void bond(double energy_gap, double force, std::vector<double>& R,
          std::vector<double>& G, std::vector<double>& E)
{
    R.assign(kObs * kCoords, 0.0);
    G.assign(kObs * kCoords, 0.0);
    E = {0.0, energy_gap};
    R[3] = 0.8;
    R[kCoords + 3] = 1.6;
    for (int row = 0; row < kObs; ++row) {
        G[row * kCoords + 0] = force;
        G[row * kCoords + 3] = -force;
    }
}

Outcome train_bond(double energy_gap, double force)
{
    std::vector<double> R, G, E;
    bond(energy_gap, force, R, G, E);
    Fit fit;
    Outcome out;
    out.train =
        gpr_model_train(fit.model, R.data(), E.data(), G.data(), kObs, kCoords);
    const char* reason = gpr_model_fit_stop_reason(fit.model);
    out.stop = reason != nullptr ? reason : "";
    out.iterations = gpr_model_fit_iterations(fit.model);
    if (gpr_model_fit_restarts(fit.model, &out.restarts) != GPR_SUCCESS)
        out.restarts = -1;
    if (gpr_model_get_magn_sigma2(fit.model, &out.magn) != GPR_SUCCESS)
        out.magn = std::numeric_limits<double>::quiet_NaN();
    if (out.train != GPR_SUCCESS) return out;
    out.predict = gpr_model_predict(fit.model, R.data(), &out.energy,
                                    out.gradient, kCoords);
    double predicted = 0.0;
    double mean = 0.0;
    double kstar[64] = {};
    double weights[64] = {};
    int order = 0;
    out.factors = gpr_model_prediction_factors(fit.model, R.data(), kCoords,
                                               &predicted, &out.scale, &mean,
                                               kstar, weights, 64, &order);
    if (out.factors != GPR_SUCCESS)
        out.scale = std::numeric_limits<double>::quiet_NaN();
    return out;
}

std::uint64_t bits_of(double value)
{
    std::uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void expect_bits(const char* name, double value, std::uint64_t bits)
{
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_HAS_RGSAFEMATH)
    double expected = 0.0;
    std::memcpy(&expected, &bits, sizeof(expected));
    const double tol = 1e-6 * std::max(1.0, std::abs(expected));
    EXPECT_NEAR(value, expected, tol) << name;
#else
    const std::uint64_t got = bits_of(value);
    EXPECT_EQ(got, bits) << name << " " << std::setprecision(17) << value
                         << " bits 0x" << std::hex << got;
#endif
}

double gradient_implied_floor(double force)
{
    const double gradient_sumsq = 4.0 * force * force;
    const double spread_sumsq = 0.32;
    return std::sqrt(kJitter) * std::sqrt(gradient_sumsq / 2.0) *
           std::sqrt(spread_sumsq / 2.0);
}

void expect_force(const Outcome& out, double force)
{
    ASSERT_EQ(out.train, GPR_SUCCESS);
    ASSERT_EQ(out.predict, GPR_SUCCESS);
    EXPECT_EQ(out.stop, "library");
    const double tol = 1e-6 * std::abs(force);
    EXPECT_NEAR(out.gradient[0], force, tol);
    EXPECT_NEAR(out.gradient[3], -force, tol);
    for (int c = 0; c < kCoords; ++c) {
        if (c == 0 || c == 3) continue;
        EXPECT_NEAR(out.gradient[c], 0.0, tol);
    }
    EXPECT_TRUE(std::isfinite(out.energy));
    ASSERT_EQ(out.factors, GPR_SUCCESS);
    expect_bits("scale", out.scale, bits_of(gradient_implied_floor(force)));
}

void expect_identity(double energy_gap, double force, int iterations,
                     std::uint64_t g0, std::uint64_t magn, std::uint64_t scale)
{
    const Outcome out = train_bond(energy_gap, force);
    ASSERT_EQ(out.train, GPR_SUCCESS);
    ASSERT_EQ(out.predict, GPR_SUCCESS);
    ASSERT_EQ(out.factors, GPR_SUCCESS);
    EXPECT_EQ(out.stop, "library");
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_HAS_RGSAFEMATH)
    EXPECT_NEAR(out.iterations, iterations, 3);
    EXPECT_EQ(out.restarts, 0);
    expect_bits("G0", out.gradient[0], g0);
    double expected_magn = 0.0;
    std::memcpy(&expected_magn, &magn, sizeof(expected_magn));
    EXPECT_TRUE(std::isfinite(out.magn));
    EXPECT_GT(out.magn, 0.0);
    EXPECT_LT(std::abs(std::log(out.magn / expected_magn)), 1.5)
        << "magn got=" << out.magn << " expected=" << expected_magn;
    expect_bits("scale", out.scale, scale);
#else
    EXPECT_EQ(out.iterations, iterations);
    EXPECT_EQ(out.restarts, 0);
    expect_bits("G0", out.gradient[0], g0);
    expect_bits("magn", out.magn, magn);
    expect_bits("scale", out.scale, scale);
#endif
}

void expect_recovered(double energy_gap, double force, std::uint64_t g0,
                      std::uint64_t magn)
{
    const Outcome out = train_bond(energy_gap, force);
    expect_force(out, force);
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_HAS_RGSAFEMATH)
    EXPECT_NEAR(out.iterations, 28, 3);
#else
    EXPECT_EQ(out.iterations, 28);
#endif
    EXPECT_EQ(out.restarts, 0);
    expect_bits("G0", out.gradient[0], g0);
    expect_bits("magn", out.magn, magn);
}

class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name)
    {
        if (const char* old = std::getenv(name)) {
            had_ = true;
            old_ = old;
        }
        setenv(name, value, 1);
    }
    ~ScopedEnv()
    {
        if (had_)
            setenv(name_, old_.c_str(), 1);
        else
            unsetenv(name_);
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    const char* name_;
    bool had_ = false;
    std::string old_;
};

}  // namespace

TEST(CapiCollapsedScaleSignal, LargeForceOnTinyEnergyGap)
{
    expect_recovered(1e-12, 1e4, 0x40c387ffffe0844eull, 0x3f95d5986c4a4d29ull);
    expect_recovered(1e-12, 3e3, 0x40a76fffffda19e6ull, 0x3f95d5a5315361a0ull);
}

TEST(CapiCollapsedScaleSignal, PredictedFitsStayBitIdentical)
{
    expect_identity(1e-12, 1.0, 13, 0x3feffff3a18158e6ull,
                    0x43c3cf56f772a66dull, 0x3d68e10d3a69204bull);
    expect_identity(1e-12, 100.0, 8, 0x4058ffffff82b6e1ull,
                    0x44873ae974581533ull, 0x3d68e10d3a69204bull);
    expect_identity(1.0, 1.0, 11, 0x3fefffef7c992c33ull, 0x3fd960d0b86820a4ull,
                    0x3fe6a09e667f3bcdull);
    expect_identity(0.0, 1e8, 41, 0x4197d783ffffffe9ull, 0x4116680fdc57bbf0ull,
                    0x3ff0000000000000ull);
}

TEST(CapiCollapsedScaleSignal, DiscardedRetryRestoresTheVirtualPin)
{
    // Five iterations stop the floored retry before it converges, so the
    // collapsed fit is restored. A derivative pin on a training row must
    // come back in that fit's output units, or the restored posterior is
    // conditioned on a pin (scale / floor)^2 too tight.
    std::vector<double> R, G, E;
    bond(1e-12, 1e4, R, G, E);
    Fit fit(5);
    gpr::GaussianProcessRegression* gp =
        gpr::capi::testing::nativeModel(fit.model);
    ASSERT_NE(gp, nullptr);
    gpr::Coord pinned(1, kCoords);
    for (int c = 0; c < kCoords; ++c)
        pinned(0, c) = R[c];
    constexpr double kPin = 0.25;
    gp->getLikGaussian().setVirtualGeometryNoise(pinned, kPin);
    ASSERT_EQ(
        gpr_model_train(fit.model, R.data(), E.data(), G.data(), kObs, kCoords),
        GPR_SUCCESS);
    EXPECT_TRUE(gp->failedOptim());
    EXPECT_STREQ(gpr_model_fit_stop_reason(fit.model), "library");
    EXPECT_EQ(gpr_model_fit_iterations(fit.model), 2);
    const double scale = gp->outputScale();
    expect_bits("scale", scale, 0x3d68e10d3a69204bull);

    gpr::Coord derivative_row(1, kCoords + 1);
    derivative_row.leftCols(kCoords) = pinned;
    derivative_row(0, kCoords) = 1.0;
    const Eigen::VectorXd variance =
        gp->getLikGaussian().evaluateTrainingVariance(derivative_row);
    ASSERT_EQ(variance.size(), 1);
    EXPECT_DOUBLE_EQ(variance(0) - gp->getLikGaussian().getSigma2(),
                     kPin / (scale * scale));

    double energy = 0.0;
    double gradient[kCoords] = {};
    ASSERT_EQ(
        gpr_model_predict(fit.model, R.data(), &energy, gradient, kCoords),
        GPR_SUCCESS);
    expect_bits("G0", gradient[0], 0x3c42707a7150b22full);
}

TEST(CapiCollapsedScaleSignal, ThrowingForceCheckKeepsTheBaseFit)
{
    // kernel_float with no loadable device library throws from every
    // prediction contraction, MAP included. Training does not contract
    // predictions, so the first throw comes from the force check that runs
    // after the base fit and before the retry. An OpenMP build terminates
    // on that throw inside the contraction's parallel region, and the
    // ScaLAPACK predict does not use the contraction.
#if defined(USE_OPENMP) || defined(GPR_LINALG_SCALAPACK)
    GTEST_SKIP() << "the force check does not throw a catchable error here";
#endif
    const ScopedEnv library("GPR_KERNEL_FLOAT_LIB",
                            "/nonexistent/libscheme_ii_product.so");
    if (gpr::linalg::kernelFloatProductAvailable())
        GTEST_SKIP() << "a kernel_float device library is already loaded";
    const ScopedEnv mode("GPR_PREDICT_SUM", "kernel_float");

    std::vector<double> R, G, E;
    bond(1e-12, 1e4, R, G, E);
    Fit fit;
    gpr::GaussianProcessRegression* gp =
        gpr::capi::testing::nativeModel(fit.model);
    ASSERT_NE(gp, nullptr);
    ASSERT_EQ(
        gpr_model_train(fit.model, R.data(), E.data(), G.data(), kObs, kCoords),
        GPR_SUCCESS);
    EXPECT_TRUE(gp->failedOptim());
    EXPECT_STREQ(gpr_model_fit_stop_reason(fit.model), "library");
    EXPECT_EQ(gpr_model_fit_iterations(fit.model), 2);
    expect_bits("scale", gp->outputScale(), 0x3d68e10d3a69204bull);

    double energy = 0.0;
    double gradient[kCoords] = {};
    EXPECT_NE(
        gpr_model_predict(fit.model, R.data(), &energy, gradient, kCoords),
        GPR_SUCCESS);
}

TEST(CapiCollapsedScaleSignal, UnrepresentableForceKeepsItsStop)
{
    const Outcome out = train_bond(1e-12, 1e200);
    EXPECT_EQ(out.train, GPR_SUCCESS);
    ASSERT_EQ(out.predict, GPR_SUCCESS);
    EXPECT_EQ(out.stop, "non-finite marginal likelihood");
    EXPECT_EQ(out.iterations, 0);
    EXPECT_EQ(out.restarts, 0);
    expect_bits("magn", out.magn, 0x3ff0000000000000ull);
    expect_bits("G0", out.gradient[0], 0x65a753a6b11e28ecull);
}
