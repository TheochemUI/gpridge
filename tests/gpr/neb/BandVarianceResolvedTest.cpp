// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/// Does "the band is resolved" mean the same thing at any band length?
///
/// The absolute test compares the worst image's posterior variance
/// against unc_convergence * magnSigma2. That ratio is scale-free, but
/// the bar is fixed while design density is not: the initial design puts
/// a point at every image, so a longer band starts denser, its variance
/// is smaller everywhere, and it clears the same bar without having
/// learned more. Measured on baker_14_vinyl_alcohol at nimages 18 that
/// stalls acquisition after about five points and reports a barrier of
/// 3.9125 against a classical 2.96286.
///
/// The companion test asks whether the worst image is much worse than
/// the typical one, which is a question whose answer does not depend on
/// how many images there are.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <limits>
#include <vector>

namespace gpr::neb::detail {
bool posteriorVarianceConverged(double max_variance, double threshold);
bool posteriorVarianceResolvedAcrossBand(double max_variance,
                                         double median_variance,
                                         double threshold,
                                         double spread_factor);
double medianPositive(std::vector<double> values);
double measuredVarianceCalibration(double force_error,
                                   double reported_force_variance,
                                   Eigen::Index dof, double noise_variance);
double posteriorSquaredErrorBound(Eigen::Index dof);
bool driftAdvanceOutsidePosterior(double force_error,
                                  double reported_force_variance,
                                  Eigen::Index dof, double noise_variance);
bool keptDriftOutsidePosterior(bool kept_advance, bool measured_on_band,
                               double force_error,
                               double reported_force_variance, Eigen::Index dof,
                               double noise_variance);
}  // namespace gpr::neb::detail

namespace {

using gpr::neb::detail::medianPositive;
using gpr::neb::detail::posteriorVarianceResolvedAcrossBand;

constexpr double kBar = 0.05;    // absolute ceiling
constexpr double kSpread = 4.0;  // worst may be 4x the typical

// The case that stalls acquisition: every image well under the absolute
// bar, but one image far worse than its neighbours. A dense design makes
// the absolute numbers small; it does not make the band understood.
TEST(BandVarianceResolved, OneBadImageIsNotAResolvedBand)
{
    std::vector<double> v(18, 0.001);
    v[7] = 0.030;  // 30x the typical image, still under the 0.05 bar
    const double med = medianPositive(v);
    ASSERT_GT(med, 0.0);

    EXPECT_TRUE(gpr::neb::detail::posteriorVarianceConverged(0.030, kBar))
        << "the absolute bar alone calls this resolved, which is the defect";
    EXPECT_FALSE(posteriorVarianceResolvedAcrossBand(0.030, med, kBar, kSpread))
        << "one image 30x the typical is not a resolved band";
}

// A genuinely resolved band is uniformly resolved, so it passes both.
TEST(BandVarianceResolved, UniformlySmallVarianceIsResolved)
{
    std::vector<double> v(18, 0.002);
    v[3] = 0.0035;  // ordinary variation
    EXPECT_TRUE(posteriorVarianceResolvedAcrossBand(0.0035, medianPositive(v),
                                                    kBar, kSpread));
}

// The point of the change: the verdict must not depend on band length.
// The same physical situation -- one image an order worse than typical --
// is sampled at three densities. The absolute bar flips as density rises;
// the companion test does not.
TEST(BandVarianceResolved, VerdictDoesNotDependOnBandLength)
{
    for (int n: {8, 18, 36}) {
        // Denser bands start with smaller variance everywhere.
        const double typical = 0.02 * (8.0 / n);
        const double worst = 10.0 * typical;
        std::vector<double> v(static_cast<std::size_t>(n), typical);
        v[static_cast<std::size_t>(n / 2)] = worst;

        EXPECT_FALSE(posteriorVarianceResolvedAcrossBand(
            worst, medianPositive(v), kBar, kSpread))
            << "n=" << n << ": one image 10x the typical was called resolved";
    }

    // And the absolute bar alone is what changes its mind with density,
    // which is the defect stated as a test rather than as prose.
    EXPECT_FALSE(gpr::neb::detail::posteriorVarianceConverged(0.200, kBar))
        << "n=8 case should exceed the bar";
    EXPECT_TRUE(gpr::neb::detail::posteriorVarianceConverged(0.044, kBar))
        << "n=36 case clears the same bar without being better understood";
}

// A non-positive factor must restore the previous behaviour exactly, so
// enabling the test is opt-in and cannot change a working configuration.
TEST(BandVarianceResolved, DisabledFactorRestoresTheAbsoluteBar)
{
    std::vector<double> v(18, 0.001);
    v[7] = 0.030;
    EXPECT_TRUE(posteriorVarianceResolvedAcrossBand(0.030, medianPositive(v),
                                                    kBar, 0.0));
}

// One bad image must not drag the reference it is compared against,
// which is why the typical value is a median rather than a mean.
TEST(BandVarianceResolved, MedianIgnoresTheOutlierAndBadEntries)
{
    std::vector<double> v{0.001, 0.001,
                          0.001, 5.0,
                          -1.0,  std::numeric_limits<double>::quiet_NaN()};
    EXPECT_NEAR(medianPositive(v), 0.001, 1e-12);
    EXPECT_LT(medianPositive({}), 0.0) << "no usable value must be signalled";
}

}  // namespace

// The surrogate reported a force spread; the oracle's answer decides how
// far to believe it. Inside the spread the factor is one; outside it is
// the squared standardized residual, so the scaled variance reproduces
// the measured error; the likelihood noise counts once per coordinate.
TEST(BandVarianceResolved, MeasuredCalibrationIsTheSquaredStandardizedResidual)
{
    using gpr::neb::detail::measuredVarianceCalibration;
    EXPECT_DOUBLE_EQ(measuredVarianceCalibration(0.1, 0.04, 6, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(measuredVarianceCalibration(0.2, 0.04, 6, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(measuredVarianceCalibration(2.0, 0.04, 6, 0.0), 100.0);
    // Six coordinates of noise 0.01 add 0.06 to the reported variance.
    EXPECT_DOUBLE_EQ(measuredVarianceCalibration(1.0, 0.04, 6, 0.01),
                     1.0 / 0.10);
    // Without a finite error or spread the surrogate's variance stands.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_DOUBLE_EQ(measuredVarianceCalibration(nan, 0.04, 6, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(measuredVarianceCalibration(1.0, nan, 6, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(measuredVarianceCalibration(1.0, 0.0, 6, 0.0), 1.0);
}

// Baker ethane on the Eigen backend, outer 4: the climbing image drifted
// on a GP force of 0.896777 while the true max-atom force was 3.87794.
// The oracle gradient at that step was 6.49795 away from the prediction
// and the posterior's gradient-variance trace was 25.7976. The squared
// error exceeds the trace, so the drift is outside the model that
// proposed it and is not kept. An error inside the reported second
// moment may stand, as may a non-finite residual. A positive residual
// against a posterior that reported no force spread is also outside.
TEST(BandVarianceResolved, DriftOutsideThePosteriorIsNotKept)
{
    using gpr::neb::detail::driftAdvanceOutsidePosterior;
    EXPECT_TRUE(driftAdvanceOutsidePosterior(6.49795, 25.7976, 24, 0.0));
    EXPECT_FALSE(driftAdvanceOutsidePosterior(0.1, 0.04, 6, 0.0));
    EXPECT_TRUE(driftAdvanceOutsidePosterior(1.0, 0.0, 6, 0.0));
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(driftAdvanceOutsidePosterior(nan, 25.7981, 24, 0.0));
    EXPECT_FALSE(driftAdvanceOutsidePosterior(0.0, 25.7981, 24, 0.0));
}

// A calibrated posterior has a squared error over its variance trace of
// mean one, so half of its steps sit above one. On a 78-atom band (234
// components) an error of 4.87092 against a trace of 23.5725 is a ratio
// of 1.0065 and stays; 19.097 against 50.4602 is 7.2 and does not. The
// bound narrows with the number of components.
TEST(BandVarianceResolved, TheCutIsAQuantileOfACalibratedPosterior)
{
    using gpr::neb::detail::driftAdvanceOutsidePosterior;
    using gpr::neb::detail::posteriorSquaredErrorBound;
    EXPECT_NEAR(posteriorSquaredErrorBound(6), 2.0948, 1e-3);
    EXPECT_NEAR(posteriorSquaredErrorBound(24), 1.5170, 1e-3);
    EXPECT_NEAR(posteriorSquaredErrorBound(234), 1.1568, 1e-3);
    EXPECT_GT(posteriorSquaredErrorBound(6), posteriorSquaredErrorBound(234));
    EXPECT_FALSE(driftAdvanceOutsidePosterior(4.87092, 23.5725, 234, 0.0));
    EXPECT_TRUE(driftAdvanceOutsidePosterior(19.097, 50.4602, 234, 0.0));
    EXPECT_FALSE(driftAdvanceOutsidePosterior(0.21, 0.04, 6, 0.0));
}

// Restoration requires a certified drift measured on that band whose
// squared force error exceeds the posterior trace. A refused drift or
// an off-band observation leaves the accepted band intact.
TEST(BandVarianceResolved, RefusedOrOffBandDriftIsNotRewound)
{
    using gpr::neb::detail::keptDriftOutsidePosterior;
    EXPECT_TRUE(
        keptDriftOutsidePosterior(true, true, 6.49795, 25.7976, 24, 0.0));
    EXPECT_FALSE(
        keptDriftOutsidePosterior(false, true, 6.49795, 25.7976, 24, 0.0));
    EXPECT_FALSE(
        keptDriftOutsidePosterior(true, false, 6.49795, 25.7976, 24, 0.0));
    EXPECT_FALSE(keptDriftOutsidePosterior(true, true, 0.1, 0.04, 6, 0.0));
}
