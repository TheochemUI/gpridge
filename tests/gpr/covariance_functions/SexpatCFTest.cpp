/*
 * SexpAtTest.cpp
 *
 *  Created on: 14 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "SexpatCFTest.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "../../../gpr/prior/PriorGaussian.h"

namespace gpr {
namespace tests {

namespace {

Eigen::VectorXd logTheta(double sigma2, std::initializer_list<double> lengths,
                         double noise = 0.0)
{
    const Eigen::Index theta_size =
        1 + static_cast<Eigen::Index>(lengths.size()) + (noise > 0.0 ? 1 : 0);
    Eigen::VectorXd theta(theta_size);
    theta(0) = std::log(sigma2);
    Eigen::Index idx = 1;
    for (double length: lengths)
        theta(idx++) = std::log(length);
    if (noise > 0.0) theta(idx) = std::log(noise);
    return theta;
}

void expectMatrixNear(const gpr::FieldMatrixd& actual,
                      const gpr::FieldMatrixd& expected, const double rel_tol,
                      const char* label)
{
    ASSERT_EQ(actual.rows(), expected.rows()) << label;
    ASSERT_EQ(actual.cols(), expected.cols()) << label;
    const double denom = std::max(1.0, expected.norm());
    EXPECT_LE((actual - expected).norm() / denom, rel_tol) << label;
}

struct KernelSnapshot {
    gpr::GPModelProfile profile = gpr::GPModelProfile::EXTENDED;
    double magnitude = 0.0;
    gpr::FieldMatrixd lengths;
    gpr::SexpatCF::PriorState prior;
};

KernelSnapshot snapshotKernel(const gpr::SexpatCF& cov)
{
    return {cov.getModelProfile(), cov.getMagnSigma2(), cov.getLengthScaleRef(),
            cov.priorState()};
}

void expectVectorXd(const Eigen::VectorXd& actual,
                    const Eigen::VectorXd& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (Eigen::Index i = 0; i < actual.size(); ++i)
        EXPECT_EQ(actual(i), expected(i));
}

void expectPriorBase(const gpr::PriorBase& actual,
                     const gpr::PriorBase& expected)
{
    EXPECT_EQ(actual.getMu(), expected.getMu());
    EXPECT_EQ(actual.getS2(), expected.getS2());
    EXPECT_EQ(actual.getNu(), expected.getNu());
}

void expectKernelUnchanged(const gpr::SexpatCF& cov,
                           const KernelSnapshot& before)
{
    EXPECT_EQ(cov.getModelProfile(), before.profile);
    EXPECT_EQ(cov.getMagnSigma2(), before.magnitude);
    const auto& lengths = cov.getLengthScaleRef();
    ASSERT_EQ(lengths.rows(), before.lengths.rows());
    ASSERT_EQ(lengths.cols(), before.lengths.cols());
    for (Eigen::Index i = 0; i < lengths.size(); ++i)
        EXPECT_EQ(*(lengths.data() + i), *(before.lengths.data() + i));
    const auto after = cov.priorState();
    expectPriorBase(after.gaussian, before.prior.gaussian);
    expectPriorBase(after.sqrtt, before.prior.sqrtt);
    expectPriorBase(after.lognormal, before.prior.lognormal);
    EXPECT_EQ(after.use_lognormal_magn, before.prior.use_lognormal_magn);
    EXPECT_EQ(after.use_hierarchical, before.prior.use_hierarchical);
    expectVectorXd(after.length_prior_weight, before.prior.length_prior_weight);
    expectVectorXd(after.hierarchical_mu_log, before.prior.hierarchical_mu_log);
    EXPECT_EQ(after.hierarchical_s2_log, before.prior.hierarchical_s2_log);
    expectVectorXd(after.hierarchical_s2_log_per,
                   before.prior.hierarchical_s2_log_per);
    ASSERT_EQ(after.hierarchical_anchor.size(),
              before.prior.hierarchical_anchor.size());
    for (std::size_t i = 0; i < after.hierarchical_anchor.size(); ++i)
        EXPECT_EQ(after.hierarchical_anchor[i],
                  before.prior.hierarchical_anchor[i]);
    EXPECT_EQ(after.use_pc_lengthscale, before.prior.use_pc_lengthscale);
    expectVectorXd(after.pc_lambda, before.prior.pc_lambda);
}

void expectPriorOraclesFinite(gpr::SexpatCF& cov,
                              const Eigen::VectorXd& direction)
{
    EXPECT_TRUE(std::isfinite(cov.calculateLogPrior()));
    EXPECT_TRUE(cov.calculateLogPriorGradient().allFinite());
    EXPECT_TRUE(
        std::isfinite(cov.calculateDirectionalLogPriorCurvature(direction)));
    EXPECT_TRUE(std::isfinite(
        cov.calculateDirectionalLogPriorCurvature(Eigen::VectorXd())));
}

void expectPriorOraclesThrowDomain(gpr::SexpatCF& cov,
                                   const Eigen::VectorXd& direction)
{
    EXPECT_THROW(cov.calculateLogPrior(), std::domain_error);
    EXPECT_THROW(cov.calculateLogPriorGradient(), std::domain_error);
    EXPECT_THROW(cov.calculateDirectionalLogPriorCurvature(direction),
                 std::domain_error);
    EXPECT_THROW(cov.calculateDirectionalLogPriorCurvature(Eigen::VectorXd()),
                 std::domain_error);
}

}  // namespace

SexpAtTest::SexpAtTest()
{
    threshold = 1e3 * DBL_EPSILON;  // The reference values in F_rot_ref
                                    // are taken from the Matlab code.
                                    // Due to difference in the precision
                                    // between C++ and Matlab, we are
                                    // scaling the threshold by 1e3.

    x1.resize(2, 2 * 3);
    x2.resize(2, 2 * 3);
    conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
    conf_info.atoms_froz_active.type.resize(1, 26);
    conf_info.atoms_mov.type.resize(1, 2);
    conf_info.pairtype.resize(2, 2);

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

SexpAtTest::~SexpAtTest() { }

TEST_F(SexpAtTest, sexpat_lp)
{
    gpr::PriorBase parameters;
    double lp;
    double lp_ref = 0.0;

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);
    sexpat.setMagnSigma2(6.93874748072254e-009);

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);

    sexpat.setPriorParametersGaussian(parameters);
    sexpat.setPriorParametersSqrtt(parameters);

    lp = sexpat.calculateLogPrior();

    EXPECT_LE(fabs(lp - lp_ref), threshold)
        << "Value of `lp` is not equal to the expected one.";
}

TEST_F(SexpAtTest, pcLengthScalePriorMatchesLogCoordinateReference)
{
    // PC priors are a global-GP (`EXTENDED`) feature. CHEMGP uses the
    // classic joint energy/force prior and intentionally takes a different
    // branch in calculateLogPrior.
    ASSERT_FALSE(
        gpr::usesClassicJointEnergyForcePrior(gpr::GPModelProfile::EXTENDED));
    sexpat.setModelProfile(gpr::GPModelProfile::EXTENDED);
    sexpat.getLengthScaleRef().resize(1, 1);
    const Eigen::VectorXd lambda = Eigen::VectorXd::Constant(1, 2.5);
    sexpat.setPcLengthScalePrior(lambda);
    for (const double rho: {1.0e-8, 0.1, 7.5}) {
        sexpat.setLengthScale(rho);
        const double expected =
            std::log(lambda(0)) - std::log(rho) - lambda(0) / rho;
        const auto gradient = sexpat.calculateLogPriorGradient();
        const double scale = std::max(1.0, std::abs(expected));
        EXPECT_NEAR(sexpat.calculateLogPrior(), expected,
                    64.0 * std::numeric_limits<double>::epsilon() * scale);
        EXPECT_NEAR(gradient(0, 1), -1.0 + lambda(0) / rho,
                    64.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(-1.0 + lambda(0) / rho)));
    }
}

TEST_F(SexpAtTest, pcLengthScalePriorComposesWithClassicPriorWithoutNaNs)
{
    for (const bool profile_first: {false, true}) {
        SCOPED_TRACE(profile_first ? "profile before PC" : "profile after PC");
        gpr::SexpatCF candidate;
        candidate.getLengthScaleRef().resize(1, 1);
        candidate.setLengthScale(1.0e-8);
        if (profile_first)
            candidate.setModelProfile(gpr::GPModelProfile::CHEMGP);

        Eigen::VectorXd lambda = Eigen::VectorXd::Constant(1, 0.8);
        candidate.setPcLengthScalePrior(lambda);
        if (!profile_first)
            candidate.setModelProfile(gpr::GPModelProfile::CHEMGP);

        // Reproduce the gate paths with unconfigured classic priors, first at
        // the constructor amplitude and then at explicit amplitudes.
        for (const double amplitude: {candidate.getMagnSigma2(), 0.0, 1.25}) {
            candidate.setMagnSigma2(amplitude);
            EXPECT_FALSE(std::isnan(candidate.calculateLogPrior()));
            EXPECT_TRUE(candidate.calculateLogPriorGradient().allFinite());
        }

        const double first = candidate.calculateLogPrior();
        ASSERT_TRUE(std::isfinite(first));
        // Independent 100-digit decimal evaluation of
        // log(0.8) - log(1e-8) - 0.8/1e-8.
        constexpr long double high_precision_reference =
            -79999981.802462807361844283622363452834920842565789176517823405L;
        const double expected_first =
            static_cast<double>(high_precision_reference);
        EXPECT_NE(first, -8.0e7);
        EXPECT_NEAR(first, expected_first,
                    8.0 * std::numeric_limits<double>::epsilon() *
                        std::abs(expected_first));
        lambda(0) = 2.3;
        candidate.setPcLengthScalePrior(lambda);
        const double second = candidate.calculateLogPrior();
        EXPECT_TRUE(std::isfinite(second));
        EXPECT_NE(first, second);

        const double theta = std::log(1.0e-8);
        const double h = 1.0e-6;
        candidate.setLengthScale(std::exp(theta + h));
        const double plus = candidate.calculateLogPrior();
        candidate.setLengthScale(std::exp(theta - h));
        const double minus = candidate.calculateLogPrior();
        candidate.setLengthScale(std::exp(theta));
        const double finite_difference = (plus - minus) / (2.0 * h);
        const auto gradient = candidate.calculateLogPriorGradient();
        EXPECT_NEAR(gradient(0, 1), finite_difference,
                    1.0e-8 * std::max(1.0, std::abs(finite_difference)));

        // A non-positive or non-finite length is one error on the setter,
        // the value, the gradient and the curvature.
        const double illegal_lengths[] = {
            -1.0, 0.0, std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity()};
        for (const double illegal_length: illegal_lengths) {
            EXPECT_THROW(candidate.setLengthScale(illegal_length),
                         std::domain_error);
            *(candidate.getLengthScaleRef().data()) = illegal_length;
            EXPECT_THROW(candidate.calculateLogPrior(), std::domain_error);
            EXPECT_THROW(candidate.calculateLogPriorGradient(),
                         std::domain_error);
            Eigen::Vector2d direction(0.0, 1.0);
            EXPECT_THROW(
                candidate.calculateDirectionalLogPriorCurvature(direction),
                std::domain_error);
        }
    }
}

TEST_F(SexpAtTest, pcLengthScalePriorRejectsInvalidRates)
{
    sexpat.getLengthScaleRef().resize(2, 1);
    sexpat.getLengthScaleRef().setOnes();
    EXPECT_THROW(sexpat.setPcLengthScalePrior(Eigen::VectorXd::Ones(1)),
                 std::invalid_argument);
    EXPECT_THROW(sexpat.setPcLengthScalePrior(Eigen::VectorXd::Zero(2)),
                 std::invalid_argument);
    EXPECT_THROW(sexpat.setPcLengthScalePrior(Eigen::Vector2d(1.0, 0.0)),
                 std::invalid_argument);
    Eigen::VectorXd invalid(2);
    invalid.setOnes();
    invalid(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(sexpat.setPcLengthScalePrior(invalid), std::invalid_argument);
}

TEST_F(SexpAtTest, pcPriorCurvatureRejectsInvalidLengthScale)
{
    sexpat.setModelProfile(gpr::GPModelProfile::EXTENDED);
    sexpat.getLengthScaleRef().resize(1, 1);
    sexpat.setPcLengthScalePrior(Eigen::VectorXd::Constant(1, 1.7));
    EXPECT_THROW(sexpat.setLengthScale(0.0), std::domain_error);
    *(sexpat.getLengthScaleRef().data()) = 0.0;
    EXPECT_THROW(
        sexpat.calculateDirectionalLogPriorCurvature(Eigen::Vector2d(0.0, 1.0)),
        std::domain_error);
}

TEST_F(SexpAtTest, hierarchicalPriorRejectsMuLengthMismatch)
{
    sexpat.setModelProfile(gpr::GPModelProfile::EXTENDED);
    sexpat.getLengthScaleRef().resize(1, 1);
    sexpat.setLengthScale(0.8);
    sexpat.setPcLengthScalePrior(Eigen::VectorXd::Constant(1, 1.7));
    // One length scale packs two parameters. A length-1 mu is rejected at
    // configuration and is not stored.
    EXPECT_THROW(
        sexpat.setHierarchicalPrior(Eigen::VectorXd::Constant(1, 0.2), 0.5),
        std::invalid_argument);
    sexpat.setHierarchicalPrior(Eigen::VectorXd::Constant(2, 0.2), 0.5);
    // The PC rate count stays aligned with the lengths that were configured.
    // Clearing it means the throws below come from the hierarchical mu, not
    // from a PC rate-count mismatch.
    sexpat.clearPcLengthScalePrior();
    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.getLengthScaleRef().setConstant(0.8);
    const Eigen::Vector2d direction(0.0, 0.6);
    EXPECT_THROW(sexpat.calculateLogPrior(), std::logic_error);
    EXPECT_THROW(sexpat.calculateLogPriorGradient(), std::logic_error);
    EXPECT_THROW(sexpat.calculateDirectionalLogPriorCurvature(direction),
                 std::logic_error);
}

TEST_F(SexpAtTest, activePriorsRejectIllegalLengthAndMagnitude)
{
    const double illegal_lengths[] = {-1.0, 0.0,
                                      std::numeric_limits<double>::quiet_NaN(),
                                      std::numeric_limits<double>::infinity(),
                                      -std::numeric_limits<double>::infinity()};
    const auto expect_domain = [](gpr::SexpatCF& cov,
                                  const Eigen::Vector2d& direction) {
        EXPECT_THROW(cov.calculateLogPrior(), std::domain_error);
        EXPECT_THROW(cov.calculateLogPriorGradient(), std::domain_error);
        EXPECT_THROW(cov.calculateDirectionalLogPriorCurvature(direction),
                     std::domain_error);
    };

    // Classic Gaussian length prior, PC length prior off.
    // CHEMGP / GPRD_ZBL, Gaussian and sqrt-t s2=1, nu=20, magnSigma2=1.5,
    // length=-1: the unfixed value is -inf and the gradient is finite while
    // the curvature throws.
    for (const auto profile:
         {gpr::GPModelProfile::CHEMGP, gpr::GPModelProfile::GPRD_ZBL}) {
        gpr::SexpatCF cov;
        cov.setModelProfile(profile);
        cov.getLengthScaleRef().resize(1, 1);
        cov.setLengthScale(1.0);
        cov.setMagnSigma2(1.5);
        gpr::PriorBase prior;
        prior.setMu(0.0);
        prior.setS2(1.0);
        prior.setNu(20.0);
        cov.setPriorParametersGaussian(prior);
        cov.setPriorParametersSqrtt(prior);
        EXPECT_FALSE(cov.hasPcLengthScalePrior());
        const Eigen::Vector2d direction(0.5, 0.6);
        for (const double illegal: illegal_lengths) {
            SCOPED_TRACE(illegal);
            EXPECT_THROW(cov.setLengthScale(illegal), std::domain_error);
            *(cov.getLengthScaleRef().data()) = illegal;
            expect_domain(cov, direction);
        }
    }

    // Hierarchical anchor on CHEMGP. The Gaussian length prior is off, and
    // the PC length prior is off, so only the anchor term is active.
    {
        gpr::SexpatCF cov;
        cov.setModelProfile(gpr::GPModelProfile::CHEMGP);
        cov.getLengthScaleRef().resize(1, 1);
        cov.setLengthScale(1.0);
        cov.setMagnSigma2(1.5);
        gpr::PriorBase off;
        off.setMu(0.0);
        off.setS2(0.0);
        off.setNu(20.0);
        cov.setPriorParametersGaussian(off);
        cov.setPriorParametersSqrtt(off);
        Eigen::VectorXd mu(2);
        mu << 0.1, 0.2;
        cov.setHierarchicalPrior(mu, 0.5);
        cov.setHierarchicalAnchorMask(std::vector<char>{1});
        EXPECT_FALSE(cov.hasPcLengthScalePrior());
        const Eigen::Vector2d direction(0.0, std::sqrt(0.4));
        for (const double illegal: illegal_lengths) {
            SCOPED_TRACE(illegal);
            EXPECT_THROW(cov.setLengthScale(illegal), std::domain_error);
            *(cov.getLengthScaleRef().data()) = illegal;
            expect_domain(cov, direction);
        }
    }

    // EXTENDED hierarchical prior, PC off. mu = (0.1, 0.2), s2 = 0.5.
    // length=-1 with direction (0, sqrt(0.4)) has curvature -0.8 when the
    // length is not rejected. magnSigma2=0, length=0.8, direction (0.4, 0)
    // has curvature -0.32 when the magnitude is not rejected.
    {
        gpr::SexpatCF cov;
        cov.setModelProfile(gpr::GPModelProfile::EXTENDED);
        cov.getLengthScaleRef().resize(1, 1);
        cov.setLengthScale(1.0);
        cov.setMagnSigma2(1.5);
        Eigen::VectorXd mu(2);
        mu << 0.1, 0.2;
        cov.setHierarchicalPrior(mu, 0.5);
        EXPECT_FALSE(cov.hasPcLengthScalePrior());
        const Eigen::Vector2d length_direction(0.0, std::sqrt(0.4));
        for (const double illegal: illegal_lengths) {
            SCOPED_TRACE(illegal);
            EXPECT_THROW(cov.setLengthScale(illegal), std::domain_error);
            *(cov.getLengthScaleRef().data()) = illegal;
            expect_domain(cov, length_direction);
        }
        cov.setLengthScale(0.8);
        const Eigen::Vector2d magnitude_direction(0.4, 0.0);
        const double illegal_magnitudes[] = {
            0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity()};
        for (const double magnitude: illegal_magnitudes) {
            SCOPED_TRACE(magnitude);
            cov.setMagnSigma2(magnitude);
            expect_domain(cov, magnitude_direction);
        }
    }

    // No length prior is active, so a non-positive length is stored.
    {
        gpr::SexpatCF cov;
        cov.setModelProfile(gpr::GPModelProfile::EXTENDED);
        cov.getLengthScaleRef().resize(1, 1);
        cov.setLengthScale(-1.0);
        EXPECT_DOUBLE_EQ(*(cov.getLengthScaleRef().data()), -1.0);
    }
}

TEST_F(SexpAtTest, hierarchicalPriorRejectsNonFiniteMu)
{
    sexpat.setModelProfile(gpr::GPModelProfile::EXTENDED);
    sexpat.getLengthScaleRef().resize(1, 1);
    sexpat.setLengthScale(0.8);
    sexpat.setMagnSigma2(1.5);
    const double bad[] = {std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::infinity(),
                          -std::numeric_limits<double>::infinity()};
    for (const double entry: bad) {
        SCOPED_TRACE(entry);
        Eigen::VectorXd mu(2);
        mu << entry, 0.2;
        EXPECT_THROW(sexpat.setHierarchicalPrior(mu, 0.5),
                     std::invalid_argument);
        mu << 0.1, entry;
        EXPECT_THROW(sexpat.setHierarchicalPrior(mu, 0.5),
                     std::invalid_argument);
        Eigen::VectorXd per = Eigen::VectorXd::Constant(2, 0.5);
        EXPECT_THROW(sexpat.setHierarchicalPrior(mu, 0.5, per),
                     std::invalid_argument);
    }
    EXPECT_FALSE(sexpat.hasHierarchicalPrior());
}

TEST_F(SexpAtTest, pcPriorRejectsNonPositiveRateOnEveryPath)
{
    sexpat.setModelProfile(gpr::GPModelProfile::EXTENDED);
    sexpat.getLengthScaleRef().resize(1, 1);
    sexpat.setLengthScale(0.8);
    const double bad_rates[] = {-1.0, 0.0,
                                std::numeric_limits<double>::quiet_NaN(),
                                std::numeric_limits<double>::infinity()};
    const Eigen::Vector2d direction(0.0, 1.0);
    for (const double rate: bad_rates) {
        SCOPED_TRACE(rate);
        auto state = sexpat.priorState();
        state.use_pc_lengthscale = true;
        state.pc_lambda = Eigen::VectorXd::Constant(1, rate);
        sexpat.restorePriorState(std::move(state));
        EXPECT_THROW(sexpat.calculateLogPrior(), std::logic_error);
        EXPECT_THROW(sexpat.calculateLogPriorGradient(), std::logic_error);
        EXPECT_THROW(sexpat.calculateDirectionalLogPriorCurvature(direction),
                     std::logic_error);
    }
}

TEST_F(SexpAtTest, classicSqrtTRejectsNonPositiveNu)
{
    sexpat.setModelProfile(gpr::GPModelProfile::CHEMGP);
    sexpat.getLengthScaleRef().resize(1, 1);
    sexpat.setLengthScale(1.0);
    gpr::PriorBase prior;
    prior.setMu(0.0);
    prior.setS2(1.0);
    prior.setNu(0.0);
    sexpat.setPriorParametersGaussian(prior);
    const double rejected_nu[] = {-2.0, 0.0,
                                  std::numeric_limits<double>::quiet_NaN(),
                                  std::numeric_limits<double>::infinity()};
    const double magnitudes[] = {0.0, -1.0,
                                 std::numeric_limits<double>::quiet_NaN(),
                                 std::numeric_limits<double>::infinity(), 1.5};
    for (const double nu: rejected_nu) {
        for (const double magnitude: magnitudes) {
            SCOPED_TRACE(nu);
            SCOPED_TRACE(magnitude);
            prior.setNu(nu);
            sexpat.setPriorParametersSqrtt(prior);
            sexpat.setMagnSigma2(magnitude);
            EXPECT_THROW(sexpat.calculateLogPrior(), std::invalid_argument);
            EXPECT_THROW(sexpat.calculateLogPriorGradient(),
                         std::invalid_argument);
            EXPECT_THROW(sexpat.calculateDirectionalLogPriorCurvature(
                             Eigen::Vector2d(1.0, 0.0)),
                         std::invalid_argument);
        }
    }
}

TEST_F(SexpAtTest, classicPriorCurvatureRejectsInvalidActiveParameters)
{
    sexpat.setModelProfile(gpr::GPModelProfile::CHEMGP);
    sexpat.getLengthScaleRef().resize(1, 1);
    gpr::PriorBase prior;
    prior.setMu(0.0);
    prior.setS2(1.0);
    prior.setNu(20.0);
    sexpat.setPriorParametersGaussian(prior);
    sexpat.setPriorParametersSqrtt(prior);
    const Eigen::Vector2d direction(0.5, 0.6);

    EXPECT_THROW(sexpat.setLengthScale(-1.0), std::domain_error);
    *(sexpat.getLengthScaleRef().data()) = -1.0;
    EXPECT_THROW(sexpat.calculateDirectionalLogPriorCurvature(direction),
                 std::domain_error);
    sexpat.setLengthScale(1.0);
    const double rejected_magn[] = {0.0, -1.0,
                                    std::numeric_limits<double>::quiet_NaN(),
                                    std::numeric_limits<double>::infinity()};
    for (const double magnitude: rejected_magn) {
        SCOPED_TRACE(magnitude);
        sexpat.setMagnSigma2(magnitude);
        EXPECT_THROW(sexpat.calculateLogPrior(), std::domain_error);
        EXPECT_THROW(sexpat.calculateLogPriorGradient(), std::domain_error);
        EXPECT_THROW(sexpat.calculateDirectionalLogPriorCurvature(direction),
                     std::domain_error);
    }
}

TEST_F(SexpAtTest, lognormal_magn_prior_matches_formula)
{
    EXPECT_FALSE(sexpat.useLogNormalMagnPrior());

    gpr::PriorBase parameters;
    const double mu = 0.25;
    const double s2 = 1.7;
    parameters.setMu(mu);
    parameters.setS2(s2);
    sexpat.setPriorParametersLogNormal(parameters);
    gpr::PriorBase length_prior;
    length_prior.setMu(0.0);
    length_prior.setS2(1.0);
    sexpat.setPriorParametersGaussian(length_prior);
    sexpat.setMagnSigma2(2.5);
    sexpat.getLengthScaleRef().resize(1, 1);
    const double length = 0.4;
    sexpat.setLengthScale(length);

    EXPECT_DOUBLE_EQ(sexpat.calculateLogPrior(), 0.0);

    sexpat.setModelProfile(gpr::GPModelProfile::CHEMGP);
    sexpat.setUseLogNormalMagnPrior(true);
    const auto log_density = [mu, s2](double amplitude) {
        const double log_x = std::log(amplitude);
        return -0.5 * std::log(2.0 * M_PI * s2) - log_x -
               (log_x - mu) * (log_x - mu) / (2.0 * s2);
    };
    const double x = 2.5;
    gpr::PriorGaussian prior_gaussian;
    prior_gaussian.setParameters(length_prior);
    gpr::FieldMatrixd length_point(1, 1);
    length_point(0, 0) = length;
    const double lp_ref = log_density(x) + std::log(x) +
                          prior_gaussian.calculateLogPrior(length_point) +
                          std::log(length);
    EXPECT_NEAR(sexpat.calculateLogPrior(), lp_ref, 1e-12);

    const gpr::FieldMatrixd lpg = sexpat.calculateLogPriorGradient();
    ASSERT_EQ(lpg.cols(), 2);
    EXPECT_NEAR(lpg(0, 0), -(std::log(x) - mu) / s2, 1e-12);
    const double length_grad =
        prior_gaussian.calculateLogPriorGradient(length_point)(0, 0) * length +
        1.0;
    EXPECT_NEAR(lpg(0, 1), length_grad, 1e-12);

    sexpat.setMagnSigma2(1.0e300);
    EXPECT_TRUE(std::isfinite(sexpat.calculateLogPrior()));
    const gpr::FieldMatrixd huge_grad = sexpat.calculateLogPriorGradient();
    EXPECT_TRUE(std::isfinite(huge_grad(0, 0)));
    EXPECT_NEAR(huge_grad(0, 0), -(std::log(1.0e300) - mu) / s2, 1e-9);

    const double rejected_magn[] = {0.0, -1.0,
                                    std::numeric_limits<double>::quiet_NaN(),
                                    std::numeric_limits<double>::infinity()};
    for (const double magnitude: rejected_magn) {
        SCOPED_TRACE(magnitude);
        sexpat.setMagnSigma2(magnitude);
        EXPECT_THROW(sexpat.calculateLogPrior(), std::domain_error);
        EXPECT_THROW(sexpat.calculateLogPriorGradient(), std::domain_error);
        EXPECT_THROW(sexpat.calculateDirectionalLogPriorCurvature(
                         Eigen::Vector2d(1.0, 0.0)),
                     std::domain_error);
    }
}

TEST_F(SexpAtTest, sexpat_lpg)
{
    gpr::PriorBase parameters;
    gpr::FieldMatrixd lpg;
    double lpg_ref[3] = {0.0, 0.0, 0.0};

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);
    sexpat.setMagnSigma2(6.93874748072254e-009);

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);
    sexpat.setPriorParametersGaussian(parameters);
    sexpat.setPriorParametersSqrtt(parameters);

    lpg = sexpat.calculateLogPriorGradient();

    EXPECT_LE(fabs(*(lpg.data() + 0) - lpg_ref[0]), threshold)
        << "Value of `lpg[0]` is not equal to the expected one.";

    EXPECT_LE(fabs(*(lpg.data() + 1) - lpg_ref[1]), threshold)
        << "Value of `lpg[1]` is not equal to the expected one.";

    EXPECT_LE(fabs(*(lpg.data() + 2) - lpg_ref[2]), threshold)
        << "Value of `lpg[2]` is not equal to the expected one.";
}

TEST_F(SexpAtTest, sexpat_hierarchical_lp)
{
    sexpat.setMagnSigma2(6.93874748072254e-009);
    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);

    const Eigen::VectorXd theta = sexpat.combineParameters();
    Eigen::VectorXd mu(theta.size());
    mu << theta(0) + 0.1, theta(1) - 0.2, theta(2) + 0.3;
    const double s2 = 2.0;
    sexpat.setHierarchicalPrior(mu, s2);

    const double sq = (theta - mu).squaredNorm();
    const double lp_ref = -0.5 * static_cast<double>(theta.size()) *
                              (std::log(2.0 * M_PI) + std::log(s2)) -
                          0.5 * sq / s2;

    const double lp = sexpat.calculateLogPrior();

    EXPECT_LE(fabs(lp - lp_ref), threshold)
        << "Hierarchical log-prior is not equal to the expected one.";
}

TEST_F(SexpAtTest, sexpat_hierarchical_lpg)
{
    sexpat.setMagnSigma2(6.93874748072254e-009);
    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);

    const Eigen::VectorXd theta = sexpat.combineParameters();
    Eigen::VectorXd mu(theta.size());
    mu << theta(0) + 0.1, theta(1) - 0.2, theta(2) + 0.3;
    const double s2 = 2.0;
    sexpat.setHierarchicalPrior(mu, s2);

    const Eigen::VectorXd lpg_ref = -(theta - mu) / s2;
    const gpr::FieldMatrixd lpg = sexpat.calculateLogPriorGradient();

    ASSERT_EQ(lpg.rows(), 1);
    ASSERT_EQ(lpg.cols(), lpg_ref.size());
    for (Eigen::Index i = 0; i < lpg_ref.size(); ++i) {
        EXPECT_LE(fabs(lpg(0, i) - lpg_ref(i)), threshold)
            << "Hierarchical log-prior gradient component " << i
            << " is not equal to the expected one.";
    }
}

TEST_F(SexpAtTest, sexpat_cfg)
{
    gpr::PriorBase parameters;
    std::vector<gpr::FieldMatrixd> DKff;
    std::vector<gpr::FieldMatrixd> DKff_ref;

    DKff_ref.resize(3);
    for (gpr::Index_t n = 0; n < DKff_ref.size(); ++n) {
        DKff_ref[n].resize(1, 4);
    }

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);

    sexpat.setMagnSigma2(6.93874748072254e-009);

    sexpat.setConfInfo(conf_info);

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);

    DKff_ref[0](0, 0) = 6.93874748072254e-009;
    DKff_ref[0](0, 1) = 351.124132742883e-015;
    DKff_ref[0](0, 2) = 351.124132742883e-015;
    DKff_ref[0](0, 3) = 6.93874748072254e-009;

    DKff_ref[1](0, 0) = 0.00000000000000e+000;
    DKff_ref[1](0, 1) = 14.2348374481591e-018;
    DKff_ref[1](0, 2) = 14.2348374481591e-018;
    DKff_ref[1](0, 3) = 0.00000000000000e+000;

    DKff_ref[2](0, 0) = 0.00000000000000e+000;
    DKff_ref[2](0, 1) = 6.94626888098018e-012;
    DKff_ref[2](0, 2) = 6.94626888098018e-012;
    DKff_ref[2](0, 3) = 0.00000000000000e+000;

    sexpat.setPriorParametersGaussian(parameters);
    sexpat.setPriorParametersSqrtt(parameters);

    sexpat.calculateGradOfCovMatrix(x1, x2, DKff);

    for (gpr::Index_t n = 0; n < DKff_ref.size(); ++n) {
        for (gpr::Index_t m = 0; m < DKff_ref[n].size(); ++m) {
            EXPECT_LE(fabs(*(DKff[n].data() + m) - *(DKff_ref[n].data() + m)),
                      threshold)
                << "Value of `DKff['" << n << "][" << m
                << "]` is not equal to the expected one.";
        }
    }
}

TEST_F(SexpAtTest, sexpat_cfdg)
{
    gpr::FieldMatrixIdx dims;
    std::vector<gpr::FieldMatrixd> DKff;
    std::vector<gpr::FieldMatrixd> DKff_ref;

    dims.resize(1, 1);

    DKff_ref.resize(3);
    for (gpr::Index_t n = 0; n < DKff_ref.size(); ++n)
        DKff_ref[n].resize(2, 2);

    dims(0, 0) = 1;

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);

    sexpat.setMagnSigma2(6.93874748072254e-009);

    sexpat.setConfInfo(conf_info);

    DKff_ref[0](0, 0) = 0.00000000000000e+000;
    DKff_ref[0](0, 1) = -169.946842311334e-012;
    DKff_ref[0](1, 0) = 170.285367533359e-012;
    DKff_ref[0](1, 1) = 0.00000000000000e+000;

    DKff_ref[1](0, 0) = 0.00000000000000e+000;
    DKff_ref[1](0, 1) = -4.02676104048135e-012;
    DKff_ref[1](1, 0) = 4.02606171683247e-012;
    DKff_ref[1](1, 1) = 0.00000000000000e+000;

    DKff_ref[2](0, 0) = 0.00000000000000e+000;
    DKff_ref[2](0, 1) = -3.01813522425624e-009;
    DKff_ref[2](1, 0) = 3.02415591220194e-009;
    DKff_ref[2](1, 1) = 0.00000000000000e+000;

    sexpat.calculateGradOfCovMatrixWithDerivatives(x1, x2, dims, DKff);

    for (gpr::Index_t n = 0; n < DKff_ref.size(); ++n) {
        for (gpr::Index_t m = 0; m < DKff_ref[n].size(); ++m) {
            EXPECT_LE(fabs(*(DKff[n].data() + m) - *(DKff_ref[n].data() + m)),
                      threshold)
                << "Value of `DKff['" << n << "][" << m
                << "]` is not equal to the expected one.";
        }
    }
}

TEST_F(SexpAtTest, sexpat_ginput4)
{
    gpr::FieldMatrixIdx dims;
    std::vector<gpr::FieldMatrixd> DKff;
    std::vector<gpr::FieldMatrixd> DKff_ref;

    dims.resize(1, 1);

    DKff_ref.resize(1);
    for (gpr::Index_t n = 0; n < DKff_ref.size(); ++n)
        DKff_ref[n].resize(2, 2);

    dims(0, 0) = 1;

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);

    sexpat.setMagnSigma2(6.93874748072254e-009);

    sexpat.setConfInfo(conf_info);

    DKff_ref[0](0, 0) = 0.00000000000000e+000;
    DKff_ref[0](0, 1) = -169.946842311334e-012;
    DKff_ref[0](1, 0) = 170.285367533359e-012;
    DKff_ref[0](1, 1) = 0.00000000000000e+000;

    sexpat.ginput4(x1, x2, dims, DKff);

    for (gpr::Index_t n = 0; n < DKff_ref.size(); ++n) {
        for (gpr::Index_t m = 0; m < DKff_ref[n].size(); ++m) {
            EXPECT_LE(fabs(*(DKff[n].data() + m) - *(DKff_ref[n].data() + m)),
                      threshold)
                << "Value of `DKff['" << n << "][" << m
                << "]` is not equal to the expected one.";
        }
    }
}

TEST_F(SexpAtTest, sexpat_ginput2)
{
    gpr::FieldMatrixIdx dims;
    std::vector<gpr::FieldMatrixd> DKff;
    std::vector<gpr::FieldMatrixd> DKff_ref;

    dims.resize(1, 1);

    DKff_ref.resize(1);
    for (gpr::Index_t n = 0; n < DKff_ref.size(); ++n)
        DKff_ref[n].resize(2, 2);

    dims(0, 0) = 1;

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);

    sexpat.setMagnSigma2(6.93874748072254e-009);

    sexpat.setConfInfo(conf_info);

    DKff_ref[0](0, 0) = 6.55347337726538e-003;
    DKff_ref[0](0, 1) = 249.037058460746e-009;
    DKff_ref[0](1, 0) = 249.037058460746e-009;
    DKff_ref[0](1, 1) = 6.54671861564645e-003;

    sexpat.ginput2(x1, x2, dims, DKff);

    for (gpr::Index_t n = 0; n < DKff_ref.size(); ++n) {
        for (gpr::Index_t m = 0; m < DKff_ref[n].size(); ++m) {
            EXPECT_LE(fabs(*(DKff[n].data() + m) - *(DKff_ref[n].data() + m)),
                      threshold)
                << "Value of `DKff['" << n << "][" << m
                << "]` is not equal to the expected one.";
        }
    }
}

TEST_F(SexpAtTest, sexpat_ginput3)
{
    gpr::FieldMatrixIdx dims1, dims2;
    std::vector<gpr::FieldMatrixd> DKff;
    std::vector<gpr::FieldMatrixd> DKff_ref;

    dims1.resize(1, 1);
    dims2.resize(1, 1);

    DKff_ref.resize(1);
    for (gpr::Index_t n = 0; n < DKff_ref.size(); ++n)
        DKff_ref[n].resize(2, 2);

    dims1(0, 0) = 1;
    dims2(0, 0) = 2;

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);

    sexpat.setMagnSigma2(6.93874748072254e-009);

    sexpat.setConfInfo(conf_info);

    DKff_ref[0](0, 0) = -72.4168570312556e-006;
    DKff_ref[0](0, 1) = -215.345156286196e-009;
    DKff_ref[0](1, 0) = -214.991981108543e-009;
    DKff_ref[0](1, 1) = -87.6234764908369e-006;

    sexpat.ginput3(x1, x2, dims1, dims2, DKff);

    for (gpr::Index_t n = 0; n < DKff_ref.size(); ++n) {
        for (gpr::Index_t m = 0; m < DKff_ref[n].size(); ++m) {
            EXPECT_LE(fabs(*(DKff[n].data() + m) - *(DKff_ref[n].data() + m)),
                      threshold)
                << "Value of `DKff['" << n << "][" << m
                << "]` is not equal to the expected one.";
        }
    }
}

TEST_F(SexpAtTest, crossBlockGeometryRoundTripsAllKernelBlocks)
{
    constexpr double rel_tol = 1e-12;
    gpr::FieldMatrixIdx dims1(1, 1), dims2(1, 1);
    dims1(0, 0) = 1;
    dims2(0, 0) = 2;
    gpr::FieldMatrixIdx dims2_same = dims1;

    sexpat.setConfInfo(conf_info);

    const auto check_block =
        [&](uint8_t derivative_options, const gpr::FieldMatrixIdx& rhs_dims,
            const std::vector<Eigen::VectorXd>& theta_points,
            const char* label) {
            gpr::SexpatCF::CrossBlockGeometry geometry;
            ASSERT_TRUE(sexpat.buildCrossBlockGeometry(
                x1, x2, derivative_options, dims1, rhs_dims, geometry))
                << label;

            for (const auto& theta: theta_points) {
                sexpat.setParameters(theta);

                gpr::Coord x2_ref = x2;
                gpr::FieldMatrixd expected;
                std::vector<gpr::FieldMatrixd> blocks;
                switch (derivative_options) {
                    case 0:
                        sexpat.calculateCovarianceMatrix(x1, x2_ref, expected);
                        break;
                    case OptionsForGradCalculation::D1:
                        sexpat.ginput4(x1, x2_ref, dims1, blocks);
                        ASSERT_EQ(blocks.size(), 1U) << label;
                        expected = blocks[0];
                        break;
                    case OptionsForGradCalculation::D1 |
                        OptionsForGradCalculation::D2 |
                        OptionsForGradCalculation::D12:
                        if ((dims1.array() == rhs_dims.array()).all()) {
                            sexpat.ginput2(x1, x2_ref, dims1, blocks);
                        } else {
                            gpr::FieldMatrixIdx rhs_dims_copy = rhs_dims;
                            sexpat.ginput3(x1, x2_ref, dims1, rhs_dims_copy,
                                           blocks);
                        }
                        ASSERT_EQ(blocks.size(), 1U) << label;
                        expected = blocks[0];
                        break;
                    default:
                        FAIL() << "unsupported test derivative bitmask";
                }

                gpr::FieldMatrixd actual;
                ASSERT_TRUE(
                    sexpat.evaluateCrossBlockGeometry(geometry, theta, actual))
                    << label;
                expectMatrixNear(actual, expected, rel_tol, label);

                Eigen::VectorXd weights_in = Eigen::VectorXd::LinSpaced(
                    actual.rows(), 1.0, static_cast<double>(actual.rows()));
                Eigen::VectorXd contracted_out;
                ASSERT_TRUE(sexpat.applyCrossBlockGeometryToVector(
                    geometry, theta, weights_in, /*transpose_field=*/false,
                    contracted_out))
                    << label;
                EXPECT_TRUE(contracted_out.isApprox(
                    actual.transpose() * weights_in, rel_tol))
                    << label;

                Eigen::VectorXd weights_out = Eigen::VectorXd::LinSpaced(
                    actual.cols(), 1.0, static_cast<double>(actual.cols()));
                ASSERT_TRUE(sexpat.applyCrossBlockGeometryToVector(
                    geometry, theta, weights_out, /*transpose_field=*/true,
                    contracted_out))
                    << label;
                EXPECT_TRUE(
                    contracted_out.isApprox(actual * weights_out, rel_tol))
                    << label;
            }
        };

    const auto check_all_blocks =
        [&](const std::vector<Eigen::VectorXd>& theta_points,
            const char* label) {
            check_block(0, dims2, theta_points, label);
            check_block(OptionsForGradCalculation::D1, dims2, theta_points,
                        label);
            check_block(OptionsForGradCalculation::D1 |
                            OptionsForGradCalculation::D2 |
                            OptionsForGradCalculation::D12,
                        dims2_same, theta_points, label);
            check_block(OptionsForGradCalculation::D1 |
                            OptionsForGradCalculation::D2 |
                            OptionsForGradCalculation::D12,
                        dims2, theta_points, label);
        };

    sexpat.getLengthScaleRef().resize(1, 2);
    check_all_blocks({logTheta(6.93874748072254e-009,
                               {888.953211438594e-006, 888.953211438594e-006}),
                      logTheta(2.2e-008, {1.7e-003, 3.1e-003}, 4.0e-006)},
                     "ard");

    sexpat.getLengthScaleRef().resize(1, 1);
    check_all_blocks({logTheta(6.93874748072254e-009, {888.953211438594e-006}),
                      logTheta(2.2e-008, {1.7e-003}, 4.0e-006)},
                     "scalar");
}

TEST_F(SexpAtTest, geometryGradientBlocksReuseOutputStorage)
{
    constexpr double rel_tol = 1e-12;
    const uint8_t full_grad = OptionsForGradCalculation::D1 |
                              OptionsForGradCalculation::D2 |
                              OptionsForGradCalculation::D12;

    gpr::FieldMatrixIdx dims1(1, 1), dims2(1, 1);
    dims1(0, 0) = 1;
    dims2(0, 0) = 2;
    sexpat.setConfInfo(conf_info);
    sexpat.getLengthScaleRef().resize(1, 2);

    gpr::SexpatCF::CrossBlockGeometry kdf_geometry;
    ASSERT_TRUE(sexpat.buildCrossBlockDerivativesOnly(
        x1, x1, OptionsForGradCalculation::D1, dims1, dims1, kdf_geometry));
    gpr::SexpatCF::CrossBlockGeometry d_geometry;
    ASSERT_TRUE(sexpat.buildCrossBlockDerivativesOnly(x1, x1, full_grad, dims1,
                                                      dims2, d_geometry));
    gpr::SexpatCF::CrossBlockGeometry d_same_geometry;
    ASSERT_TRUE(sexpat.buildCrossBlockDerivativesOnly(x1, x1, full_grad, dims1,
                                                      dims1, d_same_geometry));

    std::vector<gpr::FieldMatrixd> shared_distance_neg;
    ASSERT_TRUE(
        sexpat.buildSharedDistanceForTrainingGeometry(x1, shared_distance_neg));

    const auto theta_a = logTheta(
        6.93874748072254e-009, {888.953211438594e-006, 888.953211438594e-006});
    const auto theta_b = logTheta(2.2e-008, {1.7e-003, 3.1e-003});

    const auto expect_reuse = [&](auto&& evaluate_geometry,
                                  auto&& evaluate_legacy, const char* label) {
        gpr::FieldMatrixd shared_kernel;
        ASSERT_TRUE(sexpat.buildSharedKernel(shared_distance_neg, theta_a,
                                             shared_kernel))
            << label;

        std::vector<gpr::FieldMatrixd> blocks;
        ASSERT_TRUE(evaluate_geometry(shared_kernel, theta_a, blocks)) << label;
        ASSERT_FALSE(blocks.empty()) << label;

        std::vector<const double*> data_ptrs;
        data_ptrs.reserve(blocks.size());
        for (const auto& block: blocks) {
            ASSERT_GT(block.size(), 0) << label;
            data_ptrs.push_back(block.data());
        }

        std::vector<gpr::FieldMatrixd> competing(blocks.size());
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            competing[i].resize(blocks[i].rows(), blocks[i].cols());
            competing[i].setConstant(static_cast<double>(i + 1));
        }

        ASSERT_TRUE(sexpat.buildSharedKernel(shared_distance_neg, theta_b,
                                             shared_kernel))
            << label;
        ASSERT_TRUE(evaluate_geometry(shared_kernel, theta_b, blocks)) << label;
        ASSERT_EQ(blocks.size(), data_ptrs.size()) << label;
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            EXPECT_EQ(blocks[i].data(), data_ptrs[i]) << label << " " << i;
        }

        sexpat.setParameters(theta_b);
        std::vector<gpr::FieldMatrixd> expected;
        evaluate_legacy(expected);
        ASSERT_EQ(blocks.size(), expected.size()) << label;
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            expectMatrixNear(blocks[i], expected[i], rel_tol, label);
        }
    };

    expect_reuse(
        [&](const gpr::FieldMatrixd& shared_kernel,
            const Eigen::VectorXd& theta,
            std::vector<gpr::FieldMatrixd>& blocks) {
            return sexpat.calculateGradOfCovMatrixFromGeometry(
                shared_kernel, shared_distance_neg, theta, blocks);
        },
        [&](std::vector<gpr::FieldMatrixd>& expected) {
            gpr::Coord x2_eval = x1;
            sexpat.calculateGradOfCovMatrix(x1, x2_eval, expected);
        },
        "Kff");

    expect_reuse(
        [&](const gpr::FieldMatrixd& shared_kernel,
            const Eigen::VectorXd& theta,
            std::vector<gpr::FieldMatrixd>& blocks) {
            return sexpat.calculateGradOfCovMatrixWithDerivativesFromGeometry(
                kdf_geometry, shared_kernel, shared_distance_neg, theta,
                blocks);
        },
        [&](std::vector<gpr::FieldMatrixd>& expected) {
            gpr::Coord x2_eval = x1;
            gpr::FieldMatrixIdx dims_eval = dims1;
            sexpat.calculateGradOfCovMatrixWithDerivatives(x1, x2_eval,
                                                           dims_eval, expected);
        },
        "Kdf");

    expect_reuse(
        [&](const gpr::FieldMatrixd& shared_kernel,
            const Eigen::VectorXd& theta,
            std::vector<gpr::FieldMatrixd>& blocks) {
            return sexpat.calculateGradOfCovMatrixWithDerivatives2FromGeometry(
                d_geometry, shared_kernel, shared_distance_neg, theta, blocks);
        },
        [&](std::vector<gpr::FieldMatrixd>& expected) {
            gpr::Coord x2_eval = x1;
            gpr::FieldMatrixIdx dims1_eval = dims1;
            gpr::FieldMatrixIdx dims2_eval = dims2;
            sexpat.calculateGradOfCovMatrixWithDerivatives2(
                x1, x2_eval, dims1_eval, dims2_eval, expected);
        },
        "D12");

    expect_reuse(
        [&](const gpr::FieldMatrixd& shared_kernel,
            const Eigen::VectorXd& theta,
            std::vector<gpr::FieldMatrixd>& blocks) {
            return sexpat.calculateGradOfCovMatrixWithDerivatives2FromGeometry(
                d_same_geometry, shared_kernel, shared_distance_neg, theta,
                blocks);
        },
        [&](std::vector<gpr::FieldMatrixd>& expected) {
            gpr::Coord x2_eval = x1;
            gpr::FieldMatrixIdx dims1_eval = dims1;
            gpr::FieldMatrixIdx dims2_eval = dims1;
            sexpat.calculateGradOfCovMatrixWithDerivatives2(
                x1, x2_eval, dims1_eval, dims2_eval, expected);
        },
        "D12 same-dim");
}

TEST_F(SexpAtTest, SharedKernelEntriesDoNotDependOnTheBlockShape)
{
    sexpat.setConfInfo(conf_info);
    sexpat.getLengthScaleRef().resize(1, 2);
    const auto theta = logTheta(2.2e-8, {1.7e-3, 3.1e-3});
    std::vector<gpr::FieldMatrixd> distances;
    ASSERT_TRUE(sexpat.buildSharedDistanceForTrainingGeometry(x1, distances));
    // Synthetic scaled squared distances on a block larger than one chunk of
    // the vectorised exponential.
    const Eigen::Index rows = 61, cols = 83;
    for (auto& d: distances) {
        d = Eigen::MatrixXd::Random(rows, cols).cwiseAbs() * 2.0e-4;
    }
    gpr::FieldMatrixd full;
    ASSERT_TRUE(sexpat.buildSharedKernel(distances, theta, full));
    // Blocks whose sizes are not multiples of a packet, cut at odd offsets,
    // as the rank-local blocks of different process grids are.
    for (const auto& [r0, c0]:
         {std::pair<Eigen::Index, Eigen::Index>{1, 3}, {0, 5}, {3, 1}}) {
        const Eigen::Index nr = rows - r0 - 1, nc = cols - c0;
        std::vector<gpr::FieldMatrixd> sub;
        for (const auto& d: distances)
            sub.push_back(d.block(r0, c0, nr, nc));
        gpr::FieldMatrixd part;
        ASSERT_TRUE(sexpat.buildSharedKernel(sub, theta, part));
        for (Eigen::Index j = 0; j < nc; ++j)
            for (Eigen::Index i = 0; i < nr; ++i)
                EXPECT_EQ(part(i, j), full(r0 + i, c0 + j))
                    << "entry (" << r0 + i << ", " << c0 + j << ")";
    }
}

TEST_F(SexpAtTest, SharedKernelExpIsIndependentOfOffsetAndLength)
{
    // At -march=x86-64-v3, Eigen's packet exp and the scalar tail differ by
    // 1 ulp on this input (0x1.e978807f10232p-1 versus ...233p-1). The same
    // distance must therefore round the same way at every offset and length.
    sexpat.setConfInfo(conf_info);
    sexpat.getLengthScaleRef().resize(1, 1);
    sexpat.getLengthScaleRef()(0, 0) = 1.0;
    const auto theta = logTheta(1.0, {1.0});
    const double distance = 0x1.70a3d70a3d70ap-4;
    const auto at = [&](Eigen::Index n, Eigen::Index index) {
        std::vector<gpr::FieldMatrixd> distances(1);
        distances[0] = gpr::FieldMatrixd::Zero(n, 1);
        distances[0](index, 0) = distance;
        gpr::FieldMatrixd kernel;
        EXPECT_TRUE(sexpat.buildSharedKernel(distances, theta, kernel));
        return kernel(index, 0);
    };
    const double reference = at(8, 0);
    EXPECT_EQ(at(1, 0), reference);
    EXPECT_EQ(at(5, 0), reference);
    EXPECT_EQ(at(5, 4), reference);
    EXPECT_EQ(at(8, 7), reference);
    EXPECT_EQ(at(9, 8), reference);
    EXPECT_EQ(at(3, 2), reference);
}

TEST_F(SexpAtTest, SelectedGeometryGradientsRetainTheFullKernel)
{
    sexpat.setConfInfo(conf_info);
    sexpat.getLengthScaleRef().resize(1, 2);
    const auto theta = logTheta(2.2e-8, {1.7e-3, 3.1e-3});
    std::vector<gpr::FieldMatrixd> distances;
    ASSERT_TRUE(sexpat.buildSharedDistanceForTrainingGeometry(x1, distances));
    gpr::FieldMatrixd kernel;
    ASSERT_TRUE(sexpat.buildSharedKernel(distances, theta, kernel));
    gpr::FieldMatrixIdx dim1(1, 1), dim2(1, 1);
    dim1(0, 0) = 1;
    dim2(0, 0) = 2;
    gpr::SexpatCF::CrossBlockGeometry energy_gradient, gradient_gradient;
    ASSERT_TRUE(sexpat.buildCrossBlockDerivativesOnly(
        x1, x1, OptionsForGradCalculation::D1, dim1, dim1, energy_gradient));
    ASSERT_TRUE(sexpat.buildCrossBlockDerivativesOnly(
        x1, x1,
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
            OptionsForGradCalculation::D12,
        dim1, dim2, gradient_gradient));

    const auto check = [&](auto evaluate) {
        std::vector<gpr::FieldMatrixd> full, selected;
        ASSERT_TRUE(evaluate(nullptr, full));
        ASSERT_EQ(full.size(), 3U);
        ASSERT_GT(full[2].norm(), 0.0);
        for (const std::vector<Eigen::Index> indices:
             {std::vector<Eigen::Index>{2}, {2, 0}}) {
            ASSERT_TRUE(evaluate(&indices, selected));
            ASSERT_EQ(selected.size(), indices.size());
            for (std::size_t i = 0; i < indices.size(); ++i) {
                EXPECT_TRUE((selected[i].array() ==
                             full[static_cast<std::size_t>(indices[i])].array())
                                .all());
            }
        }
        const std::vector<Eigen::Index> invalid{3};
        EXPECT_FALSE(evaluate(&invalid, selected));
        EXPECT_TRUE(selected.empty());
    };
    check([&](const std::vector<Eigen::Index>* indices,
              std::vector<gpr::FieldMatrixd>& blocks) {
        return sexpat.calculateGradOfCovMatrixFromGeometry(
            kernel, distances, theta, blocks, indices);
    });
    check([&](const std::vector<Eigen::Index>* indices,
              std::vector<gpr::FieldMatrixd>& blocks) {
        return sexpat.calculateGradOfCovMatrixWithDerivativesFromGeometry(
            energy_gradient, kernel, distances, theta, blocks, indices);
    });
    check([&](const std::vector<Eigen::Index>* indices,
              std::vector<gpr::FieldMatrixd>& blocks) {
        return sexpat.calculateGradOfCovMatrixWithDerivatives2FromGeometry(
            gradient_gradient, kernel, distances, theta, blocks, indices);
    });
}

TEST_F(SexpAtTest, IsotropicForceGradientsSumAllPairTypes)
{
    ASSERT_GT(conf_info.n_pt, 1);
    sexpat.setConfInfo(conf_info);
    sexpat.getLengthScaleRef().resize(1, 1);
    const Eigen::VectorXd theta = logTheta(1.7, {1.7e-3});
    ASSERT_EQ(theta.size(), 2);
    sexpat.setParameters(theta);

    std::vector<gpr::FieldMatrixd> distances;
    ASSERT_TRUE(sexpat.buildSharedDistanceForTrainingGeometry(x1, distances));
    ASSERT_EQ(distances.size(), static_cast<std::size_t>(conf_info.n_pt));
    gpr::FieldMatrixd kernel;
    ASSERT_TRUE(sexpat.buildSharedKernel(distances, theta, kernel));
    constexpr double h = 2e-5;
    constexpr double derivative_tol = 2e-7;
    constexpr double equivalence_tol = 1e-12;

    // The covariance values supply the oracle independently of either
    // hyperparameter-gradient implementation.
    for (const int mode: {0, 1, 2}) {
        const char* label = mode == 0   ? "Kdf"
                            : mode == 1 ? "Kdd same dimension"
                                        : "Kdd mixed dimensions";
        SCOPED_TRACE(label);
        gpr::FieldMatrixIdx dim1(1, 1), dim2(1, 1);
        dim1(0, 0) = 1;
        dim2(0, 0) = mode == 2 ? 2 : 1;
        const auto value_at = [&](double offset, gpr::FieldMatrixd& value) {
            Eigen::VectorXd shifted = theta;
            shifted(1) += offset;
            sexpat.setParameters(shifted);
            gpr::Coord right = x1;
            gpr::FieldMatrixIdx left_dim = dim1, right_dim = dim2;
            std::vector<gpr::FieldMatrixd> values;
            if (mode == 0)
                sexpat.ginput4(x1, right, left_dim, values);
            else if (mode == 1)
                sexpat.ginput2(x1, right, left_dim, values);
            else
                sexpat.ginput3(x1, right, left_dim, right_dim, values);
            ASSERT_EQ(values.size(), 1U);
            value = values[0];
        };
        gpr::FieldMatrixd minus, center, plus;
        value_at(-h, minus);
        value_at(0.0, center);
        value_at(h, plus);
        ASSERT_EQ(minus.rows(), x1.rows());
        ASSERT_EQ(minus.cols(), x1.rows());
        ASSERT_EQ(center.rows(), minus.rows());
        ASSERT_EQ(center.cols(), minus.cols());
        ASSERT_EQ(plus.rows(), minus.rows());
        ASSERT_EQ(plus.cols(), minus.cols());
        ASSERT_TRUE(minus.allFinite());
        ASSERT_TRUE(center.allFinite());
        ASSERT_TRUE(plus.allFinite());
        const gpr::FieldMatrixd derivative = (plus - minus) / (2.0 * h);
        ASSERT_GT(derivative.norm(), 1e-6);
        sexpat.setParameters(theta);

        std::vector<gpr::FieldMatrixd> live;
        gpr::Coord right = x1;
        gpr::FieldMatrixIdx left_dim = dim1, right_dim = dim2;
        if (mode == 0)
            sexpat.calculateGradOfCovMatrixWithDerivatives(
                x1, right, left_dim, live);
        else
            sexpat.calculateGradOfCovMatrixWithDerivatives2(
                x1, right, left_dim, right_dim, live);

        gpr::SexpatCF::CrossBlockGeometry geometry;
        const uint8_t options =
            mode == 0 ? OptionsForGradCalculation::D1
                      : OptionsForGradCalculation::D1 |
                            OptionsForGradCalculation::D2 |
                            OptionsForGradCalculation::D12;
        ASSERT_TRUE(sexpat.buildCrossBlockDerivativesOnly(
            x1, x1, options, dim1, dim2, geometry));
        const auto geometry_at =
            [&](const std::vector<Eigen::Index>* parameters,
                std::vector<gpr::FieldMatrixd>& blocks) {
                if (mode == 0)
                    return sexpat
                        .calculateGradOfCovMatrixWithDerivativesFromGeometry(
                            geometry, kernel, distances, theta, blocks,
                            parameters);
                return sexpat
                    .calculateGradOfCovMatrixWithDerivatives2FromGeometry(
                        geometry, kernel, distances, theta, blocks,
                        parameters);
            };
        std::vector<gpr::FieldMatrixd> full, selected;
        ASSERT_TRUE(geometry_at(nullptr, full));
        const std::vector<Eigen::Index> reordered{1, 0};
        ASSERT_TRUE(geometry_at(&reordered, selected));
        EXPECT_EQ(live.size(), 2U);
        EXPECT_EQ(full.size(), 2U);
        ASSERT_GE(live.size(), 2U);
        ASSERT_GE(full.size(), 2U);
        ASSERT_EQ(selected.size(), 2U);
        expectMatrixNear(live[0], center, equivalence_tol, label);
        expectMatrixNear(full[0], center, equivalence_tol, label);
        expectMatrixNear(live[1], derivative, derivative_tol, label);
        expectMatrixNear(full[1], derivative, derivative_tol, label);
        expectMatrixNear(selected[0], derivative, derivative_tol, label);
        for (std::size_t p = 0; p < 2; ++p) {
            expectMatrixNear(full[p], live[p], equivalence_tol, label);
            EXPECT_TRUE((selected[p].array() ==
                         full[static_cast<std::size_t>(reordered[p])].array())
                            .all());
        }
        const std::vector<Eigen::Index> invalid{2};
        EXPECT_FALSE(geometry_at(&invalid, selected));
        EXPECT_TRUE(selected.empty());
    }
    sexpat.setParameters(theta);
}

TEST_F(SexpAtTest, DirectionalBlocksMatchPackedThetaFiniteDifference)
{
    sexpat.setConfInfo(conf_info);
    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setParameters(logTheta(1.7, {0.8, 1.3}));

    const Eigen::VectorXd theta0 = sexpat.combineParameters();
    Eigen::VectorXd direction(theta0.size());
    direction << 0.25, -0.4, 0.15;

    const double eps = std::numeric_limits<double>::epsilon();
    const double step = std::pow(eps, 0.25);
    const double rel_tol = std::pow(eps, 0.25);

    const auto expect_matches = [&](const gpr::FieldMatrixd& actual,
                                    const gpr::FieldMatrixd& expected,
                                    const char* label) {
        ASSERT_EQ(actual.rows(), expected.rows()) << label;
        ASSERT_EQ(actual.cols(), expected.cols()) << label;
        const double denom = std::max(1.0, expected.cwiseAbs().maxCoeff());
        EXPECT_LE((actual - expected).cwiseAbs().maxCoeff() / denom, rel_tol)
            << label;
    };

    const auto centered_difference =
        [&](const gpr::FieldMatrixd& minus, const gpr::FieldMatrixd& center,
            const gpr::FieldMatrixd& plus, gpr::FieldMatrixd& first,
            gpr::FieldMatrixd& second) {
            first = (plus - minus) / (2.0 * step);
            second = (plus - 2.0 * center + minus) / (step * step);
        };

    {
        const auto evaluate = [&](double offset) {
            sexpat.setParameters(theta0 + offset * step * direction);
            gpr::Coord x2_eval = x2;
            gpr::FieldMatrixd out;
            sexpat.calculateCovarianceMatrix(x1, x2_eval, out);
            return out;
        };
        gpr::FieldMatrixd fd_first, fd_second;
        centered_difference(evaluate(-1.0), evaluate(0.0), evaluate(1.0),
                            fd_first, fd_second);

        sexpat.setParameters(theta0);
        gpr::Coord x2_eval = x2;
        gpr::FieldMatrixd first, second;
        sexpat.calculateDirectionalCovarianceMatrix(x1, x2_eval, direction,
                                                    first, second);
        expect_matches(first, fd_first, "K first directional derivative");
        expect_matches(second, fd_second, "K second directional derivative");
    }

    {
        gpr::FieldMatrixIdx dims(1, 1);
        dims(0, 0) = 1;
        const auto evaluate = [&](double offset) {
            sexpat.setParameters(theta0 + offset * step * direction);
            gpr::Coord x2_eval = x2;
            gpr::FieldMatrixIdx dims_eval = dims;
            std::vector<gpr::FieldMatrixd> blocks;
            sexpat.ginput4(x1, x2_eval, dims_eval, blocks);
            EXPECT_EQ(blocks.size(), 1U);
            return blocks[0];
        };
        gpr::FieldMatrixd fd_first, fd_second;
        centered_difference(evaluate(-1.0), evaluate(0.0), evaluate(1.0),
                            fd_first, fd_second);

        sexpat.setParameters(theta0);
        gpr::Coord x2_eval = x2;
        gpr::FieldMatrixIdx dims_eval = dims;
        gpr::FieldMatrixd first, second;
        sexpat.calculateDirectionalCovarianceMatrixWithDerivatives(
            x1, x2_eval, dims_eval, direction, first, second);
        expect_matches(first, fd_first, "Kdf first directional derivative");
        expect_matches(second, fd_second, "Kdf second directional derivative");
    }

    {
        gpr::FieldMatrixIdx dims1(1, 1), dims2(1, 1);
        dims1(0, 0) = 1;
        dims2(0, 0) = 2;
        const auto evaluate = [&](double offset) {
            sexpat.setParameters(theta0 + offset * step * direction);
            gpr::Coord x2_eval = x2;
            gpr::FieldMatrixIdx dims1_eval = dims1;
            gpr::FieldMatrixIdx dims2_eval = dims2;
            std::vector<gpr::FieldMatrixd> blocks;
            sexpat.ginput3(x1, x2_eval, dims1_eval, dims2_eval, blocks);
            EXPECT_EQ(blocks.size(), 1U);
            return blocks[0];
        };
        gpr::FieldMatrixd fd_first, fd_second;
        centered_difference(evaluate(-1.0), evaluate(0.0), evaluate(1.0),
                            fd_first, fd_second);

        sexpat.setParameters(theta0);
        gpr::Coord x2_eval = x2;
        gpr::FieldMatrixIdx dims1_eval = dims1;
        gpr::FieldMatrixIdx dims2_eval = dims2;
        gpr::FieldMatrixd first, second;
        sexpat.calculateDirectionalCovarianceMatrixWithDerivatives2(
            x1, x2_eval, dims1_eval, dims2_eval, direction, first, second);
        expect_matches(first, fd_first, "Kdd first directional derivative");
        expect_matches(second, fd_second, "Kdd second directional derivative");
    }

    sexpat.setParameters(theta0);
}

TEST_F(SexpAtTest, sexpat_cfdg2)
{
    gpr::FieldMatrixIdx dims1, dims2;
    std::vector<gpr::FieldMatrixd> DKff;
    std::vector<gpr::FieldMatrixd> DKff_ref;

    dims1.resize(1, 1);
    dims2.resize(1, 1);

    DKff_ref.resize(3);
    for (gpr::Index_t n = 0; n < DKff_ref.size(); ++n)
        DKff_ref[n].resize(2, 2);

    dims1(0, 0) = 1;
    dims2(0, 0) = 1;

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.setLengthScale(888.953211438594e-006);

    sexpat.setMagnSigma2(6.93874748072254e-009);

    sexpat.setConfInfo(conf_info);

    DKff_ref[0](0, 0) = 6.55347337726538e-003;
    DKff_ref[0](0, 1) = 249.037058460746e-009;
    DKff_ref[0](1, 0) = 249.037058460746e-009;
    DKff_ref[0](1, 1) = 6.54671861564645e-003;

    DKff_ref[1](0, 0) = -11.2166246269546e-003;
    DKff_ref[1](0, 1) = -571.383262689728e-009;
    DKff_ref[1](1, 0) = -571.383262689729e-009;
    DKff_ref[1](1, 1) = -11.2126457536494e-003;

    DKff_ref[2](0, 0) = -1.89032212757614e-003;
    DKff_ref[2](0, 1) = 5.16484421469534e-006;
    DKff_ref[2](1, 0) = 5.16484421469534e-006;
    DKff_ref[2](1, 1) = -1.88079147764354e-003;

    sexpat.calculateGradOfCovMatrixWithDerivatives2(x1, x2, dims1, dims2, DKff);

    for (gpr::Index_t n = 0; n < DKff_ref.size(); ++n) {
        for (gpr::Index_t m = 0; m < DKff_ref[n].size(); ++m) {
            EXPECT_LE(fabs(*(DKff[n].data() + m) - *(DKff_ref[n].data() + m)),
                      threshold)
                << "Value of `DKff['" << n << "][" << m
                << "]` is not equal to the expected one.";
        }
    }
}

TEST_F(SexpAtTest, sexpat_cov)
{
    gpr::PriorBase parameters;
    gpr::FieldMatrixd C;
    gpr::FieldMatrixd C_ref;

    C_ref.resize(2, 2);

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.getLengthScaleRef()(0, 0) = 1.00138353271710e+000;
    sexpat.getLengthScaleRef()(0, 1) = 20.5486885227074e-003;

    sexpat.setMagnSigma2(2.09859544785255e-006);

    sexpat.setConfInfo(conf_info);

    *(C_ref.data() + 0) = 2.09859544785255e-006;
    *(C_ref.data() + 1) = 2.06010387765538e-006;
    *(C_ref.data() + 2) = 2.06010387765538e-006;
    *(C_ref.data() + 3) = 2.09859544785255e-006;

    sexpat.calculateCovarianceMatrix(x1, x2, C);

    for (gpr::Index_t n = 0; n < C_ref.size(); ++n) {
        EXPECT_LE(fabs(*(C.data() + n) - *(C_ref.data() + n)), threshold)
            << "Value of `C['" << n << "]` is not equal to the expected one.";
    }
}

TEST_F(SexpAtTest, sexpat_cache_roundtrip)
{
    gpr::FieldMatrixd C_uncached, C_cached;

    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.getLengthScaleRef()(0, 0) = 1.00138353271710e+000;
    sexpat.getLengthScaleRef()(0, 1) = 20.5486885227074e-003;
    sexpat.setMagnSigma2(2.09859544785255e-006);
    sexpat.setConfInfo(conf_info);

    // Compute without cache
    sexpat.clearDistanceCache();
    ASSERT_FALSE(sexpat.hasDistanceCache());
    sexpat.calculateCovarianceMatrix(x1, x2, C_uncached);

    // Compute with cache
    sexpat.cacheDistances(x1, x2);
    ASSERT_TRUE(sexpat.hasDistanceCache());
    sexpat.calculateCovarianceMatrix(x1, x2, C_cached);

    // Results must match
    ASSERT_EQ(C_uncached.rows(), C_cached.rows());
    ASSERT_EQ(C_uncached.cols(), C_cached.cols());
    for (Eigen::Index i = 0; i < C_uncached.size(); ++i) {
        EXPECT_NEAR(*(C_cached.data() + i), *(C_uncached.data() + i), 1e-12)
            << "Cached covariance mismatch at element " << i;
    }

    // Clear and verify state
    sexpat.clearDistanceCache();
    ASSERT_FALSE(sexpat.hasDistanceCache());
}

TEST_F(SexpAtTest, sexpat_cache_different_lengthscales)
{
    gpr::FieldMatrixd C1_uncached, C1_cached, C2_uncached, C2_cached;

    sexpat.setConfInfo(conf_info);

    // Cache once with positions
    sexpat.cacheDistances(x1, x2);

    // Compute with lengthscale set 1
    sexpat.getLengthScaleRef().resize(1, 2);
    sexpat.getLengthScaleRef()(0, 0) = 1.0;
    sexpat.getLengthScaleRef()(0, 1) = 0.5;
    sexpat.setMagnSigma2(1.0);
    sexpat.calculateCovarianceMatrix(x1, x2, C1_cached);

    // Compute with lengthscale set 2
    sexpat.getLengthScaleRef()(0, 0) = 0.3;
    sexpat.getLengthScaleRef()(0, 1) = 0.1;
    sexpat.setMagnSigma2(0.5);
    sexpat.calculateCovarianceMatrix(x1, x2, C2_cached);

    // Compare against uncached
    sexpat.clearDistanceCache();

    sexpat.getLengthScaleRef()(0, 0) = 1.0;
    sexpat.getLengthScaleRef()(0, 1) = 0.5;
    sexpat.setMagnSigma2(1.0);
    sexpat.calculateCovarianceMatrix(x1, x2, C1_uncached);

    sexpat.getLengthScaleRef()(0, 0) = 0.3;
    sexpat.getLengthScaleRef()(0, 1) = 0.1;
    sexpat.setMagnSigma2(0.5);
    sexpat.calculateCovarianceMatrix(x1, x2, C2_uncached);

    for (Eigen::Index i = 0; i < C1_uncached.size(); ++i) {
        EXPECT_NEAR(*(C1_cached.data() + i), *(C1_uncached.data() + i), 1e-12)
            << "Lengthscale set 1 mismatch at element " << i;
    }
    for (Eigen::Index i = 0; i < C2_uncached.size(); ++i) {
        EXPECT_NEAR(*(C2_cached.data() + i), *(C2_uncached.data() + i), 1e-12)
            << "Lengthscale set 2 mismatch at element " << i;
    }
}

TEST_F(SexpAtTest, evaluateCrossBlockGeometryKeepsSubEpsilonKernel)
{
    gpr::SexpatCF kernel;
    kernel.getLengthScaleRef().resize(1, 1);
    kernel.setLengthScale(1.0);
    kernel.setMagnSigma2(1.0);

    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setConstant(0);
    conf.atoms_froz_active.type.resize(1, 0);
    conf.atoms_froz_active.positions.resize(1, 0);
    conf.pairtype.resize(1, 1);
    conf.pairtype(0, 0) = 0;
    conf.n_pt = 1;
    kernel.setConfInfo(conf);

    gpr::Coord x_close(1, 6);
    gpr::Coord x_far(1, 6);
    x_close << 0.0, 0.0, 0.0, 0.1, 0.0, 0.0;
    x_far << 0.0, 0.0, 0.0, 20.0, 0.0, 0.0;

    gpr::FieldMatrixIdx dims1(1, 1);
    gpr::FieldMatrixIdx dims2(1, 1);
    dims1.setZero();
    dims2.setZero();

    gpr::SexpatCF::CrossBlockGeometry geometry;
    ASSERT_TRUE(kernel.buildCrossBlockGeometry(x_close, x_far, 0, dims1, dims2,
                                               geometry));

    const Eigen::VectorXd theta = logTheta(1.0, {1.0});
    gpr::FieldMatrixd out;
    ASSERT_TRUE(kernel.evaluateCrossBlockGeometry(geometry, theta, out));
    ASSERT_EQ(out.rows(), 1);
    ASSERT_EQ(out.cols(), 1);
    EXPECT_GT(out(0, 0), 0.0);
    EXPECT_LE(std::abs(out(0, 0)), DBL_EPSILON);
    EXPECT_NE(out(0, 0), 0.0);
}

TEST_F(SexpAtTest, refusedSettersLeaveKernelUnchanged)
{
    const double illegal_lengths[] = {-1.0, 0.0,
                                      std::numeric_limits<double>::quiet_NaN(),
                                      std::numeric_limits<double>::infinity(),
                                      -std::numeric_limits<double>::infinity()};

    for (const auto profile:
         {gpr::GPModelProfile::CHEMGP, gpr::GPModelProfile::GPRD_ZBL}) {
        SCOPED_TRACE(static_cast<int>(profile));
        gpr::SexpatCF cov;
        cov.setModelProfile(profile);
        cov.setMagnSigma2(1.5);
        gpr::PriorBase prior;
        prior.setMu(0.0);
        prior.setS2(1.0);
        prior.setNu(20.0);
        cov.setPriorParametersGaussian(prior);
        cov.setPriorParametersSqrtt(prior);
        ASSERT_EQ(cov.getLengthScaleRef().size(), 0);
        const auto before = snapshotKernel(cov);
        for (const double illegal: illegal_lengths) {
            SCOPED_TRACE(illegal);
            {
                gpr::FieldMatrixd recycled(1, 1);
                recycled(0, 0) = 1.25;
            }
            EXPECT_THROW(cov.setLengthScale(illegal), std::domain_error);
            EXPECT_EQ(cov.getLengthScaleRef().size(), 0);
            expectKernelUnchanged(cov, before);
            expectPriorOraclesThrowDomain(cov, Eigen::Vector2d(0.5, 0.6));
        }
        EXPECT_NO_THROW(cov.setLengthScale(0.8));
        ASSERT_EQ(cov.getLengthScaleRef().size(), 1);
        EXPECT_DOUBLE_EQ(cov.getLengthScaleRef()(0, 0), 0.8);
        expectPriorOraclesFinite(cov, Eigen::Vector2d(0.5, 0.6));

        gpr::SexpatCF sized;
        sized.setModelProfile(profile);
        sized.setMagnSigma2(1.5);
        sized.setPriorParametersGaussian(prior);
        sized.setPriorParametersSqrtt(prior);
        sized.getLengthScaleRef().resize(1, 1);
        sized.setLengthScale(0.8);
        const auto sized_before = snapshotKernel(sized);
        for (const double illegal: illegal_lengths) {
            SCOPED_TRACE(illegal);
            EXPECT_THROW(sized.setLengthScale(illegal), std::domain_error);
            EXPECT_EQ(sized.getLengthScaleRef().size(), 1);
            EXPECT_DOUBLE_EQ(sized.getLengthScaleRef()(0, 0), 0.8);
            expectKernelUnchanged(sized, sized_before);
            expectPriorOraclesFinite(sized, Eigen::Vector2d(0.5, 0.6));
        }
        EXPECT_NO_THROW(sized.setLengthScale(0.8));
        expectPriorOraclesFinite(sized, Eigen::Vector2d(0.5, 0.6));
    }

    {
        gpr::SexpatCF cov;
        cov.setModelProfile(gpr::GPModelProfile::EXTENDED);
        cov.setMagnSigma2(1.5);
        Eigen::VectorXd mu(1);
        mu << 0.1;
        cov.setHierarchicalPrior(mu, 0.5);
        ASSERT_EQ(cov.getLengthScaleRef().size(), 0);
        ASSERT_EQ(cov.priorState().hierarchical_mu_log.size(), 1);
        const auto before = snapshotKernel(cov);
        EXPECT_THROW(cov.setLengthScale(-1.0), std::domain_error);
        EXPECT_EQ(cov.getLengthScaleRef().size(), 0);
        expectKernelUnchanged(cov, before);
        expectPriorOraclesFinite(cov, Eigen::VectorXd());
        EXPECT_NO_THROW(cov.setLengthScale(0.8));
        ASSERT_EQ(cov.getLengthScaleRef().size(), 1);
        EXPECT_DOUBLE_EQ(cov.getLengthScaleRef()(0, 0), 0.8);
        EXPECT_EQ(cov.priorState().hierarchical_mu_log.size(), 2);
        expectPriorOraclesFinite(cov, Eigen::Vector2d(0.0, 1.0));
    }

    {
        gpr::SexpatCF cov;
        cov.setModelProfile(gpr::GPModelProfile::EXTENDED);
        cov.getLengthScaleRef().resize(1, 1);
        cov.setLengthScale(0.8);
        cov.setMagnSigma2(1.5);
        const auto before = snapshotKernel(cov);
        Eigen::VectorXd mu(2);
        mu << std::numeric_limits<double>::quiet_NaN(), 0.2;
        EXPECT_THROW(cov.setHierarchicalPrior(mu, 0.5), std::invalid_argument);
        expectKernelUnchanged(cov, before);
        EXPECT_FALSE(cov.hasHierarchicalPrior());
        EXPECT_THROW(cov.setPcLengthScalePrior(Eigen::VectorXd::Zero(1)),
                     std::invalid_argument);
        expectKernelUnchanged(cov, before);
        EXPECT_FALSE(cov.hasPcLengthScalePrior());
    }
}

TEST_F(SexpAtTest, emptyDirectionCurvatureRejectsIllegalActiveParameters)
{
    const double illegal_lengths[] = {-1.0, 0.0,
                                      std::numeric_limits<double>::quiet_NaN(),
                                      std::numeric_limits<double>::infinity(),
                                      -std::numeric_limits<double>::infinity()};
    const Eigen::VectorXd empty;

    for (const auto profile:
         {gpr::GPModelProfile::CHEMGP, gpr::GPModelProfile::GPRD_ZBL}) {
        gpr::SexpatCF cov;
        cov.setModelProfile(profile);
        cov.getLengthScaleRef().resize(1, 1);
        cov.setLengthScale(1.0);
        cov.setMagnSigma2(1.5);
        gpr::PriorBase prior;
        prior.setMu(0.0);
        prior.setS2(1.0);
        prior.setNu(20.0);
        cov.setPriorParametersGaussian(prior);
        cov.setPriorParametersSqrtt(prior);
        EXPECT_FALSE(cov.hasPcLengthScalePrior());
        for (const double illegal: illegal_lengths) {
            SCOPED_TRACE(illegal);
            *(cov.getLengthScaleRef().data()) = illegal;
            EXPECT_THROW(cov.calculateDirectionalLogPriorCurvature(empty),
                         std::domain_error);
        }
        cov.setLengthScale(1.0);
        cov.setMagnSigma2(0.0);
        EXPECT_THROW(cov.calculateDirectionalLogPriorCurvature(empty),
                     std::domain_error);
    }

    {
        gpr::SexpatCF cov;
        cov.setModelProfile(gpr::GPModelProfile::CHEMGP);
        cov.getLengthScaleRef().resize(1, 1);
        cov.setLengthScale(1.0);
        cov.setMagnSigma2(1.5);
        gpr::PriorBase off;
        off.setMu(0.0);
        off.setS2(0.0);
        off.setNu(20.0);
        cov.setPriorParametersGaussian(off);
        cov.setPriorParametersSqrtt(off);
        Eigen::VectorXd mu(2);
        mu << 0.1, 0.2;
        cov.setHierarchicalPrior(mu, 0.5);
        cov.setHierarchicalAnchorMask(std::vector<char>{1});
        EXPECT_FALSE(cov.hasPcLengthScalePrior());
        for (const double illegal: illegal_lengths) {
            *(cov.getLengthScaleRef().data()) = illegal;
            EXPECT_THROW(cov.calculateDirectionalLogPriorCurvature(empty),
                         std::domain_error);
        }
    }

    {
        gpr::SexpatCF cov;
        cov.setModelProfile(gpr::GPModelProfile::EXTENDED);
        cov.getLengthScaleRef().resize(1, 1);
        cov.setLengthScale(1.0);
        cov.setMagnSigma2(1.5);
        Eigen::VectorXd mu(2);
        mu << 0.1, 0.2;
        cov.setHierarchicalPrior(mu, 0.5);
        EXPECT_FALSE(cov.hasPcLengthScalePrior());
        for (const double illegal: illegal_lengths) {
            *(cov.getLengthScaleRef().data()) = illegal;
            EXPECT_THROW(cov.calculateDirectionalLogPriorCurvature(empty),
                         std::domain_error);
        }
        cov.setLengthScale(0.8);
        const double illegal_magnitudes[] = {
            0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity()};
        for (const double magnitude: illegal_magnitudes) {
            cov.setMagnSigma2(magnitude);
            EXPECT_THROW(cov.calculateDirectionalLogPriorCurvature(empty),
                         std::domain_error);
        }
    }
}

TEST_F(SexpAtTest, restorePriorStateRejectsNonFiniteHierarchicalMu)
{
    gpr::SexpatCF cov;
    cov.setModelProfile(gpr::GPModelProfile::EXTENDED);
    cov.getLengthScaleRef().resize(1, 1);
    cov.setLengthScale(0.8);
    cov.setMagnSigma2(1.5);
    Eigen::VectorXd mu(2);
    mu << 0.1, 0.2;
    cov.setHierarchicalPrior(mu, 0.5);
    const auto before = snapshotKernel(cov);
    expectPriorOraclesFinite(cov, Eigen::Vector2d(0.0, 1.0));

    const double bad[] = {std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::infinity(),
                          -std::numeric_limits<double>::infinity()};
    for (const double entry: bad) {
        for (Eigen::Index slot = 0; slot < 2; ++slot) {
            SCOPED_TRACE(entry);
            SCOPED_TRACE(slot);
            auto state = cov.priorState();
            state.hierarchical_mu_log(slot) = entry;
            EXPECT_THROW(cov.restorePriorState(std::move(state)),
                         std::invalid_argument);
            expectKernelUnchanged(cov, before);
            expectPriorOraclesFinite(cov, Eigen::Vector2d(0.0, 1.0));
        }
    }

    auto mismatched = cov.priorState();
    mismatched.hierarchical_mu_log = Eigen::VectorXd::Constant(1, 0.1);
    EXPECT_THROW(cov.restorePriorState(std::move(mismatched)),
                 std::invalid_argument);
    expectKernelUnchanged(cov, before);

    auto round_trip = cov.priorState();
    EXPECT_NO_THROW(cov.restorePriorState(std::move(round_trip)));
    expectKernelUnchanged(cov, before);
    expectPriorOraclesFinite(cov, Eigen::Vector2d(0.0, 1.0));
}

} /* namespace tests */
} /* namespace gpr */
