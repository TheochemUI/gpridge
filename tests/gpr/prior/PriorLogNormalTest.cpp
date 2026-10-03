#include "PriorLogNormalTest.h"

#include <cmath>
#include <limits>

namespace gpr {
namespace tests {

PriorLogNormalTest::PriorLogNormalTest()
{
    threshold = 1e3 * DBL_EPSILON;
}

PriorLogNormalTest::~PriorLogNormalTest() { }

TEST_F(PriorLogNormalTest, lp)
{
    gpr::FieldMatrixd x;
    double lp = 0.;
    double lp_ref = -2.46287706640934534e+000;

    x.resize(1, 2);

    prior.setMu(0.);
    prior.setS2(1.);

    x(0, 0) = 1.0;
    x(0, 1) = 1.648721270700128194;  // exp(0.5)

    lp = prior.calculateLogPrior(x);

    EXPECT_LE(fabs(lp - lp_ref), threshold)
        << "Value of `lp` is not equal to the expected one.";
}

TEST_F(PriorLogNormalTest, lpg)
{
    gpr::FieldMatrixd x;
    gpr::FieldMatrixd lpg;
    double lpg_ref[2] = {-1.000000000000000000e+000,
                         -9.097959895689501364e-001};

    x.resize(1, 2);

    prior.setMu(0.);
    prior.setS2(1.);

    x(0, 0) = 1.0;
    x(0, 1) = 1.648721270700128194;  // exp(0.5)

    lpg = prior.calculateLogPriorGradient(x);

    EXPECT_LE(fabs(*(lpg.data() + 0) - lpg_ref[0]), threshold)
        << "Value of `lpg[0]` is not equal to the expected one.";
    EXPECT_LE(fabs(*(lpg.data() + 1) - lpg_ref[1]), threshold)
        << "Value of `lpg[1]` is not equal to the expected one.";
}

// log p(x) = -0.5*log(2*pi*s2) - log(x) - (log(x) - mu)^2 / (2*s2)
// d/dx log p(x) = -(1 + (log(x) - mu) / s2) / x
TEST_F(PriorLogNormalTest, matches_header_formula)
{
    const double mu = 0.25;
    const double s2 = 1.7;
    prior.setMu(mu);
    prior.setS2(s2);

    const double samples[] = {1.0e-8,
                              0.3,
                              1.0,
                              std::exp(0.5),
                              1.0e6,
                              1.0e300,
                              std::numeric_limits<double>::max()};
    for (double x: samples) {
        gpr::FieldMatrixd point(1, 1);
        point(0, 0) = x;
        const double log_x = std::log(x);
        const double lp_ref = -0.5 * std::log(2.0 * M_PI * s2) - log_x -
                              (log_x - mu) * (log_x - mu) / (2.0 * s2);
        const double lp = prior.calculateLogPrior(point);
        EXPECT_TRUE(std::isfinite(lp)) << "huge positive amplitude x=" << x;
        const double lp_scale = std::max(1.0, std::fabs(lp_ref));
        EXPECT_LE(std::fabs(lp - lp_ref) / lp_scale, 1e-12) << "x=" << x;

        const double grad_ref = -(1.0 + (log_x - mu) / s2) / x;
        const gpr::FieldMatrixd grad = prior.calculateLogPriorGradient(point);
        EXPECT_TRUE(std::isfinite(grad(0, 0))) << "x=" << x;
        const double scale = std::max(1.0, std::fabs(grad_ref));
        EXPECT_LE(std::fabs(grad(0, 0) - grad_ref) / scale, 1e-12) << "x=" << x;
    }
}

TEST_F(PriorLogNormalTest, rejects_non_positive_amplitude)
{
    prior.setMu(0.0);
    prior.setS2(1.0);
    for (double x: {0.0, -1.0, -1.0e300}) {
        gpr::FieldMatrixd point(1, 1);
        point(0, 0) = x;
        EXPECT_FALSE(std::isfinite(prior.calculateLogPrior(point)))
            << "x=" << x;
        const gpr::FieldMatrixd grad = prior.calculateLogPriorGradient(point);
        EXPECT_FALSE(std::isfinite(grad(0, 0))) << "x=" << x;
    }
}

} /* namespace tests */
} /* namespace gpr */
