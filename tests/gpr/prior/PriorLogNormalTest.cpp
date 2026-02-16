#include "PriorLogNormalTest.h"

#include <cmath>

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

} /* namespace tests */
} /* namespace gpr */
