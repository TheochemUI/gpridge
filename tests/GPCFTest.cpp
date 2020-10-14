/*
 * GPCFTest.cpp
 *
 *  Created on: 14 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "GPCFTest.h"
#include <cmath>

namespace tests {

GPCFTest::GPCFTest() {

    threshold = 1e3 * DBL_EPSILON;   // The reference values in F_rot_ref
                                     // are taken from the Matlab code.
                                     // Due to difference in the precision
                                     // between C++ and Matlab, we are
                                     // scaling the threshold by 1e3.
}

GPCFTest::~GPCFTest() {
}

TEST_F(GPCFTest, lp) {

    gpr::PriorParameters parameters;
    double lp;
    double lp_ref = -26.9064625685046e+000;

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);
    gpcf.setMagnSigma2(6.93874748072254e-009);

    gpcf.getLengthScaleRef().resize(1, 2);
    gpcf.setLengthScale(888.953211438594e-006);

    gpcf.sexpat_lp(parameters, parameters, lp);

    EXPECT_LE(fabs(lp - lp_ref), threshold)
            << "Value of `lp` is not equal to the expected one.";
}

TEST_F(GPCFTest, lpg) {

    gpr::PriorParameters parameters;
    gpr::Field<double> lpg;
    double lpg_ref[3] = {499.999996357158e-003,
                         999.999209762188e-003,
                         999.999209762188e-003};

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);
    gpcf.setMagnSigma2(6.93874748072254e-009);

    gpcf.getLengthScaleRef().resize(1, 2);
    gpcf.setLengthScale(888.953211438594e-006);

    gpcf.sexpat_lpg(parameters, parameters, lpg);

    EXPECT_LE(fabs(lpg[0] - lpg_ref[0]), threshold)
            << "Value of `lpg[0]` is not equal to the expected one.";

    EXPECT_LE(fabs(lpg[1] - lpg_ref[1]), threshold)
            << "Value of `lpg[1]` is not equal to the expected one.";

    EXPECT_LE(fabs(lpg[2] - lpg_ref[2]), threshold)
            << "Value of `lpg[2]` is not equal to the expected one.";
}

} /* namespace tests */
