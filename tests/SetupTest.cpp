/*
 * SetupTest.cpp
 *
 *  Created on: 26 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */
#include <cmath>
#include <limits>
#include "SetupTest.h"

namespace tests {

SetupTest::SetupTest() {
    // TODO Auto-generated constructor stub

}

SetupTest::~SetupTest() {
    // TODO Auto-generated destructor stub
}

TEST_F(SetupTest, ForceRot) {

    gpr::Field<double> G01;
    gpr::Field<double> orient;
    gpr::Field<double> F_rot;
    std::vector<double> F_rot_ref(6);
    double dimer_sep = 0.01;
    double threshold = 1e3 * DBL_EPSILON;   // The reference values in F_rot_ref
                                            // are taken from the Matlab code.
                                            // Due to difference in the precision
                                            // between C++ and Matlab, we are
                                            // scaling the threshold by 1e3.

    G01.resize(2, 6);
    orient.resize(1, 6);

    G01(0, 0) =  0.0222174753484639;
    G01(0, 1) =  -0.0222402530044595;
    G01(0, 2) =  0.0185353722102027;
    G01(0, 3) =  -0.0173837548235882;
    G01(0, 4) =  0.0219137885404279;
    G01(0, 5) =  -0.0258161071576406;
    G01(1, 0) = 0.0214452456338877;
    G01(1, 1) = -0.0331231900862804;
    G01(1, 2) = 0.0283157675762483;
    G01(1, 3) = -0.0158030003032378;
    G01(1, 4) = 0.0208628464314946;
    G01(1, 5) = -0.0383251019392285;

    orient(0, 0) = -0.3810391799989235;
    orient(0, 1) = -0.5114555099749947;
    orient(0, 2) = 0.4411290293765586;
    orient(0, 3) = -0.3595730639399913;
    orient(0, 4) = -0.0734979445112717;
    orient(0, 5) = -0.5137439516964519;

    F_rot_ref = {-1.0732676278061717,
                  0.5286706052417522,
                 -0.5347551668163790,
                 -1.4747003484244667,
                 -0.0266229840558352,
                  0.8465087539411261};

    setup.force_rot(G01, orient, dimer_sep, F_rot);

    for(Index_t n = 0; n < F_rot.getDimensions(); ++n) {
        //
        EXPECT_LE(std::fabs(F_rot(0, n) - F_rot_ref[n]), 1e3 * DBL_EPSILON)
                << "Elements of the matrix are not equal to the expected one.";
    }
}

} /* namespace tests */
