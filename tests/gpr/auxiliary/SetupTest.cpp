/*
 * SetupTest.cpp
 *
 *  Created on: 26 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "SetupTest.h"

#include <cmath>
#include <limits>

#include "../../../gpr/Enums.h"
namespace tests {

SetupTest::SetupTest()
{
    threshold = 1e3 * DBL_EPSILON;  // The reference values in F_rot_ref
                                    // are taken from the Matlab code.
                                    // Due to difference in the precision
                                    // between C++ and Matlab, we are
                                    // scaling the threshold by 1e3.
}

SetupTest::~SetupTest() { }



} /* namespace tests */
