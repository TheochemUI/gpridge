/*
 * AtomicDimerTest.cpp
 *
 *  Created on: 18 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "AtomicDimerTest.h"

namespace tests {

AtomicDimerTest::AtomicDimerTest() {

    threshold = 1e3 * DBL_EPSILON;   // The reference values in F_rot_ref
                                     // are taken from the Matlab code.
                                     // Due to difference in the precision
                                     // between C++ and Matlab, we are
                                     // scaling the threshold by 1e3.
}

AtomicDimerTest::~AtomicDimerTest() {
}

} /* namespace tests */
