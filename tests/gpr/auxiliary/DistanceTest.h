/*
 * DistanceTest.h
 *
 *  Created on: 30 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_DISTANCETEST_H_
#define TESTS_DISTANCETEST_H_

#include "../../../gpr/auxiliary/Distance.h"
#include <gtest/gtest.h>

namespace tests {

class DistanceTest : public ::testing::Test {
public:
    DistanceTest();
    virtual ~DistanceTest();

    gpr::Distance distance;

    double threshold;   // Epsilon for comparison operators.
};

} /* namespace tests */

#endif /* TESTS_DISTANCETEST_H_ */
