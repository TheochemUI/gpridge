/*
 * GradientTest.h
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_GRADIENTTEST_H_
#define TESTS_GRADIENTTEST_H_

#include "../../../gpr/auxiliary/Gradient.h"
#include <gtest/gtest.h>

namespace tests {

class GradientTest : public ::testing::Test {
public:
    GradientTest();
    virtual ~GradientTest();

    gpr::Gradient gradient;

    double threshold;
};

} /* namespace tests */

#endif /* TESTS_GRADIENTTEST_H_ */
