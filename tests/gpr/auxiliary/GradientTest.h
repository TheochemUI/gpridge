/*
 * GradientTest.h
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_GRADIENTTEST_H_
#define TESTS_GRADIENTTEST_H_

#include <gtest/gtest.h>

#include "../../../gpr/auxiliary/Gradient.h"

namespace tests {

class GradientTest : public ::testing::Test {
public:
    GradientTest();
    virtual ~GradientTest();

    aux::Gradient gradient;

    double threshold;
};

} /* namespace tests */

#endif /* TESTS_GRADIENTTEST_H_ */
