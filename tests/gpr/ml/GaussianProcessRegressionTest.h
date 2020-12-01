/*
 * GaussianProcessRegressionTest.h
 *
 *  Created on: 16 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_GAUSSIANPROCESSREGRESSIONTEST_H_
#define TESTS_GAUSSIANPROCESSREGRESSIONTEST_H_

#include <gtest/gtest.h>

#include "../../../gpr/ml/GaussianProcessRegression.h"

namespace tests {

class GaussianProcessRegressionTest : public ::testing::Test {
public:
    GaussianProcessRegressionTest();
    virtual ~GaussianProcessRegressionTest();

    gpr::GaussianProcessRegression gpr_model;

    double threshold;  // Epsilon for comparison operators.
};

} /* namespace tests */

#endif /* TESTS_GAUSSIANPROCESSREGRESSIONTEST_H_ */
