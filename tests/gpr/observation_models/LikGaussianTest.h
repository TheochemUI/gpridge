/*
 * LikGaussianTest.h
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_LIKGAUSSIANTEST_H_
#define TESTS_LIKGAUSSIANTEST_H_

#include "../../../gpr/observation_models/LikGaussian.h"
#include <gtest/gtest.h>

namespace tests {

class LikGaussianTest : public ::testing::Test {
public:
    LikGaussianTest();
    virtual ~LikGaussianTest();

    gpr::LikGaussian lik_gaussian;

    double threshold;   // Epsilon for comparison operators.
};

} /* namespace tests */

#endif /* TESTS_LIKGAUSSIANTEST_H_ */
