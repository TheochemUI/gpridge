/*
 * GPCFTest.h
 *
 *  Created on: 14 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_SEXPATTEST_H_
#define TESTS_SEXPATTEST_H_

#include <gtest/gtest.h>

#include "../../../gpr/covariance_functions/SexpatCF.h"

namespace tests {

class SexpAtTest : public ::testing::Test {
protected:
    SexpAtTest();
    ~SexpAtTest();

    gpr::SexpatCF sexpat;

    double threshold;
};

} /* namespace tests */

#endif /* TESTS_SEXPATTEST_H_ */
