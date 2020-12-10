/*
 * GPDimerTest.h
 *
 *  Created on: 24 Sep 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_GPDIMERTEST_H_
#define TESTS_GPDIMERTEST_H_

#include <gtest/gtest.h>

#include "../../../gpr/auxiliary/ProblemSetUp.h"

namespace tests {

class ProblemSetUpTest : public ::testing::Test {
public:
    ProblemSetUpTest();
    virtual ~ProblemSetUpTest();

    aux::ProblemSetUp setup;

    double threshold;
};

}  // namespace tests

#endif /* TESTS_GPDIMERTEST_H_ */
