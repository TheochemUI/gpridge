/*
 * SetupTest.h
 *
 *  Created on: 26 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_SETUPTEST_H_
#define TESTS_SETUPTEST_H_

#include "../../../gpr/auxiliary/Setup.h"
#include <gtest/gtest.h>

namespace tests {

class SetupTest : public ::testing::Test {
protected:
    SetupTest();
    virtual ~SetupTest();

    gpr::Setup setup;

    double threshold;
};

} /* namespace tests */

#endif /* TESTS_SETUPTEST_H_ */
