/*
 * SetupTest.h
 *
 *  Created on: 26 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_SETUPTEST_H_
#define TESTS_SETUPTEST_H_

#include <gtest/gtest.h>

#include "../../../gpr/auxiliary/Setup.h"

namespace tests {

class SetupTest : public ::testing::Test {
protected:
    SetupTest();
    virtual ~SetupTest();

    atmd::Setup setup;

    double threshold;
};

} /* namespace tests */

#endif /* TESTS_SETUPTEST_H_ */
