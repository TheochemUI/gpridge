/*
 * GPCFTest.h
 *
 *  Created on: 14 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_GPCFTEST_H_
#define TESTS_GPCFTEST_H_

#include <gtest/gtest.h>

#include "../gpr/GPCF.h"

namespace tests {

class GPCFTest : public ::testing::Test {
protected:
    GPCFTest();
    ~GPCFTest();

    gpr::GPCF gpcf;

    double threshold;
};

} /* namespace tests */

#endif /* TESTS_GPCFTEST_H_ */
