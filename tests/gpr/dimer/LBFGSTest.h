/*
 * LBFGSTest.h
 *
 *  Created on: 30 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_LBFGSTEST_H_
#define TESTS_LBFGSTEST_H_

#include "../../../gpr/dimer/LBFGS.h"
#include <gtest/gtest.h>

namespace tests {

class LBFGSTest : public ::testing::Test {
public:
    LBFGSTest();
    virtual ~LBFGSTest();

    gpr::LBFGS dimer;

    double threshold;
};

} /* namespace gpr */

#endif /* TESTS_LBFGSTEST_H_ */
