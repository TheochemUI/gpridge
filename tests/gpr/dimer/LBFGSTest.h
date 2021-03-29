/*
 * LBFGSTest.h
 *
 *  Created on: 30 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_LBFGSTEST_H_
#define TESTS_LBFGSTEST_H_

#include <gtest/gtest.h>

#include "../../../gpr/dimer/LBFGS.h"

namespace gpr {
namespace tests {

class LBFGSTest : public ::testing::Test {
public:
    LBFGSTest();
    virtual ~LBFGSTest();

    dimer::LBFGS dimer;

    double threshold;
};

} /* namespace tests */
} /* namespace gpr */

#endif /* TESTS_LBFGSTEST_H_ */
