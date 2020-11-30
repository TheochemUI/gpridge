/*
 * GPDimerTest.h
 *
 *  Created on: 24 Sep 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_GPDIMERTEST_H_
#define TESTS_GPDIMERTEST_H_

#include "../../../gpr/auxiliary/GPDimer.h"
#include <gtest/gtest.h>

namespace tests {

class GPDimerTest : public ::testing::Test {
public:
    GPDimerTest();
    virtual ~GPDimerTest();

    gpr::GP_Dimer gp_dimer;

    double threshold;
};

} /* namespace gpr */

#endif /* TESTS_GPDIMERTEST_H_ */
