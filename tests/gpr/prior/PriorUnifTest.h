// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef TESTS_PRIORUNIFTEST_H_
#define TESTS_PRIORUNIFTEST_H_

#include <gtest/gtest.h>

#include "../../../gpr/prior/PriorUnif.h"

namespace gpr {
namespace tests {

class PriorUnifTest : public ::testing::Test {
protected:
    PriorUnifTest() : threshold(1e3 * DBL_EPSILON) { }

    gpr::PriorUnif prior;
    double threshold;
};

} /* namespace tests */
} /* namespace gpr */

#endif /* TESTS_PRIORUNIFTEST_H_ */
