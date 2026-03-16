// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef TESTS_CONSTANTCFTEST_H_
#define TESTS_CONSTANTCFTEST_H_

#include <gtest/gtest.h>

#include "../../../gpr/covariance_functions/ConstantCF.h"

namespace gpr {
namespace tests {

class ConstantCFTest : public ::testing::Test {
protected:
    ConstantCFTest() : threshold(1e3 * DBL_EPSILON) { }

    gpr::ConstantCF cf;
    double threshold;
};

} /* namespace tests */
} /* namespace gpr */

#endif /* TESTS_CONSTANTCFTEST_H_ */
