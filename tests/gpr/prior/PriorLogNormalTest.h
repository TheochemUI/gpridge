#ifndef TESTS_PRIORLOGNORMALTEST_H_
#define TESTS_PRIORLOGNORMALTEST_H_

#include <gtest/gtest.h>

#include "../../../gpr/prior/PriorLogNormal.h"

namespace gpr {
namespace tests {

class PriorLogNormalTest : public ::testing::Test {
protected:
    PriorLogNormalTest();
    ~PriorLogNormalTest();

    gpr::PriorLogNormal prior;

    double threshold;
};

} /* namespace tests */
} /* namespace gpr */

#endif /* TESTS_PRIORLOGNORMALTEST_H_ */
