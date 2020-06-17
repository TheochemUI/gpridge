/*
 * FileManagerTest.cpp
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "FileManagerTest.h"
#include <cmath>

namespace tests {

FileManagerTest::FileManagerTest() {
    // TODO Auto-generated constructor stub

}

FileManagerTest::~FileManagerTest() {
    // TODO Auto-generated destructor stub
}

TEST_F(FileManagerTest, ReadInputFile) {

    Parameters parameters;

    io_manager.readInputFile("tests/input_test.txt", parameters);

    EXPECT_EQ(parameters.i_dist.value, 1)
            << "Parameter 'i_dist' from the input file was not read correctly.";

    EXPECT_LE(std::fabs(parameters.dist_sp.value[0] - 0.02), DBL_EPSILON)
            << "Parameter 'dist_sp[0]' from the input file was not read correctly.";
    EXPECT_LE(std::fabs(parameters.dist_sp.value[1] - 0.3), DBL_EPSILON)
            << "Parameter 'dist_sp[1]' from the input file was not read correctly.";
    EXPECT_LE(std::fabs(parameters.dist_sp.value[2] - 1.), DBL_EPSILON)
            << "Parameter 'dist_sp[2]' from the input file was not read correctly.";
    EXPECT_LE(std::fabs(parameters.dist_sp.value[3] - 3.), DBL_EPSILON)
            << "Parameter 'dist_sp[3]' from the input file was not read correctly.";

    EXPECT_EQ(parameters.method_rot.value, "@rot_iter_lbfgs")
            << "Parameter 'method_rot' from the input file was not read correctly.";

    EXPECT_LE(std::fabs(parameters.ratio_at_limit.value - 0.666666666666667), DBL_EPSILON)
            << "Parameter 'ratio_at_limit' from the input file was not read correctly.";

    EXPECT_EQ(parameters.num_bigiter.value, 300)
            << "Parameter 'num_bigiter' from the input file was not read correctly.";
}

} /* namespace tests */
