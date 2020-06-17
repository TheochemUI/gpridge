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

    EXPECT_EQ(parameters.a.second, 4)
            << "Parameter 'a' from the input file was not read correctly.";

    EXPECT_LE(std::fabs(parameters.b.second - 5.9), DBL_EPSILON)
            << "Parameter 'b' from the input file was not read correctly.";

    EXPECT_EQ(parameters.str.second, "fwk23ka")
            << "Parameter 'str' from the input file was not read correctly.";
}

} /* namespace tests */
