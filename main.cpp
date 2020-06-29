/*
 * main.cpp
 *
 *  Created on: 28 May 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "tests/VectorTest.h"
#include "tests/MatrixTest.h"
#include "tests/FileManagerTest.h"

#include "gpr/Setup.h"

int main(int argc, char **argv) {

//    int error = 0;

    ::testing::InitGoogleTest(&argc, argv);
    int error = RUN_ALL_TESTS();

	return error;
}
