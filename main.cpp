/*
 * main.cpp
 *
 *  Created on: 28 May 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include <iostream>

#include "tests/VectorTest.h"
#include "tests/MatrixTest.h"
#include "managers/io/IOManager.h"
#include "structures/Structures.h"

int main(int argc, char **argv) {

    ::testing::InitGoogleTest(&argc, argv);
    int error = RUN_ALL_TESTS();

	return error;
}
