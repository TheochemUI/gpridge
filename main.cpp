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

int main(int argc, char **argv) {

    io::FileManager fm;
    gpr::Field<double> orient_init, orient_start;
    std::map<std::string, gpr::Field<double>* > dict;

    dict["orient_init"] = &orient_init;
    dict["orient_start"] = &orient_start;

    fm.readDataFile("input/orients_CuH2.dat", dict);

//    ::testing::InitGoogleTest(&argc, argv);
    int error = 0;//RUN_ALL_TESTS();

	return error;
}
