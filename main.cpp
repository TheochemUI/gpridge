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
    gpr::Field<double> orient_init, orient_start, conf, R_sp, R;
    std::map<std::string, gpr::Field<double>* > dict;

    dict["orient_init"] = &orient_init;
    dict["orient_start"] = &orient_start;
    dict["R_sp"] = &R_sp;
    dict["R"] = &R;
    dict["conf"] = &conf;

    fm.readDataFile("input/orients_CuH2.dat", dict);
    fm.readDataFile("input/CuH2-idpp8.dat", dict);
    fm.readDataFile("input/MEP_CuH2.dat", dict);

    for(std::pair<std::string, gpr::Field<double>*> elt : dict) {
        std::cout << elt.first << "\n";
        for(size_t n = 0; n < elt.second->getSize(); ++n)
            std::cout << elt.second->operator()(n) << " ";
        std::cout << "\n";
    }

    std::cout << "finished..." << std::endl;
//    ::testing::InitGoogleTest(&argc, argv);
    int error = 0;//RUN_ALL_TESTS();

	return error;
}
