/*
 * main.cpp
 *
 *  Created on: 28 May 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include <gtest/gtest.h>

#include "gpr/AtomicDimer.h"
#include "gpr/covariance_functions/ConstantCF.h"
#include "gpr/covariance_functions/SexpatCF.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "managers/io/FileManager.h"

// void setUpProblem()
//{
//    typedef gpr::Field<double> FieldDbl;
//
//    io::FileManager fm;
//    std::map<std::string, gpr::Coord*> dict;
//
//    FieldDbl dist_sp;
//    gpr::Coord R_all_init;  // no initial data points
//    FieldDbl E_all_init;    // no initial data
//    gpr::Coord G_all_init;  // no initial data
//    gpr::Coord orient_init, orient_start;
//
//    // Read input file
//    dict["orient_init"] = &orient_init;
//    dict["orient_start"] = &orient_start;
//    fm.readDataFile("input/orients_CuH2.dat", dict);
//
//    dist_sp.resize(4);
//
//    dist_sp[0] = 0.02;
//    dist_sp[1] = 0.30;
//    dist_sp[2] = 1.00;
//    dist_sp[3] = 3.00;
//
//    // Define the initial middle point of the dimer
////    R_init = R_sp + dist_sp(i_dist) * orient_start(i_run,:);
//}

int main(int argc, char **argv)
{
    int error = 0;

    ::testing::InitGoogleTest(&argc, argv);
    error = RUN_ALL_TESTS();
    //
    //    // Declare main objects
    //    atmd::AtomicDimer atomic_dimer;
    //
    //    // Set up the problem
    //    // Define (default) properties of the internal algorithms
    //    // TODO: just make a separate class to initialize everything
    ////    atomic_dimer.setUpDefault();
    //
    //
    //    // Execute the dimer method with GPR
    //    atomic_dimer.execute();

    return error;
}
