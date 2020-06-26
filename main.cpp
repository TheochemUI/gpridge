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
//    gpr::Setup setup;
//    gpr::Field<double> G01;
//    gpr::Field<double> orient;
//    gpr::Field<double> F_rot;
//    double dimer_sep = 0.01;
//
//    G01.resize(2, 6);
//    orient.resize(1, 6);
//
//    G01(0, 0) =  0.0222174753484639;
//    G01(0, 1) =  -0.0222402530044595;
//    G01(0, 2) =  0.0185353722102027;
//    G01(0, 3) =  -0.0173837548235882;
//    G01(0, 4) =  0.0219137885404279;
//    G01(0, 5) =  -0.0258161071576406;
//    G01(1, 0) = 0.0214452456338877;
//    G01(1, 1) = -0.0331231900862804;
//    G01(1, 2) = 0.0283157675762483;
//    G01(1, 3) = -0.0158030003032378;
//    G01(1, 4) = 0.0208628464314946;
//    G01(1, 5) = -0.0383251019392285;
//
//    orient(0, 0) = -0.3810391799989235;
//    orient(0, 1) = -0.5114555099749947;
//    orient(0, 2) = 0.4411290293765586;
//    orient(0, 3) = -0.3595730639399913;
//    orient(0, 4) = -0.0734979445112717;
//    orient(0, 5) = -0.5137439516964519;
//
////    F_rot: -1.0732676278061717
////    F_rot: 0.5286706052417522
////    F_rot: -0.5347551668163790
////    F_rot: -1.4747003484244667
////    F_rot: -0.0266229840558352
////    F_rot: 0.8465087539411261
//
//    for(Index_t n = 0; n < G01.getDimensions(); ++n) {
//        for(Index_t m = 0; m < G01.getSize(n); ++m) {
////            G01(n, m) = n + m;
//            std::cout << G01(n, m) << " ";
//        }
//        std::cout << "\n";
//    }
//
//    for(Index_t n = 0; n < orient.getDimensions(); ++n) {
//        for(Index_t m = 0; m < orient.getSize(n); ++m) {
////            orient(n, m) = n + m;
//            std::cout << orient(n, m) << " ";
//        }
//        std::cout << "\n";
//    }
//    std::cout << "\n";
//
//    setup.force_rot(G01, orient, dimer_sep, F_rot);

    ::testing::InitGoogleTest(&argc, argv);
    int error = RUN_ALL_TESTS();

	return error;
}
