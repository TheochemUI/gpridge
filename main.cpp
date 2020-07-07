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
#include "data_types/Coord.h"

int main(int argc, char **argv) {

    int error = 0;

//    gpr::Setup setup;
//    gpr::Field<vector3_reg> R;
//    gpr::Field<vector3_reg> orient;
//    gpr::Field<vector3_reg> F_R;
//    double curv;
//    gpr::Field<double> param_trans;
//    TransInfo transinfo;
//    gpr::Field<vector3_reg> R_new;
//    gpr::Field<vector3_reg> R_obs;
//    gpr::Field<double> E_obs;
//    gpr::Field<double> G_obs;
//
//    R.resize(1, 2);
//    orient.resize(1, 2);
//    F_R.resize(1, 2);
//    param_trans.resize(1, 2);
//
//    R(0, 0) = {8.982373164830571, 9.937230835772036, 7.894416323850492};
//    R(0, 1) = {7.652483227274959, 9.955905494573976, 7.877879589983660};
//
//    orient(0, 0) = {0.674209164106805, -0.015721652096098, -0.241678582683019};
//    orient(0, 1) = {-0.651989341530986,  0.009523947859848, -0.248204529187634};
//
//    F_R(0, 0) = {-0.022255576421754,  0.022244565120691, -0.018536264447507};
//    F_R(0, 1) = {0.017372873124579, -0.021912014696419,  0.025816289869667};
//
//    curv = -5.161456501890921;
//
//    param_trans(0, 0) = 0.1;
//    param_trans(0, 1) = 0.1;
//
//    setup.trans_iter_lbfgs(R, orient, F_R, curv, param_trans, transinfo, R_new,
//            R_obs, E_obs, G_obs);

//    ==============================
//    ==============================
//    ==============================
//    size(R): 1
//    size(R): 6
//       {8.982373164830571, 9.937230835772036, 7.894416323850492, 7.652483227274959, 9.955905494573976, 7.877879589983660};
//
//
//    size(orient): 1
//    size(orient): 6
//       , -0.651989341530986,  0.009523947859848, -0.248204529187634
//
//
//    size(F_R): 1
//    size(F_R): 6
//      ,
//
//
//    size(Curv): 1
//    size(Curv): 1
//      -5.161456501890921
//
//
//    size(param_trans): 1
//    size(param_trans): 2
//       0.100000000000000   0.100000000000000
//
//
//    size(D): 1
//    size(D): 1
//         6
//
//
//    size(F_trans_old): 1
//    size(F_trans_old): 1
//         0
//
//
//    size(deltaR_mem): 0
//    size(deltaR_mem): 0
//
//    size(deltaF_mem): 0
//    size(deltaF_mem): 0
//
//    size(num_lbfgsiter_trans): 1
//    size(num_lbfgsiter_trans): 1
//         6
//
//
//    size(steplength_convex): 1
//    size(steplength_convex): 1
//       0.100000000000000
//
//
//    size(max_steplength): 1
//    size(max_steplength): 1
//       0.100000000000000
//
//
//    size(m): 1
//    size(m): 1
//         0
//

    ::testing::InitGoogleTest(&argc, argv);
    error = RUN_ALL_TESTS();

	return error;
}
