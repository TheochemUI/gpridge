/*
 * GPR.cpp
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "GPR.h"

namespace gpr {

GPR::GPR() {
    // TODO Auto-generated constructor stub

}

GPR::~GPR() {
    // TODO Auto-generated destructor stub
}

void GPR::atomic_GP_dimer() {

    // input data
    Field<double> E_all_init;
    Field<double> R_init;
    Field<double> orient_init;




    Index_t N_obs_init = E_all_init.getNi();
    Index_t obs_initrot = 0;
    Index_t obs_total = 0;
    Index_t num_esmax = 0;
    Index_t num_es1 = 0;
    Index_t num_es2 = 0;
    Index_t D = R_init.getNj();

    // if 'orient_init' is empty, draw random unit vector
//    if (orient_init.isEmpty())
//        orient_init = normrnd(zeros(1,D),ones(1,D));

//    orient_init /= sqrt(sum(orient_init.^2,2));
    orient_init /= orient_init.dot(orient_init);

}

} /* namespace gpr */
