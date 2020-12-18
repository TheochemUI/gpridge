//
//  AtomicDimerInit.cpp
//  gpr_dimer
//
//  Created by Maxim Masterov on 16/12/2020.
//

#include "AtomicDimer.h"
#include "Enums.h"

namespace atmd {

void AtomicDimer::initialize(const Parameters& parameters,
                             const Observation& init_observations,
                             const Observation& init_middle_point,
                             const gpr::Coord& init_orientation,
                             const ConfInfo& init_conf_info,
                             const AtomsConfiguration& init_atom_config)
{
    if (parameters.method_rot.value == "LBFGS_alg")
        method_rot = LBFGS_alg;
    if (parameters.method_trans.value == "LBFGS_alg")
        method_trans = LBFGS_alg;
    
    stop_citeria_dimer.force = parameters.T_dimer.value;
    stop_citeria_dimer.angle_rotation = parameters.T_anglerot_init.value;
    
    stop_citeria_gpr.angle_rotation = parameters.T_anglerot_gp.value;
    divisor_stop_criteria_gpr = parameters.divisor_T_dimer_gp.value;
    
    max_iter_init_rot.outer = parameters.num_iter_initrot.value;
    max_iter_init_rot.inner = parameters.num_iter.value;
    
    max_iter_new_pairs.outer = parameters.num_bigiter.value;
    max_iter_new_pairs.inner = parameters.num_iter.value;
    
    max_iter_relax_rot.outer = 1;
    max_iter_relax_rot.inner = parameters.num_iter_rot_gp.value;
    
    if (parameters.islarge_num_iter.value == 1)
        assume_many_iterations = true;
    else
        assume_many_iterations = false;
    
    dimer_sep = parameters.dimer_sep.value;
    ratio_at_limit = parameters.ratio_at_limit.value;
    actdist_fro = parameters.actdist_fro.value;
    
    // ====================================================================== //
    // ====================================================================== //
    gpr::Coord atoms_coords;
    gpr::Field<Index_t> freezed_atoms;
    cell_dimensions.set(parameters.cell_dimensions.value[0],
                        parameters.cell_dimensions.value[1],
                        parameters.cell_dimensions.value[2]);

    orient_init = init_orientation;
    
    middle_point_init = init_middle_point;
//    middle_point = init_middle_point;
    all_obs = init_observations;
    
//    gpr::Field<double> E_all_init;
//    gpr::Field<double> E_zero_level;


//    Rotinfo rot_info;
//    TransInfo trans_info;
//    Index_t num_bigiter_initparam;
    conf_info.atomtype_fro = init_conf_info.atomtype_fro;
    conf_info.atomtype_mov = init_conf_info.atomtype_mov;
    conf_info.conf_fro = init_conf_info.conf_fro;
    conf_info.pairtype = init_conf_info.pairtype;
    conf_info.n_pt = init_conf_info.n_pt;
    
    gpr_model->initialize(parameters, conf_info);
    
    atom_config = init_atom_config;
}

}
