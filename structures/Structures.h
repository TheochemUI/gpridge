/*
 * Structures.h
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef STRUCTURES_STRUCTURES_H_
#define STRUCTURES_STRUCTURES_H_

#include <string>

template <typename T>
struct Pair {
    std::string key;
    T value;
};

/**
 * \brief Structure of the input parameters.
 * All input parameters are pairs of string names and values.
 */
struct Parameters {
//    std::pair<std::string, int> a = {"a", 0};
//    std::pair<std::string, double> b = {"b", 0.0};
//    std::pair<std::string, std::string> str = {"str", ""};

    Pair<int> i_dist = {"i_dist", 0};
    Pair<int> i_run = {"i_run", 0};
    Pair<double[4]> dist_sp = {"dist_sp", {0., 0., 0., 0.}};
    Pair<int> actdist_fro = {"actdist_fro", 05};
    Pair<double> dimer_sep = {"dimer_sep", 0.};
    Pair<std::string> method_rot = {"method_rot", "none"};
    Pair<std::string> method_trans = {"method_trans", "none"};
    Pair<double[2]> param_trans = {"param_trans", {0., 0.}};
    Pair<int> eval_image1 = {"eval_image1", 0};
    Pair<double> T_dimer = {"T_dimer", 0.};
    Pair<int> initrot_nogp = {"initrot_nogp", 0};
    Pair<double> T_anglerot_init = {"T_anglerot_init", 0.};
    Pair<int> num_iter_initrot = {"num_iter_initrot", 0};
    Pair<int> inittrans_nogp = {"inittrans_nogp", 0};
    Pair<double> T_anglerot_gp = {"T_anglerot_gp", 0.};
    Pair<int> num_iter_rot_gp = {"num_iter_rot_gp", 0};
    Pair<int> divisor_T_dimer_gp = {"divisor_T_dimer_gp", 0};
    Pair<double> disp_max = {"disp_max", 0.};
    Pair<double> ratio_at_limit = {"ratio_at_limit",  0.};
    Pair<int> num_bigiter = {"num_bigiter", 0};
    Pair<int> num_iter = {"num_iter", 0};
    Pair<int> islarge_num_iter = {"islarge_num_iter", 0};
    Pair<std::string> load_file = {"load_file", "none"};
    Pair<std::string> save_file = {"save_file", "none"};

    void print() {
        std::cout << i_dist.key << " : "
                  << i_dist.value << "\n";
        std::cout << i_run.key << " : "
                  << i_run.value << "\n";
        std::cout << dist_sp.key << " : "
                  << dist_sp.value[0] << " " << dist_sp.value[1] << " "
                  << dist_sp.value[2] << " " << dist_sp.value[3] <<"\n";
        std::cout << actdist_fro.key << " : "
                  << actdist_fro.value << "\n";
        std::cout << dimer_sep.key << " : "
                  << dimer_sep.value << "\n";
        std::cout << method_rot.key << " : "
                  << method_rot.value << "\n";
        std::cout << method_trans.key << " : "
                  << method_trans.value << "\n";
        std::cout << param_trans.key << " : "
                  << param_trans.value[0] << " "
                  << param_trans.value[1] << "\n";
        std::cout << eval_image1.key << " : "
                  << eval_image1.value << "\n";
        std::cout << T_dimer.key << " : "
                  << T_dimer.value << "\n";
        std::cout << initrot_nogp.key << " : "
                  << initrot_nogp.value << "\n";
        std::cout << T_anglerot_init.key << " : "
                  << T_anglerot_init.value << "\n";
        std::cout << num_iter_initrot.key << " : "
                  << num_iter_initrot.value << "\n";
        std::cout << inittrans_nogp.key << " : "
                  << inittrans_nogp.value << "\n";
        std::cout << T_anglerot_gp.key << " : "
                  << T_anglerot_gp.value << "\n";
        std::cout << num_iter_rot_gp.key << " : "
                  << num_iter_rot_gp.value << "\n";
        std::cout << divisor_T_dimer_gp.key << " : "
                  << divisor_T_dimer_gp.value << "\n";
        std::cout << disp_max.key << " : "
                  << disp_max.value << "\n";
        std::cout << ratio_at_limit.key << " : "
                  << ratio_at_limit.value << "\n";
        std::cout << num_bigiter.key << " : "
                  << num_bigiter.value << "\n";
        std::cout << num_iter.key << " : "
                  << num_iter.value << "\n";
        std::cout << islarge_num_iter.key << " : "
                  << islarge_num_iter.value << "\n";
        std::cout << load_file.key << " : "
                  << load_file.value << "\n";
        std::cout << save_file.key << " : "
                  << save_file.value << "\n";

    }
};



#endif /* STRUCTURES_STRUCTURES_H_ */
