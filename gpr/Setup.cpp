/*
 * Setup.cpp
 *
 *  Created on: 18 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Setup.h"
#include <iostream>
#include <cfloat>
#include <Eigen/Dense>
#include <algorithm>
#include <set>

namespace gpr {

Setup::Setup() {
    // TODO Auto-generated constructor stub

}

Setup::~Setup() {
    // TODO Auto-generated destructor stub
}

void Setup::CuH2(const double box[3], const double x, double &Gi, double &Ei) {

}

void Setup::update_conf(const Coord& unfreezed_atoms,
                        const Coord& coord_atom_old,
                        const Field<Index_t>& conf_atom,
                        Coord& coord_atom_new) {

    Index_t counter = 0;

    // FIXME: no need to make deep copy, keeping the allocation pattern should
    // be enough.
    coord_atom_new = coord_atom_old;

    for(Index_t n = 0; n < conf_atom.getSize(); ++n) {
        if (conf_atom[n] <= DBL_EPSILON) {
            coord_atom_new[3 * n    ] = unfreezed_atoms[3 * counter    ];
            coord_atom_new[3 * n + 1] = unfreezed_atoms[3 * counter + 1];
            coord_atom_new[3 * n + 2] = unfreezed_atoms[3 * counter + 2];
            ++counter;
        }
    }
}

void Setup::ECuH2(const Coord& R, const Field<double>& conf,
        const double box[3], Field<double>& E, Field<double>& G) {

////    box = {15.3455999999999992, 21.7020000000000017, 100.0000000000000000};
//    Index_t N_T = conf.getSize(0);
//    Index_t num_im = R.getSize(0);
//    Index_t dim = 3;                    // FIXME: in matlab it is variable: 2d or 3d
//
//    E.resize(1, num_im);
//    G.resize(dim, num_im);
//
//    for(Index_t n = 0; n < num_im; ++n) {
//
//    }
}

void Setup::force_rot(const Field<double>& G01, const Field<double>& orient,
        const double dimer_sep, Field<double>& F_rot) {

    Field<double> F1(1, G01.getNj());
    Field<double> F2(1, G01.getNj());
    Field<double> F1_rot(1, G01.getNj());
    Field<double> F2_rot(1, G01.getNj());
    double tmp = 0.;

    F_rot.resize(1, G01.getNj());

    F1 = G01.extract1D(1);
    F1 *= -1.;

    F2 = G01.extract1D(0);
    F2 *= -2.;
    F2 += G01.extract1D(1);

    tmp = 0.;
    for(Index_t n = 0, end = F1.getSize(); n < end; ++n) {
        tmp += F1(0, n) * orient(0, n);
    }
    F1_rot = F1 - orient * tmp;
    F2_rot = F2 - orient * F2.dot(orient);

    F_rot = (F1_rot - F2_rot) / dimer_sep;
}

void Setup::rot_iter_lbfgs(const Field<double>& R, const Field<double>& orient,
        const Field<double>& G01, const double potential,
        const double dimer_sep, const double T_anglerot,
        const bool estim_Curv, Rotinfo &rotinfo, Field<double>& orient_new,
        double &Curv, Field<double>& R_obs, Field<double>& E_obs,
        Field<double>& G_obs) {

//    Field<double> F_rot;
//    Field<double> q;
//    Field<double> a_mem;
//    Field<double> s, y;
//    double scaling = 1.;
//
//    // D = size(R,2);
//    Index_t D = R.getSize(1);
//
//    // F_rot_old = rotinfo.F_rot_old;
//    // TODO: check if this copy is necessary
//    Field<double> F_rot_old = rotinfo.F_rot_old;
//
//    // deltaR_mem = rotinfo.deltaR_mem;
//    // TODO: check if this copy is necessary
//    Field<double> deltaR_mem = rotinfo.deltaR_mem;
//
//    // deltaF_mem = rotinfo.deltaF_mem;
//    // TODO: check if this copy is necessary
//    Field<double> deltaF_mem = rotinfo.deltaF_mem;
//
//    // num_lbfgsiter_rot = rotinfo.num_lbfgsiter_rot;
//    // TODO: check if this copy is necessary
//    Index_t num_lbfgsiter_rot = rotinfo.num_lbfgsiter_rot;
//
//    // m = size(deltaR_mem,1);
//    Index_t m = deltaR_mem.getSize(0);
//
//    // F_rot = force_rot(G01,orient,dimer_sep);
//    force_rot(G01, orient, dimer_sep, F_rot);
//
//    if (m > 0) {
//        // deltaF_mem = [deltaF_mem;F_rot-F_rot_old];
//        // Reduction assignment
//        deltaF_mem.resize(1, deltaF_mem.getDimensions());
//        deltaF_mem = F_rot-F_rot_old;
//    }
//
//    // q = -F_rot';
//    q = F_rot;
//    q *= 1.;
//
//    // a_mem = zeros(m,1);
//    a_mem.resize(m);
//    s.resize(deltaR_mem.getSize(0));
//    y.resize(deltaF_mem.getSize(0));
//
//    for(Index_t k = 0; k < m; ++k) {
//        // s = deltaR_mem(m-k,:)';
//        // TODO: check if 's' should be dynamically resized
//        s = deltaR_mem.extract(m-k);
//
//        // y = -deltaF_mem(m-k,:)';
//        // TODO: check if 'y' should be dynamically resized
//        y = deltaF_mem.extract(m-k);
//        y *= -1.;
//
//        // rho = 1/(y'*s);
//        double tmp = y.multiply1D(s, 0);
//        double rho = 1./tmp;
//
//        // a = rho*s'*q;
//        tmp = s.multiply1D(q, 0);
//        double a = rho * tmp;
//
//        // a_mem(m-k,1) = a;
//        a_mem(0, m-k) = a;
//
//         q = q - y * a;
//    }
//
//    if (m > 0) {
//        // s = deltaR_mem(m,:)';
//        s = deltaR_mem.extract(m);
//
//        // y = -deltaF_mem(m,:)';
//        y = deltaF_mem.extract(m);
//        y *= -1.;
//
//        // scaling = (s'*y)/(y'*y);
//        double tmp1 = s.multiply1D(y, 0);
//        double tmp2 = y.multiply1D(y, 0);
//        scaling = tmp1 / tmp2;
//    }
//    else {
//         scaling = 0.01;
//    }
//
//    //r = scaling*eye(D)*q;
//    // for k = 1:m
//        // s = deltaR_mem(k,:)';
//        // y = -deltaF_mem(k,:)';
//        // rho = 1/(y'*s);
//        // b = rho*y'*r;
//        // r = r + s*(a_mem(k,1)-b);
//    // end
//    // orient_rot = r'-(orient*r)*orient;
//    // orient_rot = orient_rot/sqrt(sum(orient_rot.^2));
//    // F_rot_oriented = (F_rot*orient_rot')*orient_rot;
//    // [orient_new,~,Curv,~,R_obs,E_obs,G_obs] = rotate_dimer(R,orient,G01,F_rot_oriented,potential,dimer_sep,T_anglerot,estim_Curv,0);
//    // if isempty(R_obs)
//        // F_rot = 0;
//        // deltaR_mem = [];
//        // deltaF_mem = [];
//    //else
//        // deltaR_mem = [deltaR_mem;orient_new-orient];
//        // if m >= num_lbfgsiter_rot
//            // deltaR_mem(1,:) = [];
//            // deltaF_mem(1,:) = [];
//        // end
//    // end
//    // rotinfo.F_rot_old = F_rot;
//    // rotinfo.deltaR_mem = deltaR_mem;
//    // rotinfo.deltaF_mem = deltaF_mem;
}

void Setup::set_pairtype_mov(const Field<Index_t>& atomtype_mov, Index_t &n_pt,
            Field<int>& pairtype) {

    Index_t N_mov = atomtype_mov.getSize();
    for(Index_t i = 0; i < N_mov - 1; ++i) {
        Index_t at_i = atomtype_mov(0, i);
        for(Index_t j = i + 1; j < N_mov; ++j) {
            Index_t at_j = atomtype_mov(0, j);
            if (pairtype(at_i, at_j) == EMPTY) {
                ++n_pt;
                pairtype(at_i, at_j) = n_pt;
                pairtype(at_j, at_i) = n_pt;
            }
        }
    }
}

void copyVector3dTo1d(const Coord& vector3d,
        Eigen::VectorXd& vector1d) {

    for(Index_t n = 0; n < vector3d.getSize(); ++n) {
        vector1d(n) = vector3d[n];
    }
}

void copyVector1dTo3d(const Eigen::VectorXd& vector1d,
        Coord& vector3d) {

    for(Index_t n = 0; n < vector3d.getSize(); ++n) {
        vector3d[n] = vector1d(n);
    }
}

void extractSlice(const Coord& vector3d, const Index_t row,
        Eigen::VectorXd& vector1d) {

    for(Index_t n = 0; n < vector1d.rows(); ++n) {
        vector1d(n) = vector3d(row, n);
    }
}

void Setup::trans_iter_lbfgs(const Coord& R, const Coord& orient,
        const Coord& F_R, const double curv, const Field<double>& param_trans,
        TransInfo& transinfo, Coord& R_new, Coord& R_obs, Field<double>& E_obs,
        Field<double>& G_obs) {

    Index_t D = R.getNj();
    double steplength_convex = param_trans(0, 0);
    double max_steplength = param_trans(0, 1);
    Index_t m = transinfo.deltaR_mem.getNi();

    // FIXME: reduce number of duplicated vectors
    Eigen::VectorXd F_trans(F_R.getNj());
    Eigen::VectorXd F_trans_old(F_R.getNj());
    Eigen::VectorXd F_R_copy(F_R.getNj());
    Eigen::VectorXd orient_copy(orient.getNj());

    F_trans.setZero();
    // FIXME: remove this useless copy
    copyVector3dTo1d(F_R, F_R_copy);
    copyVector3dTo1d(transinfo.F_trans_old, F_trans_old);
    copyVector3dTo1d(orient, orient_copy);


    if (curv < 0.) {
        Eigen::VectorXd q(D);
        Eigen::VectorXd a_mem(m);
        Eigen::VectorXd s(D);
        Eigen::VectorXd y(D);
        Eigen::VectorXd r(D);
        Eigen::MatrixXd eye(D, D);
        double rho = 0.;
        double a = 0.;
        double b = 0.;
        double scaling = 0.;
        double steplength = 0.;

        eye.setIdentity();

        F_trans = F_R_copy - orient_copy * (F_R_copy.dot(orient_copy)) * 2.;

        if (m > 0) {
            Eigen::VectorXd tmp_vec = F_trans - F_trans_old;
            transinfo.deltaF_mem.appendVector(tmp_vec);
        }

        q = -F_trans;

        for(Index_t k = 0; k < m; ++k) {
            extractSlice(transinfo.deltaR_mem, m - k - 1, s);
            extractSlice(transinfo.deltaF_mem, m - k - 1, y);
            y *= -1.;
            rho = 1. / y.dot(s);
            a = s.dot(q) * rho;
            a_mem(m - k - 1) = a;
            q = q - y * a;
        }

        if (m > 0) {
            extractSlice(transinfo.deltaR_mem, m - 1, s);
            extractSlice(transinfo.deltaF_mem, m - 1, y);
            y *= -1.;
            scaling = s.dot(y) / y.dot(y);
        }
        else {
            scaling = 0.01;
        }

        // FIXME: remove identity matrix and perform multiplication in-place
        r = scaling * eye * q;

        for(Index_t k = 0; k < m; ++k) {
            extractSlice(transinfo.deltaR_mem, k, s);
            extractSlice(transinfo.deltaF_mem, k, y);
            y *= -1.;
            rho = 1. / y.dot(s);
            b = y.dot(r) * rho;
            r += s * (a_mem(k) - b);
        }

        steplength = r.norm();

        if (steplength > max_steplength) {
            r = r * max_steplength / steplength;
            transinfo.F_trans_old.setZero();
            transinfo.deltaR_mem.setZero();
            transinfo.deltaF_mem.setZero();
        }
        else {
            Eigen::VectorXd tmp(D);
            tmp = -r;
            transinfo.deltaR_mem.appendVector(tmp);
            if (m >= transinfo.num_lbfgsiter_trans) {
                transinfo.deltaR_mem.setZero(0);
                transinfo.deltaF_mem.setZero(0);
            }
            copyVector1dTo3d(F_trans, transinfo.F_trans_old);
        }

//        R_new = R - r;
        Eigen::VectorXd R_copy(D);
        copyVector3dTo1d(R, R_copy);
        R_copy -= r;
        copyVector1dTo3d(R_copy, R_new);
    }
    else {
        Eigen::VectorXd orient_search(D);
        Eigen::VectorXd R_copy(D);

        copyVector3dTo1d(R, R_copy);

        F_trans = -orient_copy * F_R_copy.dot(orient_copy);
        orient_search = F_trans/F_trans.norm();
        R_copy += orient_search * steplength_convex;

        copyVector1dTo3d(R_copy, R_new);

        transinfo.F_trans_old.setZero();
        transinfo.deltaR_mem.setZero();
        transinfo.deltaF_mem.setZero();
    }
    R_obs.setZero();
    E_obs.setZero();
    G_obs.setZero();
}

void Setup::update_active_fro(const Coord& R_new, const Index_t actdist_fro,
        ConfInfo& conf_info, ConfInfo& conf_info_inactive, uint8_t &new_act) {

    std::vector<Index_t> atomtype_active_fro_new(conf_info_inactive.conf_fro.getNi(), 0);
//    std::vector<Index_t> atomtype_fro(conf_info.conf_fro.getNi(), 0);
    Index_t last_elt = 0;

    new_act = 0;

    if (conf_info_inactive.conf_fro.getNi() > 0) {
        if (actdist_fro < UINT_MAX) {
            // Activate inactive frozen atoms within the radius of 'actdist_fro'
            // from some moving atom
            for(Index_t i = 0; i < R_new.getNi(); ++i) {
                for(Index_t n = 0; n < conf_info_inactive.conf_fro.getNi(); ++n) {

                    vector3_reg conf_ifro = conf_info_inactive.conf_fro.at(n, 0);
                    std::vector<double> dist_ifro_i(R_new.getNumPoints());
                    int active_fro_new_i = EMPTY;

                    // Subtract all coordinates
                    for(Index_t m = 0; m < R_new.getNj(); m += 3) {
                        vector3_reg tmp;
                        tmp.x = conf_ifro.x - R_new(i, m    );
                        tmp.y = conf_ifro.y - R_new(i, m + 1);
                        tmp.z = conf_ifro.z - R_new(i, m + 2);
                        dist_ifro_i[m / 3] = tmp.length();
                    }

                    for(Index_t m = 0; m < dist_ifro_i.size(); ++m) {
                        if (dist_ifro_i[m] <= actdist_fro) {
                            active_fro_new_i = n;
                            break;
                        }
                    }

                    if (active_fro_new_i != EMPTY) {
                        new_act = 1;

                        std::cout << "1\n";
                        conf_info.conf_fro.append(conf_info_inactive.conf_fro,
                                                  active_fro_new_i);
                        std::cout << "2\n";
//                        atomtype_fro[last_elt] =
//                                conf_info_inactive.atomtype_fro[active_fro_new_i];
                        atomtype_active_fro_new[last_elt] =
                                conf_info_inactive.atomtype_fro[active_fro_new_i];

                        ++last_elt;

                        // TODO: check if the following is necessary
                        // To be safe:
                        if (last_elt == atomtype_active_fro_new.size())
                            atomtype_active_fro_new.resize(
                                    2 * atomtype_active_fro_new.size());

                        // These lines (rows) should actually be deleted, or
                        // should be marked as deleted.
                        conf_info_inactive.conf_fro.setZero(active_fro_new_i);
                        conf_info_inactive.atomtype_fro[active_fro_new_i] = 0;
                    }
                }
            }

            // Remove redundant elements
//            atomtype_fro.erase(atomtype_fro.begin() + last_elt,
//                               atomtype_fro.end());
//            conf_info.atomtype_fro.resize(1, atomtype_fro.size());
//            conf_info.atomtype_fro = atomtype_fro;

            atomtype_active_fro_new.erase(
                    atomtype_active_fro_new.begin() + last_elt,
                    atomtype_active_fro_new.end());
            conf_info.atomtype_fro.resize(1, atomtype_active_fro_new.size());
            conf_info.atomtype_fro = atomtype_active_fro_new;
        }
        else {
            // Activate all inactive frozen atoms
            new_act = 1;

            conf_info.conf_fro.append(conf_info_inactive.conf_fro);
            conf_info.atomtype_fro.append(conf_info_inactive.atomtype_fro);

            for(Index_t n = 0; n <  atomtype_active_fro_new.size(); ++ n)
                atomtype_active_fro_new[n] = conf_info_inactive.atomtype_fro[n];

            conf_info_inactive.conf_fro.setZero();
            conf_info_inactive.atomtype_fro.setZero();
        }

        // Sort and clean up the `atomtype_active_fro_new` vector from duplicates.
        std::sort(atomtype_active_fro_new.begin(),
                  atomtype_active_fro_new.end());
        auto last_fro = std::unique(atomtype_active_fro_new.begin(),
                                    atomtype_active_fro_new.end());
        atomtype_active_fro_new.erase(last_fro, atomtype_active_fro_new.end());

        if (new_act > 0) {
            // Get unique indices from `conf_info.atomtype_mov`.
            std::set<Index_t> unique_atomtype_mov(
                    conf_info.atomtype_mov.getInternalVector().begin(),
                    conf_info.atomtype_mov.getInternalVector().end());

            for(auto& at_i : unique_atomtype_mov) {
                for(auto& at_j : atomtype_active_fro_new) {
                    if (conf_info.pairtype(at_i, at_j) == EMPTY) {
                        ++conf_info.n_pt;
                        conf_info.pairtype(at_i, at_j) = conf_info.n_pt;
                        conf_info.pairtype(at_j, at_i) = conf_info.n_pt;
                    }
                }
            }
        }
    }

    for(Index_t i = 0; i < conf_info.pairtype.getNi(); ++i) {
        for(Index_t j = 0; j < conf_info.pairtype.getNj(); ++j) {
            std::cout << conf_info.pairtype(i, j) << " ";
        }
        std::cout << "\n";
    }

//    std::cout << "new_act: " << (int)new_act << "\n";
//    std::cout << "conf_info.conf_fro: " << conf_info.conf_fro.getNi() << " "
//            << conf_info.conf_fro.getNj() << "\n";
//    for(Index_t i = 0; i < conf_info.conf_fro.getNi(); ++i) {
//        std::cout << conf_info.conf_fro.at(i, 0) << "\n";
////        3.197000000000000   8.138507000000001   6.975360000000000
////       13.427400000000000   8.138507000000001   6.975360000000000
////        3.197000000000000  11.755500000000000   6.975359000000000
////       13.427400000000000  11.755500000000000   6.975359000000000
////        7.033400000000000   6.330006000000000   5.748722000000000
////        9.590999999999999   6.330006000000000   5.748722000000000
////        4.475800000000000   9.947003000000000   5.748717000000000
////       12.148600000000000   9.947003000000000   5.748717000000000
////        7.033400000000000  13.563997000000001   5.748717000000000
////        9.590999999999999  13.563997000000001   5.748717000000000
////        5.754600000000000   8.138503999999999   4.461176000000000
////        8.312200000000001   8.138503999999999   4.461176000000000
////       10.869800000000000   8.138503999999999   4.461176000000000
////        5.754600000000000  11.755500000000000   4.461172000000000
////        8.312200000000001  11.755500000000000   4.461172000000000
////       10.869800000000000  11.755500000000000   4.461172000000000
////        7.033400000000000   9.946999999999999   3.197000000000000
////        9.590999999999999   9.946999999999999   3.197000000000000
////        5.754600000000000   8.138507000000001   6.975360000000000
////        8.312200000000001   8.138507000000001   6.975360000000000
////       10.869800000000000   8.138507000000001   6.975360000000000
////        5.754600000000000  11.755500000000000   6.975359000000000
////        8.312200000000001  11.755500000000000   6.975359000000000
////       10.869800000000000  11.755500000000000   6.975359000000000
////        7.033400000000000   9.947003000000000   5.748717000000000
////        9.590999999999999   9.947003000000000   5.748717000000000
//    }
//
//    std::cout << "conf_info.atomtype_fro: " << conf_info.atomtype_fro.getNi() << " "
//            << conf_info.atomtype_fro.getNj() << "\n";
//    for(Index_t i = 0; i < conf_info.atomtype_fro.getSize(); ++i) {
//        std::cout << conf_info.atomtype_fro[i] << "\n";
////        All elements should be equal to 1
//    }

    std::cout << "conf_info_inactive.conf_fro: " << conf_info_inactive.conf_fro.getNi() << " "
                << conf_info_inactive.conf_fro.getNj() << "\n";
//    for(Index_t i = 0; i < conf_info_inactive.conf_fro.getNi(); ++i) {
//        for(Index_t j = 0; j < conf_info_inactive.conf_fro.getNj(); ++j) {
//            std::cout << conf_info_inactive.conf_fro(i, j) << " ";
//        }
//        std::cout << "\n";
//    }
//    size(conf_info_inactive.conf_ifro): 190
//    size(conf_info_inactive.conf_ifro): 3
//       0.639400000000000   0.904500000000000   6.975344000000000
//       3.197000000000000   0.904500000000000   6.975344000000000
//       5.754600000000000   0.904500000000000   6.975344000000000
//       8.312200000000001   0.904500000000000   6.975344000000000
//      10.869800000000000   0.904500000000000   6.975344000000000
//      13.427400000000000   0.904500000000000   6.975344000000000
//       0.639400000000000   4.521499000000000   6.975355000000000
//       3.197000000000000   4.521499000000000   6.975355000000000
//       5.754600000000000   4.521499000000000   6.975355000000000
//       8.312200000000001   4.521499000000000   6.975355000000000
//      10.869800000000000   4.521499000000000   6.975355000000000
//      13.427400000000000   4.521499000000000   6.975355000000000
//       0.639400000000000   8.138507000000001   6.975360000000000
//       0.639400000000000  11.755500000000000   6.975359000000000
//       0.639400000000000  15.372493000000000   6.975360000000000
//       3.197000000000000  15.372493000000000   6.975360000000000
//       5.754600000000000  15.372493000000000   6.975360000000000
//       8.312200000000001  15.372493000000000   6.975360000000000
//      10.869800000000000  15.372493000000000   6.975360000000000
//      13.427400000000000  15.372493000000000   6.975360000000000
//       0.639400000000000  18.989501000000001   6.975355000000000
//       3.197000000000000  18.989501000000001   6.975355000000000
//       5.754600000000000  18.989501000000001   6.975355000000000
//       8.312200000000001  18.989501000000001   6.975355000000000
//      10.869800000000000  18.989501000000001   6.975355000000000
//      13.427400000000000  18.989501000000001   6.975355000000000
//       1.918200000000000   2.713002000000000   5.748709000000000
//       4.475800000000000   2.713002000000000   5.748709000000000
//       7.033400000000000   2.713002000000000   5.748709000000000
//       9.590999999999999   2.713002000000000   5.748709000000000
//      12.148600000000000   2.713002000000000   5.748709000000000
//      14.706200000000001   2.713002000000000   5.748709000000000
//       1.918200000000000   6.330006000000000   5.748722000000000
//       4.475800000000000   6.330006000000000   5.748722000000000
//      12.148600000000000   6.330006000000000   5.748722000000000
//      14.706200000000001   6.330006000000000   5.748722000000000
//       1.918200000000000   9.947003000000000   5.748717000000000
//      14.706200000000001   9.947003000000000   5.748717000000000
//       1.918200000000000  13.563997000000001   5.748717000000000
//       4.475800000000000  13.563997000000001   5.748717000000000
//      12.148600000000000  13.563997000000001   5.748717000000000
//      14.706200000000001  13.563997000000001   5.748717000000000
//       1.918200000000000  17.180993999999998   5.748722000000000
//       4.475800000000000  17.180993999999998   5.748722000000000
//       7.033400000000000  17.180993999999998   5.748722000000000
//       9.590999999999999  17.180993999999998   5.748722000000000
//      12.148600000000000  17.180993999999998   5.748722000000000
//      14.706200000000001  17.180993999999998   5.748722000000000
//       1.918200000000000  20.797998000000000   5.748709000000000
//       4.475800000000000  20.797998000000000   5.748709000000000
//       7.033400000000000  20.797998000000000   5.748709000000000
//       9.590999999999999  20.797998000000000   5.748709000000000
//      12.148600000000000  20.797998000000000   5.748709000000000
//      14.706200000000001  20.797998000000000   5.748709000000000
//       0.639400000000000   0.904500000000000   4.461160000000000
//       3.197000000000000   0.904500000000000   4.461160000000000
//       5.754600000000000   0.904500000000000   4.461160000000000
//       8.312200000000001   0.904500000000000   4.461160000000000
//      10.869800000000000   0.904500000000000   4.461160000000000
//      13.427400000000000   0.904500000000000   4.461160000000000
//       0.639400000000000   4.521513000000000   4.461175000000000
//       3.197000000000000   4.521513000000000   4.461175000000000
//       5.754600000000000   4.521513000000000   4.461175000000000
//       8.312200000000001   4.521513000000000   4.461175000000000
//      10.869800000000000   4.521513000000000   4.461175000000000
//      13.427400000000000   4.521513000000000   4.461175000000000
//       0.639400000000000   8.138503999999999   4.461176000000000
//       3.197000000000000   8.138503999999999   4.461176000000000
//      13.427400000000000   8.138503999999999   4.461176000000000
//       0.639400000000000  11.755500000000000   4.461172000000000
//       3.197000000000000  11.755500000000000   4.461172000000000
//      13.427400000000000  11.755500000000000   4.461172000000000
//       0.639400000000000  15.372496000000000   4.461176000000000
//       3.197000000000000  15.372496000000000   4.461176000000000
//       5.754600000000000  15.372496000000000   4.461176000000000
//       8.312200000000001  15.372496000000000   4.461176000000000
//      10.869800000000000  15.372496000000000   4.461176000000000
//      13.427400000000000  15.372496000000000   4.461176000000000
//       0.639400000000000  18.989487000000000   4.461175000000000
//       3.197000000000000  18.989487000000000   4.461175000000000
//       5.754600000000000  18.989487000000000   4.461175000000000
//       8.312200000000001  18.989487000000000   4.461175000000000
//      10.869800000000000  18.989487000000000   4.461175000000000
//      13.427400000000000  18.989487000000000   4.461175000000000
//       1.918200000000000   2.713020000000000   3.197000000000000
//       4.475800000000000   2.713020000000000   3.197000000000000
//       7.033400000000000   2.713020000000000   3.197000000000000
//       9.590999999999999   2.713020000000000   3.197000000000000
//      12.148600000000000   2.713020000000000   3.197000000000000
//      14.706200000000001   2.713020000000000   3.197000000000000
//       1.918200000000000   6.330010000000000   3.197000000000000
//       4.475800000000000   6.330010000000000   3.197000000000000
//       7.033400000000000   6.330010000000000   3.197000000000000
//       9.590999999999999   6.330010000000000   3.197000000000000
//      12.148600000000000   6.330010000000000   3.197000000000000
//      14.706200000000001   6.330010000000000   3.197000000000000
//       1.918200000000000   9.946999999999999   3.197000000000000
//       4.475800000000000   9.946999999999999   3.197000000000000
//      12.148600000000000   9.946999999999999   3.197000000000000
//      14.706200000000001   9.946999999999999   3.197000000000000
//       1.918200000000000  13.564000000000000   3.197000000000000
//       4.475800000000000  13.564000000000000   3.197000000000000
//       7.033400000000000  13.564000000000000   3.197000000000000
//       9.590999999999999  13.564000000000000   3.197000000000000
//      12.148600000000000  13.564000000000000   3.197000000000000
//      14.706200000000001  13.564000000000000   3.197000000000000
//       1.918200000000000  17.180990000000001   3.197000000000000
//       4.475800000000000  17.180990000000001   3.197000000000000
//       7.033400000000000  17.180990000000001   3.197000000000000
//       9.590999999999999  17.180990000000001   3.197000000000000
//      12.148600000000000  17.180990000000001   3.197000000000000
//      14.706200000000001  17.180990000000001   3.197000000000000
//       1.918200000000000  20.797979999999999   3.197000000000000
//       4.475800000000000  20.797979999999999   3.197000000000000
//       7.033400000000000  20.797979999999999   3.197000000000000
//       9.590999999999999  20.797979999999999   3.197000000000000
//      12.148600000000000  20.797979999999999   3.197000000000000
//      14.706200000000001  20.797979999999999   3.197000000000000
//       0.639400000000000   0.904500000000000   1.918200000000000
//       3.197000000000000   0.904500000000000   1.918200000000000
//       5.754600000000000   0.904500000000000   1.918200000000000
//       8.312200000000001   0.904500000000000   1.918200000000000
//      10.869800000000000   0.904500000000000   1.918200000000000
//      13.427400000000000   0.904500000000000   1.918200000000000
//       0.639400000000000   4.521510000000000   1.918200000000000
//       3.197000000000000   4.521510000000000   1.918200000000000
//       5.754600000000000   4.521510000000000   1.918200000000000
//       8.312200000000001   4.521510000000000   1.918200000000000
//      10.869800000000000   4.521510000000000   1.918200000000000
//      13.427400000000000   4.521510000000000   1.918200000000000
//       0.639400000000000   8.138510000000000   1.918200000000000
//       3.197000000000000   8.138510000000000   1.918200000000000
//       5.754600000000000   8.138510000000000   1.918200000000000
//       8.312200000000001   8.138510000000000   1.918200000000000
//      10.869800000000000   8.138510000000000   1.918200000000000
//      13.427400000000000   8.138510000000000   1.918200000000000
//       0.639400000000000  11.755500000000000   1.918200000000000
//       3.197000000000000  11.755500000000000   1.918200000000000
//       5.754600000000000  11.755500000000000   1.918200000000000
//       8.312200000000001  11.755500000000000   1.918200000000000
//      10.869800000000000  11.755500000000000   1.918200000000000
//      13.427400000000000  11.755500000000000   1.918200000000000
//       0.639400000000000  15.372490000000001   1.918200000000000
//       3.197000000000000  15.372490000000001   1.918200000000000
//       5.754600000000000  15.372490000000001   1.918200000000000
//       8.312200000000001  15.372490000000001   1.918200000000000
//      10.869800000000000  15.372490000000001   1.918200000000000
//      13.427400000000000  15.372490000000001   1.918200000000000
//       0.639400000000000  18.989490000000000   1.918200000000000
//       3.197000000000000  18.989490000000000   1.918200000000000
//       5.754600000000000  18.989490000000000   1.918200000000000
//       8.312200000000001  18.989490000000000   1.918200000000000
//      10.869800000000000  18.989490000000000   1.918200000000000
//      13.427400000000000  18.989490000000000   1.918200000000000
//       1.918200000000000   2.713020000000000   0.639400000000000
//       4.475800000000000   2.713020000000000   0.639400000000000
//       7.033400000000000   2.713020000000000   0.639400000000000
//       9.590999999999999   2.713020000000000   0.639400000000000
//      12.148600000000000   2.713020000000000   0.639400000000000
//      14.706200000000001   2.713020000000000   0.639400000000000
//       1.918200000000000   6.330010000000000   0.639400000000000
//       4.475800000000000   6.330010000000000   0.639400000000000
//       7.033400000000000   6.330010000000000   0.639400000000000
//       9.590999999999999   6.330010000000000   0.639400000000000
//      12.148600000000000   6.330010000000000   0.639400000000000
//      14.706200000000001   6.330010000000000   0.639400000000000
//       1.918200000000000   9.946999999999999   0.639400000000000
//       4.475800000000000   9.946999999999999   0.639400000000000
//       7.033400000000000   9.946999999999999   0.639400000000000
//       9.590999999999999   9.946999999999999   0.639400000000000
//      12.148600000000000   9.946999999999999   0.639400000000000
//      14.706200000000001   9.946999999999999   0.639400000000000
//       1.918200000000000  13.564000000000000   0.639400000000000
//       4.475800000000000  13.564000000000000   0.639400000000000
//       7.033400000000000  13.564000000000000   0.639400000000000
//       9.590999999999999  13.564000000000000   0.639400000000000
//      12.148600000000000  13.564000000000000   0.639400000000000
//      14.706200000000001  13.564000000000000   0.639400000000000
//       1.918200000000000  17.180990000000001   0.639400000000000
//       4.475800000000000  17.180990000000001   0.639400000000000
//       7.033400000000000  17.180990000000001   0.639400000000000
//       9.590999999999999  17.180990000000001   0.639400000000000
//      12.148600000000000  17.180990000000001   0.639400000000000
//      14.706200000000001  17.180990000000001   0.639400000000000
//       1.918200000000000  20.797979999999999   0.639400000000000
//       4.475800000000000  20.797979999999999   0.639400000000000
//       7.033400000000000  20.797979999999999   0.639400000000000
//       9.590999999999999  20.797979999999999   0.639400000000000
//      12.148600000000000  20.797979999999999   0.639400000000000
//      14.706200000000001  20.797979999999999   0.639400000000000

    std::cout << "conf_info_inactive.atomtype_fro: " <<
            conf_info_inactive.atomtype_fro.getNi() <<
            " " << conf_info_inactive.atomtype_fro.getNj() << "\n";
//    size(conf_info_inactive.atomtype_ifro): 1
//    size(conf_info_inactive.atomtype_ifro): 190
//    All elements equal to 2.
}
} /* namespace gpr */
