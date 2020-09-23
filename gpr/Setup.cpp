/*
 * Setup.cpp
 *
 *  Created on: 18 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Setup.h"
#include "Enums.h"
#include <iostream>
#include <fstream>
#include <cfloat>
#include <Eigen/Dense>
#include <algorithm>
#include <set>
#include <cstdlib>

namespace gpr {

Setup::Setup() {
    // TODO Auto-generated constructor stub

}

Setup::~Setup() {
    // TODO Auto-generated destructor stub
}

void Setup::CuH2(const Coord& R, const vector3_reg& celldim, Coord& F,
        double& E) {

    std::string con_file_name = "tmp.con";
    std::string forces_file_name = "forces.out";
    std::string energy_file_name = "energy.out";
    std::string energy_xecutable_name = "./mEAMCUH2";
    std::ofstream os;
    std::ifstream is;

    /*
     * THIS BLOCK WRITES PROPER INPUT (.con) FOR THE POTENTIAL
     * note: rueit only works if two H atoms are included and placed at the end
     * of the Cu coordinates
     */
    os.open(con_file_name.c_str(), std::ios::out);
    assert((
            (void)("Output file cannot be opened"), os.is_open()
            ));

    os << "Random Number Seed" << "\n";
    os << "Time" << "\n";

    os << celldim << "\n";

    // FIXME: should not be hard-coded, or there should be a comment
    os << "90.0000000000000000 90.0000000000000000 90.0000000000000000" << "\n";
    os << "0 0" << "\n";

    os << R.getNumPoints() << " " << 0 << " " << 1 << "\n";
    os << 2 << "\n";
    assert((
            (void)("The number of points in vector R is too small"), R.getSize() >= 2
            ));
    os << R.getNumPoints() - 2 << " " << 2 << "\n";
    os << "63.5459999999999994 1.00792999999999999" << "\n";

    os.setf(std::ios::fixed);
    os.precision(14);
    os << "Cu" << "\n";
    os << "Components of Type 1" << "\n";
    for(Index_t n = 0; n < R.getNumPoints() - 2; ++n) {
        os << R.at(0, n) << " " << 0 << " " << n << "\n";
    }

    os << "H" << "\n";
    os << "Components of Type 2" << "\n";
    for(Index_t n = R.getNumPoints() - 2; n < R.getNumPoints(); ++n) {
        os << R.at(0, n) << " " << 0 << " " << n << "\n";
    }

    os.close();

    // Call the executable (compiled from a fortran code)
    // Note, the executable for the energy estimation should be placed in the
    // same folder as the executable for the GPR code.
    std::system(energy_xecutable_name.c_str());

    // Get forces
    is.open(forces_file_name.c_str(), std::ios::in);
    Index_t dummy_id;
    vector3_reg dummy_vec;
    F.resize(R.getNi(), R.getNj());
    for(Index_t n = 0; n < F.getNumPoints(); ++n) {
        is >> dummy_id >> dummy_vec.x >> dummy_vec.y >> dummy_vec.z;
        F.set(0, n, dummy_vec);
    }
    is.close();

    // Get energy
    is.open(energy_file_name.c_str(), std::ios::in);
    is >> E;
    is.close();
}

void Setup::update_conf(const Coord& unfreezed_atoms,
                        const Coord& coord_atom_old,
                        const Field<Index_t>& conf_atom,
                        Coord& coord_atom_new) {

    Index_t counter = 0;

    // FIXME: no need to make deep copy, keeping the allocation pattern should
    // be enough.
    coord_atom_new = coord_atom_old;

    // Note, in the MATLAB version `conf_atom` and `coord_atom_old` are stored
    // in a single matrix with 4 columns
    for(Index_t n = 0; n < conf_atom.getSize(); ++n) {
        if (conf_atom[n] <= DBL_EPSILON) {
            coord_atom_new[3 * n    ] = unfreezed_atoms[3 * counter    ];
            coord_atom_new[3 * n + 1] = unfreezed_atoms[3 * counter + 1];
            coord_atom_new[3 * n + 2] = unfreezed_atoms[3 * counter + 2];
            ++counter;
        }
    }
}

void Setup::ECuH2(const Coord& R, const Coord& conf,
                  const Field<Index_t>& conf_atom, const vector3_reg& box,
                  Field<double>& E, Coord& G) {

    Index_t num_im = R.getNi();
    Index_t dim = R.getNj();
    Coord coord_atom_new;
    Coord G_local;
    double E_local = 0.;

    E.resize(num_im, 1);
    G.resize(num_im, dim);

    for(Index_t n = 0; n < num_im; ++n) {
        update_conf(R, conf, conf_atom, coord_atom_new);

        CuH2(coord_atom_new, box, G_local, E_local);

        E(n, 0) = E_local;

        Index_t counter = 0;
        for(Index_t m = 0; m < conf_atom.getSize(); ++m) {
            if (conf_atom[m] <= DBL_EPSILON) {
                G.set(n, counter++, G_local.at(n, m));
            }
        }
        G *= -1.;

        // FIXME: check if transposition and reshaping is actually needed
//        Gi = reshape(Gi',1,size(Gi,1)*3);
//        G(i,:) = Gi;
    }
}

void Setup::subtract_Elevel(const Coord& R, const Field<double>& E_level,
        const Coord& conf, const Field<Index_t>& conf_atom,
        const vector3_reg& box, Field<double>& E_R, Coord& G_R) {

    E_R.resize(E_level.getNi(), E_level.getNj(), E_level.getNk());
    ECuH2(R, conf, conf_atom, box, E_R, G_R);
    E_R = E_R - E_level;
}

void Setup::force_rot(const Coord& G01, const Coord& orient,
        const double dimer_sep, Coord& F_rot) {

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

void Setup::rot_iter_lbfgs(const Coord& R, const Coord& orient,
        const Coord& G01, const uint8_t potential, const double dimer_sep,
        const double T_anglerot, const double estim_Curv, Rotinfo& rotinfo,
        Coord& orient_new, double& Curv, Coord& R_obs, Field<double>& E_obs,
        Coord& G_obs) {

    Index_t num_lbfgsiter_rot;
    Index_t m = rotinfo.deltaR_mem.getNi();
    Coord F_rot;

    num_lbfgsiter_rot = rotinfo.num_lbfgsiter_rot;

    force_rot(G01, orient, dimer_sep, F_rot);


    if (m > 0) {
        rotinfo.deltaF_mem.resize(rotinfo.deltaF_mem.getNi() + 1, F_rot.getNj(),
                1, false);

        // FIXME: the following will work only if (F_rot.getNi() == 1)!
        for(Index_t i = rotinfo.deltaF_mem.getNi() - 1;
                i < rotinfo.deltaF_mem.getNi(); ++i)
            for(Index_t j = 0; j < rotinfo.deltaF_mem.getNj(); ++j)
                rotinfo.deltaF_mem(i, j) = F_rot(0, j) - rotinfo.F_rot_old(0, j);
    }

    Eigen::VectorXd q(F_rot.getNj());
    Eigen::VectorXd s(F_rot.getNj());
    Eigen::VectorXd y(F_rot.getNj());
    Eigen::VectorXd r(F_rot.getNj());
    Eigen::VectorXd a_mem(m);
    double a, b;
    double rho = 0.;
    double scaling = 0.;

    for(Index_t n = 0; n < q.rows(); ++n)
        q(n) = -F_rot[n];

    a_mem.setZero();
    for(Index_t k = 0; k < m; ++k) {
        for(Index_t j = 0; j < s.rows(); ++j) {
            s(j) = rotinfo.deltaR_mem(m - k - 1, j);
            y(j) = -rotinfo.deltaF_mem(m - k - 1, j);
        }
        rho = 1. / y.dot(s);
        a = rho * s.dot(q);
        a_mem(m - k - 1) = a;
        q = q - a * y;
    }

    if (m > 0) {
        for(Index_t j = 0; j < s.rows(); ++j) {
            s(j) = rotinfo.deltaR_mem(m - 1, j);
            y(j) = -rotinfo.deltaF_mem(m - 1, j);
        }
        scaling = s.dot(y) / y.dot(y);
    } else {
        scaling = 0.01;
    }

    r = q * scaling;

    for(Index_t k = 0; k < m; ++k) {
        for(Index_t j = 0; j < s.rows(); ++j) {
            s(j) = rotinfo.deltaR_mem(k, j);
            y(j) = -rotinfo.deltaF_mem(k, j);
        }
        rho = 1 / y.dot(s);
        b = rho * y.dot(r);
        r = r + s * (a_mem(k) - b);
    }

    Eigen::VectorXd orient_rot(r.rows());
    double tmp = 0.;
    for(Index_t n = 0; n < r.rows(); ++n) {
        tmp += orient[n] * r(n);
    }
    for(Index_t n = 0; n < r.rows(); ++n) {
        orient_rot(n) = r(n) - tmp * orient[n];
    }

    orient_rot /= orient_rot.norm();

    Coord F_rot_oriented;
    F_rot_oriented.resize(1, orient_rot.rows());

    tmp = 0.;
    for(Index_t n = 0; n < orient_rot.rows(); ++n) {
        tmp += F_rot[n] * orient_rot(n);
    }
    for(Index_t n = 0; n < F_rot_oriented.getSize(); ++n) {
        F_rot_oriented[n] = tmp * orient_rot[n];
    }

    Coord dummy_G1;                 // We need these dummy objects only to make
    Coord dummy_orient_rot_new;     // a proper call for the `rotate_dimer` method
    rotate_dimer(R, orient, G01, F_rot_oriented, potential, dimer_sep,
            T_anglerot, estim_Curv, 0, orient_new, dummy_orient_rot_new, Curv,
            dummy_G1, R_obs, E_obs, G_obs);

    if (R_obs.isEmpty()) {
        F_rot.clear();
        rotinfo.deltaR_mem.clear();
        rotinfo.deltaF_mem.clear();
    }
    else {
        rotinfo.deltaR_mem.resize(rotinfo.deltaR_mem.getNi() + 1,
                rotinfo.deltaR_mem.getNj(), 1, false);
        for(Index_t i = rotinfo.deltaR_mem.getNi() - 1;
                i < rotinfo.deltaR_mem.getNi(); ++i)
            for(Index_t j = 0; j < rotinfo.deltaR_mem.getNj(); ++j)
                rotinfo.deltaR_mem(i, j) = orient_new(0, j) - orient(0, j);
        if (m >= num_lbfgsiter_rot) {
            rotinfo.deltaR_mem.deleteSlice(0);
            rotinfo.deltaF_mem.deleteSlice(0);
        }
    }
    rotinfo.F_rot_old = F_rot;
}

void Setup::rotate_dimer(const Coord& R, const Coord& orient, const Coord& G01,
        const Coord& F_rot, const uint8_t potential, const double dimer_sep,
        const double T_anglerot, const double estim_Curv, const double estim_G1,
        Coord& orient_new, Coord& orient_rot_new, double& Curv, Coord& G1,
        Coord& R1_dtheta, Field<double>& E1_dtheta, Coord& G1_dtheta) {

    double F_0 = 0.;
    double C_0 = 0.;
    double dtheta = 0.;

    F_0 = sqrt(F_rot.dot(F_rot));

    for(Index_t n = 0; n < G01.getNj(); ++n) {
        C_0 += (G01(1, n) - G01(0, n)) * orient(0, n);
    }
    C_0 /= dimer_sep;

    dtheta = 0.5 * atan(0.5 * F_0 / fabs(C_0));

    if (dtheta < T_anglerot) {
        orient_new = orient;
        orient_rot_new.Field<double>::set(0.);
        Curv = 0.;
        G1.clear();
        R1_dtheta.clear();
        E1_dtheta.clear();
        G1_dtheta.clear();
    }
    else {
        Coord orient_rot;
        Coord orient_dtheta;
        Coord orient_rot_dtheta;
        Coord F_rot_dtheta;
        double F_dtheta;
        Coord tmp_G;
        double a1;
        double b1;
        double angle_rot;

        orient_rot.resize(F_rot.getNi(), F_rot.getNj());
        R1_dtheta.resize(R.getNi(), R.getNj());

        for(Index_t n = 0; n < orient_rot.getSize(); ++n)
            orient_rot[n] = F_rot[n] / F_0;

        orient_dtheta = orient;
        orient_dtheta *= cos(dtheta);
        orient_dtheta += orient_rot * sin(dtheta);

        orient_rot_dtheta = orient;
        orient_rot_dtheta *= -sin(dtheta);
        orient_rot_dtheta += orient_rot * cos(dtheta);

        R1_dtheta = R;
        R1_dtheta += orient_dtheta * dimer_sep;

        // FIXME: here we should call for `potential_gp`. Something like this
        // should work:
        switch(potential) {
            case POTENTIAL_GP:
//                            [int]      [out]      [out]
//                potential(R1_dtheta, E1_dtheta, G1_dtheta);

                // FIXME: For now, values are hard-coded:
                E1_dtheta.resize(1, 1);
                G1_dtheta.resize(1, 2 * 3);

                E1_dtheta(0, 0) = 268.422097239501e-006;

                G1_dtheta(0, 0) =  21.4263025463240e-003;
                G1_dtheta(0, 1) = -30.4813824740716e-003;
                G1_dtheta(0, 2) =  26.0833530773849e-003;
                G1_dtheta(0, 3) = -16.2806875633080e-003;
                G1_dtheta(0, 4) =  21.0852193621926e-003;
                G1_dtheta(0, 5) = -35.3650094447835e-003;
                break;

            // This case is used to test the "rot_iter_lbfgs" method
            default:
                // FIXME: For now, values are hard-coded:
                E1_dtheta.resize(1, 1);
                G1_dtheta.resize(1, 2 * 3);

                E1_dtheta(0, 0) = 140.981934401792e-006;

                G1_dtheta(0, 0) =  22.0169292639464e-003;
                G1_dtheta(0, 1) = -25.3799869163130e-003;
                G1_dtheta(0, 2) =  20.4383773983493e-003;
                G1_dtheta(0, 3) = -17.5501833843735e-003;
                G1_dtheta(0, 4) =  21.9491835909580e-003;
                G1_dtheta(0, 5) = -28.6553826196841e-003;
                break;
        }

        tmp_G = G01;
        for(Index_t j = 0; j < tmp_G.getNj(); ++j)
            tmp_G(1, j) = G1_dtheta(0, j);

        force_rot(tmp_G, orient_dtheta, dimer_sep, F_rot_dtheta);

        F_dtheta = F_rot_dtheta.dot(orient_rot_dtheta);

        a1 = (F_dtheta - F_0 * cos(2. * dtheta)) / (2. * sin(2. * dtheta));
        b1 = -0.5 * F_0;
        angle_rot = 0.5 * atan(b1 / a1);

        if (angle_rot < 0) angle_rot = M_PI_2 + angle_rot;

        orient_new = orient;
        orient_new *= cos(angle_rot);
        orient_new += orient_rot * sin(angle_rot);
        orient_new /= sqrt(orient_new.dot(orient_new));;

        orient_rot_new = orient;
        orient_rot_new *= -sin(angle_rot);
        orient_rot_new += orient_rot * cos(angle_rot);
        orient_rot_new /= sqrt(orient_rot_new.dot(orient_rot_new));

        if (estim_Curv > 0)
            Curv = C_0 + a1 * (cos(2. * angle_rot) - 1.)
                    + b1 * sin(2. * angle_rot);
        else
            Curv = 0.;

        if (estim_G1 > 0)
        {
            double tmp_1 = sin(dtheta - angle_rot) / sin(dtheta);
            double tmp_2 = sin(angle_rot) / sin(dtheta);
            double tmp_3 = (1 - cos(angle_rot)
                    - sin(angle_rot) * tan(dtheta / 2));

            G1.resize(1, G01.getNj());

            for(Index_t j = 0; j < G1.getNj(); ++j) {
                G1(0, j) = tmp_1 * G01(1, j) + tmp_2 * G1_dtheta(0, j)
                        + tmp_3 * G01(0, j);
            }
        }
        else
            G1.clear();
    }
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
    std::vector<Index_t> to_be_removed(conf_info_inactive.conf_fro.getNi(), 0);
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

                        conf_info.conf_fro.append(conf_info_inactive.conf_fro,
                                                  active_fro_new_i);

                        atomtype_active_fro_new[last_elt] =
                                conf_info_inactive.atomtype_fro[active_fro_new_i];

                        to_be_removed[last_elt] = active_fro_new_i;

                        ++last_elt;

                        // TODO: check if the following is necessary
                        // To be safe:
                        if (last_elt == atomtype_active_fro_new.size())
                            atomtype_active_fro_new.resize(
                                    2 * atomtype_active_fro_new.size());
                    }
                }
            }

            // Remove redundant elements
            for(int n = last_elt - 1; n >= 0; --n) {
                conf_info_inactive.conf_fro.deleteSlice(to_be_removed[n]);
                conf_info_inactive.atomtype_fro.deleteSliceV(to_be_removed[n]);
            }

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

            conf_info_inactive.conf_fro.clear();
            conf_info_inactive.atomtype_fro.clear();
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
}
} /* namespace gpr */
