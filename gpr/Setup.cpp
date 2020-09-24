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


} /* namespace gpr */
