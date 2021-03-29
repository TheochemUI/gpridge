/*
 * LBFGS.cpp
 *
 *  Created on: 30 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "LBFGS.h"

#include "../Enums.h"

namespace dimer {

LBFGS::LBFGS() { }

LBFGS::~LBFGS() { }

void LBFGS::copyVector3dTo1d(const gpr::Coord& vector3d, Eigen::VectorXd& vector1d)
{
//#ifndef NDEBUG
//    assertMsg(vector1d.rows() != 0, "Error! Eigen vector is not allocated!");
//#endif
    vector1d.resize(vector3d.getSize());
    
    for (Index_t n = 0; n < vector3d.getSize(); ++n) {
        vector1d(n) = vector3d[n];
    }
}

void LBFGS::copyVector1dTo3d(const Eigen::VectorXd& vector1d, gpr::Coord& vector3d)
{
//#ifndef NDEBUG
//    assertMsg(vector3d.getSize() != 0, "Error! gpr::Coord vector is not allocated!");
//#endif
    vector3d.resize(1, (Index_t)vector1d.rows());
    
    for (Index_t n = 0; n < vector3d.getSize(); ++n) {
        vector3d[n] = vector1d(n);
    }
}

void LBFGS::extractSlice(const gpr::Coord& vector3d, const Index_t row,
                         Eigen::VectorXd& vector1d)
{
//#ifndef NDEBUG
//    assertMsg(vector1d.rows() != 0, "Error! Eigen vector is not allocated!");
//#endif
    
    for (Index_t n = 0; n < vector1d.rows(); ++n) {
        vector1d(n) = vector3d(row, n);
    }
}

void LBFGS::translateDimer(const gpr::Coord& R, const gpr::Coord& orient,
                           const gpr::Coord& F_R, const double curv,
                           const TransitionParameters& param_trans,
                           TransInfo& transinfo, gpr::Coord& R_new)
{
    Index_t D = R.getNumCols();
    Index_t m = transinfo.deltaR_mem.getNumRows();

    // FIXME: reduce number of duplicated vectors
    Eigen::VectorXd F_trans(F_R.getNumCols());
    Eigen::VectorXd F_trans_old(F_R.getNumCols());
    Eigen::VectorXd F_R_copy(F_R.getNumCols());
    Eigen::VectorXd orient_copy(orient.getNumCols());

    F_trans.setZero();
    // FIXME: remove this useless copy
    copyVector3dTo1d(F_R, F_R_copy);
    copyVector3dTo1d(transinfo.F_trans_old, F_trans_old);
    copyVector3dTo1d(orient, orient_copy);

    R_new.clear();
    
    if (curv < 0.) {
        Eigen::VectorXd q(D);
        Eigen::VectorXd a_mem(m);
        Eigen::VectorXd s(D);
        Eigen::VectorXd y(D);
        Eigen::VectorXd r(D);
        EigenMatrix eye(D, D);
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

        for (Index_t k = 0; k < m; ++k) {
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
        } else {
            scaling = 0.01;
        }

        // FIXME: remove identity matrix and perform multiplication in-place
        r = scaling * eye * q;

        for (Index_t k = 0; k < m; ++k) {
            extractSlice(transinfo.deltaR_mem, k, s);
            extractSlice(transinfo.deltaF_mem, k, y);
            y *= -1.;
            rho = 1. / y.dot(s);
            b = y.dot(r) * rho;
            r += s * (a_mem(k) - b);
        }

        steplength = r.norm();

        if (steplength > param_trans.max_step_length) {
            r = r * param_trans.max_step_length / steplength;
            transinfo.F_trans_old.setZero();
            transinfo.deltaR_mem.clear();
            transinfo.deltaF_mem.clear();
        } else {
            Eigen::VectorXd tmp(D);
            tmp = -r;
            transinfo.deltaR_mem.appendVector(tmp);
            if (m >= transinfo.num_lbfgsiter_trans) {
                transinfo.deltaR_mem.deleteSlice(0);
                transinfo.deltaF_mem.deleteSlice(0);
            }
            copyVector1dTo3d(F_trans, transinfo.F_trans_old);
        }

        //        R_new = R - r;
        Eigen::VectorXd R_copy(D);
        copyVector3dTo1d(R, R_copy);
        R_copy -= r;
        copyVector1dTo3d(R_copy, R_new);
    } else {
        Eigen::VectorXd orient_search(D);
        Eigen::VectorXd R_copy(D);

        copyVector3dTo1d(R, R_copy);

        F_trans = -orient_copy * F_R_copy.dot(orient_copy);
        orient_search = F_trans / F_trans.norm();
        R_copy += orient_search * param_trans.step_length;

        copyVector1dTo3d(R_copy, R_new);

        transinfo.F_trans_old.setZero();
        transinfo.deltaR_mem.clear();
        transinfo.deltaF_mem.clear();
    }
}

void LBFGS::rotateDimer(const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
                        const uint8_t potential, const double dimer_sep,
                        const double T_anglerot, const double estim_Curv,
                        const Observation& all_obs,
                        gpr::GaussianProcessRegression* gpr_model,
                        Rotinfo& rotinfo, gpr::Coord& orient_new, double& Curv,
                        Observation& observation)
{
    Index_t num_lbfgsiter_rot = rotinfo.num_lbfgsiter_rot;
    Index_t m = rotinfo.deltaR_mem.getNumRows();
    gpr::Coord F_rot;

    rotateForce(G01, orient, dimer_sep, F_rot);

    if (m > 0) {
        rotinfo.deltaF_mem.resize(rotinfo.deltaF_mem.getNumRows() + 1, F_rot.getNumCols(),
                                  false);

        // FIXME: the following will work only if (F_rot.getNi() == 1)!
        for (Index_t i = rotinfo.deltaF_mem.getNumRows() - 1;
             i < rotinfo.deltaF_mem.getNumRows(); ++i)
            for (Index_t j = 0; j < rotinfo.deltaF_mem.getNumCols(); ++j)
                rotinfo.deltaF_mem(i, j) =
                    F_rot(0, j) - rotinfo.F_rot_old(0, j);
    }

    Eigen::VectorXd q(F_rot.getNumCols());
    Eigen::VectorXd s(F_rot.getNumCols());
    Eigen::VectorXd y(F_rot.getNumCols());
    Eigen::VectorXd r(F_rot.getNumCols());
    Eigen::VectorXd a_mem(m);
    double a, b;
    double rho = 0.;
    double scaling = 0.;

    for (Index_t n = 0; n < q.rows(); ++n)
        q(n) = -F_rot[n];

    a_mem.setZero();
    for (Index_t k = 0; k < m; ++k) {
        for (Index_t j = 0; j < s.rows(); ++j) {
            s(j) = rotinfo.deltaR_mem(m - k - 1, j);
            y(j) = -rotinfo.deltaF_mem(m - k - 1, j);
        }
        rho = 1. / y.dot(s);
        a = rho * s.dot(q);
        a_mem(m - k - 1) = a;
        q = q - a * y;
    }

    if (m > 0) {
        for (Index_t j = 0; j < s.rows(); ++j) {
            s(j) = rotinfo.deltaR_mem(m - 1, j);
            y(j) = -rotinfo.deltaF_mem(m - 1, j);
        }
        scaling = s.dot(y) / y.dot(y);
    } else {
        scaling = 0.01;
    }
    
    r = q * scaling;

    for (Index_t k = 0; k < m; ++k) {
        for (Index_t j = 0; j < s.rows(); ++j) {
            s(j) = rotinfo.deltaR_mem(k, j);
            y(j) = -rotinfo.deltaF_mem(k, j);
        }
        rho = 1 / y.dot(s);
        b = rho * y.dot(r);
        r = r + s * (a_mem(k) - b);
    }

    Eigen::VectorXd orient_rot(r.rows());
    double tmp = 0.;
    for (Index_t n = 0; n < r.rows(); ++n) {
        tmp += orient[n] * r(n);
    }
    for (Index_t n = 0; n < r.rows(); ++n) {
        orient_rot(n) = r(n) - tmp * orient[n];
    }

    orient_rot /= orient_rot.norm();

    gpr::Coord F_rot_oriented;
    F_rot_oriented.resize(1, (Index_t)orient_rot.rows());

    tmp = 0.;
    for (Index_t n = 0; n < orient_rot.rows(); ++n) {
        tmp += F_rot[n] * orient_rot(n);
    }
    for (Index_t n = 0; n < F_rot_oriented.getSize(); ++n) {
        F_rot_oriented[n] = tmp * orient_rot[n];
    }

    gpr::Coord dummy_G1;              // We need these dummy objects only to make
    gpr::Coord dummy_orient_rot_new;  // a proper call for the `rotate_dimer` method
    rotateDimer_low(R, orient, G01, F_rot_oriented, potential, dimer_sep,
                    T_anglerot, estim_Curv, 0, all_obs, gpr_model, orient_new,
                    dummy_orient_rot_new, Curv, dummy_G1, observation);
    
    if (observation.R.isEmpty()) {
        F_rot.clear();
        rotinfo.deltaR_mem.clear();
        rotinfo.deltaF_mem.clear();
    } else {
        if (!rotinfo.deltaR_mem.isEmpty()) {
            rotinfo.deltaR_mem.resize(rotinfo.deltaR_mem.getNumRows() + 1,
                                      rotinfo.deltaR_mem.getNumCols(), false);
            for (Index_t i = rotinfo.deltaR_mem.getNumRows() - 1;
                 i < rotinfo.deltaR_mem.getNumRows(); ++i)
                for (Index_t j = 0; j < rotinfo.deltaR_mem.getNumCols(); ++j)
                    rotinfo.deltaR_mem(i, j) = orient_new(0, j) - orient(0, j);
        }
        else {
            rotinfo.deltaR_mem = orient_new - orient;
        }
        if (m >= num_lbfgsiter_rot) {
            rotinfo.deltaR_mem.deleteSlice(0);
            rotinfo.deltaF_mem.deleteSlice(0);
        }
    }
    rotinfo.F_rot_old = F_rot;
}

void LBFGS::rotateDimer_low(const gpr::Coord& R, const gpr::Coord& orient,
                            const gpr::Coord& G01, const gpr::Coord& F_rot,
                            const uint8_t potential, const double dimer_sep,
                            const double T_anglerot, const double estim_Curv,
                            const double estim_G1,
                            const Observation& all_obs,
                            gpr::GaussianProcessRegression* gpr_model,
                            gpr::Coord& orient_new,
                            gpr::Coord& orient_rot_new, double& Curv, gpr::Coord& G1,
                            Observation& dtheta_obs)
{
    io::ErrorManager err;
    double F_0 = 0.;
    double C_0 = 0.;
    double dtheta = 0.;

    F_0 = sqrt(F_rot.dot(F_rot));

    for (Index_t n = 0; n < G01.getNumCols(); ++n) {
        C_0 += (G01(1, n) - G01(0, n)) * orient(0, n);
    }
    C_0 /= dimer_sep;

    dtheta = 0.5 * atan(0.5 * F_0 / fabs(C_0));

    if (dtheta < T_anglerot) {
        orient_new = orient;
        orient_rot_new.gpr::Field<double>::set(0.);
        Curv = 0.;
        G1.clear();
        dtheta_obs.R.clear();
        dtheta_obs.E.clear();
        dtheta_obs.G.clear();
    } else {
        gpr::Coord orient_rot;
        gpr::Coord orient_dtheta;
        gpr::Coord orient_rot_dtheta;
        gpr::Coord F_rot_dtheta;
        double F_dtheta;
        gpr::Coord tmp_G;
        double a1;
        double b1;
        double angle_rot;

        orient_rot.resize(F_rot.getNumRows(), F_rot.getNumCols());
        dtheta_obs.R.resize(R.getNumRows(), R.getNumCols());

        for (Index_t n = 0; n < orient_rot.getSize(); ++n)
            orient_rot[n] = F_rot[n] / F_0;

        orient_dtheta = orient;
        orient_dtheta *= cos(dtheta);
        orient_dtheta += orient_rot * sin(dtheta);

        orient_rot_dtheta = orient;
        orient_rot_dtheta *= -sin(dtheta);
        orient_rot_dtheta += orient_rot * cos(dtheta);

        dtheta_obs.R = R;
        dtheta_obs.R += orient_dtheta * dimer_sep;

        // FIXME: here we should call for `potential_gp`. Something like this
        // should work:
        switch (potential) {
            case POTENTIAL_GP:
                gpr_model->calculatePotential(dtheta_obs);
                break;

            case POTENTIAL_TEST1:
                dtheta_obs.E.resize(1, 1);
                dtheta_obs.G.resize(1, 2 * 3);

                dtheta_obs.E(0, 0) = 140.981934401792e-006;

                dtheta_obs.G(0, 0) = 22.0169292639464e-003;
                dtheta_obs.G(0, 1) = -25.3799869163130e-003;
                dtheta_obs.G(0, 2) = 20.4383773983493e-003;
                dtheta_obs.G(0, 3) = -17.5501833843735e-003;
                dtheta_obs.G(0, 4) = 21.9491835909580e-003;
                dtheta_obs.G(0, 5) = -28.6553826196841e-003;
                    
                break;
                
            case POTENTIAL_TEST2:
                dtheta_obs.E.resize(1, 1);
                dtheta_obs.G.resize(1, 2 * 3);

                dtheta_obs.E(0, 0) = 268.422097239501e-006;

                dtheta_obs.G(0, 0) = 21.4263025463240e-003;
                dtheta_obs.G(0, 1) = -30.4813824740716e-003;
                dtheta_obs.G(0, 2) = 26.0833530773849e-003;
                dtheta_obs.G(0, 3) = -16.2806875633080e-003;
                dtheta_obs.G(0, 4) = 21.0852193621926e-003;
                dtheta_obs.G(0, 5) = -35.3650094447835e-003;
                    
                break;
                
            // This case is used to test the "rot_iter_lbfgs" method
            default:
                err << "Error! The type of the potential is unknown!";
                
                break;
        }

        tmp_G = G01;
        for (Index_t j = 0; j < tmp_G.getNumCols(); ++j)
            tmp_G(1, j) = dtheta_obs.G(0, j);

        rotateForce(tmp_G, orient_dtheta, dimer_sep, F_rot_dtheta);

        F_dtheta = F_rot_dtheta.dot(orient_rot_dtheta);

        a1 = (F_dtheta - F_0 * cos(2. * dtheta)) / (2. * sin(2. * dtheta));
        b1 = -0.5 * F_0;
        angle_rot = 0.5 * atan(b1 / a1);

        if (angle_rot < 0) angle_rot = M_PI_2 + angle_rot;

        orient_new = orient;
        orient_new *= cos(angle_rot);
        orient_new += orient_rot * sin(angle_rot);
        orient_new /= sqrt(orient_new.dot(orient_new));

        orient_rot_new = orient;
        orient_rot_new *= -sin(angle_rot);
        orient_rot_new += orient_rot * cos(angle_rot);
        orient_rot_new /= sqrt(orient_rot_new.dot(orient_rot_new));

        if (estim_Curv > 0)
            Curv = C_0 + a1 * (cos(2. * angle_rot) - 1.) +
                   b1 * sin(2. * angle_rot);
        else
            Curv = 0.;

        if (estim_G1 > 0) {
            // Eq. 19 from "Minimum mode saddle point searches using Gaussian
            // process regression with inverse-distance covariance function",
            // Olli-Pekka Koistinen, Vilhjalmur Asgeirsson, Aki Vehtari,
            // Hannes Jonsson
            double tmp_1 = sin(dtheta - angle_rot) / sin(dtheta);
            double tmp_2 = sin(angle_rot) / sin(dtheta);
            double tmp_3 =
                (1 - cos(angle_rot) - sin(angle_rot) * tan(dtheta / 2));

            G1.resize(1, G01.getNumCols());

            for (Index_t j = 0; j < G1.getNumCols(); ++j) {
                G1(0, j) = tmp_1 * G01(1, j) + tmp_2 * dtheta_obs.G(0, j) +
                           tmp_3 * G01(0, j);
            }
        } else
            G1.clear();
    }
}

void LBFGS::rotateForce(const gpr::Coord& G01, const gpr::Coord& orient,
                        const double dimer_sep, gpr::Coord& F_rot)
{
    gpr::Field<double> F1(1, G01.getNumCols());
    gpr::Field<double> F2(1, G01.getNumCols());
    gpr::Field<double> F1_rot(1, G01.getNumCols());
    gpr::Field<double> F2_rot(1, G01.getNumCols());
//    double tmp = 0.;

    F_rot.resize(1, G01.getNumCols());

    F1 = G01.extract1D(1);
    F1 *= -1.;

    F2 = G01.extract1D(0);
    F2 *= -2.;
    F2 += G01.extract1D(1);

//    tmp = 0.;
//    for (Index_t n = 0, end = F1.getSize(); n < end; ++n) {
//        tmp += F1(0, n) * orient(0, n);
//    }
//    F1_rot = F1 - orient * tmp;
    F1_rot = F1 - orient * F1.dot(orient);
    F2_rot = F2 - orient * F2.dot(orient);

    F_rot = (F1_rot - F2_rot) / dimer_sep;
}

} /* namespace gpr */
