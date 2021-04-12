/*
 * LBFGS.cpp
 *
 *  Created on: 30 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Dimer.h"

#include "../optimization/LBFGS.h"
#include "../../managers/io/ErrorManager.h"

namespace dimer {

Dimer::Dimer() { }

Dimer::~Dimer() { }

void Dimer::translate(const gpr::Coord& R, const gpr::Coord& orient,
                           const gpr::Coord& F, const double curv,
                           const gpr::TransitionParameters& param_trans,
                           gpr::LBFGSInfo& transinfo, gpr::Coord& R_new)
{
    R_new.clear();
    R_new = R;

    if (curv < 0.) {
        translateDimerForNegCurv(orient, F, param_trans, transinfo, R_new);
    } else {
        translateDimerForPosCurv(orient, F, param_trans, transinfo, R_new);
    }
}

void Dimer::translateDimerForNegCurv(const gpr::Coord& orient,
                                     const gpr::Coord& F,
                                     const gpr::TransitionParameters& param_trans,
                                     gpr::LBFGSInfo& transinfo, gpr::Coord& R)
{
    gpr::Index_t m = transinfo.deltaOrient.getNumCols();
    gpr::Coord F_trans;
    gpr::optim::LBFGS lbfgs;
    Eigen::VectorXd r;

    translateForce(F, orient, F_trans);

    if (m > 0) {
        transinfo.deltaF.append(F_trans - transinfo.F_old);
    }

    lbfgs.execute(F_trans, transinfo, r);

    updateLBFGSInfoStructTrans(param_trans, F_trans, r, transinfo);

    gpr::Coord r_copy;
    r_copy = r;
    R = R - r_copy;
}

void Dimer::translateDimerForPosCurv(const gpr::Coord& orient,
                                     const gpr::Coord& F,
                                     const gpr::TransitionParameters& param_trans,
                                     gpr::LBFGSInfo& transinfo, gpr::Coord& R)
{
    gpr::Coord F_trans;
    gpr::Coord orient_search;

    F_trans.resize(1, R.getNumCols());
    F_trans.setZero();

    F_trans = orient * F.dot(orient);
    F_trans *= -1.;
    orient_search = F_trans / F_trans.norm();
    R = R + orient_search * param_trans.step_length;

    transinfo.F_old.setZero();
    transinfo.deltaOrient.clear();
    transinfo.deltaF.clear();
}

void Dimer::rotate(const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
                        const uint8_t potential, const double dimer_sep,
                        const double T_anglerot, const bool estim_Curv,
                        const gpr::Observation& all_obs,
                        gpr::GaussianProcessRegression* gpr_model,
                        gpr::LBFGSInfo& rotinfo, gpr::Coord& orient_new, double& Curv,
                        gpr::Observation& observation)
{
    gpr::Index_t m = rotinfo.deltaOrient.getNumRows();
    gpr::Coord F_rot;
    gpr::optim::LBFGS lbfgs;
    Eigen::VectorXd r;
    
    rotateForce(G01, orient, dimer_sep, F_rot);

    if (m > 0) {
        rotinfo.deltaF.append(F_rot - rotinfo.F_old);
    }
    
    lbfgs.execute(F_rot, rotinfo, r);

    optimizeRotationAngle(R, orient, G01, potential, dimer_sep, T_anglerot,
                          estim_Curv, false, r, F_rot, gpr_model, orient_new, Curv,
                          observation);

    updateLBFGSInfoStructRot(observation, orient, orient_new, F_rot, rotinfo);
}

void Dimer::updateLBFGSInfoStructRot(const gpr::Observation& observation,
                                 const gpr::Coord& orient,
                                 const gpr::Coord& orient_new,
                                 gpr::Coord& F_rot,
                                 gpr::LBFGSInfo& rotinfo)
{
    gpr::Index_t m = rotinfo.deltaOrient.getNumRows();
    gpr::Index_t num_lbfgsiter_rot = rotinfo.num_lbfgs_iter;

    if (observation.R.isEmpty()) {
        rotinfo.deltaOrient.clear();
        rotinfo.deltaF.clear();
    } else {
        rotinfo.deltaOrient.append(orient_new - orient);
        if (m >= num_lbfgsiter_rot) {
            rotinfo.deltaOrient.deleteRow(0);
            rotinfo.deltaF.deleteRow(0);
        }
    }

    rotinfo.F_old = F_rot;
}

void Dimer::updateLBFGSInfoStructTrans(const gpr::TransitionParameters& param_trans,
                                const gpr::Coord& F_trans,
                                Eigen::VectorXd r,
                                gpr::LBFGSInfo& transinfo)
{
    gpr::Index_t m = transinfo.deltaOrient.getNumRows();
    double steplength = r.norm();

    if (steplength > param_trans.max_step_length) {
        r = r * param_trans.max_step_length / steplength;
        transinfo.F_old.setZero();
        transinfo.deltaOrient.clear();
        transinfo.deltaF.clear();
    } else {
        Eigen::VectorXd tmp(F_trans.getNumCols());
        tmp = -r;
        transinfo.deltaOrient.appendVector(tmp);
        if (m >= transinfo.num_lbfgs_iter) {
            transinfo.deltaOrient.deleteRow(0);
            transinfo.deltaF.deleteRow(0);
        }
        transinfo.F_old = F_trans;
    }
}

void Dimer::optimizeRotationAngle(const gpr::Coord& R, const gpr::Coord& orient,
                                const gpr::Coord& G01,
                                const uint8_t potential, const double dimer_sep,
                                const double T_anglerot, const bool estim_Curv,
                                const bool estim_G1,
                                const Eigen::VectorXd& r,
                                const gpr::Coord& F_rot,
                                gpr::GaussianProcessRegression* gpr_model,
                                gpr::Coord& orient_new,
                                double& Curv,
                                gpr::Observation& dtheta_obs)
{
    gpr::Coord F_rot_oriented;
    gpr::Coord dummy_G1;              // We need these dummy objects only to make
    gpr::Coord dummy_orient_rot_new;  // a proper call for the `rotate_dimer` method
    Eigen::VectorXd orient_rot(r.rows());
    gpr::Coord orient_rot_new;
    gpr::Coord G1;

    gpr::io::ErrorManager err;
    double F_0 = 0.;
    double C_0 = 0.;
    double dtheta = 0.;
    double tmp = 0.;

    // //////////////////////// //
    // //////////////////////// //
    for (gpr::Index_t n = 0; n < r.rows(); ++n) {
        tmp += orient[n] * r(n);
    }
    for (gpr::Index_t n = 0; n < r.rows(); ++n) {
        orient_rot(n) = r(n) - tmp * orient[n];
    }

    orient_rot /= orient_rot.norm();
    F_rot_oriented.resize(1, (gpr::Index_t)orient_rot.rows());

    tmp = 0.;
    for (gpr::Index_t n = 0; n < orient_rot.rows(); ++n) {
        tmp += F_rot[n] * orient_rot(n);
    }
    for (gpr::Index_t n = 0; n < F_rot_oriented.getSize(); ++n) {
        F_rot_oriented[n] = tmp * orient_rot[n];
    }
    // //////////////////////// //
    // //////////////////////// //
    
    F_0 = sqrt(F_rot_oriented.dot(F_rot_oriented));

    C_0 = calculateCurvature(dimer_sep, G01, orient);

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

        orient_rot.resize(F_rot_oriented.getNumRows(), F_rot_oriented.getNumCols());
        dtheta_obs.R.resize(R.getNumRows(), R.getNumCols());

        for (gpr::Index_t n = 0; n < orient_rot.getSize(); ++n)
            orient_rot[n] = F_rot_oriented[n] / F_0;

        orient_dtheta = orient;
        orient_dtheta *= cos(dtheta);
        orient_dtheta += orient_rot * sin(dtheta);

        orient_rot_dtheta = orient;
        orient_rot_dtheta *= -sin(dtheta);
        orient_rot_dtheta += orient_rot * cos(dtheta);

        dtheta_obs.R = R;
        dtheta_obs.R += orient_dtheta * dimer_sep;

        calculatePotential(potential, gpr_model, dtheta_obs);

        tmp_G = G01;
        for (gpr::Index_t j = 0; j < tmp_G.getNumCols(); ++j)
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

        if (estim_Curv)
            Curv = C_0 + a1 * (cos(2. * angle_rot) - 1.) +
                   b1 * sin(2. * angle_rot);
        else
            Curv = 0.;

        if (estim_G1) {
            // Eq. 19 from "Minimum mode saddle point searches using Gaussian
            // process regression with inverse-distance covariance function",
            // Olli-Pekka Koistinen, Vilhjalmur Asgeirsson, Aki Vehtari,
            // Hannes Jonsson
            double tmp_1 = sin(dtheta - angle_rot) / sin(dtheta);
            double tmp_2 = sin(angle_rot) / sin(dtheta);
            double tmp_3 = (1. - cos(angle_rot)
                            - sin(angle_rot) * tan(dtheta * 0.5));

            G1.resize(1, G01.getNumCols());

            for (gpr::Index_t j = 0; j < G1.getNumCols(); ++j) {
                G1(0, j) = tmp_1 * G01(1, j) + tmp_2 * dtheta_obs.G(0, j) +
                           tmp_3 * G01(0, j);
            }
        } else
            G1.clear();
    }
}

void Dimer::rotateForce(const gpr::Coord& G01, const gpr::Coord& orient,
                        const double dimer_sep, gpr::Coord& F_rot)
{
    gpr::Index_t D = G01.getNumCols();
    gpr::Field<double> F1(1, D);
    gpr::Field<double> F2(1, D);
    gpr::Field<double> F1_rot(1, D);
    gpr::Field<double> F2_rot(1, D);

    F_rot.resize(1, G01.getNumCols());

    F1 = G01.extractRowAsVector(1);
    F1 *= -1.;

    F2 = G01.extractRowAsVector(0);
    F2 *= -2.;
    F2 += G01.extractRowAsVector(1);

    F1_rot = F1 - orient * F1.dot(orient);
    F2_rot = F2 - orient * F2.dot(orient);

    F_rot = (F1_rot - F2_rot) / dimer_sep;
}

void Dimer::translateForce(const gpr::Coord& F, const gpr::Coord& orient,
                           gpr::Coord& F_trans)
{
    F_trans = F - orient * (F.dot(orient)) * 2.;
}

double Dimer::calculateCurvature(const double dimer_sep, const gpr::Coord& G01,
                          const gpr::Coord& orient) {
    double C = 0.;
    
    for (gpr::Index_t n = 0; n < G01.getNumCols(); ++n) {
        C += (G01(1, n) - G01(0, n)) * orient(0, n);
    }
    C /= dimer_sep;
    
    return C;
}

void Dimer::calculatePotential(const uint8_t potential,
                   gpr::GaussianProcessRegression* gpr_model,
                   gpr::Observation& dtheta_obs)
{
    gpr::io::ErrorManager err;

    switch (potential) {
        case POTENTIAL_GP:
            gpr::assertMsg(
                gpr_model != nullptr,
                "Error! NULL pointer is passed!");
            gpr_model->calculatePotential(dtheta_obs);
            break;

        // This case is used in unit tests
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

        // This case is used in unit tests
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

        default:
            err << "Error! The type of the potential is unknown!";

            break;
    }
}

} /* namespace dimer */
