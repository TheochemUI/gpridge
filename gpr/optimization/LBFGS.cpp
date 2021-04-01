/*
 * LBFGS.cpp
 *
 *  Created on: 31 Mar 2021
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "LBFGS.h"

namespace gpr {
namespace optim {

LBFGS::LBFGS()
{
    default_scaling = 0.01;
}

LBFGS::~LBFGS() { }

void LBFGS::execute(const Coord& F_rot, const Rotinfo& rotinfo, Eigen::VectorXd& rot_orient)
{
    Index_t dof = F_rot.getNumCols();
    Index_t m = rotinfo.deltaOrient.getNumRows();    // History size
    Eigen::VectorXd q(dof);
    Eigen::VectorXd s(dof);
    Eigen::VectorXd y(dof);
    Eigen::VectorXd* z = &rot_orient;
    Eigen::VectorXd alpha(m);
    double beta;
    double rho = 0.;
    double gamma = 0.;
    
    // should take: - positions
    //              - rotational forces
    z->resize(dof);
    alpha.setZero();
    
    // The negative sign is due to conversion of forces to gradients
    q = -F_rot.extractEigenVector();

//    std::cout << "===============\n";
//    rotinfo.deltaF_rot.print();
//    std::cout << "\n";
//    (rotinfo.F_rot - rotinfo.F_rot_old).print();
//    std::cout << "===============\n";
//
//    std::cout << "\n";
//    std::cout << "......... deltaF_mem " << rotinfo.deltaF_rot.getNumRows() << " " << rotinfo.deltaF_rot.getNumCols() << "\n";
//    std::cout << "......... F_rot_old_tmp " << rotinfo.F_rot_old_tmp.getNumRows() << " " << rotinfo.F_rot_old_tmp.getNumCols() << "\n";
//    std::cout << "......... F_rot " << F_rot.getNumRows() << " " << F_rot.getNumCols() << "\n";
//    std::cout << "......... rotinfo.F_rot " << rotinfo.F_rot.getNumRows() << " " << rotinfo.F_rot.getNumCols() << "\n";
//    std::cout << "......... rotinfo.F_rot_old " << rotinfo.F_rot_old.getNumRows() << " " << rotinfo.F_rot_old.getNumCols() << "\n";
//    std::cout << "\n";
    
    for (int i = m - 1; i >= 0; --i) {
        s = rotinfo.deltaOrient.extractRowAsEigenVector(i);
        y = -rotinfo.deltaF.extractRowAsEigenVector(i);
//        y = -(F_rot - rotinfo.F_rot_old).extractRowAsEigenVector(i);
        
        rho = 1. / y.dot(s);
        alpha(i) = rho * s.dot(q);
        q = q - alpha(i) * y;
    }

    if (m > 0) {
        s = rotinfo.deltaOrient.extractRowAsEigenVector(m - 1);
        y = -rotinfo.deltaF.extractRowAsEigenVector(m - 1);
//        y = -(F_rot - rotinfo.F_rot_old).extractRowAsEigenVector(m - 1);
        gamma = s.dot(y) / y.dot(y);
    } else {
        gamma = default_scaling;
    }
    
    *z = q * gamma;

    for (gpr::Index_t i = 0; i < m; ++i) {
        s = rotinfo.deltaOrient.extractRowAsEigenVector(i);
        y = -rotinfo.deltaF.extractRowAsEigenVector(i);
//        y = -(F_rot - rotinfo.F_rot_old).extractRowAsEigenVector(i);
        
        rho = 1. / y.dot(s);
        beta = rho * y.dot(*z);
        *z = *z + s * (alpha(i) - beta);
    }
}

} /* namespace optim */
} /* namespace gpr */
