/*
 * LBFGS.h
 *
 *  Created on: 31 Mar 2021
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_LBFGS_H
#define GPR_LBFGS_H

#include <Eigen/Core>

#include "../../data_types/Coord.h"
#include "../../backend/Macros.h"
#include "../../structures/Structures.h"

namespace gpr {
namespace optim {

/**
 * @brief Limited-memory BFGS algorithm.
 */
class LBFGS {
public:
    LBFGS();
    ~LBFGS();
    
    /**
     * @brief Executes LBFGS algorithm to find rotational direction.
     * @param F_rot Rotational force.
     * @param rotinfo Structure of rotational information.
     * @param z Final result on search direction.
     */
    void execute(const Coord& F_rot, const Rotinfo& rotinfo, Eigen::VectorXd& z);
    
private:
    double default_scaling;
};

} /* namespace optim */
} /* namespace gpr */

#endif /* GPR_LBFGS_H */
