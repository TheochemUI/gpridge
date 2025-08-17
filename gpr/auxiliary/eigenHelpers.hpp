#ifndef EIGENHELPERS_H_
#define EIGENHELPERS_H_

#define EIGEN_NO_DEBUG
#include <Eigen/Core>
#include <cfloat>
#include <cmath>

#include "../../structures/Structures.h"

namespace aux::eigen {

Eigen::VectorXd pairwise_distances(const Eigen::MatrixXd& points);

Eigen::MatrixXd obs_pairwise_distances(const gpr::Observation& image1);

}

#endif // EIGENHELPERS_H_
