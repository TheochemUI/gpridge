/*
 * Macros.h
 *
 *  Created on: 15 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef BACKEND_MACROS_H_
#define BACKEND_MACROS_H_

#include <cinttypes>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/src/Core/util/Constants.h>

namespace gpr {
typedef uint32_t Index_t;
#define EigenDynamic Eigen::Dynamic
#define EigenMatrixStorage Eigen::StorageOptions::ColMajor
typedef Eigen::Matrix<double, EigenDynamic, EigenDynamic, EigenMatrixStorage> EigenMatrix;
}

#define EMPTY -1

#endif /* BACKEND_MACROS_H_ */
