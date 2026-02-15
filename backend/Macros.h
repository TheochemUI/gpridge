/*
 * Macros.h
 *
 *  Created on: 15 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef BACKEND_MACROS_H_
#define BACKEND_MACROS_H_

#include <Eigen/Core>
#include <Eigen/Dense>
#include <cinttypes>

namespace gpr {
typedef uint32_t Index_t;
#define EigenDynamic Eigen::Dynamic
#define EigenMatrixStorage Eigen::StorageOptions::ColMajor
typedef Eigen::Matrix<double, EigenDynamic, EigenDynamic, EigenMatrixStorage>
    EigenMatrix;

// RowMajor field-replacement types (preserve flat-access semantics of Field<T>)
#define FieldMatrixStorage Eigen::StorageOptions::RowMajor
using FieldMatrixd =
    Eigen::Matrix<double, EigenDynamic, EigenDynamic, FieldMatrixStorage>;
using FieldMatrixi =
    Eigen::Matrix<int, EigenDynamic, EigenDynamic, FieldMatrixStorage>;
using FieldMatrixIdx =
    Eigen::Matrix<Index_t, EigenDynamic, EigenDynamic, FieldMatrixStorage>;
using FieldMatrixU8 =
    Eigen::Matrix<uint8_t, EigenDynamic, EigenDynamic, FieldMatrixStorage>;

// Transitional type aliases replacing old class types
using Coord = FieldMatrixd;
using vector3_reg = Eigen::Vector3d;
}  // namespace gpr

#define EMPTY -1

#endif /* BACKEND_MACROS_H_ */
