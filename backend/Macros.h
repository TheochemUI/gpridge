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
using Index_t = uint32_t;
constexpr auto EigenDynamic = Eigen::Dynamic;
constexpr auto EigenMatrixStorage = Eigen::StorageOptions::ColMajor;
using EigenMatrix =
    Eigen::Matrix<double, EigenDynamic, EigenDynamic, EigenMatrixStorage>;

// RowMajor field-replacement types (preserve flat-access semantics of Field<T>)
constexpr auto FieldMatrixStorage = Eigen::StorageOptions::RowMajor;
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
