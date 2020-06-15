/*
 * matrix.h
 *
 *  Created on: 15 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef BACKEND_MATRIX_H_
#define BACKEND_MATRIX_H_

#include <vector>
#include <iostream>

#include "Macros.h"

namespace math {

template <typename T>
class Matrix {
public:
    Matrix();
    virtual ~Matrix();

private:
    std::vector<T> data;
};

} /* namespace math */

#endif /* BACKEND_MATRIX_H_ */
