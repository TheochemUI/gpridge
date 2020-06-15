/*
 * Matrix.h
 *
 *  Created on: 15 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef BACKEND_MATRIX_H_
#define BACKEND_MATRIX_H_

#include "BaseMatrix.h"

namespace math {

template <typename T>
class Matrix : public math_low::BaseMatrix<T> {
public:
    Matrix() {
        this->rows = 0;
        this->cols = 0;
    }
    virtual ~Matrix() { }

    /**
     * \brief Resizes the matrix.
     * \note Memory is allocated, but not initialized.
     * @param _rows Number of rows
     * @param _cols Number of columns
     */
    inline void resize(const Index_t _rows, const Index_t _cols) {
        this->rows = _rows;
        this->cols = _cols;
        this->data.resize(_rows * _cols);
    }

    /**
     * \brief Assigns a scalar value to all elements.
     * @param value Value.
     */
    inline void operator=(const T value) {
        math_low::BaseMatrix<T>::operator=(value);
    }

    /**
     * \brief Makes element-wise copy of \e other matrix elements to \e this matrix.
     * @param other Reference to the object that should be copied.
     */
    inline void operator=(const Matrix<T>& other) {
        math_low::BaseMatrix<T>::operator=(other);
    }

    /**
     * \brief Access the element by row and column indexes.
     * @param value Value.
     */
    inline T &operator()(const Index_t row, const Index_t col) {
        return this->data[col + row * this->cols];
    }
};

} /* namespace math */

#endif /* BACKEND_MATRIX_H_ */
