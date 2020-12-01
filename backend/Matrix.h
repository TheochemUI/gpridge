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
    Matrix()
    {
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
    inline void resize(const Index_t _rows, const Index_t _cols)
    {
        this->rows = _rows;
        this->cols = _cols;
        this->data.resize(_rows * _cols);
    }

    /**
     * \brief Assigns a scalar value to all elements.
     * @param value Value.
     */
    inline void operator=(const T value)
    {
        math_low::BaseMatrix<T>::operator=(value);
    }

    //    /**
    //     * \brief Makes element-wise copy of \e other matrix elements to \e
    //     this matrix.
    //     * @param other Reference to the object that should be copied.
    //     */
    //    inline void operator=(const Matrix<T>& other) {
    //        math_low::BaseMatrix<T>::operator=(other);
    //    }

    /**
     * \brief Makes element-wise copy of \e other matrix elements to \e this
     * matrix.
     * @param other Reference to the object that should be copied.
     */
    //    inline Matrix<T> operator=(const Matrix<T>& other) {
    //        return other;
    //    }

    /**
     * \brief Populates matrix with the provided values.
     * \warning Size of the \e _data vector should be equivalent to the number
     * of elements in \e this matrix.
     * @param _data Vector of elements.
     */
    inline void operator=(const std::vector<T> _data)
    {
        math_low::BaseMatrix<T>::operator=(_data);
    }

    /**
     * \brief Access the element by row and column indexes.
     * @param value Value.
     */
    inline T& operator()(const Index_t row, const Index_t col)
    {
        return this->data[col + row * this->cols];
    }

    /**
     * \brief Matrix-matrix product.
     * Converts to a regular matrix-vector product, if \e other is vector.
     */
    inline Matrix<T> operator*(Matrix<T>& other)
    {
#ifndef NDEBUG
        assert(((void)("The number of rows of the left matrix does not match "
                       "the number of "
                       "columns of the right matrix"),
                this->cols == other.getRows()));
#endif

        Matrix<T> result;
        result.rows = this->rows;
        result.cols = other.getCols();
        result.data.resize(result.rows * result.cols);

        for (Index_t i = 0; i < this->rows; i++) {
            for (Index_t j = 0; j < other.getCols(); j++) {
                Index_t id = j + i * result.cols;
                T tmp = (T)0;
                for (Index_t k = 0; k < this->cols; k++) {
                    tmp += this->data[k + i * this->cols] *
                           other[j + k * other.getCols()];
                }
                result[id] = tmp;
            }
        }

        return result;
    }
};

} /* namespace math */

#endif /* BACKEND_MATRIX_H_ */
