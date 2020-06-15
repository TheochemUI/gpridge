/*
 * BaseMatrix.h
 *
 *  Created on: 15 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef BACKEND_BASEMATRIX_H_
#define BACKEND_BASEMATRIX_H_

#include <vector>
#include <string>
#include <iostream>
#include <cassert>
#include "Macros.h"

namespace math_low{

template <typename T>
class BaseMatrix {
public:
    BaseMatrix() {
        rows = cols = 0;
    }

    virtual ~BaseMatrix() {
        clear();
        rows = cols = 0;
    }

    /* ************************* */
    /* *  Getters and setters  * */
    /* ************************* */
    /**
     * \brief Returns raw pointer to the internal data.
     */
    inline T* getData() {
        return data.data();
    }

    /**
     * \brief Returns constant raw pointer to the internal data.
     */
    inline const T* getData() const {
        return data.data();
    }

    /**
     * \brief Returns total number of elements.
     */
    inline Index_t getSize() const {
        return data.size();
    }

    /**
     * \brief Returns number of rows.
     */
    inline Index_t getRows() const {
        return rows;
    }

    /**
     * \brief Returns number of columns.
     */
    inline Index_t getCols() const {
        return cols;
    }

    /**
     * \brief Clears the memory.
     */
    inline void clear() {
        data.clear();
    }

    /* ************************* */
    /* *       Operators       * */
    /* ************************* */
    /**
     * \brief Makes element-wise copy of \e other matrix elements to \e this matrix.
     * @param other Reference to the object that should be copied.
     */
    inline void operator=(const BaseMatrix<T>& other) {
        assert(((void )("Memory is not allocated"), !data.empty()));
        assert(
                ((void )"Local and provided matrices have different size", this->getSize()
                        == other.getSize()));
        for(Index_t n = 0; n < this->getSize(); ++n) {
            data[n] = other[n];
        }
    }

    /**
     * \brief Assigns a scalar value to all elements.
     * @param value Value.
     */
    inline void operator=(const T value) {
        assert(((void )("Memory is not allocated"), !data.empty()));
        std::fill(data.begin(), data.end(), value);
    }

//  /**
//   * \brief Scales all elements of the matrix by the scalar.
//   * @param value Scaling value.
//   */
//  inline BaseMatrix<T>& operator*(T value) {
//      assert(((void )"Vector is not allocated", !data.empty()));
//      // TODO: To be optimized!
//      BaseMatrix<T> res;
//      res.resize(data.getSize());
//      for(T& elt : data) {
//          elt *= value;
//      }
//      return res;
//  }

    /**
     * \brief Scales vector by the scalar of the same data type
     * @param value Scaling value.
     */
    inline BaseMatrix<T>& operator*=(T value) {
        assert(((void )("Memory is not allocated"), !data.empty()));
        for(T& elt : data) {
            elt *= value;
        }
        return *this;
    }

    /**
     * \brief Returns reference to the matrix element.
     * @param id Element's ID.
     */
    inline T &operator[](Index_t id) {
        assert(
                ((void )("Out of range: id = " + std::to_string(id)
                        + ", whereas rows = " + std::to_string(rows)
                        + " cols = " + std::to_string(cols)), id < this->getSize()));
        return data[id];
    }

    /**
     * \brief Returns constant reference to the matrix element.
     * @param id Element's ID.
     */
    inline const T &operator[](Index_t id) const {
        assert(
                ((void )("Out of range: id = " + std::to_string(id)
                        + ", whereas rows = " + std::to_string(rows)
                        + " cols = " + std::to_string(cols)), id < this->getSize()));
        return data[id];
    }

    /**
     * \brief Writes the matrix to the stream
     * @param os Output stream.
     * @param mat Matrix to be written to the stream.
     */
    inline friend std::ostream& operator<<(std::ostream& os, const BaseMatrix<T>& mat) {
        for(Index_t n = mat.getRows() - 1; n >= 0 ; --n) {
            for(Index_t n = 0; n < mat.getCols(); ++n) {
                os << mat[n] << ' ';
            }
            os << mat[n] << '\n';
        }
        return os;
    }

protected:
    /** \brief Vector of raw data. */
    std::vector<T> data;

    /** \brief Number of rows in the matrix. */
    Index_t rows;

    /** \brief Number of columns in the matrix. */
    Index_t cols;
};
}



#endif /* BACKEND_BASEMATRIX_H_ */
