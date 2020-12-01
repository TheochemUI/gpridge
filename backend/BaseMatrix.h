/*
 * BaseMatrix.h
 *
 *  Created on: 15 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef BACKEND_BASEMATRIX_H_
#define BACKEND_BASEMATRIX_H_

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "Macros.h"

namespace math_low {

template <typename T>
class BaseMatrix {
public:
    BaseMatrix()
    {
        rows = cols = 0;
    }

    virtual ~BaseMatrix()
    {
        clear();
        rows = cols = 0;
    }

    /* ************************* */
    /* *  Getters and setters  * */
    /* ************************* */
    /**
     * \brief Returns raw pointer to the internal data.
     */
    inline T* getData()
    {
        return data.data();
    }

    /**
     * \brief Returns constant raw pointer to the internal data.
     */
    inline const T* getData() const
    {
        return data.data();
    }

    /**
     * \brief Returns total number of elements.
     */
    inline Index_t getSize() const
    {
        return (Index_t)data.size();
    }

    /**
     * \brief Returns number of rows.
     */
    inline Index_t getRows() const
    {
        return rows;
    }

    /**
     * \brief Returns number of columns.
     */
    inline Index_t getCols() const
    {
        return cols;
    }

    /**
     * \brief Clears the memory.
     */
    inline void clear()
    {
        rows = cols = 0;
        data.clear();
    }

    /* ************************* */
    /* *       Operators       * */
    /* ************************* */
    /**
     * \brief Makes element-wise copy of \e other matrix elements to \e this
     * matrix. \note This method will (re-)allocate the memory of \e this matrix
     * to match the size of the \e other matrix.
     * @param other Reference to the object that should be copied.
     * @return Reference to \e this object.
     */
    inline BaseMatrix<T>& operator=(const BaseMatrix<T>& other)
    {
#ifndef NDEBUG
        assert(((void)("Memory is not allocated"), other.getSize() != 0));
//        assert(
//                ((void )"Local and provided matrices have different size",
//                this->getSize()
//                        == other.getSize()));
#endif
        // Allocate memory before copying
        allocateMemory(other);

        // TODO: optimize
        for (Index_t n = 0; n < this->getSize(); ++n) {
            data[n] = other[n];
        }

        return *this;
    }

    /**
     * \brief Assigns a scalar value to all elements.
     * @param value Value.
     */
    inline void operator=(const T value)
    {
#ifndef NDEBUG
        assert(((void)("Memory is not allocated"), !data.empty()));
#endif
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
    inline BaseMatrix<T>& operator*=(T value)
    {
#ifndef NDEBUG
        assert(((void)("Memory is not allocated"), !data.empty()));
#endif
        for (T& elt: data) {
            elt *= value;
        }
        return *this;
    }

    /**
     * \brief Scales vector by the scalar of the same data type
     * @param value Scaling value.
     */
    inline BaseMatrix<T> operator-(const BaseMatrix<T>& other)
    {
        BaseMatrix<T> res;

        res.allocateMemory(other);

        for (Index_t n = 0, end = res.getSize(); n < end; ++n) {
            res[n] = data[n] - other[n];
        }
        return res;
    }

    /**
     * \brief Calculates Euclidean distance.
     * @return Euclidean distance.
     */
    inline T length()
    {
        T res = (T)0;

        for (Index_t n = 0, end = this->getSize(); n < end; ++n)
            res += this->data[n] * this->data[n];

        return std::sqrt(res);
    }

    /**
     * \brief Returns reference to the matrix element.
     * @param id Element's ID.
     */
    inline T& operator[](Index_t id)
    {
#ifndef NDEBUG
        assert(((void)("Out of range"), id < this->getSize()));
//        assert(
//                ((void)("Out of range: id = " + std::to_string(id)
//                        + ", whereas rows = " + std::to_string(rows)
//                        + " cols = " + std::to_string(cols)), id <
//                        this->getSize()));
#endif
        return data[id];
    }

    /**
     * \brief Returns constant reference to the matrix element.
     * @param id Element's ID.
     */
    inline const T& operator[](Index_t id) const
    {
#ifndef NDEBUG
        assert(((void)("Out of range"), id < this->getSize()));
//        assert(
//                ((void )("Out of range: id = " + std::to_string(id)
//                        + ", whereas rows = " + std::to_string(rows)
//                        + " cols = " + std::to_string(cols)), id <
//                        this->getSize()));
#endif
        return data[id];
    }

    /**
     * \brief Writes the matrix to the stream.
     * @param os Output stream.
     * @param mat Matrix to be written to the stream.
     */
    inline friend std::ostream& operator<<(std::ostream& os,
                                           const BaseMatrix<T>& mat)
    {
        for (Index_t n = 0; n < mat.getRows(); ++n) {
            for (Index_t m = 0; m < mat.getCols(); ++m) {
                os << mat[m + n * mat.getCols()] << ' ';
            }
            os << '\n';
        }
        return os;
    }

    /* ************************* */
    /* *     Initialization    * */
    /* ************************* */
    /**
     * \brief Populates matrix with the provided values.
     * \warning Size of the \e _data vector should be equivalent to the number
     * of elements in \e this matrix.
     * @param _data Vector of elements.
     */
    inline void operator=(const std::vector<T> _data)
    {
#ifndef NDEBUG
        assert(
            ((void)("Size of the provided vector does not match the number of "
                    "elements in the matrix"),
             _data.size() == this->getSize()));
        assert(((void)("Memory is not allocated"), !data.empty()));
#endif
        std::copy(_data.begin(), _data.end(), data.begin());
    }

    /*!
     * \brief Sets matrix from the input stream.
     * @param is Reference to the input stream.
     * @param mat Matrix to be used.
     * @return Reference to the input stream.
     */
    friend inline std::istream& operator>>(std::istream& is, BaseMatrix<T>& mat)
    {
        for (Index_t n = 0, end = mat.getSize(); n < end; ++n) {
            is >> mat[n];
        }
        return is;
    }

protected:
    /**
     * \brief Allocates memory using sizes of the reference matrix.
     * @param other Reference matrix.
     */
    inline void allocateMemory(const BaseMatrix<T>& other)
    {
        if (this->getSize() != other.getSize()) {
            this->clear();
            rows = other.getRows();
            cols = other.getCols();
            data.resize(other.getSize());
        }
    }

protected:
    /** \brief Vector of raw data. */
    std::vector<T> data;

    /** \brief Number of rows in the matrix. */
    Index_t rows;

    /** \brief Number of columns in the matrix. */
    Index_t cols;
};
}  // namespace math_low

#endif /* BACKEND_BASEMATRIX_H_ */
