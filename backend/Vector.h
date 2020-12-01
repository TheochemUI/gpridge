/*
 * Vector.h
 *
 *  Created on: 28 May 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef VECTOR_H_
#define VECTOR_H_

#include "BaseMatrix.h"

namespace math {

template <typename T>
class Vector : public math_low::BaseMatrix<T> {
public:
    Vector()
    {
        this->rows = 0;
        this->cols = 1;
    }

    virtual ~Vector() { }

    /**
     * \brief Resizes the vector.
     * \note Memory is allocated, but not initialized.
     * @param _rows Number of rows
     */
    inline void resize(const Index_t _rows)
    {
        this->rows = _rows;
        this->data.resize(_rows);
    }

    /**
     * \brief Assigns a scalar value to all elements.
     * @param value Value.
     */
    inline void operator=(const T value)
    {
        math_low::BaseMatrix<T>::operator=(value);
    }

    /**
     * \brief Makes element-wise copy of \e other vector elements to \e this
     * vector.
     * @param other Reference to the object that should be copied.
     */
    inline void operator=(const Vector<T>& other)
    {
        math_low::BaseMatrix<T>::operator=(other);
    }

    /**
     * \brief Populates vector with the provided values.
     * \warning Size of the \e _data vector should be equivalent to the number
     * of elements in \e this vector.
     * @param _data Vector of elements.
     */
    inline void operator=(const std::vector<T> _data)
    {
        math_low::BaseMatrix<T>::operator=(_data);
    }

    /**
     * \brief Access the element by row index.
     * @param value Value.
     */
    inline T& operator()(const Index_t row)
    {
        return this->data[row];
    }

    /**
     * \brief Dot product
     */
    inline T operator*(Vector<T>& other)
    {
        T res = (T)0;
#ifndef NDEBUG
        assert(((void)"Vectors have different size",
                this->getSize() == other.getSize()));
#endif
        for (Index_t n = 0, end = this->getSize(); n < end; ++n) {
            res += this->data[n] * other[n];
        }
        return res;
    }
};

} /* namespace math */

#endif /* VECTOR_H_ */
