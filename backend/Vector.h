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
	Vector() {
	    this->rows = 0;
	    this->cols = 1;
	}
	virtual ~Vector() { }

	/**
     * \brief Resizes the vector.
     * \note Memory is allocated, but not initialized.
     * @param _rows Number of rows
     */
    inline void resize(const Index_t _rows) {
        this->rows = _rows;
        this->data.resize(_rows);
    }

    /**
     * \brief Assigns a scalar value to all elements.
     * @param value Value.
     */
    inline void operator=(const T value) {
        math_low::BaseMatrix<T>::operator=(value);
    }

    /**
     * \brief Makes element-wise copy of \e other vector elements to \e this vector.
     * @param other Reference to the object that should be copied.
     */
    inline void operator=(const Vector<T>& other) {
        math_low::BaseMatrix<T>::operator=(other);
    }

    /**
     * \brief Access the element by row index.
     * @param value Value.
     */
    inline T &operator()(const Index_t row) {
        return this->data[row];
    }

//	/**
//	 * \brief Returns reference to the vector's element
//	 */
//	inline T &operator[](Index_t id) {
//	    assert(((void )"Vector is not allocated", id < this->getSize()));
//		return data[id];
//	}
//
//	/**
//	 * \brief Returns the constant vector's element
//	 */
//	inline T operator[](Index_t id) const {
//	    assert(((void )"Vector is not allocated", id >= this->getSize()));
//		return data[id];
//	}
//
//	/**
//	 * \brief Assigns a scalar value to all vector elements
//	 */
//	inline void operator=(T value) {
//	    assert(((void )"Vector is not allocated", !data.empty()));
//		std::fill(data.begin(), data.end(), value);
//	}
//
//	/**
//	 * \brief Makes element-wise copy of \e other vector elements to \e this vector.
//	 */
//	inline void operator=(Vector& other) {
//        assert(
//                ((void )"Vectors have different size", this->getSize()
//                        == other.getSize()));
//		for(Index_t n = 0; n < this->getSize(); ++n) {
//			data[n] = other[n];
//		}
//	}
//
//	/**
//	 * \brief Scales vector by the scalar of the same data type
//	 */
//	inline Vector& operator*(T value) {
//	    assert(((void )"Vector is not allocated", !data.empty()));
//	    // TODO: To be optimized!
//	    Vector res;
//		res.resize(data.getSize());
//		for(T& elt : data) {
//			elt *= value;
//		}
//		return res;
//	}

    /**
     * \brief Dot product
     */
    inline T operator*(Vector<T> &other) {
        T res = (T)0;
        assert(
                ((void )"Vectors have different size", this->getSize()
                        == other.getSize()));
        for(Index_t n = 0, end = this->getSize(); n < end; ++n) {
            res += this->data[n] * other[n];
        }
        return res;
    }
};

} /* namespace math */

#endif /* VECTOR_H_ */
