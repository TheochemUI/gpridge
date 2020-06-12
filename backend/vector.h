/*
 * Vector.h
 *
 *  Created on: 28 May 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef VECTOR_H_
#define VECTOR_H_

#include <vector>
#include <iostream>
#include <cassert>

namespace math {

template <typename T>
class Vector {
public:
	typedef uint32_t Index_t;

public:
	Vector() { }
	virtual ~Vector() { }

	/*!
	 * \brief Returns raw pointer to the internal data.
	 */
	inline T* getData() {
		return data.data();
	}

	/*!
	 * \brief Returns constant raw pointer to the internal data.
	 */
	inline const T* getData() const {
		return data.data();
	}

	/*!
	 * \brief Returns vector size.
	 */
	inline Index_t getSize() const {
		return data.size();
	}

	/*!
	 * \brief Resizes the vector.
	 * \note Memory is allocated, but not initialized.
	 */
	inline void resize(const Index_t size) {
		data.resize(size);
	}

	/*!
	 * \brief Clears the memory.
	 */
	inline void clear() {
		data.clear();
	}

	/*!
	 * \brief Returns reference to the vector's element
	 */
	inline T &operator[](Index_t id) {
	    assert(((void )"Vector is not allocated", id < this->getSize()));
		return data[id];
	}

	/*!
	 * \brief Returns the constant vector's element
	 */
	inline T operator[](Index_t id) const {
	    assert(((void )"Vector is not allocated", id >= this->getSize()));
		return data[id];
	}

	/*!
	 * \brief Assigns a scalar value to all vector elements
	 */
	inline void operator=(T value) {
	    assert(((void )"Vector is not allocated", !data.empty()));
		std::fill(data.begin(), data.end(), value);
	}

	/*!
	 * \brief Makes element-wise copy of \e other vector elements to \e this vector.
	 */
	inline void operator=(Vector& other) {
        assert(
                ((void )"Vectors have different size", this->getSize()
                        == other.getSize()));
		for(Index_t n = 0; n < this->getSize(); ++n) {
			data[n] = other[n];
		}
	}

	/*!
	 * \brief Scales vector by the scalar of the same data type
	 */
	inline Vector& operator*(T value) {
	    assert(((void )"Vector is not allocated", !data.empty()));
	    // TODO: To be optimized!
	    Vector res;
		res.resize(data.getSize());
		for(T& elt : data) {
			elt *= value;
		}
		return res;
	}

	/*!
	 * \brief Scales vector by the scalar of the same data type
	 */
	inline Vector& operator*=(T value) {
        assert(((void )"Vector is not allocated", !data.empty()));
		for(T& elt : data) {
			elt *= value;
		}
		return *this;
	}

    /*!
     * \brief Dot product
     */
    inline T operator*(Vector<T> &other) {
        T res = (T)0;
        assert(
                ((void )"Vectors have different size", this->getSize()
                        == other.getSize()));
        for(Index_t n = 0, end = data.size(); n < end; ++n) {
            res += data[n] * other[n];
        }
        return res;
    }

	/*!
	 * \brief Prints vector elements to the console
	 */
	inline friend std::ostream& operator<<(std::ostream& os, const Vector& vec) {
		for(Index_t n = 0, end = vec.getSize(); n < end; ++n)
			os << vec[n] << '\n';
	    return os;
	}

private:
	std::vector<T> data;
};

} /* namespace math */

#endif /* VECTOR_H_ */
