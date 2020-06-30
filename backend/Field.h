/*
 * Field.h
 *
 *  Created on: 26 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef BACKEND_FIELD_H_
#define BACKEND_FIELD_H_

#include <vector>
#include "Macros.h"

namespace gpr {

template <typename T>
class Field {
public:
    Field() { }

    Field(Index_t elements) {

        resize(elements);
    }

    Field(Index_t elements_1, Index_t elements_2) {

        resize(elements_1, elements_2);
    }

    virtual ~Field() { }

    /**
     * \brief Allocates memory for a 1-dimensional field.
     * @param elements Number of elements.
     */
    inline void resize(Index_t elements) {

        resize(1, elements);
    }

    /**
     * \brief Allocates memory for a 2-dimensional field.
     * \note Sets values of the allocated field to zeros.
     * @param elements Number of elements.
     */
    inline void resize(Index_t elements_1, Index_t elements_2) {

        assert(((void)("Number of elements cannot be equal to zero"),
                elements_1 != 0));
        assert(((void)("Number of elements cannot be equal to zero"),
                elements_2 != 0));

        // Check if the data should be resized at all
        if (getDimensions() == elements_1) {
            bool size_check_failed = false;
            for(Index_t n = 0; n < getDimensions(); ++n) {
                if (getSize(n) != elements_2) {
                    size_check_failed = true;
                    break;
                }
            }
            if (size_check_failed)
                return;
        }

        data.resize(elements_1);
        for(auto& elt : data) {
            elt.resize(elements_2);
        }

        setZero();
    }

    /**
     * \brief Returns number of dimensions.
     * @return Number of dimensions.
     */
    inline Index_t getDimensions() const {

        return data.size();
    }

    /**
     * \brief Returns number of elements in specified dimension.
     * @param dimension The dimension ID (starts with 0).
     * @return Number of elements in the field.
     */
    inline Index_t getSize(const Index_t dimension) const {

        assert(((void)("The specified dimension doesn't exist in the field"),
                dimension < getDimensions()));
        return data[dimension].size();
    }

    /**
     * \brief Returns raw data.
     * @return Pointer to the raw data.
     */
    inline T* getData() {

        return data.data();
    }

    /**
     * \brief Sets field to zero.
     */
    inline void setZero() {

        for(Index_t n = 0; n < getDimensions(); ++n) {
            for(Index_t m = 0; m < getSize(n); ++m) {
                data[n][m] = 0;
            }
        }
    }

    inline void set(const T& value) {

        for(Index_t n = 0; n < getDimensions(); ++n) {
            for(Index_t m = 0; m < getSize(n); ++m) {
                data[n][m] = value;
            }
        }
    }

    /**
     * \brief Returns reference to the value at from a 2D field.
     * @param dimension Dimension id.
     * @return Reference to the vector of elements.
     */
    inline const std::vector<T>& operator()(const Index_t dimension) const {

        return data[dimension];
    }
    inline std::vector<T>& operator()(const Index_t dimension) {

        return const_cast<T&>(
                static_cast<const Field&>(*this).operator()(dimension));
    }

    /**
     * \brief Returns reference to the value from a 2D field.
     * @param dimension Dimension id.
     * @param id Element id.
     * @return Reference to the value.
     */
    inline const T& operator()(const Index_t dimension, const Index_t id) const {

        return data[dimension][id];
    }
    inline T& operator()(const Index_t dimension, const Index_t id) {

        return const_cast<T&>(
                static_cast<const Field&>(*this).operator()(dimension, id));
    }

    /**
     * \brief Extracts a slice from the field.
     * @param dimension Reference field.
     * @return Reference to the vector from \e dimension.
     */
    inline const std::vector<T>& extract(const Index_t dimension) const {

        assert(((void)("The specified dimension doesn't exist in the field"),
                dimension < getDimensions()));
        return data[dimension];
    }

    /**
     * \brief Extracts a slice from the field.
     * @param dimension Reference field.
     * @return Reference to the vector from \e dimension.
     */
    inline void assignToDimension(const Index_t dimension,
            const std::vector<T>& other) {

        assert(((void)("The specified dimension doesn't exist in the field"),
                dimension < getDimensions()));

        copy(other.begin(), other.end(), data[dimension].begin());
    }

    /**
     * \brief Copies elements of the provided vector to elements of this field
     *        in all dimensions.
     * @param other Vector with values.
     */
    inline void operator=(const std::vector<T>& other) {

        Index_t size_ref = other.size();
        for(auto& vec : data) {
            assert(((void)("A mismatch between the size of the reference vector "
                           "and the field."),
                           size_ref == vec.size()));
            copy(other.begin(), other.end(), vec.begin());
        }
    }

    /**
     * \brief Copies elements of the provided field to elements of this field
     *        in all dimensions.
     * @param other Vector with values.
     */
    inline void operator=(const Field<T>& other) {

        assert(((void)("A mismatch between dimensions of the reference "
                           "and this fields."),
                       other.getDimensions() == getDimensions()));
        for(Index_t n = 0, end = data.size(); n < end; ++n) {
            assert(((void)("A mismatch between the size of the reference "
                           "and this fields."),
                           other.getSize(n)== getSize(n)));
            copy(other(n).begin(), other(n).end(), data[n].begin());
        }
    }

    /**
     * \brief Scales all elements of the field.
     * @param value Scaling factor.
     */
    inline Field<T>& operator+=(const std::vector<T>& other) {

        Index_t size_ref = other.size();
        for(auto& vec : data) {
            assert(((void)("A mismatch between the size of the reference vector "
                           "and the field."),
                           size_ref == vec.size()));
            Index_t counter = 0;
            for(auto& elt : vec) {
                elt += other[counter];
                ++counter;
            }
        }
        return *this;
    }

    /**
     * \brief Subtracts elements of \e other field form elements of \e this field.
     * @param other Other field.
     */
    inline Field<T> operator-(const Field<T>& other) const {

        Field<T> res;

        res.allocationCopy(*this);

        assert(((void)("A mismatch between the dimensions of the reference field "
                       "and this field."),
                       other.getDimensions() == getDimensions()));

        for(Index_t n = 0, end_n = getDimensions(); n < end_n; ++n) {
            assert(((void)("A mismatch between the size of the reference field "
                           "and this field."),
                           other.getSize(n) == getSize(n)));
            for(Index_t m = 0, end_m = getSize(n); m < end_m; ++m) {
                res(n, m) = operator()(n, m) - other(n, m);
            }
        }
        return res;
    }

    /**
     * \brief Scales \e this field and returns a copy.
     * @param value Scaling factor.
     */
    inline Field<T> operator*(const T value) const {

        Field<T> res;

        res.allocationCopy(*this);

        for(Index_t n = 0, end_n = getDimensions(); n < end_n; ++n) {
            for(Index_t m = 0, end_m = getSize(m); m < end_m; ++m) {
                res(n, m) = operator()(n, m) * value;
            }
        }

        return res;
    }

    /**
     * \brief Scales \e this field and returns a copy.
     * @param value Scaling factor.
     */
    inline Field<T> operator/(const T value) const {

        // No need to duplicate this functionality
        return operator*((T)(1)/value);
    }

    /**
     * \brief Scales all elements of the field.
     * @param value Scaling factor.
     */
    inline Field<T>& operator*=(const T value) {

        for(auto& vec : data) {
            for(auto& elt : vec) {
                elt *= value;
            }
        }
        return *this;
    }

    /**
     * \brief Performs multiplication of two fileds.
     * @param other
     * @return
     */
    inline T multiply1D(const Field<T>& other, const Index_t dimension) {

        assert(((void)("A mismatch between the size of the reference field "
                       "and this field."),
                       other.getSize(dimension) == getSize(dimension)));

        T res = (T)0;
        for(Index_t n = 0, end = getSize(0); n < end; ++n) {
            res += operator()(dimension, n) * other(dimension, n);
        }

        return res;
    }

protected:
    /**
     * \brief Copy allocation pattern from the provided field.
     * @param other Reference field.
     */
    void allocationCopy(const Field<T>& other) {

        Index_t dimensions = other.getDimensions();

        data.resize(dimensions);
        for(Index_t n = 0; n < dimensions; ++n)
            data[n].resize(other.getSize(n));
    }

private:
    std::vector<std::vector<T> > data;  //!< Stores ND field in a form of
                                        //!< adjacency list).
};

} /* namespace gpr */

#endif /* BACKEND_FIELD_H_ */
