/*
 * Coord.h
 *
 *  Created on: 6 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef DATA_TYPES_COORD_H_
#define DATA_TYPES_COORD_H_

#include "Field.h"
#include "Vector3_reg.h"

namespace gpr {

class Coord : public Field<double> {
    typedef vector3_reg elt_type;

public:
    Coord() : Field() { }
    virtual ~Coord() { }

    /**
     * \brief Returns reference to the value.
     * @param i Element index.
     * @return Reference to the element.
     */
    inline elt_type at(const Index_t i) const
    {
        return getVector(3 * i);
    }

    /**
     * \brief Returns reference to the value.
     * @param i Element index in i-th direction.
     * @param j Element index in j-th direction.
     * @return Reference to the element.
     */
    inline elt_type at(const Index_t i, const Index_t j) const
    {
        return getVector(3 * j + this->_nj * i);
    }

    /**
     * \brief Returns reference to the value.
     * @param i Element index in i-th direction.
     * @param j Element index in j-th direction.
     * @param k Element index in k-th direction.
     * @return Reference to the element.
     */
    inline elt_type at(const Index_t i, const Index_t j, const Index_t k) const
    {
        return getVector(3 * k + this->_nk * j + this->_nj_times_nk * i);
    }

    /**
     * \brief Assigns coordinates of a vector to the corresponding location in
     *        the field.
     * @param i Index in i-th direction.
     * @param j Index in i-th direction.
     * @param vec 3D vector.
     */
    inline void set(const Index_t i, const Index_t j, const vector3_reg vec)
    {
        Index_t id = j * 3;
        operator()(i, id) = vec.x;
        operator()(i, id + 1) = vec.y;
        operator()(i, id + 2) = vec.z;
    }

    /**
     * \brief Assigns coordinates of a vector to the corresponding location in
     *        the field.
     * @param i Index in i-th direction.
     * @param vec 3D vector.
     */
    inline void set(const Index_t i, const vector3_reg vec)
    {
        Index_t id = i * 3;
        operator()(id) = vec.x;
        operator()(id + 1) = vec.y;
        operator()(id + 2) = vec.z;
    }

    /**
     * \brief Returns number of 3D points in the field.
     * \warning This function retunst number of 3D points, not number of
     * elements!
     * @return Number of points.
     */
    inline Index_t getNumPoints() const
    {
        return (Index_t)(this->getSize() / 3);
    }

    /**
     * \brief Append \e vector to the end of the current data.
     */
    inline void appendVector3d(const vector3_reg& vector)
    {
        Index_t old_nj = this->getNj();
        Field<double> tmp;
        Index_t ni = this->getNi() > 0 ? this->getNi() : 1;
        Index_t nj = this->getNj() + 3;
        
        tmp = *this;
        
        this->resize(ni, nj);

        // Copy old field as it was (block)
        for(Index_t i = 0; i < tmp.getNi(); ++i) {
            for(Index_t j = 0; j < tmp.getNj(); ++j) {
                this->operator()(i, j) = tmp(i, j);
            }
        }
        
        // Append the new data
        for(Index_t i = 0; i < ni; ++i) {
            set(i, old_nj / 3, vector);
        }
        
        tmp.clear();
    }
    
    /**
     * \brief Delete 3 points from the vertical slice \e i .
     */
    inline void deleteSliceVAt(const Index_t j)
    {
        this->deleteSliceV(3 * j + 2);
        this->deleteSliceV(3 * j + 1);
        this->deleteSliceV(3 * j);
    }

    /**
     * \brief Copies elements of the provided object of coordinates to elements
     * of this object of coordinates.
     * \note \e this object will be resized according to the \e other object.
     * @param other Reference coordinates.
     * @return Reference to \e this coordinates.
     */
    inline Coord& operator=(const Coord& other)
    {
        this->allocationCopy(other);
        for (Index_t n = 0; n < getSize(); ++n)
            this->operator[](n) = other[n];

        return *this;
    }

    /**
     * \brief Copies elements of the provided vector to elements of this field.
     * @param other Reference vector.
     */
    inline void operator=(const std::vector<double>& other)
    {
        Field<double>::operator=(other);
    }

    /**
     * \brief Copies elements of the provided field to elements of this field.
     * \note \e this field will be resized according to the \e other field.
     * @param other Reference field.
     * @return Reference to \e this field.
     */
    inline Coord& operator=(const Field<double>& other)
    {
        Field<double>::operator=(other);

        return *this;
    }

    /**
     * \brief Normalize row \e i.
     *
     * This function calculates the norm or row \e i and divides all elements in the row by the calculated
     * norm.
     */
    // FIXME: add unit test
    inline void normalizeRow(const Index_t i)
    {
        double norm = 0.;
        for(Index_t j = 0; j < this->getNumPoints(); ++j) {
            norm += this->at(i, j).dot(this->at(i, j));
        }
        norm = sqrt(norm);
        for(Index_t j = 0; j < this->getNumPoints(); ++j) {
            this->operator()(i, j) /= norm;
        }
    }
    
private:
    /**
     * \brief Returns a 3d vector from the index \e id.
     */
    inline elt_type getVector(Index_t id) const
    {
        return {this->data[id], this->data[id + 1], this->data[id + 2]};
    }
};

} /* namespace gpr */

#endif /* DATA_TYPES_COORD_H_ */
