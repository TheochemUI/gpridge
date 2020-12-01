/*
 * Field.h
 *
 *  Created on: 18 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef BACKEND_FIELD_BAK_H_
#define BACKEND_FIELD_BAK_H_

#include <vector>

#include "Macros.h"

namespace gpr {

template <typename T>
class Field_bak {
public:
    Field_bak() { }
    virtual ~Field_bak() { }

    /**
     * \brief Allocates memory for a N-dimensional field.
     * @param elements Number of elements in each dimension.
     */
    inline void resize(const std::vector<Index_t>& elements)
    {
        if (elements.empty()) return;

        Index_t total_size = 1;
        for (auto elt: elements) {
            total_size *= elt;
        }

        data.resize(total_size);
        dimentions.resize(elements.size());

        std::copy(elements.begin(), elements.end(), dimentions.begin());
    }

    /**
     * \brief Allocates memory for a 1-dimensional field.
     * @param elements Number of elements.
     */
    inline void resize(Index_t elements)
    {
        resize(std::vector<Index_t>(1, elements));
    }

    /**
     * \brief Allocates memory for a 2-dimensional field.
     * @param elements Number of elements.
     */
    inline void resize(Index_t elements_1, Index_t elements_2)
    {
        resize({elements_1, elements_2});
    }

    /**
     * \brief Returns number of dimensions.
     * @return Number of dimensions.
     */
    inline uint8_t getDimensions()
    {
        return dimentions.size();
    }

    /**
     * \brief Returns total number of elements.
     * @return Number of elements in the field.
     */
    inline Index_t getSize()
    {
        return data.size();
    }
    inline Index_t getSize() const
    {
        return data.size();
    }

    /**
     * \brief Returns number of elements in specified dimension.
     * @param dimension The dimension ID (starts with 0).
     * @return Number of elements in the field.
     */
    inline Index_t getSize(const Index_t dimension)
    {
        assert(((void)("The specified dimension doesn't exist in the field"),
                dimension < dimentions.size()));
        return dimentions[dimension];
    }
    inline Index_t getSize(const Index_t dimension) const
    {
        assert(((void)("The specified dimension doesn't exist in the field"),
                dimension < dimentions.size()));
        return dimentions[dimension];
    }

    /**
     * \brief Returns raw data.
     * @return Pointer to the raw data.
     */
    inline T* getData()
    {
        return data.data();
    }

    /**
     * \brief Sets field to zero.
     */
    inline void setZero()
    {
        std::fill(data.begin(), data.end(), (T)0);
    }

    /**
     * \brief Returns reference to the value at \e id index.
     * @param id Index of the value.
     * @return Reference to the value.
     */
    inline T& operator()(Index_t id)
    {
        return data[id];
    }

    /**
     * \brief Returns reference to the value at from a 2D field.
     * @param i First index.
     * @param j Second index.
     * @return Reference to the value.
     */
    inline T& operator()(Index_t i, Index_t j)
    {
        return data[j + i * dimentions[0]];
    }

private:
    std::vector<T> data;  //!< Stores field.
    std::vector<Index_t>
        dimentions;  //!< Stores number of elements in each dimension;
};

} /* namespace gpr */

#endif /* BACKEND_FIELD_BAK_H_ */
