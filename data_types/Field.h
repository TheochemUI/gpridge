/*
 * Field.h
 *
 *  Created on: 26 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef BACKEND_FIELD_H_
#define BACKEND_FIELD_H_

#include <algorithm>
#include <vector>

#include "../backend/Macros.h"
#include "../managers/io/ErrorManager.h"
#include "../managers/io/LogManager.h"
#include "Eigen/Dense"

namespace gpr {

template <typename T>
class Field {
public:
    Field()
        : _ni(0),
          _nj(0),
          _nk(0),
          _ni_times_nj(0),
          _nj_times_nk(0),
          _dimensions(0)
    {
    }

    Field(const Index_t ni)
    {
        clear();
        resize(ni, 1, 1, true);
    }

    Field(const Index_t ni, const Index_t nj)
    {
        clear();
        resize(ni, nj, 1, true);
    }

    Field(const Index_t ni, const Index_t nj, const Index_t nk)
    {
        clear();
        resize(ni, nj, nk, true);
    }

    Field(const Field<T>& other)
    {
        clear();
        allocationCopy(other);

        for (Index_t n = 0; n < other.getSize(); ++n)
            data[n] = other[n];
    }

    virtual ~Field() { }

    /**
     * \brief Allocates memory for the field.
     * @param ni Number of elements in i-th dimension.
     * @param nj Number of elements in j-th dimension.
     * @param nk Number of elements in k-th dimension.
     * @param flush If true, all elements will be set to zero.
     */
    inline void resize(const Index_t ni, const Index_t nj = 1,
                       const Index_t nk = 1, const bool flush = true)
    {
#ifndef NDEBUG
        assertMsg(
            ni != 0,
            "Number of elements in i-th direction cannot be equal to zero!");
        assertMsg(
            nj != 0,
            "Number of elements in j-th direction cannot be equal to zero!");
        assertMsg(
            nk != 0,
            "Number of elements in k-th direction cannot be equal to zero!");
#endif
        
        _ni = ni;
        _nj = nj;
        _nk = nk;
        updateNiTimesNj();
        updateNjTimesNk();
        _dimensions = countDimensions(ni, nj, nk);

        data.resize(_ni * _nj * _nk);

        if (flush) setZero();
    }

    /**
     * \brief Returns number of dimensions.
     * @return Number of dimensions.
     */
    inline uint8_t getDimensions() const
    {
        return _dimensions;
    }

    /**
     * \brief Returns total number of elements.
     * @return Number of elements in the field.
     */
    inline Index_t getSize() const
    {
        return (Index_t)data.size();
    }

    /**
     * \brief Returns True if \e this field has no elements.
     * @return Result.
     */
    inline bool isEmpty() const
    {
        return getSize() == 0 ? true : false;
    }

    /**
     * \brief Returns number of elements in i-th direction.
     */
    inline Index_t getNi() const
    {
        return _ni;
    }

    /**
     * \brief Returns number of elements in j-th direction.
     */
    inline Index_t getNj() const
    {
        return _nj;
    }

    /**
     * \brief Returns number of elements in k-th direction.
     */
    inline Index_t getNk() const
    {
        return _nk;
    }

    /**
     * \brief Returns raw pointer to the data.
     * @return Raw pointer to the data.
     */
    inline const T* getData() const
    {
        return data.data();
    }
    inline T* getData()
    {
        return data.data();
    }

    /**
     * \brief Returns reference to the internal STL container.
     * @return Reference to the internal \e data object.
     */
    inline std::vector<T>& getInternalVector()
    {
        return data;
    }

    inline const std::vector<T>& getInternalVector() const
    {
        return data;
    }

    /**
     * \brief Sets field to zero.
     */
    inline void setZero()
    {
        for (Index_t n = 0; n < getSize(); ++n) {
            operator[](n) = 0;
        }
    }

    /**
     * \brief Sets a slice in i-th direction to zero.
     * @param i Index in the o-th direction.
     */
    inline void setZero(const Index_t i)
    {
        for (Index_t j = 0; j < getNj(); ++j) {
            operator()(i, j) = 0;
        }
    }

    /**
     * \brief Assigns \e value to all elements of the field.
     * @param value Reference value.
     */
    inline void set(const T& value)
    {
        for (Index_t n = 0; n < getSize(); ++n) {
            operator[](n) = value;
        }
    }

    /**
     * \brief Returns reference to the value using ID of the element.
     * @param id Element index.
     * @return Reference to the element.
     */
    inline const T& operator[](const Index_t id) const
    {
#ifndef NDEBUG
        assertMsg(id < getSize(), "Out of range! id = " + std::to_string(id) +
                                      ", size = " + std::to_string(getSize()));
#endif
        return data[id];
    }
    inline T& operator[](const Index_t id)
    {
        return const_cast<T&>(static_cast<const Field&>(*this).operator[](id));
    }

    /**
     * \brief Returns reference to the value.
     * @param i Element index in i-th direction.
     * @return Reference to the element.
     */
    inline const T& operator()(const Index_t i) const
    {
#ifndef NDEBUG
        assertMsg(i < _ni, "Out of range! i = " + std::to_string(i) +
                               ", _ni = " + std::to_string(_ni));
#endif
        return data[i];
    }
    inline T& operator()(const Index_t i)
    {
        return const_cast<T&>(static_cast<const Field&>(*this).operator()(i));
    }

    /**
     * \brief Returns reference to the value.
     * @param i Element index in i-th direction.
     * @param j Element index in j-th direction.
     * @return Reference to the element.
     */
    inline const T& operator()(const Index_t i, const Index_t j) const
    {
#ifndef NDEBUG
        assertMsg(i < _ni, "Out of range! i = " + std::to_string(i) +
                               ", _ni = " + std::to_string(_ni));
        assertMsg(j < _nj, "Out of range! j = " + std::to_string(j) +
                               ", _nj = " + std::to_string(_nj));
#endif
        return data[j + _nj * i];
    }
    inline T& operator()(const Index_t i, const Index_t j)
    {
        return const_cast<T&>(
            static_cast<const Field&>(*this).operator()(i, j));
    }

    /**
     * \brief Returns reference to the value.
     * @param i Element index in i-th direction.
     * @param j Element index in j-th direction.
     * @param k Element index in k-th direction.
     * @return Reference to the element.
     */
    inline const T& operator()(const Index_t i, const Index_t j,
                               const Index_t k) const
    {
#ifndef NDEBUG
        assertMsg(i < _ni, "Out of range! i = " + std::to_string(i) +
                               ", _ni = " + std::to_string(_ni));
        assertMsg(j < _nj, "Out of range! j = " + std::to_string(j) +
                               ", _nj = " + std::to_string(_nj));
        assertMsg(k < _nk, "Out of range! k = " + std::to_string(k) +
                               ", _nk = " + std::to_string(_nk));
#endif
        return data[k + _nk * j + _nj_times_nk * i];
    }
    inline T& operator()(const Index_t i, const Index_t j, const Index_t k)
    {
        return const_cast<T&>(
            static_cast<const Field&>(*this).operator()(i, j, k));
    }

    /**
     * \brief Extracts a 1D slice from the field.
     * \note This operation is not cheap!
     * @param i Index in i-th direction
     * @return Copy of elements from \e dimension.
     */
    inline const std::vector<T> extract1D(const Index_t i) const
    {
#ifndef NDEBUG
        assertMsg(i < _ni, "The specified data doesn't exist in the field!");
#endif

        std::vector<T> res(_nj);
        Index_t counter = _nj * i;

        for (Index_t j = 0; j < _nj; ++j) {
            res[j] = data[counter++];
        }

        return res;  // data[dimension];
    }

    /**
     * \brief Assigns elements of the provided vector to 1D slice in this field.
     * @param i Index in i-th direction
     * @param other Reference vector.
     */
    inline void assignToSlice(const Index_t i, const std::vector<T>& other)
    {
#ifndef NDEBUG
        assertMsg(i < _ni, "The specified data doesn't exist in the field!");
        assertMsg(
            _nj == other.size(),
            "The reference vector has more/less elements than this field!");
#endif

        Index_t counter = _nj * i;

        for (Index_t j = 0; j < _nj; ++j) {
            data[counter++] = other[j];
        }
    }

    /* ************************************************************ */
    /* ******************* Eigen based operations ***************** */
    /* ************************************************************ */

    /**
     * \brief Extracts dense matrix from \e this field.
     */
    inline Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> extractEigenMatrix()
        const
    {
        // Assume that Eigen supports RVO
        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> result;

        result.resize(this->getNi(), this->getNj());

        for (Index_t i = 0; i < this->getNi(); ++i) {
            for (Index_t j = 0; j < this->getNj(); ++j) {
                result(i, j) = this->operator()(i, j);
            }
        }
        return result;
    }
    
    /**
     * \brief Extracts dense vector from \e this field.
     */
    inline Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::RowMajor> extractEigenVector()
        const
    {
        // Assume that Eigen supports RVO
        Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::RowMajor> result;

        result.resize(this->getSize());

        for (Index_t n = 0; n < this->getSize(); ++n) {
            result(n) = this->operator[](n);
        }
        return result;
    }

    /**
     * \brief Assigns the 2D Eigen Matrix values to the current field.
     *
     * @param reference_matrix Reference matrix
     */
    inline void assignFromEigenMatrix(const Eigen::Matrix<T,
                                      Eigen::Dynamic, Eigen::Dynamic,
                                      Eigen::RowMajor>& reference_matrix)
    {
#ifndef NDEBUG
        assertMsg(this->getSize() == reference_matrix.size(),
                  "The size of Eigen matrix and Field do not match");
#endif
        for (Index_t i = 0; i < this->getNi(); ++i) {
            for (Index_t j = 0; j < this->getNj(); ++j) {
                this->operator()(i, j) = reference_matrix(i, j);
            }
        }
    }

    /* ************************************************************ */
    /* ******************* Assignment operators ******************* */
    /* ************************************************************ */
    /**
     * \brief Copies elements of the provided vector to elements of this field.
     * @param other Reference vector.
     */
    inline void operator=(const std::vector<T>& other)
    {
#ifndef NDEBUG
        assertMsg(
            _nj == other.size(),
            "The reference vector has more/less elements than this field!");
#endif

        for (Index_t i = 0; i < _ni; ++i) {
            for (Index_t j = 0; j < _nj; ++j) {
                operator()(i, j) = other[j];
            }
        }
    }

    /**
     * \brief Copies elements of the provided field to elements of this field.
     * \note \e this field will be resized according to the \e other field.
     * @param other Reference field.
     * @return Reference to \e this field.
     */
    inline Field<T>& operator=(const Field<T>& other)
    {
#ifndef NDEBUG
//        assertMsg(getDimensions() == other.getDimensions(),
//                "A mismatch between dimensions of the reference "
//                        "and this fields!");
//
//        assertMsg(getSize() == other.getSize(),
//                        "A mismatch between dimensions of the reference "
//                                "and this fields!");
#endif

        if (other.getSize() == 0) {
            clear();
        } else {
            allocationCopy(other);
            for (Index_t n = 0; n < getSize(); ++n)
                operator[](n) = other[n];
        }
        return *this;
    }

    /**
     * \brief Adds elements of the provided vector to all elements of the field.
     * @return Reference to \e this field.
     */
    inline Field<T>& operator+=(const std::vector<T>& other)
    {
#ifndef NDEBUG
        assertMsg(_nj == other.size(),
                  "A mismatch between the size of the reference vector "
                  "and this field!");
#endif

        for (Index_t i = 0; i < _ni; ++i) {
            for (Index_t j = 0; j < _nj; ++j) {
                operator()(i, j) += other[j];
            }
        }
        return *this;
    }

    /**
     * \brief Subtracts elements of the provided vector from all elements of the
     *        field.
     * @return Reference to \e this field.
     */
    inline Field<T>& operator-=(const std::vector<T>& other)
    {
#ifndef NDEBUG
        assertMsg(_nj == other.size(),
                  "A mismatch between the size of the reference vector "
                  "and this field!");
#endif

        for (Index_t i = 0; i < _ni; ++i) {
            for (Index_t j = 0; j < _nj; ++j) {
                operator()(i, j) -= other[j];
            }
        }
        return *this;
    }

    /**
     * \brief Add elements of the provided field to elements of \e this field.
     * \note Fields should have same sizes.
     * @return Reference to \e this field.
     */
    inline Field<T>& operator+=(const Field<T>& other)
    {
#ifndef NDEBUG
        assertMsg(getSize() == other.getSize(),
                  "A mismatch between the size of the reference field "
                  "and this field!");
#endif

        for (Index_t i = 0; i < _ni; ++i) {
            for (Index_t j = 0; j < _nj; ++j) {
                for (Index_t k = 0; k < _nk; ++k) {
                    operator()(i, j, k) += other(i, j, k);
                }
            }
        }
        return *this;
    }

    /**
     * \brief Scales all elements of \e this field by \e value.
     * @param value Scaling factor.
     * @return Reference to \e this field.
     */
    inline Field<T>& operator*=(const T value)
    {
        for (Index_t i = 0; i < _ni; ++i) {
            for (Index_t j = 0; j < _nj; ++j) {
                for (Index_t k = 0; k < _nk; ++k) {
                    operator()(i, j, k) *= value;
                }
            }
        }
        return *this;
    }

    /**
     * \brief Divides all elements of \e this field by \e value.
     * @param value Division factor.
     * @return Reference to \e this field.
     */
    inline Field<T>& operator/=(const T value)
    {
        return operator*=(1 / value);
    }

    /* ************************************************************ */
    /* ****************** Mathematical operators ****************** */
    /* ************************************************************ */
    /**
     * \brief Subtracts elements of \e other field form elements of \e this
     * field.
     * @param other Reference field.
     */
    inline Field<T> operator-(const Field<T>& other) const
    {
        Field<T> res;

        res.allocationCopy(*this);

#ifndef NDEBUG
        assertMsg(getSize() == other.getSize(),
                  "A mismatch between the size of the reference field "
                  "and this field!");
#endif

        for (Index_t i = 0; i < _ni; ++i) {
            for (Index_t j = 0; j < _nj; ++j) {
                for (Index_t k = 0; k < _nk; ++k) {
                    res(i, j, k) = operator()(i, j, k) - other(i, j, k);
                }
            }
        }

        return res;
    }

    /**
     * \brief Adds elements of \e other field to elements of \e this field.
     * @param other Reference field.
     */
    inline Field<T> operator+(const Field<T>& other) const
    {
        Field<T> res;

        res.allocationCopy(*this);

#ifndef NDEBUG
        assertMsg(getSize() == other.getSize(),
                  "A mismatch between the size of the reference field "
                  "and this field!");
#endif

        for (Index_t i = 0; i < _ni; ++i) {
            for (Index_t j = 0; j < _nj; ++j) {
                for (Index_t k = 0; k < _nk; ++k) {
                    res(i, j, k) = operator()(i, j, k) + other(i, j, k);
                }
            }
        }

        return res;
    }

    /**
     * \brief Multiplies elements of \e this field by elements of \e other
     * field.
     * @param other Reference field.
     */
    inline Field<T> operator*(const Field<T>& other) const
    {
        Field<T> res;

        res.allocationCopy(*this);

#ifndef NDEBUG
        assertMsg(getSize() == other.getSize(),
                  "A mismatch between the size of the reference field "
                  "and this field!");
#endif

        for (Index_t i = 0; i < _ni; ++i) {
            for (Index_t j = 0; j < _nj; ++j) {
                for (Index_t k = 0; k < _nk; ++k) {
                    res(i, j, k) = operator()(i, j, k) * other(i, j, k);
                }
            }
        }

        return res;
    }

    /**
     * \brief Divides elements of \e this field by elements of \e other field.
     * @param other Reference field.
     */
    inline Field<T> operator/(const Field<T>& other) const
    {
        // No need to duplicate this functionality
        return operator*(1 / other);
    }

    /**
     * \brief Subtracts reference value from \e this field.
     * @param value Reference value.
     * @return Copy of the result field.
     */
    inline Field<T> operator-(const T value) const
    {
        Field<T> res;

        res.allocationCopy(*this);

        for (Index_t i = 0; i < _ni; ++i) {
            for (Index_t j = 0; j < _nj; ++j) {
                for (Index_t k = 0; k < _nk; ++k) {
                    res(i, j, k) = operator()(i, j, k) - value;
                }
            }
        }

        return res;
    }

    /**
     * \brief Adds reference value to \e this field.
     * @param value Reference value.
     * @return Copy of the result field.
     */
    inline Field<T> operator+(const T value) const
    {
        Field<T> res;

        res.allocationCopy(*this);

        for (Index_t i = 0; i < _ni; ++i) {
            for (Index_t j = 0; j < _nj; ++j) {
                for (Index_t k = 0; k < _nk; ++k) {
                    res(i, j, k) = operator()(i, j, k) + value;
                }
            }
        }

        return res;
    }

    /**
     * \brief Scales \e this field.
     * @param value Scaling factor.
     * @return Copy of scaled field.
     */
    inline Field<T> operator*(const T value) const
    {
        Field<T> res;

        res.allocationCopy(*this);

        for (Index_t i = 0; i < _ni; ++i) {
            for (Index_t j = 0; j < _nj; ++j) {
                for (Index_t k = 0; k < _nk; ++k) {
                    res(i, j, k) = operator()(i, j, k) * value;
                }
            }
        }

        return res;
    }

    /**
     * \brief Scales \e this field.
     * @param value Scaling factor.
     * @return Copy of scaled field.
     */
    inline Field<T> operator/(const T value) const
    {
        // No need to duplicate this functionality
        return operator*(1 / value);
    }

    /* ************************************************************ */
    /* ************** Other mathematical operations *************** */
    /* ************************************************************ */

    /**
     * \brief Calculates dot product between two fields.
     * \note Both fields should have same size.
     * @param other Reference field.
     * @return Result of dot product.
     */
    inline T dot(const Field<T>& other) const
    {
#ifndef NDEBUG
        assertMsg(getSize() == other.getSize(),
                  "A mismatch between the size of the reference field "
                  "and this field!");
#endif

        T res;
        res = 0;
        for (Index_t n = 0, end = getSize(); n < end; ++n) {
            res += operator[](n) * other[n];
        }
        return res;
    }

    /**
     * \brief Appends \e other field to \e this field.
     * @param other Reference field.
     */
    inline void append(const Field<T>& other)
    {
#ifndef NDEBUG
        assertMsg(other.getDimensions() != 0,
                  "Dimensions of the reference field cannot be zero!");
        if (!isEmpty())
            assertMsg(_nj == other.getNj(),
                      "The reference field has incompatible number of elements "
                      "in j-th "
                      "direction! _nj = " +
                          std::to_string(_nj) +
                          ", other.getNj() = " + std::to_string(other.getNj()));
#endif

        Index_t data_orig_size = (Index_t)data.size();

        if (isEmpty()) {
            _nk = 1;
            _nj = other.getNj();
            countDimensions(_ni, _nj, _nk);
        }

        _ni += other.getNi();
        data.resize(data_orig_size + other.getSize());

        std::copy(other.getData(), other.getData() + other.getSize(),
                  data.begin() + data_orig_size);
    }

    /**
     * \brief Appends slice \e i from the \e other field to \e this field.
     * @param other Reference field.
     * @param i Index of the slice of \e other in i-th direction.
     */
    inline void append(const Field<T>& other, const Index_t i)
    {
#ifndef NDEBUG
        assertMsg(other.getDimensions() != 0,
                  "Dimensions of the reference field cannot be zero!");
        if (!isEmpty())
            assertMsg(_nj == other.getNj(),
                      "The reference field has incompatible number of elements "
                      "in j-th "
                      "direction! _nj = " +
                          std::to_string(_nj) +
                          ", other.getNj() = " + std::to_string(other.getNj()));
        assertMsg(i < other.getNi(),
                  "The specified index is greater than the field size! "
                  "i = " +
                      std::to_string(i) +
                      ", other.getNi() = " + std::to_string(other.getNi()));
#endif

        Index_t data_orig_size = (Index_t)data.size();
        Index_t start_pos_other = i * (Index_t)other.getNj();

        if (isEmpty()) {
            _nk = 1;
            _nj = other.getNj();
            countDimensions(_ni, _nj, _nk);
        }

        incrementNi();

        data.resize(data_orig_size + other.getNj());

        copy(other.getData() + start_pos_other,
             other.getData() + start_pos_other + other.getNj(),
             data.begin() + data_orig_size);
    }

    /**
     * \brief Appends \e other vector to \e this field.
     * \note the \e other vector can be \e std::vector of \e Eigen::VectoXd.
     * @param other Reference field.
     */
    template <typename D>
    inline void appendVector(const D& other)
    {
        Index_t data_orig_size = (Index_t)data.size();
        Index_t other_size = (Index_t)other.size();

        incrementNi();
        if (_nj == 0) _nj = other_size;
        if (_nk == 0) _nk = 1;
        if (_dimensions == 0) countDimensions(_ni, _nj, _nk);

        data.resize(data_orig_size + other_size);

        copy(other.data(), other.data() + other_size,
             data.begin() + data_orig_size);
    }
    
    /**
     * \brief Appends \e value to the end of \e this field in i-th direction.
     * @param value Reference value.
     */
    inline void appendScalarAsSlice(const T& value)
    {
        Index_t ni_orig = getNi();

        resize(ni_orig + 1, getNj(), 1, false);

        for(Index_t j = 0; j < getNj(); ++j)
        operator()(ni_orig, j) = value;
    }

    /**
     * \brief Deletes indicated slice in i-th direction.
     * \warning This operation is computationally expensive.
     * @param i Index in i-th direction.
     */
    inline void deleteSlice(const Index_t i)
    {
        if (isEmpty()) return;

#ifndef NDEBUG
        assertMsg(i < getNi(),
                  "The specified index is greater than the field size! "
                  "i = " +
                      std::to_string(i) +
                      ", getNi() = " + std::to_string(getNi()));
#endif
        data.erase(data.begin() + i * getNj(),
                   data.begin() + (i + 1) * getNj());
        reduceNi();
        
        // Flush all data if it was the last row
        if (getNi() == 0)
            clear();
    }

    /**
     * \brief Delete indicated slice in vertical direction.
     * \warning This operation is computationally expensive.
     * @param j Index in j-th direction.
     */
    inline void deleteSliceV(const Index_t j)
    {
        if (isEmpty()) return;

#ifndef NDEBUG
        assertMsg(j < getNj(),
                  "The specified index is greater than the field size! "
                  "j = " +
                      std::to_string(j) +
                      ", getNj() = " + std::to_string(getNj()));
#endif
        Index_t pos = j + getNj() * (getNi() - 1);
        for (int n = pos; n >= 0; n -= getNj()) {
            data.erase(data.begin() + n);
        }
        reduceNj();
        
        // Flush all data if it was the last column
        if (getNj() == 0)
            clear();
    }
    
    inline T getMaxAbsElt() const
    {
        T max_abs = (T)0;
        for (Index_t n = 0; n < getSize(); ++n) {
            T abs = std::fabs(operator[](n));
            if (abs > max_abs) {
                max_abs = abs;
            }
        }
        return max_abs;
    }
    
    inline T getMaxAbsEltInSlice(const Index_t i) const
    {
#ifndef NDEBUG
        assertMsg(i < getNi(),
                  "The specified index is greater than the field size! "
                  "i = " +
                      std::to_string(i) +
                      ", getNi() = " + std::to_string(getNi()));
#endif
        
        T max_abs = (T)0;
        for (Index_t j = 0; j < getNj(); ++j) {
            T abs = std::fabs(operator()(i, j));
            if (abs > max_abs) {
                max_abs = abs;
            }
        }
        return max_abs;
    }
    
    inline T getMean() const
    {
        T res = (T)0;
        for(Index_t n = 0; n < getSize(); ++n) {
            res += operator[](n);
        }
        return res / getSize();
    }
    
    inline T getMaxElt() const
    {
        return *(std::max_element(data.begin(), data.end()));
    }

    inline T getMinElt() const
    {
        return *(std::min_element(data.begin(), data.end()));
    }
    
    /**
     * \brief Clean up the field.
     */
    inline void clear()
    {
        data.clear();
        _ni = _nj = _nk = 0;
        _dimensions = 0;
        _ni_times_nj = 0;
        _nj_times_nk = 0;
    }

    // For debugging
    void print() const
    {
        io::LogManager log_man;
        
        log_man << "\n";
        for(Index_t i = 0; i < getNi(); ++i) {
            for(Index_t j = 0; j < getNj(); ++j) {
                log_man << operator()(i, j) << " ";
            }
            log_man << "\n";
        }
        log_man << "\n";
    }
    
    // For debugging
    void printSizes() const
    {
        io::LogManager log_man;
        
        log_man << "getSize() = " << getSize() << "\n";
        log_man << "getNi() = " << getNi() << "\n";
        log_man << "getNj() = " << getNj() << "\n";
    }
    
protected:
    /**
     * \brief Copy allocation pattern from the provided field.
     * @param other Reference field.
     */
    inline void allocationCopy(const Field<T>& other)
    {
        if (other.isEmpty()) {
            clear();
            return;
        }
        resize(other.getNi(), other.getNj(), other.getNk(), false);
    }

    inline uint8_t countDimensions(const Index_t ni, const Index_t nj,
                                   const Index_t nk)
    {
        uint8_t dimensions = 0;
        dimensions += ni != 1 ? 1 : 0;
        dimensions += nj != 1 ? 1 : 0;
        dimensions += nk != 1 ? 1 : 0;

        if (ni == nj && nj == nk && nk == 1)
            dimensions = 1;
        
        return dimensions;
    }

    inline void updateNiTimesNj()
    {
        _ni_times_nj = _ni * _nj;
    }

    inline void updateNjTimesNk()
    {
        _nj_times_nk = _nj * _nk;
    }

    inline void incrementNi()
    {
        ++_ni;
        updateNiTimesNj();
    }

    inline void reduceNi()
    {
        --_ni;
        updateNiTimesNj();
    }

    inline void reduceNj()
    {
        --_nj;
        updateNiTimesNj();
    }

protected:
    std::vector<T> data;   //!< Stores ND field in a form of
                           //!< adjacency list).
    Index_t _ni;           //!< Number of elements in i-th direction.
    Index_t _nj;           //!< Number of elements in j-th direction.
    Index_t _nk;           //!< Number of elements in k-th direction.
    Index_t _ni_times_nj;  //!< Multiplication of _ni and _nj.
    Index_t _nj_times_nk;  //!< Multiplication of _nj and _nk.
    uint8_t _dimensions;   //!< Number of dimensions (1, 2 or 3).
};

} /* namespace gpr */

#endif /* BACKEND_FIELD_H_ */
