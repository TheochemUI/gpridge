#ifndef DATA_TYPES_EIGENHELPERS_H_
#define DATA_TYPES_EIGENHELPERS_H_

#include <Eigen/Core>
#include <cmath>

#include "../backend/Macros.h"

namespace gpr {

// ============================================================
// Matrix mutation helpers (namespace gpr::field)
// ============================================================
namespace field {

template <typename Derived>
inline void appendRows(Eigen::PlainObjectBase<Derived>& mat,
                       const Eigen::PlainObjectBase<Derived>& other)
{
    if (other.rows() == 0) return;
    if (mat.size() == 0) {
        mat = other;
        return;
    }
    const Eigen::Index oldRows = mat.rows();
    mat.conservativeResize(oldRows + other.rows(), mat.cols());
    mat.bottomRows(other.rows()) = other;
}

template <typename Derived>
inline void appendRow(Eigen::PlainObjectBase<Derived>& mat,
                      const Eigen::PlainObjectBase<Derived>& other,
                      Eigen::Index i)
{
    if (mat.size() == 0) {
        mat.resize(1, other.cols());
        mat.row(0) = other.row(i);
        return;
    }
    const Eigen::Index oldRows = mat.rows();
    mat.conservativeResize(oldRows + 1, mat.cols());
    mat.row(oldRows) = other.row(i);
}

template <typename Derived>
inline void appendScalarAsRow(Eigen::PlainObjectBase<Derived>& mat,
                              typename Derived::Scalar value)
{
    const Eigen::Index oldRows = mat.rows();
    mat.conservativeResize(oldRows + 1, mat.cols());
    mat.row(oldRows).setConstant(value);
}

template <typename Derived>
inline void deleteRow(Eigen::PlainObjectBase<Derived>& mat, Eigen::Index i)
{
    if (mat.rows() == 0) return;
    const Eigen::Index rows = mat.rows();
    const Eigen::Index cols = mat.cols();
    if (i < rows - 1) {
        mat.block(i, 0, rows - i - 1, cols) =
            mat.block(i + 1, 0, rows - i - 1, cols);
    }
    mat.conservativeResize(rows - 1, cols);
}

template <typename Derived>
inline void deleteColumn(Eigen::PlainObjectBase<Derived>& mat, Eigen::Index j)
{
    if (mat.cols() == 0) return;
    const Eigen::Index rows = mat.rows();
    const Eigen::Index cols = mat.cols();
    if (j < cols - 1) {
        mat.block(0, j, rows, cols - j - 1) =
            mat.block(0, j + 1, rows, cols - j - 1);
    }
    mat.conservativeResize(rows, cols - 1);
}

template <typename Derived>
inline void appendVector(Eigen::PlainObjectBase<Derived>& mat,
                         const Eigen::VectorXd& vec)
{
    if (mat.size() == 0) {
        mat.resize(1, vec.size());
        for (Eigen::Index n = 0; n < vec.size(); ++n)
            mat(0, n) = vec(n);
        return;
    }
    const Eigen::Index oldRows = mat.rows();
    mat.conservativeResize(oldRows + 1, mat.cols());
    for (Eigen::Index n = 0; n < mat.cols(); ++n)
        mat(oldRows, n) = vec(n);
}

/// Flat dot product: treat a FieldMatrixd as a 1-D vector and compute dot(a,
/// b).
template <typename DerivedA, typename DerivedB>
inline double flatDot(const Eigen::MatrixBase<DerivedA>& a,
                      const Eigen::MatrixBase<DerivedB>& b)
{
    return Eigen::Map<const Eigen::VectorXd>(a.derived().data(), a.size())
        .dot(Eigen::Map<const Eigen::VectorXd>(b.derived().data(), b.size()));
}

}  // namespace field

// ============================================================
// Coord-like 3D access helpers (namespace gpr::coord)
// ============================================================
namespace coord {

inline Eigen::Vector3d at(const FieldMatrixd& mat, Index_t i)
{
    const double* p = mat.data() + 3 * static_cast<Eigen::Index>(i);
    return Eigen::Vector3d(p[0], p[1], p[2]);
}

inline Eigen::Vector3d at(const FieldMatrixd& mat, Index_t row, Index_t col)
{
    Eigen::Index idx = 3 * static_cast<Eigen::Index>(col) +
                       mat.cols() * static_cast<Eigen::Index>(row);
    const double* p = mat.data() + idx;
    return Eigen::Vector3d(p[0], p[1], p[2]);
}

inline void set(FieldMatrixd& mat, Index_t i, const Eigen::Vector3d& vec)
{
    double* p = mat.data() + 3 * static_cast<Eigen::Index>(i);
    p[0] = vec(0);
    p[1] = vec(1);
    p[2] = vec(2);
}

inline void set(FieldMatrixd& mat, Index_t row, Index_t col,
                const Eigen::Vector3d& vec)
{
    Eigen::Index idx = 3 * static_cast<Eigen::Index>(col) +
                       mat.cols() * static_cast<Eigen::Index>(row);
    double* p = mat.data() + idx;
    p[0] = vec(0);
    p[1] = vec(1);
    p[2] = vec(2);
}

inline Index_t numPoints(const FieldMatrixd& mat)
{
    return static_cast<Index_t>(mat.size() / 3);
}

inline void appendVector3D(FieldMatrixd& mat, const Eigen::Vector3d& vec)
{
    Eigen::Index oldCols = mat.cols();
    Eigen::Index ni = mat.rows() > 0 ? mat.rows() : 1;
    Eigen::Index nj = oldCols + 3;

    FieldMatrixd tmp = mat;
    mat.resize(ni, nj);
    mat.setZero();

    // Copy old data
    if (tmp.size() > 0) {
        mat.block(0, 0, tmp.rows(), tmp.cols()) = tmp;
    }

    // Write new vector for each row
    for (Eigen::Index i = 0; i < ni; ++i) {
        set(mat, static_cast<Index_t>(i), static_cast<Index_t>(oldCols / 3),
            vec);
    }
}

inline void deleteColumnAt(FieldMatrixd& mat, Index_t j)
{
    field::deleteColumn(mat, 3 * static_cast<Eigen::Index>(j) + 2);
    field::deleteColumn(mat, 3 * static_cast<Eigen::Index>(j) + 1);
    field::deleteColumn(mat, 3 * static_cast<Eigen::Index>(j));
}

inline void normalizeRow(FieldMatrixd& mat, Index_t i)
{
    double norm = 0.;
    Index_t npts = numPoints(mat);
    for (Index_t j = 0; j < npts; ++j) {
        Eigen::Vector3d v = at(mat, i, j);
        norm += v.dot(v);
    }
    norm = std::sqrt(norm);
    double norm_rec = 1. / norm;
    for (Eigen::Index n = 0; n < mat.size(); ++n) {
        *(mat.data() + n) *= norm_rec;
    }
}

}  // namespace coord

}  // namespace gpr

#endif  // DATA_TYPES_EIGENHELPERS_H_
