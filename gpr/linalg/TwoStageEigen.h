#pragma once
/// Two-stage symmetric eigensolver: full -> banded -> eigenpairs.
///
/// One-stage reduction (LAPACK dsytrd, reached through dsyevr) spends its
/// time in dsymv, a matrix-VECTOR product. That is bandwidth-bound, and a
/// live profile of a Baker cell put dsymv at 56% of the run once MPI wait
/// was removed. The two-stage form exists to replace it: reducing to a
/// BAND first can be done with matrix-MATRIX products, which are not
/// bandwidth-bound.
///
/// Only stage one is written here. LAPACK already ships the rest and,
/// unlike its *_2stage drivers, dsbevd supports JOBZ='V', so the band
/// eigenproblem and its eigenvectors come from the library:
///
///   stage 1   full -> band, blocked Householder      (this file, BLAS3)
///   stage 2   band -> eigenpairs                     (dsbevd)
///   stage 3   back-transform Z through stage 1       (dlarfb, BLAS3)
///
/// The trailing update applies the block reflector from both sides
/// rather than using the symmetric dsyr2k form. That costs about twice
/// the flops of the symmetry-exploiting update, and is still the right
/// trade here because the point is to leave BLAS2 behind. The result is
/// symmetrized explicitly, since applying the two sides separately
/// leaves asymmetry at roundoff.
///
/// The reflector block is built with dlarft and applied with dlarfb
/// directly, not through dormqr. dormqr takes its blocked path only when
/// ILAENV's block size is strictly smaller than the number of reflectors
/// k; a panel k chosen to equal that block size sends every update to
/// the unblocked dorm2r, which applies reflectors one at a time through
/// dger. Calling dlarfb makes the panel width a property of this file
/// rather than of a tuning table that can be equal to it.

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace gpr::linalg {

class TwoStageEigenLib {
public:
    static TwoStageEigenLib& instance()
    {
        static TwoStageEigenLib lib;
        return lib;
    }

    /// The symbols are the LAPACK the build linked. There is no runtime
    /// search of liblapack.so.
    bool available() const noexcept
    {
        return true;
    }

    /// Ascending eigenpairs of a symmetric matrix. Returns false when the
    /// problem is too small for the band form to pay, or any LAPACK call
    /// reports failure; every caller must keep its existing one-stage path
    /// for those cases.
    bool allEigenpairs(const Eigen::MatrixXd& sym, Eigen::Index min_order,
                       Eigen::VectorXd& evals, Eigen::MatrixXd& evecs) const;

private:
    TwoStageEigenLib() = default;
};

}  // namespace gpr::linalg
