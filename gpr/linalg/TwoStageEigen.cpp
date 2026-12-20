#include "TwoStageEigen.h"

#include "CanonicalEigen.h"

// These are the Fortran symbols the build linked. EIGEN_USE_LAPACKE selects
// Eigen's solvers and, from Eigen 5, also declares these entries. dlarft's
// reflector matrix is const there; the Fortran ABI is unchanged.
extern "C" {
void dgeqrf_(int*, int*, double*, int*, double*, double*, int*, int*);
void dlarft_(char*, char*, int*, int*, const double*, int*, const double*,
             double*, int*);
void dlarfb_(char*, char*, char*, char*, int*, int*, int*, const double*, int*,
             const double*, int*, double*, int*, double*, int*);
void dsbevd_(char*, char*, int*, int*, double*, int*, double*, double*, int*,
             double*, int*, int*, int*, int*);
}

namespace gpr::linalg {

namespace {

/// Semibandwidth for stage one. Wider bands push more of the reduction
/// into the BLAS3 panel update, which is the point, but leave dsbevd a
/// harder band problem; 64 is the usual middle of that trade and is a
/// multiple of the cache line for double.
/// Swept at n=1500 on one rank: 16 -> 0.758 s, 32 -> 0.681, 48 -> 0.676,
/// 64 -> 0.683, 96 -> 0.690. The trade is flat across the whole range
/// because stage two is bound by dsbtrd's Givens rotations either way,
/// so this is not a tuning knob and is not exposed as one.
constexpr int kSemiBandwidth = 64;

int queryGeqrfWork(int m, int n, double* a, int lda, double* tau)
{
    double q = 0.0;
    int lwork = -1;
    int info = 0;
    dgeqrf_(&m, &n, a, &lda, tau, &q, &lwork, &info);
    if (info != 0) return -1;
    return std::max(1, static_cast<int>(q));
}

}  // namespace

bool TwoStageEigenLib::allEigenpairs(const Eigen::MatrixXd& sym,
                                     Eigen::Index min_order,
                                     Eigen::VectorXd& evals,
                                     Eigen::MatrixXd& evecs) const
{
    if (!available()) return false;
    if (sym.rows() != sym.cols()) return false;
    const Eigen::Index n_idx = sym.rows();
    if (n_idx < min_order) return false;
    if (n_idx > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return false;
    int n = static_cast<int>(n_idx);
    // A band wider than the matrix is just the dense problem again.
    // LAPACK takes these integers by pointer, so they are not const.
    int kd = std::min(kSemiBandwidth, std::max(1, n - 1));

    Eigen::MatrixXd a = sym;
    // Q1 accumulates stage-one reflectors so stage-three can carry the
    // band eigenvectors back to the original basis.
    Eigen::MatrixXd q1 = Eigen::MatrixXd::Identity(n, n);

    std::vector<double> tau(static_cast<std::size_t>(std::max(1, n)));
    std::vector<double> work;
    std::vector<double> tfac;

    for (int j = 0; j + kd < n; j += kd) {
        int rows = n - (j + kd);  // rows strictly below the band
        int cols = std::min(kd, n - j - kd);
        if (rows <= 0 || cols <= 0) break;

        double* panel =
            a.data() + static_cast<std::ptrdiff_t>(j) * n + (j + kd);
        int lda = n;

        int lw = queryGeqrfWork(rows, cols, panel, lda, tau.data());
        if (lw < 0) return false;
        work.resize(static_cast<std::size_t>(lw));
        int info = 0;
        dgeqrf_(&rows, &cols, panel, &lda, tau.data(), work.data(), &lw, &info);
        if (info != 0) return false;

        // One triangular factor for the whole panel; both sides and the Q1
        // accumulation reuse it.
        tfac.assign(static_cast<std::size_t>(cols) * cols, 0.0);
        char F = 'F', C = 'C';
        ::dlarft_(&F, &C, &rows, &cols, panel, &lda, tau.data(), tfac.data(),
                  &cols);

        // The reflector acts on index set S = [j+kd, n). The similarity
        // A <- Q^T A Q therefore touches every entry with a row or a
        // column in S. Columns left of j are already zero on those rows
        // from earlier panels, and columns [j, j+cols) are the panel that
        // dgeqrf just overwrote, so the update starts at j+cols -- NOT at
        // j+kd. Those two differ whenever the panel is narrower than the
        // semi-bandwidth, which is what the final panel is for any order
        // that is not a multiple of it; skipping that gap leaves a block
        // untransformed and the eigenvalues wrong in the third decimal.
        int off = j + cols;
        int span = n - off;  // columns (left apply) / rows (right)
        double* lblk =
            a.data() + static_cast<std::ptrdiff_t>(off) * n + (j + kd);
        double* rblk = a.data() + static_cast<std::ptrdiff_t>(j + kd) * n + off;
        char L = 'L', R = 'R', T = 'T', N = 'N';
        // dlarfb's workspace is ldwork x k, ldwork being C's n for a left
        // apply and its m for a right one. n x cols covers every call here.
        work.resize(static_cast<std::size_t>(n) * cols);

        ::dlarfb_(&L, &T, &F, &C, &rows, &span, &cols, panel, &lda, tfac.data(),
                  &cols, lblk, &lda, work.data(), &span);
        ::dlarfb_(&R, &N, &F, &C, &span, &rows, &cols, panel, &lda, tfac.data(),
                  &cols, rblk, &lda, work.data(), &span);

        // Two one-sided applications leave asymmetry at roundoff; the
        // band extraction below reads one triangle, so make the two
        // agree rather than silently preferring the lower one.
        Eigen::Block<Eigen::MatrixXd> tb = a.block(j + kd, j + kd, rows, rows);
        tb = 0.5 * (tb + tb.transpose().eval());

        // Carry the same reflectors into Q1.
        double* q1c = q1.data() + static_cast<std::ptrdiff_t>(j + kd) * n;
        ::dlarfb_(&R, &N, &F, &C, &n, &rows, &cols, panel, &lda, tfac.data(),
                  &cols, q1c, &lda, work.data(), &n);
    }

    // Lower-triangular band storage: AB(i - j, j) = A(i, j), j <= i <= j+kd.
    int ldab = kd + 1;
    std::vector<double> ab(static_cast<std::size_t>(ldab) * n, 0.0);
    for (int j = 0; j < n; ++j) {
        const int hi = std::min(j + kd, n - 1);
        for (int i = j; i <= hi; ++i) {
            ab[static_cast<std::size_t>(j) * ldab + (i - j)] = a(i, j);
        }
    }

    Eigen::VectorXd values(n);
    Eigen::MatrixXd z(n, n);
    char jobz = 'V', uplo = 'L';
    int lwork = -1, liwork = -1, info = 0;
    double wq = 0.0;
    int iwq = 0;
    ::dsbevd_(&jobz, &uplo, &n, &kd, ab.data(), &ldab, values.data(), z.data(),
              &n, &wq, &lwork, &iwq, &liwork, &info);
    if (info != 0) return false;
    // DSBEVD computes LWORK and LIWORK with 32-bit integers. For JOBZ='V'
    // those sizes are 1+5*n+2*n*n and 3+5*n. From n = 32767 the workspace
    // query wraps: it comes back negative, or as a small positive that is
    // not the real length. Casting that and allocating it overruns the
    // buffer. A size that does not fit in the int passed back to LAPACK
    // cannot be used, so this path reports failure and leaves the outputs
    // untouched.
    const double min_lwork =
        n <= 1 ? 1.0
               : 1.0 + 5.0 * static_cast<double>(n) +
                     2.0 * static_cast<double>(n) * static_cast<double>(n);
    const double min_liwork = n <= 1 ? 1.0 : 3.0 + 5.0 * static_cast<double>(n);
    if (!(wq >= min_lwork) ||
        wq > static_cast<double>(std::numeric_limits<int>::max()) ||
        !(static_cast<double>(iwq) >= min_liwork))
        return false;
    lwork = static_cast<int>(wq);
    liwork = iwq;
    std::vector<double> dwork(static_cast<std::size_t>(lwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    ::dsbevd_(&jobz, &uplo, &n, &kd, ab.data(), &ldab, values.data(), z.data(),
              &n, dwork.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0) return false;

    // Stage three. dsbevd returns eigenvalues ascending, so the product
    // inherits that ordering and matches the one-stage contract. The
    // signs and any near-tie order are then fixed, so a reference LAPACK
    // and OpenBLAS hand the caller the same basis.
    Eigen::MatrixXd vectors = q1 * z;
    if (!values.allFinite() || !vectors.allFinite()) return false;
    canonicalizeEigenpairs(values, vectors);
    evals = values;
    evecs = vectors;
    return true;
}

}  // namespace gpr::linalg
