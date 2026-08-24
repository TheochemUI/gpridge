#include "TwoStageEigen.h"

namespace gpr::linalg {

namespace {

/// Semibandwidth for stage one. Wider bands push more of the reduction
/// into the BLAS3 panel update, which is the point, but leave dsbevd a
/// harder band problem; 64 is the usual middle of that trade and is a
/// multiple of the cache line for double.
constexpr int kSemiBandwidth = 64;

int queryGeqrfWork(TwoStageEigenLib::dgeqrf_t f, int m, int n, double* a,
                   int lda, double* tau)
{
    double q = 0.0;
    int lwork = -1;
    int info = 0;
    f(&m, &n, a, &lda, tau, &q, &lwork, &info);
    if (info != 0) return -1;
    return std::max(1, static_cast<int>(q));
}

int queryOrmqrWork(TwoStageEigenLib::dormqr_t f, const char* side,
                   const char* trans, int m, int n, int k, const double* a,
                   int lda, const double* tau, double* c, int ldc)
{
    double q = 0.0;
    int lwork = -1;
    int info = 0;
    f(side, trans, &m, &n, &k, a, &lda, tau, c, &ldc, &q, &lwork, &info);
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
    const int n = static_cast<int>(n_idx);
    // A band wider than the matrix is just the dense problem again.
    const int kd = std::min(kSemiBandwidth, std::max(1, n - 1));

    Eigen::MatrixXd a = sym;
    // Q1 accumulates stage-one reflectors so stage-three can carry the
    // band eigenvectors back to the original basis.
    Eigen::MatrixXd q1 = Eigen::MatrixXd::Identity(n, n);

    std::vector<double> tau(static_cast<std::size_t>(std::max(1, n)));
    std::vector<double> work;

    for (int j = 0; j + kd < n; j += kd) {
        const int rows = n - (j + kd);        // rows strictly below the band
        const int cols = std::min(kd, n - j - kd);
        if (rows <= 0 || cols <= 0) break;

        double* panel = a.data() + static_cast<std::ptrdiff_t>(j) * n
                        + (j + kd);
        const int lda = n;

        int lw = queryGeqrfWork(dgeqrf_, rows, cols, panel, lda, tau.data());
        if (lw < 0) return false;
        work.resize(static_cast<std::size_t>(lw));
        int info = 0;
        dgeqrf_(&rows, &cols, panel, &lda, tau.data(), work.data(), &lw,
                &info);
        if (info != 0) return false;

        // Trailing symmetric block, updated from both sides.
        double* trail = a.data() + static_cast<std::ptrdiff_t>(j + kd) * n
                        + (j + kd);
        const char L = 'L', R = 'R', T = 'T', N = 'N';
        lw = queryOrmqrWork(dormqr_, &L, &T, rows, rows, cols, panel, lda,
                            tau.data(), trail, lda);
        if (lw < 0) return false;
        work.resize(static_cast<std::size_t>(lw));
        dormqr_(&L, &T, &rows, &rows, &cols, panel, &lda, tau.data(), trail,
                &lda, work.data(), &lw, &info);
        if (info != 0) return false;

        lw = queryOrmqrWork(dormqr_, &R, &N, rows, rows, cols, panel, lda,
                            tau.data(), trail, lda);
        if (lw < 0) return false;
        work.resize(static_cast<std::size_t>(lw));
        dormqr_(&R, &N, &rows, &rows, &cols, panel, &lda, tau.data(), trail,
                &lda, work.data(), &lw, &info);
        if (info != 0) return false;

        // Two one-sided applications leave asymmetry at roundoff; the
        // band extraction below reads one triangle, so make the two
        // agree rather than silently preferring the lower one.
        Eigen::Block<Eigen::MatrixXd> tb = a.block(j + kd, j + kd, rows, rows);
        tb = 0.5 * (tb + tb.transpose().eval());

        // Carry the same reflectors into Q1.
        double* q1c = q1.data() + static_cast<std::ptrdiff_t>(j + kd) * n;
        lw = queryOrmqrWork(dormqr_, &R, &N, n, rows, cols, panel, lda,
                            tau.data(), q1c, lda);
        if (lw < 0) return false;
        work.resize(static_cast<std::size_t>(lw));
        dormqr_(&R, &N, &n, &rows, &cols, panel, &lda, tau.data(), q1c, &lda,
                work.data(), &lw, &info);
        if (info != 0) return false;
    }

    // Lower-triangular band storage: AB(i - j, j) = A(i, j), j <= i <= j+kd.
    const int ldab = kd + 1;
    std::vector<double> ab(static_cast<std::size_t>(ldab) * n, 0.0);
    for (int j = 0; j < n; ++j) {
        const int hi = std::min(j + kd, n - 1);
        for (int i = j; i <= hi; ++i) {
            ab[static_cast<std::size_t>(j) * ldab + (i - j)] = a(i, j);
        }
    }

    evals.resize(n);
    Eigen::MatrixXd z(n, n);
    const char jobz = 'V', uplo = 'L';
    int lwork = -1, liwork = -1, info = 0;
    double wq = 0.0;
    int iwq = 0;
    dsbevd_(&jobz, &uplo, &n, &kd, ab.data(), &ldab, evals.data(), z.data(),
            &n, &wq, &lwork, &iwq, &liwork, &info);
    if (info != 0) return false;
    lwork = std::max(1, static_cast<int>(wq));
    liwork = std::max(1, iwq);
    std::vector<double> dwork(static_cast<std::size_t>(lwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    dsbevd_(&jobz, &uplo, &n, &kd, ab.data(), &ldab, evals.data(), z.data(),
            &n, dwork.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0) return false;

    // Stage three. dsbevd returns eigenvalues ascending, so the product
    // inherits that ordering and matches the one-stage contract.
    evecs.noalias() = q1 * z;
    if (!evals.allFinite() || !evecs.allFinite()) return false;
    return true;
}

}  // namespace gpr::linalg
