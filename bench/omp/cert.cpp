// Residuals of the OpenBLAS factor, solve, and Gram on one known system.
#include <cmath>
#include <cstdio>
#include <vector>

extern "C" void openblas_set_num_threads(int);
extern "C" int openblas_get_num_threads();
extern "C" double ddot_(const int*, const double*, const int*, const double*,
                        const int*);
extern "C" void dsyevd_(char*, char*, int*, double*, int*, double*, double*,
                        int*, int*, int*, int*);
extern "C" void dpotrf_(char*, int*, double*, int*, int*);
extern "C" void dtrsm_(const char*, const char*, const char*, const char*,
                       const int*, const int*, const double*, const double*,
                       const int*, double*, const int*);
extern "C" void dgemm_(const char*, const char*, const int*, const int*,
                       const int*, const double*, const double*, const int*,
                       const double*, const int*, const double*, double*,
                       const int*);

int main()
{
    openblas_set_num_threads(8);
    const int n = 48;
    std::vector<double> m(static_cast<std::size_t>(n) * n);
    for (std::size_t i = 0; i < m.size(); ++i)
        m[i] = static_cast<double>(static_cast<int>(i) % 5) * 0.02;
    for (int i = 0; i < n; ++i) m[static_cast<std::size_t>(i + i * n)] = 1.0;
    std::vector<double> s(static_cast<std::size_t>(n) * n);
    char no = 'N';
    char tr = 'T';
    double one = 1;
    double zero = 0;
    int nn = n;
    dgemm_(&no, &tr, &nn, &nn, &nn, &one, m.data(), &nn, m.data(), &nn, &zero,
           s.data(), &nn);
    std::vector<double> factor = s;
    int info = 0;
    char up = 'L';
    dpotrf_(&up, &nn, factor.data(), &nn, &info);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i)
            factor[static_cast<std::size_t>(i + j * n)] = 0.0;
    double factor_res = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            double acc = 0;
            for (int k = 0; k <= j; ++k)
                acc += factor[static_cast<std::size_t>(i + k * n)] *
                       factor[static_cast<std::size_t>(j + k * n)];
            factor_res = std::max(
                factor_res, std::abs(acc - s[static_cast<std::size_t>(i + j * n)]));
        }
    }
    std::vector<double> rhs(static_cast<std::size_t>(n) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            rhs[static_cast<std::size_t>(i + j * n)] = s[static_cast<std::size_t>(i + j * n)];
    const char side = 'L';
    const char lo = 'L';
    const char nt = 'N';
    const char diag = 'N';
    dtrsm_(&side, &lo, &nt, &diag, &nn, &nn, &one, factor.data(), &nn, rhs.data(),
           &nn);
    double solve_res = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            double acc = 0;
            for (int k = 0; k <= i; ++k)
                acc += factor[static_cast<std::size_t>(i + k * n)] *
                       rhs[static_cast<std::size_t>(k + j * n)];
            solve_res = std::max(
                solve_res, std::abs(acc - s[static_cast<std::size_t>(i + j * n)]));
        }
    }
    std::vector<double> gram(static_cast<std::size_t>(n) * n);
    dgemm_(&no, &tr, &nn, &nn, &nn, &one, factor.data(), &nn, factor.data(), &nn,
           &zero, gram.data(), &nn);
    double gram_res = 0;
    for (std::size_t i = 0; i < s.size(); ++i)
        gram_res = std::max(gram_res, std::abs(gram[i] - s[i]));
    const int dot_n = 32;
    std::vector<double> left(dot_n), right(dot_n);
    for (int i = 0; i < dot_n; ++i) {
        left[static_cast<std::size_t>(i)] = 0.1 * ((i * 3) % 7);
        right[static_cast<std::size_t>(i)] = 0.01 * ((i * 5) % 9 + 1);
    }
    const int inc = 1;
    const double dot = ddot_(&dot_n, left.data(), &inc, right.data(), &inc);
    std::vector<double> sym(static_cast<std::size_t>(n) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            const double v = 0.01 * ((i + 3 * j) % 11);
            sym[static_cast<std::size_t>(i + j * n)] = v;
            sym[static_cast<std::size_t>(j + i * n)] = v;
        }
    for (int i = 0; i < n; ++i)
        sym[static_cast<std::size_t>(i + i * n)] += 4.0;
    std::vector<double> sym_copy = sym;
    std::vector<double> evals(n);
    int lwork = -1;
    int liwork = -1;
    double work_query = 0;
    int iwork_query = 0;
    int einfo = 0;
    char job = 'V';
    dsyevd_(&job, &up, &nn, sym_copy.data(), &nn, evals.data(), &work_query,
            &lwork, &iwork_query, &liwork, &einfo);
    lwork = std::max(1, static_cast<int>(work_query));
    liwork = std::max(1, iwork_query);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<int> iwork(static_cast<std::size_t>(liwork));
    einfo = 0;
    dsyevd_(&job, &up, &nn, sym_copy.data(), &nn, evals.data(), work.data(),
            &lwork, iwork.data(), &liwork, &einfo);
    double eigen_res = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            double acc = 0;
            for (int k = 0; k < n; ++k)
                acc += sym[static_cast<std::size_t>(i + k * n)] *
                       sym_copy[static_cast<std::size_t>(k + j * n)];
            eigen_res = std::max(
                eigen_res,
                std::abs(acc - evals[static_cast<std::size_t>(j)] *
                                   sym_copy[static_cast<std::size_t>(i + j * n)]));
        }
    }
    std::printf("blas %d\n", openblas_get_num_threads());
    std::printf("factor_info %d factor_res %.3e solve_res %.3e gram_res %.3e\n",
                info, factor_res, solve_res, gram_res);
    std::printf("eigen_info %d eigen_res %.3e\n", einfo, eigen_res);
    std::printf("ddot %.17g\n", dot);
    std::printf("dots %d\n", n * n + 1);
    const bool ok = info == 0 && einfo == 0 && factor_res < 1e-8 &&
                    solve_res < 1e-8 && gram_res < 1e-8 && eigen_res < 1e-8;
    return ok ? 0 : 1;
}
