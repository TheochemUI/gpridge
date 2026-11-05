// Residuals of the OpenBLAS factor, solve, and Gram on one known system.
#include <cmath>
#include <cstdio>
#include <vector>

extern "C" void openblas_set_num_threads(int);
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
    openblas_set_num_threads(1);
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
    std::printf("factor_info %d factor_res %.3e solve_res %.3e gram_res %.3e\n",
                info, factor_res, solve_res, gram_res);
    std::printf("dots %d\n", n * n);
    return info == 0 && factor_res < 1e-8 && solve_res < 1e-8 && gram_res < 1e-8
               ? 0
               : 1;
}
