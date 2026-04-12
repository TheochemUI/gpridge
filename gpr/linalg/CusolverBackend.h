// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file CusolverBackend.h
 * @brief cuSOLVER + cuBLAS backend with runtime CUDA loading via gpulite.
 *
 * No link-time CUDA dependency.  All CUDA libraries (cudart, cusolver,
 * cublas) are loaded at runtime via dlopen.  cudart is loaded through
 * gpulite; cusolver and cublas use the same dlopen pattern.
 *
 * The binary works on systems without CUDA installed; GPU support is
 * detected and loaded at runtime on first use.
 *
 * @par Dependencies (runtime only)
 * - libcudart.so  (CUDA Runtime API, loaded by gpulite)
 * - libcusolver.so (cuSOLVER dense)
 * - libcublas.so   (cuBLAS)
 *
 * @par Meson usage
 * @code
 * meson setup builddir -Dlinalg_backend=cusolver
 * @endcode
 */

#ifndef GPR_LINALG_CUSOLVERBACKEND_H_
#define GPR_LINALG_CUSOLVERBACKEND_H_

#include <gpulite/gpulite.hpp>

#include <cmath>
#include <stdexcept>
#include <string>

// CUDA type aliases (avoid including CUDA headers)
using cudaError_t = int;
using cusolverStatus_t = int;
using cublasStatus_t = int;
using cusolverDnHandle_t = void*;
using cublasHandle_t = void*;
using cublasFillMode_t = int;
using cublasOperation_t = int;
using cublasDiagType_t = int;
using cublasSideMode_t = int;

// Constants
static constexpr int CUSOLVER_STATUS_SUCCESS = 0;
static constexpr int CUBLAS_STATUS_SUCCESS = 0;
static constexpr int CUBLAS_FILL_MODE_LOWER = 1;
static constexpr int CUBLAS_OP_N = 0;
static constexpr int CUBLAS_OP_T = 1;
static constexpr int CUBLAS_DIAG_NON_UNIT = 0;
static constexpr int CUBLAS_SIDE_LEFT = 0;

namespace gpr {
namespace linalg {

namespace detail {

// ---------- Runtime library loader for cuSOLVER ----------
class CusolverLib {
public:
    // Function pointer types
    using DnCreate_t = cusolverStatus_t (*)(cusolverDnHandle_t*);
    using DnDpotrf_bufferSize_t = cusolverStatus_t (*)(
        cusolverDnHandle_t, cublasFillMode_t, int, double*, int, int*);
    using DnDpotrf_t = cusolverStatus_t (*)(cusolverDnHandle_t,
                                            cublasFillMode_t, int, double*, int,
                                            double*, int, int*);
    using DnDpotri_bufferSize_t = cusolverStatus_t (*)(
        cusolverDnHandle_t, cublasFillMode_t, int, double*, int, int*);
    using DnDpotri_t = cusolverStatus_t (*)(cusolverDnHandle_t,
                                            cublasFillMode_t, int, double*, int,
                                            double*, int, int*);

    DnCreate_t cusolverDnCreate = nullptr;
    DnDpotrf_bufferSize_t cusolverDnDpotrf_bufferSize = nullptr;
    DnDpotrf_t cusolverDnDpotrf = nullptr;
    DnDpotri_bufferSize_t cusolverDnDpotri_bufferSize = nullptr;
    DnDpotri_t cusolverDnDpotri = nullptr;

    static CusolverLib& instance()
    {
        static CusolverLib lib;
        return lib;
    }

private:
    void* handle_ = nullptr;

    CusolverLib()
    {
        const char* names[] = {"libcusolver.so", "libcusolver.so.11",
                               "libcusolver.so.12", nullptr};
        for (int i = 0; names[i]; ++i) {
            handle_ = dlopen(names[i], RTLD_LAZY | RTLD_LOCAL);
            if (handle_) break;
        }
        if (!handle_)
            throw std::runtime_error("Failed to load libcusolver.so");

        cusolverDnCreate =
            (DnCreate_t)dlsym(handle_, "cusolverDnCreate");
        cusolverDnDpotrf_bufferSize =
            (DnDpotrf_bufferSize_t)dlsym(handle_, "cusolverDnDpotrf_bufferSize");
        cusolverDnDpotrf =
            (DnDpotrf_t)dlsym(handle_, "cusolverDnDpotrf");
        cusolverDnDpotri_bufferSize =
            (DnDpotri_bufferSize_t)dlsym(handle_, "cusolverDnDpotri_bufferSize");
        cusolverDnDpotri =
            (DnDpotri_t)dlsym(handle_, "cusolverDnDpotri");
    }
};

// ---------- Runtime library loader for cuBLAS ----------
class CublasLib {
public:
    using Create_t = cublasStatus_t (*)(cublasHandle_t*);
    using Dtrsv_t = cublasStatus_t (*)(cublasHandle_t, cublasFillMode_t,
                                       cublasOperation_t, cublasDiagType_t, int,
                                       const double*, int, double*, int);
    using Dtrsm_t = cublasStatus_t (*)(cublasHandle_t, cublasSideMode_t,
                                       cublasFillMode_t, cublasOperation_t,
                                       cublasDiagType_t, int, int,
                                       const double*, const double*, int,
                                       double*, int);
    using Ddot_t = cublasStatus_t (*)(cublasHandle_t, int, const double*, int,
                                      const double*, int, double*);

    Create_t cublasCreate = nullptr;
    Dtrsv_t cublasDtrsv = nullptr;
    Dtrsm_t cublasDtrsm = nullptr;
    Ddot_t cublasDdot = nullptr;

    static CublasLib& instance()
    {
        static CublasLib lib;
        return lib;
    }

private:
    void* handle_ = nullptr;

    CublasLib()
    {
        const char* names[] = {"libcublas.so", "libcublas.so.11",
                               "libcublas.so.12", nullptr};
        for (int i = 0; names[i]; ++i) {
            handle_ = dlopen(names[i], RTLD_LAZY | RTLD_LOCAL);
            if (handle_) break;
        }
        if (!handle_)
            throw std::runtime_error("Failed to load libcublas.so");

        cublasCreate = (Create_t)dlsym(handle_, "cublasCreate_v2");
        cublasDtrsv = (Dtrsv_t)dlsym(handle_, "cublasDtrsv_v2");
        cublasDtrsm = (Dtrsm_t)dlsym(handle_, "cublasDtrsm_v2");
        cublasDdot = (Ddot_t)dlsym(handle_, "cublasDdot_v2");
    }
};

// ---------- error checking helpers ----------
inline void check_cuda(cudaError_t err, const char* msg)
{
    if (err != 0) {
        auto name_fn = CUDART_INSTANCE.cudaGetErrorString;
        const char* errstr = name_fn ? name_fn(err) : "unknown";
        throw std::runtime_error(std::string(msg) + ": " + errstr);
    }
}
inline void check_cusolver(cusolverStatus_t s, const char* msg)
{
    if (s != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string(msg) + ": cuSOLVER error " +
                                 std::to_string(s));
}
inline void check_cublas(cublasStatus_t s, const char* msg)
{
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(msg) + ": cuBLAS error " +
                                 std::to_string(s));
}

// ---------- singleton handles ----------
inline cusolverDnHandle_t& cusolver_handle()
{
    static cusolverDnHandle_t h = [] {
        cusolverDnHandle_t tmp;
        check_cusolver(CusolverLib::instance().cusolverDnCreate(&tmp),
                       "cusolverDnCreate");
        return tmp;
    }();
    return h;
}
inline cublasHandle_t& cublas_handle()
{
    static cublasHandle_t h = [] {
        cublasHandle_t tmp;
        check_cublas(CublasLib::instance().cublasCreate(&tmp), "cublasCreate");
        return tmp;
    }();
    return h;
}

// ---------- RAII device buffer ----------
struct DevBuf {
    double* ptr = nullptr;
    DevBuf() = default;
    explicit DevBuf(size_t count)
    {
        check_cuda(CUDART_INSTANCE.cudaMalloc(
                       reinterpret_cast<void**>(&ptr), count * sizeof(double)),
                   "cudaMalloc");
    }
    ~DevBuf()
    {
        if (ptr) CUDART_INSTANCE.cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    DevBuf& operator=(DevBuf&& o) noexcept
    {
        if (this != &o) {
            if (ptr) CUDART_INSTANCE.cudaFree(ptr);
            ptr = o.ptr;
            o.ptr = nullptr;
        }
        return *this;
    }
    operator double*() { return ptr; }
    operator const double*() const { return ptr; }
};

struct DevInt {
    int* ptr = nullptr;
    DevInt()
    {
        check_cuda(CUDART_INSTANCE.cudaMalloc(reinterpret_cast<void**>(&ptr),
                                              sizeof(int)),
                   "cudaMalloc(int)");
    }
    ~DevInt()
    {
        if (ptr) CUDART_INSTANCE.cudaFree(ptr);
    }
    DevInt(const DevInt&) = delete;
    DevInt& operator=(const DevInt&) = delete;
    int get() const
    {
        int val;
        check_cuda(CUDART_INSTANCE.cudaMemcpy(&val, ptr, sizeof(int), 2),
                   "cudaMemcpy(info)");  // 2 = cudaMemcpyDeviceToHost
        return val;
    }
    operator int*() { return ptr; }
};

inline void h2d(double* dst, const double* src, size_t n)
{
    check_cuda(
        CUDART_INSTANCE.cudaMemcpy(dst, src, n * sizeof(double), 1),  // HtoD
        "h2d");
}
inline void d2h(double* dst, const double* src, size_t n)
{
    check_cuda(
        CUDART_INSTANCE.cudaMemcpy(dst, src, n * sizeof(double), 2),  // DtoH
        "d2h");
}

// ---------- persistent device state ----------
struct DeviceState {
    DevBuf d_L;
    int cached_n = 0;
    bool l_on_device = false;

    static DeviceState& instance()
    {
        static DeviceState s;
        return s;
    }

    void ensureCapacity(int n)
    {
        if (n != cached_n) {
            d_L = DevBuf(static_cast<size_t>(n) * n);
            cached_n = n;
            l_on_device = false;
        }
    }

    void invalidate() { l_on_device = false; }

private:
    DeviceState() = default;
};

}  // namespace detail

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    const int n = static_cast<int>(C.rows());
    auto& state = detail::DeviceState::instance();
    state.ensureCapacity(n);
    auto& csol = detail::CusolverLib::instance();

    detail::h2d(state.d_L, C.data(), n * n);

    int lwork = 0;
    detail::check_cusolver(
        csol.cusolverDnDpotrf_bufferSize(detail::cusolver_handle(),
                                         CUBLAS_FILL_MODE_LOWER, n, state.d_L,
                                         n, &lwork),
        "potrf_bufferSize");
    detail::DevBuf d_work(lwork);
    detail::DevInt d_info;

    detail::check_cusolver(
        csol.cusolverDnDpotrf(detail::cusolver_handle(), CUBLAS_FILL_MODE_LOWER,
                              n, state.d_L, n, d_work, lwork, d_info),
        "potrf");

    int info = d_info.get();
    if (info != 0) {
        state.invalidate();
        return false;
    }

    state.l_on_device = true;

    L.resize(n, n);
    detail::d2h(L.data(), state.d_L, n * n);
    for (int j = 1; j < n; ++j)
        for (int i = 0; i < j; ++i)
            L(i, j) = 0.0;
    return true;
}

inline Eigen::VectorXd forward_solve(const EigenMatrix& L,
                                     const Eigen::VectorXd& b)
{
    const int n = static_cast<int>(L.rows());
    auto& state = detail::DeviceState::instance();
    auto& cblas = detail::CublasLib::instance();

    double* d_L_ptr;
    detail::DevBuf d_L_tmp;
    if (state.l_on_device && state.cached_n == n) {
        d_L_ptr = state.d_L;
    } else {
        d_L_tmp = detail::DevBuf(n * n);
        detail::h2d(d_L_tmp, L.data(), n * n);
        d_L_ptr = d_L_tmp;
    }

    detail::DevBuf d_x(n);
    detail::h2d(d_x, b.data(), n);

    detail::check_cublas(
        cblas.cublasDtrsv(detail::cublas_handle(), CUBLAS_FILL_MODE_LOWER,
                          CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, d_L_ptr, n,
                          d_x, 1),
        "dtrsv fwd");

    Eigen::VectorXd x(n);
    detail::d2h(x.data(), d_x, n);
    return x;
}

inline Eigen::VectorXd back_solve(const EigenMatrix& L,
                                  const Eigen::VectorXd& b)
{
    const int n = static_cast<int>(L.rows());
    auto& state = detail::DeviceState::instance();
    auto& cblas = detail::CublasLib::instance();

    double* d_L_ptr;
    detail::DevBuf d_L_tmp;
    if (state.l_on_device && state.cached_n == n) {
        d_L_ptr = state.d_L;
    } else {
        d_L_tmp = detail::DevBuf(n * n);
        detail::h2d(d_L_tmp, L.data(), n * n);
        d_L_ptr = d_L_tmp;
    }

    detail::DevBuf d_x(n);
    detail::h2d(d_x, b.data(), n);

    detail::check_cublas(
        cblas.cublasDtrsv(detail::cublas_handle(), CUBLAS_FILL_MODE_LOWER,
                          CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n, d_L_ptr, n,
                          d_x, 1),
        "dtrsv back");

    Eigen::VectorXd x(n);
    detail::d2h(x.data(), d_x, n);
    return x;
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    const int m = static_cast<int>(L.rows());
    const int n = static_cast<int>(B.cols());
    auto& state = detail::DeviceState::instance();
    auto& cblas = detail::CublasLib::instance();

    double* d_L_ptr;
    detail::DevBuf d_L_tmp;
    if (state.l_on_device && state.cached_n == m) {
        d_L_ptr = state.d_L;
    } else {
        d_L_tmp = detail::DevBuf(m * m);
        detail::h2d(d_L_tmp, L.data(), m * m);
        d_L_ptr = d_L_tmp;
    }

    detail::DevBuf d_X(m * n);
    detail::h2d(d_X, B.data(), m * n);

    const double alpha = 1.0;
    detail::check_cublas(
        cblas.cublasDtrsm(detail::cublas_handle(), CUBLAS_SIDE_LEFT,
                          CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                          CUBLAS_DIAG_NON_UNIT, m, n, &alpha, d_L_ptr, m, d_X,
                          m),
        "dtrsm");

    EigenMatrix X(m, n);
    detail::d2h(X.data(), d_X, m * n);
    return X;
}

inline EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    const int m = static_cast<int>(L.rows());
    const int n = static_cast<int>(B.cols());
    auto& state = detail::DeviceState::instance();
    auto& cblas = detail::CublasLib::instance();

    double* d_L_ptr;
    detail::DevBuf d_L_tmp;
    if (state.l_on_device && state.cached_n == m) {
        d_L_ptr = state.d_L;
    } else {
        d_L_tmp = detail::DevBuf(m * m);
        detail::h2d(d_L_tmp, L.data(), m * m);
        d_L_ptr = d_L_tmp;
    }

    detail::DevBuf d_X(m * n);
    detail::h2d(d_X, B.data(), m * n);

    const double alpha = 1.0;
    detail::check_cublas(
        cblas.cublasDtrsm(detail::cublas_handle(), CUBLAS_SIDE_LEFT,
                          CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                          CUBLAS_DIAG_NON_UNIT, m, n, &alpha, d_L_ptr, m, d_X,
                          m),
        "dtrsm_t");

    EigenMatrix X(m, n);
    detail::d2h(X.data(), d_X, m * n);
    return X;
}

inline EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
    const int n = static_cast<int>(L.rows());
    auto& csol = detail::CusolverLib::instance();

    detail::DevBuf d_A(n * n);
    auto& state = detail::DeviceState::instance();
    if (state.l_on_device && state.cached_n == n) {
        check_cuda(CUDART_INSTANCE.cudaMemcpy(
                       d_A, state.d_L,
                       static_cast<size_t>(n) * n * sizeof(double), 3),
                   "d2d potri");  // 3 = cudaMemcpyDeviceToDevice
    } else {
        detail::h2d(d_A, L.data(), n * n);
    }

    int lwork = 0;
    detail::check_cusolver(
        csol.cusolverDnDpotri_bufferSize(detail::cusolver_handle(),
                                         CUBLAS_FILL_MODE_LOWER, n, d_A, n,
                                         &lwork),
        "potri_bufferSize");
    detail::DevBuf d_work(lwork);
    detail::DevInt d_info;

    detail::check_cusolver(
        csol.cusolverDnDpotri(detail::cusolver_handle(),
                              CUBLAS_FILL_MODE_LOWER, n, d_A, n, d_work, lwork,
                              d_info),
        "potri");

    EigenMatrix invC(n, n);
    detail::d2h(invC.data(), d_A, n * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i)
            invC(i, j) = invC(j, i);
    return invC;
}

inline double trace_product(const EigenMatrix& A, const EigenMatrix& B)
{
    const int total = static_cast<int>(A.size());
    auto& cblas = detail::CublasLib::instance();
    detail::DevBuf d_A(total);
    detail::DevBuf d_B(total);
    detail::h2d(d_A, A.data(), total);
    detail::h2d(d_B, B.data(), total);

    double result = 0.0;
    detail::check_cublas(
        cblas.cublasDdot(detail::cublas_handle(), total, d_A, 1, d_B, 1,
                         &result),
        "ddot");
    return result;
}

/**
 * @brief Compute tr(C^{-1} B) via Cholesky factor without forming C^{-1}.
 */
inline double trace_cholesky_solve(const EigenMatrix& L, const EigenMatrix& B)
{
    const int m = static_cast<int>(L.rows());
    const int n = static_cast<int>(B.cols());
    auto& state = detail::DeviceState::instance();
    auto& cblas = detail::CublasLib::instance();

    double* d_L_ptr;
    detail::DevBuf d_L_tmp;
    if (state.l_on_device && state.cached_n == m) {
        d_L_ptr = state.d_L;
    } else {
        d_L_tmp = detail::DevBuf(m * m);
        detail::h2d(d_L_tmp, L.data(), m * m);
        d_L_ptr = d_L_tmp;
    }

    detail::DevBuf d_X(m * n);
    detail::h2d(d_X, B.data(), m * n);

    const double alpha = 1.0;
    // X = L^{-1} B
    detail::check_cublas(
        cblas.cublasDtrsm(detail::cublas_handle(), CUBLAS_SIDE_LEFT,
                          CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                          CUBLAS_DIAG_NON_UNIT, m, n, &alpha, d_L_ptr, m, d_X,
                          m),
        "dtrsm fwd trace");
    // X = L^{-T} X = C^{-1} B
    detail::check_cublas(
        cblas.cublasDtrsm(detail::cublas_handle(), CUBLAS_SIDE_LEFT,
                          CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                          CUBLAS_DIAG_NON_UNIT, m, n, &alpha, d_L_ptr, m, d_X,
                          m),
        "dtrsm back trace");

    // Sum diagonal on device; copy back
    EigenMatrix X(m, n);
    detail::d2h(X.data(), d_X, m * n);
    return X.diagonal().sum();
}

inline double log_det_cholesky(const EigenMatrix& L)
{
    const int n = static_cast<int>(L.rows());
    double sum = 0.0;
    for (int i = 0; i < n; ++i)
        sum += std::log(L(i, i));
    return sum;
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_CUSOLVERBACKEND_H_
