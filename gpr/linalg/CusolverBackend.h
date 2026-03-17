// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/**
 * @file CusolverBackend.h
 * @brief cuSOLVER + cuBLAS backend for NVIDIA GPUs.
 *
 * Every operation copies data to device memory, runs the corresponding
 * cuSOLVER or cuBLAS routine, and copies the result back.  Because only
 * host-side CUDA runtime API calls are used (no @c __device__ code),
 * this header can be compiled by a regular C++ compiler — @c nvcc is
 * @b not required.
 *
 * cuSOLVER / cuBLAS handles are created lazily as function-local statics
 * (thread-safe in C++11+).  Device memory uses RAII wrappers.
 *
 * @par Dependencies
 * - CUDA runtime (@c cudart)
 * - cuSOLVER (@c cusolver)
 * - cuBLAS  (@c cublas)
 *
 * @par Meson usage
 * @code
 * meson setup builddir -Dlinalg_backend=cusolver
 * @endcode
 */

#ifndef GPR_LINALG_CUSOLVERBACKEND_H_
#define GPR_LINALG_CUSOLVERBACKEND_H_

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace gpr {
namespace linalg {

namespace detail {

// ---------- error checking helpers ----------
inline void check_cuda(cudaError_t err, const char* msg)
{
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(msg) + ": " +
                                 cudaGetErrorString(err));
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
        check_cusolver(cusolverDnCreate(&tmp), "cusolverDnCreate");
        return tmp;
    }();
    return h;
}
inline cublasHandle_t& cublas_handle()
{
    static cublasHandle_t h = [] {
        cublasHandle_t tmp;
        check_cublas(cublasCreate(&tmp), "cublasCreate");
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
        check_cuda(cudaMalloc(&ptr, count * sizeof(double)), "cudaMalloc");
    }
    ~DevBuf()
    {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr)
    {
        o.ptr = nullptr;
    }
    operator double*()
    {
        return ptr;
    }
    operator const double*() const
    {
        return ptr;
    }
};

struct DevInt {
    int* ptr = nullptr;
    DevInt()
    {
        check_cuda(cudaMalloc(&ptr, sizeof(int)), "cudaMalloc(int)");
    }
    ~DevInt()
    {
        if (ptr) cudaFree(ptr);
    }
    DevInt(const DevInt&) = delete;
    DevInt& operator=(const DevInt&) = delete;
    int get() const
    {
        int val;
        check_cuda(cudaMemcpy(&val, ptr, sizeof(int), cudaMemcpyDeviceToHost),
                   "cudaMemcpy(info)");
        return val;
    }
    operator int*()
    {
        return ptr;
    }
};

inline void h2d(double* dst, const double* src, size_t n)
{
    check_cuda(cudaMemcpy(dst, src, n * sizeof(double), cudaMemcpyHostToDevice),
               "h2d");
}
inline void d2h(double* dst, const double* src, size_t n)
{
    check_cuda(cudaMemcpy(dst, src, n * sizeof(double), cudaMemcpyDeviceToHost),
               "d2h");
}

// ---------- persistent device state ----------
// Keeps the Cholesky factor L on device between cholesky(), forward_solve(),
// back_solve(), and cholesky_inverse() calls.  This eliminates redundant h2d
// copies of the n*n matrix during the optimization inner loop, where the
// pattern is always: cholesky -> forward_solve -> back_solve -> cholesky_inverse.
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

    detail::h2d(state.d_L, C.data(), n * n);

    // Query workspace
    int lwork = 0;
    detail::check_cusolver(
        cusolverDnDpotrf_bufferSize(detail::cusolver_handle(),
                                    CUBLAS_FILL_MODE_LOWER, n, state.d_L, n,
                                    &lwork),
        "potrf_bufferSize");
    detail::DevBuf d_work(lwork);
    detail::DevInt d_info;

    detail::check_cusolver(
        cusolverDnDpotrf(detail::cusolver_handle(), CUBLAS_FILL_MODE_LOWER, n,
                         state.d_L, n, d_work, lwork, d_info),
        "potrf");

    int info = d_info.get();
    if (info != 0) {
        state.invalidate();
        return false;
    }

    // L stays on device for subsequent forward_solve/back_solve/cholesky_inverse
    state.l_on_device = true;

    L.resize(n, n);
    detail::d2h(L.data(), state.d_L, n * n);
    // Zero upper triangle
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

    // Reuse cached L if available; otherwise upload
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
        cublasDtrsv(detail::cublas_handle(), CUBLAS_FILL_MODE_LOWER,
                    CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, d_L_ptr, n, d_x, 1),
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
        cublasDtrsv(detail::cublas_handle(), CUBLAS_FILL_MODE_LOWER,
                    CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n, d_L_ptr, n, d_x, 1),
        "dtrsv back");

    Eigen::VectorXd x(n);
    detail::d2h(x.data(), d_x, n);
    return x;
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    const int m = static_cast<int>(L.rows());
    const int n = static_cast<int>(B.cols());
    detail::DevBuf d_L(m * m);
    detail::DevBuf d_X(m * n);
    detail::h2d(d_L, L.data(), m * m);
    detail::h2d(d_X, B.data(), m * n);

    const double alpha = 1.0;
    // Solve L X = B  (Left, Lower, NoTrans, NonUnit)
    detail::check_cublas(
        cublasDtrsm(detail::cublas_handle(), CUBLAS_SIDE_LEFT,
                    CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                    m, n, &alpha, d_L, m, d_X, m),
        "dtrsm");

    EigenMatrix X(m, n);
    detail::d2h(X.data(), d_X, m * n);
    return X;
}

inline EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
    const int n = static_cast<int>(L.rows());

    // dpotri overwrites input, so always use a fresh copy.
    // If L is cached on device, copy from device to avoid h2d of host L.
    detail::DevBuf d_A(n * n);
    auto& state = detail::DeviceState::instance();
    if (state.l_on_device && state.cached_n == n) {
        detail::check_cuda(
            cudaMemcpy(d_A, state.d_L, static_cast<size_t>(n) * n * sizeof(double),
                       cudaMemcpyDeviceToDevice),
            "d2d potri");
    } else {
        detail::h2d(d_A, L.data(), n * n);
    }

    int lwork = 0;
    detail::check_cusolver(
        cusolverDnDpotri_bufferSize(detail::cusolver_handle(),
                                    CUBLAS_FILL_MODE_LOWER, n, d_A, n, &lwork),
        "potri_bufferSize");
    detail::DevBuf d_work(lwork);
    detail::DevInt d_info;

    detail::check_cusolver(
        cusolverDnDpotri(detail::cusolver_handle(), CUBLAS_FILL_MODE_LOWER, n,
                         d_A, n, d_work, lwork, d_info),
        "potri");

    EigenMatrix invC(n, n);
    detail::d2h(invC.data(), d_A, n * n);
    // Symmetrise: dpotri fills only the lower triangle
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i)
            invC(i, j) = invC(j, i);
    return invC;
}

inline double trace_product(const EigenMatrix& A, const EigenMatrix& B)
{
    const int total = static_cast<int>(A.size());
    detail::DevBuf d_A(total);
    detail::DevBuf d_B(total);
    detail::h2d(d_A, A.data(), total);
    detail::h2d(d_B, B.data(), total);

    double result = 0.0;
    // Frobenius inner product = dot product of flattened matrices
    detail::check_cublas(
        cublasDdot(detail::cublas_handle(), total, d_A, 1, d_B, 1, &result),
        "ddot");
    return result;
}

inline double log_det_cholesky(const EigenMatrix& L)
{
    // Diagonal access pattern makes GPU kernel overkill for typical GPR sizes.
    // Copy L back and compute on host.
    const int n = static_cast<int>(L.rows());
    double sum = 0.0;
    for (int i = 0; i < n; ++i)
        sum += std::log(L(i, i));
    return sum;
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_CUSOLVERBACKEND_H_
