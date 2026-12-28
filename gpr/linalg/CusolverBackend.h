// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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

#include <cmath>
#include <cstddef>
#include <gpulite/gpulite.hpp>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

#include "CusolverEigh.h"
#include "TeamFactor.h"

// CUDA type aliases (avoid including CUDA headers)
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
static constexpr int CUBLAS_FILL_MODE_LOWER = 0;
static constexpr int CUBLAS_OP_N = 0;
static constexpr int CUBLAS_OP_T = 1;
static constexpr int CUBLAS_DIAG_NON_UNIT = 0;
static constexpr int CUBLAS_SIDE_LEFT = 0;

namespace gpr {
namespace linalg {

namespace detail {

inline gpulite::CUDART& cuda_runtime()
{
    return gpulite::CUDART::instance();
}

// ---------- Runtime library loader for cuSOLVER ----------
class CusolverLib {
public:
    // Function pointer types
    using DnCreate_t = cusolverStatus_t (*)(cusolverDnHandle_t*);
    using DnDpotrf_bufferSize_t = cusolverStatus_t (*)(cusolverDnHandle_t,
                                                       cublasFillMode_t, int,
                                                       double*, int, int*);
    using DnDpotrf_t = cusolverStatus_t (*)(cusolverDnHandle_t,
                                            cublasFillMode_t, int, double*, int,
                                            double*, int, int*);
    using DnDpotrs_t = cusolverStatus_t (*)(cusolverDnHandle_t,
                                            cublasFillMode_t, int, int,
                                            const double*, int, double*, int,
                                            int*);
    using DnDpotri_bufferSize_t = cusolverStatus_t (*)(cusolverDnHandle_t,
                                                       cublasFillMode_t, int,
                                                       double*, int, int*);
    using DnDpotri_t = cusolverStatus_t (*)(cusolverDnHandle_t,
                                            cublasFillMode_t, int, double*, int,
                                            double*, int, int*);

    DnCreate_t cusolverDnCreate = nullptr;
    DnDpotrf_bufferSize_t cusolverDnDpotrf_bufferSize = nullptr;
    DnDpotrf_t cusolverDnDpotrf = nullptr;
    DnDpotrs_t cusolverDnDpotrs = nullptr;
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
        const char* dep_families[][4] = {
            {"libnvJitLink.so.13", "libnvJitLink.so.12", "libnvJitLink.so",
             nullptr},
            {"libcublas.so.13", "libcublas.so.12", "libcublas.so.11",
             "libcublas.so"},
            {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so.11",
             "libcublasLt.so"},
        };
        for (const auto& fam: dep_families) {
            for (const char* name: fam) {
                if (name && dlopen(name, RTLD_LAZY | RTLD_GLOBAL)) break;
            }
        }
        const char* names[] = {"libcusolver.so.13", "libcusolver.so.12",
                               "libcusolver.so.11", "libcusolver.so", nullptr};
        for (int i = 0; names[i]; ++i) {
            handle_ = dlopen(names[i], RTLD_LAZY | RTLD_LOCAL);
            if (handle_) break;
        }
        if (!handle_) throw std::runtime_error("Failed to load libcusolver.so");

        cusolverDnCreate = (DnCreate_t)dlsym(handle_, "cusolverDnCreate");
        cusolverDnDpotrf_bufferSize = (DnDpotrf_bufferSize_t)dlsym(
            handle_, "cusolverDnDpotrf_bufferSize");
        cusolverDnDpotrf = (DnDpotrf_t)dlsym(handle_, "cusolverDnDpotrf");
        cusolverDnDpotrs = (DnDpotrs_t)dlsym(handle_, "cusolverDnDpotrs");
        cusolverDnDpotri_bufferSize = (DnDpotri_bufferSize_t)dlsym(
            handle_, "cusolverDnDpotri_bufferSize");
        cusolverDnDpotri = (DnDpotri_t)dlsym(handle_, "cusolverDnDpotri");
        if (!cusolverDnCreate || !cusolverDnDpotrf_bufferSize ||
            !cusolverDnDpotrf || !cusolverDnDpotrs ||
            !cusolverDnDpotri_bufferSize || !cusolverDnDpotri)
            throw std::runtime_error("Failed to load libcusolver.so");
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

    Create_t cublasCreate = nullptr;
    Dtrsv_t cublasDtrsv = nullptr;
    Dtrsm_t cublasDtrsm = nullptr;

    static CublasLib& instance()
    {
        static CublasLib lib;
        return lib;
    }

private:
    void* handle_ = nullptr;

    CublasLib()
    {
        const char* names[] = {"libcublas.so.13", "libcublas.so.12",
                               "libcublas.so.11", "libcublas.so", nullptr};
        for (int i = 0; names[i]; ++i) {
            handle_ = dlopen(names[i], RTLD_LAZY | RTLD_LOCAL);
            if (handle_) break;
        }
        if (!handle_) throw std::runtime_error("Failed to load libcublas.so");

        cublasCreate = (Create_t)dlsym(handle_, "cublasCreate_v2");
        cublasDtrsv = (Dtrsv_t)dlsym(handle_, "cublasDtrsv_v2");
        cublasDtrsm = (Dtrsm_t)dlsym(handle_, "cublasDtrsm_v2");
        if (!cublasCreate || !cublasDtrsv || !cublasDtrsm)
            throw std::runtime_error("Failed to load libcublas.so");
    }
};

// ---------- error checking helpers ----------
inline void check_cuda(cudaError_t err, const char* msg)
{
    if (err != 0) {
        auto name_fn = cuda_runtime().cudaGetErrorString;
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
        if (count > static_cast<size_t>(-1) / sizeof(double))
            throw std::runtime_error("cudaMalloc: size overflow");
        check_cuda(cuda_runtime().cudaMalloc(reinterpret_cast<void**>(&ptr),
                                             count * sizeof(double)),
                   "cudaMalloc");
    }
    ~DevBuf()
    {
        if (ptr) cuda_runtime().cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr)
    {
        o.ptr = nullptr;
    }
    DevBuf& operator=(DevBuf&& o) noexcept
    {
        if (this != &o) {
            if (ptr) cuda_runtime().cudaFree(ptr);
            ptr = o.ptr;
            o.ptr = nullptr;
        }
        return *this;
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
    DevInt() = default;
    ~DevInt()
    {
        if (ptr) cuda_runtime().cudaFree(ptr);
    }
    DevInt(const DevInt&) = delete;
    DevInt& operator=(const DevInt&) = delete;
    void ensure()
    {
        if (!ptr) {
            check_cuda(cuda_runtime().cudaMalloc(reinterpret_cast<void**>(&ptr),
                                                 sizeof(int)),
                       "cudaMalloc(int)");
        }
    }
    int get() const
    {
        int val;
        check_cuda(cuda_runtime().cudaMemcpy(&val, ptr, sizeof(int),
                                             cudaMemcpyDeviceToHost),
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
    check_cuda(cuda_runtime().cudaMemcpy(dst, src, n * sizeof(double),
                                         cudaMemcpyHostToDevice),
               "h2d");
}
inline void d2h(double* dst, const double* src, size_t n)
{
    check_cuda(cuda_runtime().cudaMemcpy(dst, src, n * sizeof(double),
                                         cudaMemcpyDeviceToHost),
               "d2h");
}

// Device storage is reusable, mutex-guarded, and grow-only so repeated
// factorizations and triangular solves avoid per-call cudaMalloc/cudaFree
// thrashing without racing across concurrent callers.
struct DeviceState {
    std::mutex mu;
    DevBuf d_L;
    DevBuf d_work;
    DevBuf d_x;
    DevInt d_info;
    size_t cap_L = 0;
    size_t cap_work = 0;
    size_t cap_x = 0;

    static DeviceState& instance()
    {
        static DeviceState s;
        return s;
    }

    void ensureDevice()
    {
        auto& rt = cuda_runtime();
        if (rt.cudaSetDevice) {
            check_cuda(rt.cudaSetDevice(0), "cudaSetDevice");
        }
    }

    void ensureInfo()
    {
        d_info.ensure();
    }

    void ensureCapacity(int n)
    {
        if (n < 0) throw std::runtime_error("cudaMalloc: size overflow");
        const size_t need = static_cast<size_t>(n) * static_cast<size_t>(n);
        if (need > cap_L) {
            d_L = DevBuf(need);
            cap_L = need;
        }
    }

    void ensureWork(size_t count)
    {
        if (count > cap_work) {
            d_work = DevBuf(count);
            cap_work = count;
        }
    }

    void ensureX(size_t count)
    {
        if (count > cap_x) {
            d_x = DevBuf(count);
            cap_x = count;
        }
    }

private:
    DeviceState()
    {
        // Device buffers must be freed before the runtime library is unloaded.
        ensureDevice();
    }
};

inline bool deviceCholesky(const EigenMatrix& C, EigenMatrix& L,
                           const CovarianceEquilibration& scaling)
{
    KernelWall wall(KernelWall::Kind::Factor);
    const int n = static_cast<int>(C.rows());
    auto& state = DeviceState::instance();
    std::lock_guard<std::mutex> lock(state.mu);
    state.ensureDevice();
    state.ensureCapacity(n);
    state.ensureInfo();
    auto& csol = CusolverLib::instance();

    EigenMatrix scaled = C;
    scaling.scaleLower(scaled);
    h2d(state.d_L, scaled.data(), static_cast<size_t>(n) * n);

    int lwork = 0;
    check_cusolver(csol.cusolverDnDpotrf_bufferSize(
                               cusolver_handle(),
                               CUBLAS_FILL_MODE_LOWER, n, state.d_L, n, &lwork),
                           "potrf_bufferSize");
    state.ensureWork(static_cast<size_t>(lwork > 0 ? lwork : 1));

    check_cusolver(
        csol.cusolverDnDpotrf(cusolver_handle(), CUBLAS_FILL_MODE_LOWER,
                              n, state.d_L, n, state.d_work, lwork,
                              state.d_info),
        "potrf");

    int info = state.d_info.get();
    if (info != 0) return false;

    EigenMatrix factor(n, n);
    d2h(factor.data(), state.d_L, static_cast<size_t>(n) * n);
    scaling.restoreFactor(factor);
    factor.triangularView<Eigen::StrictlyUpper>().setZero();
    if (!factor.allFinite()) return false;
    L.swap(factor);
    return true;
}

template <class Rhs>
inline Rhs deviceTriangularSolve(const EigenMatrix& L, bool forward,
                                 const Rhs& rhs)
{
    KernelWall wall(KernelWall::Kind::Solve);
    const auto n = static_cast<int>(L.rows());
    const auto count = static_cast<size_t>(rhs.size());
    const auto op = forward ? CUBLAS_OP_N : CUBLAS_OP_T;
    auto& state = DeviceState::instance();
    std::lock_guard<std::mutex> lock(state.mu);
    state.ensureDevice();
    state.ensureCapacity(n);
    state.ensureX(count);
    h2d(state.d_L, L.data(), static_cast<size_t>(L.size()));
    h2d(state.d_x, rhs.data(), count);
    auto& blas = CublasLib::instance();
    if constexpr (Rhs::IsVectorAtCompileTime) {
        check_cublas(blas.cublasDtrsv(cublas_handle(), CUBLAS_FILL_MODE_LOWER,
                                     op, CUBLAS_DIAG_NON_UNIT, n, state.d_L, n,
                                     state.d_x, 1), "dtrsv");
    } else {
        const double one = 1.0;
        check_cublas(blas.cublasDtrsm(cublas_handle(), CUBLAS_SIDE_LEFT,
                                     CUBLAS_FILL_MODE_LOWER, op,
                                     CUBLAS_DIAG_NON_UNIT, n,
                                     static_cast<int>(rhs.cols()), &one,
                                     state.d_L, n, state.d_x, n), "dtrsm");
    }
    Rhs result(rhs.rows(), rhs.cols());
    d2h(result.data(), state.d_x, count);
    return result;
}

inline EigenMatrix deviceInverse(const EigenMatrix& L)
{
    KernelWall wall(KernelWall::Kind::Solve);
    const int n = static_cast<int>(L.rows());
    auto& state = DeviceState::instance();
    std::lock_guard<std::mutex> lock(state.mu);
    state.ensureDevice();
    auto& csol = CusolverLib::instance();

    state.ensureCapacity(n);
    state.ensureInfo();
    h2d(state.d_L, L.data(), static_cast<size_t>(n) * n);

    int lwork = 0;
    check_cusolver(csol.cusolverDnDpotri_bufferSize(
                               cusolver_handle(),
                               CUBLAS_FILL_MODE_LOWER, n, state.d_L, n, &lwork),
                           "potri_bufferSize");
    state.ensureWork(static_cast<size_t>(lwork > 0 ? lwork : 1));

    check_cusolver(
        csol.cusolverDnDpotri(cusolver_handle(), CUBLAS_FILL_MODE_LOWER,
                              n, state.d_L, n, state.d_work, lwork,
                              state.d_info),
        "potri");

    if (state.d_info.get() != 0)
        throw std::runtime_error("potri: triangular factor is singular");

    EigenMatrix invC(n, n);
    d2h(invC.data(), state.d_L, static_cast<size_t>(n) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i)
            invC(i, j) = invC(j, i);
    return invC;
}

}  // namespace detail

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    if (C.rows() != C.cols() || C.rows() > std::numeric_limits<int>::max())
        return false;
    CovarianceEquilibration scaling;
    if (!scaling.compute(C.diagonal())) return false;
    if (DenseDeviceDispatch::factor(C.rows()))
        return detail::deviceCholesky(C, L, scaling);
    return hostCholesky(C, scaling, L);
}

}  // namespace linalg
}  // namespace gpr

#include "DenseFactorOperations.h"

#endif  // GPR_LINALG_CUSOLVERBACKEND_H_
