// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "CusolverEigh.h"

#include <dlfcn.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>

namespace gpr {
namespace linalg {

namespace {

// Opaque CUDA / cuSOLVER handles are pointers.
using cudaError_t = int;
using cusolverStatus_t = int;
using cusolverDnHandle_t = void*;

// Enum values from the CUDA toolkit headers (stable across versions).
constexpr int kCudaSuccess = 0;
constexpr int kCudaMemcpyHostToDevice = 1;
constexpr int kCudaMemcpyDeviceToHost = 2;
constexpr int kCusolverStatusSuccess = 0;
constexpr int kCusolverEigModeNovector = 0;  // CUSOLVER_EIG_MODE_NOVECTOR
constexpr int kCusolverEigModeVector = 1;    // CUSOLVER_EIG_MODE_VECTOR
constexpr int kCublasFillModeLower = 0;      // CUBLAS_FILL_MODE_LOWER

// cudart entry points.
using cudaMalloc_t = cudaError_t (*)(void**, std::size_t);
using cudaFree_t = cudaError_t (*)(void*);
using cudaMemcpy_t = cudaError_t (*)(void*, const void*, std::size_t, int);
using cudaDeviceSynchronize_t = cudaError_t (*)();
using cudaGetDeviceCount_t = cudaError_t (*)(int*);
using cudaSetDevice_t = cudaError_t (*)(int);

// cuSOLVER dense entry points.
using cusolverDnCreate_t = cusolverStatus_t (*)(cusolverDnHandle_t*);
using cusolverDnDestroy_t = cusolverStatus_t (*)(cusolverDnHandle_t);
using cusolverDnDsyevd_bufferSize_t = cusolverStatus_t (*)(
    cusolverDnHandle_t, int /*jobz*/, int /*uplo*/, int /*n*/,
    const double* /*A*/, int /*lda*/, const double* /*W*/, int* /*lwork*/);
using cusolverDnDsyevd_t = cusolverStatus_t (*)(cusolverDnHandle_t,
                                                int /*jobz*/, int /*uplo*/,
                                                int /*n*/, double* /*A*/,
                                                int /*lda*/, double* /*W*/,
                                                double* /*work*/, int /*lwork*/,
                                                int* /*devInfo*/);
using cusolverDnDpotrf_bufferSize_t = cusolverStatus_t (*)(
    cusolverDnHandle_t, int /*uplo*/, int /*n*/, double* /*A*/, int /*lda*/,
    int* /*lwork*/);
using cusolverDnDpotrf_t = cusolverStatus_t (*)(cusolverDnHandle_t,
                                                int /*uplo*/, int /*n*/,
                                                double* /*A*/, int /*lda*/,
                                                double* /*work*/, int /*lwork*/,
                                                int* /*devInfo*/);

// cuBLAS dense entry points (v2 API; handle is an opaque pointer, status
// shares the 0 == success convention).
using cublasHandle_t = void*;
using cublasStatus_t = int;
using cublasCreate_t = cublasStatus_t (*)(cublasHandle_t*);
using cublasDestroy_t = cublasStatus_t (*)(cublasHandle_t);
using cublasDtrsm_t = cublasStatus_t (*)(cublasHandle_t, int /*side*/,
                                         int /*uplo*/, int /*trans*/,
                                         int /*diag*/, int /*m*/, int /*n*/,
                                         const double* /*alpha*/,
                                         const double* /*A*/, int /*lda*/,
                                         double* /*B*/, int /*ldb*/);
using cublasDgemm_t = cublasStatus_t (*)(cublasHandle_t, int /*transa*/,
                                         int /*transb*/, int /*m*/, int /*n*/,
                                         int /*k*/, const double* /*alpha*/,
                                         const double* /*A*/, int /*lda*/,
                                         const double* /*B*/, int /*ldb*/,
                                         const double* /*beta*/, double* /*C*/,
                                         int /*ldc*/);
using cublasDsyrk_t = cublasStatus_t (*)(cublasHandle_t, int /*uplo*/,
                                         int /*trans*/, int /*n*/, int /*k*/,
                                         const double* /*alpha*/,
                                         const double* /*A*/, int /*lda*/,
                                         const double* /*beta*/, double* /*C*/,
                                         int /*ldc*/);
constexpr int kCublasStatusSuccess = 0;
constexpr int kCublasOpN = 0;  // CUBLAS_OP_N

// Loader/step chatter toggle; failures print regardless. Plain bool
// (not atomic): set once from config wiring before first use.
bool g_cusolver_eigh_verbose = false;

}  // namespace

void CusolverEighLib::setVerbose(bool verbose) noexcept
{
    g_cusolver_eigh_verbose = verbose;
}

struct CusolverEighLib::Impl {
    mutable std::mutex mu;
    void* cudart_handle = nullptr;
    void* cusolver_handle = nullptr;

    cudaMalloc_t cudaMalloc = nullptr;
    cudaFree_t cudaFree = nullptr;
    cudaMemcpy_t cudaMemcpy = nullptr;
    cudaDeviceSynchronize_t cudaDeviceSynchronize = nullptr;
    cudaGetDeviceCount_t cudaGetDeviceCount = nullptr;
    cudaSetDevice_t cudaSetDevice = nullptr;

    cusolverDnCreate_t cusolverDnCreate = nullptr;
    cusolverDnDestroy_t cusolverDnDestroy = nullptr;
    cusolverDnDsyevd_bufferSize_t cusolverDnDsyevd_bufferSize = nullptr;
    cusolverDnDsyevd_t cusolverDnDsyevd = nullptr;
    cusolverDnDpotrf_bufferSize_t cusolverDnDpotrf_bufferSize = nullptr;
    cusolverDnDpotrf_t cusolverDnDpotrf = nullptr;
    // Process-lifetime cuSOLVER context, created lazily on first GPU solve.
    // Reusing one handle avoids per-call internal workspace/stream allocs.
    cusolverDnHandle_t cusolver_ctx = nullptr;
    bool cusolver_ctx_failed = false;

    void* cublas_handle_lib = nullptr;
    cublasCreate_t cublasCreate = nullptr;
    cublasDestroy_t cublasDestroy = nullptr;
    cublasDgemm_t cublasDgemm = nullptr;
    cublasDsyrk_t cublasDsyrk = nullptr;
    bool cublas_symbols_loaded = false;
    // Process-lifetime cuBLAS context, created lazily on first gemmNN.
    // Each cublasCreate allocates a fresh device workspace, which is
    // per-append overhead the singleton pattern avoids; the driver
    // reclaims it at process exit.
    cublasHandle_t cublas_ctx = nullptr;
    bool cublas_ctx_failed = false;

    // Grow-only device scratch pool. Every solve/product previously
    // paired a cudaMalloc with a cudaFree, so a run issued one
    // allocation per buffer per call (measured: 14347 cudaMalloc plus
    // 19796 cudaFree on one Baker cell). The buffers hold no state
    // between calls -- each is fully overwritten by the host-to-device
    // copy or by the kernel that writes it -- so a buffer large enough
    // for the current call can simply be reused. Freed by the driver at
    // process exit.
    struct Scratch {
        double* ptr = nullptr;
        std::size_t bytes = 0;
    };
    Scratch eig_a, eig_w, eig_work, eig_info;
    Scratch gemm_a, gemm_b, gemm_c;
    // The resident triangular factor of trsmLowerResident and the epoch
    // and order it was uploaded for.
    Scratch trsm_l, trsm_b;
    std::uint64_t trsm_epoch = 0;
    int trsm_n = 0;
    bool trsm_resident = false;
    cublasDtrsm_t cublasDtrsm = nullptr;

    [[nodiscard]] std::size_t totalScratchBytes() const noexcept
    {
        return eig_a.bytes + eig_w.bytes + eig_work.bytes + eig_info.bytes +
               gemm_a.bytes + gemm_b.bytes + gemm_c.bytes + trsm_l.bytes +
               trsm_b.bytes;
    }

    bool ensureCusolverCtx(const char*& fail_step, int& fail_rc)
    {
        if (cusolver_ctx != nullptr) return true;
        if (cusolver_ctx_failed) {
            fail_step = "cusolverDnCreate(cached_fail)";
            fail_rc = -1;
            return false;
        }
        const int rc = cusolverDnCreate(&cusolver_ctx);
        if (rc != kCusolverStatusSuccess) {
            cusolver_ctx = nullptr;
            cusolver_ctx_failed = true;
            fail_step = "cusolverDnCreate";
            fail_rc = rc;
            return false;
        }
        return true;
    }

    /// Ensure @p s holds at least @p bytes of device memory. Returns
    /// false (leaving the pool consistent) when the allocation fails.
    bool reserve(Scratch& s, std::size_t bytes)
    {
        if (bytes == 0) return true;
        if (s.ptr != nullptr && s.bytes >= bytes) return true;
        if (s.ptr != nullptr) {
            cudaFree(s.ptr);
            s.ptr = nullptr;
            s.bytes = 0;
        }
        void* raw = nullptr;
        if (cudaMalloc(&raw, bytes) != kCudaSuccess || raw == nullptr) {
            return false;
        }
        s.ptr = static_cast<double*>(raw);
        s.bytes = bytes;
        return true;
    }

    bool symbols_loaded = false;
    bool device_present = false;

    template <typename Fn>
    static Fn sym(void* handle, const char* name)
    {
        return reinterpret_cast<Fn>(dlsym(handle, name));
    }

    void load()
    {
        const bool verbose = g_cusolver_eigh_verbose;

        // RTLD_LAZY (not RTLD_NOW): inside a host process that has already
        // loaded another CUDA runtime (e.g. the metatomic/torch oracle's
        // bundled libs), eager resolution of libcusolver against an
        // incompatible pre-loaded libcublasLt/libcublas/libnvJitLink can make
        // dlopen fail outright. Lazy binding defers symbol resolution to call
        // time, and pre-loading the direct dependencies below (RTLD_GLOBAL)
        // gives the loader the matching versions from the conda env first.
        const int flags = RTLD_LAZY | RTLD_GLOBAL;
        const char* deps[] = {"libnvJitLink.so.13",
                              "libnvJitLink.so.12",
                              "libnvJitLink.so",
                              "libcublas.so.13",
                              "libcublas.so.12",
                              "libcublas.so",
                              "libcublasLt.so.13",
                              "libcublasLt.so.12",
                              "libcublasLt.so",
                              nullptr};
        for (int i = 0; deps[i] != nullptr; ++i)
            dlopen(deps[i], flags);
        // Re-dlopen whichever cublas is now resident purely to retain a
        // handle for the dgemm/dsyrk/dtrsm symbols; the soname is already
        // mapped, so this cannot change the load order above.
        const char* cublas_libs[] = {"libcublas.so.13", "libcublas.so.12",
                                     "libcublas.so", nullptr};
        for (int i = 0; cublas_libs[i] != nullptr; ++i) {
            cublas_handle_lib = dlopen(cublas_libs[i], flags);
            if (cublas_handle_lib != nullptr) break;
        }

        const char* cudart_libs[] = {"libcudart.so.13", "libcudart.so.12",
                                     "libcudart.so", "libcudart.so.11.0",
                                     "libcudart.so.11", nullptr};
        for (int i = 0; cudart_libs[i] != nullptr; ++i) {
            cudart_handle = dlopen(cudart_libs[i], flags);
            if (cudart_handle != nullptr) break;
        }
        const char* cusolver_libs[] = {"libcusolver.so.13", "libcusolver.so.12",
                                       "libcusolver.so.11", "libcusolver.so",
                                       nullptr};
        for (int i = 0; cusolver_libs[i] != nullptr; ++i) {
            cusolver_handle = dlopen(cusolver_libs[i], flags);
            if (cusolver_handle != nullptr) break;
        }
        if (cudart_handle == nullptr || cusolver_handle == nullptr) {
            if (verbose)
                std::fprintf(stderr,
                             "[CusolverEigh] dlopen failed (cudart=%p "
                             "cusolver=%p): %s -> CPU fallback\n",
                             cudart_handle, cusolver_handle, dlerror());
            return;
        }

        cudaMalloc = sym<cudaMalloc_t>(cudart_handle, "cudaMalloc");
        cudaFree = sym<cudaFree_t>(cudart_handle, "cudaFree");
        cudaMemcpy = sym<cudaMemcpy_t>(cudart_handle, "cudaMemcpy");
        cudaDeviceSynchronize = sym<cudaDeviceSynchronize_t>(
            cudart_handle, "cudaDeviceSynchronize");
        cudaGetDeviceCount =
            sym<cudaGetDeviceCount_t>(cudart_handle, "cudaGetDeviceCount");
        cudaSetDevice = sym<cudaSetDevice_t>(cudart_handle, "cudaSetDevice");

        cusolverDnCreate =
            sym<cusolverDnCreate_t>(cusolver_handle, "cusolverDnCreate");
        cusolverDnDestroy =
            sym<cusolverDnDestroy_t>(cusolver_handle, "cusolverDnDestroy");
        cusolverDnDsyevd_bufferSize = sym<cusolverDnDsyevd_bufferSize_t>(
            cusolver_handle, "cusolverDnDsyevd_bufferSize");
        cusolverDnDsyevd =
            sym<cusolverDnDsyevd_t>(cusolver_handle, "cusolverDnDsyevd");
        cusolverDnDpotrf_bufferSize = sym<cusolverDnDpotrf_bufferSize_t>(
            cusolver_handle, "cusolverDnDpotrf_bufferSize");
        cusolverDnDpotrf =
            sym<cusolverDnDpotrf_t>(cusolver_handle, "cusolverDnDpotrf");

        if (cublas_handle_lib != nullptr) {
            cublasCreate =
                sym<cublasCreate_t>(cublas_handle_lib, "cublasCreate_v2");
            cublasDestroy =
                sym<cublasDestroy_t>(cublas_handle_lib, "cublasDestroy_v2");
            cublasDgemm =
                sym<cublasDgemm_t>(cublas_handle_lib, "cublasDgemm_v2");
            cublasDsyrk =
                sym<cublasDsyrk_t>(cublas_handle_lib, "cublasDsyrk_v2");
            cublasDtrsm =
                sym<cublasDtrsm_t>(cublas_handle_lib, "cublasDtrsm_v2");
            cublas_symbols_loaded =
                cublasCreate && cublasDestroy && cublasDgemm;
        }

        symbols_loaded = cudaMalloc && cudaFree && cudaMemcpy &&
                         cudaDeviceSynchronize && cudaGetDeviceCount &&
                         cusolverDnCreate && cusolverDnDestroy &&
                         cusolverDnDsyevd_bufferSize && cusolverDnDsyevd;
        if (!symbols_loaded) {
            if (verbose)
                std::fprintf(stderr,
                             "[CusolverEigh] symbols_loaded=0 "
                             "(cudart=%p cusolver=%p) -> CPU fallback\n",
                             cudart_handle, cusolver_handle);
            return;
        }

        int count = 0;
        const cudaError_t cnt_rc = cudaGetDeviceCount(&count);
        device_present = (cnt_rc == kCudaSuccess) && count > 0;
        if (verbose)
            std::fprintf(stderr,
                         "[CusolverEigh] symbols_loaded=1 "
                         "cudaGetDeviceCount rc=%d count=%d -> %s\n",
                         cnt_rc, count,
                         device_present ? "GPU path armed" : "CPU fallback");
    }
};

CusolverEighLib::CusolverEighLib() : impl_(new Impl())
{
    impl_->load();
}

CusolverEighLib::~CusolverEighLib()
{
    delete impl_;
}

CusolverEighLib& CusolverEighLib::instance()
{
    static CusolverEighLib lib;
    return lib;
}

bool CusolverEighLib::available() const noexcept
{
    return impl_ != nullptr && impl_->symbols_loaded && impl_->device_present;
}

bool CusolverEighLib::allEigenpairs(const Eigen::MatrixXd& sym,
                                    Eigen::VectorXd& evals,
                                    Eigen::MatrixXd& evecs) const
{
    if (!available()) return false;
    if (sym.rows() != sym.cols()) return false;
    if (sym.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return false;

    const int n = static_cast<int>(sym.rows());
    if (n == 0) {
        evals.resize(0);
        evecs.resize(0, 0);
        return true;
    }
    // GPU dispatch floor: below this size the PCIe roundtrip dwarfs the
    // O(n^3) work and the CPU dsyevd is faster outright, so tiny solves
    // (the CuH2 dimer's n=14 covariances) never leave the host. This
    // also keeps small-system runs off a layout-and-timing-sensitive
    // crash in the dlopen'd cuSOLVER interop observed only when the
    // device path engages at small n (bisect-confirmed unreachable-code
    // trigger commit, valgrind-clean, CUDA_VISIBLE_DEVICES=""
    // discriminates); the interop defect is tracked separately.
    constexpr int kMinGpuEighN = 128;
    if (n < kMinGpuEighN) return false;

    Impl& d = *impl_;
    std::lock_guard<std::mutex> lock(d.mu);

    // cusolverDnDsyevd overwrites A (column-major, lower triangle read) with
    // the orthonormal eigenvectors as columns and fills W with ascending
    // eigenvalues -- identical layout/order to Eigen SelfAdjointEigenSolver and
    // LAPACK dsyevr range 'A'. EigenMatrix is ColMajor so the host buffer maps
    // 1:1 onto the device column-major array.
    Eigen::MatrixXd a = sym;  // working copy, overwritten with eigenvectors
    const std::size_t bytes_a = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(n) * sizeof(double);
    const std::size_t bytes_w = static_cast<std::size_t>(n) * sizeof(double);

    double* d_a = nullptr;
    double* d_w = nullptr;
    double* d_work = nullptr;
    int* d_info = nullptr;
    bool ok = false;

    // Per-step rc capture so a verbose run names the exact failing call (CUDA
    // and cuSOLVER status codes share no enum, hence the labelled step).
    const char* fail_step = nullptr;
    int fail_rc = 0;
    auto chk = [&](const char* step, int rc, int ok_code) -> bool {
        if (rc == ok_code) return true;
        fail_step = step;
        fail_rc = rc;
        return false;
    };

    do {
        // A separate dlopen'd cudart runtime has no current device until one is
        // set; without this the first cudaMalloc fails when the host process's
        // CUDA context was created through a different runtime (torch's).
        if (d.cudaSetDevice != nullptr &&
            !chk("cudaSetDevice", d.cudaSetDevice(0), kCudaSuccess))
            break;
        if (!d.ensureCusolverCtx(fail_step, fail_rc)) break;
        if (!chk("reserve(A)", d.reserve(d.eig_a, bytes_a) ? 0 : 1, 0)) break;
        if (!chk("reserve(W)", d.reserve(d.eig_w, bytes_w) ? 0 : 1, 0)) break;
        if (!chk("reserve(info)", d.reserve(d.eig_info, sizeof(int)) ? 0 : 1,
                 0))
            break;
        d_a = d.eig_a.ptr;
        d_w = d.eig_w.ptr;
        d_info = reinterpret_cast<int*>(d.eig_info.ptr);
        if (!chk("cudaMemcpy(A,HtoD)",
                 d.cudaMemcpy(d_a, a.data(), bytes_a, kCudaMemcpyHostToDevice),
                 kCudaSuccess))
            break;

        int lwork = 0;
        if (!chk("syevd_bufferSize",
                 d.cusolverDnDsyevd_bufferSize(d.cusolver_ctx,
                                               kCusolverEigModeVector,
                                               kCublasFillModeLower, n, d_a, n,
                                               d_w, &lwork),
                 kCusolverStatusSuccess))
            break;
        if (lwork < 0) {
            fail_step = "lwork<0";
            fail_rc = lwork;
            break;
        }
        if (!chk("reserve(work)",
                 d.reserve(d.eig_work,
                           static_cast<std::size_t>(lwork) * sizeof(double))
                     ? 0
                     : 1,
                 0))
            break;
        d_work = d.eig_work.ptr;

        if (!chk("cusolverDnDsyevd",
                 d.cusolverDnDsyevd(d.cusolver_ctx, kCusolverEigModeVector,
                                    kCublasFillModeLower, n, d_a, n, d_w,
                                    d_work, lwork, d_info),
                 kCusolverStatusSuccess))
            break;
        if (!chk("cudaDeviceSynchronize", d.cudaDeviceSynchronize(),
                 kCudaSuccess))
            break;

        int info = 1;
        if (!chk("cudaMemcpy(info,DtoH)",
                 d.cudaMemcpy(&info, d_info, sizeof(int),
                              kCudaMemcpyDeviceToHost),
                 kCudaSuccess))
            break;
        if (info != 0) {  // syevd failed to converge
            fail_step = "syevd_info";
            fail_rc = info;
            break;
        }

        evals.resize(n);
        evecs.resize(n, n);
        if (!chk("cudaMemcpy(W,DtoH)",
                 d.cudaMemcpy(evals.data(), d_w, bytes_w,
                              kCudaMemcpyDeviceToHost),
                 kCudaSuccess))
            break;
        if (!chk("cudaMemcpy(V,DtoH)",
                 d.cudaMemcpy(evecs.data(), d_a, bytes_a,
                              kCudaMemcpyDeviceToHost),
                 kCudaSuccess))
            break;
        ok = true;
    } while (false);

    // A GPU eigensolve failure silently degrading to the CPU path is a
    // wall-time cliff worth surfacing, but gated behind the same verbose flag
    // as the availability probes above: on a device where the dlopen'd cuSOLVER
    // interop is unreliable (tracked-separately defect) it fires on EVERY
    // eigensolve, which spams a production run and its captured stderr. The CPU
    // fallback produces correct results either way; set verbose to trace it.
    if (!ok && g_cusolver_eigh_verbose) {
        std::fprintf(stderr,
                     "[CusolverEigh] GPU eigensolve FAILED at %s rc=%d (n=%d) "
                     "-> CPU fallback\n",
                     fail_step ? fail_step : "?", fail_rc, n);
    }

    // One-time confirmation that the GPU eigensolve actually ran. Printed
    // unconditionally (once per process) so every GPU run -- campaign cell or
    // validation -- self-documents that the dual-kernel eigensolve engaged the
    // GPU rather than the CPU fallback, without depending on an env var being
    // forwarded through mpirun.
    if (ok) {
        static bool announced = false;
        if (!announced) {
            announced = true;
            std::fprintf(stderr,
                         "[CusolverEigh] cuSOLVER syevd active on GPU "
                         "(first solve n=%d)\n",
                         n);
        }
    }

    return ok;
}

bool CusolverEighLib::allEigenvalues(const Eigen::MatrixXd& sym,
                                     Eigen::VectorXd& evals) const
{
    if (!available()) return false;
    if (sym.rows() != sym.cols()) return false;
    if (sym.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return false;

    const int n = static_cast<int>(sym.rows());
    if (n == 0) {
        evals.resize(0);
        return true;
    }
    constexpr int kMinGpuEighN = 128;
    if (n < kMinGpuEighN) return false;

    Impl& d = *impl_;
    std::lock_guard<std::mutex> lock(d.mu);
    const std::size_t bytes_a = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(n) * sizeof(double);
    const std::size_t bytes_w = static_cast<std::size_t>(n) * sizeof(double);

    const char* fail_step = nullptr;
    int fail_rc = 0;
    auto chk = [&](const char* step, int rc, int ok_code) -> bool {
        if (rc == ok_code) return true;
        fail_step = step;
        fail_rc = rc;
        return false;
    };

    bool ok = false;
    do {
        if (d.cudaSetDevice != nullptr &&
            !chk("cudaSetDevice", d.cudaSetDevice(0), kCudaSuccess))
            break;
        if (!d.ensureCusolverCtx(fail_step, fail_rc)) break;
        if (!chk("reserve(A)", d.reserve(d.eig_a, bytes_a) ? 0 : 1, 0)) break;
        if (!chk("reserve(W)", d.reserve(d.eig_w, bytes_w) ? 0 : 1, 0)) break;
        if (!chk("reserve(info)", d.reserve(d.eig_info, sizeof(int)) ? 0 : 1,
                 0))
            break;
        int* d_info = reinterpret_cast<int*>(d.eig_info.ptr);
        if (!chk("cudaMemcpy(A,HtoD)",
                 d.cudaMemcpy(d.eig_a.ptr, sym.data(), bytes_a,
                              kCudaMemcpyHostToDevice),
                 kCudaSuccess))
            break;
        int lwork = 0;
        if (!chk("syevd_bufferSize",
                 d.cusolverDnDsyevd_bufferSize(d.cusolver_ctx,
                                               kCusolverEigModeNovector,
                                               kCublasFillModeLower, n,
                                               d.eig_a.ptr, n, d.eig_w.ptr,
                                               &lwork),
                 kCusolverStatusSuccess))
            break;
        if (lwork < 0) {
            fail_step = "lwork<0";
            fail_rc = lwork;
            break;
        }
        if (!chk("reserve(work)",
                 d.reserve(d.eig_work,
                           static_cast<std::size_t>(lwork) * sizeof(double))
                     ? 0
                     : 1,
                 0))
            break;
        if (!chk("cusolverDnDsyevd(novec)",
                 d.cusolverDnDsyevd(d.cusolver_ctx, kCusolverEigModeNovector,
                                    kCublasFillModeLower, n, d.eig_a.ptr, n,
                                    d.eig_w.ptr, d.eig_work.ptr, lwork, d_info),
                 kCusolverStatusSuccess))
            break;
        if (!chk("cudaDeviceSynchronize", d.cudaDeviceSynchronize(),
                 kCudaSuccess))
            break;
        int info = 1;
        if (!chk("cudaMemcpy(info,DtoH)",
                 d.cudaMemcpy(&info, d_info, sizeof(int),
                              kCudaMemcpyDeviceToHost),
                 kCudaSuccess))
            break;
        if (info != 0) {
            fail_step = "syevd_novec_info";
            fail_rc = info;
            break;
        }
        evals.resize(n);
        if (!chk("cudaMemcpy(W,DtoH)",
                 d.cudaMemcpy(evals.data(), d.eig_w.ptr, bytes_w,
                              kCudaMemcpyDeviceToHost),
                 kCudaSuccess))
            break;
        ok = true;
    } while (false);

    if (!ok && g_cusolver_eigh_verbose) {
        std::fprintf(stderr,
                     "[CusolverEigh] GPU syevd(novec) FAILED at %s rc=%d "
                     "(n=%d) -> CPU fallback\n",
                     fail_step ? fail_step : "?", fail_rc, n);
    }
    return ok;
}

bool CusolverEighLib::choleskyLower(const Eigen::MatrixXd& sym,
                                    Eigen::MatrixXd& L) const
{
    if (!available() || impl_->cusolverDnDpotrf == nullptr ||
        impl_->cusolverDnDpotrf_bufferSize == nullptr)
        return false;
    if (sym.rows() != sym.cols()) return false;
    if (sym.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return false;
    const int n = static_cast<int>(sym.rows());
    constexpr int kMinGpuCholN = 128;
    if (n < kMinGpuCholN) return false;

    Impl& d = *impl_;
    std::lock_guard<std::mutex> lock(d.mu);
    const std::size_t bytes_a = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(n) * sizeof(double);
    const char* fail_step = nullptr;
    int fail_rc = 0;
    auto chk = [&](const char* step, int rc, int ok_code) -> bool {
        if (rc == ok_code) return true;
        fail_step = step;
        fail_rc = rc;
        return false;
    };

    bool ok = false;
    do {
        if (d.cudaSetDevice != nullptr &&
            !chk("cudaSetDevice", d.cudaSetDevice(0), kCudaSuccess))
            break;
        if (!d.ensureCusolverCtx(fail_step, fail_rc)) break;
        if (!chk("reserve(A)", d.reserve(d.eig_a, bytes_a) ? 0 : 1, 0)) break;
        if (!chk("reserve(info)", d.reserve(d.eig_info, sizeof(int)) ? 0 : 1,
                 0))
            break;
        int* d_info = reinterpret_cast<int*>(d.eig_info.ptr);
        if (!chk("cudaMemcpy(A,HtoD)",
                 d.cudaMemcpy(d.eig_a.ptr, sym.data(), bytes_a,
                              kCudaMemcpyHostToDevice),
                 kCudaSuccess))
            break;
        int lwork = 0;
        if (!chk("potrf_bufferSize",
                 d.cusolverDnDpotrf_bufferSize(d.cusolver_ctx,
                                               kCublasFillModeLower, n,
                                               d.eig_a.ptr, n, &lwork),
                 kCusolverStatusSuccess))
            break;
        if (lwork < 0) {
            fail_step = "potrf_lwork<0";
            fail_rc = lwork;
            break;
        }
        const std::size_t work_bytes =
            static_cast<std::size_t>(lwork > 0 ? lwork : 1) * sizeof(double);
        if (!chk("reserve(work)", d.reserve(d.eig_work, work_bytes) ? 0 : 1, 0))
            break;
        if (!chk("cusolverDnDpotrf",
                 d.cusolverDnDpotrf(d.cusolver_ctx, kCublasFillModeLower, n,
                                    d.eig_a.ptr, n, d.eig_work.ptr, lwork,
                                    d_info),
                 kCusolverStatusSuccess))
            break;
        if (!chk("cudaDeviceSynchronize", d.cudaDeviceSynchronize(),
                 kCudaSuccess))
            break;
        int info = 1;
        if (!chk("cudaMemcpy(info,DtoH)",
                 d.cudaMemcpy(&info, d_info, sizeof(int),
                              kCudaMemcpyDeviceToHost),
                 kCudaSuccess))
            break;
        if (info != 0) {
            fail_step = "potrf_info";
            fail_rc = info;
            break;
        }
        L.resize(n, n);
        if (!chk("cudaMemcpy(L,DtoH)",
                 d.cudaMemcpy(L.data(), d.eig_a.ptr, bytes_a,
                              kCudaMemcpyDeviceToHost),
                 kCudaSuccess))
            break;
        for (int j = 1; j < n; ++j)
            for (int i = 0; i < j; ++i)
                L(i, j) = 0.0;
        ok = true;
    } while (false);

    if (!ok && g_cusolver_eigh_verbose) {
        std::fprintf(stderr,
                     "[CusolverEigh] GPU potrf FAILED at %s rc=%d (n=%d) "
                     "-> CPU fallback\n",
                     fail_step ? fail_step : "?", fail_rc, n);
    }
    return ok;
}

bool CusolverEighLib::syrkAAt(const Eigen::MatrixXd& A,
                              Eigen::MatrixXd& C) const
{
    if (!available() || !impl_->cublas_symbols_loaded ||
        impl_->cublasDsyrk == nullptr)
        return false;
    const Eigen::Index n64 = A.rows();
    const Eigen::Index k64 = A.cols();
    constexpr Eigen::Index kIntMax =
        static_cast<Eigen::Index>(std::numeric_limits<int>::max());
    if (n64 > kIntMax || k64 > kIntMax) return false;
    constexpr Eigen::Index kMinGpuSyrkDim = 128;
    if (n64 < kMinGpuSyrkDim || k64 < kMinGpuSyrkDim) return false;

    const int n = static_cast<int>(n64);
    const int k = static_cast<int>(k64);
    Impl& d = *impl_;
    std::lock_guard<std::mutex> lock(d.mu);
    const std::size_t bytes_a = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(k) * sizeof(double);
    const std::size_t bytes_c = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(n) * sizeof(double);
    const char* fail_step = nullptr;
    int fail_rc = 0;
    auto chk = [&](const char* step, int rc, int ok_code) -> bool {
        if (rc == ok_code) return true;
        fail_step = step;
        fail_rc = rc;
        return false;
    };

    bool ok = false;
    do {
        if (d.cudaSetDevice != nullptr &&
            !chk("cudaSetDevice", d.cudaSetDevice(0), kCudaSuccess))
            break;
        if (d.cublas_ctx == nullptr) {
            if (d.cublas_ctx_failed) break;
            if (!chk("cublasCreate", d.cublasCreate(&d.cublas_ctx),
                     kCublasStatusSuccess)) {
                d.cublas_ctx = nullptr;
                d.cublas_ctx_failed = true;
                break;
            }
        }
        if (!chk("reserve(A)", d.reserve(d.gemm_a, bytes_a) ? 0 : 1, 0)) break;
        if (!chk("reserve(C)", d.reserve(d.gemm_c, bytes_c) ? 0 : 1, 0)) break;
        if (!chk("cudaMemcpy(A,HtoD)",
                 d.cudaMemcpy(d.gemm_a.ptr, A.data(), bytes_a,
                              kCudaMemcpyHostToDevice),
                 kCudaSuccess))
            break;
        const double alpha = 1.0;
        const double beta = 0.0;
        if (!chk("cublasDsyrk",
                 d.cublasDsyrk(d.cublas_ctx, kCublasFillModeLower, kCublasOpN,
                               n, k, &alpha, d.gemm_a.ptr, n, &beta,
                               d.gemm_c.ptr, n),
                 kCublasStatusSuccess))
            break;
        if (!chk("cudaDeviceSynchronize", d.cudaDeviceSynchronize(),
                 kCudaSuccess))
            break;
        C.resize(n, n);
        if (!chk("cudaMemcpy(C,DtoH)",
                 d.cudaMemcpy(C.data(), d.gemm_c.ptr, bytes_c,
                              kCudaMemcpyDeviceToHost),
                 kCudaSuccess))
            break;
        for (int j = 0; j < n; ++j)
            for (int i = j + 1; i < n; ++i)
                C(j, i) = C(i, j);
        ok = true;
    } while (false);

    if (!ok && g_cusolver_eigh_verbose) {
        std::fprintf(stderr,
                     "[CusolverEigh] GPU dsyrk FAILED at %s rc=%d (n=%d k=%d) "
                     "-> CPU fallback\n",
                     fail_step ? fail_step : "?", fail_rc, n, k);
    }
    return ok;
}

std::size_t CusolverEighLib::peakScratchBytes() const noexcept
{
    if (impl_ == nullptr) return 0;
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->totalScratchBytes();
}

bool CusolverEighLib::gemmNN(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                             Eigen::MatrixXd& C) const
{
    if (!available() || !impl_->cublas_symbols_loaded) return false;
    if (A.cols() != B.rows()) return false;
    const Eigen::Index m64 = A.rows();
    const Eigen::Index k64 = A.cols();
    const Eigen::Index n64 = B.cols();
    constexpr Eigen::Index kIntMax =
        static_cast<Eigen::Index>(std::numeric_limits<int>::max());
    if (m64 > kIntMax || k64 > kIntMax || n64 > kIntMax) return false;
    // Dispatch floor mirrors the eigensolve's: below it the PCIe roundtrip
    // dwarfs the O(mnk) work and the host product wins outright.
    constexpr int kMinGpuGemmDim = 128;
    if (m64 < kMinGpuGemmDim || k64 < kMinGpuGemmDim || n64 < kMinGpuGemmDim)
        return false;
    const int m = static_cast<int>(m64);
    const int k = static_cast<int>(k64);
    const int n = static_cast<int>(n64);

    Impl& d = *impl_;
    std::lock_guard<std::mutex> lock(d.mu);
    const std::size_t bytes_a = static_cast<std::size_t>(m) *
                                static_cast<std::size_t>(k) * sizeof(double);
    const std::size_t bytes_b = static_cast<std::size_t>(k) *
                                static_cast<std::size_t>(n) * sizeof(double);
    const std::size_t bytes_c = static_cast<std::size_t>(m) *
                                static_cast<std::size_t>(n) * sizeof(double);

    double* d_a = nullptr;
    double* d_b = nullptr;
    double* d_c = nullptr;
    bool ok = false;

    // Scratch is pooled across calls; nothing to release here.
    auto cleanup = [] {};

    const char* fail_step = nullptr;
    int fail_rc = 0;
    auto chk = [&](const char* step, int rc, int ok_code) -> bool {
        if (rc == ok_code) return true;
        fail_step = step;
        fail_rc = rc;
        return false;
    };

    do {
        if (d.cudaSetDevice != nullptr &&
            !chk("cudaSetDevice", d.cudaSetDevice(0), kCudaSuccess))
            break;
        if (d.cublas_ctx == nullptr) {
            if (d.cublas_ctx_failed) break;
            if (!chk("cublasCreate", d.cublasCreate(&d.cublas_ctx),
                     kCublasStatusSuccess)) {
                d.cublas_ctx = nullptr;
                d.cublas_ctx_failed = true;
                break;
            }
        }
        if (!chk("reserve(A)", d.reserve(d.gemm_a, bytes_a) ? 0 : 1, 0)) break;
        if (!chk("reserve(B)", d.reserve(d.gemm_b, bytes_b) ? 0 : 1, 0)) break;
        if (!chk("reserve(C)", d.reserve(d.gemm_c, bytes_c) ? 0 : 1, 0)) break;
        d_a = d.gemm_a.ptr;
        d_b = d.gemm_b.ptr;
        d_c = d.gemm_c.ptr;
        if (!chk("cudaMemcpy(A,HtoD)",
                 d.cudaMemcpy(d_a, A.data(), bytes_a, kCudaMemcpyHostToDevice),
                 kCudaSuccess))
            break;
        if (!chk("cudaMemcpy(B,HtoD)",
                 d.cudaMemcpy(d_b, B.data(), bytes_b, kCudaMemcpyHostToDevice),
                 kCudaSuccess))
            break;

        const double alpha = 1.0;
        const double beta = 0.0;
        if (!chk("cublasDgemm",
                 d.cublasDgemm(d.cublas_ctx, kCublasOpN, kCublasOpN, m, n, k,
                               &alpha, d_a, m, d_b, k, &beta, d_c, m),
                 kCublasStatusSuccess))
            break;
        if (!chk("cudaDeviceSynchronize", d.cudaDeviceSynchronize(),
                 kCudaSuccess))
            break;

        C.resize(m, n);
        if (!chk("cudaMemcpy(C,DtoH)",
                 d.cudaMemcpy(C.data(), d_c, bytes_c, kCudaMemcpyDeviceToHost),
                 kCudaSuccess))
            break;
        ok = true;
    } while (false);

    if (!ok && fail_step != nullptr) {
        std::fprintf(stderr,
                     "[CusolverEigh] GPU dgemm FAILED at %s rc=%d "
                     "(m=%d n=%d k=%d) -> CPU fallback\n",
                     fail_step, fail_rc, m, n, k);
    }

    cleanup();
    return ok;
}

bool CusolverEighLib::trsmLowerResident(std::uint64_t epoch,
                                        const Eigen::MatrixXd& L,
                                        Eigen::MatrixXd& B) const
{
    if (!available() || !impl_->cublas_symbols_loaded ||
        impl_->cublasDtrsm == nullptr)
        return false;
    if (L.rows() != L.cols() || B.rows() != L.rows()) return false;
    constexpr Eigen::Index kIntMax =
        static_cast<Eigen::Index>(std::numeric_limits<int>::max());
    if (L.rows() > kIntMax || B.cols() > kIntMax) return false;
    // Below this order the solve is cheaper than the round trip.
    constexpr Eigen::Index kMinGpuTrsmOrder = 512;
    if (L.rows() < kMinGpuTrsmOrder || B.cols() == 0) return false;
    const int n = static_cast<int>(L.rows());
    const int m = static_cast<int>(B.cols());
    Impl& d = *impl_;
    std::lock_guard<std::mutex> lock(d.mu);
    const std::size_t bytes_l = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(n) * sizeof(double);
    const std::size_t bytes_b = static_cast<std::size_t>(n) *
                                static_cast<std::size_t>(m) * sizeof(double);
    bool ok = false;
    const char* fail_step = nullptr;
    int fail_rc = 0;
    auto chk = [&](const char* step, int rc, int ok_code) -> bool {
        if (rc == ok_code) return true;
        fail_step = step;
        fail_rc = rc;
        return false;
    };
    do {
        if (d.cudaSetDevice != nullptr &&
            !chk("cudaSetDevice", d.cudaSetDevice(0), kCudaSuccess))
            break;
        if (d.cublas_ctx == nullptr) {
            if (d.cublas_ctx_failed) break;
            if (!chk("cublasCreate", d.cublasCreate(&d.cublas_ctx),
                     kCublasStatusSuccess)) {
                d.cublas_ctx = nullptr;
                d.cublas_ctx_failed = true;
                break;
            }
        }
        if (!(d.trsm_resident && d.trsm_epoch == epoch && d.trsm_n == n)) {
            d.trsm_resident = false;
            if (!chk("reserve(L)", d.reserve(d.trsm_l, bytes_l) ? 0 : 1, 0))
                break;
            if (!chk("cudaMemcpy(L,HtoD)",
                     d.cudaMemcpy(d.trsm_l.ptr, L.data(), bytes_l,
                                  kCudaMemcpyHostToDevice),
                     kCudaSuccess))
                break;
            d.trsm_epoch = epoch;
            d.trsm_n = n;
            d.trsm_resident = true;
        }
        if (!chk("reserve(B)", d.reserve(d.trsm_b, bytes_b) ? 0 : 1, 0)) break;
        if (!chk("cudaMemcpy(B,HtoD)",
                 d.cudaMemcpy(d.trsm_b.ptr, B.data(), bytes_b,
                              kCudaMemcpyHostToDevice),
                 kCudaSuccess))
            break;
        const double alpha = 1.0;
        // cublasSideMode_t CUBLAS_SIDE_LEFT = 0, cublasFillMode_t
        // CUBLAS_FILL_MODE_LOWER = 0, cublasOperation_t CUBLAS_OP_N = 0,
        // cublasDiagType_t CUBLAS_DIAG_NON_UNIT = 0.
        if (!chk("cublasDtrsm",
                 d.cublasDtrsm(d.cublas_ctx, 0, 0, 0, 0, n, m, &alpha,
                               d.trsm_l.ptr, n, d.trsm_b.ptr, n),
                 kCublasStatusSuccess))
            break;
        if (!chk("cudaDeviceSynchronize", d.cudaDeviceSynchronize(),
                 kCudaSuccess))
            break;
        if (!chk("cudaMemcpy(B,DtoH)",
                 d.cudaMemcpy(B.data(), d.trsm_b.ptr, bytes_b,
                              kCudaMemcpyDeviceToHost),
                 kCudaSuccess))
            break;
        ok = true;
    } while (false);
    if (!ok) {
        d.trsm_resident = false;
        if (fail_step != nullptr)
            std::fprintf(stderr,
                         "[CusolverEigh] GPU dtrsm FAILED at %s rc=%d "
                         "(n=%d m=%d) -> CPU fallback\n",
                         fail_step, fail_rc, n, m);
    }
    return ok;
}

}  // namespace linalg
}  // namespace gpr
