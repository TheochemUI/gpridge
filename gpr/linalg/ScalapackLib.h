// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file ScalapackLib.h
 * @brief Runtime loader for ScaLAPACK / BLACS symbols (dlopen + dlsym).
 *
 * ScaLAPACK is loaded at runtime, not linked, so a single binary runs serially
 * on hosts without libscalapack and distributes on hosts that have it -- the
 * same pattern CusolverBackend uses for libcusolver/libcublas, and the way eOn
 * dlopens external potential libraries. Backend dispatch gates on
 * ScalapackLib::available() (false when libscalapack is absent) and falls back
 * to the Eigen serial path; nothing here throws on a missing library.
 *
 * MPI stays LINKED (it is the launch substrate -- mpirun-injected, and np==1
 * falls back to Eigen regardless). libscalapack calls MPI internally, so the
 * handle is opened RTLD_GLOBAL: the dlopen'd ScaLAPACK then resolves its MPI
 * symbols against the libmpi already linked into this process, keeping BLACS
 * grids and our MPI_COMM_WORLD on the same communicator. RTLD_LOCAL would let
 * ScaLAPACK bind a second libmpi and the contexts would not match.
 */

#ifndef GPR_LINALG_SCALAPACK_LIB_H_
#define GPR_LINALG_SCALAPACK_LIB_H_

#include <dlfcn.h>
#include <mpi.h>

#include <string>

namespace gpr {
namespace linalg {

class ScalapackLib {
public:
    // BLACS (C interface).
    using Cblacs_pinfo_t = void (*)(int*, int*);
    using Cblacs_get_t = void (*)(int, int, int*);
    using Cblacs_gridinit_t = void (*)(int*, const char*, int, int);
    using Cblacs_gridinfo_t = void (*)(int, int*, int*, int*, int*);
    using Cblacs_gridexit_t = void (*)(int);
    using Cblacs_exit_t = void (*)(int);
    using Cblacs2sys_handle_t = MPI_Comm (*)(int);
    using Csys2blacs_handle_t = int (*)(MPI_Comm);
    using Cfree_blacs_system_handle_t = void (*)(int);

    // ScaLAPACK tools (Fortran interface).
    using descinit_t = void (*)(int*, const int*, const int*, const int*,
                                const int*, const int*, const int*, const int*,
                                const int*, int*);
    using numroc_t = int (*)(const int*, const int*, const int*, const int*,
                             const int*);
    using Cpdgemr2d_t = void (*)(int, int, const double*, int, int, const int*,
                                 double*, int, int, const int*, int);

    // PBLAS / ScaLAPACK compute kernels.
    using pdgesvd_t = void (*)(const char*, const char*, const int*, const int*,
                               double*, const int*, const int*, const int*,
                               double*, double*, const int*, const int*,
                               const int*, double*, const int*, const int*,
                               const int*, double*, const int*, int*);
    using pdsyev_t = void (*)(const char*, const char*, const int*, double*,
                              const int*, const int*, const int*, double*,
                              double*, const int*, const int*, const int*,
                              double*, const int*, int*);
    using pdsyevd_t = void (*)(const char*, const char*, const int*, double*,
                               const int*, const int*, const int*, double*,
                               double*, const int*, const int*, const int*,
                               double*, const int*, int*, const int*, int*);
    using pdsyevr_t = void (*)(const char*, const char*, const char*,
                               const int*, double*, const int*, const int*,
                               const int*, const double*, const double*,
                               const int*, const int*, int*, int*, double*,
                               double*, const int*, const int*, const int*,
                               double*, const int*, int*, const int*, int*);
    using pdpotrf_t = void (*)(const char*, const int*, double*, const int*,
                               const int*, const int*, int*);
    using pdpotri_t = void (*)(const char*, const int*, double*, const int*,
                               const int*, const int*, int*);
    using pdtrtri_t = void (*)(const char*, const char*, const int*, double*,
                               const int*, const int*, const int*, int*);
    using pdtrsm_t = void (*)(const char*, const char*, const char*,
                              const char*, const int*, const int*,
                              const double*, const double*, const int*,
                              const int*, const int*, double*, const int*,
                              const int*, const int*);
    using pdgemv_t = void (*)(const char*, const int*, const int*,
                              const double*, const double*, const int*,
                              const int*, const int*, const double*, const int*,
                              const int*, const int*, const int*, const double*,
                              double*, const int*, const int*, const int*,
                              const int*);
    using pdsyrk_t = void (*)(const char*, const char*, const int*, const int*,
                              const double*, const double*, const int*,
                              const int*, const int*, const double*, double*,
                              const int*, const int*, const int*);
    using pdtran_t = void (*)(const int*, const int*, const double*,
                              const double*, const int*, const int*, const int*,
                              const double*, double*, const int*, const int*,
                              const int*);

    Cblacs_pinfo_t Cblacs_pinfo = nullptr;
    Cblacs_get_t Cblacs_get = nullptr;
    Cblacs_gridinit_t Cblacs_gridinit = nullptr;
    Cblacs_gridinfo_t Cblacs_gridinfo = nullptr;
    Cblacs_gridexit_t Cblacs_gridexit = nullptr;
    Cblacs_exit_t Cblacs_exit = nullptr;
    Cblacs2sys_handle_t Cblacs2sys_handle = nullptr;
    Csys2blacs_handle_t Csys2blacs_handle = nullptr;
    Cfree_blacs_system_handle_t Cfree_blacs_system_handle = nullptr;
    descinit_t descinit = nullptr;
    numroc_t numroc = nullptr;
    Cpdgemr2d_t Cpdgemr2d = nullptr;
    pdgesvd_t pdgesvd = nullptr;
    pdsyev_t pdsyev = nullptr;
    pdsyevd_t pdsyevd = nullptr;
    pdsyevr_t pdsyevr = nullptr;
    pdpotrf_t pdpotrf = nullptr;
    pdpotri_t pdpotri = nullptr;
    pdtrtri_t pdtrtri = nullptr;
    pdtrsm_t pdtrsm = nullptr;
    pdgemv_t pdgemv = nullptr;
    pdsyrk_t pdsyrk = nullptr;
    pdtran_t pdtran = nullptr;

    static ScalapackLib& instance()
    {
        static ScalapackLib lib;
        return lib;
    }

    // True iff libscalapack loaded and every required symbol resolved. Backend
    // dispatch must check this before calling any member; otherwise fall back
    // to the Eigen serial path.
    bool available() const noexcept
    {
        return available_;
    }

private:
    void* handle_ = nullptr;
    bool available_ = false;

    template <typename T>
    bool bind(T& fn, const char* name)
    {
        fn = reinterpret_cast<T>(dlsym(handle_, name));
        return fn != nullptr;
    }

    static void* open_adjacent(const std::string& self_dir) noexcept
    {
        const std::string sibling = self_dir + "/libscalapack.so";
        void* handle = dlopen(sibling.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (handle != nullptr) return handle;
        const std::string build_stripped =
            self_dir + "/subprojects/scalapack_stripped/libscalapack.so";
        return dlopen(build_stripped.c_str(), RTLD_NOW | RTLD_GLOBAL);
    }

    ScalapackLib()
    {
        // Prefer an adjacent stripped libscalapack.so beside libgpridge.so
        // (installed prefix or build-tree scalapack_stripped) so UMA/metatomic
        // builds do not load an unstripped conda libscalapack.so that pulls
        // libopenblas.so.0 into RTLD_GLOBAL via libblas.so.3/liblapack.so.3.
        Dl_info self_info{};
        std::string self_path;
        std::string self_dir;
        if (dladdr(reinterpret_cast<const void*>(&ScalapackLib::instance),
                   &self_info) != 0 &&
            self_info.dli_fname != nullptr) {
            self_path = self_info.dli_fname;
            const auto slash = self_path.rfind('/');
            if (slash != std::string::npos) {
                self_dir = self_path.substr(0, slash);
                handle_ = open_adjacent(self_dir);
            }
        }
#ifdef RTLD_NOLOAD
        // A host that loads libgpridge.so or a plugin linking it (such as
        // Python _core.so or ctypes.CDLL on libgpr_engine.so) with RTLD_LOCAL
        // hides libgpridge's private gpridge_blas_* aliases and linked libmpi
        // from dlopen(libscalapack.so, RTLD_NOW | RTLD_GLOBAL). Promote the
        // already-loaded object to RTLD_GLOBAL and retry before falling back.
        if (!handle_ && !self_path.empty()) {
            void* promoted =
                dlopen(self_path.c_str(), RTLD_NOW | RTLD_NOLOAD | RTLD_GLOBAL);
            if (promoted != nullptr) {
                dlclose(promoted);
                if (!self_dir.empty()) {
                    handle_ = open_adjacent(self_dir);
                }
            }
        }
#endif
        // conda-forge scalapack 2.1.0 bundles BLACS into libscalapack.so; try
        // the bare soname and common ABI versions. RTLD_GLOBAL so the loaded
        // ScaLAPACK resolves MPI against this process's linked libmpi.
        const char* names[] = {"libscalapack.so",         "libscalapack.so.2",
                               "libscalapack.so.2.1",     "libscalapack.so.1",
                               "libscalapack-openmpi.so", nullptr};
        for (int i = 0; !handle_ && names[i]; ++i) {
            handle_ = dlopen(names[i], RTLD_NOW | RTLD_GLOBAL);
        }
        if (!handle_) return;  // available_ stays false -> Eigen fallback

        bool ok = true;
        ok &= bind(Cblacs_pinfo, "Cblacs_pinfo");
        ok &= bind(Cblacs_get, "Cblacs_get");
        ok &= bind(Cblacs_gridinit, "Cblacs_gridinit");
        ok &= bind(Cblacs_gridinfo, "Cblacs_gridinfo");
        ok &= bind(Cblacs_gridexit, "Cblacs_gridexit");
        ok &= bind(Cblacs_exit, "Cblacs_exit");
        ok &= bind(Cblacs2sys_handle, "Cblacs2sys_handle");
        ok &= bind(Csys2blacs_handle, "Csys2blacs_handle");
        ok &= bind(Cfree_blacs_system_handle, "Cfree_blacs_system_handle");
        ok &= bind(descinit, "descinit_");
        ok &= bind(numroc, "numroc_");
        ok &= bind(Cpdgemr2d, "Cpdgemr2d");
        ok &= bind(pdgesvd, "pdgesvd_");
        ok &= bind(pdsyev, "pdsyev_");
        bind(pdsyevd, "pdsyevd_");
        bind(pdsyevr, "pdsyevr_");
        ok &= bind(pdpotrf, "pdpotrf_");
        ok &= bind(pdpotri, "pdpotri_");
        ok &= bind(pdtrtri, "pdtrtri_");
        ok &= bind(pdtrsm, "pdtrsm_");
        ok &= bind(pdgemv, "pdgemv_");
        ok &= bind(pdsyrk, "pdsyrk_");
        ok &= bind(pdtran, "pdtran_");
        if (!ok) {
            Cblacs_pinfo = nullptr;
            Cblacs_get = nullptr;
            Cblacs_gridinit = nullptr;
            Cblacs_gridinfo = nullptr;
            Cblacs_gridexit = nullptr;
            Cblacs_exit = nullptr;
            Cblacs2sys_handle = nullptr;
            Csys2blacs_handle = nullptr;
            Cfree_blacs_system_handle = nullptr;
            descinit = nullptr;
            numroc = nullptr;
            Cpdgemr2d = nullptr;
            pdgesvd = nullptr;
            pdsyev = nullptr;
            pdsyevd = nullptr;
            pdsyevr = nullptr;
            pdpotrf = nullptr;
            pdpotri = nullptr;
            pdtrtri = nullptr;
            pdtrsm = nullptr;
            pdgemv = nullptr;
            pdsyrk = nullptr;
            pdtran = nullptr;
            dlclose(handle_);
            handle_ = nullptr;
            return;
        }
        available_ = true;
    }
};

}  // namespace linalg
}  // namespace gpr

// Global-scope forwarders preserving the original ScaLAPACK / BLACS symbol
// names, so existing call sites compile unchanged after their extern "C"
// declarations are removed in favour of including this header. Each forwards to
// the runtime-loaded function pointer. Callers MUST gate on
// gpr::linalg::ScalapackLib::available() before reaching any of these (the
// distributed-vs-Eigen dispatch already does); a forwarder reached while
// unavailable aborts rather than dereferencing a null pointer.
#include <cassert>
#include <cstdlib>

inline gpr::linalg::ScalapackLib& ScalapackChecked()
{
    auto& lib = gpr::linalg::ScalapackLib::instance();
    if (!lib.available()) {
#ifndef NDEBUG
        assert(lib.available());
#endif
        std::abort();
    }
    return lib;
}

inline void Cblacs_pinfo(int* a, int* b)
{
    ScalapackChecked().Cblacs_pinfo(a, b);
}
inline void Cblacs_get(int a, int b, int* c)
{
    ScalapackChecked().Cblacs_get(a, b, c);
}
inline void Cblacs_gridinit(int* a, const char* b, int c, int d)
{
    ScalapackChecked().Cblacs_gridinit(a, b, c, d);
}
inline void Cblacs_gridinfo(int a, int* b, int* c, int* d, int* e)
{
    ScalapackChecked().Cblacs_gridinfo(a, b, c, d, e);
}
inline void Cblacs_gridexit(int a)
{
    ScalapackChecked().Cblacs_gridexit(a);
}
inline void Cblacs_exit(int a)
{
    ScalapackChecked().Cblacs_exit(a);
}
inline MPI_Comm Cblacs2sys_handle(int a)
{
    return ScalapackChecked().Cblacs2sys_handle(a);
}
inline int Csys2blacs_handle(MPI_Comm communicator)
{
    return ScalapackChecked().Csys2blacs_handle(communicator);
}
inline void Cfree_blacs_system_handle(int handle)
{
    ScalapackChecked().Cfree_blacs_system_handle(handle);
}
inline void descinit_(int* desc, const int* m, const int* n, const int* mb,
                      const int* nb, const int* irsrc, const int* icsrc,
                      const int* ictxt, const int* lld, int* info)
{
    ScalapackChecked().descinit(desc, m, n, mb, nb, irsrc, icsrc, ictxt, lld,
                                info);
}
inline int numroc_(const int* n, const int* nb, const int* iproc,
                   const int* isrcproc, const int* nprocs)
{
    return ScalapackChecked().numroc(n, nb, iproc, isrcproc, nprocs);
}
inline void Cpdgemr2d(int m, int n, const double* a, int ia, int ja,
                      const int* desca, double* b, int ib, int jb,
                      const int* descb, int ictxt)
{
    ScalapackChecked().Cpdgemr2d(m, n, a, ia, ja, desca, b, ib, jb, descb,
                                 ictxt);
}
inline void pdgesvd_(const char* jobu, const char* jobvt, const int* m,
                     const int* n, double* a, const int* ia, const int* ja,
                     const int* desca, double* s, double* u, const int* iu,
                     const int* ju, const int* descu, double* vt,
                     const int* ivt, const int* jvt, const int* descvt,
                     double* work, const int* lwork, int* info)
{
    ScalapackChecked().pdgesvd(jobu, jobvt, m, n, a, ia, ja, desca, s, u, iu,
                               ju, descu, vt, ivt, jvt, descvt, work, lwork,
                               info);
}
inline void pdsyev_(const char* jobz, const char* uplo, const int* n, double* a,
                    const int* ia, const int* ja, const int* desca, double* w,
                    double* z, const int* iz, const int* jz, const int* descz,
                    double* work, const int* lwork, int* info)
{
    ScalapackChecked().pdsyev(jobz, uplo, n, a, ia, ja, desca, w, z, iz, jz,
                              descz, work, lwork, info);
}
inline bool pdsyevd_available_()
{
    const auto& lib = gpr::linalg::ScalapackLib::instance();
    return lib.available() && lib.pdsyevd != nullptr;
}
inline void pdsyevd_(const char* jobz, const char* uplo, const int* n,
                     double* a, const int* ia, const int* ja, const int* desca,
                     double* w, double* z, const int* iz, const int* jz,
                     const int* descz, double* work, const int* lwork,
                     int* iwork, const int* liwork, int* info)
{
    auto& lib = ScalapackChecked();
    if (lib.pdsyevd == nullptr) {
#ifndef NDEBUG
        assert(lib.pdsyevd != nullptr);
#endif
        std::abort();
    }
    lib.pdsyevd(jobz, uplo, n, a, ia, ja, desca, w, z, iz, jz, descz, work,
                lwork, iwork, liwork, info);
}
inline bool pdsyevr_available_()
{
    const auto& lib = gpr::linalg::ScalapackLib::instance();
    return lib.available() && lib.pdsyevr != nullptr;
}
inline void pdsyevr_(const char* jobz, const char* range, const char* uplo,
                     const int* n, double* a, const int* ia, const int* ja,
                     const int* desca, const double* vl, const double* vu,
                     const int* il, const int* iu, int* m, int* nz, double* w,
                     double* z, const int* iz, const int* jz, const int* descz,
                     double* work, const int* lwork, int* iwork,
                     const int* liwork, int* info)
{
    auto& lib = ScalapackChecked();
    if (lib.pdsyevr == nullptr) {
#ifndef NDEBUG
        assert(lib.pdsyevr != nullptr);
#endif
        std::abort();
    }
    lib.pdsyevr(jobz, range, uplo, n, a, ia, ja, desca, vl, vu, il, iu, m, nz,
                w, z, iz, jz, descz, work, lwork, iwork, liwork, info);
}
inline void pdpotrf_(const char* uplo, const int* n, double* a, const int* ia,
                     const int* ja, const int* desca, int* info)
{
    ScalapackChecked().pdpotrf(uplo, n, a, ia, ja, desca, info);
}
inline void pdpotri_(const char* uplo, const int* n, double* a, const int* ia,
                     const int* ja, const int* desca, int* info)
{
    ScalapackChecked().pdpotri(uplo, n, a, ia, ja, desca, info);
}
inline void pdtrtri_(const char* uplo, const char* diag, const int* n,
                     double* a, const int* ia, const int* ja, const int* desca,
                     int* info)
{
    ScalapackChecked().pdtrtri(uplo, diag, n, a, ia, ja, desca, info);
}
inline void pdtrsm_(const char* side, const char* uplo, const char* trans,
                    const char* diag, const int* m, const int* n,
                    const double* alpha, const double* a, const int* ia,
                    const int* ja, const int* desca, double* b, const int* ib,
                    const int* jb, const int* descb)
{
    ScalapackChecked().pdtrsm(side, uplo, trans, diag, m, n, alpha, a, ia, ja,
                              desca, b, ib, jb, descb);
}
inline void pdgemv_(const char* trans, const int* m, const int* n,
                    const double* alpha, const double* a, const int* ia,
                    const int* ja, const int* desca, const double* x,
                    const int* ix, const int* jx, const int* descx,
                    const int* incx, const double* beta, double* y,
                    const int* iy, const int* jy, const int* descy,
                    const int* incy)
{
    ScalapackChecked().pdgemv(trans, m, n, alpha, a, ia, ja, desca, x, ix, jx,
                              descx, incx, beta, y, iy, jy, descy, incy);
}
inline void pdsyrk_(const char* uplo, const char* trans, const int* n,
                    const int* k, const double* alpha, const double* a,
                    const int* ia, const int* ja, const int* desca,
                    const double* beta, double* c, const int* ic, const int* jc,
                    const int* descc)
{
    ScalapackChecked().pdsyrk(uplo, trans, n, k, alpha, a, ia, ja, desca, beta,
                              c, ic, jc, descc);
}
inline void pdtran_(const int* m, const int* n, const double* alpha,
                    const double* a, const int* ia, const int* ja,
                    const int* desca, const double* beta, double* c,
                    const int* ic, const int* jc, const int* descc)
{
    ScalapackChecked().pdtran(m, n, alpha, a, ia, ja, desca, beta, c, ic, jc,
                              descc);
}

#endif  // GPR_LINALG_SCALAPACK_LIB_H_
