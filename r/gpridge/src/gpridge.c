/* SPDX-License-Identifier: MIT
 * .Call wrappers for the gpridge C API. The solvers stay in libgpridge.
 */
#define R_NO_REMAP
#include <R.h>
#include <R_ext/Rdynload.h>
#include <Rinternals.h>
#include <gpr/capi/gpridge_c.h>
#include <limits.h>
#include <math.h>
#include <string.h>

/* The C API returns this context through its user-data pointer. An R error is
 * caught here: longjmping out of the C++ library would skip its destructors. */
typedef struct {
    SEXP fn;
    int failed;
    char message[8192];
} callback_context_t;

static void cb_reset(callback_context_t* cb, SEXP fn)
{
    /* A potential owns one context, so a callback that re-enters that same
     * potential resets the outer invocation's failure state. Keep this
     * limitation visible until callback state is made invocation-local. */
    cb->fn = fn;
    cb->failed = 0;
    cb->message[0] = '\0';
}

/* Record the first R callback failure where it is caught. The library cannot
 * change what this reports: it may reject a later argument or leave its own
 * thread-local status behind, but the callback failure is the cause. */
static void cb_fail(callback_context_t* cb, const char* message)
{
    if (cb->failed) return;
    snprintf(cb->message, sizeof cb->message, "%s", message);
    cb->failed = 1;
}

/* C23 defines NORET as [[noreturn]]. GCC rejects that attribute after
 * static, so the attribute stays in front of the storage class. */
NORET static void gpr_r_error_msg(int status, const char* custom_msg)
{
    char msg[8192];
    char name[128];
    const char* raw =
        (custom_msg && custom_msg[0]) ? custom_msg : gpr_last_error_message();
    const char* raw_name = gpr_status_name(status);
    SEXP cond, names, klass, call;

    snprintf(msg, sizeof msg, "%s", raw ? raw : "");
    snprintf(name, sizeof name, "%s", raw_name ? raw_name : "");

    PROTECT(cond = Rf_allocVector(VECSXP, 4));
    SET_VECTOR_ELT(cond, 0, Rf_mkString(msg));
    SET_VECTOR_ELT(cond, 1, R_NilValue);
    SET_VECTOR_ELT(cond, 2, Rf_ScalarInteger(status));
    SET_VECTOR_ELT(cond, 3, Rf_mkString(name));
    PROTECT(names = Rf_allocVector(STRSXP, 4));
    SET_STRING_ELT(names, 0, Rf_mkChar("message"));
    SET_STRING_ELT(names, 1, Rf_mkChar("call"));
    SET_STRING_ELT(names, 2, Rf_mkChar("status"));
    SET_STRING_ELT(names, 3, Rf_mkChar("status_name"));
    Rf_setAttrib(cond, R_NamesSymbol, names);
    PROTECT(klass = Rf_allocVector(STRSXP, 3));
    SET_STRING_ELT(klass, 0, Rf_mkChar("gpridge_error"));
    SET_STRING_ELT(klass, 1, Rf_mkChar("error"));
    SET_STRING_ELT(klass, 2, Rf_mkChar("condition"));
    Rf_setAttrib(cond, R_ClassSymbol, klass);
    PROTECT(call = Rf_lang2(Rf_install("stop"), cond));
    Rf_eval(call, R_BaseEnv);
    Rf_error("%s", msg);
}

NORET static void gpr_r_error(int status)
{
    gpr_r_error_msg(status, NULL);
}

NORET static void cb_r_error(const callback_context_t* cb)
{
    gpr_r_error_msg(GPR_ERR_ORACLE,
                    cb->message[0] ? cb->message : "callback failed");
}

static SEXP list_elt(SEXP list, const char* name)
{
    SEXP names;
    int i, n;
    if (list == NULL || list == R_NilValue || TYPEOF(list) != VECSXP)
        return R_NilValue;
    names = Rf_getAttrib(list, R_NamesSymbol);
    if (names == R_NilValue) return R_NilValue;
    n = Rf_length(list);
    for (i = 0; i < n; ++i) {
        if (strcmp(CHAR(STRING_ELT(names, i)), name) == 0)
            return VECTOR_ELT(list, i);
    }
    return R_NilValue;
}

/* call is protected by the caller. Returns a protected result, or NULL
 * (nothing extra protected) when the R function failed. */
static SEXP eval_callback(callback_context_t* cb, SEXP call)
{
    int err = 0;
    SEXP res = R_tryEvalSilent(call, R_GlobalEnv, &err);
    if (err || res == NULL || res == R_NilValue) {
        const char* m = R_curErrorBuf();
        cb_fail(cb, (m && m[0]) ? m : "callback failed");
        return NULL;
    }
    return PROTECT(res);
}

static int read_numeric_out(callback_context_t* cb, SEXP res, int n_out,
                            double* energy, double* out, const char* out_name)
{
    SEXP ok, msg, e, g;
    if (cb->failed || res == NULL) {
        *energy = R_NaN;
        return -1;
    }
    ok = list_elt(res, "ok");
    if (ok == R_NilValue || TYPEOF(ok) != LGLSXP || Rf_length(ok) != 1 ||
        LOGICAL(ok)[0] == NA_LOGICAL) {
        cb_fail(cb,
                "callback result 'ok' must be exactly one non-missing logical "
                "value");
        *energy = R_NaN;
        return -1;
    }
    if (LOGICAL(ok)[0] != 1) {
        msg = list_elt(res, "message");
        if (TYPEOF(msg) == STRSXP && Rf_length(msg) > 0)
            cb_fail(cb, CHAR(STRING_ELT(msg, 0)));
        else
            cb_fail(cb, "callback failed");
        *energy = R_NaN;
        return -1;
    }
    e = list_elt(res, "energy");
    g = list_elt(res, out_name);
    if (TYPEOF(e) != REALSXP || Rf_length(e) != 1 || TYPEOF(g) != REALSXP ||
        Rf_length(g) != n_out) {
        char message[256];
        snprintf(message, sizeof message,
                 "callback returned no numeric energy and %s", out_name);
        cb_fail(cb, message);
        *energy = R_NaN;
        return -1;
    }
    *energy = REAL(e)[0];
    memcpy(out, REAL(g), (size_t)n_out * sizeof(double));
    return 0;
}

static void oracle_cb(int n_coords, const double* positions, double* energy,
                      double* gradient, void* user_data)
{
    callback_context_t* cb = (callback_context_t*)user_data;
    SEXP pos, call, res;
    if (cb == NULL || cb->failed || n_coords <= 0) {
        *energy = R_NaN;
        return;
    }
    PROTECT(pos = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(pos), positions, (size_t)n_coords * sizeof(double));
    PROTECT(call = Rf_lang2(cb->fn, pos));
    res = eval_callback(cb, call);
    if (res == NULL) {
        *energy = R_NaN;
        UNPROTECT(2);
        return;
    }
    read_numeric_out(cb, res, n_coords, energy, gradient, "gradient");
    UNPROTECT(3);
}

static void hvp_cb(int n_coords, const double* positions, const double* vector,
                   double* hv_out, void* user_data)
{
    callback_context_t* cb = (callback_context_t*)user_data;
    SEXP vec, call, res, ok, msg, hv;
    int i;
    (void)positions;
    if (cb == NULL || cb->failed || n_coords <= 0) {
        for (i = 0; i < n_coords; ++i)
            hv_out[i] = R_NaN;
        return;
    }
    PROTECT(vec = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(vec), vector, (size_t)n_coords * sizeof(double));
    PROTECT(call = Rf_lang2(cb->fn, vec));
    res = eval_callback(cb, call);
    if (res == NULL) {
        for (i = 0; i < n_coords; ++i)
            hv_out[i] = R_NaN;
        UNPROTECT(2);
        return;
    }
    ok = list_elt(res, "ok");
    if (ok == R_NilValue || TYPEOF(ok) != LGLSXP || Rf_length(ok) != 1 ||
        LOGICAL(ok)[0] == NA_LOGICAL) {
        cb_fail(cb,
                "callback result 'ok' must be exactly one non-missing logical "
                "value");
        for (i = 0; i < n_coords; ++i)
            hv_out[i] = R_NaN;
        UNPROTECT(3);
        return;
    }
    if (LOGICAL(ok)[0] != 1) {
        msg = list_elt(res, "message");
        if (TYPEOF(msg) == STRSXP && Rf_length(msg) > 0)
            cb_fail(cb, CHAR(STRING_ELT(msg, 0)));
        else
            cb_fail(cb, "hvp callback failed");
        for (i = 0; i < n_coords; ++i)
            hv_out[i] = R_NaN;
        UNPROTECT(3);
        return;
    }
    hv = list_elt(res, "hv");
    if (TYPEOF(hv) != REALSXP || Rf_length(hv) != n_coords) {
        char message[256];
        snprintf(message, sizeof message,
                 "hvp callback returned no numeric hv of length %d", n_coords);
        cb_fail(cb, message);
        for (i = 0; i < n_coords; ++i)
            hv_out[i] = R_NaN;
        UNPROTECT(3);
        return;
    }
    memcpy(hv_out, REAL(hv), (size_t)n_coords * sizeof(double));
    UNPROTECT(3);
}

static void force_cb(long n_atoms, const double* R, const int* atomic_nrs,
                     double* F, double* energy, double* variance,
                     const double* box, void* user_data)
{
    callback_context_t* cb = (callback_context_t*)user_data;
    int i, n, n_coords;
    SEXP pos, z, call, res;
    (void)variance;
    (void)box;
    if (cb == NULL || n_atoms <= 0 || n_atoms > INT_MAX / 3) {
        *energy = R_NaN;
        if (cb != NULL) cb_fail(cb, "invalid atom count");
        return;
    }
    n = (int)n_atoms;
    n_coords = 3 * n;
    if (cb->failed) {
        *energy = R_NaN;
        return;
    }
    memset(F, 0, (size_t)n_coords * sizeof(double));
    PROTECT(pos = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(pos), R, (size_t)n_coords * sizeof(double));
    PROTECT(z = Rf_allocVector(INTSXP, n));
    for (i = 0; i < n; ++i)
        INTEGER(z)[i] = atomic_nrs ? atomic_nrs[i] : 1;
    PROTECT(call = Rf_lang3(cb->fn, pos, z));
    res = eval_callback(cb, call);
    if (res == NULL) {
        *energy = R_NaN;
        UNPROTECT(3);
        return;
    }
    read_numeric_out(cb, res, n_coords, energy, F, "forces");
    UNPROTECT(4);
}

static void force_with_uncertainty_cb(long n_atoms, const double* R,
                                      const int* atomic_nrs, double* F,
                                      double* energy, double* energy_noise_rms,
                                      double* force_noise_rms,
                                      const double* box, void* user_data)
{
    callback_context_t* cb = (callback_context_t*)user_data;
    int i, n, n_coords;
    SEXP pos, z, call, res, en_elt, fn_elt;
    (void)box;
    if (cb == NULL || n_atoms <= 0 || n_atoms > INT_MAX / 3) {
        *energy = R_NaN;
        if (cb != NULL) cb_fail(cb, "invalid atom count");
        return;
    }
    n = (int)n_atoms;
    n_coords = 3 * n;
    if (cb->failed) {
        *energy = R_NaN;
        return;
    }
    memset(F, 0, (size_t)n_coords * sizeof(double));
    PROTECT(pos = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(pos), R, (size_t)n_coords * sizeof(double));
    PROTECT(z = Rf_allocVector(INTSXP, n));
    for (i = 0; i < n; ++i)
        INTEGER(z)[i] = atomic_nrs ? atomic_nrs[i] : 1;
    PROTECT(call = Rf_lang3(cb->fn, pos, z));
    res = eval_callback(cb, call);
    if (res == NULL) {
        *energy = R_NaN;
        UNPROTECT(3);
        return;
    }
    if (read_numeric_out(cb, res, n_coords, energy, F, "forces") == 0) {
        en_elt = list_elt(res, "energy_noise_rms");
        if (energy_noise_rms) {
            *energy_noise_rms =
                (en_elt != R_NilValue && TYPEOF(en_elt) == REALSXP &&
                 Rf_length(en_elt) == 1)
                    ? REAL(en_elt)[0]
                    : 0.0;
        }
        fn_elt = list_elt(res, "force_noise_rms");
        if (force_noise_rms) {
            *force_noise_rms =
                (fn_elt != R_NilValue && TYPEOF(fn_elt) == REALSXP &&
                 Rf_length(fn_elt) == 1)
                    ? REAL(fn_elt)[0]
                    : 0.0;
        }
    }
    UNPROTECT(4);
}

static SEXP scalar_real(double x)
{
    SEXP s = Rf_allocVector(REALSXP, 1);
    REAL(s)[0] = x;
    return s;
}

static SEXP scalar_int(int x)
{
    SEXP s = Rf_allocVector(INTSXP, 1);
    INTEGER(s)[0] = x;
    return s;
}

static SEXP scalar_lgl(int x)
{
    SEXP s = Rf_allocVector(LGLSXP, 1);
    LOGICAL(s)[0] = x ? 1 : 0;
    return s;
}

static SEXP scalar_str(const char* x)
{
    return Rf_mkString(x ? x : "");
}

static SEXP named_list(const char** names, SEXP* elts, int n)
{
    SEXP out, nms;
    int i;
    PROTECT(out = Rf_allocVector(VECSXP, n));
    PROTECT(nms = Rf_allocVector(STRSXP, n));
    for (i = 0; i < n; ++i) {
        SET_VECTOR_ELT(out, i, elts[i]);
        SET_STRING_ELT(nms, i, Rf_mkChar(names[i]));
    }
    Rf_setAttrib(out, R_NamesSymbol, nms);
    UNPROTECT(2);
    return out;
}

static int require_int(SEXP x)
{
    int v = Rf_asInteger(x);
    if (v == NA_INTEGER) Rf_error("missing values are not allowed");
    return v;
}

/* TRUE and FALSE select HSSVD and CHOLESKY. A whole number reaches the C API
 * unchanged as a gpr_hssvd_backend_t, so the library refuses values outside
 * the enum. */
static int hssvd_selection(SEXP x, const char* what)
{
    double v;
    if (Rf_length(x) != 1) Rf_error("%s must be a single value", what);
    switch (TYPEOF(x)) {
        case LGLSXP:
            if (LOGICAL(x)[0] == NA_LOGICAL)
                Rf_error("%s must not be NA", what);
            return LOGICAL(x)[0] ? GPR_HSSVD_BACKEND_HSSVD
                                 : GPR_HSSVD_BACKEND_CHOLESKY;
        case INTSXP:
            if (INTEGER(x)[0] == NA_INTEGER)
                Rf_error("%s must not be NA", what);
            return INTEGER(x)[0];
        case REALSXP:
            v = REAL(x)[0];
            if (v >= INT_MIN && v <= INT_MAX && v == (double)(int)v)
                return (int)v;
            break;
        default:
            break;
    }
    Rf_error("%s must be TRUE, FALSE or a whole number", what);
    return 0;
}

static double require_double(SEXP x)
{
    double v = Rf_asReal(x);
    if (!R_FINITE(v)) Rf_error("expected a finite number");
    return v;
}

static const int* optional_ints(SEXP x, int n, const char* what)
{
    if (x == R_NilValue) return NULL;
    if (TYPEOF(x) != INTSXP)
        Rf_error("%s must be an integer vector or NULL", what);
    if (Rf_length(x) != n) Rf_error("%s must have length %d", what, n);
    return INTEGER(x);
}

static gpr_atoms_t as_atoms(SEXP ext)
{
    if (TYPEOF(ext) != EXTPTRSXP ||
        R_ExternalPtrTag(ext) != Rf_install("gpr_atoms"))
        Rf_error("expected a gpr_atoms handle");
    if (R_ExternalPtrAddr(ext) == NULL)
        Rf_error("this atoms handle has been finalized");
    return (gpr_atoms_t)R_ExternalPtrAddr(ext);
}

static gpr_model_t as_model(SEXP ext)
{
    if (TYPEOF(ext) != EXTPTRSXP ||
        R_ExternalPtrTag(ext) != Rf_install("gpr_model"))
        Rf_error("expected a gpr_model handle");
    if (R_ExternalPtrAddr(ext) == NULL)
        Rf_error("this model handle has been finalized");
    return (gpr_model_t)R_ExternalPtrAddr(ext);
}

static void atoms_finalizer(SEXP ext)
{
    gpr_atoms_t p;
    if (TYPEOF(ext) != EXTPTRSXP) return;
    p = (gpr_atoms_t)R_ExternalPtrAddr(ext);
    if (p == NULL) return;
    gpr_atoms_destroy(p);
    R_ClearExternalPtr(ext);
}

static void model_finalizer(SEXP ext)
{
    gpr_model_t p;
    if (TYPEOF(ext) != EXTPTRSXP) return;
    p = (gpr_model_t)R_ExternalPtrAddr(ext);
    if (p == NULL) return;
    gpr_model_destroy(p);
    R_ClearExternalPtr(ext);
}

static SEXP wrap_atoms(gpr_atoms_t p)
{
    SEXP ext, klass;
    PROTECT(ext = R_MakeExternalPtr(p, Rf_install("gpr_atoms"), R_NilValue));
    R_RegisterCFinalizerEx(ext, atoms_finalizer, TRUE);
    PROTECT(klass = Rf_mkString("gpr_atoms"));
    Rf_setAttrib(ext, R_ClassSymbol, klass);
    UNPROTECT(2);
    return ext;
}

static SEXP wrap_model(gpr_model_t p)
{
    SEXP ext, klass;
    PROTECT(ext = R_MakeExternalPtr(p, Rf_install("gpr_model"), R_NilValue));
    R_RegisterCFinalizerEx(ext, model_finalizer, TRUE);
    PROTECT(klass = Rf_mkString("gpr_model"));
    Rf_setAttrib(ext, R_ClassSymbol, klass);
    UNPROTECT(2);
    return ext;
}

static gpr_potential_t as_potential(SEXP ext)
{
    if (TYPEOF(ext) != EXTPTRSXP ||
        R_ExternalPtrTag(ext) != Rf_install("gpr_potential"))
        Rf_error("expected a gpr_potential handle");
    if (R_ExternalPtrAddr(ext) == NULL)
        Rf_error("this potential handle has been finalized");
    return (gpr_potential_t)R_ExternalPtrAddr(ext);
}

static void potential_finalizer(SEXP ext)
{
    gpr_potential_t p;
    if (TYPEOF(ext) != EXTPTRSXP) return;
    p = (gpr_potential_t)R_ExternalPtrAddr(ext);
    if (p == NULL) return;
    gpr_potential_destroy(p);
    R_ClearExternalPtr(ext);
}

static void callback_context_finalizer(SEXP ext)
{
    callback_context_t* cb;
    if (TYPEOF(ext) != EXTPTRSXP) return;
    cb = (callback_context_t*)R_ExternalPtrAddr(ext);
    if (cb == NULL) return;
    R_Free(cb);
    R_ClearExternalPtr(ext);
}

static callback_context_t* potential_callback_context(SEXP pot)
{
    SEXP ext = R_ExternalPtrProtected(pot);
    if (TYPEOF(ext) != EXTPTRSXP ||
        R_ExternalPtrTag(ext) != Rf_install("gpr_callback") ||
        R_ExternalPtrAddr(ext) == NULL)
        Rf_error("potential callback context is unavailable");
    return (callback_context_t*)R_ExternalPtrAddr(ext);
}

#ifdef GPRIDGE_TESTING
static int gpridge_test_potential_finalizations;
static int gpridge_test_callback_finalizations;

typedef enum {
    GPRIDGE_TEST_UNWIND_NONE,
    GPRIDGE_TEST_UNWIND_BEFORE_EXTERNAL_POINTERS,
    GPRIDGE_TEST_UNWIND_AFTER_EXTERNAL_POINTERS
} gpridge_test_unwind_t;

static int owns_external_pointer(SEXP ext)
{
    return TYPEOF(ext) == EXTPTRSXP && R_ExternalPtrAddr(ext) != NULL;
}
#endif

typedef struct {
    gpr_potential_t p;
    callback_context_t* cb;
    SEXP fn_keep;
    SEXP callback_ext;
    SEXP ext;
#ifdef GPRIDGE_TESTING
    gpridge_test_unwind_t forced_unwind;
#endif
} potential_wrap_context_t;

static void wrap_potential_cleanup(void* data, Rboolean jump)
{
    potential_wrap_context_t* context = (potential_wrap_context_t*)data;
    if (jump) {
#ifdef GPRIDGE_TESTING
        if (context->forced_unwind != GPRIDGE_TEST_UNWIND_NONE) {
            if (owns_external_pointer(context->ext))
                ++gpridge_test_potential_finalizations;
            if (owns_external_pointer(context->callback_ext))
                ++gpridge_test_callback_finalizations;
        }
#endif
        potential_finalizer(context->ext);
        callback_context_finalizer(context->callback_ext);
        context->ext = R_NilValue;
        context->callback_ext = R_NilValue;
    }
    if (context->p != NULL) gpr_potential_destroy(context->p);
    if (context->cb != NULL) R_Free(context->cb);
}

static SEXP wrap_potential_impl(void* data)
{
    potential_wrap_context_t* context = (potential_wrap_context_t*)data;
    SEXP callback_ext, ext, klass;
#ifdef GPRIDGE_TESTING
    if (context->forced_unwind == GPRIDGE_TEST_UNWIND_BEFORE_EXTERNAL_POINTERS)
        Rf_error("forced potential wrapper unwind");
#endif
    PROTECT(callback_ext = R_MakeExternalPtr(
                context->cb, Rf_install("gpr_callback"), context->fn_keep));
    context->callback_ext = callback_ext;
    context->cb = NULL;
    R_RegisterCFinalizerEx(callback_ext, callback_context_finalizer, TRUE);
    PROTECT(ext = R_MakeExternalPtr(context->p, Rf_install("gpr_potential"),
                                    callback_ext));
    context->ext = ext;
    context->p = NULL;
    R_RegisterCFinalizerEx(ext, potential_finalizer, TRUE);
#ifdef GPRIDGE_TESTING
    if (context->forced_unwind == GPRIDGE_TEST_UNWIND_AFTER_EXTERNAL_POINTERS)
        Rf_error("forced potential wrapper unwind");
#endif
    PROTECT(klass = Rf_mkString("gpr_potential"));
    Rf_setAttrib(ext, R_ClassSymbol, klass);
    UNPROTECT(3);
    return ext;
}

static SEXP wrap_potential_context(potential_wrap_context_t* context)
{
    return R_UnwindProtect(wrap_potential_impl, context, wrap_potential_cleanup,
                           context, NULL);
}

static SEXP wrap_potential(gpr_potential_t p, callback_context_t* cb,
                           SEXP fn_keep)
{
    potential_wrap_context_t context = {p,
                                        cb,
                                        fn_keep,
                                        R_NilValue,
                                        R_NilValue
#ifdef GPRIDGE_TESTING
                                        ,
                                        GPRIDGE_TEST_UNWIND_NONE
#endif
    };
    return wrap_potential_context(&context);
}

#ifdef GPRIDGE_TESTING
static SEXP gpridge_test_potential_unwind_reset(void)
{
    gpridge_test_potential_finalizations = 0;
    gpridge_test_callback_finalizations = 0;
    return R_NilValue;
}

static SEXP gpridge_test_potential_unwind_counts(void)
{
    SEXP counts;
    PROTECT(counts = Rf_allocVector(INTSXP, 2));
    INTEGER(counts)[0] = gpridge_test_potential_finalizations;
    INTEGER(counts)[1] = gpridge_test_callback_finalizations;
    UNPROTECT(1);
    return counts;
}

/* Compiled only for the R package's test build. It injects an R error before
 * the external pointers exist, so the cleanup sees R_NilValue handles, or
 * after both own their resources, exercising the unwind cleanup. */
static SEXP gpridge_test_force_potential_unwind(SEXP fn,
                                                SEXP after_external_pointers)
{
    gpr_potential_t pot;
    callback_context_t* cb;
    potential_wrap_context_t context = {
        NULL, NULL, fn, R_NilValue, R_NilValue, GPRIDGE_TEST_UNWIND_NONE};
    if (TYPEOF(after_external_pointers) != LGLSXP ||
        Rf_length(after_external_pointers) != 1 ||
        LOGICAL(after_external_pointers)[0] == NA_LOGICAL)
        Rf_error("after_external_pointers must be TRUE or FALSE");
    context.forced_unwind = LOGICAL(after_external_pointers)[0]
                                ? GPRIDGE_TEST_UNWIND_AFTER_EXTERNAL_POINTERS
                                : GPRIDGE_TEST_UNWIND_BEFORE_EXTERNAL_POINTERS;
    cb = R_Calloc(1, callback_context_t);
    context.cb = cb;
    cb_reset(cb, fn);
    pot = gpr_potential_from_force(force_cb, cb);
    if (!pot) {
        R_Free(cb);
        gpr_r_error(gpr_last_status());
    }
    context.p = pot;
    return wrap_potential_context(&context);
}
#endif

static void require_real(SEXP x, int n, const char* what)
{
    if (TYPEOF(x) != REALSXP) Rf_error("%s must be a numeric vector", what);
    if (Rf_length(x) != n) Rf_error("%s must have length %d", what, n);
}

/* R_alloc memory is not moved by the garbage collector. Copies of the
 * caller's vectors stay valid while an R oracle allocates. */
static double* copy_real(SEXP x, int n)
{
    double* out = (double*)R_alloc((size_t)n, sizeof(double));
    memcpy(out, REAL(x), (size_t)n * sizeof(double));
    return out;
}

static void copy_rows(const double* col_major, int nrow, int ncol,
                      double* row_major)
{
    int i, j;
    for (i = 0; i < nrow; ++i)
        for (j = 0; j < ncol; ++j)
            row_major[i * ncol + j] = col_major[i + j * nrow];
}

static const char* dimer_stop_name(int stop)
{
    switch (stop) {
        case GPR_DIMER_STOP_UNSPECIFIED:
            return "unspecified";
        case GPR_DIMER_STOP_FORCE_CONVERGED:
            return "force_converged";
        case GPR_DIMER_STOP_MEASURED_NON_DESCENT:
            return "measured_non_descent";
        case GPR_DIMER_STOP_DEGENERATE_PROBE:
            return "degenerate_probe";
        case GPR_DIMER_STOP_UNINFORMATIVE_ROTATION:
            return "uninformative_rotation";
        case GPR_DIMER_STOP_ALIGNMENT_LOSS:
            return "alignment_loss";
        case GPR_DIMER_STOP_ITERATION_BUDGET:
            return "iteration_budget";
        case GPR_DIMER_STOP_INTERATOMIC_COLLAPSE:
            return "interatomic_collapse";
        case GPR_DIMER_STOP_INVALID_ATOMS:
            return "invalid_atoms";
        case GPR_DIMER_STOP_ORACLE_BUDGET:
            return "oracle_budget";
        case GPR_DIMER_STOP_INVALID_PARAMETERS:
            return "invalid_parameters";
        case GPR_DIMER_STOP_MEASURED_INDEX_ZERO:
            return "measured_index_zero";
        case GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP:
            return "uncertified_force_stop";
        default:
            return "unknown";
    }
}

static SEXP gpridge_version(void)
{
    return Rf_mkString(gpr_version());
}

static SEXP gpridge_abi_check(void)
{
    int status = gpr_abi_check(GPR_C_ABI_MAJOR, GPR_C_ABI_MINOR);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return Rf_ScalarLogical(1);
}

static SEXP gpridge_abi_check_version(SEXP major, SEXP minor)
{
    int status = gpr_abi_check(require_int(major), require_int(minor));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return Rf_ScalarLogical(1);
}

static SEXP gpridge_version_components(void)
{
    int major = 0, minor = 0, patch = 0;
    const char* names[3] = {"major", "minor", "patch"};
    SEXP elts[3], out;
    gpr_version_components(&major, &minor, &patch);
    PROTECT(elts[0] = scalar_int(major));
    PROTECT(elts[1] = scalar_int(minor));
    PROTECT(elts[2] = scalar_int(patch));
    PROTECT(out = named_list(names, elts, 3));
    UNPROTECT(4);
    return out;
}

static SEXP gpridge_abi_version(void)
{
    int major = 0, minor = 0;
    const char* names[2] = {"major", "minor"};
    SEXP elts[2], out;
    gpr_abi_version(&major, &minor);
    PROTECT(elts[0] = scalar_int(major));
    PROTECT(elts[1] = scalar_int(minor));
    PROTECT(out = named_list(names, elts, 2));
    UNPROTECT(3);
    return out;
}

static SEXP gpridge_last_error(void)
{
    return Rf_mkString(gpr_last_error());
}

static SEXP gpridge_last_error_message(void)
{
    return Rf_mkString(gpr_last_error_message());
}

static SEXP gpridge_last_error_copy(SEXP capacity)
{
    int cap = require_int(capacity);
    size_t len;
    char* buf;
    const char* names[2] = {"length", "text"};
    SEXP elts[2], out;
    if (cap <= 0) {
        len = gpr_last_error_copy(NULL, 0);
        PROTECT(elts[0] = scalar_real((double)len));
        PROTECT(elts[1] = scalar_str(""));
        PROTECT(out = named_list(names, elts, 2));
        UNPROTECT(3);
        return out;
    }
    buf = (char*)R_alloc((size_t)cap, 1);
    len = gpr_last_error_copy(buf, (size_t)cap);
    PROTECT(elts[0] = scalar_real((double)len));
    PROTECT(elts[1] = scalar_str(buf));
    PROTECT(out = named_list(names, elts, 2));
    UNPROTECT(3);
    return out;
}

static SEXP gpridge_last_status(void)
{
    return scalar_int(gpr_last_status());
}

static SEXP gpridge_status_name(SEXP status)
{
    return Rf_mkString(gpr_status_name(Rf_asInteger(status)));
}

static SEXP gpridge_backend_name(void)
{
    return Rf_mkString(gpr_backend_name());
}

static SEXP gpridge_backend_requires_mpi(void)
{
    return scalar_lgl(gpr_backend_requires_mpi());
}

static SEXP gpridge_mpi_initialized(void)
{
    return scalar_lgl(gpr_mpi_initialized());
}

static SEXP gpridge_mpi_world_rank(void)
{
    return scalar_int(gpr_mpi_world_rank());
}

static SEXP gpridge_mpi_world_size(void)
{
    return scalar_int(gpr_mpi_world_size());
}

static SEXP gpridge_omp_max_threads(void)
{
    return scalar_int(gpr_omp_max_threads());
}

static SEXP gpridge_set_linalg_threads(SEXP threads)
{
    int status = gpr_set_linalg_threads(require_int(threads));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_set_training_product(SEXP spec)
{
    int status;
    if (TYPEOF(spec) != STRSXP || Rf_length(spec) != 1)
        Rf_error("spec must be a string");
    status = gpr_set_training_product(CHAR(STRING_ELT(spec, 0)));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_set_prior_mean_potential(SEXP spec)
{
    int status;
    if (TYPEOF(spec) != STRSXP || Rf_length(spec) != 1)
        Rf_error("spec must be a string");
    status = gpr_set_prior_mean_potential(CHAR(STRING_ELT(spec, 0)));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_training_product_configured(void)
{
    return scalar_lgl(gpr_training_product_configured());
}

static SEXP gpridge_check_model_package(SEXP path)
{
    int status;
    if (TYPEOF(path) != STRSXP || Rf_length(path) != 1)
        Rf_error("path must be a string");
    status = gpr_check_model_package(CHAR(STRING_ELT(path, 0)));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return scalar_lgl(1);
}

static SEXP gpridge_train_phase_reset(void)
{
    gpr_train_phase_reset();
    return R_NilValue;
}

static SEXP gpridge_train_phase_read(void)
{
    double fac = 0, sol = 0, eig = 0, ker = 0, hes = 0;
    const char* names[5] = {"factor_s", "solve_s", "eigen_s", "kernel_s",
                            "hessian_s"};
    SEXP elts[5], out;
    gpr_train_phase_read(&fac, &sol, &eig, &ker, &hes);
    PROTECT(elts[0] = scalar_real(fac));
    PROTECT(elts[1] = scalar_real(sol));
    PROTECT(elts[2] = scalar_real(eig));
    PROTECT(elts[3] = scalar_real(ker));
    PROTECT(elts[4] = scalar_real(hes));
    PROTECT(out = named_list(names, elts, 5));
    UNPROTECT(6);
    return out;
}

static SEXP gpridge_train_phase_read_leaves(void)
{
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0,
           s8 = 0, s9 = 0;
    const char* names[10] = {
        "setup_s",     "descriptor_s", "posterior_s", "subset_s", "objective_s",
        "condition_s", "cache_s",      "curvature_s", "energy_s", "schedule_s"};
    SEXP elts[10], out;
    gpr_train_phase_read_leaves(&s0, &s1, &s2, &s3, &s4, &s5, &s6, &s7, &s8,
                                &s9);
    PROTECT(elts[0] = scalar_real(s0));
    PROTECT(elts[1] = scalar_real(s1));
    PROTECT(elts[2] = scalar_real(s2));
    PROTECT(elts[3] = scalar_real(s3));
    PROTECT(elts[4] = scalar_real(s4));
    PROTECT(elts[5] = scalar_real(s5));
    PROTECT(elts[6] = scalar_real(s6));
    PROTECT(elts[7] = scalar_real(s7));
    PROTECT(elts[8] = scalar_real(s8));
    PROTECT(elts[9] = scalar_real(s9));
    PROTECT(out = named_list(names, elts, 10));
    UNPROTECT(11);
    return out;
}

static SEXP gpridge_atoms_simple(SEXP n_atoms)
{
    int n = Rf_asInteger(n_atoms);
    gpr_atoms_t atoms;
    if (n == NA_INTEGER || n <= 0) Rf_error("n_atoms must be positive");
    atoms = gpr_atoms_create_simple(n);
    if (!atoms) gpr_r_error(gpr_last_status());
    return wrap_atoms(atoms);
}

static SEXP gpridge_atoms_config_defaults(void)
{
    gpr_atoms_config_t c = gpr_atoms_config_defaults();
    const char* names[6] = {"n_atoms_total", "is_frozen", "atom_types",
                            "atomic_nrs",    "positions", "actdist_fro"};
    SEXP elts[6], out;
    PROTECT(elts[0] = scalar_int(c.n_atoms_total));
    PROTECT(elts[1] = R_NilValue);
    PROTECT(elts[2] = R_NilValue);
    PROTECT(elts[3] = R_NilValue);
    PROTECT(elts[4] = R_NilValue);
    PROTECT(elts[5] = scalar_real(c.actdist_fro));
    PROTECT(out = named_list(names, elts, 6));
    UNPROTECT(7);
    return out;
}

static SEXP gpridge_atoms_simple_config(SEXP n_atoms)
{
    int n = require_int(n_atoms);
    gpr_atoms_config_t c = gpr_atoms_simple(n);
    const char* names[6] = {"n_atoms_total", "is_frozen", "atom_types",
                            "atomic_nrs",    "positions", "actdist_fro"};
    SEXP elts[6], out;
    PROTECT(elts[0] = scalar_int(c.n_atoms_total));
    PROTECT(elts[1] = R_NilValue);
    PROTECT(elts[2] = R_NilValue);
    PROTECT(elts[3] = R_NilValue);
    PROTECT(elts[4] = R_NilValue);
    PROTECT(elts[5] = scalar_real(c.actdist_fro));
    PROTECT(out = named_list(names, elts, 6));
    UNPROTECT(7);
    return out;
}

static SEXP gpridge_model_config_defaults(void)
{
    gpr_model_config_t c = gpr_model_config_defaults();
    const char* names[17] = {"sigma2",
                             "jitter_sigma2",
                             "magn_sigma2",
                             "const_sigma2",
                             "prior_mu",
                             "prior_nu",
                             "prior_s2",
                             "optim_alg",
                             "max_iter",
                             "tol_func",
                             "tol_sol",
                             "report_level",
                             "tp_hyperprior_a",
                             "tp_hyperprior_b",
                             "use_zbl_prior_mean",
                             "use_ff_prior_mean",
                             "use_hssvd_backend"};
    SEXP elts[17], out;
    PROTECT(elts[0] = scalar_real(c.sigma2));
    PROTECT(elts[1] = scalar_real(c.jitter_sigma2));
    PROTECT(elts[2] = scalar_real(c.magn_sigma2));
    PROTECT(elts[3] = scalar_real(c.const_sigma2));
    PROTECT(elts[4] = scalar_real(c.prior_mu));
    PROTECT(elts[5] = scalar_real(c.prior_nu));
    PROTECT(elts[6] = scalar_real(c.prior_s2));
    PROTECT(elts[7] = scalar_int((int)c.optim_alg));
    PROTECT(elts[8] = scalar_int(c.max_iter));
    PROTECT(elts[9] = scalar_real(c.tol_func));
    PROTECT(elts[10] = scalar_real(c.tol_sol));
    PROTECT(elts[11] = scalar_int(c.report_level));
    PROTECT(elts[12] = scalar_real(c.tp_hyperprior_a));
    PROTECT(elts[13] = scalar_real(c.tp_hyperprior_b));
    PROTECT(elts[14] = scalar_int(c.use_zbl_prior_mean));
    PROTECT(elts[15] = scalar_int(c.use_ff_prior_mean));
    PROTECT(elts[16] = scalar_int(c.use_hssvd_backend));
    PROTECT(out = named_list(names, elts, 17));
    UNPROTECT(18);
    return out;
}

static SEXP gpridge_minimize_config_defaults(void)
{
    gpr_minimize_config_t c = gpr_minimize_config_defaults();
    const char* names[13] = {"trust_radius",
                             "conv_tol",
                             "max_iter",
                             "max_oracle_calls",
                             "gp_train_iter",
                             "n_initial_perturb",
                             "perturb_scale",
                             "max_move",
                             "max_training_points",
                             "fps_history",
                             "jitter_sigma2",
                             "verbose",
                             "seed"};
    SEXP elts[13], out;
    PROTECT(elts[0] = scalar_real(c.trust_radius));
    PROTECT(elts[1] = scalar_real(c.conv_tol));
    PROTECT(elts[2] = scalar_int(c.max_iter));
    PROTECT(elts[3] = scalar_int(c.max_oracle_calls));
    PROTECT(elts[4] = scalar_int(c.gp_train_iter));
    PROTECT(elts[5] = scalar_int(c.n_initial_perturb));
    PROTECT(elts[6] = scalar_real(c.perturb_scale));
    PROTECT(elts[7] = scalar_real(c.max_move));
    PROTECT(elts[8] = scalar_int(c.max_training_points));
    PROTECT(elts[9] = scalar_int(c.fps_history));
    PROTECT(elts[10] = scalar_real(c.jitter_sigma2));
    PROTECT(elts[11] = scalar_int(c.verbose));
    PROTECT(elts[12] = scalar_real((double)c.seed));
    PROTECT(out = named_list(names, elts, 13));
    UNPROTECT(14);
    return out;
}

static SEXP gpridge_ocineb_config_defaults(void)
{
    gpr_ocineb_config_t c = gpr_ocineb_config_defaults();
    const char* names[12] = {
        "use_mmf",           "trigger_force",         "trigger_factor",
        "max_steps",         "alignment_cos_tol",     "force_tolerance",
        "dimer_max_phases",  "dimer_max_inner_iter",  "dimer_max_rot_iter",
        "dimer_eval_image1", "perturb_along_tangent", "max_burst_displacement"};
    SEXP elts[12], out;
    PROTECT(elts[0] = scalar_int(c.use_mmf));
    PROTECT(elts[1] = scalar_real(c.trigger_force));
    PROTECT(elts[2] = scalar_real(c.trigger_factor));
    PROTECT(elts[3] = scalar_real((double)c.max_steps));
    PROTECT(elts[4] = scalar_real(c.alignment_cos_tol));
    PROTECT(elts[5] = scalar_real(c.force_tolerance));
    PROTECT(elts[6] = scalar_int(c.dimer_max_phases));
    PROTECT(elts[7] = scalar_int(c.dimer_max_inner_iter));
    PROTECT(elts[8] = scalar_int(c.dimer_max_rot_iter));
    PROTECT(elts[9] = scalar_int(c.dimer_eval_image1));
    PROTECT(elts[10] = scalar_real(c.perturb_along_tangent));
    PROTECT(elts[11] = scalar_real(c.max_burst_displacement));
    PROTECT(out = named_list(names, elts, 12));
    UNPROTECT(13);
    return out;
}

static SEXP gpridge_local_band_config_defaults(void)
{
    gpr_local_band_config_t c = gpr_local_band_config_defaults();
    const char* names[31] = {"fraction",
                             "radius",
                             "window",
                             "trust",
                             "inner_max",
                             "refit_iters",
                             "inner_tol_factor",
                             "phase",
                             "refit_every",
                             "noise",
                             "pair_cutoff",
                             "pair_spacing",
                             "far_trust",
                             "far_refresh",
                             "initial_sweep",
                             "batch",
                             "batch_growth",
                             "batch_max",
                             "sweep_images",
                             "jacobi",
                             "grow_radius",
                             "safeguard",
                             "keep_memory",
                             "residual",
                             "pair_split",
                             "pair_tail_refresh",
                             "cycles",
                             "sweep",
                             "force_stop_certificate",
                             "certificate_step",
                             "vibrational_stencil"};
    SEXP elts[31], out;
    PROTECT(elts[0] = scalar_real(c.fraction));
    PROTECT(elts[1] = scalar_real(c.radius));
    PROTECT(elts[2] = scalar_int(c.window));
    PROTECT(elts[3] = scalar_real(c.trust));
    PROTECT(elts[4] = scalar_int(c.inner_max));
    PROTECT(elts[5] = scalar_int(c.refit_iters));
    PROTECT(elts[6] = scalar_real(c.inner_tol_factor));
    PROTECT(elts[7] = scalar_int(c.phase));
    PROTECT(elts[8] = scalar_int(c.refit_every));
    PROTECT(elts[9] = scalar_real(c.noise));
    PROTECT(elts[10] = scalar_real(c.pair_cutoff));
    PROTECT(elts[11] = scalar_real(c.pair_spacing));
    PROTECT(elts[12] = scalar_real(c.far_trust));
    PROTECT(elts[13] = scalar_real(c.far_refresh));
    PROTECT(elts[14] = scalar_int(c.initial_sweep));
    PROTECT(elts[15] = scalar_int(c.batch));
    PROTECT(elts[16] = scalar_int(c.batch_growth));
    PROTECT(elts[17] = scalar_int(c.batch_max));
    PROTECT(elts[18] = scalar_int(c.sweep_images));
    PROTECT(elts[19] = scalar_int(c.jacobi));
    PROTECT(elts[20] = scalar_real(c.grow_radius));
    PROTECT(elts[21] = scalar_int(c.safeguard));
    PROTECT(elts[22] = scalar_int(c.keep_memory));
    PROTECT(elts[23] = scalar_int(c.residual));
    PROTECT(elts[24] = scalar_real(c.pair_split));
    PROTECT(elts[25] = scalar_real(c.pair_tail_refresh));
    PROTECT(elts[26] = scalar_int(c.cycles));
    PROTECT(elts[27] = scalar_int(c.sweep));
    PROTECT(elts[28] = scalar_int(c.force_stop_certificate));
    PROTECT(elts[29] = scalar_real(c.certificate_step));
    PROTECT(elts[30] = scalar_int(c.vibrational_stencil));
    PROTECT(out = named_list(names, elts, 31));
    UNPROTECT(32);
    return out;
}

static SEXP gpridge_periodic_band_config_defaults(void)
{
    gpr_periodic_band_config_t c = gpr_periodic_band_config_defaults();
    const char* names[9] = {"fmax",  "spring_constant", "max_move",
                            "steps", "climb",           "initial",
                            "seed",  "verbose",         "convergence_norm"};
    SEXP elts[9], out;
    PROTECT(elts[0] = scalar_real(c.fmax));
    PROTECT(elts[1] = scalar_real(c.spring_constant));
    PROTECT(elts[2] = scalar_real(c.max_move));
    PROTECT(elts[3] = scalar_int(c.steps));
    PROTECT(elts[4] = scalar_int(c.climb));
    PROTECT(elts[5] = scalar_int(c.initial));
    PROTECT(elts[6] = scalar_real((double)c.seed));
    PROTECT(elts[7] = scalar_int(c.verbose));
    PROTECT(elts[8] = scalar_int(c.convergence_norm));
    PROTECT(out = named_list(names, elts, 9));
    UNPROTECT(10);
    return out;
}

static SEXP gpridge_dimer_config_defaults(void)
{
    gpr_dimer_config_t c = gpr_dimer_config_defaults();
    const char* names[44] = {"dimer_sep",
                             "T_dimer",
                             "conv_norm",
                             "T_anglerot_init",
                             "num_iter_initrot",
                             "T_anglerot_gp",
                             "num_iter_rot_gp",
                             "initrot_nogp",
                             "step_length",
                             "max_step_length",
                             "disp_max",
                             "ratio_at_limit",
                             "num_bigiter",
                             "num_iter",
                             "num_bigiter_initloc",
                             "num_bigiter_initparam",
                             "islarge_num_iter",
                             "eval_image1",
                             "divisor_T_dimer_gp",
                             "use_prune",
                             "start_prune_at",
                             "nprune_vals",
                             "prune_threshold",
                             "cell",
                             "gp_sigma2",
                             "gp_jitter",
                             "gp_max_iter",
                             "uncertainty_mode",
                             "variance_accept_tau",
                             "variance_accept_tau_relative",
                             "use_psis_laplace",
                             "use_psis_deterministic",
                             "use_delta_method",
                             "use_zbl_prior_mean",
                             "report_level",
                             "es_use_adaptive_threshold",
                             "es_threshold",
                             "es_adaptive_A",
                             "es_adaptive_floor",
                             "es_t_min",
                             "es_delta_explore",
                             "es_half_life",
                             "use_ff_prior_mean",
                             "vibrational_stencil"};
    SEXP elts[44], out;
    PROTECT(elts[0] = scalar_real(c.dimer_sep));
    PROTECT(elts[1] = scalar_real(c.T_dimer));
    PROTECT(elts[2] = scalar_int((int)c.conv_norm));
    PROTECT(elts[3] = scalar_real(c.T_anglerot_init));
    PROTECT(elts[4] = scalar_int(c.num_iter_initrot));
    PROTECT(elts[5] = scalar_real(c.T_anglerot_gp));
    PROTECT(elts[6] = scalar_int(c.num_iter_rot_gp));
    PROTECT(elts[7] = scalar_int(c.initrot_nogp));
    PROTECT(elts[8] = scalar_real(c.step_length));
    PROTECT(elts[9] = scalar_real(c.max_step_length));
    PROTECT(elts[10] = scalar_real(c.disp_max));
    PROTECT(elts[11] = scalar_real(c.ratio_at_limit));
    PROTECT(elts[12] = scalar_int(c.num_bigiter));
    PROTECT(elts[13] = scalar_int(c.num_iter));
    PROTECT(elts[14] = scalar_int(c.num_bigiter_initloc));
    PROTECT(elts[15] = scalar_int(c.num_bigiter_initparam));
    PROTECT(elts[16] = scalar_int(c.islarge_num_iter));
    PROTECT(elts[17] = scalar_int(c.eval_image1));
    PROTECT(elts[18] = scalar_int(c.divisor_T_dimer_gp));
    PROTECT(elts[19] = scalar_int(c.use_prune));
    PROTECT(elts[20] = scalar_int(c.start_prune_at));
    PROTECT(elts[21] = scalar_int(c.nprune_vals));
    PROTECT(elts[22] = scalar_real(c.prune_threshold));
    PROTECT(elts[23] = Rf_allocVector(REALSXP, 9));
    memcpy(REAL(elts[23]), c.cell, 9 * sizeof(double));
    PROTECT(elts[24] = scalar_real(c.gp_sigma2));
    PROTECT(elts[25] = scalar_real(c.gp_jitter));
    PROTECT(elts[26] = scalar_int(c.gp_max_iter));
    PROTECT(elts[27] = scalar_int(c.uncertainty_mode));
    PROTECT(elts[28] = scalar_real(c.variance_accept_tau));
    PROTECT(elts[29] = scalar_real(c.variance_accept_tau_relative));
    PROTECT(elts[30] = scalar_int(c.use_psis_laplace));
    PROTECT(elts[31] = scalar_int(c.use_psis_deterministic));
    PROTECT(elts[32] = scalar_int(c.use_delta_method));
    PROTECT(elts[33] = scalar_int(c.use_zbl_prior_mean));
    PROTECT(elts[34] = scalar_int(c.report_level));
    PROTECT(elts[35] = scalar_int(c.es_use_adaptive_threshold));
    PROTECT(elts[36] = scalar_real(c.es_threshold));
    PROTECT(elts[37] = scalar_real(c.es_adaptive_A));
    PROTECT(elts[38] = scalar_real(c.es_adaptive_floor));
    PROTECT(elts[39] = scalar_real(c.es_t_min));
    PROTECT(elts[40] = scalar_real(c.es_delta_explore));
    PROTECT(elts[41] = scalar_int(c.es_half_life));
    PROTECT(elts[42] = scalar_int(c.use_ff_prior_mean));
    PROTECT(elts[43] = scalar_int(c.vibrational_stencil));
    PROTECT(out = named_list(names, elts, 44));
    UNPROTECT(45);
    return out;
}

static SEXP gpridge_neb_config_defaults(void)
{
    gpr_neb_config_t c = gpr_neb_config_defaults();
    const char* names[47] = {"mode",
                             "conv_tol",
                             "max_outer_iter",
                             "max_inner_iter",
                             "inner_step_size",
                             "spring_constant",
                             "climbing_image",
                             "ci_activation_tol",
                             "n_atoms",
                             "use_idpp",
                             "acquisition",
                             "ucb_kappa",
                             "evals_per_iter",
                             "use_triplet",
                             "seed",
                             "verbose",
                             "uncertainty_mode",
                             "use_psis_laplace",
                             "use_psis_deterministic",
                             "use_delta_method",
                             "use_zbl_prior_mean",
                             "rff_features",
                             "hyperparameter_mode",
                             "hyperparameter_objective",
                             "max_inner_iter_gp",
                             "inner_conv_tol",
                             "trust_metric",
                             "use_adaptive_trust",
                             "trust_radius",
                             "trust_adaptive_A",
                             "trust_adaptive_floor",
                             "trust_t_min",
                             "trust_delta_explore",
                             "trust_half_life",
                             "trust_ratio_at_limit",
                             "scalapack_block_size",
                             "scalapack_nprow",
                             "lbfgs_max_move",
                             "lbfgs_memory",
                             "lbfgs_inverse_curvature",
                             "lbfgs_finite_difference",
                             "lbfgs_auto_scale",
                             "lbfgs_angle_reset",
                             "lbfgs_distance_reset",
                             "reparam_period",
                             "reparam_tol",
                             "use_ff_prior_mean"};
    SEXP elts[47], out;
    PROTECT(elts[0] = scalar_int((int)c.mode));
    PROTECT(elts[1] = scalar_real(c.conv_tol));
    PROTECT(elts[2] = scalar_int(c.max_outer_iter));
    PROTECT(elts[3] = scalar_int(c.max_inner_iter));
    PROTECT(elts[4] = scalar_real(c.inner_step_size));
    PROTECT(elts[5] = scalar_real(c.spring_constant));
    PROTECT(elts[6] = scalar_int(c.climbing_image));
    PROTECT(elts[7] = scalar_real(c.ci_activation_tol));
    PROTECT(elts[8] = scalar_int(c.n_atoms));
    PROTECT(elts[9] = scalar_int(c.use_idpp));
    PROTECT(elts[10] = scalar_int((int)c.acquisition));
    PROTECT(elts[11] = scalar_real(c.ucb_kappa));
    PROTECT(elts[12] = scalar_int(c.evals_per_iter));
    PROTECT(elts[13] = scalar_int(c.use_triplet));
    PROTECT(elts[14] = scalar_real((double)c.seed));
    PROTECT(elts[15] = scalar_int(c.verbose));
    PROTECT(elts[16] = scalar_int((int)c.uncertainty_mode));
    PROTECT(elts[17] = scalar_int(c.use_psis_laplace));
    PROTECT(elts[18] = scalar_int(c.use_psis_deterministic));
    PROTECT(elts[19] = scalar_int(c.use_delta_method));
    PROTECT(elts[20] = scalar_int(c.use_zbl_prior_mean));
    PROTECT(elts[21] = scalar_int(c.rff_features));
    PROTECT(elts[22] = scalar_int((int)c.hyperparameter_mode));
    PROTECT(elts[23] = scalar_int((int)c.hyperparameter_objective));
    PROTECT(elts[24] = scalar_int(c.max_inner_iter_gp));
    PROTECT(elts[25] = scalar_real(c.inner_conv_tol));
    PROTECT(elts[26] = scalar_int((int)c.trust_metric));
    PROTECT(elts[27] = scalar_int(c.use_adaptive_trust));
    PROTECT(elts[28] = scalar_real(c.trust_radius));
    PROTECT(elts[29] = scalar_real(c.trust_adaptive_A));
    PROTECT(elts[30] = scalar_real(c.trust_adaptive_floor));
    PROTECT(elts[31] = scalar_real(c.trust_t_min));
    PROTECT(elts[32] = scalar_real(c.trust_delta_explore));
    PROTECT(elts[33] = scalar_int(c.trust_half_life));
    PROTECT(elts[34] = scalar_real(c.trust_ratio_at_limit));
    PROTECT(elts[35] = scalar_int(c.scalapack_block_size));
    PROTECT(elts[36] = scalar_int(c.scalapack_nprow));
    PROTECT(elts[37] = scalar_real(c.lbfgs_max_move));
    PROTECT(elts[38] = scalar_int(c.lbfgs_memory));
    PROTECT(elts[39] = scalar_real(c.lbfgs_inverse_curvature));
    PROTECT(elts[40] = scalar_real(c.lbfgs_finite_difference));
    PROTECT(elts[41] = scalar_int(c.lbfgs_auto_scale));
    PROTECT(elts[42] = scalar_int(c.lbfgs_angle_reset));
    PROTECT(elts[43] = scalar_int(c.lbfgs_distance_reset));
    PROTECT(elts[44] = scalar_int(c.reparam_period));
    PROTECT(elts[45] = scalar_real(c.reparam_tol));
    PROTECT(elts[46] = scalar_int(c.use_ff_prior_mean));
    PROTECT(out = named_list(names, elts, 47));
    UNPROTECT(48);
    return out;
}

static SEXP gpridge_atoms_create(SEXP n_atoms, SEXP frozen, SEXP types,
                                 SEXP atomic_numbers, SEXP positions,
                                 SEXP actdist_fro)
{
    int n = Rf_asInteger(n_atoms);
    gpr_atoms_config_t cfg;
    gpr_atoms_t atoms;
    const double* pos = NULL;
    if (n == NA_INTEGER || n <= 0) Rf_error("n_atoms must be positive");
    if (positions != R_NilValue) {
        require_real(positions, 3 * n, "positions");
        pos = REAL(positions);
    }
    cfg = gpr_atoms_config_defaults();
    cfg.n_atoms_total = n;
    cfg.is_frozen = optional_ints(frozen, n, "frozen");
    cfg.atom_types = optional_ints(types, n, "types");
    cfg.atomic_nrs = optional_ints(atomic_numbers, n, "atomic_numbers");
    cfg.positions = pos;
    if (actdist_fro != R_NilValue)
        cfg.actdist_fro = require_double(actdist_fro);
    atoms = gpr_atoms_create(&cfg);
    if (!atoms) gpr_r_error(gpr_last_status());
    return wrap_atoms(atoms);
}

static SEXP gpridge_atoms_n_moving(SEXP atoms)
{
    return scalar_int(gpr_atoms_n_moving(as_atoms(atoms)));
}

static SEXP gpridge_atoms_n_pairtypes(SEXP atoms)
{
    return scalar_int(gpr_atoms_n_pairtypes(as_atoms(atoms)));
}

static SEXP gpridge_model_create(SEXP type)
{
    int kind = Rf_asInteger(type);
    gpr_model_t model;
    if (kind != GPR_MODEL_GP && kind != GPR_MODEL_TP)
        Rf_error("type must be GP or TP");
    model = gpr_model_create((gpr_model_type_t)kind);
    if (!model) gpr_r_error(gpr_last_status());
    return wrap_model(model);
}

static SEXP gpridge_model_init(SEXP model, SEXP atoms, SEXP max_iter,
                               SEXP report_level, SEXP use_hssvd_backend)
{
    gpr_model_config_t cfg = gpr_model_config_defaults();
    int status;
    if (max_iter != R_NilValue) cfg.max_iter = require_int(max_iter);
    if (report_level != R_NilValue)
        cfg.report_level = require_int(report_level);
    if (use_hssvd_backend != R_NilValue)
        cfg.use_hssvd_backend =
            hssvd_selection(use_hssvd_backend, "use_hssvd_backend");
    status = gpr_model_init(as_model(model), &cfg, as_atoms(atoms));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_model_train(SEXP model, SEXP positions, SEXP energies,
                                SEXP gradients, SEXP checked)
{
    int n_obs, n_coords, status, use_checked;
    double *r_flat, *g_flat;
    if (!Rf_isMatrix(positions) || TYPEOF(positions) != REALSXP)
        Rf_error("positions must be a numeric matrix");
    if (!Rf_isMatrix(gradients) || TYPEOF(gradients) != REALSXP)
        Rf_error("gradients must be a numeric matrix");
    if (TYPEOF(energies) != REALSXP)
        Rf_error("energies must be a numeric vector");
    n_obs = Rf_nrows(positions);
    n_coords = Rf_ncols(positions);
    if (n_obs <= 0 || n_coords <= 0) Rf_error("positions must be non-empty");
    if (Rf_nrows(gradients) != n_obs || Rf_ncols(gradients) != n_coords)
        Rf_error("gradients must have the same dimensions as positions");
    if (Rf_length(energies) != n_obs)
        Rf_error("energies must have one value per observation");
    r_flat = (double*)R_alloc((size_t)n_obs * (size_t)n_coords, sizeof(double));
    g_flat = (double*)R_alloc((size_t)n_obs * (size_t)n_coords, sizeof(double));
    copy_rows(REAL(positions), n_obs, n_coords, r_flat);
    copy_rows(REAL(gradients), n_obs, n_coords, g_flat);
    use_checked = (checked == R_NilValue) ? 1 : (Rf_asLogical(checked) != 0);
    if (use_checked) {
        status = gpr_model_train_checked(
            as_model(model), r_flat, (size_t)n_obs * (size_t)n_coords,
            REAL(energies), (size_t)n_obs, g_flat,
            (size_t)n_obs * (size_t)n_coords, n_obs, n_coords);
    } else {
        status = gpr_model_train(as_model(model), r_flat, REAL(energies),
                                 g_flat, n_obs, n_coords);
    }
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_model_update(SEXP model, SEXP positions, SEXP energies,
                                 SEXP gradients, SEXP checked)
{
    int n_new, n_coords, status, use_checked;
    double *r_flat, *g_flat;
    if (!Rf_isMatrix(positions) || TYPEOF(positions) != REALSXP)
        Rf_error("positions must be a numeric matrix");
    if (!Rf_isMatrix(gradients) || TYPEOF(gradients) != REALSXP)
        Rf_error("gradients must be a numeric matrix");
    if (TYPEOF(energies) != REALSXP)
        Rf_error("energies must be a numeric vector");
    n_new = Rf_nrows(positions);
    n_coords = Rf_ncols(positions);
    if (n_new <= 0 || n_coords <= 0) Rf_error("positions must be non-empty");
    if (Rf_nrows(gradients) != n_new || Rf_ncols(gradients) != n_coords)
        Rf_error("gradients must have the same dimensions as positions");
    if (Rf_length(energies) != n_new)
        Rf_error("energies must have one value per observation");
    r_flat = (double*)R_alloc((size_t)n_new * (size_t)n_coords, sizeof(double));
    g_flat = (double*)R_alloc((size_t)n_new * (size_t)n_coords, sizeof(double));
    copy_rows(REAL(positions), n_new, n_coords, r_flat);
    copy_rows(REAL(gradients), n_new, n_coords, g_flat);
    use_checked = (checked == R_NilValue) ? 1 : (Rf_asLogical(checked) != 0);
    if (use_checked) {
        status = gpr_model_update_checked(
            as_model(model), r_flat, (size_t)n_new * (size_t)n_coords,
            REAL(energies), (size_t)n_new, g_flat,
            (size_t)n_new * (size_t)n_coords, n_new, n_coords);
    } else {
        status = gpr_model_update(as_model(model), r_flat, REAL(energies),
                                  g_flat, n_new, n_coords);
    }
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_model_train_marginal_likelihood(SEXP model, SEXP positions,
                                                    SEXP energies,
                                                    SEXP gradients)
{
    int n_obs, n_coords, status, n_ls, i;
    double *r_flat, *g_flat, *ls = NULL;
    gpr_marginal_likelihood_report_t report;
    SEXP out, ls_out, names, nms;
    if (!Rf_isMatrix(positions) || TYPEOF(positions) != REALSXP)
        Rf_error("positions must be a numeric matrix");
    if (!Rf_isMatrix(gradients) || TYPEOF(gradients) != REALSXP)
        Rf_error("gradients must be a numeric matrix");
    if (TYPEOF(energies) != REALSXP)
        Rf_error("energies must be a numeric vector");
    n_obs = Rf_nrows(positions);
    n_coords = Rf_ncols(positions);
    if (n_obs <= 0 || n_coords <= 0) Rf_error("positions must be non-empty");
    if (Rf_nrows(gradients) != n_obs || Rf_ncols(gradients) != n_coords)
        Rf_error("gradients must have the same dimensions as positions");
    if (Rf_length(energies) != n_obs)
        Rf_error("energies must have one value per observation");
    n_ls = gpr_model_n_lengthscales(as_model(model));
    if (n_ls < 0) gpr_r_error(gpr_last_status());
    r_flat = (double*)R_alloc((size_t)n_obs * (size_t)n_coords, sizeof(double));
    g_flat = (double*)R_alloc((size_t)n_obs * (size_t)n_coords, sizeof(double));
    if (n_ls > 0) ls = (double*)R_alloc((size_t)n_ls, sizeof(double));
    copy_rows(REAL(positions), n_obs, n_coords, r_flat);
    copy_rows(REAL(gradients), n_obs, n_coords, g_flat);
    memset(&report, 0, sizeof report);
    status = gpr_model_train_marginal_likelihood_checked(
        as_model(model), r_flat, (size_t)n_obs * (size_t)n_coords,
        REAL(energies), (size_t)n_obs, g_flat, (size_t)n_obs * (size_t)n_coords,
        n_obs, n_coords, &report, ls, (size_t)n_ls);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(out = Rf_allocVector(VECSXP, 8));
    PROTECT(nms = Rf_allocVector(STRSXP, 8));
    SET_STRING_ELT(nms, 0, Rf_mkChar("objective"));
    SET_STRING_ELT(nms, 1, Rf_mkChar("log_determinant"));
    SET_STRING_ELT(nms, 2, Rf_mkChar("quadratic"));
    SET_STRING_ELT(nms, 3, Rf_mkChar("signal_variance"));
    SET_STRING_ELT(nms, 4, Rf_mkChar("noise_variance"));
    SET_STRING_ELT(nms, 5, Rf_mkChar("n_lengthscales"));
    SET_STRING_ELT(nms, 6, Rf_mkChar("optimizer_iterations"));
    SET_STRING_ELT(nms, 7, Rf_mkChar("lengthscales"));
    SET_VECTOR_ELT(out, 0, scalar_real(report.objective));
    SET_VECTOR_ELT(out, 1, scalar_real(report.log_determinant));
    SET_VECTOR_ELT(out, 2, scalar_real(report.quadratic));
    SET_VECTOR_ELT(out, 3, scalar_real(report.signal_variance));
    SET_VECTOR_ELT(out, 4, scalar_real(report.noise_variance));
    SET_VECTOR_ELT(out, 5, scalar_int(report.n_lengthscales));
    SET_VECTOR_ELT(out, 6, scalar_int(report.optimizer_iterations));
    PROTECT(ls_out = Rf_allocVector(REALSXP, n_ls));
    for (i = 0; i < n_ls; ++i)
        REAL(ls_out)[i] = ls ? ls[i] : 0.0;
    SET_VECTOR_ELT(out, 7, ls_out);
    Rf_setAttrib(out, R_NamesSymbol, nms);
    PROTECT(names = Rf_mkString("gpr_marginal_likelihood_report"));
    Rf_setAttrib(out, R_ClassSymbol, names);
    UNPROTECT(4);
    return out;
}

static SEXP gpridge_model_append_fixed(SEXP model, SEXP positions,
                                       SEXP energies, SEXP gradients)
{
    int n_new, n_coords, status;
    double *r_flat, *g_flat;
    if (!Rf_isMatrix(positions) || TYPEOF(positions) != REALSXP)
        Rf_error("positions must be a numeric matrix");
    if (!Rf_isMatrix(gradients) || TYPEOF(gradients) != REALSXP)
        Rf_error("gradients must be a numeric matrix");
    if (TYPEOF(energies) != REALSXP)
        Rf_error("energies must be a numeric vector");
    n_new = Rf_nrows(positions);
    n_coords = Rf_ncols(positions);
    if (n_new <= 0 || n_coords <= 0) Rf_error("positions must be non-empty");
    if (Rf_nrows(gradients) != n_new || Rf_ncols(gradients) != n_coords)
        Rf_error("gradients must have the same dimensions as positions");
    if (Rf_length(energies) != n_new)
        Rf_error("energies must have one value per observation");
    r_flat = (double*)R_alloc((size_t)n_new * (size_t)n_coords, sizeof(double));
    g_flat = (double*)R_alloc((size_t)n_new * (size_t)n_coords, sizeof(double));
    copy_rows(REAL(positions), n_new, n_coords, r_flat);
    copy_rows(REAL(gradients), n_new, n_coords, g_flat);
    status = gpr_model_append_fixed_checked(
        as_model(model), r_flat, (size_t)n_new * (size_t)n_coords,
        REAL(energies), (size_t)n_new, g_flat, (size_t)n_new * (size_t)n_coords,
        n_new, n_coords);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP calibration_report_to_r(const gpr_calibration_report_t* report)
{
    const char* names[9] = {"components",
                            "nominal_probability",
                            "empirical_coverage",
                            "calibrated_coverage",
                            "posterior_variance_scale",
                            "calibration_scale",
                            "mean_standardized_residual",
                            "rms_standardized_residual",
                            "mean_log_predictive_density"};
    SEXP elts[9], out;
    PROTECT(elts[0] = scalar_real((double)report->components));
    PROTECT(elts[1] = scalar_real(report->nominal_probability));
    PROTECT(elts[2] = scalar_real(report->empirical_coverage));
    PROTECT(elts[3] = scalar_real(report->calibrated_coverage));
    PROTECT(elts[4] = scalar_real(report->posterior_variance_scale));
    PROTECT(elts[5] = scalar_real(report->calibration_scale));
    PROTECT(elts[6] = scalar_real(report->mean_standardized_residual));
    PROTECT(elts[7] = scalar_real(report->rms_standardized_residual));
    PROTECT(elts[8] = scalar_real(report->mean_log_predictive_density));
    PROTECT(out = named_list(names, elts, 9));
    UNPROTECT(10);
    return out;
}

static SEXP gpridge_model_calibrate_forces(SEXP model, SEXP positions,
                                           SEXP gradients,
                                           SEXP nominal_probability)
{
    int n_holdout, n_coords, status;
    double *r_flat, *g_flat;
    gpr_calibration_report_t report;
    if (!Rf_isMatrix(positions) || TYPEOF(positions) != REALSXP)
        Rf_error("positions must be a numeric matrix");
    if (!Rf_isMatrix(gradients) || TYPEOF(gradients) != REALSXP)
        Rf_error("gradients must be a numeric matrix");
    n_holdout = Rf_nrows(positions);
    n_coords = Rf_ncols(positions);
    if (n_holdout <= 0 || n_coords <= 0)
        Rf_error("positions must be non-empty");
    if (Rf_nrows(gradients) != n_holdout || Rf_ncols(gradients) != n_coords)
        Rf_error("gradients must have the same dimensions as positions");
    r_flat =
        (double*)R_alloc((size_t)n_holdout * (size_t)n_coords, sizeof(double));
    g_flat =
        (double*)R_alloc((size_t)n_holdout * (size_t)n_coords, sizeof(double));
    copy_rows(REAL(positions), n_holdout, n_coords, r_flat);
    copy_rows(REAL(gradients), n_holdout, n_coords, g_flat);
    memset(&report, 0, sizeof report);
    status = gpr_model_calibrate_forces_checked(
        as_model(model), r_flat, (size_t)n_holdout * (size_t)n_coords, g_flat,
        (size_t)n_holdout * (size_t)n_coords, n_holdout, n_coords,
        require_double(nominal_probability), &report);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return calibration_report_to_r(&report);
}

static SEXP gpridge_model_calibrate_loo(SEXP model, SEXP nominal_probability)
{
    int status;
    gpr_calibration_report_t report;
    memset(&report, 0, sizeof report);
    status = gpr_model_calibrate_loo_checked(
        as_model(model), require_double(nominal_probability), &report);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return calibration_report_to_r(&report);
}

static SEXP gpridge_model_type(SEXP model)
{
    return scalar_int((int)gpr_model_type(as_model(model)));
}

static SEXP predict_list(double energy, const double* gradient, int n,
                         const char* second)
{
    SEXP elts[2], out;
    const char* names[2];
    names[0] = "energy";
    names[1] = second;
    PROTECT(elts[0] = scalar_real(energy));
    PROTECT(elts[1] = Rf_allocVector(REALSXP, n));
    memcpy(REAL(elts[1]), gradient, (size_t)n * sizeof(double));
    PROTECT(out = named_list(names, elts, 2));
    UNPROTECT(3);
    return out;
}

static SEXP gpridge_model_predict(SEXP model, SEXP query, SEXP checked)
{
    int n, status, use_checked;
    double energy;
    double* gradient;
    if (TYPEOF(query) != REALSXP || Rf_length(query) <= 0)
        Rf_error("query must be a non-empty numeric vector");
    n = Rf_length(query);
    gradient = (double*)R_alloc((size_t)n, sizeof(double));
    use_checked = (checked == R_NilValue) ? 1 : (Rf_asLogical(checked) != 0);
    if (use_checked) {
        status =
            gpr_model_predict_checked(as_model(model), REAL(query), (size_t)n,
                                      &energy, gradient, (size_t)n, n);
    } else {
        status = gpr_model_predict(as_model(model), REAL(query), &energy,
                                   gradient, n);
    }
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return predict_list(energy, gradient, n, "gradient");
}

static SEXP gpridge_model_predict_variance(SEXP model, SEXP query, SEXP checked)
{
    int n, status, use_checked;
    double variance;
    double* gradient;
    if (TYPEOF(query) != REALSXP || Rf_length(query) <= 0)
        Rf_error("query must be a non-empty numeric vector");
    n = Rf_length(query);
    gradient = (double*)R_alloc((size_t)n, sizeof(double));
    use_checked = (checked == R_NilValue) ? 1 : (Rf_asLogical(checked) != 0);
    if (use_checked) {
        status = gpr_model_predict_variance_checked(
            as_model(model), REAL(query), (size_t)n, &variance, gradient,
            (size_t)n, n);
    } else {
        status = gpr_model_predict_variance(as_model(model), REAL(query),
                                            &variance, gradient, n);
    }
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return predict_list(variance, gradient, n, "gradient");
}

static SEXP gpridge_model_predict_full(SEXP model, SEXP query, SEXP checked)
{
    int n, status, use_checked;
    double e, ve;
    double *g, *vg;
    const char* names[4] = {"energy", "gradient", "variance",
                            "gradient_variance"};
    SEXP elts[4], out;
    if (TYPEOF(query) != REALSXP || Rf_length(query) <= 0)
        Rf_error("query must be a non-empty numeric vector");
    n = Rf_length(query);
    g = (double*)R_alloc((size_t)n, sizeof(double));
    vg = (double*)R_alloc((size_t)n, sizeof(double));
    use_checked = (checked == R_NilValue) ? 1 : (Rf_asLogical(checked) != 0);
    if (use_checked) {
        status = gpr_model_predict_full_checked(as_model(model), REAL(query),
                                                (size_t)n, &e, g, (size_t)n,
                                                &ve, vg, (size_t)n, n);
    } else {
        status = gpr_model_predict_full(as_model(model), REAL(query), &e, g,
                                        &ve, vg, n);
    }
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = scalar_real(e));
    PROTECT(elts[1] = Rf_allocVector(REALSXP, n));
    memcpy(REAL(elts[1]), g, (size_t)n * sizeof(double));
    PROTECT(elts[2] = scalar_real(ve));
    PROTECT(elts[3] = Rf_allocVector(REALSXP, n));
    memcpy(REAL(elts[3]), vg, (size_t)n * sizeof(double));
    PROTECT(out = named_list(names, elts, 4));
    UNPROTECT(5);
    return out;
}

static SEXP gpridge_model_predict_batch(SEXP model, SEXP queries,
                                        SEXP with_variance, SEXP checked)
{
    int nq, nc, i, j, status, want_var, use_checked;
    double *q_flat, *e_out, *g_flat, *ve_out = NULL, *vg_flat = NULL;
    const char* names[4] = {"energies", "gradients", "variances",
                            "gradient_variances"};
    SEXP elts[4], out;
    if (!Rf_isMatrix(queries) || TYPEOF(queries) != REALSXP)
        Rf_error("queries must be a numeric matrix");
    nq = Rf_nrows(queries);
    nc = Rf_ncols(queries);
    if (nq <= 0 || nc <= 0) Rf_error("queries must be non-empty");
    q_flat = (double*)R_alloc((size_t)nq * (size_t)nc, sizeof(double));
    copy_rows(REAL(queries), nq, nc, q_flat);
    e_out = (double*)R_alloc((size_t)nq, sizeof(double));
    g_flat = (double*)R_alloc((size_t)nq * (size_t)nc, sizeof(double));
    want_var =
        (with_variance == R_NilValue) ? 1 : (Rf_asLogical(with_variance) != 0);
    if (want_var) {
        ve_out = (double*)R_alloc((size_t)nq, sizeof(double));
        vg_flat = (double*)R_alloc((size_t)nq * (size_t)nc, sizeof(double));
    }
    use_checked = (checked == R_NilValue) ? 1 : (Rf_asLogical(checked) != 0);
    if (use_checked) {
        status = gpr_model_predict_batch_checked(
            as_model(model), q_flat, (size_t)nq * (size_t)nc, e_out, (size_t)nq,
            g_flat, (size_t)nq * (size_t)nc, ve_out, want_var ? (size_t)nq : 0,
            vg_flat, want_var ? (size_t)nq * (size_t)nc : 0, nq, nc);
    } else {
        status = gpr_model_predict_batch(as_model(model), q_flat, e_out, g_flat,
                                         ve_out, vg_flat, nq, nc);
    }
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = Rf_allocVector(REALSXP, nq));
    memcpy(REAL(elts[0]), e_out, (size_t)nq * sizeof(double));
    PROTECT(elts[1] = Rf_allocMatrix(REALSXP, nq, nc));
    for (i = 0; i < nq; ++i)
        for (j = 0; j < nc; ++j)
            REAL(elts[1])[i + j * nq] = g_flat[i * nc + j];
    if (want_var) {
        PROTECT(elts[2] = Rf_allocVector(REALSXP, nq));
        memcpy(REAL(elts[2]), ve_out, (size_t)nq * sizeof(double));
        PROTECT(elts[3] = Rf_allocMatrix(REALSXP, nq, nc));
        for (i = 0; i < nq; ++i)
            for (j = 0; j < nc; ++j)
                REAL(elts[3])[i + j * nq] = vg_flat[i * nc + j];
    } else {
        PROTECT(elts[2] = R_NilValue);
        PROTECT(elts[3] = R_NilValue);
    }
    PROTECT(out = named_list(names, elts, 4));
    UNPROTECT(5);
    return out;
}

static SEXP gpridge_model_predict_energy_variance_interval(SEXP model,
                                                           SEXP queries,
                                                           SEXP checked)
{
    int nq, nc, status, use_checked;
    double *q_flat, *lower, *upper;
    const char* names[2] = {"lower", "upper"};
    SEXP elts[2], out;
    if (!Rf_isMatrix(queries) || TYPEOF(queries) != REALSXP)
        Rf_error("queries must be a numeric matrix");
    nq = Rf_nrows(queries);
    nc = Rf_ncols(queries);
    if (nq <= 0 || nc <= 0) Rf_error("queries must be non-empty");
    q_flat = (double*)R_alloc((size_t)nq * (size_t)nc, sizeof(double));
    copy_rows(REAL(queries), nq, nc, q_flat);
    lower = (double*)R_alloc((size_t)nq, sizeof(double));
    upper = (double*)R_alloc((size_t)nq, sizeof(double));
    use_checked = (checked == R_NilValue) ? 1 : (Rf_asLogical(checked) != 0);
    if (use_checked) {
        status = gpr_model_predict_energy_variance_interval_checked(
            as_model(model), q_flat, (size_t)nq * (size_t)nc, nq, nc, lower,
            (size_t)nq, upper, (size_t)nq);
    } else {
        status = gpr_model_predict_energy_variance_interval(
            as_model(model), q_flat, nq, nc, lower, upper);
    }
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = Rf_allocVector(REALSXP, nq));
    memcpy(REAL(elts[0]), lower, (size_t)nq * sizeof(double));
    PROTECT(elts[1] = Rf_allocVector(REALSXP, nq));
    memcpy(REAL(elts[1]), upper, (size_t)nq * sizeof(double));
    PROTECT(out = named_list(names, elts, 2));
    UNPROTECT(3);
    return out;
}

static SEXP gpridge_model_noise_floor_report(SEXP model)
{
    gpr_noise_floor_report_t s;
    int status = gpr_model_get_noise_floor_report(as_model(model), &s);
    const char* names[6] = {"sigma2_requested", "sigma2_floored",
                            "certificate_gap",  "sigma2_interval",
                            "floor_active",     "certified"};
    SEXP elts[6], out;
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = scalar_real(s.sigma2_requested));
    PROTECT(elts[1] = scalar_real(s.sigma2_floored));
    PROTECT(elts[2] = scalar_real(s.certificate_gap));
    PROTECT(elts[3] = scalar_real(s.sigma2_interval));
    PROTECT(elts[4] = scalar_lgl(s.floor_active));
    PROTECT(elts[5] = scalar_lgl(s.certified));
    PROTECT(out = named_list(names, elts, 6));
    UNPROTECT(7);
    return out;
}

static SEXP gpridge_model_predict_hessian(SEXP model, SEXP query, SEXP checked)
{
    int n, i, j, status, use_checked;
    double* h_flat;
    SEXP out;
    if (TYPEOF(query) != REALSXP || Rf_length(query) <= 0)
        Rf_error("query must be a non-empty numeric vector");
    n = Rf_length(query);
    h_flat = (double*)R_alloc((size_t)n * (size_t)n, sizeof(double));
    use_checked = (checked == R_NilValue) ? 1 : (Rf_asLogical(checked) != 0);
    if (use_checked) {
        status = gpr_model_predict_hessian_checked(as_model(model), REAL(query),
                                                   (size_t)n, h_flat,
                                                   (size_t)n * (size_t)n, n);
    } else {
        status =
            gpr_model_predict_hessian(as_model(model), REAL(query), h_flat, n);
    }
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(out = Rf_allocMatrix(REALSXP, n, n));
    for (i = 0; i < n; ++i)
        for (j = 0; j < n; ++j)
            REAL(out)[i + j * n] = h_flat[i * n + j];
    UNPROTECT(1);
    return out;
}

static SEXP gpridge_model_predict_hessian_action(SEXP model, SEXP query,
                                                 SEXP direction, SEXP checked)
{
    int n, status, use_checked;
    SEXP out;
    if (TYPEOF(query) != REALSXP || Rf_length(query) <= 0)
        Rf_error("query must be a non-empty numeric vector");
    n = Rf_length(query);
    require_real(direction, n, "direction");
    PROTECT(out = Rf_allocVector(REALSXP, n));
    use_checked = (checked == R_NilValue) ? 1 : (Rf_asLogical(checked) != 0);
    if (use_checked) {
        status = gpr_model_predict_hessian_action_checked(
            as_model(model), REAL(query), (size_t)n, REAL(direction), (size_t)n,
            REAL(out), (size_t)n, n);
    } else {
        status = gpr_model_predict_hessian_action(
            as_model(model), REAL(query), REAL(direction), REAL(out), n);
    }
    if (status != GPR_SUCCESS) {
        UNPROTECT(1);
        gpr_r_error(status);
    }
    UNPROTECT(1);
    return out;
}

static SEXP gpridge_model_prediction_supported(SEXP model, SEXP query,
                                               SEXP checked)
{
    int n, status, supported = 0, use_checked;
    if (TYPEOF(query) != REALSXP || Rf_length(query) <= 0)
        Rf_error("query must be a non-empty numeric vector");
    n = Rf_length(query);
    use_checked = (checked == R_NilValue) ? 1 : (Rf_asLogical(checked) != 0);
    if (use_checked) {
        status = gpr_model_prediction_supported_checked(
            as_model(model), REAL(query), (size_t)n, n, &supported);
    } else {
        status = gpr_model_prediction_supported(as_model(model), REAL(query), n,
                                                &supported);
    }
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return scalar_lgl(supported);
}

static SEXP gpridge_model_prediction_factors(SEXP model, SEXP query,
                                             SEXP capacity)
{
    int n, cap, order = 0, status;
    double energy = 0, scale = 0, mean = 0;
    double *kstar, *weights;
    const char* names[5] = {"energy", "scale", "mean", "kstar", "weights"};
    SEXP elts[5], out;
    if (TYPEOF(query) != REALSXP || Rf_length(query) <= 0)
        Rf_error("query must be a non-empty numeric vector");
    n = Rf_length(query);
    cap = require_int(capacity);
    if (cap <= 0) Rf_error("capacity must be positive");
    kstar = (double*)R_alloc((size_t)cap, sizeof(double));
    weights = (double*)R_alloc((size_t)cap, sizeof(double));
    status = gpr_model_prediction_factors(as_model(model), REAL(query), n,
                                          &energy, &scale, &mean, kstar,
                                          weights, cap, &order);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = scalar_real(energy));
    PROTECT(elts[1] = scalar_real(scale));
    PROTECT(elts[2] = scalar_real(mean));
    PROTECT(elts[3] = Rf_allocVector(REALSXP, order));
    memcpy(REAL(elts[3]), kstar, (size_t)order * sizeof(double));
    PROTECT(elts[4] = Rf_allocVector(REALSXP, order));
    memcpy(REAL(elts[4]), weights, (size_t)order * sizeof(double));
    PROTECT(out = named_list(names, elts, 5));
    UNPROTECT(6);
    return out;
}

static SEXP gpridge_model_fit_iterations(SEXP model)
{
    return scalar_int(gpr_model_fit_iterations(as_model(model)));
}

static SEXP gpridge_model_fit_restarts(SEXP model)
{
    int value = 0;
    int status = gpr_model_fit_restarts(as_model(model), &value);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return scalar_int(value);
}

static SEXP gpridge_model_fit_stop_reason(SEXP model)
{
    return scalar_str(gpr_model_fit_stop_reason(as_model(model)));
}

static SEXP gpridge_model_fit_kept(SEXP model)
{
    gpr_model_t fitted = as_model(model);
    int n = gpr_model_n_lengthscales(fitted);
    int failed = 0, status;
    const char* reason = NULL;
    double likelihood = 0.0;
    SEXP scales, out;
    SEXP elts[4];
    const char* names[4] = {"failed", "reason", "likelihood", "lengthscales"};
    if (n < 0) n = 0;
    PROTECT(scales = Rf_allocVector(REALSXP, n));
    status = gpr_model_fit_kept(fitted, &failed, &reason, &likelihood,
                                REAL(scales), n);
    if (status != GPR_SUCCESS) {
        UNPROTECT(1);
        gpr_r_error(status);
    }
    PROTECT(elts[0] = scalar_lgl(failed));
    PROTECT(elts[1] = Rf_mkString(reason != NULL ? reason : ""));
    PROTECT(elts[2] = scalar_real(likelihood));
    elts[3] = scales;
    PROTECT(out = named_list(names, elts, 4));
    UNPROTECT(5);
    return out;
}

static SEXP gpridge_build_report(void)
{
    return Rf_mkString(gpr_build_report());
}

static SEXP gpridge_tile_threads(void)
{
    return scalar_int(gpr_tile_threads());
}

static SEXP gpridge_set_tile_threads(SEXP threads)
{
    int status = gpr_set_tile_threads(require_int(threads));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_neb_request_rgmin_method(SEXP name)
{
    int status;
    if (TYPEOF(name) != STRSXP || Rf_length(name) < 1)
        Rf_error("name must be a string");
    status = gpr_neb_request_rgmin_method(CHAR(STRING_ELT(name, 0)));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_neb_request_restart(SEXP path)
{
    int status;
    if (TYPEOF(path) != STRSXP || Rf_length(path) < 1)
        Rf_error("path must be a string");
    status = gpr_neb_request_restart(CHAR(STRING_ELT(path, 0)));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP wrap_named_potential(gpr_potential_t p)
{
    SEXP ext, klass;
    PROTECT(ext =
                R_MakeExternalPtr(p, Rf_install("gpr_potential"), R_NilValue));
    R_RegisterCFinalizerEx(ext, potential_finalizer, TRUE);
    PROTECT(klass = Rf_mkString("gpr_potential"));
    Rf_setAttrib(ext, R_ClassSymbol, klass);
    UNPROTECT(2);
    return ext;
}

static SEXP gpridge_potential_from_name(SEXP name, SEXP parameters)
{
    const char* params = "";
    gpr_potential_t pot;
    if (TYPEOF(name) != STRSXP || Rf_length(name) < 1)
        Rf_error("name must be a string");
    if (parameters != R_NilValue) {
        if (TYPEOF(parameters) != STRSXP || Rf_length(parameters) < 1)
            Rf_error("parameters must be a string");
        params = CHAR(STRING_ELT(parameters, 0));
    }
    pot = gpr_potential_from_name(CHAR(STRING_ELT(name, 0)), params);
    if (!pot) gpr_r_error(gpr_last_status());
    return wrap_named_potential(pot);
}

static SEXP gpridge_model_set_rff_features(SEXP model, SEXP n_features,
                                           SEXP force_tol_fraction)
{
    int status =
        gpr_model_set_rff_features(as_model(model), require_int(n_features),
                                   require_double(force_tol_fraction));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_model_set_rigid_null_deflation(SEXP model, SEXP enabled)
{
    int flag = Rf_asLogical(enabled);
    if (flag == NA_LOGICAL) {
        Rf_error("enabled must be a non-NA logical");
    }
    int status =
        gpr_model_set_rigid_null_deflation(as_model(model), flag ? 1 : 0);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_model_rigid_null_deflation(SEXP model)
{
    int out = 0;
    int status = gpr_model_get_rigid_null_deflation(as_model(model), &out);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return scalar_lgl(out);
}

static SEXP gpridge_model_set_fit_rows(SEXP model, SEXP rows)
{
    int status = gpr_model_set_fit_rows(as_model(model), require_int(rows));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_model_set_prior_mean_potential(SEXP model, SEXP spec)
{
    int status;
    if (TYPEOF(spec) != STRSXP || Rf_length(spec) != 1)
        Rf_error("spec must be a string");
    status = gpr_model_set_prior_mean_potential(as_model(model),
                                                CHAR(STRING_ELT(spec, 0)));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return model;
}

static SEXP gpridge_model_fit_rows(SEXP model)
{
    int out = 0;
    int status = gpr_model_get_fit_rows(as_model(model), &out);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return scalar_int(out);
}

static SEXP gpridge_model_rff_selection(SEXP model)
{
    gpr_rff_selection_t s;
    int status = gpr_model_get_rff_selection(as_model(model), &s);
    const char* names[26] = {"accepted",
                             "deferred",
                             "automatic",
                             "features",
                             "start_features",
                             "limit_features",
                             "fit_geometries",
                             "holdout_geometries",
                             "full_geometries",
                             "cartesian_dimension",
                             "joint_rows",
                             "force_tol_fraction",
                             "force_convergence_tolerance",
                             "energy_tolerance",
                             "force_tolerance",
                             "energy_noise",
                             "gradient_noise",
                             "max_energy_error",
                             "max_force_error",
                             "max_energy_oracle_error",
                             "max_force_oracle_error",
                             "exact_energy_oracle_error",
                             "exact_force_oracle_error",
                             "exact_gram_bytes",
                             "memory_cap_bytes",
                             "full_gram_bytes"};
    SEXP elts[26], out;
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = scalar_lgl(s.accepted));
    PROTECT(elts[1] = scalar_lgl(s.deferred));
    PROTECT(elts[2] = scalar_lgl(s.automatic));
    PROTECT(elts[3] = scalar_int(s.features));
    PROTECT(elts[4] = scalar_int(s.start_features));
    PROTECT(elts[5] = scalar_int(s.limit_features));
    PROTECT(elts[6] = scalar_int(s.fit_geometries));
    PROTECT(elts[7] = scalar_int(s.holdout_geometries));
    PROTECT(elts[8] = scalar_int(s.full_geometries));
    PROTECT(elts[9] = scalar_int(s.cartesian_dimension));
    PROTECT(elts[10] = scalar_int(s.joint_rows));
    PROTECT(elts[11] = scalar_real(s.force_tol_fraction));
    PROTECT(elts[12] = scalar_real(s.force_convergence_tolerance));
    PROTECT(elts[13] = scalar_real(s.energy_tolerance));
    PROTECT(elts[14] = scalar_real(s.force_tolerance));
    PROTECT(elts[15] = scalar_real(s.energy_noise));
    PROTECT(elts[16] = scalar_real(s.gradient_noise));
    PROTECT(elts[17] = scalar_real(s.max_energy_error));
    PROTECT(elts[18] = scalar_real(s.max_force_error));
    PROTECT(elts[19] = scalar_real(s.max_energy_oracle_error));
    PROTECT(elts[20] = scalar_real(s.max_force_oracle_error));
    PROTECT(elts[21] = scalar_real(s.exact_energy_oracle_error));
    PROTECT(elts[22] = scalar_real(s.exact_force_oracle_error));
    PROTECT(elts[23] = scalar_real((double)s.exact_gram_bytes));
    PROTECT(elts[24] = scalar_real((double)s.memory_cap_bytes));
    PROTECT(elts[25] = scalar_real((double)s.full_gram_bytes));
    PROTECT(out = named_list(names, elts, 26));
    UNPROTECT(27);
    return out;
}

static SEXP gpridge_model_n_observations(SEXP model)
{
    int n = gpr_model_n_observations(as_model(model));
    if (n < 0) gpr_r_error(gpr_last_status());
    return scalar_int(n);
}

static SEXP gpridge_model_lengthscales(SEXP model)
{
    gpr_model_t m = as_model(model);
    int n = gpr_model_n_lengthscales(m);
    int status;
    SEXP out;
    if (n < 0) gpr_r_error(gpr_last_status());
    PROTECT(out = Rf_allocVector(REALSXP, n));
    /* A zero-length REALSXP can have a null data pointer. Pass a dummy so
     * gpr_model_get_lengthscales can return GPR_ERR_INVALID_ARG for an
     * uninitialised model. */
    {
        double unused = 0.0;
        status = gpr_model_get_lengthscales(m, n == 0 ? &unused : REAL(out));
    }
    if (status != GPR_SUCCESS) {
        UNPROTECT(1);
        gpr_r_error(status);
    }
    UNPROTECT(1);
    return out;
}

static SEXP gpridge_model_n_lengthscales(SEXP model)
{
    int n = gpr_model_n_lengthscales(as_model(model));
    if (n < 0) gpr_r_error(gpr_last_status());
    return scalar_int(n);
}

static SEXP gpridge_model_set_lengthscales(SEXP model, SEXP values)
{
    int n, status;
    if (TYPEOF(values) != REALSXP || Rf_length(values) <= 0)
        Rf_error("values must be a non-empty numeric vector");
    n = Rf_length(values);
    status = gpr_model_set_lengthscales(as_model(model), REAL(values), n);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_model_magn_sigma2(SEXP model)
{
    double value = 0.0;
    int status = gpr_model_get_magn_sigma2(as_model(model), &value);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return scalar_real(value);
}

static SEXP gpridge_model_set_magn_sigma2(SEXP model, SEXP value)
{
    int status =
        gpr_model_set_magn_sigma2(as_model(model), require_double(value));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_model_sigma2(SEXP model)
{
    double value = 0.0;
    int status = gpr_model_get_sigma2(as_model(model), &value);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return scalar_real(value);
}

static SEXP gpridge_model_set_sigma2(SEXP model, SEXP value)
{
    int status = gpr_model_set_sigma2(as_model(model), require_double(value));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_model_jitter(SEXP model)
{
    double value = 0.0;
    int status = gpr_model_get_jitter(as_model(model), &value);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return scalar_real(value);
}

static SEXP gpridge_model_set_hssvd_backend(SEXP model, SEXP enabled)
{
    int status = gpr_model_set_hssvd_backend(
        as_model(model), hssvd_selection(enabled, "enabled"));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_model_hssvd_backend(SEXP model)
{
    int value = 0;
    int status = gpr_model_get_hssvd_backend(as_model(model), &value);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return Rf_ScalarLogical(value != GPR_HSSVD_BACKEND_CHOLESKY);
}

static SEXP gpridge_model_alpha(SEXP model, SEXP capacity)
{
    int cap = require_int(capacity);
    int status;
    SEXP out;
    if (cap <= 0) Rf_error("capacity must be positive");
    PROTECT(out = Rf_allocVector(REALSXP, cap));
    status = gpr_model_get_alpha(as_model(model), REAL(out), cap);
    if (status != GPR_SUCCESS) {
        UNPROTECT(1);
        gpr_r_error(status);
    }
    UNPROTECT(1);
    return out;
}

static SEXP gpridge_model_tp_prefactor(SEXP model)
{
    double value = 0.0;
    int status = gpr_model_tp_prefactor(as_model(model), &value);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return scalar_real(value);
}

static SEXP gpridge_potential_from_force(SEXP fn)
{
    gpr_potential_t pot;
    callback_context_t* cb = R_Calloc(1, callback_context_t);
    cb_reset(cb, fn);
    pot = gpr_potential_from_force(force_cb, cb);
    if (!pot) {
        R_Free(cb);
        gpr_r_error(gpr_last_status());
    }
    return wrap_potential(pot, cb, fn);
}

static SEXP gpridge_potential_from_force_with_uncertainty(SEXP fn)
{
    gpr_potential_t pot;
    callback_context_t* cb = R_Calloc(1, callback_context_t);
    cb_reset(cb, fn);
    pot = gpr_potential_from_force_with_uncertainty(force_with_uncertainty_cb,
                                                    cb);
    if (!pot) {
        R_Free(cb);
        gpr_r_error(gpr_last_status());
    }
    return wrap_potential(pot, cb, fn);
}

static SEXP gpridge_potential_force(SEXP pot, SEXP positions,
                                    SEXP atomic_numbers, SEXP box)
{
    int n, n_coords, status;
    double energy = 0.0, e_rms = 0.0;
    double* forces;
    double zero_box[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    const double* box_ptr = zero_box;
    const char* names[3] = {"energy", "forces", "energy_noise_rms"};
    SEXP elts[3], out;
    callback_context_t* cb;
    gpr_potential_t handle = as_potential(pot);
    if (TYPEOF(atomic_numbers) != INTSXP || Rf_length(atomic_numbers) <= 0)
        Rf_error("atomic_numbers must be a non-empty integer vector");
    n = Rf_length(atomic_numbers);
    n_coords = 3 * n;
    require_real(positions, n_coords, "positions");
    if (box != R_NilValue) {
        require_real(box, 9, "box");
        box_ptr = REAL(box);
    }
    forces = (double*)R_alloc((size_t)n_coords, sizeof(double));
    cb = potential_callback_context(pot);
    cb_reset(cb, cb->fn);
    status = gpr_potential_force(handle, (long)n, REAL(positions),
                                 INTEGER(atomic_numbers), forces, &energy,
                                 &e_rms, box_ptr);
    if (cb->failed) cb_r_error(cb);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = scalar_real(energy));
    PROTECT(elts[1] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[1]), forces, (size_t)n_coords * sizeof(double));
    PROTECT(elts[2] = scalar_real(e_rms));
    PROTECT(out = named_list(names, elts, 3));
    UNPROTECT(4);
    return out;
}

static SEXP gpridge_potential_force_with_uncertainty(SEXP pot, SEXP positions,
                                                     SEXP atomic_numbers,
                                                     SEXP box)
{
    int n, n_coords, status;
    double energy = 0.0, e_rms = 0.0, f_rms = 0.0;
    double* forces;
    double zero_box[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    const double* box_ptr = zero_box;
    const char* names[4] = {"energy", "forces", "energy_noise_rms",
                            "force_noise_rms"};
    SEXP elts[4], out;
    callback_context_t* cb;
    gpr_potential_t handle = as_potential(pot);
    if (TYPEOF(atomic_numbers) != INTSXP || Rf_length(atomic_numbers) <= 0)
        Rf_error("atomic_numbers must be a non-empty integer vector");
    n = Rf_length(atomic_numbers);
    n_coords = 3 * n;
    require_real(positions, n_coords, "positions");
    if (box != R_NilValue) {
        require_real(box, 9, "box");
        box_ptr = REAL(box);
    }
    forces = (double*)R_alloc((size_t)n_coords, sizeof(double));
    cb = potential_callback_context(pot);
    cb_reset(cb, cb->fn);
    status = gpr_potential_force_with_uncertainty(
        handle, (long)n, REAL(positions), INTEGER(atomic_numbers), forces,
        &energy, &e_rms, &f_rms, box_ptr);
    if (cb->failed) cb_r_error(cb);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = scalar_real(energy));
    PROTECT(elts[1] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[1]), forces, (size_t)n_coords * sizeof(double));
    PROTECT(elts[2] = scalar_real(e_rms));
    PROTECT(elts[3] = scalar_real(f_rms));
    PROTECT(out = named_list(names, elts, 4));
    UNPROTECT(5);
    return out;
}

static SEXP gpridge_muller_brown(SEXP xy)
{
    double energy, gradient[2];
    int status;
    require_real(xy, 2, "xy");
    status = gpr_potential_muller_brown(REAL(xy), &energy, gradient);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return predict_list(energy, gradient, 2, "gradient");
}

static SEXP gpridge_leps(SEXP r)
{
    double energy, gradient[2];
    int status;
    require_real(r, 2, "r");
    status = gpr_potential_leps(REAL(r), &energy, gradient);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return predict_list(energy, gradient, 2, "gradient");
}

static SEXP gpridge_lj(SEXP x, SEXP n_atoms, SEXP epsilon, SEXP sigma)
{
    int n = Rf_asInteger(n_atoms);
    double energy;
    double* gradient;
    int status;
    if (n == NA_INTEGER || n <= 0) Rf_error("n_atoms must be positive");
    require_real(x, 3 * n, "x");
    gradient = (double*)R_alloc((size_t)(3 * n), sizeof(double));
    status = gpr_potential_lj(REAL(x), n, Rf_asReal(epsilon), Rf_asReal(sigma),
                              &energy, gradient);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return predict_list(energy, gradient, 3 * n, "gradient");
}

static SEXP gpridge_oracle_lj(SEXP x, SEXP n_atoms, SEXP epsilon, SEXP sigma)
{
    int n = Rf_asInteger(n_atoms);
    gpr_lj_params_t p;
    double energy = 0.0;
    double* gradient;
    if (n == NA_INTEGER || n <= 0) Rf_error("n_atoms must be positive");
    require_real(x, 3 * n, "x");
    p.n_atoms = n;
    p.epsilon = require_double(epsilon);
    p.sigma = require_double(sigma);
    gradient = (double*)R_alloc((size_t)(3 * n), sizeof(double));
    gpr_oracle_lj(3 * n, REAL(x), &energy, gradient, &p);
    return predict_list(energy, gradient, 3 * n, "gradient");
}

static SEXP gpridge_oracle_muller_brown(SEXP xy)
{
    double energy = 0.0, gradient[2] = {0.0, 0.0};
    require_real(xy, 2, "xy");
    gpr_oracle_muller_brown(2, REAL(xy), &energy, gradient, NULL);
    return predict_list(energy, gradient, 2, "gradient");
}

static SEXP gpridge_oracle_leps(SEXP r)
{
    double energy = 0.0, gradient[2] = {0.0, 0.0};
    require_real(r, 2, "r");
    gpr_oracle_leps(2, REAL(r), &energy, gradient, NULL);
    return predict_list(energy, gradient, 2, "gradient");
}

static void fill_neb_config(gpr_neb_config_t* cfg, SEXP mode, SEXP max_outer,
                            SEXP conv_tol, SEXP verbose)
{
    *cfg = gpr_neb_config_defaults();
    if (mode != R_NilValue) cfg->mode = (gpr_neb_mode_t)require_int(mode);
    if (max_outer != R_NilValue) cfg->max_outer_iter = require_int(max_outer);
    if (conv_tol != R_NilValue) cfg->conv_tol = require_double(conv_tol);
    if (verbose != R_NilValue) cfg->verbose = require_int(verbose);
}

/* ---- Posterior-mean derivatives and harmonic prefactors (ABI 1.20) ---- */

static int use_checked_flag(SEXP checked)
{
    return (checked == R_NilValue) ? 1 : (Rf_asLogical(checked) != 0);
}

/* A numeric matrix with one point per row, copied row-major. */
static double* point_rows(SEXP m, int* n_rows, int* n_cols, const char* what)
{
    double* out;
    if (!Rf_isMatrix(m) || TYPEOF(m) != REALSXP)
        Rf_error("%s must be a numeric matrix", what);
    *n_rows = Rf_nrows(m);
    *n_cols = Rf_ncols(m);
    if (*n_rows <= 0 || *n_cols <= 0) Rf_error("%s must be non-empty", what);
    out = (double*)R_alloc((size_t)*n_rows * (size_t)*n_cols, sizeof(double));
    copy_rows(REAL(m), *n_rows, *n_cols, out);
    return out;
}

static SEXP rows_to_matrix(const double* row_major, int nrow, int ncol)
{
    int i, j;
    SEXP out = Rf_allocMatrix(REALSXP, nrow, ncol);
    for (i = 0; i < nrow; ++i)
        for (j = 0; j < ncol; ++j)
            REAL(out)[i + j * nrow] = row_major[i * ncol + j];
    return out;
}

/* n_blocks row-major n x n blocks as a list of matrices. */
static SEXP square_blocks(const double* flat, int n_blocks, int n)
{
    int b;
    SEXP out;
    PROTECT(out = Rf_allocVector(VECSXP, n_blocks));
    for (b = 0; b < n_blocks; ++b)
        SET_VECTOR_ELT(out, b, rows_to_matrix(flat + (size_t)b * n * n, n, n));
    UNPROTECT(1);
    return out;
}

static gpr_derivative_options_t derivative_options_from_r(SEXP opts)
{
    gpr_derivative_options_t o = gpr_derivative_options_defaults();
    SEXP v;
    if (opts == R_NilValue) return o;
    if (TYPEOF(opts) != VECSXP) Rf_error("options must be a list or NULL");
    if ((v = list_elt(opts, "energy_unit")) != R_NilValue)
        o.energy_unit = require_int(v);
    if ((v = list_elt(opts, "length_unit")) != R_NilValue)
        o.length_unit = require_int(v);
    if ((v = list_elt(opts, "project_rigid")) != R_NilValue)
        o.project_rigid = require_int(v);
    if ((v = list_elt(opts, "max_energy_std")) != R_NilValue)
        o.max_energy_std = require_double(v);
    if ((v = list_elt(opts, "variance_step")) != R_NilValue)
        o.variance_step = require_double(v);
    return o;
}

static SEXP gpridge_derivative_options_defaults(void)
{
    gpr_derivative_options_t o = gpr_derivative_options_defaults();
    const char* names[5] = {"energy_unit", "length_unit", "project_rigid",
                            "max_energy_std", "variance_step"};
    SEXP elts[5], out;
    PROTECT(elts[0] = scalar_int(o.energy_unit));
    PROTECT(elts[1] = scalar_int(o.length_unit));
    PROTECT(elts[2] = scalar_int(o.project_rigid));
    PROTECT(elts[3] = scalar_real(o.max_energy_std));
    PROTECT(elts[4] = scalar_real(o.variance_step));
    PROTECT(out = named_list(names, elts, 5));
    UNPROTECT(6);
    return out;
}

static gpr_derivative_report_t derivative_report_init(void)
{
    gpr_derivative_report_t r;
    memset(&r, 0, sizeof r);
    r.struct_size = sizeof r;
    return r;
}

static SEXP derivative_report_to_r(const gpr_derivative_report_t* r)
{
    const char* names[9] = {"energy_unit",
                            "length_unit",
                            "n_points",
                            "projected",
                            "max_energy_std",
                            "max_energy_std_point",
                            "max_translation_residual",
                            "max_rotation_residual",
                            "factor_appended"};
    SEXP elts[9], out;
    PROTECT(elts[0] = scalar_int(r->energy_unit));
    PROTECT(elts[1] = scalar_int(r->length_unit));
    PROTECT(elts[2] = scalar_int(r->n_points));
    PROTECT(elts[3] = scalar_lgl(r->projected));
    PROTECT(elts[4] = scalar_real(r->max_energy_std));
    PROTECT(elts[5] = scalar_int(r->max_energy_std_point));
    PROTECT(elts[6] = scalar_real(r->max_translation_residual));
    PROTECT(elts[7] = scalar_real(r->max_rotation_residual));
    PROTECT(elts[8] = scalar_int(r->factor_appended));
    PROTECT(out = named_list(names, elts, 9));
    UNPROTECT(10);
    return out;
}

/* GPR_ERR_OUT_OF_SUPPORT names the posterior std the threshold refused. */
NORET static void derivative_error(int status,
                                   const gpr_derivative_report_t* report)
{
    char msg[512];
    if (status == GPR_ERR_OUT_OF_SUPPORT) {
        snprintf(msg, sizeof msg,
                 "point %d is outside the training support: posterior "
                 "energy std %g exceeds max_energy_std",
                 report->max_energy_std_point, report->max_energy_std);
        gpr_r_error_msg(status, msg);
    }
    gpr_r_error(status);
}

static SEXP gpridge_model_mean_hessian_batch(SEXP model, SEXP points,
                                             SEXP options, SEXP residuals,
                                             SEXP checked)
{
    int n_points, n_coords, status, want_residuals;
    size_t n_h;
    double *r, *h, *res = NULL;
    gpr_derivative_options_t o = derivative_options_from_r(options);
    gpr_derivative_report_t report = derivative_report_init();
    const char* names[3] = {"hessians", "residuals", "report"};
    SEXP elts[3], out;
    r = point_rows(points, &n_points, &n_coords, "points");
    n_h = (size_t)n_points * (size_t)n_coords * (size_t)n_coords;
    h = (double*)R_alloc(n_h, sizeof(double));
    want_residuals = Rf_asLogical(residuals) == 1;
    if (want_residuals)
        res = (double*)R_alloc((size_t)n_points * 6, sizeof(double));
    if (use_checked_flag(checked)) {
        status = gpr_model_mean_hessian_batch_checked(
            as_model(model), &o, r, (size_t)n_points * (size_t)n_coords,
            n_points, n_coords, h, n_h, res, res ? (size_t)n_points * 6 : 0,
            &report);
    } else {
        status = gpr_model_mean_hessian_batch(as_model(model), &o, r, n_points,
                                              n_coords, h, res, &report);
    }
    if (status != GPR_SUCCESS) derivative_error(status, &report);
    PROTECT(elts[0] = square_blocks(h, n_points, n_coords));
    PROTECT(elts[1] = res ? rows_to_matrix(res, n_points, 6) : R_NilValue);
    PROTECT(elts[2] = derivative_report_to_r(&report));
    PROTECT(out = named_list(names, elts, 3));
    UNPROTECT(4);
    return out;
}

static SEXP gpridge_model_mean_hessian_action_batch(SEXP model, SEXP points,
                                                    SEXP vectors, SEXP options,
                                                    SEXP checked)
{
    int n_points, n_coords, n_rows, n_cols, n_vectors, status;
    double *r, *v, *hv;
    gpr_derivative_options_t o = derivative_options_from_r(options);
    gpr_derivative_report_t report = derivative_report_init();
    r = point_rows(points, &n_points, &n_coords, "points");
    v = point_rows(vectors, &n_rows, &n_cols, "vectors");
    if (n_cols != n_coords || n_rows % n_points != 0)
        Rf_error("vectors must have n_points * n_vectors rows of length %d",
                 n_coords);
    n_vectors = n_rows / n_points;
    hv = (double*)R_alloc((size_t)n_rows * (size_t)n_coords, sizeof(double));
    if (use_checked_flag(checked)) {
        status = gpr_model_mean_hessian_action_batch_checked(
            as_model(model), &o, r, (size_t)n_points * (size_t)n_coords,
            n_points, n_coords, v, (size_t)n_rows * (size_t)n_coords, n_vectors,
            hv, (size_t)n_rows * (size_t)n_coords, &report);
    } else {
        status = gpr_model_mean_hessian_action_batch(as_model(model), &o, r,
                                                     n_points, n_coords, v,
                                                     n_vectors, hv, &report);
    }
    if (status != GPR_SUCCESS) derivative_error(status, &report);
    return rows_to_matrix(hv, n_rows, n_coords);
}

static SEXP gpridge_model_hessian_bilinear_covariance(SEXP model, SEXP points,
                                                      SEXP left, SEXP right,
                                                      SEXP options,
                                                      SEXP checked)
{
    int n_points, n_coords, n_lr, n_lc, n_rr, n_rc, n_left, n_right, status;
    size_t n_cov;
    double *r, *v, *w, *cov;
    gpr_derivative_options_t o = derivative_options_from_r(options);
    gpr_derivative_report_t report = derivative_report_init();
    r = point_rows(points, &n_points, &n_coords, "points");
    v = point_rows(left, &n_lr, &n_lc, "left");
    w = point_rows(right, &n_rr, &n_rc, "right");
    if (n_lc != n_coords || n_rc != n_coords || n_lr % n_points != 0 ||
        n_rr % n_points != 0)
        Rf_error("left and right must hold whole blocks of vectors per point");
    n_left = n_lr / n_points;
    n_right = n_rr / n_points;
    n_cov = (size_t)n_points * (size_t)(n_left * n_right) *
            (size_t)(n_left * n_right);
    cov = (double*)R_alloc(n_cov, sizeof(double));
    if (use_checked_flag(checked)) {
        status = gpr_model_hessian_bilinear_covariance_checked(
            as_model(model), &o, r, (size_t)n_points * (size_t)n_coords,
            n_points, n_coords, v, (size_t)n_lr * (size_t)n_coords, n_left, w,
            (size_t)n_rr * (size_t)n_coords, n_right, cov, n_cov, &report);
    } else {
        status = gpr_model_hessian_bilinear_covariance(
            as_model(model), &o, r, n_points, n_coords, v, n_left, w, n_right,
            cov, &report);
    }
    if (status != GPR_SUCCESS) derivative_error(status, &report);
    return square_blocks(cov, n_points, n_left * n_right);
}

static SEXP gpridge_model_hessian_trace_variance(SEXP model, SEXP points,
                                                 SEXP matrices, SEXP options,
                                                 SEXP checked)
{
    int n_points, n_coords, b, status;
    size_t block;
    double *r, *a;
    gpr_derivative_options_t o = derivative_options_from_r(options);
    gpr_derivative_report_t report = derivative_report_init();
    SEXP out;
    r = point_rows(points, &n_points, &n_coords, "points");
    if (TYPEOF(matrices) != VECSXP || Rf_length(matrices) != n_points)
        Rf_error("matrices must be a list with one matrix per point");
    block = (size_t)n_coords * (size_t)n_coords;
    a = (double*)R_alloc((size_t)n_points * block, sizeof(double));
    for (b = 0; b < n_points; ++b) {
        SEXP m = VECTOR_ELT(matrices, b);
        if (!Rf_isMatrix(m) || TYPEOF(m) != REALSXP ||
            Rf_nrows(m) != n_coords || Rf_ncols(m) != n_coords)
            Rf_error("matrices[[%d]] must be a %d x %d numeric matrix", b + 1,
                     n_coords, n_coords);
        copy_rows(REAL(m), n_coords, n_coords, a + (size_t)b * block);
    }
    PROTECT(out = Rf_allocVector(REALSXP, n_points));
    if (use_checked_flag(checked)) {
        status = gpr_model_hessian_trace_variance_checked(
            as_model(model), &o, r, (size_t)n_points * (size_t)n_coords,
            n_points, n_coords, a, (size_t)n_points * block, REAL(out),
            (size_t)n_points, &report);
    } else {
        status = gpr_model_hessian_trace_variance(
            as_model(model), &o, r, n_points, n_coords, a, REAL(out), &report);
    }
    UNPROTECT(1);
    if (status != GPR_SUCCESS) derivative_error(status, &report);
    return out;
}

static SEXP gpridge_model_posterior_variance_batch(SEXP model, SEXP points,
                                                   SEXP options, SEXP checked)
{
    int n_points, n_coords, status;
    double *r, *var_e, *var_g;
    gpr_derivative_options_t o = derivative_options_from_r(options);
    gpr_derivative_report_t report = derivative_report_init();
    const char* names[2] = {"energy_variance", "gradient_variance"};
    SEXP elts[2], out;
    r = point_rows(points, &n_points, &n_coords, "points");
    var_e = (double*)R_alloc((size_t)n_points, sizeof(double));
    var_g =
        (double*)R_alloc((size_t)n_points * (size_t)n_coords, sizeof(double));
    if (use_checked_flag(checked)) {
        status = gpr_model_posterior_variance_batch_checked(
            as_model(model), &o, r, (size_t)n_points * (size_t)n_coords,
            n_points, n_coords, var_e, (size_t)n_points, var_g,
            (size_t)n_points * (size_t)n_coords, &report);
    } else {
        status = gpr_model_posterior_variance_batch(
            as_model(model), &o, r, n_points, n_coords, var_e, var_g, &report);
    }
    if (status != GPR_SUCCESS) derivative_error(status, &report);
    PROTECT(elts[0] = Rf_allocVector(REALSXP, n_points));
    memcpy(REAL(elts[0]), var_e, (size_t)n_points * sizeof(double));
    PROTECT(elts[1] = rows_to_matrix(var_g, n_points, n_coords));
    PROTECT(out = named_list(names, elts, 2));
    UNPROTECT(3);
    return out;
}

static SEXP gpridge_model_posterior_covariance_batch(SEXP model, SEXP points,
                                                     SEXP options, SEXP checked)
{
    int n_points, n_coords, status;
    double *r, *cov;
    size_t order;
    gpr_derivative_options_t o = derivative_options_from_r(options);
    gpr_derivative_report_t report = derivative_report_init();
    r = point_rows(points, &n_points, &n_coords, "points");
    order = (size_t)n_points * ((size_t)n_coords + 1);
    if (order > (size_t)INT_MAX)
        Rf_error("the joint covariance order exceeds an R matrix dimension");
    cov = (double*)R_alloc(order * order, sizeof(double));
    if (use_checked_flag(checked)) {
        status = gpr_model_posterior_covariance_batch_checked(
            as_model(model), &o, r, (size_t)n_points * (size_t)n_coords,
            n_points, n_coords, cov, order * order, &report);
    } else {
        status = gpr_model_posterior_covariance_batch(
            as_model(model), &o, r, n_points, n_coords, cov, &report);
    }
    if (status != GPR_SUCCESS) derivative_error(status, &report);
    return rows_to_matrix(cov, (int)order, (int)order);
}

static SEXP gpridge_model_condition_fixed(SEXP model, SEXP positions,
                                          SEXP energies, SEXP gradients,
                                          SEXP queries, SEXP options,
                                          SEXP checked)
{
    int n_new, n_coords, n_gr, n_gc, n_query, n_qc, status;
    double *r_new, *g_new, *r_q, *e, *g, *var_e, *var_g;
    size_t n_qd;
    gpr_derivative_options_t o = derivative_options_from_r(options);
    gpr_derivative_report_t report = derivative_report_init();
    const char* names[5] = {"energy", "gradient", "energy_variance",
                            "gradient_variance", "report"};
    SEXP elts[5], out;
    r_new = point_rows(positions, &n_new, &n_coords, "positions");
    g_new = point_rows(gradients, &n_gr, &n_gc, "gradients");
    r_q = point_rows(queries, &n_query, &n_qc, "queries");
    if (n_gr != n_new || n_gc != n_coords || n_qc != n_coords)
        Rf_error("gradients and queries must match positions");
    require_real(energies, n_new, "energies");
    n_qd = (size_t)n_query * (size_t)n_coords;
    e = (double*)R_alloc((size_t)n_query, sizeof(double));
    var_e = (double*)R_alloc((size_t)n_query, sizeof(double));
    g = (double*)R_alloc(n_qd, sizeof(double));
    var_g = (double*)R_alloc(n_qd, sizeof(double));
    if (use_checked_flag(checked)) {
        status = gpr_model_condition_fixed_checked(
            as_model(model), &o, r_new, (size_t)n_new * (size_t)n_coords,
            REAL(energies), (size_t)n_new, g_new,
            (size_t)n_new * (size_t)n_coords, n_new, r_q, n_qd, n_query,
            n_coords, e, (size_t)n_query, g, n_qd, var_e, (size_t)n_query,
            var_g, n_qd, &report);
    } else {
        status = gpr_model_condition_fixed(
            as_model(model), &o, r_new, REAL(energies), g_new, n_new, r_q,
            n_query, n_coords, e, g, var_e, var_g, &report);
    }
    if (status != GPR_SUCCESS) derivative_error(status, &report);
    PROTECT(elts[0] = Rf_allocVector(REALSXP, n_query));
    memcpy(REAL(elts[0]), e, (size_t)n_query * sizeof(double));
    PROTECT(elts[1] = rows_to_matrix(g, n_query, n_coords));
    PROTECT(elts[2] = Rf_allocVector(REALSXP, n_query));
    memcpy(REAL(elts[2]), var_e, (size_t)n_query * sizeof(double));
    PROTECT(elts[3] = rows_to_matrix(var_g, n_query, n_coords));
    PROTECT(elts[4] = derivative_report_to_r(&report));
    PROTECT(out = named_list(names, elts, 5));
    UNPROTECT(6);
    return out;
}

static SEXP gpridge_model_condition_fixed_hessian(SEXP model, SEXP positions,
                                                  SEXP energies, SEXP gradients,
                                                  SEXP hessian, SEXP hvp,
                                                  SEXP queries, SEXP options,
                                                  SEXP checked)
{
    int n_new, n_coords, n_gr, n_gc, n_query, n_qc, status;
    double *r_new, *g_new, *r_q, *e, *g, *var_e, *var_g, *h_new = NULL;
    size_t n_qd, h_len = 0;
    gpr_hvp_fn hvp_fn = NULL;
    callback_context_t cb;
    gpr_derivative_options_t o = derivative_options_from_r(options);
    gpr_derivative_report_t report = derivative_report_init();
    const char* names[5] = {"energy", "gradient", "energy_variance",
                            "gradient_variance", "report"};
    SEXP elts[5], out;
    r_new = point_rows(positions, &n_new, &n_coords, "positions");
    g_new = point_rows(gradients, &n_gr, &n_gc, "gradients");
    r_q = point_rows(queries, &n_query, &n_qc, "queries");
    if (n_gr != n_new || n_gc != n_coords || n_qc != n_coords)
        Rf_error("gradients and queries must match positions");
    require_real(energies, n_new, "energies");
    if (hessian != R_NilValue) {
        if (!Rf_isMatrix(hessian) || TYPEOF(hessian) != REALSXP ||
            Rf_nrows(hessian) != n_coords || Rf_ncols(hessian) != n_coords)
            Rf_error("hessian must be a %d x %d numeric matrix", n_coords,
                     n_coords);
        h_len = (size_t)n_coords * (size_t)n_coords;
        h_new = (double*)R_alloc(h_len, sizeof(double));
        copy_rows(REAL(hessian), n_coords, n_coords, h_new);
    }
    cb_reset(&cb, hvp);
    if (hvp != R_NilValue) hvp_fn = hvp_cb;
    n_qd = (size_t)n_query * (size_t)n_coords;
    e = (double*)R_alloc((size_t)n_query, sizeof(double));
    var_e = (double*)R_alloc((size_t)n_query, sizeof(double));
    g = (double*)R_alloc(n_qd, sizeof(double));
    var_g = (double*)R_alloc(n_qd, sizeof(double));
    if (use_checked_flag(checked)) {
        status = gpr_model_condition_fixed_hessian_checked(
            as_model(model), &o, r_new, (size_t)n_new * (size_t)n_coords,
            REAL(energies), (size_t)n_new, g_new,
            (size_t)n_new * (size_t)n_coords, n_new, h_new, h_len, hvp_fn, &cb,
            r_q, n_qd, n_query, n_coords, e, (size_t)n_query, g, n_qd, var_e,
            (size_t)n_query, var_g, n_qd, &report);
    } else {
        status = gpr_model_condition_fixed_hessian(
            as_model(model), &o, r_new, REAL(energies), g_new, n_new, h_new,
            hvp_fn, &cb, r_q, n_query, n_coords, e, g, var_e, var_g, &report);
    }
    if (hvp != R_NilValue && cb.failed) cb_r_error(&cb);
    if (status != GPR_SUCCESS) derivative_error(status, &report);
    PROTECT(elts[0] = Rf_allocVector(REALSXP, n_query));
    memcpy(REAL(elts[0]), e, (size_t)n_query * sizeof(double));
    PROTECT(elts[1] = rows_to_matrix(g, n_query, n_coords));
    PROTECT(elts[2] = Rf_allocVector(REALSXP, n_query));
    memcpy(REAL(elts[2]), var_e, (size_t)n_query * sizeof(double));
    PROTECT(elts[3] = rows_to_matrix(var_g, n_query, n_coords));
    PROTECT(elts[4] = derivative_report_to_r(&report));
    PROTECT(out = named_list(names, elts, 5));
    UNPROTECT(6);
    return out;
}

static gpr_htst_options_t htst_options_from_r(SEXP opts)
{
    gpr_htst_options_t o = gpr_htst_options_defaults();
    SEXP v;
    if (opts == R_NilValue) return o;
    if (TYPEOF(opts) != VECSXP) Rf_error("options must be a list or NULL");
    if ((v = list_elt(opts, "enabled")) != R_NilValue)
        o.enabled = require_int(v);
    if ((v = list_elt(opts, "mode")) != R_NilValue) o.mode = require_int(v);
    if ((v = list_elt(opts, "project_translation")) != R_NilValue)
        o.project_translation = require_int(v);
    if ((v = list_elt(opts, "project_rotation")) != R_NilValue)
        o.project_rotation = require_int(v);
    if ((v = list_elt(opts, "max_measured")) != R_NilValue)
        o.max_measured = require_int(v);
    if ((v = list_elt(opts, "omega_scale")) != R_NilValue)
        o.omega_scale = require_double(v);
    if ((v = list_elt(opts, "tolerance")) != R_NilValue)
        o.tolerance = require_double(v);
    if ((v = list_elt(opts, "fd_step")) != R_NilValue)
        o.fd_step = require_double(v);
    if ((v = list_elt(opts, "variance_step")) != R_NilValue)
        o.variance_step = require_double(v);
    return o;
}

static SEXP gpridge_htst_options_defaults(void)
{
    gpr_htst_options_t o = gpr_htst_options_defaults();
    const char* names[9] = {
        "enabled",          "mode",         "project_translation",
        "project_rotation", "max_measured", "omega_scale",
        "tolerance",        "fd_step",      "variance_step"};
    SEXP elts[9], out;
    PROTECT(elts[0] = scalar_int(o.enabled));
    PROTECT(elts[1] = scalar_int(o.mode));
    PROTECT(elts[2] = scalar_int(o.project_translation));
    PROTECT(elts[3] = scalar_int(o.project_rotation));
    PROTECT(elts[4] = scalar_int(o.max_measured));
    PROTECT(elts[5] = scalar_real(o.omega_scale));
    PROTECT(elts[6] = scalar_real(o.tolerance));
    PROTECT(elts[7] = scalar_real(o.fd_step));
    PROTECT(elts[8] = scalar_real(o.variance_step));
    PROTECT(out = named_list(names, elts, 9));
    UNPROTECT(10);
    return out;
}

static gpr_htst_half_t htst_half_init(void)
{
    gpr_htst_half_t h;
    memset(&h, 0, sizeof h);
    h.struct_size = sizeof h;
    return h;
}

/* frequencies and measured may be NULL (n_coords ignored then). */
static SEXP htst_half_to_r(const gpr_htst_half_t* h, const double* frequencies,
                           const int* measured, int n_coords)
{
    const char* names[16] = {"status",
                             "kind",
                             "source",
                             "n_coords",
                             "n_projected",
                             "n_modes",
                             "n_negative",
                             "oracle_calls",
                             "n_measured",
                             "converged",
                             "ln_sum",
                             "ln_sum_std",
                             "imaginary_frequency",
                             "omega_scale",
                             "frequencies",
                             "measured"};
    SEXP elts[16], out;
    PROTECT(elts[0] = scalar_int(h->status));
    PROTECT(elts[1] = scalar_int(h->kind));
    PROTECT(elts[2] = scalar_int(h->source));
    PROTECT(elts[3] = scalar_int(h->n_coords));
    PROTECT(elts[4] = scalar_int(h->n_projected));
    PROTECT(elts[5] = scalar_int(h->n_modes));
    PROTECT(elts[6] = scalar_int(h->n_negative));
    PROTECT(elts[7] = scalar_int(h->oracle_calls));
    PROTECT(elts[8] = scalar_int(h->n_measured));
    PROTECT(elts[9] = scalar_lgl(h->converged));
    PROTECT(elts[10] = scalar_real(h->ln_sum));
    PROTECT(elts[11] = scalar_real(h->ln_sum_std));
    PROTECT(elts[12] = scalar_real(h->imaginary_frequency));
    PROTECT(elts[13] = scalar_real(h->omega_scale));
    if (frequencies) {
        PROTECT(elts[14] = Rf_allocVector(REALSXP, n_coords));
        memcpy(REAL(elts[14]), frequencies, (size_t)n_coords * sizeof(double));
    } else {
        PROTECT(elts[14] = R_NilValue);
    }
    if (measured) {
        int i;
        PROTECT(elts[15] = Rf_allocVector(LGLSXP, n_coords));
        for (i = 0; i < n_coords; ++i)
            LOGICAL(elts[15])[i] = measured[i] != 0;
    } else {
        PROTECT(elts[15] = R_NilValue);
    }
    PROTECT(out = named_list(names, elts, 16));
    UNPROTECT(17);
    return out;
}

static gpr_htst_half_t htst_half_from_r(SEXP x, const char* what)
{
    gpr_htst_half_t h = htst_half_init();
    if (TYPEOF(x) != VECSXP) Rf_error("%s must be a half list", what);
    h.status = require_int(list_elt(x, "status"));
    h.kind = require_int(list_elt(x, "kind"));
    h.source = require_int(list_elt(x, "source"));
    h.n_coords = require_int(list_elt(x, "n_coords"));
    h.n_projected = require_int(list_elt(x, "n_projected"));
    h.n_modes = require_int(list_elt(x, "n_modes"));
    h.n_negative = require_int(list_elt(x, "n_negative"));
    h.oracle_calls = require_int(list_elt(x, "oracle_calls"));
    h.n_measured = require_int(list_elt(x, "n_measured"));
    h.converged = require_int(list_elt(x, "converged"));
    h.ln_sum = Rf_asReal(list_elt(x, "ln_sum"));
    h.ln_sum_std = Rf_asReal(list_elt(x, "ln_sum_std"));
    h.imaginary_frequency = Rf_asReal(list_elt(x, "imaginary_frequency"));
    h.omega_scale = Rf_asReal(list_elt(x, "omega_scale"));
    return h;
}

static const double* optional_masses(SEXP masses, int* n_masses)
{
    *n_masses = 0;
    if (masses == R_NilValue) return NULL;
    if (TYPEOF(masses) != REALSXP)
        Rf_error("masses must be a numeric vector or NULL");
    *n_masses = Rf_length(masses);
    return copy_real(masses, *n_masses);
}

static SEXP gpridge_htst_half_from_hessian(SEXP hessian, SEXP x, SEXP kind,
                                           SEXP options, SEXP masses,
                                           SEXP checked)
{
    int n, n_masses, status;
    double *h, *freq;
    const double* m;
    gpr_htst_options_t o = htst_options_from_r(options);
    gpr_htst_half_t half = htst_half_init();
    if (TYPEOF(x) != REALSXP || Rf_length(x) <= 0)
        Rf_error("x must be a non-empty numeric vector");
    n = Rf_length(x);
    if (!Rf_isMatrix(hessian) || TYPEOF(hessian) != REALSXP ||
        Rf_nrows(hessian) != n || Rf_ncols(hessian) != n)
        Rf_error("hessian must be a %d x %d numeric matrix", n, n);
    h = (double*)R_alloc((size_t)n * (size_t)n, sizeof(double));
    copy_rows(REAL(hessian), n, n, h);
    m = optional_masses(masses, &n_masses);
    freq = (double*)R_alloc((size_t)n, sizeof(double));
    if (use_checked_flag(checked)) {
        status = gpr_htst_half_from_hessian_checked(
            &o, m, (size_t)n_masses, n_masses, h, (size_t)n * (size_t)n,
            REAL(x), (size_t)n, n, require_int(kind), freq, (size_t)n, &half);
    } else {
        status = gpr_htst_half_from_hessian(&o, m, n_masses, h, REAL(x), n,
                                            require_int(kind), freq, &half);
    }
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return htst_half_to_r(&half, freq, NULL, n);
}

static SEXP gpridge_htst_half(SEXP model, SEXP fn, SEXP x, SEXP kind,
                              SEXP options, SEXP masses, SEXP checked)
{
    int n, n_masses, status, *meas;
    double *freq, *xc;
    const double* m;
    gpr_model_t handle = model == R_NilValue ? NULL : as_model(model);
    gpr_oracle_fn oracle = fn == R_NilValue ? NULL : oracle_cb;
    callback_context_t cb;
    gpr_htst_options_t o = htst_options_from_r(options);
    gpr_htst_half_t half = htst_half_init();
    if (TYPEOF(x) != REALSXP || Rf_length(x) <= 0)
        Rf_error("x must be a non-empty numeric vector");
    n = Rf_length(x);
    xc = copy_real(x, n);
    m = optional_masses(masses, &n_masses);
    freq = (double*)R_alloc((size_t)n, sizeof(double));
    meas = (int*)R_alloc((size_t)n, sizeof(int));
    cb_reset(&cb, fn);
    if (use_checked_flag(checked)) {
        status =
            gpr_htst_half_checked(handle, oracle, &cb, &o, m, (size_t)n_masses,
                                  n_masses, xc, (size_t)n, n, require_int(kind),
                                  freq, (size_t)n, meas, (size_t)n, &half);
    } else {
        status = gpr_htst_half(handle, oracle, &cb, &o, m, n_masses, xc, n,
                               require_int(kind), freq, meas, &half);
    }
    if (cb.failed) cb_r_error(&cb);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return htst_half_to_r(&half, freq, meas, n);
}

static SEXP gpridge_htst_ln_prefactor(SEXP minimum, SEXP saddle)
{
    gpr_htst_half_t lo = htst_half_from_r(minimum, "minimum");
    gpr_htst_half_t hi = htst_half_from_r(saddle, "saddle");
    double ln_nu = 0.0, ln_nu_std = 0.0;
    const char* names[2] = {"ln_nu", "ln_nu_std"};
    SEXP elts[2], out;
    int status = gpr_htst_ln_prefactor(&lo, &hi, &ln_nu, &ln_nu_std);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = scalar_real(ln_nu));
    PROTECT(elts[1] = scalar_real(ln_nu_std));
    PROTECT(out = named_list(names, elts, 2));
    UNPROTECT(3);
    return out;
}

static SEXP gpridge_request_prefactor(SEXP options, SEXP masses)
{
    int n_masses, status;
    const double* m = optional_masses(masses, &n_masses);
    gpr_htst_options_t o;
    if (options == R_NilValue) {
        status = gpr_request_prefactor(NULL, m, n_masses);
    } else {
        o = htst_options_from_r(options);
        status = gpr_request_prefactor(&o, m, n_masses);
    }
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_search_prefactor(SEXP point, SEXP n_coords, SEXP checked)
{
    int n = 0, status, *meas = NULL;
    double* freq = NULL;
    gpr_htst_half_t half = htst_half_init();
    if (n_coords != R_NilValue) {
        n = require_int(n_coords);
        if (n <= 0) Rf_error("n_coords must be positive");
        freq = (double*)R_alloc((size_t)n, sizeof(double));
        meas = (int*)R_alloc((size_t)n, sizeof(int));
    }
    if (use_checked_flag(checked)) {
        status = gpr_search_prefactor_checked(require_int(point), &half, freq,
                                              freq ? (size_t)n : 0, meas,
                                              meas ? (size_t)n : 0, n);
    } else {
        status = gpr_search_prefactor(require_int(point), &half, freq, meas, n);
    }
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return htst_half_to_r(&half, freq, meas, n);
}

/* The three halves of a GP NEB result; NULL for a point it did not
 * compute. */
static SEXP neb_prefactor_halves(gpr_neb_t path, int n_coords)
{
    int p, status;
    const char* names[3] = {"reactant", "transition", "product"};
    SEXP elts[3], out;
    (void)n_coords; /* image positions use the caller's count */
    for (p = 0; p < 3; ++p) {
        gpr_htst_half_t half = htst_half_init();
        double* freq = NULL;
        int* meas = NULL;
        int m = 0;
        /* Probe first. Frozen atoms make half.n_coords shorter than the
         * caller's full coordinate count; allocating that full count makes
         * the checked call reject the half as absent. */
        status = gpr_neb_result_prefactor(path, p, &half, NULL, NULL, 0);
        if (status == GPR_SUCCESS) m = half.n_coords;
        if (status == GPR_SUCCESS && m > 0) {
            freq = (double*)R_alloc((size_t)m, sizeof(double));
            meas = (int*)R_alloc((size_t)m, sizeof(int));
            status = gpr_neb_result_prefactor_checked(
                path, p, &half, freq, (size_t)m, meas, (size_t)m, m);
        }
        if (status == GPR_SUCCESS && m > 0)
            PROTECT(elts[p] = htst_half_to_r(&half, freq, meas, m));
        else
            PROTECT(elts[p] = R_NilValue);
    }
    PROTECT(out = named_list(names, elts, 3));
    UNPROTECT(4);
    return out;
}

static SEXP neb_result(gpr_neb_t path, int n_coords)
{
    gpr_neb_report_t report;
    int n_img, i, status, res_conv, res_stat, res_calls, res_iters, res_max;
    double barrier, e0 = 0.0;
    SEXP energies, positions, prefactor, elts[21];
    const char* names[21];
    double* image;

    report.struct_size = sizeof report;
    status = gpr_neb_result_report(path, &report);
    if (status != GPR_SUCCESS) {
        gpr_neb_result_destroy(path);
        gpr_r_error(status);
    }
    res_conv = gpr_neb_result_converged(path);
    res_stat = gpr_neb_result_convergence_status(path);
    res_calls = gpr_neb_result_oracle_calls(path);
    res_iters = gpr_neb_result_outer_iterations(path);
    res_max = gpr_neb_result_max_energy_image(path);
    n_img = gpr_neb_result_n_images(path);
    if (n_img < 0) {
        gpr_neb_result_destroy(path);
        gpr_r_error(gpr_last_status());
    }
    if (n_img > 0) {
        status = gpr_neb_result_image_energy(path, 0, &e0);
        if (status != GPR_SUCCESS) {
            gpr_neb_result_destroy(path);
            gpr_r_error(status);
        }
    }
    PROTECT(energies = Rf_allocVector(REALSXP, n_img));
    status = gpr_neb_result_all_energies(path, REAL(energies), n_img);
    if (status != GPR_SUCCESS) {
        UNPROTECT(1);
        gpr_neb_result_destroy(path);
        gpr_r_error(status);
    }
    PROTECT(positions = Rf_allocVector(VECSXP, n_img));
    image = (double*)R_alloc((size_t)n_coords, sizeof(double));
    for (i = 0; i < n_img; ++i) {
        SEXP one;
        status = gpr_neb_result_image_positions(path, i, image, n_coords);
        if (status != GPR_SUCCESS) {
            UNPROTECT(2);
            gpr_neb_result_destroy(path);
            gpr_r_error(status);
        }
        PROTECT(one = Rf_allocVector(REALSXP, n_coords));
        memcpy(REAL(one), image, (size_t)n_coords * sizeof(double));
        SET_VECTOR_ELT(positions, i, one);
        UNPROTECT(1);
    }
    barrier = gpr_neb_result_barrier(path);
    PROTECT(prefactor = neb_prefactor_halves(path, n_coords));
    gpr_neb_result_destroy(path);

    names[0] = "converged";
    names[1] = "convergence_status";
    names[2] = "n_images";
    names[3] = "energies";
    names[4] = "positions";
    names[5] = "barrier";
    names[6] = "reverse_barrier";
    names[7] = "oracle_calls";
    names[8] = "oracle_calls_to_convergence";
    names[9] = "callback_calls";
    names[10] = "outer_iterations";
    names[11] = "hyperparameter_refits";
    names[12] = "gp_used";
    names[13] = "max_energy_image";
    names[14] = "dimer_ran";
    names[15] = "dimer_converged";
    names[16] = "dimer_oracle_calls";
    names[17] = "mmf_bursts";
    names[18] = "n_certificate_calls";
    names[19] = "certified";
    names[20] = "prior_observations";
    PROTECT(elts[0] = scalar_lgl(report.converged && res_conv));
    PROTECT(elts[1] = scalar_int(res_stat));
    PROTECT(elts[2] = scalar_int(n_img));
    elts[3] = energies;
    elts[4] = positions;
    PROTECT(elts[5] = scalar_real(barrier));
    PROTECT(elts[6] = scalar_real(report.reverse_barrier));
    PROTECT(elts[7] =
                scalar_real((double)report.oracle_calls + 0.0 * res_calls));
    PROTECT(elts[8] = scalar_real((double)report.oracle_calls_to_convergence));
    PROTECT(elts[9] = scalar_real((double)report.callback_calls));
    PROTECT(elts[10] = scalar_real((double)res_iters));
    PROTECT(elts[11] = scalar_real((double)report.hyperparameter_refits));
    PROTECT(elts[12] = scalar_lgl(report.gp_used));
    /* C reports a 0-based image. energies and positions are 1-based. */
    PROTECT(elts[13] = scalar_int(res_max < 0 ? res_max : res_max + 1));
    PROTECT(elts[14] = scalar_lgl(report.dimer_ran));
    PROTECT(elts[15] = scalar_lgl(report.dimer_converged));
    PROTECT(elts[16] = scalar_real((double)report.dimer_oracle_calls));
    PROTECT(elts[17] = scalar_real((double)report.mmf_bursts));
    PROTECT(elts[18] = scalar_real((double)report.n_certificate_calls));
    PROTECT(elts[19] = scalar_lgl(report.certified));
    PROTECT(elts[20] = scalar_int(report.prior_observations));
    {
        /* Also keep 'index' on the returned list for backward compatibility. */
        const char* all_names[23];
        SEXP all_elts[23], out;
        for (i = 0; i < 21; ++i) {
            all_names[i] = names[i];
            all_elts[i] = elts[i];
        }
        all_names[21] = "index";
        PROTECT(all_elts[21] = scalar_int(report.index));
        all_names[22] = "prefactor";
        all_elts[22] = prefactor;
        PROTECT(out = named_list(all_names, all_elts, 23));
        UNPROTECT(24);
        return out;
    }
}

static void check_pair(SEXP reactant, SEXP product, int* n_coords)
{
    if (TYPEOF(reactant) != REALSXP || TYPEOF(product) != REALSXP)
        Rf_error("reactant and product must be numeric vectors");
    if (Rf_length(reactant) <= 0 || Rf_length(reactant) != Rf_length(product))
        Rf_error("reactant and product must be non-empty and the same length");
    if (Rf_length(reactant) > INT_MAX)
        Rf_error("coordinate vector is too long");
    *n_coords = (int)Rf_length(reactant);
}

static SEXP gpridge_neb_search(SEXP fn, SEXP reactant, SEXP product,
                               SEXP n_images, SEXP mode, SEXP max_outer,
                               SEXP conv_tol, SEXP verbose)
{
    int n_coords, n_img;
    callback_context_t cb;
    double *r0, *r1;
    gpr_neb_config_t cfg;
    gpr_neb_t path;
    check_pair(reactant, product, &n_coords);
    n_img = require_int(n_images);
    r0 = copy_real(reactant, n_coords);
    r1 = copy_real(product, n_coords);
    fill_neb_config(&cfg, mode, max_outer, conv_tol, verbose);
    cb_reset(&cb, fn);
    path = gpr_neb_search(oracle_cb, &cb, r0, r1, n_coords, n_img, &cfg);
    if (cb.failed) {
        gpr_neb_result_destroy(path);
        cb_r_error(&cb);
    }
    if (!path) gpr_r_error(gpr_last_status());
    return neb_result(path, n_coords);
}

static SEXP gpridge_neb_local(SEXP fn, SEXP reactant, SEXP product,
                              SEXP n_images, SEXP max_outer, SEXP conv_tol,
                              SEXP verbose, SEXP initial_sweep, SEXP inner_max,
                              SEXP refit_iters)
{
    int n_coords, n_img;
    callback_context_t cb;
    double *r0, *r1;
    gpr_neb_config_t cfg;
    gpr_local_band_config_t local;
    gpr_neb_t path;
    check_pair(reactant, product, &n_coords);
    n_img = require_int(n_images);
    r0 = copy_real(reactant, n_coords);
    r1 = copy_real(product, n_coords);
    fill_neb_config(&cfg, R_NilValue, max_outer, conv_tol, verbose);
    local = gpr_local_band_config_defaults();
    if (initial_sweep != R_NilValue)
        local.initial_sweep = require_int(initial_sweep);
    if (inner_max != R_NilValue) local.inner_max = require_int(inner_max);
    if (refit_iters != R_NilValue) local.refit_iters = require_int(refit_iters);
    cb_reset(&cb, fn);
    path = gpr_neb_search_local(oracle_cb, &cb, NULL, NULL, r0, r1, n_coords,
                                n_img, &cfg, &local);
    if (cb.failed) {
        gpr_neb_result_destroy(path);
        cb_r_error(&cb);
    }
    if (!path) gpr_r_error(gpr_last_status());
    return neb_result(path, n_coords);
}

static SEXP gpridge_neb_periodic(SEXP fn, SEXP atoms, SEXP box, SEXP reactant,
                                 SEXP product, SEXP n_images, SEXP fmax,
                                 SEXP steps, SEXP verbose,
                                 SEXP convergence_norm)
{
    int n_coords, n_img;
    callback_context_t cb;
    double *r0, *r1, *cell;
    gpr_periodic_band_config_t band;
    gpr_neb_t path;
    check_pair(reactant, product, &n_coords);
    require_real(box, 9, "box");
    r0 = copy_real(reactant, n_coords);
    r1 = copy_real(product, n_coords);
    cell = copy_real(box, 9);
    n_img = require_int(n_images);
    band = gpr_periodic_band_config_defaults();
    if (fmax != R_NilValue) band.fmax = require_double(fmax);
    if (steps != R_NilValue) band.steps = require_int(steps);
    if (verbose != R_NilValue) band.verbose = require_int(verbose);
    if (convergence_norm != R_NilValue)
        band.convergence_norm = require_int(convergence_norm);
    cb_reset(&cb, fn);
    path = gpr_neb_search_periodic(oracle_cb, &cb, as_atoms(atoms), cell, r0,
                                   r1, n_coords, n_img, &band, NULL);
    if (cb.failed) {
        gpr_neb_result_destroy(path);
        cb_r_error(&cb);
    }
    if (!path) gpr_r_error(gpr_last_status());
    return neb_result(path, n_coords);
}

static SEXP gpridge_dimer_search(SEXP fn, SEXP atoms, SEXP positions,
                                 SEXP orientation, SEXP t_dimer,
                                 SEXP report_level)
{
    int n_coords, status;
    callback_context_t cb;
    gpr_dimer_config_t cfg;
    gpr_dimer_report_t report;
    gpr_potential_t pot = NULL;
    double energy = 0.0;
    double *r0, *orient, *saddle, *orient_out;
    SEXP elts[16], out;
    const char* names[16];

    if (TYPEOF(positions) != REALSXP || TYPEOF(orientation) != REALSXP)
        Rf_error("positions and orientation must be numeric vectors");
    if (Rf_length(positions) <= 0 ||
        Rf_length(positions) != Rf_length(orientation))
        Rf_error(
            "positions and orientation must be non-empty and the same length");
    if (Rf_length(positions) > INT_MAX)
        Rf_error("coordinate vector is too long");
    n_coords = (int)Rf_length(positions);
    cfg = gpr_dimer_config_defaults();
    if (t_dimer != R_NilValue) cfg.T_dimer = require_double(t_dimer);
    if (report_level != R_NilValue)
        cfg.report_level = require_int(report_level);
    r0 = copy_real(positions, n_coords);
    orient = copy_real(orientation, n_coords);
    saddle = (double*)R_alloc((size_t)n_coords, sizeof(double));
    orient_out = (double*)R_alloc((size_t)n_coords, sizeof(double));
    memset(&report, 0, sizeof report);
    report.struct_size = sizeof report;
    cb_reset(&cb, fn);
    pot = gpr_potential_from_force(force_cb, &cb);
    if (!pot) {
        if (cb.failed) cb_r_error(&cb);
        gpr_r_error(gpr_last_status());
    }
    status = gpr_dimer_search_report(pot, as_atoms(atoms), r0, orient, &cfg,
                                     NULL, NULL, NULL, 0, saddle, &energy,
                                     orient_out, &report);
    gpr_potential_destroy(pot);
    if (cb.failed) cb_r_error(&cb);
    if (status != GPR_SUCCESS) gpr_r_error(status);

    names[0] = "converged";
    names[1] = "stop";
    names[2] = "stop_name";
    names[3] = "curvature";
    names[4] = "final_force_norm";
    names[5] = "n_force_calls";
    names[6] = "n_gp_calls";
    names[7] = "n_iterations";
    names[8] = "max_oracle_calls";
    names[9] = "energy";
    names[10] = "energy_zero_level";
    names[11] = "certificate_step";
    names[12] = "n_certificate_calls";
    names[13] = "certified";
    names[14] = "positions";
    names[15] = "orientation";
    PROTECT(elts[0] = scalar_lgl(report.converged));
    PROTECT(elts[1] = scalar_int((int)report.stop));
    PROTECT(elts[2] = scalar_str(dimer_stop_name((int)report.stop)));
    PROTECT(elts[3] = scalar_real(report.curvature));
    PROTECT(elts[4] = scalar_real(report.final_force_norm));
    PROTECT(elts[5] = scalar_real((double)report.n_force_calls));
    PROTECT(elts[6] = scalar_real((double)report.n_gp_calls));
    PROTECT(elts[7] = scalar_real((double)report.n_iterations));
    PROTECT(elts[8] = scalar_int(report.max_oracle_calls));
    PROTECT(elts[9] = scalar_real(energy));
    PROTECT(elts[10] = scalar_real(report.energy_zero_level));
    PROTECT(elts[11] = scalar_real(report.certificate_step));
    PROTECT(elts[12] = scalar_real((double)report.n_certificate_calls));
    PROTECT(elts[13] = scalar_lgl(report.certified));
    PROTECT(elts[14] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[14]), saddle, (size_t)n_coords * sizeof(double));
    PROTECT(elts[15] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[15]), orient_out, (size_t)n_coords * sizeof(double));
    PROTECT(out = named_list(names, elts, 16));
    UNPROTECT(17);
    return out;
}

static SEXP gpridge_training_config_defaults(void)
{
    gpr_training_config_t cfg = gpr_training_config_defaults();
    const char* names[] = {"struct_size", "max_observations", "retain_rows",
                           "retain_user_data"};
    SEXP elts[4], out;
    PROTECT(elts[0] = scalar_real((double)cfg.struct_size));
    PROTECT(elts[1] = scalar_int(cfg.max_observations));
    PROTECT(elts[2] = Rf_ScalarLogical(cfg.retain_rows != NULL));
    PROTECT(elts[3] = Rf_ScalarLogical(cfg.retain_user_data != NULL));
    PROTECT(out = named_list(names, elts, 4));
    UNPROTECT(5);
    return out;
}

static SEXP gpridge_dimer_search_training(SEXP fn, SEXP atoms, SEXP positions,
                                          SEXP orientation, SEXP t_dimer,
                                          SEXP report_level,
                                          SEXP max_observations)
{
    int n_coords, status;
    callback_context_t cb;
    gpr_dimer_config_t cfg;
    gpr_training_config_t training;
    gpr_dimer_report_t report;
    gpr_potential_t pot = NULL;
    double energy = 0.0;
    double *r0, *orient, *saddle, *orient_out;
    SEXP elts[16], out;
    const char* names[16];

    if (TYPEOF(positions) != REALSXP || TYPEOF(orientation) != REALSXP)
        Rf_error("positions and orientation must be numeric vectors");
    if (Rf_length(positions) <= 0 ||
        Rf_length(positions) != Rf_length(orientation))
        Rf_error(
            "positions and orientation must be non-empty and the same length");
    if (Rf_length(positions) > INT_MAX)
        Rf_error("coordinate vector is too long");
    n_coords = (int)Rf_length(positions);
    cfg = gpr_dimer_config_defaults();
    if (t_dimer != R_NilValue) cfg.T_dimer = require_double(t_dimer);
    if (report_level != R_NilValue)
        cfg.report_level = require_int(report_level);
    training = gpr_training_config_defaults();
    if (max_observations != R_NilValue)
        training.max_observations = require_int(max_observations);
    training.retain_rows = NULL;
    training.retain_user_data = NULL;
    r0 = copy_real(positions, n_coords);
    orient = copy_real(orientation, n_coords);
    saddle = (double*)R_alloc((size_t)n_coords, sizeof(double));
    orient_out = (double*)R_alloc((size_t)n_coords, sizeof(double));
    memset(&report, 0, sizeof report);
    report.struct_size = sizeof report;
    cb_reset(&cb, fn);
    pot = gpr_potential_from_force(force_cb, &cb);
    if (!pot) {
        if (cb.failed) cb_r_error(&cb);
        gpr_r_error(gpr_last_status());
    }
    status = gpr_dimer_search_training(pot, as_atoms(atoms), r0, orient, &cfg,
                                       &training, NULL, NULL, NULL, 0, saddle,
                                       &energy, orient_out, &report);
    gpr_potential_destroy(pot);
    if (cb.failed) cb_r_error(&cb);
    if (status != GPR_SUCCESS) gpr_r_error(status);

    names[0] = "converged";
    names[1] = "stop";
    names[2] = "stop_name";
    names[3] = "curvature";
    names[4] = "final_force_norm";
    names[5] = "n_force_calls";
    names[6] = "n_gp_calls";
    names[7] = "n_iterations";
    names[8] = "max_oracle_calls";
    names[9] = "energy";
    names[10] = "energy_zero_level";
    names[11] = "certificate_step";
    names[12] = "n_certificate_calls";
    names[13] = "certified";
    names[14] = "positions";
    names[15] = "orientation";
    PROTECT(elts[0] = scalar_lgl(report.converged));
    PROTECT(elts[1] = scalar_int((int)report.stop));
    PROTECT(elts[2] = scalar_str(dimer_stop_name((int)report.stop)));
    PROTECT(elts[3] = scalar_real(report.curvature));
    PROTECT(elts[4] = scalar_real(report.final_force_norm));
    PROTECT(elts[5] = scalar_real((double)report.n_force_calls));
    PROTECT(elts[6] = scalar_real((double)report.n_gp_calls));
    PROTECT(elts[7] = scalar_real((double)report.n_iterations));
    PROTECT(elts[8] = scalar_int(report.max_oracle_calls));
    PROTECT(elts[9] = scalar_real(energy));
    PROTECT(elts[10] = scalar_real(report.energy_zero_level));
    PROTECT(elts[11] = scalar_real(report.certificate_step));
    PROTECT(elts[12] = scalar_real((double)report.n_certificate_calls));
    PROTECT(elts[13] = scalar_lgl(report.certified));
    PROTECT(elts[14] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[14]), saddle, (size_t)n_coords * sizeof(double));
    PROTECT(elts[15] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[15]), orient_out, (size_t)n_coords * sizeof(double));
    PROTECT(out = named_list(names, elts, 16));
    UNPROTECT(17);
    return out;
}

static SEXP gpridge_dimer_search_raw(SEXP fn, SEXP atoms, SEXP positions,
                                     SEXP orientation, SEXP t_dimer,
                                     SEXP report_level)
{
    int n_coords, status, n_fc = 0, n_gc = 0;
    callback_context_t cb;
    gpr_dimer_config_t cfg;
    double energy = 0.0, curvature = 0.0;
    double *r0, *orient, *saddle, *orient_out;
    SEXP elts[6], out;
    const char* names[6] = {"positions", "energy",        "orientation",
                            "curvature", "n_force_calls", "n_gp_calls"};
    if (TYPEOF(positions) != REALSXP || TYPEOF(orientation) != REALSXP)
        Rf_error("positions and orientation must be numeric vectors");
    if (Rf_length(positions) <= 0 ||
        Rf_length(positions) != Rf_length(orientation))
        Rf_error(
            "positions and orientation must be non-empty and the same length");
    n_coords = (int)Rf_length(positions);
    cfg = gpr_dimer_config_defaults();
    if (t_dimer != R_NilValue) cfg.T_dimer = require_double(t_dimer);
    if (report_level != R_NilValue)
        cfg.report_level = require_int(report_level);
    r0 = copy_real(positions, n_coords);
    orient = copy_real(orientation, n_coords);
    saddle = (double*)R_alloc((size_t)n_coords, sizeof(double));
    orient_out = (double*)R_alloc((size_t)n_coords, sizeof(double));
    cb_reset(&cb, fn);
    status = gpr_dimer_search(force_cb, &cb, as_atoms(atoms), r0, orient, &cfg,
                              NULL, NULL, NULL, 0, saddle, &energy, orient_out,
                              &curvature, &n_fc, &n_gc);
    if (cb.failed) cb_r_error(&cb);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[0]), saddle, (size_t)n_coords * sizeof(double));
    PROTECT(elts[1] = scalar_real(energy));
    PROTECT(elts[2] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[2]), orient_out, (size_t)n_coords * sizeof(double));
    PROTECT(elts[3] = scalar_real(curvature));
    PROTECT(elts[4] = scalar_int(n_fc));
    PROTECT(elts[5] = scalar_int(n_gc));
    PROTECT(out = named_list(names, elts, 6));
    UNPROTECT(7);
    return out;
}

static SEXP gpridge_dimer_search_potential(SEXP pot, SEXP atoms, SEXP positions,
                                           SEXP orientation, SEXP t_dimer,
                                           SEXP report_level)
{
    int n_coords, status, n_fc = 0, n_gc = 0;
    gpr_dimer_config_t cfg;
    double energy = 0.0, curvature = 0.0;
    double *r0, *orient, *saddle, *orient_out;
    SEXP elts[6], out;
    callback_context_t* cb;
    const char* names[6] = {"positions", "energy",        "orientation",
                            "curvature", "n_force_calls", "n_gp_calls"};
    gpr_potential_t handle = as_potential(pot);
    if (TYPEOF(positions) != REALSXP || TYPEOF(orientation) != REALSXP)
        Rf_error("positions and orientation must be numeric vectors");
    if (Rf_length(positions) <= 0 ||
        Rf_length(positions) != Rf_length(orientation))
        Rf_error(
            "positions and orientation must be non-empty and the same length");
    n_coords = (int)Rf_length(positions);
    cfg = gpr_dimer_config_defaults();
    if (t_dimer != R_NilValue) cfg.T_dimer = require_double(t_dimer);
    if (report_level != R_NilValue)
        cfg.report_level = require_int(report_level);
    r0 = copy_real(positions, n_coords);
    orient = copy_real(orientation, n_coords);
    saddle = (double*)R_alloc((size_t)n_coords, sizeof(double));
    orient_out = (double*)R_alloc((size_t)n_coords, sizeof(double));
    cb = potential_callback_context(pot);
    cb_reset(cb, cb->fn);
    status = gpr_dimer_search_potential(
        handle, as_atoms(atoms), r0, orient, &cfg, NULL, NULL, NULL, 0, saddle,
        &energy, orient_out, &curvature, &n_fc, &n_gc);
    if (cb->failed) cb_r_error(cb);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[0]), saddle, (size_t)n_coords * sizeof(double));
    PROTECT(elts[1] = scalar_real(energy));
    PROTECT(elts[2] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[2]), orient_out, (size_t)n_coords * sizeof(double));
    PROTECT(elts[3] = scalar_real(curvature));
    PROTECT(elts[4] = scalar_int(n_fc));
    PROTECT(elts[5] = scalar_int(n_gc));
    PROTECT(out = named_list(names, elts, 6));
    UNPROTECT(7);
    return out;
}

static SEXP gpridge_neb_request_index_certificate(SEXP enable, SEXP step)
{
    int flag = Rf_asLogical(enable) ? 1 : 0;
    int status = gpr_neb_request_index_certificate(flag, require_double(step));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_neb_request_sidpp(SEXP enable)
{
    int flag = Rf_asLogical(enable) ? 1 : 0;
    int status = gpr_neb_request_sidpp(flag);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_neb_request_vibrational_stencil(SEXP mode)
{
    int status = gpr_neb_request_vibrational_stencil(require_int(mode));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_neb_search_potential(SEXP pot, SEXP atomic_numbers,
                                         SEXP box, SEXP reactant, SEXP product,
                                         SEXP n_images, SEXP mode,
                                         SEXP max_outer, SEXP conv_tol,
                                         SEXP verbose)
{
    int n_coords, n_img;
    double *r0, *r1, *cell;
    gpr_neb_config_t cfg;
    gpr_neb_t path;
    gpr_potential_t handle = as_potential(pot);
    callback_context_t* cb = potential_callback_context(pot);
    check_pair(reactant, product, &n_coords);
    if (TYPEOF(atomic_numbers) != INTSXP ||
        Rf_length(atomic_numbers) * 3 != n_coords)
        Rf_error("atomic_numbers must have length n_coords / 3");
    require_real(box, 9, "box");
    n_img = require_int(n_images);
    r0 = copy_real(reactant, n_coords);
    r1 = copy_real(product, n_coords);
    cell = copy_real(box, 9);
    fill_neb_config(&cfg, mode, max_outer, conv_tol, verbose);
    cb_reset(cb, cb->fn);
    path = gpr_neb_search_potential(handle, INTEGER(atomic_numbers), cell, r0,
                                    r1, n_coords, n_img, &cfg);
    if (cb->failed) {
        gpr_neb_result_destroy(path);
        cb_r_error(cb);
    }
    if (!path) gpr_r_error(gpr_last_status());
    return neb_result(path, n_coords);
}

static SEXP gpridge_neb_search_gp(SEXP fn, SEXP atoms, SEXP reactant,
                                  SEXP product, SEXP n_images, SEXP mode,
                                  SEXP max_outer, SEXP conv_tol, SEXP verbose)
{
    int n_coords, n_img;
    callback_context_t cb;
    double *r0, *r1;
    gpr_neb_config_t cfg;
    gpr_neb_t path;
    check_pair(reactant, product, &n_coords);
    n_img = require_int(n_images);
    r0 = copy_real(reactant, n_coords);
    r1 = copy_real(product, n_coords);
    fill_neb_config(
        &cfg, mode == R_NilValue ? Rf_ScalarInteger(GPR_NEB_GP_OIE) : mode,
        max_outer, conv_tol, verbose);
    cb_reset(&cb, fn);
    path = gpr_neb_search_gp(oracle_cb, &cb, as_atoms(atoms), NULL, r0, r1,
                             n_coords, n_img, &cfg);
    if (cb.failed) {
        gpr_neb_result_destroy(path);
        cb_r_error(&cb);
    }
    if (!path) gpr_r_error(gpr_last_status());
    return neb_result(path, n_coords);
}

static SEXP gpridge_neb_search_gp_potential(SEXP pot, SEXP atoms, SEXP box,
                                            SEXP reactant, SEXP product,
                                            SEXP n_images, SEXP mode,
                                            SEXP max_outer, SEXP conv_tol,
                                            SEXP verbose)
{
    int n_coords, n_img;
    double *r0, *r1, *cell = NULL;
    gpr_neb_config_t cfg;
    gpr_neb_t path;
    gpr_potential_t handle = as_potential(pot);
    callback_context_t* cb = potential_callback_context(pot);
    check_pair(reactant, product, &n_coords);
    if (box != R_NilValue) {
        require_real(box, 9, "box");
        cell = copy_real(box, 9);
    }
    n_img = require_int(n_images);
    r0 = copy_real(reactant, n_coords);
    r1 = copy_real(product, n_coords);
    fill_neb_config(
        &cfg, mode == R_NilValue ? Rf_ScalarInteger(GPR_NEB_GP_OIE) : mode,
        max_outer, conv_tol, verbose);
    cb_reset(cb, cb->fn);
    path = gpr_neb_search_gp_potential(handle, as_atoms(atoms), cell, NULL, r0,
                                       r1, n_coords, n_img, &cfg);
    if (cb->failed) {
        gpr_neb_result_destroy(path);
        cb_r_error(cb);
    }
    if (!path) gpr_r_error(gpr_last_status());
    return neb_result(path, n_coords);
}

static SEXP gpridge_neb_local_potential(SEXP pot, SEXP atomic_numbers, SEXP box,
                                        SEXP atoms, SEXP reactant, SEXP product,
                                        SEXP n_images, SEXP max_outer,
                                        SEXP conv_tol, SEXP verbose,
                                        SEXP initial_sweep, SEXP inner_max,
                                        SEXP refit_iters)
{
    int n_coords, n_img;
    double *r0, *r1, *cell = NULL;
    const int* z_ptr = NULL;
    gpr_atoms_t a_ptr = NULL;
    gpr_neb_config_t cfg;
    gpr_local_band_config_t local;
    gpr_neb_t path;
    gpr_potential_t handle = as_potential(pot);
    callback_context_t* cb = potential_callback_context(pot);
    check_pair(reactant, product, &n_coords);
    if (atomic_numbers != R_NilValue) {
        if (TYPEOF(atomic_numbers) != INTSXP ||
            Rf_length(atomic_numbers) * 3 != n_coords)
            Rf_error("atomic_numbers must have length n_coords / 3");
        z_ptr = INTEGER(atomic_numbers);
    }
    if (box != R_NilValue) {
        require_real(box, 9, "box");
        cell = copy_real(box, 9);
    }
    if (atoms != R_NilValue) a_ptr = as_atoms(atoms);
    n_img = require_int(n_images);
    r0 = copy_real(reactant, n_coords);
    r1 = copy_real(product, n_coords);
    fill_neb_config(&cfg, R_NilValue, max_outer, conv_tol, verbose);
    local = gpr_local_band_config_defaults();
    if (initial_sweep != R_NilValue)
        local.initial_sweep = require_int(initial_sweep);
    if (inner_max != R_NilValue) local.inner_max = require_int(inner_max);
    if (refit_iters != R_NilValue) local.refit_iters = require_int(refit_iters);
    cb_reset(cb, cb->fn);
    path = gpr_neb_search_local_potential(handle, z_ptr, cell, a_ptr, r0, r1,
                                          n_coords, n_img, &cfg, &local);
    if (cb->failed) {
        gpr_neb_result_destroy(path);
        cb_r_error(cb);
    }
    if (!path) gpr_r_error(gpr_last_status());
    return neb_result(path, n_coords);
}

static SEXP gpridge_neb_periodic_potential(SEXP pot, SEXP atomic_numbers,
                                           SEXP box, SEXP atoms, SEXP reactant,
                                           SEXP product, SEXP n_images,
                                           SEXP fmax, SEXP steps, SEXP verbose,
                                           SEXP convergence_norm)
{
    int n_coords, n_img;
    double *r0, *r1, *cell = NULL;
    const int* z_ptr = NULL;
    gpr_atoms_t a_ptr = NULL;
    gpr_periodic_band_config_t band;
    gpr_neb_t path;
    gpr_potential_t handle = as_potential(pot);
    callback_context_t* cb = potential_callback_context(pot);
    check_pair(reactant, product, &n_coords);
    if (atomic_numbers != R_NilValue) {
        if (TYPEOF(atomic_numbers) != INTSXP ||
            Rf_length(atomic_numbers) * 3 != n_coords)
            Rf_error("atomic_numbers must have length n_coords / 3");
        z_ptr = INTEGER(atomic_numbers);
    }
    if (box != R_NilValue) {
        require_real(box, 9, "box");
        cell = copy_real(box, 9);
    }
    if (atoms != R_NilValue) a_ptr = as_atoms(atoms);
    n_img = require_int(n_images);
    r0 = copy_real(reactant, n_coords);
    r1 = copy_real(product, n_coords);
    band = gpr_periodic_band_config_defaults();
    if (fmax != R_NilValue) band.fmax = require_double(fmax);
    if (steps != R_NilValue) band.steps = require_int(steps);
    if (verbose != R_NilValue) band.verbose = require_int(verbose);
    if (convergence_norm != R_NilValue)
        band.convergence_norm = require_int(convergence_norm);
    cb_reset(cb, cb->fn);
    path = gpr_neb_search_periodic_potential(handle, z_ptr, cell, a_ptr, r0, r1,
                                             n_coords, n_img, &band, NULL);
    if (cb->failed) {
        gpr_neb_result_destroy(path);
        cb_r_error(cb);
    }
    if (!path) gpr_r_error(gpr_last_status());
    return neb_result(path, n_coords);
}

static SEXP gpridge_ocineb_search(SEXP fn, SEXP atoms, SEXP reactant,
                                  SEXP product, SEXP n_images, SEXP mode,
                                  SEXP max_outer, SEXP conv_tol, SEXP verbose,
                                  SEXP use_mmf)
{
    int n_coords, n_img;
    callback_context_t cb;
    double *r0, *r1;
    gpr_neb_config_t cfg;
    gpr_ocineb_config_t oci;
    gpr_neb_t path;
    check_pair(reactant, product, &n_coords);
    n_img = require_int(n_images);
    r0 = copy_real(reactant, n_coords);
    r1 = copy_real(product, n_coords);
    fill_neb_config(
        &cfg, mode == R_NilValue ? Rf_ScalarInteger(GPR_NEB_GP_OIE) : mode,
        max_outer, conv_tol, verbose);
    oci = gpr_ocineb_config_defaults();
    if (use_mmf != R_NilValue) oci.use_mmf = require_int(use_mmf);
    cb_reset(&cb, fn);
    path = gpr_ocineb_search(oracle_cb, &cb, as_atoms(atoms), NULL, r0, r1,
                             n_coords, n_img, &cfg, &oci);
    if (cb.failed) {
        gpr_neb_result_destroy(path);
        cb_r_error(&cb);
    }
    if (!path) gpr_r_error(gpr_last_status());
    return neb_result(path, n_coords);
}

static SEXP gpridge_minimize_request_max_inner_steps(SEXP max_inner_steps)
{
    int status =
        gpr_minimize_request_max_inner_steps(require_int(max_inner_steps));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_minimize(SEXP fn, SEXP x_init, SEXP atoms, SEXP conv_tol,
                             SEXP max_iter, SEXP max_oracle_calls, SEXP verbose)
{
    int n_coords, converged = 0, n_calls = 0, status;
    callback_context_t cb;
    double e_final = 0.0;
    double *r0, *r_final, *g_final;
    gpr_minimize_config_t cfg;
    const char* names[5] = {"x_final", "e_final", "g_final", "converged",
                            "oracle_calls"};
    SEXP elts[5], out;
    if (TYPEOF(x_init) != REALSXP || Rf_length(x_init) <= 0)
        Rf_error("x_init must be a non-empty numeric vector");
    n_coords = Rf_length(x_init);
    r0 = copy_real(x_init, n_coords);
    r_final = (double*)R_alloc((size_t)n_coords, sizeof(double));
    g_final = (double*)R_alloc((size_t)n_coords, sizeof(double));
    cfg = gpr_minimize_config_defaults();
    if (conv_tol != R_NilValue) cfg.conv_tol = require_double(conv_tol);
    if (max_iter != R_NilValue) cfg.max_iter = require_int(max_iter);
    if (max_oracle_calls != R_NilValue)
        cfg.max_oracle_calls = require_int(max_oracle_calls);
    if (verbose != R_NilValue) cfg.verbose = require_int(verbose);
    cb_reset(&cb, fn);
    status = gpr_minimize(oracle_cb, &cb, r0, n_coords, as_atoms(atoms), &cfg,
                          r_final, &e_final, g_final, &converged, &n_calls);
    if (cb.failed) cb_r_error(&cb);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[0]), r_final, (size_t)n_coords * sizeof(double));
    PROTECT(elts[1] = scalar_real(e_final));
    PROTECT(elts[2] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[2]), g_final, (size_t)n_coords * sizeof(double));
    PROTECT(elts[3] = scalar_lgl(converged));
    PROTECT(elts[4] = scalar_int(n_calls));
    PROTECT(out = named_list(names, elts, 5));
    UNPROTECT(6);
    return out;
}

static SEXP gpridge_minimize_potential(SEXP pot, SEXP atomic_nrs, SEXP box,
                                       SEXP x_init, SEXP atoms, SEXP max_iter)
{
    int n_coords, n_atoms, converged = 0, n_calls = 0, status;
    double e_final = 0.0;
    double *r_final, *g_final;
    gpr_minimize_config_t cfg;
    const char* names[5] = {"x_final", "e_final", "g_final", "converged",
                            "oracle_calls"};
    SEXP elts[5], out;
    if (TYPEOF(x_init) != REALSXP || Rf_length(x_init) <= 0)
        Rf_error("x_init must be a non-empty numeric vector");
    n_coords = Rf_length(x_init);
    if (n_coords % 3 != 0) Rf_error("x_init length must be a multiple of 3");
    n_atoms = n_coords / 3;
    if (TYPEOF(atomic_nrs) != INTSXP || Rf_length(atomic_nrs) < n_atoms)
        Rf_error("atomic_nrs must hold one integer per atom");
    if (TYPEOF(box) != REALSXP || Rf_length(box) < 9)
        Rf_error("box must hold 9 doubles");
    r_final = (double*)R_alloc((size_t)n_coords, sizeof(double));
    g_final = (double*)R_alloc((size_t)n_coords, sizeof(double));
    cfg = gpr_minimize_config_defaults();
    cfg.verbose = 0;
    if (max_iter != R_NilValue) cfg.max_iter = require_int(max_iter);
    status = gpr_minimize_potential(as_potential(pot), INTEGER(atomic_nrs),
                                    REAL(box), REAL(x_init), n_coords,
                                    as_atoms(atoms), &cfg, r_final, &e_final,
                                    g_final, &converged, &n_calls);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    PROTECT(elts[0] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[0]), r_final, (size_t)n_coords * sizeof(double));
    PROTECT(elts[1] = scalar_real(e_final));
    PROTECT(elts[2] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[2]), g_final, (size_t)n_coords * sizeof(double));
    PROTECT(elts[3] = scalar_lgl(converged));
    PROTECT(elts[4] = scalar_int(n_calls));
    PROTECT(out = named_list(names, elts, 5));
    UNPROTECT(6);
    return out;
}

static gpr_bq_t as_bq(SEXP ext)
{
    if (TYPEOF(ext) != EXTPTRSXP ||
        R_ExternalPtrTag(ext) != Rf_install("gpr_bq") ||
        R_ExternalPtrAddr(ext) == NULL)
        Rf_error("expected a live gpr_bq handle");
    return (gpr_bq_t)R_ExternalPtrAddr(ext);
}

static void bq_finalizer(SEXP ext)
{
    gpr_bq_t p =
        TYPEOF(ext) == EXTPTRSXP ? (gpr_bq_t)R_ExternalPtrAddr(ext) : NULL;
    if (p) {
        gpr_bq_destroy(p);
        R_ClearExternalPtr(ext);
    }
}

static void bq_config_update(gpr_bq_config_t* c, SEXP x)
{
#define BQ_INT(target, name)                          \
    do {                                              \
        SEXP v = list_elt(x, name);                   \
        if (v != R_NilValue) target = require_int(v); \
    } while (0)
#define BQ_DBL(target, name)                             \
    do {                                                 \
        SEXP v = list_elt(x, name);                      \
        if (v != R_NilValue) target = require_double(v); \
    } while (0)
    BQ_INT(c->dimension, "dimension");
    BQ_INT(c->kernel, "kernel");
    BQ_INT(c->ard, "ard");
    BQ_INT(c->hyper_mode, "hyper_mode");
    BQ_DBL(c->magn_sigma2, "magn_sigma2");
    BQ_DBL(c->lengthscale, "lengthscale");
    BQ_DBL(c->extra_sigma2, "extra_sigma2");
    BQ_INT(c->optimize_extra_sigma2, "optimize_extra_sigma2");
    BQ_DBL(c->jitter_sigma2, "jitter_sigma2");
    BQ_DBL(c->kappa_max, "kappa_max");
    BQ_INT(c->use_prior_mean, "use_prior_mean");
    BQ_DBL(c->ls_prior_mu, "ls_prior_mu");
    BQ_DBL(c->ls_prior_s2, "ls_prior_s2");
    BQ_DBL(c->ls_prior_nu, "ls_prior_nu");
    BQ_DBL(c->tp_hyperprior_a, "tp_hyperprior_a");
    BQ_DBL(c->tp_hyperprior_b, "tp_hyperprior_b");
    BQ_INT(c->quad_nodes, "quad_nodes");
    BQ_INT(c->gl_max_panels, "gl_max_panels");
    BQ_INT(c->max_iter, "max_iter");
    BQ_DBL(c->tol_func, "tol_func");
    BQ_DBL(c->tol_sol, "tol_sol");
    BQ_INT(c->report_level, "report_level");
    BQ_INT(c->interpolate_candidate_noise, "interpolate_candidate_noise");
#undef BQ_INT
#undef BQ_DBL
}

static SEXP gpridge_bq_create(SEXP config)
{
    gpr_bq_config_t c = gpr_bq_config_defaults();
    gpr_bq_t p;
    SEXP ext, klass;
    bq_config_update(&c, config);
    p = gpr_bq_create(&c);
    if (!p) gpr_r_error(gpr_last_status());
    PROTECT(ext = R_MakeExternalPtr(p, Rf_install("gpr_bq"), R_NilValue));
    R_RegisterCFinalizerEx(ext, bq_finalizer, TRUE);
    PROTECT(klass = Rf_mkString("gpr_bq"));
    Rf_setAttrib(ext, R_ClassSymbol, klass);
    UNPROTECT(2);
    return ext;
}

static SEXP bq_calibration(const gpr_calibration_report_t* r)
{
    const char* names[] = {"components",
                           "nominal_probability",
                           "empirical_coverage",
                           "calibrated_coverage",
                           "posterior_variance_scale",
                           "calibration_scale",
                           "mean_standardized_residual",
                           "rms_standardized_residual",
                           "mean_log_predictive_density"};
    SEXP e[9], out;
    PROTECT(e[0] = scalar_real((double)r->components));
    PROTECT(e[1] = scalar_real(r->nominal_probability));
    PROTECT(e[2] = scalar_real(r->empirical_coverage));
    PROTECT(e[3] = scalar_real(r->calibrated_coverage));
    PROTECT(e[4] = scalar_real(r->posterior_variance_scale));
    PROTECT(e[5] = scalar_real(r->calibration_scale));
    PROTECT(e[6] = scalar_real(r->mean_standardized_residual));
    PROTECT(e[7] = scalar_real(r->rms_standardized_residual));
    PROTECT(e[8] = scalar_real(r->mean_log_predictive_density));
    PROTECT(out = named_list(names, e, 9));
    UNPROTECT(10);
    return out;
}

/* Low-level but complete BQ operation surface. payload is a named list. */
static SEXP gpridge_bq_call(SEXP ext, SEXP operation, SEXP payload)
{
    gpr_bq_t q = as_bq(ext);
    const char* op = CHAR(Rf_asChar(operation));
    int status = GPR_SUCCESS, n, d;
    SEXP x, y, noise, lower, upper, out, elts[3];
    if (!strcmp(op, "reset")) {
        gpr_bq_config_t c = gpr_bq_config_defaults();
        bq_config_update(&c, payload);
        status = gpr_bq_reset(q, &c);
        if (status) gpr_r_error(status);
        return ext;
    }
    if (!strcmp(op, "dimension")) return scalar_int(gpr_bq_dimension(q));
    if (!strcmp(op, "n_observations"))
        return scalar_int(gpr_bq_n_observations(q));
    if (!strcmp(op, "n_lengthscales"))
        return scalar_int(gpr_bq_n_lengthscales(q));
    if (!strcmp(op, "train") || !strcmp(op, "append")) {
        x = list_elt(payload, "x");
        y = list_elt(payload, "y");
        noise = list_elt(payload, "noise_var");
        if (!Rf_isMatrix(x) || TYPEOF(x) != REALSXP)
            Rf_error("x must be numeric matrix");
        n = INTEGER(Rf_getAttrib(x, R_DimSymbol))[0];
        d = INTEGER(Rf_getAttrib(x, R_DimSymbol))[1];
        {
            double* rows = (double*)R_alloc((size_t)n * d, sizeof(double));
            copy_rows(REAL(x), n, d, rows);
            if (!strcmp(op, "train"))
                status = gpr_bq_train_checked(q, rows, (size_t)n * d, REAL(y),
                                              Rf_xlength(y), REAL(noise),
                                              Rf_xlength(noise), n, d);
            else
                status = gpr_bq_append_checked(
                    q, rows, (size_t)n * d, REAL(y), Rf_xlength(y), REAL(noise),
                    Rf_xlength(noise), n, d,
                    Rf_asLogical(list_elt(payload, "refit")) == 1);
        }
        if (status) gpr_r_error(status);
        return ext;
    }
    if (!strcmp(op, "train_bounded")) {
        x = list_elt(payload, "x");
        y = list_elt(payload, "y");
        noise = list_elt(payload, "noise_var");
        lower = list_elt(payload, "lower");
        upper = list_elt(payload, "upper");
        if (!Rf_isMatrix(x) || TYPEOF(x) != REALSXP)
            Rf_error("x must be numeric matrix");
        if (TYPEOF(lower) != REALSXP || TYPEOF(upper) != REALSXP)
            Rf_error("lower and upper must be numeric");
        n = INTEGER(Rf_getAttrib(x, R_DimSymbol))[0];
        d = INTEGER(Rf_getAttrib(x, R_DimSymbol))[1];
        {
            double* rows = (double*)R_alloc((size_t)n * d, sizeof(double));
            copy_rows(REAL(x), n, d, rows);
            status = gpr_bq_train_bounded_checked(
                q, rows, (size_t)n * d, REAL(y), Rf_xlength(y), REAL(noise),
                Rf_xlength(noise), REAL(lower), Rf_xlength(lower), REAL(upper),
                Rf_xlength(upper), n, d);
        }
        if (status) gpr_r_error(status);
        return ext;
    }
    if (!strcmp(op, "lengthscales")) {
        n = gpr_bq_n_lengthscales(q);
        PROTECT(out = Rf_allocVector(REALSXP, n));
        status = gpr_bq_get_lengthscales_checked(q, REAL(out), n);
        if (status) gpr_r_error(status);
        UNPROTECT(1);
        return out;
    }
    if (!strcmp(op, "set_lengthscales")) {
        x = list_elt(payload, "values");
        status = gpr_bq_set_lengthscales_checked(q, REAL(x), Rf_xlength(x));
        if (status) gpr_r_error(status);
        return ext;
    }
    if (!strcmp(op, "magn_sigma2") || !strcmp(op, "extra_sigma2")) {
        double value = 0;
        status = !strcmp(op, "magn_sigma2")
                     ? gpr_bq_get_magn_sigma2(q, &value)
                     : gpr_bq_get_extra_sigma2(q, &value);
        if (status) gpr_r_error(status);
        return scalar_real(value);
    }
    if (!strcmp(op, "set_magn_sigma2") || !strcmp(op, "set_extra_sigma2")) {
        double value = require_double(list_elt(payload, "value"));
        status = !strcmp(op, "set_magn_sigma2")
                     ? gpr_bq_set_magn_sigma2(q, value)
                     : gpr_bq_set_extra_sigma2(q, value);
        if (status) gpr_r_error(status);
        return ext;
    }
    if (!strcmp(op, "fit_hyperparameters")) {
        gpr_bq_fit_report_t r;
        const char* names[] = {"objective",
                               "log_determinant",
                               "quadratic",
                               "signal_variance",
                               "noise_variance",
                               "n_lengthscales",
                               "optimizer_iterations",
                               "failed_trials",
                               "lengthscales"};
        SEXP values[9], lengthscales;
        n = gpr_bq_n_lengthscales(q);
        PROTECT(lengthscales = Rf_allocVector(REALSXP, n));
        status = gpr_bq_fit_hyperparameters_checked(
            q, require_int(list_elt(payload, "mode")), &r, REAL(lengthscales),
            n);
        if (status) gpr_r_error(status);
        PROTECT(values[0] = scalar_real(r.objective));
        PROTECT(values[1] = scalar_real(r.log_determinant));
        PROTECT(values[2] = scalar_real(r.quadratic));
        PROTECT(values[3] = scalar_real(r.signal_variance));
        PROTECT(values[4] = scalar_real(r.noise_variance));
        PROTECT(values[5] = scalar_int(r.n_lengthscales));
        PROTECT(values[6] = scalar_int(r.optimizer_iterations));
        PROTECT(values[7] = scalar_int(r.failed_trials));
        values[8] = lengthscales;
        PROTECT(out = named_list(names, values, 9));
        UNPROTECT(10);
        return out;
    }
    if (!strcmp(op, "predict")) {
        x = list_elt(payload, "x");
        n = INTEGER(Rf_getAttrib(x, R_DimSymbol))[0];
        d = INTEGER(Rf_getAttrib(x, R_DimSymbol))[1];
        {
            double* rows = (double*)R_alloc((size_t)n * d, sizeof(double));
            const char* names[] = {"mean", "variance"};
            copy_rows(REAL(x), n, d, rows);
            PROTECT(elts[0] = Rf_allocVector(REALSXP, n));
            PROTECT(elts[1] = Rf_allocVector(REALSXP, n));
            status = gpr_bq_predict_batch_checked(q, rows, (size_t)n * d,
                                                  REAL(elts[0]), n,
                                                  REAL(elts[1]), n, n, d);
            if (status) gpr_r_error(status);
            PROTECT(out = named_list(names, elts, 2));
            UNPROTECT(3);
            return out;
        }
    }
    lower = list_elt(payload, "lower");
    upper = list_elt(payload, "upper");
    d = Rf_length(lower);
    if (!strcmp(op, "kernel_double_integral")) {
        double value;
        status = gpr_bq_kernel_double_integral_checked(
            q, REAL(lower), d, REAL(upper), Rf_length(upper), d, &value);
        if (status) gpr_r_error(status);
        return scalar_real(value);
    }
    if (!strcmp(op, "set_basis")) {
        status = gpr_bq_set_basis(q, INTEGER(list_elt(payload, "basis"))[0]);
        if (status) gpr_r_error(status);
        return scalar_real(0);
    }
    if (!strcmp(op, "get_basis")) {
        int basis = 0;
        status = gpr_bq_get_basis(q, &basis);
        if (status) gpr_r_error(status);
        return scalar_real(basis);
    }
    if (!strcmp(op, "integrate_measure") ||
        !strcmp(op, "integrate_uncertainty")) {
        SEXP kind_sexp = list_elt(payload, "kind");
        SEXP mean_sexp = list_elt(payload, "mean");
        SEXP cov_sexp = list_elt(payload, "covariance");
        const int kind = INTEGER(kind_sexp)[0];
        const int dims =
            kind == GPR_BQ_MEASURE_GAUSSIAN ? Rf_length(mean_sexp) : d;
        if (!strcmp(op, "integrate_measure")) {
            double integral = 0, variance = 0, mass = 0;
            const char* names[] = {"mean", "variance", "measure_mass"};
            status = gpr_bq_integrate_measure_checked(
                q, kind, REAL(lower), Rf_length(lower), REAL(upper),
                Rf_length(upper), REAL(mean_sexp), Rf_length(mean_sexp),
                REAL(cov_sexp), Rf_length(cov_sexp), dims, &integral, &variance,
                &mass);
            if (status) gpr_r_error(status);
            PROTECT(elts[0] = scalar_real(integral));
            PROTECT(elts[1] = scalar_real(variance));
            PROTECT(elts[2] = scalar_real(mass));
            PROTECT(out = named_list(names, elts, 3));
            UNPROTECT(4);
            return out;
        }
        gpr_bq_uncertainty_t report;
        status = gpr_bq_integrate_uncertainty_checked(
            q, kind, REAL(lower), Rf_length(lower), REAL(upper),
            Rf_length(upper), REAL(mean_sexp), Rf_length(mean_sexp),
            REAL(cov_sexp), Rf_length(cov_sexp), dims, &report);
        if (status) gpr_r_error(status);
        {
            const char* names[] = {"mean",
                                   "variance",
                                   "gp_variance",
                                   "observation_noise_variance",
                                   "hyperparameter_variance",
                                   "numerical_abs_tolerance",
                                   "loo_predictive_scale",
                                   "variance_model",
                                   "measure_mass",
                                   "quadrature_models"};
            double numbers[] = {report.mean,
                                report.variance,
                                report.gp_variance,
                                report.observation_noise_variance,
                                report.hyperparameter_variance,
                                report.numerical_abs_tolerance,
                                report.loo_predictive_scale,
                                report.variance_model,
                                report.measure_mass,
                                (double)report.quadrature_models};
            SEXP values[10];
            for (int i = 0; i < 10; ++i)
                PROTECT(values[i] = scalar_real(numbers[i]));
            PROTECT(out = named_list(names, values, 10));
            UNPROTECT(11);
            return out;
        }
    }
    if (!strcmp(op, "integrate")) {
        double mean, variance;
        const char* names[] = {"mean", "variance"};
        status =
            gpr_bq_integrate_checked(q, REAL(lower), d, REAL(upper),
                                     Rf_length(upper), d, &mean, &variance);
        if (status) gpr_r_error(status);
        PROTECT(elts[0] = scalar_real(mean));
        PROTECT(elts[1] = scalar_real(variance));
        PROTECT(out = named_list(names, elts, 2));
        UNPROTECT(3);
        return out;
    }
    if (!strcmp(op, "integrate_report")) {
        gpr_bq_integral_report_t r;
        status = gpr_bq_integrate_report_checked(q, REAL(lower), d, REAL(upper),
                                                 Rf_length(upper), d, &r);
        if (status) gpr_r_error(status);
        /* Named fields guarantee the complete decomposition is visible. */
        {
            const char* names[] = {"mean",
                                   "variance",
                                   "std_dev",
                                   "prior_integral_variance",
                                   "explained_variance",
                                   "mean_shift_variance",
                                   "aleatoric_variance",
                                   "epistemic_variance",
                                   "hyperparameter_variance",
                                   "loo_calibration_scale",
                                   "tp_variance_scale",
                                   "condition_number",
                                   "effective_nugget",
                                   "quadrature_models"};
            double v[] = {r.mean,
                          r.variance,
                          r.std_dev,
                          r.prior_integral_variance,
                          r.explained_variance,
                          r.mean_shift_variance,
                          r.aleatoric_variance,
                          r.epistemic_variance,
                          r.hyperparameter_variance,
                          r.loo_calibration_scale,
                          r.tp_variance_scale,
                          r.condition_number,
                          r.effective_nugget,
                          (double)r.quadrature_models};
            SEXP values[14];
            int i;
            for (i = 0; i < 14; i++)
                PROTECT(values[i] = scalar_real(v[i]));
            PROTECT(out = named_list(names, values, 14));
            UNPROTECT(15);
            return out;
        }
    }
    if (!strcmp(op, "kernel_mean")) {
        x = list_elt(payload, "x");
        n = INTEGER(Rf_getAttrib(x, R_DimSymbol))[0];
        {
            double* rows = (double*)R_alloc((size_t)n * d, sizeof(double));
            copy_rows(REAL(x), n, d, rows);
            PROTECT(out = Rf_allocVector(REALSXP, n));
            status = gpr_bq_kernel_mean_checked(
                q, REAL(lower), d, REAL(upper), Rf_length(upper), rows,
                (size_t)n * d, n, d, REAL(out), n);
            if (status) gpr_r_error(status);
            UNPROTECT(1);
            return out;
        }
    }
    if (!strcmp(op, "calibrate_loo")) {
        gpr_calibration_report_t r;
        status = gpr_bq_calibrate_loo_checked(
            q, require_double(list_elt(payload, "nominal_probability")), &r);
        if (status) gpr_r_error(status);
        return bq_calibration(&r);
    }
    if (!strcmp(op, "calibrate_loo_scores")) {
        gpr_bq_loo_report_t r;
        const char* names[] = {"report", "z_scores"};
        SEXP summary;
        n = gpr_bq_n_observations(q);
        PROTECT(out = Rf_allocVector(REALSXP, n));
        status = gpr_bq_calibrate_loo_scores_checked(
            q, require_double(list_elt(payload, "nominal_probability")), &r,
            REAL(out), n);
        if (status) gpr_r_error(status);
        if ((size_t)n != r.z_score_count)
            Rf_error("BQ LOO score count changed during calibration");
        PROTECT(summary = bq_calibration(&r.summary));
        elts[0] = summary;
        elts[1] = out;
        PROTECT(x = named_list(names, elts, 2));
        UNPROTECT(3);
        return x;
    }
    /* Cumulative and acquisition operations share matrix-shaped payloads. */
    if (!strcmp(op, "integrate_cumulative") ||
        !strcmp(op, "sample_cumulative")) {
        x = list_elt(payload, "upper_limits");
        n = INTEGER(Rf_getAttrib(x, R_DimSymbol))[0];
        d = INTEGER(Rf_getAttrib(x, R_DimSymbol))[1];
        {
            double* rows = (double*)R_alloc((size_t)n * d, sizeof(double));
            copy_rows(REAL(x), n, d, rows);
            if (!strcmp(op, "integrate_cumulative")) {
                const char* names[] = {"mean", "covariance"};
                PROTECT(elts[0] = Rf_allocVector(REALSXP, n));
                PROTECT(elts[1] = Rf_allocMatrix(REALSXP, n, n));
                status = gpr_bq_integrate_cumulative_checked(
                    q, REAL(lower), Rf_length(lower), rows, (size_t)n * d, n, d,
                    REAL(elts[0]), n, REAL(elts[1]), (size_t)n * n);
                if (status) gpr_r_error(status);
                PROTECT(out = named_list(names, elts, 2));
                UNPROTECT(3);
                return out;
            } else {
                int draws = require_int(list_elt(payload, "n_draws"));
                double* buf;
                PROTECT(out = Rf_allocMatrix(REALSXP, draws, n));
                buf = (double*)R_alloc((size_t)n * draws, sizeof(double));
                status = gpr_bq_sample_cumulative_checked(
                    q, REAL(lower), Rf_length(lower), rows, (size_t)n * d, n, d,
                    draws, (uint64_t)Rf_asReal(list_elt(payload, "seed")), buf,
                    (size_t)n * draws);
                if (status) gpr_r_error(status);
                for (int draw = 0; draw < draws; ++draw)
                    for (int limit = 0; limit < n; ++limit)
                        REAL(out)[draw + draws * limit] = buf[draw * n + limit];
                UNPROTECT(1);
                return out;
            }
        }
    }
    if (!strcmp(op, "candidate_variance_reduction") ||
        !strcmp(op, "select_batch_candidates")) {
        x = list_elt(payload, "candidates");
        noise = list_elt(payload, "noise_var");
        n = INTEGER(Rf_getAttrib(x, R_DimSymbol))[0];
        d = INTEGER(Rf_getAttrib(x, R_DimSymbol))[1];
        {
            double* rows = (double*)R_alloc((size_t)n * d, sizeof(double));
            const double* noise_values =
                noise == R_NilValue ? NULL : REAL(noise);
            const R_xlen_t noise_length =
                noise == R_NilValue ? 0 : Rf_xlength(noise);
            copy_rows(REAL(x), n, d, rows);
            if (!strcmp(op, "candidate_variance_reduction")) {
                PROTECT(out = Rf_allocVector(REALSXP, n));
                status = gpr_bq_candidate_variance_reduction_checked(
                    q, REAL(lower), Rf_length(lower), REAL(upper),
                    Rf_length(upper), rows, (size_t)n * d, noise_values,
                    noise_length, n, d, REAL(out), n);
                if (status) gpr_r_error(status);
                UNPROTECT(1);
                return out;
            } else {
                int batch = require_int(list_elt(payload, "batch_size"));
                const char* names[] = {"indices", "reductions"};
                PROTECT(elts[0] = Rf_allocVector(INTSXP, batch));
                PROTECT(elts[1] = Rf_allocVector(REALSXP, batch));
                status = gpr_bq_select_batch_candidates_checked(
                    q, REAL(lower), Rf_length(lower), REAL(upper),
                    Rf_length(upper), rows, (size_t)n * d, noise_values,
                    noise_length, n, d, batch, INTEGER(elts[0]), batch,
                    REAL(elts[1]), batch);
                if (status) gpr_r_error(status);
                PROTECT(out = named_list(names, elts, 2));
                UNPROTECT(3);
                return out;
            }
        }
    }
    Rf_error("unknown Bayesian quadrature operation '%s'", op);
}

/* ---- Free-energy surrogate (ABI 1.23) ---------------------------------- */

static gpr_fes_t as_fes(SEXP ext)
{
    if (TYPEOF(ext) != EXTPTRSXP ||
        R_ExternalPtrTag(ext) != Rf_install("gpr_fes") ||
        R_ExternalPtrAddr(ext) == NULL)
        Rf_error("expected a live gpr_fes handle");
    return (gpr_fes_t)R_ExternalPtrAddr(ext);
}

static void fes_finalizer(SEXP ext)
{
    gpr_fes_t p =
        TYPEOF(ext) == EXTPTRSXP ? (gpr_fes_t)R_ExternalPtrAddr(ext) : NULL;
    if (p) {
        gpr_fes_destroy(p);
        R_ClearExternalPtr(ext);
    }
}

#define FES_INT(target, list, name)                   \
    do {                                              \
        SEXP v = list_elt(list, name);                \
        if (v != R_NilValue) target = require_int(v); \
    } while (0)
#define FES_DBL(target, list, name)                      \
    do {                                                 \
        SEXP v = list_elt(list, name);                   \
        if (v != R_NilValue) target = require_double(v); \
    } while (0)

static void fes_model_config_update(gpr_model_config_t* c, SEXP x)
{
    FES_DBL(c->sigma2, x, "sigma2");
    FES_DBL(c->jitter_sigma2, x, "jitter_sigma2");
    FES_DBL(c->magn_sigma2, x, "magn_sigma2");
    FES_DBL(c->const_sigma2, x, "const_sigma2");
    FES_DBL(c->prior_mu, x, "prior_mu");
    FES_DBL(c->prior_nu, x, "prior_nu");
    FES_DBL(c->prior_s2, x, "prior_s2");
    {
        SEXP v = list_elt(x, "optim_alg");
        if (v != R_NilValue) c->optim_alg = (gpridge_alg_t)require_int(v);
    }
    FES_INT(c->max_iter, x, "max_iter");
    FES_DBL(c->tol_func, x, "tol_func");
    FES_DBL(c->tol_sol, x, "tol_sol");
    FES_INT(c->report_level, x, "report_level");
    FES_DBL(c->tp_hyperprior_a, x, "tp_hyperprior_a");
    FES_DBL(c->tp_hyperprior_b, x, "tp_hyperprior_b");
    FES_INT(c->use_zbl_prior_mean, x, "use_zbl_prior_mean");
    FES_INT(c->use_ff_prior_mean, x, "use_ff_prior_mean");
}

static SEXP gpridge_fes_config_defaults(void)
{
    gpr_fes_config_t c;
    const char* names[] = {"struct_size", "kernel", "ard"};
    SEXP e[3], out;
    int status = gpr_fes_config_init(&c, sizeof c);
    if (status) gpr_r_error(status);
    PROTECT(e[0] = scalar_real((double)c.struct_size));
    PROTECT(e[1] = scalar_int((int)c.kernel));
    PROTECT(e[2] = scalar_int(c.ard));
    PROTECT(out = named_list(names, e, 3));
    UNPROTECT(4);
    return out;
}

static void fes_rate_config_update(gpr_fes_rate_config_t* c, SEXP x)
{
    SEXP seed = list_elt(x, "seed");
    FES_INT(c->posterior_samples, x, "posterior_samples");
    if (seed != R_NilValue) {
        double v = require_double(seed);
        if (v < 0 || v > 9007199254740992.0 || v != floor(v))
            Rf_error("seed must be an integer in [0, 2^53]");
        c->seed = (uint64_t)v;
    }
    FES_DBL(c->beta, x, "beta");
    FES_DBL(c->credible_mass, x, "credible_mass");
    FES_DBL(c->saddle_tolerance, x, "saddle_tolerance");
}

static SEXP gpridge_fes_rate_config_defaults(void)
{
    gpr_fes_rate_config_t c;
    const char* names[] = {"struct_size",   "posterior_samples", "seed", "beta",
                           "credible_mass", "saddle_tolerance"};
    SEXP e[6], out;
    int status = gpr_fes_rate_config_init(&c, sizeof c);
    if (status) gpr_r_error(status);
    PROTECT(e[0] = scalar_real((double)c.struct_size));
    PROTECT(e[1] = scalar_int(c.posterior_samples));
    PROTECT(e[2] = scalar_real((double)c.seed));
    PROTECT(e[3] = scalar_real(c.beta));
    PROTECT(e[4] = scalar_real(c.credible_mass));
    PROTECT(e[5] = scalar_real(c.saddle_tolerance));
    PROTECT(out = named_list(names, e, 6));
    UNPROTECT(7);
    return out;
}

#undef FES_INT
#undef FES_DBL

static SEXP gpridge_fes_create(SEXP dimension, SEXP model, SEXP config,
                               SEXP grad_noise_var)
{
    gpr_model_config_t m = gpr_model_config_defaults();
    gpr_fes_config_t c;
    gpr_fes_t p;
    SEXP ext, klass, v;
    const double* noise = NULL;
    size_t noise_len = 0;
    int status = gpr_fes_config_init(&c, sizeof c);
    if (status) gpr_r_error(status);
    fes_model_config_update(&m, model);
    if ((v = list_elt(config, "kernel")) != R_NilValue)
        c.kernel = (gpr_bq_kernel_t)require_int(v);
    if ((v = list_elt(config, "ard")) != R_NilValue) c.ard = require_int(v);
    if (grad_noise_var != R_NilValue) {
        if (TYPEOF(grad_noise_var) != REALSXP)
            Rf_error("grad_noise_var must be numeric");
        noise = REAL(grad_noise_var);
        noise_len = (size_t)Rf_length(grad_noise_var);
    }
    p = gpr_fes_create(require_int(dimension), &m, &c, noise, noise_len);
    if (!p) gpr_r_error(gpr_last_status());
    PROTECT(ext = R_MakeExternalPtr(p, Rf_install("gpr_fes"), R_NilValue));
    R_RegisterCFinalizerEx(ext, fes_finalizer, TRUE);
    PROTECT(klass = Rf_mkString("gpr_fes"));
    Rf_setAttrib(ext, R_ClassSymbol, klass);
    UNPROTECT(2);
    return ext;
}

static SEXP gpridge_fes_dimension(SEXP ext)
{
    return scalar_int(gpr_fes_dimension(as_fes(ext)));
}

static SEXP gpridge_fes_n_observations(SEXP ext)
{
    return scalar_int(gpr_fes_n_observations(as_fes(ext)));
}

static SEXP gpridge_fes_noise_from_weights(SEXP weights, SEXP reference,
                                           SEXP min_relative)
{
    SEXP out;
    int status, n;
    if (TYPEOF(weights) != REALSXP) Rf_error("weights must be numeric");
    n = Rf_length(weights);
    PROTECT(out = Rf_allocVector(REALSXP, n));
    status = gpr_fes_noise_from_weights_checked(
        REAL(weights), (size_t)n, Rf_asReal(reference), Rf_asReal(min_relative),
        REAL(out), (size_t)n, n);
    if (status) gpr_r_error(status);
    UNPROTECT(1);
    return out;
}

static double* fes_rows(SEXP x, const char* what, int* n, int* d)
{
    double* rows;
    if (!Rf_isMatrix(x) || TYPEOF(x) != REALSXP)
        Rf_error("%s must be a numeric matrix", what);
    *n = Rf_nrows(x);
    *d = Rf_ncols(x);
    rows = (double*)R_alloc((size_t)*n * (size_t)*d, sizeof(double));
    copy_rows(REAL(x), *n, *d, rows);
    return rows;
}

static SEXP gpridge_fes_train(SEXP ext, SEXP s, SEXP F, SEXP F_noise_var,
                              SEXP grad_F, SEXP grad_noise_var,
                              SEXP grad_present)
{
    gpr_fes_t fes = as_fes(ext);
    int n, d, gn, gd, i, status;
    double* points = fes_rows(s, "s", &n, &d);
    const double *noise = NULL, *grad = NULL, *grad_noise = NULL;
    uint8_t* flags = NULL;
    size_t noise_len = 0, grad_len = 0, grad_noise_len = 0, flags_len = 0;
    if (TYPEOF(F) != REALSXP) Rf_error("F must be numeric");
    if (F_noise_var != R_NilValue) {
        if (TYPEOF(F_noise_var) != REALSXP)
            Rf_error("F_noise_var must be numeric");
        noise = REAL(F_noise_var);
        noise_len = (size_t)Rf_length(F_noise_var);
    }
    if (grad_F != R_NilValue) {
        grad = fes_rows(grad_F, "grad_F", &gn, &gd);
        if (gn != n || gd != d)
            Rf_error("grad_F must be a %d x %d matrix like s, not %d x %d", n,
                     d, gn, gd);
        grad_len = (size_t)gn * (size_t)gd;
    }
    if (grad_noise_var != R_NilValue) {
        grad_noise = fes_rows(grad_noise_var, "grad_noise_var", &gn, &gd);
        if (gn != n || gd != d)
            Rf_error(
                "grad_noise_var must be a %d x %d matrix like s, not %d x %d",
                n, d, gn, gd);
        grad_noise_len = (size_t)gn * (size_t)gd;
    }
    if (grad_present != R_NilValue) {
        if (TYPEOF(grad_present) != LGLSXP)
            Rf_error("grad_present must be logical");
        if (Rf_length(grad_present) != n)
            Rf_error("grad_present must hold one flag per row of s");
        flags_len = (size_t)Rf_length(grad_present);
        flags = (uint8_t*)R_alloc(flags_len > 0 ? flags_len : 1, 1);
        for (i = 0; i < (int)flags_len; ++i) {
            if (LOGICAL(grad_present)[i] == NA_LOGICAL)
                Rf_error("grad_present must not contain NA");
            flags[i] = LOGICAL(grad_present)[i] ? 1 : 0;
        }
    }
    status = gpr_fes_train_checked(fes, points, (size_t)n * (size_t)d, REAL(F),
                                   (size_t)Rf_length(F), noise, noise_len, grad,
                                   grad_len, grad_noise, grad_noise_len, flags,
                                   flags_len, n, d);
    if (status) gpr_r_error(status);
    return ext;
}

static SEXP gpridge_fes_predict(SEXP ext, SEXP s, SEXP gradient, SEXP variance)
{
    gpr_fes_t fes = as_fes(ext);
    int n, d, i, j, status;
    const int want_grad = Rf_asLogical(gradient) == 1;
    const int want_var = Rf_asLogical(variance) == 1;
    double* points = fes_rows(s, "s", &n, &d);
    double* grad_rows = NULL;
    const char* names[] = {"mean", "gradient", "variance"};
    SEXP e[3], out;
    PROTECT(e[0] = Rf_allocVector(REALSXP, n));
    PROTECT(e[1] = want_grad ? Rf_allocMatrix(REALSXP, n, d) : R_NilValue);
    PROTECT(e[2] = want_var ? Rf_allocVector(REALSXP, n) : R_NilValue);
    if (want_grad)
        grad_rows = (double*)R_alloc((size_t)n * (size_t)d, sizeof(double));
    status = gpr_fes_predict_batch_checked(
        fes, points, (size_t)n * (size_t)d, REAL(e[0]), (size_t)n, grad_rows,
        want_grad ? (size_t)n * (size_t)d : 0, want_var ? REAL(e[2]) : NULL,
        want_var ? (size_t)n : 0, n, d);
    if (status) gpr_r_error(status);
    if (want_grad)
        for (i = 0; i < n; ++i)
            for (j = 0; j < d; ++j)
                REAL(e[1])[i + j * n] = grad_rows[i * d + j];
    PROTECT(out = named_list(names, e, 3));
    UNPROTECT(4);
    return out;
}

static SEXP gpridge_fes_rate_path(SEXP ext, SEXP path, SEXP reactant,
                                  SEXP product, SEXP diffusion, SEXP config)
{
    gpr_fes_t fes = as_fes(ext);
    gpr_fes_rate_config_t c;
    gpr_fes_rate_report_t r;
    int n, d, status;
    double* rows = fes_rows(path, "path", &n, &d);
    const char* names[] = {
        "barrier_mean",        "barrier_std",       "barrier_lower",
        "barrier_upper",       "prefactor_mean",    "prefactor_std",
        "rate_mean",           "rate_std",          "rate_lower",
        "rate_upper",          "samples_requested", "samples_accepted",
        "saddle_gradient_norm"};
    SEXP e[13], out;
    if (TYPEOF(diffusion) != REALSXP) Rf_error("diffusion must be numeric");
    status = gpr_fes_rate_config_init(&c, sizeof c);
    if (status) gpr_r_error(status);
    fes_rate_config_update(&c, config);
    memset(&r, 0, sizeof r);
    r.struct_size = sizeof r;
    status = gpr_fes_rate_path_checked(
        fes, rows, (size_t)n * (size_t)d, n, d, require_int(reactant) - 1,
        require_int(product) - 1, REAL(diffusion), (size_t)Rf_length(diffusion),
        &c, &r);
    if (status) gpr_r_error(status);
    PROTECT(e[0] = scalar_real(r.barrier_mean));
    PROTECT(e[1] = scalar_real(r.barrier_std));
    PROTECT(e[2] = scalar_real(r.barrier_lower));
    PROTECT(e[3] = scalar_real(r.barrier_upper));
    PROTECT(e[4] = scalar_real(r.prefactor_mean));
    PROTECT(e[5] = scalar_real(r.prefactor_std));
    PROTECT(e[6] = scalar_real(r.rate_mean));
    PROTECT(e[7] = scalar_real(r.rate_std));
    PROTECT(e[8] = scalar_real(r.rate_lower));
    PROTECT(e[9] = scalar_real(r.rate_upper));
    PROTECT(e[10] = scalar_int(r.samples_requested));
    PROTECT(e[11] = scalar_int(r.samples_accepted));
    PROTECT(e[12] = scalar_real(r.saddle_gradient_norm));
    PROTECT(out = named_list(names, e, 13));
    UNPROTECT(14);
    return out;
}

/* -- Scalar surrogate and parameter search (ABI 1.26) ------------------- */

static gpr_sgp_t as_sgp(SEXP ext)
{
    if (TYPEOF(ext) != EXTPTRSXP ||
        R_ExternalPtrTag(ext) != Rf_install("gpr_sgp") ||
        R_ExternalPtrAddr(ext) == NULL)
        Rf_error("expected a live gpr_sgp handle");
    return (gpr_sgp_t)R_ExternalPtrAddr(ext);
}

static void sgp_finalizer(SEXP ext)
{
    gpr_sgp_t p =
        TYPEOF(ext) == EXTPTRSXP ? (gpr_sgp_t)R_ExternalPtrAddr(ext) : NULL;
    if (p) {
        gpr_sgp_destroy(p);
        R_ClearExternalPtr(ext);
    }
}

static gpr_psearch_t as_psearch(SEXP ext)
{
    if (TYPEOF(ext) != EXTPTRSXP ||
        R_ExternalPtrTag(ext) != Rf_install("gpr_psearch") ||
        R_ExternalPtrAddr(ext) == NULL)
        Rf_error("expected a live gpr_psearch handle");
    return (gpr_psearch_t)R_ExternalPtrAddr(ext);
}

static void psearch_finalizer(SEXP ext)
{
    gpr_psearch_t p =
        TYPEOF(ext) == EXTPTRSXP ? (gpr_psearch_t)R_ExternalPtrAddr(ext) : NULL;
    if (p) {
        gpr_psearch_destroy(p);
        R_ClearExternalPtr(ext);
    }
}

/* NULL, or a numeric vector whose data and length are returned. */
static const double* optional_reals(SEXP x, const char* what, size_t* len)
{
    *len = 0;
    if (x == R_NilValue) return NULL;
    if (TYPEOF(x) != REALSXP) Rf_error("%s must be numeric", what);
    *len = (size_t)Rf_length(x);
    return REAL(x);
}

static SEXP gpridge_sgp_create(SEXP dimension, SEXP kernel)
{
    SEXP ext, klass;
    gpr_sgp_t p = gpr_sgp_create(require_int(dimension), require_int(kernel));
    if (!p) gpr_r_error(gpr_last_status());
    PROTECT(ext = R_MakeExternalPtr(p, Rf_install("gpr_sgp"), R_NilValue));
    R_RegisterCFinalizerEx(ext, sgp_finalizer, TRUE);
    PROTECT(klass = Rf_mkString("gpr_sgp"));
    Rf_setAttrib(ext, R_ClassSymbol, klass);
    UNPROTECT(2);
    return ext;
}

static SEXP gpridge_sgp_n_observations(SEXP ext)
{
    return scalar_int(gpr_sgp_n_observations(as_sgp(ext)));
}

static SEXP gpridge_sgp_set_kernel(SEXP ext, SEXP kernel)
{
    int status = gpr_sgp_set_kernel(as_sgp(ext), require_int(kernel));
    if (status) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_sgp_set_mean_basis(SEXP ext, SEXP basis)
{
    int status = gpr_sgp_set_mean_basis(as_sgp(ext), require_int(basis));
    if (status) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_sgp_set_hyperparameters(SEXP ext, SEXP length_scales,
                                            SEXP signal_variance,
                                            SEXP noise_variance)
{
    int status;
    if (TYPEOF(length_scales) != REALSXP)
        Rf_error("length_scales must be numeric");
    status = gpr_sgp_set_hyperparameters_checked(
        as_sgp(ext), REAL(length_scales), (size_t)Rf_length(length_scales),
        require_double(signal_variance), require_double(noise_variance));
    if (status) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_sgp_hyperparameters(SEXP ext, SEXP dimension)
{
    const char* names[] = {"length_scales", "signal_variance",
                           "noise_variance"};
    SEXP e[3], out;
    double signal = 0.0, noise = 0.0;
    int status;
    const int d = require_int(dimension);
    PROTECT(e[0] = Rf_allocVector(REALSXP, d));
    status = gpr_sgp_get_hyperparameters_checked(as_sgp(ext), REAL(e[0]),
                                                 (size_t)d, &signal, &noise);
    if (status) gpr_r_error(status);
    PROTECT(e[1] = scalar_real(signal));
    PROTECT(e[2] = scalar_real(noise));
    PROTECT(out = named_list(names, e, 3));
    UNPROTECT(4);
    return out;
}

static SEXP gpridge_sgp_observe(SEXP ext, SEXP x, SEXP y, SEXP noise_var)
{
    gpr_sgp_t sgp = as_sgp(ext);
    int n, d, status;
    size_t noise_len;
    double* points = fes_rows(x, "x", &n, &d);
    const double* noise = optional_reals(noise_var, "noise_var", &noise_len);
    if (TYPEOF(y) != REALSXP) Rf_error("y must be numeric");
    status =
        gpr_sgp_observe_checked(sgp, points, (size_t)n * (size_t)d, REAL(y),
                                (size_t)Rf_length(y), noise, noise_len, n, d);
    if (status) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_sgp_fit(SEXP ext, SEXP optimize, SEXP n_starts)
{
    double likelihood = 0.0;
    int status = gpr_sgp_fit_checked(as_sgp(ext), Rf_asLogical(optimize) == 1,
                                     require_int(n_starts), &likelihood);
    if (status) gpr_r_error(status);
    return scalar_real(likelihood);
}

static SEXP gpridge_sgp_predict(SEXP ext, SEXP x, SEXP query_noise_var)
{
    gpr_sgp_t sgp = as_sgp(ext);
    int n, d, status;
    double* points = fes_rows(x, "x", &n, &d);
    const char* names[] = {"mean", "std"};
    SEXP e[2], out;
    PROTECT(e[0] = Rf_allocVector(REALSXP, n));
    PROTECT(e[1] = Rf_allocVector(REALSXP, n));
    status =
        gpr_sgp_predict_checked(sgp, points, (size_t)n * (size_t)d, n, d,
                                require_double(query_noise_var), REAL(e[0]),
                                (size_t)n, REAL(e[1]), (size_t)n);
    if (status) gpr_r_error(status);
    PROTECT(out = named_list(names, e, 2));
    UNPROTECT(3);
    return out;
}

static SEXP gpridge_sgp_noise_reduction(SEXP ext, SEXP query, SEXP reductions)
{
    gpr_sgp_t sgp = as_sgp(ext);
    int n_obs, status;
    SEXP gains;
    if (TYPEOF(query) != REALSXP) Rf_error("query must be numeric");
    if (TYPEOF(reductions) != REALSXP) Rf_error("reductions must be numeric");
    n_obs = Rf_length(reductions);
    PROTECT(gains = Rf_allocVector(REALSXP, n_obs));
    status = gpr_sgp_noise_reduction_checked(
        sgp, REAL(query), (size_t)Rf_length(query), REAL(reductions),
        (size_t)n_obs, REAL(gains), (size_t)n_obs);
    if (status) gpr_r_error(status);
    UNPROTECT(1);
    return gains;
}

static gpr_hgp_t as_hgp(SEXP ext)
{
    if (TYPEOF(ext) != EXTPTRSXP ||
        R_ExternalPtrTag(ext) != Rf_install("gpr_hgp") ||
        R_ExternalPtrAddr(ext) == NULL)
        Rf_error("expected a live gpr_hgp handle");
    return (gpr_hgp_t)R_ExternalPtrAddr(ext);
}

static void hgp_finalizer(SEXP ext)
{
    gpr_hgp_t p =
        TYPEOF(ext) == EXTPTRSXP ? (gpr_hgp_t)R_ExternalPtrAddr(ext) : NULL;
    if (p) {
        gpr_hgp_destroy(p);
        R_ClearExternalPtr(ext);
    }
}

static SEXP gpridge_hgp_create(SEXP atom_types)
{
    SEXP ext, klass;
    gpr_hgp_t p;
    if (TYPEOF(atom_types) != INTSXP) Rf_error("atom_types must be integer");
    p = gpr_hgp_create(INTEGER(atom_types), (size_t)Rf_length(atom_types));
    if (!p) gpr_r_error(gpr_last_status());
    PROTECT(ext = R_MakeExternalPtr(p, Rf_install("gpr_hgp"), R_NilValue));
    R_RegisterCFinalizerEx(ext, hgp_finalizer, TRUE);
    PROTECT(klass = Rf_mkString("gpr_hgp"));
    Rf_setAttrib(ext, R_ClassSymbol, klass);
    UNPROTECT(2);
    return ext;
}

static SEXP gpridge_hgp_n_observations(SEXP ext)
{
    return scalar_int(gpr_hgp_n_observations(as_hgp(ext)));
}

static SEXP gpridge_hgp_hyperparameters(SEXP ext)
{
    gpr_hgp_t hgp = as_hgp(ext);
    const char* names[] = {"length_scales", "signal_variance"};
    SEXP e[2], out;
    int count = 0;
    double signal = 0.0;
    int status =
        gpr_hgp_get_hyperparameters_checked(hgp, NULL, 0, &count, &signal);
    if (status) gpr_r_error(status);
    PROTECT(e[0] = Rf_allocVector(REALSXP, count));
    PROTECT(e[1] = scalar_real(signal));
    status = gpr_hgp_get_hyperparameters_checked(hgp, REAL(e[0]), (size_t)count,
                                                 NULL, NULL);
    if (status) gpr_r_error(status);
    PROTECT(out = named_list(names, e, 2));
    UNPROTECT(3);
    return out;
}

static SEXP gpridge_hgp_observe(SEXP ext, SEXP positions, SEXP energies,
                                SEXP gradients, SEXP hessians, SEXP noise)
{
    gpr_hgp_t hgp = as_hgp(ext);
    int n, d, gn, gd, status;
    size_t hessian_len;
    double* x = fes_rows(positions, "positions", &n, &d);
    double* g = fes_rows(gradients, "gradients", &gn, &gd);
    const double* h = optional_reals(hessians, "hessians", &hessian_len);
    if (TYPEOF(energies) != REALSXP) Rf_error("energies must be numeric");
    if (TYPEOF(noise) != REALSXP || Rf_length(noise) != 3)
        Rf_error("noise must hold three numbers");
    if (gn != n || gd != d) Rf_error("gradients must match positions");
    status = gpr_hgp_observe_checked(
        hgp, x, (size_t)n * (size_t)d, REAL(energies),
        (size_t)Rf_length(energies), g, (size_t)gn * (size_t)gd, h, hessian_len,
        n, d, REAL(noise)[0], REAL(noise)[1], REAL(noise)[2]);
    if (status) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_hgp_fit(SEXP ext, SEXP optimize)
{
    double likelihood = 0.0;
    int status = gpr_hgp_fit_checked(as_hgp(ext), Rf_asLogical(optimize) == 1,
                                     &likelihood);
    if (status) gpr_r_error(status);
    return scalar_real(likelihood);
}

static SEXP gpridge_hgp_predict(SEXP ext, SEXP positions)
{
    gpr_hgp_t hgp = as_hgp(ext);
    int n, d, status;
    double* x = fes_rows(positions, "positions", &n, &d);
    const char* names[] = {"energy", "gradient", "hessian", "std"};
    const size_t grid = (size_t)n * (size_t)d;
    SEXP e[4], out;
    PROTECT(e[0] = Rf_allocVector(REALSXP, n));
    PROTECT(e[1] = Rf_allocVector(REALSXP, (R_xlen_t)grid));
    PROTECT(e[2] = Rf_allocVector(REALSXP, (R_xlen_t)(grid * (size_t)d)));
    PROTECT(e[3] = Rf_allocVector(REALSXP, n));
    status = gpr_hgp_predict_checked(hgp, x, grid, n, d, REAL(e[0]), (size_t)n,
                                     REAL(e[1]), grid, REAL(e[2]),
                                     grid * (size_t)d, REAL(e[3]), (size_t)n);
    if (status) gpr_r_error(status);
    PROTECT(out = named_list(names, e, 4));
    UNPROTECT(5);
    return out;
}

static SEXP gpridge_psearch_create(SEXP lower, SEXP upper, SEXP axis_kind,
                                   SEXP kernel, SEXP noisy)
{
    SEXP ext, klass;
    gpr_psearch_t p;
    const int* kinds = NULL;
    size_t kinds_len = 0;
    if (TYPEOF(lower) != REALSXP || TYPEOF(upper) != REALSXP)
        Rf_error("lower and upper must be numeric");
    if (axis_kind != R_NilValue) {
        if (TYPEOF(axis_kind) != INTSXP) Rf_error("axis_kind must be integer");
        kinds = INTEGER(axis_kind);
        kinds_len = (size_t)Rf_length(axis_kind);
    }
    p = gpr_psearch_create(REAL(lower), (size_t)Rf_length(lower), REAL(upper),
                           (size_t)Rf_length(upper), kinds, kinds_len,
                           Rf_length(lower), require_int(kernel),
                           Rf_asLogical(noisy) == 1);
    if (!p) gpr_r_error(gpr_last_status());
    PROTECT(ext = R_MakeExternalPtr(p, Rf_install("gpr_psearch"), R_NilValue));
    R_RegisterCFinalizerEx(ext, psearch_finalizer, TRUE);
    PROTECT(klass = Rf_mkString("gpr_psearch"));
    Rf_setAttrib(ext, R_ClassSymbol, klass);
    UNPROTECT(2);
    return ext;
}

static SEXP gpridge_psearch_set_allowed_values(SEXP ext, SEXP axis, SEXP values,
                                               SEXP categorical)
{
    int status;
    if (TYPEOF(values) != REALSXP) Rf_error("values must be numeric");
    status = gpr_psearch_set_allowed_values_checked(
        as_psearch(ext), require_int(axis), REAL(values),
        (size_t)Rf_length(values), Rf_asLogical(categorical) == 1);
    if (status) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_psearch_observe(SEXP ext, SEXP x, SEXP y, SEXP noise_var,
                                    SEXP constraint)
{
    gpr_psearch_t search = as_psearch(ext);
    int n, d, status;
    size_t noise_len, constraint_len;
    double* points = fes_rows(x, "x", &n, &d);
    const double* noise = optional_reals(noise_var, "noise_var", &noise_len);
    const double* margin =
        optional_reals(constraint, "constraint", &constraint_len);
    if (TYPEOF(y) != REALSXP) Rf_error("y must be numeric");
    status = gpr_psearch_observe_checked(
        search, points, (size_t)n * (size_t)d, REAL(y), (size_t)Rf_length(y),
        noise, noise_len, margin, constraint_len, n, d);
    if (status) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_psearch_propose(SEXP ext, SEXP q, SEXP dimension)
{
    gpr_psearch_t search = as_psearch(ext);
    const int count = require_int(q);
    const int d = require_int(dimension);
    int proposed = 0, status, i, j;
    double* rows;
    SEXP out;
    if (count <= 0 || d <= 0) Rf_error("q and dimension must be positive");
    rows = (double*)R_alloc((size_t)count * (size_t)d, sizeof(double));
    status = gpr_psearch_propose_checked(
        search, count, rows, (size_t)count * (size_t)d, d, &proposed);
    if (status) gpr_r_error(status);
    PROTECT(out = Rf_allocMatrix(REALSXP, proposed, d));
    for (i = 0; i < proposed; ++i)
        for (j = 0; j < d; ++j)
            REAL(out)[i + j * proposed] = rows[i * d + j];
    UNPROTECT(1);
    return out;
}

static SEXP gpridge_psearch_best(SEXP ext, SEXP dimension)
{
    const char* names[] = {"x", "loss"};
    SEXP e[2], out;
    double loss = 0.0;
    int status;
    const int d = require_int(dimension);
    PROTECT(e[0] = Rf_allocVector(REALSXP, d));
    status =
        gpr_psearch_best_checked(as_psearch(ext), REAL(e[0]), (size_t)d, &loss);
    if (status) gpr_r_error(status);
    PROTECT(e[1] = scalar_real(loss));
    PROTECT(out = named_list(names, e, 2));
    UNPROTECT(3);
    return out;
}

static const R_CallMethodDef CallEntries[] = {
    {"gpridge_derivative_options_defaults",
     (DL_FUNC)&gpridge_derivative_options_defaults, 0},
    {"gpridge_model_mean_hessian_batch",
     (DL_FUNC)&gpridge_model_mean_hessian_batch, 5},
    {"gpridge_model_mean_hessian_action_batch",
     (DL_FUNC)&gpridge_model_mean_hessian_action_batch, 5},
    {"gpridge_model_hessian_bilinear_covariance",
     (DL_FUNC)&gpridge_model_hessian_bilinear_covariance, 6},
    {"gpridge_model_hessian_trace_variance",
     (DL_FUNC)&gpridge_model_hessian_trace_variance, 5},
    {"gpridge_model_posterior_variance_batch",
     (DL_FUNC)&gpridge_model_posterior_variance_batch, 4},
    {"gpridge_model_posterior_covariance_batch",
     (DL_FUNC)&gpridge_model_posterior_covariance_batch, 4},
    {"gpridge_model_condition_fixed", (DL_FUNC)&gpridge_model_condition_fixed,
     7},
    {"gpridge_model_condition_fixed_hessian",
     (DL_FUNC)&gpridge_model_condition_fixed_hessian, 9},
    {"gpridge_htst_options_defaults", (DL_FUNC)&gpridge_htst_options_defaults,
     0},
    {"gpridge_htst_half_from_hessian", (DL_FUNC)&gpridge_htst_half_from_hessian,
     6},
    {"gpridge_htst_half", (DL_FUNC)&gpridge_htst_half, 7},
    {"gpridge_htst_ln_prefactor", (DL_FUNC)&gpridge_htst_ln_prefactor, 2},
    {"gpridge_request_prefactor", (DL_FUNC)&gpridge_request_prefactor, 2},
    {"gpridge_search_prefactor", (DL_FUNC)&gpridge_search_prefactor, 3},
    {"gpridge_version", (DL_FUNC)&gpridge_version, 0},
    {"gpridge_version_components", (DL_FUNC)&gpridge_version_components, 0},
    {"gpridge_abi_check", (DL_FUNC)&gpridge_abi_check, 0},
    {"gpridge_abi_check_version", (DL_FUNC)&gpridge_abi_check_version, 2},
    {"gpridge_abi_version", (DL_FUNC)&gpridge_abi_version, 0},
    {"gpridge_last_error", (DL_FUNC)&gpridge_last_error, 0},
    {"gpridge_last_error_message", (DL_FUNC)&gpridge_last_error_message, 0},
    {"gpridge_last_error_copy", (DL_FUNC)&gpridge_last_error_copy, 1},
    {"gpridge_last_status", (DL_FUNC)&gpridge_last_status, 0},
    {"gpridge_status_name", (DL_FUNC)&gpridge_status_name, 1},
    {"gpridge_backend_name", (DL_FUNC)&gpridge_backend_name, 0},
    {"gpridge_backend_requires_mpi", (DL_FUNC)&gpridge_backend_requires_mpi, 0},
    {"gpridge_mpi_initialized", (DL_FUNC)&gpridge_mpi_initialized, 0},
    {"gpridge_mpi_world_rank", (DL_FUNC)&gpridge_mpi_world_rank, 0},
    {"gpridge_mpi_world_size", (DL_FUNC)&gpridge_mpi_world_size, 0},
    {"gpridge_omp_max_threads", (DL_FUNC)&gpridge_omp_max_threads, 0},
    {"gpridge_set_linalg_threads", (DL_FUNC)&gpridge_set_linalg_threads, 1},
    {"gpridge_set_training_product", (DL_FUNC)&gpridge_set_training_product, 1},
    {"gpridge_set_prior_mean_potential",
     (DL_FUNC)&gpridge_set_prior_mean_potential, 1},
    {"gpridge_training_product_configured",
     (DL_FUNC)&gpridge_training_product_configured, 0},
    {"gpridge_check_model_package", (DL_FUNC)&gpridge_check_model_package, 1},
    {"gpridge_train_phase_reset", (DL_FUNC)&gpridge_train_phase_reset, 0},
    {"gpridge_train_phase_read", (DL_FUNC)&gpridge_train_phase_read, 0},
    {"gpridge_train_phase_read_leaves",
     (DL_FUNC)&gpridge_train_phase_read_leaves, 0},
    {"gpridge_atoms_config_defaults", (DL_FUNC)&gpridge_atoms_config_defaults,
     0},
    {"gpridge_atoms_simple_config", (DL_FUNC)&gpridge_atoms_simple_config, 1},
    {"gpridge_model_config_defaults", (DL_FUNC)&gpridge_model_config_defaults,
     0},
    {"gpridge_dimer_config_defaults", (DL_FUNC)&gpridge_dimer_config_defaults,
     0},
    {"gpridge_neb_config_defaults", (DL_FUNC)&gpridge_neb_config_defaults, 0},
    {"gpridge_local_band_config_defaults",
     (DL_FUNC)&gpridge_local_band_config_defaults, 0},
    {"gpridge_periodic_band_config_defaults",
     (DL_FUNC)&gpridge_periodic_band_config_defaults, 0},
    {"gpridge_minimize_config_defaults",
     (DL_FUNC)&gpridge_minimize_config_defaults, 0},
    {"gpridge_ocineb_config_defaults", (DL_FUNC)&gpridge_ocineb_config_defaults,
     0},
    {"gpridge_bq_create", (DL_FUNC)&gpridge_bq_create, 1},
    {"gpridge_bq_call", (DL_FUNC)&gpridge_bq_call, 3},
    {"gpridge_fes_config_defaults", (DL_FUNC)&gpridge_fes_config_defaults, 0},
    {"gpridge_fes_rate_config_defaults",
     (DL_FUNC)&gpridge_fes_rate_config_defaults, 0},
    {"gpridge_fes_create", (DL_FUNC)&gpridge_fes_create, 4},
    {"gpridge_fes_dimension", (DL_FUNC)&gpridge_fes_dimension, 1},
    {"gpridge_fes_n_observations", (DL_FUNC)&gpridge_fes_n_observations, 1},
    {"gpridge_fes_noise_from_weights", (DL_FUNC)&gpridge_fes_noise_from_weights,
     3},
    {"gpridge_fes_train", (DL_FUNC)&gpridge_fes_train, 7},
    {"gpridge_fes_predict", (DL_FUNC)&gpridge_fes_predict, 4},
    {"gpridge_fes_rate_path", (DL_FUNC)&gpridge_fes_rate_path, 6},
    {"gpridge_hgp_create", (DL_FUNC)&gpridge_hgp_create, 1},
    {"gpridge_hgp_n_observations", (DL_FUNC)&gpridge_hgp_n_observations, 1},
    {"gpridge_hgp_hyperparameters", (DL_FUNC)&gpridge_hgp_hyperparameters, 1},
    {"gpridge_hgp_observe", (DL_FUNC)&gpridge_hgp_observe, 6},
    {"gpridge_hgp_fit", (DL_FUNC)&gpridge_hgp_fit, 2},
    {"gpridge_hgp_predict", (DL_FUNC)&gpridge_hgp_predict, 2},
    {"gpridge_sgp_create", (DL_FUNC)&gpridge_sgp_create, 2},
    {"gpridge_sgp_n_observations", (DL_FUNC)&gpridge_sgp_n_observations, 1},
    {"gpridge_sgp_set_kernel", (DL_FUNC)&gpridge_sgp_set_kernel, 2},
    {"gpridge_sgp_set_mean_basis", (DL_FUNC)&gpridge_sgp_set_mean_basis, 2},
    {"gpridge_sgp_set_hyperparameters",
     (DL_FUNC)&gpridge_sgp_set_hyperparameters, 4},
    {"gpridge_sgp_hyperparameters", (DL_FUNC)&gpridge_sgp_hyperparameters, 2},
    {"gpridge_sgp_observe", (DL_FUNC)&gpridge_sgp_observe, 4},
    {"gpridge_sgp_fit", (DL_FUNC)&gpridge_sgp_fit, 3},
    {"gpridge_sgp_predict", (DL_FUNC)&gpridge_sgp_predict, 3},
    {"gpridge_sgp_noise_reduction", (DL_FUNC)&gpridge_sgp_noise_reduction, 3},
    {"gpridge_psearch_create", (DL_FUNC)&gpridge_psearch_create, 5},
    {"gpridge_psearch_set_allowed_values",
     (DL_FUNC)&gpridge_psearch_set_allowed_values, 4},
    {"gpridge_psearch_observe", (DL_FUNC)&gpridge_psearch_observe, 5},
    {"gpridge_psearch_propose", (DL_FUNC)&gpridge_psearch_propose, 3},
    {"gpridge_psearch_best", (DL_FUNC)&gpridge_psearch_best, 2},
    {"gpridge_atoms_simple", (DL_FUNC)&gpridge_atoms_simple, 1},
    {"gpridge_atoms_create", (DL_FUNC)&gpridge_atoms_create, 6},
    {"gpridge_atoms_n_moving", (DL_FUNC)&gpridge_atoms_n_moving, 1},
    {"gpridge_atoms_n_pairtypes", (DL_FUNC)&gpridge_atoms_n_pairtypes, 1},
    {"gpridge_model_create", (DL_FUNC)&gpridge_model_create, 1},
    {"gpridge_model_type", (DL_FUNC)&gpridge_model_type, 1},
    {"gpridge_model_init", (DL_FUNC)&gpridge_model_init, 5},
    {"gpridge_model_train", (DL_FUNC)&gpridge_model_train, 5},
    {"gpridge_model_train_marginal_likelihood",
     (DL_FUNC)&gpridge_model_train_marginal_likelihood, 4},
    {"gpridge_model_update", (DL_FUNC)&gpridge_model_update, 5},
    {"gpridge_model_append_fixed", (DL_FUNC)&gpridge_model_append_fixed, 4},
    {"gpridge_model_calibrate_forces", (DL_FUNC)&gpridge_model_calibrate_forces,
     4},
    {"gpridge_model_calibrate_loo", (DL_FUNC)&gpridge_model_calibrate_loo, 2},
    {"gpridge_model_predict", (DL_FUNC)&gpridge_model_predict, 3},
    {"gpridge_model_predict_variance", (DL_FUNC)&gpridge_model_predict_variance,
     3},
    {"gpridge_model_predict_full", (DL_FUNC)&gpridge_model_predict_full, 3},
    {"gpridge_model_predict_batch", (DL_FUNC)&gpridge_model_predict_batch, 4},
    {"gpridge_model_predict_energy_variance_interval",
     (DL_FUNC)&gpridge_model_predict_energy_variance_interval, 3},
    {"gpridge_model_noise_floor_report",
     (DL_FUNC)&gpridge_model_noise_floor_report, 1},
    {"gpridge_model_predict_hessian", (DL_FUNC)&gpridge_model_predict_hessian,
     3},
    {"gpridge_model_predict_hessian_action",
     (DL_FUNC)&gpridge_model_predict_hessian_action, 4},
    {"gpridge_model_prediction_supported",
     (DL_FUNC)&gpridge_model_prediction_supported, 3},
    {"gpridge_model_prediction_factors",
     (DL_FUNC)&gpridge_model_prediction_factors, 3},
    {"gpridge_model_fit_iterations", (DL_FUNC)&gpridge_model_fit_iterations, 1},
    {"gpridge_model_fit_restarts", (DL_FUNC)&gpridge_model_fit_restarts, 1},
    {"gpridge_model_fit_stop_reason", (DL_FUNC)&gpridge_model_fit_stop_reason,
     1},
    {"gpridge_model_fit_kept", (DL_FUNC)&gpridge_model_fit_kept, 1},
    {"gpridge_build_report", (DL_FUNC)&gpridge_build_report, 0},
    {"gpridge_tile_threads", (DL_FUNC)&gpridge_tile_threads, 0},
    {"gpridge_set_tile_threads", (DL_FUNC)&gpridge_set_tile_threads, 1},
    {"gpridge_neb_request_rgmin_method",
     (DL_FUNC)&gpridge_neb_request_rgmin_method, 1},
    {"gpridge_neb_request_restart", (DL_FUNC)&gpridge_neb_request_restart, 1},
    {"gpridge_potential_from_name", (DL_FUNC)&gpridge_potential_from_name, 2},
    {"gpridge_model_set_rff_features", (DL_FUNC)&gpridge_model_set_rff_features,
     3},
    {"gpridge_model_set_rigid_null_deflation",
     (DL_FUNC)&gpridge_model_set_rigid_null_deflation, 2},
    {"gpridge_model_rigid_null_deflation",
     (DL_FUNC)&gpridge_model_rigid_null_deflation, 1},
    {"gpridge_model_set_fit_rows", (DL_FUNC)&gpridge_model_set_fit_rows, 2},
    {"gpridge_model_set_prior_mean_potential",
     (DL_FUNC)&gpridge_model_set_prior_mean_potential, 2},
    {"gpridge_model_fit_rows", (DL_FUNC)&gpridge_model_fit_rows, 1},
    {"gpridge_model_rff_selection", (DL_FUNC)&gpridge_model_rff_selection, 1},
    {"gpridge_model_n_observations", (DL_FUNC)&gpridge_model_n_observations, 1},
    {"gpridge_model_n_lengthscales", (DL_FUNC)&gpridge_model_n_lengthscales, 1},
    {"gpridge_model_lengthscales", (DL_FUNC)&gpridge_model_lengthscales, 1},
    {"gpridge_model_set_lengthscales", (DL_FUNC)&gpridge_model_set_lengthscales,
     2},
    {"gpridge_model_magn_sigma2", (DL_FUNC)&gpridge_model_magn_sigma2, 1},
    {"gpridge_model_set_magn_sigma2", (DL_FUNC)&gpridge_model_set_magn_sigma2,
     2},
    {"gpridge_model_sigma2", (DL_FUNC)&gpridge_model_sigma2, 1},
    {"gpridge_model_set_sigma2", (DL_FUNC)&gpridge_model_set_sigma2, 2},
    {"gpridge_model_jitter", (DL_FUNC)&gpridge_model_jitter, 1},
    {"gpridge_model_set_hssvd_backend",
     (DL_FUNC)&gpridge_model_set_hssvd_backend, 2},
    {"gpridge_model_hssvd_backend", (DL_FUNC)&gpridge_model_hssvd_backend, 1},
    {"gpridge_model_alpha", (DL_FUNC)&gpridge_model_alpha, 2},
    {"gpridge_model_tp_prefactor", (DL_FUNC)&gpridge_model_tp_prefactor, 1},
    {"gpridge_potential_from_force", (DL_FUNC)&gpridge_potential_from_force, 1},
    {"gpridge_potential_from_force_with_uncertainty",
     (DL_FUNC)&gpridge_potential_from_force_with_uncertainty, 1},
    {"gpridge_potential_force", (DL_FUNC)&gpridge_potential_force, 4},
    {"gpridge_potential_force_with_uncertainty",
     (DL_FUNC)&gpridge_potential_force_with_uncertainty, 4},
#ifdef GPRIDGE_TESTING
    {"gpridge_test_potential_unwind_reset",
     (DL_FUNC)&gpridge_test_potential_unwind_reset, 0},
    {"gpridge_test_potential_unwind_counts",
     (DL_FUNC)&gpridge_test_potential_unwind_counts, 0},
    {"gpridge_test_force_potential_unwind",
     (DL_FUNC)&gpridge_test_force_potential_unwind, 2},
#endif
    {"gpridge_muller_brown", (DL_FUNC)&gpridge_muller_brown, 1},
    {"gpridge_leps", (DL_FUNC)&gpridge_leps, 1},
    {"gpridge_lj", (DL_FUNC)&gpridge_lj, 4},
    {"gpridge_oracle_lj", (DL_FUNC)&gpridge_oracle_lj, 4},
    {"gpridge_oracle_muller_brown", (DL_FUNC)&gpridge_oracle_muller_brown, 1},
    {"gpridge_oracle_leps", (DL_FUNC)&gpridge_oracle_leps, 1},
    {"gpridge_neb_request_index_certificate",
     (DL_FUNC)&gpridge_neb_request_index_certificate, 2},
    {"gpridge_neb_request_sidpp", (DL_FUNC)&gpridge_neb_request_sidpp, 1},
    {"gpridge_neb_request_vibrational_stencil",
     (DL_FUNC)&gpridge_neb_request_vibrational_stencil, 1},
    {"gpridge_minimize_request_max_inner_steps",
     (DL_FUNC)&gpridge_minimize_request_max_inner_steps, 1},
    {"gpridge_neb_search", (DL_FUNC)&gpridge_neb_search, 8},
    {"gpridge_neb_search_potential", (DL_FUNC)&gpridge_neb_search_potential,
     10},
    {"gpridge_neb_search_gp", (DL_FUNC)&gpridge_neb_search_gp, 9},
    {"gpridge_neb_search_gp_potential",
     (DL_FUNC)&gpridge_neb_search_gp_potential, 10},
    {"gpridge_neb_local", (DL_FUNC)&gpridge_neb_local, 10},
    {"gpridge_neb_local_potential", (DL_FUNC)&gpridge_neb_local_potential, 13},
    {"gpridge_neb_periodic", (DL_FUNC)&gpridge_neb_periodic, 10},
    {"gpridge_neb_periodic_potential", (DL_FUNC)&gpridge_neb_periodic_potential,
     11},
    {"gpridge_ocineb_search", (DL_FUNC)&gpridge_ocineb_search, 10},
    {"gpridge_dimer_search", (DL_FUNC)&gpridge_dimer_search, 6},
    {"gpridge_training_config_defaults",
     (DL_FUNC)&gpridge_training_config_defaults, 0},
    {"gpridge_dimer_search_training", (DL_FUNC)&gpridge_dimer_search_training,
     7},
    {"gpridge_dimer_search_raw", (DL_FUNC)&gpridge_dimer_search_raw, 6},
    {"gpridge_dimer_search_potential", (DL_FUNC)&gpridge_dimer_search_potential,
     6},
    {"gpridge_minimize", (DL_FUNC)&gpridge_minimize, 7},
    {"gpridge_minimize_potential", (DL_FUNC)&gpridge_minimize_potential, 6},
    {NULL, NULL, 0}};

void R_init_gpridge(DllInfo* dll)
{
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
