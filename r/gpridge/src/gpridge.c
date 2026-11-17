/* SPDX-License-Identifier: MIT
 * .Call wrappers for the gpr_optim C API. The solvers stay in libgpr_optim.
 */
#define R_NO_REMAP
#include <R.h>
#include <R_ext/Rdynload.h>

#include <Rinternals.h>

#include <gpr/capi/gpr_optim_c.h>
#include <limits.h>
#include <string.h>

/* One search at a time. The callback SEXP is a .Call argument, so it stays
 * protected for the whole call. An R error is caught here: longjmping out of
 * the C++ library would skip its destructors. */
static struct {
    SEXP fn;
    int failed;
    char message[8192];
} cb;

static void cb_reset(SEXP fn)
{
    cb.fn = fn;
    cb.failed = 0;
    cb.message[0] = '\0';
}

static NORET void gpr_r_error(int status)
{
    char msg[8192];
    char name[128];
    const char* raw = gpr_last_error_message();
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

static NORET void cb_r_error(void)
{
    Rf_error("%s", cb.message[0] ? cb.message : "callback failed");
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
static SEXP eval_callback(SEXP call)
{
    int err = 0;
    SEXP res = R_tryEvalSilent(call, R_GlobalEnv, &err);
    if (err || res == NULL || res == R_NilValue) {
        if (!cb.failed) {
            const char* m = R_curErrorBuf();
            snprintf(cb.message, sizeof cb.message, "%s",
                     (m && m[0]) ? m : "callback failed");
            cb.failed = 1;
        }
        return NULL;
    }
    return PROTECT(res);
}

static int read_numeric_out(SEXP res, int n_out, double* energy, double* out,
                            const char* out_name)
{
    SEXP ok, msg, e, g;
    if (cb.failed || res == NULL) {
        *energy = R_NaN;
        return -1;
    }
    ok = list_elt(res, "ok");
    if (ok == R_NilValue || TYPEOF(ok) != LGLSXP || LOGICAL(ok)[0] != 1) {
        msg = list_elt(res, "message");
        if (TYPEOF(msg) == STRSXP && Rf_length(msg) > 0)
            snprintf(cb.message, sizeof cb.message, "%s",
                     CHAR(STRING_ELT(msg, 0)));
        else
            snprintf(cb.message, sizeof cb.message, "callback failed");
        cb.failed = 1;
        *energy = R_NaN;
        return -1;
    }
    e = list_elt(res, "energy");
    g = list_elt(res, out_name);
    if (TYPEOF(e) != REALSXP || Rf_length(e) != 1 || TYPEOF(g) != REALSXP ||
        Rf_length(g) != n_out) {
        snprintf(cb.message, sizeof cb.message,
                 "callback returned no numeric energy and %s", out_name);
        cb.failed = 1;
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
    SEXP pos, call, res;
    (void)user_data;
    if (cb.failed || n_coords <= 0) {
        *energy = R_NaN;
        return;
    }
    PROTECT(pos = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(pos), positions, (size_t)n_coords * sizeof(double));
    PROTECT(call = Rf_lang2(cb.fn, pos));
    res = eval_callback(call);
    if (res == NULL) {
        *energy = R_NaN;
        UNPROTECT(2);
        return;
    }
    read_numeric_out(res, n_coords, energy, gradient, "gradient");
    UNPROTECT(3);
}

static void force_cb(long n_atoms, const double* R, const int* atomic_nrs,
                     double* F, double* energy, double* variance,
                     const double* box, void* user_data)
{
    int i, n, n_coords;
    SEXP pos, z, call, res;
    (void)variance;
    (void)box;
    (void)user_data;
    if (n_atoms <= 0 || n_atoms > INT_MAX / 3) {
        *energy = R_NaN;
        if (!cb.failed) {
            snprintf(cb.message, sizeof cb.message, "invalid atom count");
            cb.failed = 1;
        }
        return;
    }
    n = (int)n_atoms;
    n_coords = 3 * n;
    if (cb.failed) {
        *energy = R_NaN;
        return;
    }
    memset(F, 0, (size_t)n_coords * sizeof(double));
    PROTECT(pos = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(pos), R, (size_t)n_coords * sizeof(double));
    PROTECT(z = Rf_allocVector(INTSXP, n));
    for (i = 0; i < n; ++i)
        INTEGER(z)[i] = atomic_nrs ? atomic_nrs[i] : 1;
    PROTECT(call = Rf_lang3(cb.fn, pos, z));
    res = eval_callback(call);
    if (res == NULL) {
        *energy = R_NaN;
        UNPROTECT(3);
        return;
    }
    read_numeric_out(res, n_coords, energy, F, "forces");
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

static void copy_rows(const double* col_major, int nrow, int ncol, double* row_major)
{
    int i, j;
    for (i = 0; i < nrow; ++i)
        for (j = 0; j < ncol; ++j)
            row_major[i * ncol + j] = col_major[i + j * nrow];
}

static const char* dimer_stop_name(int stop)
{
    switch (stop) {
    case GPR_DIMER_STOP_UNSPECIFIED: return "unspecified";
    case GPR_DIMER_STOP_FORCE_CONVERGED: return "force_converged";
    case GPR_DIMER_STOP_MEASURED_NON_DESCENT: return "measured_non_descent";
    case GPR_DIMER_STOP_DEGENERATE_PROBE: return "degenerate_probe";
    case GPR_DIMER_STOP_UNINFORMATIVE_ROTATION:
        return "uninformative_rotation";
    case GPR_DIMER_STOP_ALIGNMENT_LOSS: return "alignment_loss";
    case GPR_DIMER_STOP_ITERATION_BUDGET: return "iteration_budget";
    case GPR_DIMER_STOP_INTERATOMIC_COLLAPSE: return "interatomic_collapse";
    case GPR_DIMER_STOP_INVALID_ATOMS: return "invalid_atoms";
    case GPR_DIMER_STOP_ORACLE_BUDGET: return "oracle_budget";
    case GPR_DIMER_STOP_INVALID_PARAMETERS: return "invalid_parameters";
    case GPR_DIMER_STOP_MEASURED_INDEX_ZERO: return "measured_index_zero";
        case GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP:
            return "uncertified_force_stop";
    default: return "unknown";
    }
}

static SEXP gpridge_version(void)
{
    return Rf_mkString(gpr_version());
}

static SEXP gpridge_abi_check(void)
{
    int status = GPR_ABI_CHECK();
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return Rf_ScalarLogical(1);
}

static SEXP gpridge_last_error_message(void)
{
    return Rf_mkString(gpr_last_error_message());
}

static SEXP gpridge_status_name(SEXP status)
{
    return Rf_mkString(gpr_status_name(Rf_asInteger(status)));
}

static SEXP gpridge_backend_name(void)
{
    return Rf_mkString(gpr_backend_name());
}

static SEXP gpridge_linalg_mode(void)
{
    return Rf_mkString(gpr_linalg_mode());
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
    if (actdist_fro != R_NilValue) cfg.actdist_fro = require_double(actdist_fro);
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
                               SEXP report_level)
{
    gpr_model_config_t cfg = gpr_model_config_defaults();
    int status;
    if (max_iter != R_NilValue) cfg.max_iter = require_int(max_iter);
    if (report_level != R_NilValue) cfg.report_level = require_int(report_level);
    status = gpr_model_init(as_model(model), &cfg, as_atoms(atoms));
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
}

static SEXP gpridge_model_train(SEXP model, SEXP positions, SEXP energies,
                                SEXP gradients)
{
    int n_obs, n_coords, status;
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
    status = gpr_model_train(as_model(model), r_flat, REAL(energies), g_flat,
                             n_obs, n_coords);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return R_NilValue;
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

static SEXP gpridge_model_predict(SEXP model, SEXP query)
{
    int n, status;
    double energy;
    double* gradient;
    if (TYPEOF(query) != REALSXP || Rf_length(query) <= 0)
        Rf_error("query must be a non-empty numeric vector");
    n = Rf_length(query);
    gradient = (double*)R_alloc((size_t)n, sizeof(double));
    status = gpr_model_predict(as_model(model), REAL(query), &energy, gradient, n);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return predict_list(energy, gradient, n, "gradient");
}

static SEXP gpridge_model_predict_variance(SEXP model, SEXP query)
{
    int n, status;
    double variance;
    double* gradient;
    if (TYPEOF(query) != REALSXP || Rf_length(query) <= 0)
        Rf_error("query must be a non-empty numeric vector");
    n = Rf_length(query);
    gradient = (double*)R_alloc((size_t)n, sizeof(double));
    status = gpr_model_predict_variance(as_model(model), REAL(query), &variance,
                                        gradient, n);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return predict_list(variance, gradient, n, "gradient");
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
    if (n == 0) {
        UNPROTECT(1);
        return out;
    }
    status = gpr_model_get_lengthscales(m, REAL(out));
    if (status != GPR_SUCCESS) {
        UNPROTECT(1);
        gpr_r_error(status);
    }
    UNPROTECT(1);
    return out;
}

static SEXP gpridge_model_magn_sigma2(SEXP model)
{
    double value = 0.0;
    int status = gpr_model_get_magn_sigma2(as_model(model), &value);
    if (status != GPR_SUCCESS) gpr_r_error(status);
    return scalar_real(value);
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

static void fill_neb_config(gpr_neb_config_t* cfg, SEXP mode, SEXP max_outer,
                            SEXP conv_tol, SEXP verbose)
{
    *cfg = gpr_neb_config_defaults();
    if (mode != R_NilValue) cfg->mode = (gpr_neb_mode_t)require_int(mode);
    if (max_outer != R_NilValue) cfg->max_outer_iter = require_int(max_outer);
    if (conv_tol != R_NilValue) cfg->conv_tol = require_double(conv_tol);
    if (verbose != R_NilValue) cfg->verbose = require_int(verbose);
}

static SEXP neb_result(gpr_neb_t path, int n_coords)
{
    gpr_neb_report_t report;
    int n_img, i, status;
    double barrier;
    SEXP energies, positions, elts[12];
    const char* names[12];
    double* image;

    report.struct_size = sizeof report;
    status = gpr_neb_result_report(path, &report);
    if (status != GPR_SUCCESS) {
        gpr_neb_result_destroy(path);
        gpr_r_error(status);
    }
    n_img = gpr_neb_result_n_images(path);
    if (n_img < 0) {
        gpr_neb_result_destroy(path);
        gpr_r_error(gpr_last_status());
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
    gpr_neb_result_destroy(path);

    names[0] = "converged";
    names[1] = "convergence_status";
    names[2] = "n_images";
    names[3] = "energies";
    names[4] = "positions";
    names[5] = "barrier";
    names[6] = "oracle_calls";
    names[7] = "oracle_calls_to_convergence";
    names[8] = "n_certificate_calls";
    names[9] = "index";
    names[10] = "certified";
    names[11] = "outer_iterations";
    PROTECT(elts[0] = scalar_lgl(report.converged));
    PROTECT(elts[1] = scalar_int(report.convergence_status));
    PROTECT(elts[2] = scalar_int(n_img));
    elts[3] = energies;
    elts[4] = positions;
    PROTECT(elts[5] = scalar_real(barrier));
    PROTECT(elts[6] = scalar_real((double)report.oracle_calls));
    PROTECT(elts[7] = scalar_real((double)report.oracle_calls_to_convergence));
    PROTECT(elts[8] = scalar_real((double)report.n_certificate_calls));
    PROTECT(elts[9] = scalar_int(report.index));
    PROTECT(elts[10] = scalar_lgl(report.certified));
    PROTECT(elts[11] = scalar_real((double)report.outer_iterations));
    {
        SEXP out;
        /* energies, positions, ten new scalars, and the list. */
        PROTECT(out = named_list(names, elts, 12));
        UNPROTECT(13);
        return out;
    }
}

static void check_pair(SEXP reactant, SEXP product, int* n_coords)
{
    if (TYPEOF(reactant) != REALSXP || TYPEOF(product) != REALSXP)
        Rf_error("reactant and product must be numeric vectors");
    if (Rf_length(reactant) <= 0 || Rf_length(reactant) != Rf_length(product))
        Rf_error("reactant and product must be non-empty and the same length");
    if (Rf_length(reactant) > INT_MAX) Rf_error("coordinate vector is too long");
    *n_coords = (int)Rf_length(reactant);
}

static SEXP gpridge_neb_search(SEXP fn, SEXP reactant, SEXP product,
                               SEXP n_images, SEXP mode, SEXP max_outer,
                               SEXP conv_tol, SEXP verbose)
{
    int n_coords, n_img;
    double *r0, *r1;
    gpr_neb_config_t cfg;
    gpr_neb_t path;
    check_pair(reactant, product, &n_coords);
    n_img = require_int(n_images);
    r0 = copy_real(reactant, n_coords);
    r1 = copy_real(product, n_coords);
    fill_neb_config(&cfg, mode, max_outer, conv_tol, verbose);
    cb_reset(fn);
    path = gpr_neb_search(oracle_cb, NULL, r0, r1, n_coords, n_img, &cfg);
    if (cb.failed) {
        gpr_neb_result_destroy(path);
        cb_r_error();
    }
    if (!path) gpr_r_error(gpr_last_status());
    return neb_result(path, n_coords);
}

static SEXP gpridge_neb_local(SEXP fn, SEXP reactant, SEXP product, SEXP n_images,
                              SEXP max_outer, SEXP conv_tol, SEXP verbose,
                              SEXP initial_sweep, SEXP inner_max, SEXP refit_iters)
{
    int n_coords, n_img;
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
    cb_reset(fn);
    path = gpr_neb_search_local(oracle_cb, NULL, NULL, NULL, r0, r1, n_coords,
                                n_img, &cfg, &local);
    if (cb.failed) {
        gpr_neb_result_destroy(path);
        cb_r_error();
    }
    if (!path) gpr_r_error(gpr_last_status());
    return neb_result(path, n_coords);
}

static SEXP gpridge_neb_periodic(SEXP fn, SEXP atoms, SEXP box, SEXP reactant,
                                 SEXP product, SEXP n_images, SEXP fmax,
                                 SEXP steps, SEXP verbose, SEXP convergence_norm)
{
    int n_coords, n_img;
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
    cb_reset(fn);
    path = gpr_neb_search_periodic(oracle_cb, NULL, as_atoms(atoms), cell, r0, r1,
                                   n_coords, n_img, &band, NULL);
    if (cb.failed) {
        gpr_neb_result_destroy(path);
        cb_r_error();
    }
    if (!path) gpr_r_error(gpr_last_status());
    return neb_result(path, n_coords);
}

static SEXP gpridge_dimer_search(SEXP fn, SEXP atoms, SEXP positions,
                                 SEXP orientation, SEXP t_dimer,
                                 SEXP report_level)
{
    int n_coords, status;
    gpr_dimer_config_t cfg;
    gpr_dimer_report_t report;
    gpr_potential_t pot = NULL;
    double energy = 0.0;
    double *r0, *orient, *saddle, *orient_out;
    SEXP elts[12], out;
    const char* names[12];

    if (TYPEOF(positions) != REALSXP || TYPEOF(orientation) != REALSXP)
        Rf_error("positions and orientation must be numeric vectors");
    if (Rf_length(positions) <= 0 || Rf_length(positions) != Rf_length(orientation))
        Rf_error("positions and orientation must be non-empty and the same length");
    if (Rf_length(positions) > INT_MAX) Rf_error("coordinate vector is too long");
    n_coords = (int)Rf_length(positions);
    cfg = gpr_dimer_config_defaults();
    if (t_dimer != R_NilValue) cfg.T_dimer = require_double(t_dimer);
    if (report_level != R_NilValue) cfg.report_level = require_int(report_level);
    r0 = copy_real(positions, n_coords);
    orient = copy_real(orientation, n_coords);
    saddle = (double*)R_alloc((size_t)n_coords, sizeof(double));
    orient_out = (double*)R_alloc((size_t)n_coords, sizeof(double));
    memset(&report, 0, sizeof report);
    report.struct_size = sizeof report;
    cb_reset(fn);
    pot = gpr_potential_from_force(force_cb, NULL);
    if (!pot) {
        if (cb.failed) cb_r_error();
        gpr_r_error(gpr_last_status());
    }
    status = gpr_dimer_search_report(pot, as_atoms(atoms), r0, orient, &cfg, NULL,
                                     NULL, NULL, 0, saddle, &energy, orient_out,
                                     &report);
    gpr_potential_destroy(pot);
    if (cb.failed) cb_r_error();
    if (status != GPR_SUCCESS) gpr_r_error(status);

    names[0] = "converged";
    names[1] = "stop";
    names[2] = "stop_name";
    names[3] = "curvature";
    names[4] = "final_force_norm";
    names[5] = "n_force_calls";
    names[6] = "n_gp_calls";
    names[7] = "n_iterations";
    names[8] = "energy";
    names[9] = "energy_zero_level";
    names[10] = "positions";
    names[11] = "orientation";
    PROTECT(elts[0] = scalar_lgl(report.converged));
    PROTECT(elts[1] = scalar_int((int)report.stop));
    PROTECT(elts[2] = scalar_str(dimer_stop_name((int)report.stop)));
    PROTECT(elts[3] = scalar_real(report.curvature));
    PROTECT(elts[4] = scalar_real(report.final_force_norm));
    PROTECT(elts[5] = scalar_real((double)report.n_force_calls));
    PROTECT(elts[6] = scalar_real((double)report.n_gp_calls));
    PROTECT(elts[7] = scalar_real((double)report.n_iterations));
    PROTECT(elts[8] = scalar_real(energy));
    PROTECT(elts[9] = scalar_real(report.energy_zero_level));
    PROTECT(elts[10] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[10]), saddle, (size_t)n_coords * sizeof(double));
    PROTECT(elts[11] = Rf_allocVector(REALSXP, n_coords));
    memcpy(REAL(elts[11]), orient_out, (size_t)n_coords * sizeof(double));
    PROTECT(out = named_list(names, elts, 12));
    UNPROTECT(13);
    return out;
}

static const R_CallMethodDef CallEntries[] = {
    {"gpridge_version", (DL_FUNC)&gpridge_version, 0},
    {"gpridge_abi_check", (DL_FUNC)&gpridge_abi_check, 0},
    {"gpridge_last_error_message", (DL_FUNC)&gpridge_last_error_message, 0},
    {"gpridge_status_name", (DL_FUNC)&gpridge_status_name, 1},
    {"gpridge_backend_name", (DL_FUNC)&gpridge_backend_name, 0},
    {"gpridge_linalg_mode", (DL_FUNC)&gpridge_linalg_mode, 0},
    {"gpridge_atoms_simple", (DL_FUNC)&gpridge_atoms_simple, 1},
    {"gpridge_atoms_create", (DL_FUNC)&gpridge_atoms_create, 6},
    {"gpridge_atoms_n_moving", (DL_FUNC)&gpridge_atoms_n_moving, 1},
    {"gpridge_atoms_n_pairtypes", (DL_FUNC)&gpridge_atoms_n_pairtypes, 1},
    {"gpridge_model_create", (DL_FUNC)&gpridge_model_create, 1},
    {"gpridge_model_init", (DL_FUNC)&gpridge_model_init, 4},
    {"gpridge_model_train", (DL_FUNC)&gpridge_model_train, 4},
    {"gpridge_model_predict", (DL_FUNC)&gpridge_model_predict, 2},
    {"gpridge_model_predict_variance", (DL_FUNC)&gpridge_model_predict_variance, 2},
    {"gpridge_model_n_observations", (DL_FUNC)&gpridge_model_n_observations, 1},
    {"gpridge_model_lengthscales", (DL_FUNC)&gpridge_model_lengthscales, 1},
    {"gpridge_model_magn_sigma2", (DL_FUNC)&gpridge_model_magn_sigma2, 1},
    {"gpridge_muller_brown", (DL_FUNC)&gpridge_muller_brown, 1},
    {"gpridge_lj", (DL_FUNC)&gpridge_lj, 4},
    {"gpridge_neb_search", (DL_FUNC)&gpridge_neb_search, 8},
    {"gpridge_neb_local", (DL_FUNC)&gpridge_neb_local, 10},
    {"gpridge_neb_periodic", (DL_FUNC)&gpridge_neb_periodic, 10},
    {"gpridge_dimer_search", (DL_FUNC)&gpridge_dimer_search, 6},
    {NULL, NULL, 0}};

void R_init_gpridge(DllInfo* dll)
{
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
