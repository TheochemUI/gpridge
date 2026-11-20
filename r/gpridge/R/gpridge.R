#' Gaussian process saddle searches
#'
#' Calls the installed `libgpr_optim` C library. The solvers stay in that
#' library. A failed library call raises a condition of class
#' `gpridge_error` (an R error) whose message is `gpr_last_error_message()`
#' and whose `status` and `status_name` elements are the C status.
#'
#' The shared library and `librgpot` have to be visible to the dynamic
#' loader. Put the directory reported by
#' `pkg-config --define-prefix --variable=libdir gpr_optim` on
#' `LD_LIBRARY_PATH` before loading this package. `configure` finds the
#' headers and the library through pkg-config (`PKG_CONFIG_PATH`).
#'
#' @keywords internal
"_PACKAGE"

#' @useDynLib gpridge, .registration = TRUE
NULL

.neb_modes <- c(
  standard = 0L, aie = 1L, oie = 2L,
  gp_aie = 3L, gp_oie = 4L, gp_local = 5L
)
.model_types <- c(gp = 0L, tp = 1L)
.norms <- c(l2 = 0L, linf = 1L, max_atom = 2L)

.pick <- function(value, table, what) {
  if (is.null(value)) return(NULL)
  if (length(value) != 1L || is.na(value) || !value %in% names(table)) {
    stop(what, " must be one of ", paste(names(table), collapse = ", "))
  }
  unname(table[[value]])
}

.opt_int <- function(value) {
  if (is.null(value)) NULL else as.integer(value)
}

.opt_num <- function(value) {
  if (is.null(value)) NULL else as.numeric(value)
}

.safe_oracle <- function(fn) {
  force(fn)
  function(positions) {
    tryCatch(
      {
        out <- fn(positions)
        if (!is.list(out) || is.null(out$energy) || is.null(out$gradient)) {
          stop("the oracle must return a list with energy and gradient")
        }
        gradient <- as.numeric(out$gradient)
        if (length(gradient) != length(positions)) {
          stop("the gradient length does not match the positions")
        }
        energy <- as.numeric(out$energy)
        if (length(energy) != 1L) stop("energy must be a single number")
        list(ok = TRUE, energy = energy, gradient = gradient)
      },
      error = function(e) list(ok = FALSE, message = conditionMessage(e))
    )
  }
}

.safe_force <- function(fn) {
  force(fn)
  function(positions, atomic_numbers) {
    tryCatch(
      {
        out <- fn(positions, atomic_numbers)
        if (!is.list(out) || is.null(out$energy) || is.null(out$forces)) {
          stop("the force function must return a list with energy and forces")
        }
        forces <- as.numeric(out$forces)
        if (length(forces) != length(positions)) {
          stop("the force length does not match the positions")
        }
        energy <- as.numeric(out$energy)
        if (length(energy) != 1L) stop("energy must be a single number")
        res <- list(ok = TRUE, energy = energy, forces = forces)
        if (!is.null(out$energy_noise_rms)) {
          res$energy_noise_rms <- as.numeric(out$energy_noise_rms)[1L]
        }
        if (!is.null(out$force_noise_rms)) {
          res$force_noise_rms <- as.numeric(out$force_noise_rms)[1L]
        }
        res
      },
      error = function(e) list(ok = FALSE, message = conditionMessage(e))
    )
  }
}

.onLoad <- function(libname, pkgname) {
  .Call("gpridge_abi_check", PACKAGE = "gpridge")
}

#' Library version
#'
#' @return The `libgpr_optim` version string.
#' @export
#' @examples
#' gpr_version()
gpr_version <- function() .Call("gpridge_version", PACKAGE = "gpridge")

#' Check the C ABI
#'
#' @return `TRUE` when the loaded library implements this package's ABI.
#'   A mismatch raises `gpridge_error`.
#' @export
#' @examples
#' abi_check()
abi_check <- function() .Call("gpridge_abi_check", PACKAGE = "gpridge")

#' Last C error message
#'
#' The thread-local text left by the last failing `libgpr_optim` call.
#' A failed call raises `gpridge_error` with this text; the function is
#' also available on its own.
#'
#' @return A length-one character vector. Never missing.
#' @export
last_error_message <- function() .Call("gpridge_last_error_message", PACKAGE = "gpridge")

#' Name of a C status code
#'
#' @param status Integer status, such as the `status` element of a
#'   `gpridge_error`.
#' @return A length-one character vector, for example `"GPR_ERR_INVALID_ARG"`.
#' @export
status_name <- function(status) {
  .Call("gpridge_status_name", as.integer(status), PACKAGE = "gpridge")
}

#' Linear algebra backend
#'
#' @return The name of the compiled backend.
#' @export
backend_name <- function() .Call("gpridge_backend_name", PACKAGE = "gpridge")

#' Linear algebra mode
#'
#' @return `"reproducible"` or `"library"`.
#' @export
linalg_mode <- function() .Call("gpridge_linalg_mode", PACKAGE = "gpridge")

#' Identical moving atoms
#'
#' @param n_atoms Number of atoms, all moving and of one pair type.
#' @return A `gpr_atoms` handle.
#' @export
#' @examples
#' atoms <- atoms_simple(2)
#' atoms_n_moving(atoms)
atoms_simple <- function(n_atoms) {
  .Call("gpridge_atoms_simple", as.integer(n_atoms), PACKAGE = "gpridge")
}

#' Atoms descriptor
#'
#' @param n_atoms Total number of atoms.
#' @param frozen Integer vector of length `n_atoms`. `0` moves, `1` is frozen.
#'   `NULL` moves every atom.
#' @param types Integer pair-type indices, length `n_atoms`, or `NULL`.
#' @param atomic_numbers Integer atomic numbers, length `n_atoms`, or `NULL`.
#' @param positions Numeric coordinates, length `3 * n_atoms`, or `NULL`.
#' @param actdist_fro Frozen-atom radius in angstroms. `NULL` keeps the
#'   library default. A negative value raises `gpridge_error`.
#' @return A `gpr_atoms` handle.
#' @export
atoms_create <- function(n_atoms, frozen = NULL, types = NULL,
                         atomic_numbers = NULL, positions = NULL,
                         actdist_fro = NULL) {
  .Call(
    "gpridge_atoms_create",
    as.integer(n_atoms),
    if (is.null(frozen)) NULL else as.integer(frozen),
    if (is.null(types)) NULL else as.integer(types),
    if (is.null(atomic_numbers)) NULL else as.integer(atomic_numbers),
    if (is.null(positions)) NULL else as.numeric(positions),
    .opt_num(actdist_fro), PACKAGE = "gpridge")
}

#' Moving atoms
#'
#' @param atoms A `gpr_atoms` handle.
#' @return The number of atoms that move.
#' @export
atoms_n_moving <- function(atoms) .Call("gpridge_atoms_n_moving", atoms, PACKAGE = "gpridge")

#' Pair types
#'
#' @param atoms A `gpr_atoms` handle.
#' @return The number of pair types.
#' @export
atoms_n_pairtypes <- function(atoms) .Call("gpridge_atoms_n_pairtypes", atoms, PACKAGE = "gpridge")

#' Print an atoms handle
#'
#' @param x A `gpr_atoms` handle.
#' @param ... Ignored.
#' @return `x`, invisibly.
#' @export
print.gpr_atoms <- function(x, ...) {
  cat(
    "gpr atoms: ", atoms_n_moving(x), " moving, ",
    atoms_n_pairtypes(x), " pair types\n",
    sep = ""
  )
  invisible(x)
}

#' Gaussian process model
#'
#' @param type `"gp"` or `"tp"`.
#' @return A `gpr_model` handle.
#' @export
model_create <- function(type = c("gp", "tp")) {
  type <- match.arg(type)
  .Call("gpridge_model_create", .model_types[[type]], PACKAGE = "gpridge")
}

#' Initialize a model
#'
#' @param model A `gpr_model` handle.
#' @param atoms A `gpr_atoms` handle.
#' @param max_iter Optimizer iteration budget, or `NULL` for the library default.
#' @param report_level `0` silent, `1` summary, `2` verbose, or `NULL`.
#' @return `model`, invisibly.
#' @export
model_init <- function(model, atoms, max_iter = NULL, report_level = NULL) {
  .Call(
    "gpridge_model_init", model, atoms,
    .opt_int(max_iter), .opt_int(report_level), PACKAGE = "gpridge")
  invisible(model)
}

#' Train on energies and gradients
#'
#' @param model An initialized `gpr_model`.
#' @param positions Numeric matrix, observations in rows and coordinates in
#'   columns.
#' @param energies Numeric vector, one energy per row.
#' @param gradients Numeric matrix with the same shape as `positions`.
#' @param checked Use extent-checked C entry point.
#' @return `model`, invisibly.
#' @export
model_train <- function(model, positions, energies, gradients, checked = TRUE) {
  .Call(
    "gpridge_model_train", model,
    as.matrix(positions), as.numeric(energies), as.matrix(gradients),
    isTRUE(checked), PACKAGE = "gpridge")
  invisible(model)
}

#' Train by marginal likelihood (ABI 1.13)
#'
#' @param model An initialized `gpr_model`.
#' @param positions Numeric matrix, observations in rows and coordinates in
#'   columns.
#' @param energies Numeric vector, one energy per row.
#' @param gradients Numeric matrix with the same shape as `positions`.
#' @return A list with the fit report and fitted lengthscales.
#' @export
model_train_marginal_likelihood <- function(model, positions, energies, gradients) {
  .Call(
    "gpridge_model_train_marginal_likelihood", model,
    as.matrix(positions), as.numeric(energies), as.matrix(gradients),
    PACKAGE = "gpridge")
}

#' Predict energy and gradient
#'
#' @param model A trained `gpr_model`.
#' @param query Numeric coordinates.
#' @param checked Use extent-checked C entry point.
#' @return A list with `energy` and `gradient`.
#' @export
model_predict <- function(model, query, checked = TRUE) {
  .Call("gpridge_model_predict", model, as.numeric(query), isTRUE(checked), PACKAGE = "gpridge")
}

#' Predict variance
#'
#' @param model A trained `gpr_model`.
#' @param query Numeric coordinates.
#' @param checked Use extent-checked C entry point.
#' @return A list with `variance` and `gradient` (the gradient variance).
#' @export
model_predict_variance <- function(model, query, checked = TRUE) {
  out <- .Call("gpridge_model_predict_variance", model, as.numeric(query), isTRUE(checked), PACKAGE = "gpridge")
  list(variance = out$energy, gradient = out$gradient)
}

#' Training set size
#'
#' @param model A `gpr_model` handle.
#' @return The number of stored observations.
#' @export
model_n_observations <- function(model) {
  .Call("gpridge_model_n_observations", model, PACKAGE = "gpridge")
}

#' Kernel lengthscales
#'
#' @param model A `gpr_model` handle.
#' @return A numeric vector.
#' @export
model_lengthscales <- function(model) .Call("gpridge_model_lengthscales", model, PACKAGE = "gpridge")

#' Signal variance
#'
#' @param model A `gpr_model` handle.
#' @return The `magnSigma2` value.
#' @export
model_magn_sigma2 <- function(model) .Call("gpridge_model_magn_sigma2", model, PACKAGE = "gpridge")

#' Print a model handle
#'
#' @param x A `gpr_model` handle.
#' @param ... Ignored.
#' @return `x`, invisibly.
#' @export
print.gpr_model <- function(x, ...) {
  cat("gpr model: ", model_n_observations(x), " observations\n", sep = "")
  invisible(x)
}

#' Muller-Brown potential
#'
#' @param xy Numeric coordinates of length 2.
#' @return A list with `energy` and `gradient`.
#' @export
#' @examples
#' muller_brown(c(-0.558224, 1.441726))
muller_brown <- function(xy) .Call("gpridge_muller_brown", as.numeric(xy), PACKAGE = "gpridge")

#' Lennard-Jones potential
#'
#' @param x Numeric coordinates, length `3 * n_atoms`.
#' @param n_atoms Number of atoms.
#' @param epsilon Well depth.
#' @param sigma Zero-crossing distance.
#' @return A list with `energy` and `gradient`.
#' @export
lennard_jones <- function(x, n_atoms, epsilon = 1, sigma = 1) {
  .Call(
    "gpridge_lj", as.numeric(x), as.integer(n_atoms),
    as.numeric(epsilon), as.numeric(sigma), PACKAGE = "gpridge")
}

#' Nudged elastic band
#'
#' `oracle` is `function(positions)` and returns a list with numeric
#' `energy` and `gradient`. `mode = "gp_oie"` or `"gp_aie"` runs when the
#' coordinate length is three times an atom count. A length that is not a
#' multiple of three is refused by `gpr_neb_search`; that failure is a
#' `gpridge_error`.
#'
#' @param oracle R function of the positions.
#' @param reactant,product Numeric endpoint coordinates of equal length.
#' @param n_images Intermediate images, not counting the endpoints.
#' @param mode `"standard"`, `"aie"`, `"oie"`, `"gp_aie"`, `"gp_oie"`, or
#'   `"gp_local"`. `NULL` keeps the library default.
#' @param max_outer_iter,conv_tol,verbose Library fields. `NULL` keeps the
#'   default from `gpr_neb_config_defaults`.
#' @return A list with `converged`, `convergence_status`, `n_images`,
#'   `energies`, `positions`, `barrier`, `oracle_calls`,
#'   `oracle_calls_to_convergence`, `n_certificate_calls`, `index`,
#'   `certified`, and `outer_iterations`.
#' @export
neb_search <- function(oracle, reactant, product, n_images, mode = NULL,
                       max_outer_iter = NULL, conv_tol = NULL, verbose = NULL) {
  .Call(
    "gpridge_neb_search",
    .safe_oracle(oracle),
    as.numeric(reactant), as.numeric(product), as.integer(n_images),
    .pick(mode, .neb_modes, "mode"),
    .opt_int(max_outer_iter), .opt_num(conv_tol), .opt_int(verbose), PACKAGE = "gpridge")
}

#' Local band
#'
#' The oracle has the same contract as [neb_search()]. `atoms` is `NULL`:
#' every coordinate moves. This calls `gpr_neb_search_local`.
#'
#' @param oracle R function of the positions.
#' @param reactant,product Numeric endpoints.
#' @param n_images Intermediate images.
#' @param max_outer_iter,conv_tol,verbose Fields of `gpr_neb_config_t`.
#'   `NULL` keeps the library default.
#' @param initial_sweep,inner_max,refit_iters Fields of
#'   `gpr_local_band_config_t`. `NULL` keeps the library default.
#' @return The same list as [neb_search()].
#' @export
neb_search_local <- function(oracle, reactant, product, n_images,
                             max_outer_iter = NULL, conv_tol = NULL,
                             verbose = NULL, initial_sweep = NULL,
                             inner_max = NULL, refit_iters = NULL) {
  .Call(
    "gpridge_neb_local",
    .safe_oracle(oracle),
    as.numeric(reactant), as.numeric(product), as.integer(n_images),
    .opt_int(max_outer_iter), .opt_num(conv_tol), .opt_int(verbose),
    .opt_int(initial_sweep), .opt_int(inner_max), .opt_int(refit_iters), PACKAGE = "gpridge")
}

#' Periodic local band
#'
#' Calls `gpr_neb_search_periodic`. The local-band argument is `NULL`, as
#' in the C example, so the library default local settings are used. The
#' search does not certify unless the caller requested a certificate.
#'
#' @param oracle R function of the positions.
#' @param atoms A `gpr_atoms` handle.
#' @param box Nine cell entries, row-major.
#' @param reactant,product Numeric endpoints, length `3 * n_atoms`.
#' @param n_images Intermediate images.
#' @param fmax,steps,verbose,convergence_norm Fields of
#'   `gpr_periodic_band_config_t`. `convergence_norm` is `"l2"`, `"linf"`,
#'   or `"max_atom"`. `NULL` keeps the library default.
#' @return The same list as [neb_search()].
#' @export
neb_search_periodic <- function(oracle, atoms, box, reactant, product, n_images,
                                fmax = NULL, steps = NULL, verbose = NULL,
                                convergence_norm = NULL) {
  .Call(
    "gpridge_neb_periodic",
    .safe_oracle(oracle), atoms, as.numeric(box),
    as.numeric(reactant), as.numeric(product), as.integer(n_images),
    .opt_num(fmax), .opt_int(steps), .opt_int(verbose),
    .pick(convergence_norm, .norms, "convergence_norm"), PACKAGE = "gpridge")
}

#' Dimer saddle search
#'
#' `force` is `function(positions, atomic_numbers)` and returns a list with
#' numeric `energy` and `forces` (the forces, not the gradient). The call
#' is `gpr_dimer_search_report` through a potential built by
#' `gpr_potential_from_force`.
#'
#' @param force R force function.
#' @param atoms A `gpr_atoms` handle.
#' @param positions,orientation Numeric vectors of equal length.
#' @param force_tol Force convergence threshold (`T_dimer`). `NULL` keeps
#'   the library default.
#' @param report_level `0` silent through `2` verbose, or `NULL`.
#' @return A list with `converged`, `stop`, `stop_name`, `curvature`,
#'   `final_force_norm`, `n_force_calls`, `n_gp_calls`, `n_iterations`,
#'   `energy`, `energy_zero_level`, `positions`, and `orientation`.
#' @export
dimer_search <- function(force, atoms, positions, orientation,
                         force_tol = NULL, report_level = NULL) {
  .Call(
    "gpridge_dimer_search",
    .safe_force(force), atoms,
    as.numeric(positions), as.numeric(orientation),
    .opt_num(force_tol), .opt_int(report_level), PACKAGE = "gpridge")
}

#' Bayesian quadrature model (ABI 1.17)
#'
#' `config` is a named list using fields of `gpr_bq_config_t`.
#' @param config Named configuration overrides.
#' @return A managed `gpr_bq` handle.
#' @export
bq_create <- function(config = list()) {
  .Call("gpridge_bq_create", config, PACKAGE = "gpridge")
}

#' Invoke a Bayesian quadrature operation
#'
#' This complete low-level surface accepts the operation names `reset`,
#' `dimension`, `n_observations`, `n_lengthscales`, `train`, `append`,
#' `fit_hyperparameters`, `lengthscales`, `set_lengthscales`, and
#' `train_bounded`. Signal and noise variance getters and setters, `predict`,
#' kernel integrals, cumulative
#' integrals and samples, candidate selection, and LOO calibration.
#' `fit_hyperparameters` returns a list whose `failed_trials` entry counts the
#' optimizer trial points whose posterior could not be built; a fit in which
#' every trial failed raises `gpridge_error` instead.
#' An operation that builds a posterior (`train`, `train_bounded`, `append`,
#' `fit_hyperparameters`, and on a trained model `set_lengthscales`,
#' `set_magn_sigma2`, `set_extra_sigma2` and `set_basis`) raises `gpridge_error` with `status` `GPR_ERR_CHOLESKY` when
#' the covariance does not factor and `GPR_ERR_OPTIMIZER` when hyperparameter
#' inference fails, and leaves the model unchanged.
#' @param bq A `gpr_bq` handle.
#' @param operation Operation name.
#' @param ... Named payload values.
#' @return The operation result.
#' @export
bq_call <- function(bq, operation, ...) {
  .Call("gpridge_bq_call", bq, as.character(operation), list(...),
        PACKAGE = "gpridge")
}

#' Train a Bayesian quadrature model
#' @export
bq_train <- function(bq, x, y, noise_var) {
  bq_call(bq, "train", x = as.matrix(x), y = as.numeric(y),
          noise_var = as.numeric(noise_var))
  invisible(bq)
}

#' Train a Bayesian quadrature model on an explicit box
#'
#' `lower` and `upper` are finite, `lower < upper` in every coordinate, and
#' every training row lies in the closed box. The stored box is used when
#' length scales are fitted.
#' @export
bq_train_bounded <- function(bq, x, y, noise_var, lower, upper) {
  bq_call(bq, "train_bounded", x = as.matrix(x), y = as.numeric(y),
          noise_var = as.numeric(noise_var), lower = as.numeric(lower),
          upper = as.numeric(upper))
  invisible(bq)
}

#' Predict scalar GP means and variances
#' @export
bq_predict <- function(bq, x) bq_call(bq, "predict", x = as.matrix(x))

#' Integrate the scalar GP over a box
#' @export
bq_integrate <- function(bq, lower, upper, report = FALSE) {
  bq_call(bq, if (isTRUE(report)) "integrate_report" else "integrate",
          lower = as.numeric(lower), upper = as.numeric(upper))
}

#' Integrate under a Lebesgue box, a uniform box, or a Gaussian measure
#' @export
bq_integrate_measure <- function(bq, kind, lower = numeric(), upper = numeric(),
                                 mean = numeric(), covariance = numeric()) {
  bq_call(bq, "integrate_measure", kind = as.integer(kind),
          lower = as.numeric(lower), upper = as.numeric(upper),
          mean = as.numeric(mean), covariance = as.numeric(covariance))
}

#' Split integral uncertainty by source
#' @export
bq_integrate_uncertainty <- function(bq, kind, lower = numeric(),
                                     upper = numeric(), mean = numeric(),
                                     covariance = numeric()) {
  bq_call(bq, "integrate_uncertainty", kind = as.integer(kind),
          lower = as.numeric(lower), upper = as.numeric(upper),
          mean = as.numeric(mean), covariance = as.numeric(covariance))
}

#' Select a Bayes-Sard basis
#' @export
bq_set_basis <- function(bq, basis) {
  bq_call(bq, "set_basis", basis = as.integer(basis))
  invisible(bq)
}

#' Enum constants of the gpr_optim C API
#'
#' @export
gpr_constants <- function() {
  list(
    GPR_C_ABI_MAJOR = 1L,
    GPR_C_ABI_MINOR = 17L,
    GPR_EXPERT_POE = 0L,
    GPR_EXPERT_GPOE = 1L,
    GPR_EXPERT_BCM = 2L,
    GPR_EXPERT_RBCM = 3L,
    GPR_KOH_KERNEL_SE = 0L,
    GPR_KOH_KERNEL_MATERN52 = 1L,
    GPR_SUCCESS = 0L,
    GPR_ERR_NULL_HANDLE = -1L,
    GPR_ERR_INVALID_ARG = -2L,
    GPR_ERR_NOT_TRAINED = -3L,
    GPR_ERR_ALLOC = -4L,
    GPR_ERR_CHOLESKY = -5L,
    GPR_ERR_OPTIMIZER = -6L,
    GPR_ERR_NOT_CONVERGED = -7L,
    GPR_ERR_SIZE_LIMIT = -8L,
    GPR_ERR_ORACLE = -9L,
    GPR_ERR_UNSUPPORTED = -10L,
    GPR_ERR_ABI = -11L,
    GPR_ERR_INTERNAL = -99L,
    GPR_OPT_SCG = 0L,
    GPR_OPT_FACTORIZED = 2L,
    GPR_NEB_STANDARD = 0L,
    GPR_NEB_AIE = 1L,
    GPR_NEB_OIE = 2L,
    GPR_NEB_GP_AIE = 3L,
    GPR_NEB_GP_OIE = 4L,
    GPR_NEB_GP_LOCAL = 5L,
    GPR_ACQ_MAX_VARIANCE = 0L,
    GPR_ACQ_MAX_FORCE = 1L,
    GPR_ACQ_UCB = 2L,
    GPR_ACQ_THOMPSON = 3L,
    GPR_ACQ_IMSPE = 4L,
    GPR_ACQ_EI = 5L,
    GPR_ACQ_PRIORITY_CASCADE = 6L,
    GPR_ACQ_TPE = 7L,
    GPR_ACQ_PSBAX = 8L,
    GPR_NORM_L2 = 0L,
    GPR_NORM_LINF = 1L,
    GPR_NORM_MAX_ATOM = 2L,
    GPR_DIST_MAX_1D_LOG = 0L,
    GPR_DIST_RMSD = 1L,
    GPR_DIST_EMD = 2L,
    GPR_MODEL_GP = 0L,
    GPR_MODEL_TP = 1L,
    GPR_BQ_KERNEL_SE = 0L,
    GPR_BQ_KERNEL_MATERN32_PRODUCT = 1L,
    GPR_BQ_KERNEL_MATERN52_PRODUCT = 2L,
    GPR_BQ_KERNEL_MATERN32_ISOTROPIC = 3L,
    GPR_BQ_KERNEL_MATERN52_ISOTROPIC = 4L,
    GPR_BQ_HYPER_FIXED = 0L,
    GPR_BQ_HYPER_ML = 1L,
    GPR_BQ_HYPER_MAP = 2L,
    GPR_BQ_HYPER_TP_MARGINAL = 3L,
    GPR_BQ_HYPER_MARGINALIZED = 4L,
    GPR_BQ_MEASURE_LEBESGUE_BOX = 0L,
    GPR_BQ_MEASURE_UNIFORM_BOX = 1L,
    GPR_BQ_MEASURE_GAUSSIAN = 2L,
    GPR_BQ_BASIS_FOLLOW_CONFIG = -1L,
    GPR_BQ_BASIS_NONE = 0L,
    GPR_BQ_BASIS_CONSTANT = 1L,
    GPR_BQ_BASIS_AFFINE = 2L,
    GPR_UQ_MAP = 0L,
    GPR_UQ_BMA = 1L,
    GPR_UQ_LAPLACE = 2L,
    GPR_UQ_EB = 3L,
    GPR_UQ_SVGD = 4L,
    GPR_UQ_LAPLACE_SLICE = 5L,
    GPR_HOPT_SCG = 0L,
    GPR_HOPT_INLA = 1L,
    GPR_HOBJ_NLML = 0L,
    GPR_HOBJ_LOO = 1L,
    GPR_PERIODIC_BAND_LINEAR = 0L,
    GPR_PERIODIC_BAND_IDPP = 1L,
    GPR_PERIODIC_BAND_SIDPP = 2L,
    GPR_DIMER_STOP_UNSPECIFIED = 0L,
    GPR_DIMER_STOP_FORCE_CONVERGED = 1L,
    GPR_DIMER_STOP_MEASURED_NON_DESCENT = 2L,
    GPR_DIMER_STOP_DEGENERATE_PROBE = 3L,
    GPR_DIMER_STOP_UNINFORMATIVE_ROTATION = 4L,
    GPR_DIMER_STOP_ALIGNMENT_LOSS = 5L,
    GPR_DIMER_STOP_ITERATION_BUDGET = 6L,
    GPR_DIMER_STOP_INTERATOMIC_COLLAPSE = 7L,
    GPR_DIMER_STOP_INVALID_ATOMS = 8L,
    GPR_DIMER_STOP_ORACLE_BUDGET = 9L,
    GPR_DIMER_STOP_INVALID_PARAMETERS = 10L,
    GPR_DIMER_STOP_MEASURED_INDEX_ZERO = 11L,
    GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP = 12L,
    GPR_NEB_NOT_CONVERGED = 0L,
    GPR_NEB_FORCE_TOLERANCE = 1L,
    GPR_NEB_MODEL_NOISE_FLOOR = 2L
  )
}

#' @export
version_components <- function() .Call("gpridge_version_components", PACKAGE = "gpridge")
#' @export
abi_version <- function() .Call("gpridge_abi_version", PACKAGE = "gpridge")
#' @export
abi_check_version <- function(major, minor) {
  .Call("gpridge_abi_check_version", as.integer(major), as.integer(minor), PACKAGE = "gpridge")
}
#' @export
last_error <- function() .Call("gpridge_last_error", PACKAGE = "gpridge")
#' @export
last_error_copy <- function(capacity = 256L) {
  .Call("gpridge_last_error_copy", as.integer(capacity), PACKAGE = "gpridge")
}
#' @export
last_status <- function() .Call("gpridge_last_status", PACKAGE = "gpridge")
#' @export
prior_evaluations <- function() .Call("gpridge_prior_evaluations", PACKAGE = "gpridge")
#' @export
backend_requires_mpi <- function() .Call("gpridge_backend_requires_mpi", PACKAGE = "gpridge")
#' @export
mpi_initialized <- function() .Call("gpridge_mpi_initialized", PACKAGE = "gpridge")
#' @export
mpi_world_rank <- function() .Call("gpridge_mpi_world_rank", PACKAGE = "gpridge")
#' @export
mpi_world_size <- function() .Call("gpridge_mpi_world_size", PACKAGE = "gpridge")
#' @export
omp_max_threads <- function() .Call("gpridge_omp_max_threads", PACKAGE = "gpridge")
#' @export
set_linalg_mode <- function(mode) {
  .Call("gpridge_set_linalg_mode", as.character(mode), PACKAGE = "gpridge")
  invisible(NULL)
}
#' @export
set_linalg_threads <- function(threads) {
  .Call("gpridge_set_linalg_threads", as.integer(threads), PACKAGE = "gpridge")
  invisible(NULL)
}
#' @export
set_library_serial <- function(enabled) {
  .Call("gpridge_set_library_serial", isTRUE(enabled), PACKAGE = "gpridge")
  invisible(NULL)
}
#' @export
set_training_product <- function(spec) {
  .Call("gpridge_set_training_product", as.character(spec), PACKAGE = "gpridge")
  invisible(NULL)
}
#' @export
training_product_configured <- function() {
  .Call("gpridge_training_product_configured", PACKAGE = "gpridge")
}
#' @export
check_model_package <- function(path) {
  .Call("gpridge_check_model_package", as.character(path), PACKAGE = "gpridge")
}
#' @export
train_phase_reset <- function() {
  .Call("gpridge_train_phase_reset", PACKAGE = "gpridge")
  invisible(NULL)
}
#' @export
train_phase_read <- function() .Call("gpridge_train_phase_read", PACKAGE = "gpridge")
#' @export
train_phase_read_leaves <- function() .Call("gpridge_train_phase_read_leaves", PACKAGE = "gpridge")

#' @export
atoms_config_defaults <- function() .Call("gpridge_atoms_config_defaults", PACKAGE = "gpridge")
#' @export
atoms_simple_config <- function(n_atoms) .Call("gpridge_atoms_simple_config", as.integer(n_atoms), PACKAGE = "gpridge")
#' @export
model_config_defaults <- function() .Call("gpridge_model_config_defaults", PACKAGE = "gpridge")
#' @export
dimer_config_defaults <- function() .Call("gpridge_dimer_config_defaults", PACKAGE = "gpridge")
#' @export
neb_config_defaults <- function() .Call("gpridge_neb_config_defaults", PACKAGE = "gpridge")
#' @export
local_band_config_defaults <- function() .Call("gpridge_local_band_config_defaults", PACKAGE = "gpridge")
#' @export
periodic_band_config_defaults <- function() .Call("gpridge_periodic_band_config_defaults", PACKAGE = "gpridge")
#' @export
minimize_config_defaults <- function() .Call("gpridge_minimize_config_defaults", PACKAGE = "gpridge")
#' @export
ocineb_config_defaults <- function() .Call("gpridge_ocineb_config_defaults", PACKAGE = "gpridge")

#' @export
model_type <- function(model) .Call("gpridge_model_type", model, PACKAGE = "gpridge")
#' Update a fitted model with a complete replacement training set.
#'
#' @param model A `gpr_model` handle.
#' @param positions Numeric training positions, one row per observation.
#' @param energies Numeric energy observations, one per row of `positions`.
#' @param gradients Numeric energy gradients matching `positions`.
#' @param checked Whether to use the extent-checked C entry point.
#' @return `model`, invisibly.
#' @export
model_update <- function(model, positions, energies, gradients, checked = TRUE) {
  .Call("gpridge_model_update", model, as.matrix(positions), as.numeric(energies),
        as.matrix(gradients), isTRUE(checked), PACKAGE = "gpridge")
  invisible(model)
}
#' Append observations without changing fitted hyperparameters.
#'
#' @param model A fitted `gpr_model` handle.
#' @param positions Numeric new positions, one row per observation.
#' @param energies Numeric new energy observations.
#' @param gradients Numeric new energy gradients matching `positions`.
#' @return `model`, invisibly.
#' @export
model_append_fixed <- function(model, positions, energies, gradients) {
  .Call("gpridge_model_append_fixed", model, as.matrix(positions),
        as.numeric(energies), as.matrix(gradients), PACKAGE = "gpridge")
  invisible(model)
}
#' Calibrate force uncertainty on held-out observations.
#'
#' @param model A fitted `gpr_model` handle.
#' @param positions Numeric held-out positions, one row per observation.
#' @param gradients Numeric held-out energy gradients matching `positions`.
#' @param nominal_probability Central interval probability in `(0, 1)`.
#' @return A calibration report.
#' @export
model_calibrate_forces <- function(model, positions, gradients, nominal_probability) {
  .Call("gpridge_model_calibrate_forces", model, as.matrix(positions),
        as.matrix(gradients), as.numeric(nominal_probability), PACKAGE = "gpridge")
}
#' Calibrate uncertainty from leave-one-out residuals.
#'
#' @param model A fitted `gpr_model` handle.
#' @param nominal_probability Central interval probability in `(0, 1)`.
#' @return A calibration report.
#' @export
model_calibrate_loo <- function(model, nominal_probability) {
  .Call("gpridge_model_calibrate_loo", model, as.numeric(nominal_probability),
        PACKAGE = "gpridge")
}
#' @export
model_predict_full <- function(model, query, checked = TRUE) {
  .Call("gpridge_model_predict_full", model, as.numeric(query), isTRUE(checked), PACKAGE = "gpridge")
}
#' @export
model_predict_batch <- function(model, queries, with_variance = TRUE, checked = TRUE) {
  .Call("gpridge_model_predict_batch", model, as.matrix(queries),
        isTRUE(with_variance), isTRUE(checked), PACKAGE = "gpridge")
}
#' @export
model_predict_energy_variance_interval <- function(model, queries, checked = TRUE) {
  .Call("gpridge_model_predict_energy_variance_interval", model,
        as.matrix(queries), isTRUE(checked), PACKAGE = "gpridge")
}
#' @export
model_noise_floor_report <- function(model) .Call("gpridge_model_noise_floor_report", model, PACKAGE = "gpridge")
#' @export
model_predict_hessian <- function(model, query) {
  .Call("gpridge_model_predict_hessian", model, as.numeric(query), PACKAGE = "gpridge")
}
#' @export
model_predict_hessian_action <- function(model, query, direction, checked = TRUE) {
  .Call("gpridge_model_predict_hessian_action", model, as.numeric(query),
        as.numeric(direction), isTRUE(checked), PACKAGE = "gpridge")
}
#' @export
model_prediction_supported <- function(model, query, checked = TRUE) {
  .Call("gpridge_model_prediction_supported", model, as.numeric(query),
        isTRUE(checked), PACKAGE = "gpridge")
}
#' @export
model_prediction_factors <- function(model, query, capacity = 1024L) {
  .Call("gpridge_model_prediction_factors", model, as.numeric(query),
        as.integer(capacity), PACKAGE = "gpridge")
}
#' @export
model_fit_iterations <- function(model) .Call("gpridge_model_fit_iterations", model, PACKAGE = "gpridge")
#' @export
model_fit_restarts <- function(model) .Call("gpridge_model_fit_restarts", model, PACKAGE = "gpridge")
#' @export
model_fit_stop_reason <- function(model) .Call("gpridge_model_fit_stop_reason", model, PACKAGE = "gpridge")
#' @export
model_set_rff_features <- function(model, n_features, force_tol_fraction = 0) {
  .Call("gpridge_model_set_rff_features", model, as.integer(n_features),
        as.numeric(force_tol_fraction), PACKAGE = "gpridge")
  invisible(model)
}
#' @export
model_rff_selection <- function(model) .Call("gpridge_model_rff_selection", model, PACKAGE = "gpridge")
#' @export
model_n_lengthscales <- function(model) .Call("gpridge_model_n_lengthscales", model, PACKAGE = "gpridge")
#' @export
model_set_lengthscales <- function(model, values) {
  .Call("gpridge_model_set_lengthscales", model, as.numeric(values), PACKAGE = "gpridge")
  invisible(model)
}
#' @export
model_set_magn_sigma2 <- function(model, value) {
  .Call("gpridge_model_set_magn_sigma2", model, as.numeric(value), PACKAGE = "gpridge")
  invisible(model)
}
#' @export
model_sigma2 <- function(model) .Call("gpridge_model_sigma2", model, PACKAGE = "gpridge")
#' @export
model_set_sigma2 <- function(model, value) {
  .Call("gpridge_model_set_sigma2", model, as.numeric(value), PACKAGE = "gpridge")
  invisible(model)
}
#' @export
model_jitter <- function(model) .Call("gpridge_model_jitter", model, PACKAGE = "gpridge")
#' @export
model_alpha <- function(model, capacity) {
  .Call("gpridge_model_alpha", model, as.integer(capacity), PACKAGE = "gpridge")
}
#' @export
model_tp_prefactor <- function(model) .Call("gpridge_model_tp_prefactor", model, PACKAGE = "gpridge")

#' @export
potential_from_force <- function(force) {
  .Call("gpridge_potential_from_force", .safe_force(force), PACKAGE = "gpridge")
}
#' @export
potential_from_force_with_uncertainty <- function(force) {
  .Call("gpridge_potential_from_force_with_uncertainty", .safe_force(force), PACKAGE = "gpridge")
}
#' @export
potential_force <- function(pot, positions, atomic_numbers, box = NULL) {
  .Call("gpridge_potential_force", pot, as.numeric(positions),
        as.integer(atomic_numbers), .opt_num(box), PACKAGE = "gpridge")
}
#' @export
potential_force_with_uncertainty <- function(pot, positions, atomic_numbers, box = NULL) {
  .Call("gpridge_potential_force_with_uncertainty", pot, as.numeric(positions),
        as.integer(atomic_numbers), .opt_num(box), PACKAGE = "gpridge")
}
#' @export
leps <- function(r) .Call("gpridge_leps", as.numeric(r), PACKAGE = "gpridge")
#' @export
oracle_lj <- function(x, n_atoms, epsilon = 1, sigma = 1) {
  .Call("gpridge_oracle_lj", as.numeric(x), as.integer(n_atoms),
        as.numeric(epsilon), as.numeric(sigma), PACKAGE = "gpridge")
}
#' @export
oracle_muller_brown <- function(xy) .Call("gpridge_oracle_muller_brown", as.numeric(xy), PACKAGE = "gpridge")
#' @export
oracle_leps <- function(r) .Call("gpridge_oracle_leps", as.numeric(r), PACKAGE = "gpridge")

#' @export
neb_request_index_certificate <- function(enable, step = 0) {
  .Call("gpridge_neb_request_index_certificate", isTRUE(enable), as.numeric(step), PACKAGE = "gpridge")
  invisible(NULL)
}
#' @export
neb_request_sidpp <- function(enable) {
  .Call("gpridge_neb_request_sidpp", isTRUE(enable), PACKAGE = "gpridge")
  invisible(NULL)
}
#' @export
neb_search_potential <- function(pot, atomic_numbers, box, reactant, product, n_images,
                                 mode = NULL, max_outer_iter = NULL, conv_tol = NULL,
                                 verbose = NULL) {
  .Call("gpridge_neb_search_potential", pot, as.integer(atomic_numbers),
        as.numeric(box), as.numeric(reactant), as.numeric(product),
        as.integer(n_images), .pick(mode, .neb_modes, "mode"),
        .opt_int(max_outer_iter), .opt_num(conv_tol), .opt_int(verbose), PACKAGE = "gpridge")
}
#' @export
neb_search_gp <- function(oracle, atoms, reactant, product, n_images,
                          mode = "gp_oie", max_outer_iter = NULL, conv_tol = NULL,
                          verbose = NULL) {
  .Call("gpridge_neb_search_gp", .safe_oracle(oracle), atoms,
        as.numeric(reactant), as.numeric(product), as.integer(n_images),
        .pick(mode, .neb_modes, "mode"), .opt_int(max_outer_iter),
        .opt_num(conv_tol), .opt_int(verbose), PACKAGE = "gpridge")
}
#' @export
neb_search_gp_potential <- function(pot, atoms, reactant, product, n_images,
                                    box = NULL, mode = "gp_oie", max_outer_iter = NULL,
                                    conv_tol = NULL, verbose = NULL) {
  .Call("gpridge_neb_search_gp_potential", pot, atoms,
        if (is.null(box)) NULL else as.numeric(box),
        as.numeric(reactant), as.numeric(product), as.integer(n_images),
        .pick(mode, .neb_modes, "mode"), .opt_int(max_outer_iter),
        .opt_num(conv_tol), .opt_int(verbose), PACKAGE = "gpridge")
}
#' @export
neb_search_local_potential <- function(pot, atomic_numbers, reactant, product, n_images,
                                       box = NULL, atoms = NULL,
                                       max_outer_iter = NULL, conv_tol = NULL, verbose = NULL,
                                       initial_sweep = NULL, inner_max = NULL, refit_iters = NULL) {
  .Call("gpridge_neb_local_potential", pot,
        if (is.null(atomic_numbers)) NULL else as.integer(atomic_numbers),
        if (is.null(box)) NULL else as.numeric(box), atoms,
        as.numeric(reactant), as.numeric(product), as.integer(n_images),
        .opt_int(max_outer_iter), .opt_num(conv_tol), .opt_int(verbose),
        .opt_int(initial_sweep), .opt_int(inner_max), .opt_int(refit_iters), PACKAGE = "gpridge")
}
#' @export
neb_search_periodic_potential <- function(pot, atomic_numbers, box, reactant, product, n_images,
                                          atoms = NULL, fmax = NULL, steps = NULL,
                                          verbose = NULL, convergence_norm = NULL) {
  .Call("gpridge_neb_periodic_potential", pot,
        if (is.null(atomic_numbers)) NULL else as.integer(atomic_numbers),
        if (is.null(box)) NULL else as.numeric(box), atoms,
        as.numeric(reactant), as.numeric(product), as.integer(n_images),
        .opt_num(fmax), .opt_int(steps), .opt_int(verbose),
        .pick(convergence_norm, .norms, "convergence_norm"), PACKAGE = "gpridge")
}
#' @export
ocineb_search <- function(oracle, atoms, reactant, product, n_images,
                          mode = "gp_oie", max_outer_iter = NULL, conv_tol = NULL,
                          verbose = NULL, use_mmf = NULL) {
  .Call("gpridge_ocineb_search", .safe_oracle(oracle), atoms,
        as.numeric(reactant), as.numeric(product), as.integer(n_images),
        .pick(mode, .neb_modes, "mode"), .opt_int(max_outer_iter),
        .opt_num(conv_tol), .opt_int(verbose), .opt_int(use_mmf), PACKAGE = "gpridge")
}
#' @export
dimer_search_raw <- function(force, atoms, positions, orientation,
                             force_tol = NULL, report_level = NULL) {
  .Call("gpridge_dimer_search_raw", .safe_force(force), atoms,
        as.numeric(positions), as.numeric(orientation),
        .opt_num(force_tol), .opt_int(report_level), PACKAGE = "gpridge")
}
#' @export
dimer_search_potential <- function(pot, atoms, positions, orientation,
                                   force_tol = NULL, report_level = NULL) {
  .Call("gpridge_dimer_search_potential", pot, atoms,
        as.numeric(positions), as.numeric(orientation),
        .opt_num(force_tol), .opt_int(report_level), PACKAGE = "gpridge")
}
#' @export
minimize <- function(oracle, x_init, atoms, conv_tol = NULL, max_iter = NULL,
                     max_oracle_calls = NULL, verbose = NULL) {
  .Call("gpridge_minimize", .safe_oracle(oracle), as.numeric(x_init), atoms,
        .opt_num(conv_tol), .opt_int(max_iter), .opt_int(max_oracle_calls),
        .opt_int(verbose), PACKAGE = "gpridge")
}

.merge_rules <- c(poe = 0L, gpoe = 1L, bcm = 2L, rbcm = 3L)
.koh_kernels <- c(se = 0L, matern52 = 1L)

.point_matrix <- function(x, what) {
  if (!is.matrix(x)) stop(what, " must be a numeric matrix, one point per row")
  storage.mode(x) <- "double"
  x
}

#' Squared-exponential kernel
#'
#' @param lengths Numeric lengthscales: one for an isotropic kernel, otherwise
#'   one per coordinate.
#' @param variance Signal variance.
#' @return A `gpr_kernel` handle.
#' @export
kernel_se <- function(lengths, variance) {
  .Call("gpridge_kernel_se", as.numeric(lengths), as.numeric(variance),
        PACKAGE = "gpridge")
}

#' Matern-5/2 kernel
#'
#' @param lengths Numeric lengthscales, as for `kernel_se`.
#' @param variance Signal variance.
#' @return A `gpr_kernel` handle.
#' @export
kernel_matern52 <- function(lengths, variance) {
  .Call("gpridge_kernel_matern52", as.numeric(lengths), as.numeric(variance),
        PACKAGE = "gpridge")
}

#' Constant kernel
#'
#' @param variance Constant covariance.
#' @param dimension Input dimension, or `-1` for any.
#' @return A `gpr_kernel` handle.
#' @export
kernel_constant <- function(variance, dimension = -1L) {
  .Call("gpridge_kernel_constant", as.numeric(variance),
        as.integer(dimension), PACKAGE = "gpridge")
}

#' Linear kernel sum_d v_d (x_d - c_d)(y_d - c_d)
#'
#' @param variances Nonnegative weights `v_d`.
#' @param offset Offsets `c_d`, or `NULL` for zero.
#' @return A `gpr_kernel` handle.
#' @export
kernel_linear <- function(variances, offset = NULL) {
  .Call("gpridge_kernel_linear", as.numeric(variances), .opt_num(offset),
        PACKAGE = "gpridge")
}

#' Sum, product and scale of kernels
#'
#' @param left,right,kernel `gpr_kernel` handles. The result shares them.
#' @param scale Finite nonnegative factor.
#' @return A `gpr_kernel` handle.
#' @export
kernel_sum <- function(left, right) {
  .Call("gpridge_kernel_sum", left, right, PACKAGE = "gpridge")
}

#' @rdname kernel_sum
#' @export
kernel_product <- function(left, right) {
  .Call("gpridge_kernel_product", left, right, PACKAGE = "gpridge")
}

#' @rdname kernel_sum
#' @export
kernel_scale <- function(scale, kernel) {
  .Call("gpridge_kernel_scale", as.numeric(scale), kernel, PACKAGE = "gpridge")
}

#' Kernel on selected coordinates
#'
#' @param kernel A `gpr_kernel` handle.
#' @param dims Zero-based coordinate indices, as in the C API.
#' @param ambient_dim Full input dimension, or `-1`.
#' @return A `gpr_kernel` handle.
#' @export
kernel_active_dims <- function(kernel, dims, ambient_dim = -1L) {
  .Call("gpridge_kernel_active_dims", kernel, as.integer(dims),
        as.integer(ambient_dim), PACKAGE = "gpridge")
}

#' Kernel on the moving Cartesian coordinates of one element
#'
#' @param kernel A `gpr_kernel` handle.
#' @param atoms A `gpr_atoms` handle.
#' @param atomic_number Element of the selected atoms.
#' @return A `gpr_kernel` handle.
#' @export
kernel_species_active_dims <- function(kernel, atoms, atomic_number) {
  .Call("gpridge_kernel_species_active_dims", kernel, atoms,
        as.integer(atomic_number), PACKAGE = "gpridge")
}

#' Identity coordinate warp and identity change of variables
#'
#' The R shims pass fixed identity callbacks to `gpr_kernel_warp` and
#' `gpr_kernel_change_of_variables`; R functions are not called back.
#'
#' @param kernel A `gpr_kernel` handle.
#' @param n_in,n_feat Input and feature dimensions.
#' @return A `gpr_kernel` handle.
#' @export
kernel_warp_identity <- function(kernel) {
  .Call("gpridge_kernel_warp_identity", kernel, PACKAGE = "gpridge")
}

#' @rdname kernel_warp_identity
#' @export
kernel_change_of_variables_identity <- function(kernel, n_in, n_feat) {
  .Call("gpridge_kernel_change_vars_identity", kernel, as.integer(n_in),
        as.integer(n_feat), PACKAGE = "gpridge")
}

#' Kernel of the inverse interatomic distances
#'
#' @param kernel A `gpr_kernel` handle on the distance features.
#' @param atoms A `gpr_atoms` handle.
#' @return A `gpr_kernel` handle on the moving Cartesian coordinates.
#' @export
kernel_inverse_distance <- function(kernel, atoms) {
  .Call("gpridge_kernel_inverse_distance", kernel, atoms, PACKAGE = "gpridge")
}

#' Kernel invariant under swapping two coordinates
#'
#' @param kernel A `gpr_kernel` handle.
#' @param i,j Zero-based coordinates to swap.
#' @param dimension Input dimension.
#' @return A `gpr_kernel` handle.
#' @export
kernel_invariant_swap <- function(kernel, i, j, dimension) {
  .Call("gpridge_kernel_invariant_swap", kernel, as.integer(i),
        as.integer(j), as.integer(dimension), PACKAGE = "gpridge")
}

#' Periodized kernel over a set of shifts
#'
#' @param kernel A `gpr_kernel` handle.
#' @param shifts Numeric matrix with one shift vector per row.
#' @return A `gpr_kernel` handle.
#' @export
kernel_periodize <- function(kernel, shifts) {
  .Call("gpridge_kernel_periodize", kernel, .point_matrix(shifts, "shifts"),
        PACKAGE = "gpridge")
}

#' Kernel covariance between two point sets
#'
#' @param kernel A `gpr_kernel` handle.
#' @param left,right Numeric matrices with one point per row and the same
#'   number of columns.
#' @param lc,rc Observation channels: `-1` energy, otherwise the zero-based
#'   gradient coordinate.
#' @return Numeric `nrow(left)` by `nrow(right)` covariance matrix.
#' @export
kernel_covariance <- function(kernel, left, right, lc = -1L, rc = -1L) {
  .Call("gpridge_kernel_covariance", kernel, .point_matrix(left, "left"),
        .point_matrix(right, "right"), as.integer(lc), as.integer(rc),
        PACKAGE = "gpridge")
}

#' Constant prior mean expression
#'
#' @param value Constant mean.
#' @return A `gpr_prior` handle for `model_set_prior`.
#' @export
prior_mean_constant <- function(value) {
  .Call("gpridge_prior_mean_constant", as.numeric(value), PACKAGE = "gpridge")
}

#' Linear prior mean expression
#'
#' @param slope Numeric slope, one entry per coordinate.
#' @param intercept Scalar intercept.
#' @return A `gpr_prior` handle for `model_set_prior`.
#' @export
prior_mean_linear <- function(slope, intercept) {
  .Call("gpridge_prior_mean_linear", as.numeric(slope), as.numeric(intercept),
        PACKAGE = "gpridge")
}

#' Canonical rgpot-surface prior mean expression
#'
#' @param backend Canonical rgpot backend name (for example `"lj"`).
#' @param scale Mean scale factor.
#' @return A `gpr_prior` handle for `model_set_prior`.
#' @export
prior_mean_rgpot <- function(backend, scale = 1.0) {
  .Call("gpridge_prior_mean_rgpot", backend, as.numeric(scale),
        PACKAGE = "gpridge")
}

#' Callback-potential prior mean expression
#'
#' @param pot A `gpr_potential` handle from `potential_from_force`.
#' @param atoms A `gpr_atoms` handle for the potential.
#' @param scale Mean scale factor.
#' @return A `gpr_prior` handle for `model_set_prior`.
#' @export
prior_mean_potential <- function(pot, atoms, scale = 1.0) {
  .Call("gpridge_prior_mean_potential", pot, atoms, as.numeric(scale),
        PACKAGE = "gpridge")
}

#' Kennedy-O'Hagan multifidelity prior expression
#'
#' @param rho Autoregressive scale.
#' @param low_kernel,delta_kernel `gpr_kernel` handles for the low-fidelity
#'   and discrepancy GPs.
#' @return A `gpr_prior` handle for `prior_multifidelity_covariance`; fit
#'   the model itself with `koh_create`.
#' @export
prior_multifidelity <- function(rho, low_kernel, delta_kernel) {
  .Call("gpridge_prior_multifidelity", as.numeric(rho), low_kernel,
        delta_kernel, PACKAGE = "gpridge")
}

#' Prior expression plus a kernel summand
#'
#' @param prior A `gpr_prior` mean expression.
#' @param kernel A `gpr_kernel` handle on the moving Cartesian coordinates,
#'   added to any kernel `prior` already carries.
#' @return A `gpr_prior` handle for `model_set_prior`.
#' @export
prior_with_kernel <- function(prior, kernel) {
  .Call("gpridge_prior_with_kernel", prior, kernel, PACKAGE = "gpridge")
}

#' Replace the prior of a model
#'
#' @param model An initialized `gpr_model`.
#' @param prior A `gpr_prior` handle. The model shares its parts.
#' @return `model`, invisibly.
#' @export
model_set_prior <- function(model, prior) {
  .Call("gpridge_model_set_prior", model, prior, PACKAGE = "gpridge")
  invisible(model)
}

#' Apply a CLI prior merge name to a model
#'
#' @param model An initialized `gpr_model`.
#' @param name `"off"`, `"physics-lj"`, `"physics:<backend>"` and the other
#'   names of `gpr_model_set_prior_merge`.
#' @return `model`, invisibly.
#' @export
model_set_prior_merge <- function(model, name) {
  .Call("gpridge_model_set_prior_merge", model, name, PACKAGE = "gpridge")
  invisible(model)
}

#' Multifidelity prior covariance between two point sets
#'
#' @param prior A `gpr_prior` handle from `prior_multifidelity`.
#' @param left_fidelity,right_fidelity `0` low, `1` high.
#' @param left,right Numeric matrices with one point per row.
#' @param lc,rc Observation channels: `-1` energy, otherwise the zero-based
#'   gradient coordinate.
#' @return Numeric `nrow(left)` by `nrow(right)` covariance matrix.
#' @export
prior_multifidelity_covariance <- function(prior, left_fidelity, right_fidelity,
                                           left, right, lc = -1L, rc = -1L) {
  .Call("gpridge_prior_mf_covariance", prior, as.integer(left_fidelity),
        as.integer(right_fidelity), .point_matrix(left, "left"),
        .point_matrix(right, "right"), as.integer(lc), as.integer(rc),
        PACKAGE = "gpridge")
}

#' Merge Gaussian experts
#'
#' @param rule One of `"poe"`, `"gpoe"`, `"bcm"`, `"rbcm"`.
#' @param means,variances Numeric expert means and variances, equal lengths.
#' @param beta Numeric expert weights or `NULL` for the rule default.
#' @param prior_mean,prior_variance Prior Gaussian for BCM-family rules.
#' @return A list with `mean` and `variance`.
#' @export
prior_merge_experts <- function(rule, means, variances, beta = NULL,
                                prior_mean = 0, prior_variance = 1) {
  .Call("gpridge_prior_merge_experts",
        .pick(rule, .merge_rules, "rule"), as.numeric(means),
        as.numeric(variances), .opt_num(beta), as.numeric(prior_mean),
        as.numeric(prior_variance), PACKAGE = "gpridge")
}

#' Learn simplex expert weights
#'
#' @param targets Numeric target observations, one per row of `means`.
#' @param means,variances Numeric matrices with one row per observation and
#'   one column per expert.
#' @return Numeric weight vector, one entry per expert.
#' @export
prior_learn_expert_weights <- function(targets, means, variances) {
  .Call("gpridge_prior_learn_weights", as.numeric(targets),
        .point_matrix(means, "means"), .point_matrix(variances, "variances"),
        PACKAGE = "gpridge")
}

#' Two-level Kennedy-O'Hagan co-kriging model
#'
#' The MAP objective regularizes the kernel variances and length scales;
#' `rho` and the noise variances are not regularized.
#'
#' @param low_kernel,discrepancy_kernel `"se"` or `"matern52"`.
#' @param ard One length scale per coordinate when `TRUE`.
#' @param learn_rho,learn_noise Learn `rho` and the noise variances.
#' @param rho Initial scale between the levels.
#' @param low_noise_var,high_noise_var Initial noise variances.
#' @return A `gpr_koh` handle.
#' @export
koh_create <- function(low_kernel = "se", discrepancy_kernel = "se",
                       ard = FALSE, learn_rho = TRUE, learn_noise = FALSE,
                       rho = 1.0, low_noise_var = 1e-8, high_noise_var = 1e-8) {
  .Call("gpridge_koh_create", .pick(low_kernel, .koh_kernels, "low_kernel"),
        .pick(discrepancy_kernel, .koh_kernels, "discrepancy_kernel"),
        as.integer(isTRUE(ard)), as.integer(isTRUE(learn_rho)),
        as.integer(isTRUE(learn_noise)), as.numeric(rho),
        as.numeric(low_noise_var), as.numeric(high_noise_var),
        PACKAGE = "gpridge")
}

#' Fit a co-kriging model on sampled low and high data
#'
#' @param koh A `gpr_koh` handle.
#' @param x_low,x_high Numeric matrices with one input per row.
#' @param e_low,e_high Energies, one per row.
#' @param g_low,g_high Gradient matrices of the input dimensions, both or
#'   neither `NULL`.
#' @param optimize Learn the hyperparameters before the fit.
#' @return `koh`, invisibly.
#' @export
koh_fit <- function(koh, x_low, e_low, x_high, e_high, g_low = NULL,
                    g_high = NULL, optimize = TRUE) {
  .Call("gpridge_koh_fit", koh, .point_matrix(x_low, "x_low"),
        as.numeric(e_low),
        if (is.null(g_low)) NULL else .point_matrix(g_low, "g_low"),
        .point_matrix(x_high, "x_high"), as.numeric(e_high),
        if (is.null(g_high)) NULL else .point_matrix(g_high, "g_high"),
        as.integer(isTRUE(optimize)), PACKAGE = "gpridge")
  invisible(koh)
}

#' Fit the high level over the surface mean of a prior
#'
#' @param koh A `gpr_koh` handle.
#' @param prior A `gpr_prior` handle with a surface mean.
#' @param x_high Numeric matrix with one input per row.
#' @param e_high Energies, one per row.
#' @param g_high Gradient matrix of `x_high`'s dimensions, or `NULL`.
#' @param atoms A `gpr_atoms` handle for an rgpot prior, otherwise `NULL`.
#' @param optimize Learn the hyperparameters before the fit.
#' @return `koh`, invisibly.
#' @export
koh_fit_surface <- function(koh, prior, x_high, e_high, g_high = NULL,
                            atoms = NULL, optimize = TRUE) {
  .Call("gpridge_koh_fit_surface", koh, prior, atoms,
        .point_matrix(x_high, "x_high"), as.numeric(e_high),
        if (is.null(g_high)) NULL else .point_matrix(g_high, "g_high"),
        as.integer(isTRUE(optimize)), PACKAGE = "gpridge")
  invisible(koh)
}

#' High-fidelity co-kriging posterior
#'
#' @param koh A fitted `gpr_koh` handle.
#' @param queries Numeric matrix with one point per row.
#' @return A list with `mean`, `variance`, and `gradient` and
#'   `gradient_variance` matrices of the shape of `queries`.
#' @export
koh_predict <- function(koh, queries) {
  .Call("gpridge_koh_predict", koh, .point_matrix(queries, "queries"),
        PACKAGE = "gpridge")
}

#' Current co-kriging scale rho
#'
#' @param koh A `gpr_koh` handle.
#' @return Numeric scalar.
#' @export
koh_rho <- function(koh) {
  .Call("gpridge_koh_rho", koh, PACKAGE = "gpridge")
}

#' Committee of trained models
#'
#' Each gradient component is merged as its own Gaussian, so the merged
#' gradient need not be the gradient of the merged energy.
#'
#' @param rule One of `"poe"`, `"gpoe"`, `"bcm"`, `"rbcm"`.
#' @param weights Expert weights, or `NULL`.
#' @return A `gpr_committee` handle.
#' @export
committee_create <- function(rule = "rbcm", weights = NULL) {
  .Call("gpridge_committee_create", .pick(rule, .merge_rules, "rule"),
        .opt_num(weights), PACKAGE = "gpridge")
}

#' @rdname committee_create
#' @param committee A `gpr_committee` handle.
#' @param model A trained `gpr_model`; the committee shares it.
#' @export
committee_add_model <- function(committee, model) {
  .Call("gpridge_committee_add_model", committee, model, PACKAGE = "gpridge")
  invisible(committee)
}

#' @rdname committee_create
#' @param query Numeric configuration.
#' @export
committee_predict <- function(committee, query) {
  .Call("gpridge_committee_predict", committee, as.numeric(query),
        PACKAGE = "gpridge")
}
