#' Gaussian process saddle searches
#'
#' Calls the installed `libgpr_optim` C library. The solvers stay in that
#' library. The exported wrappers cover C ABI 1.23. A failed library call
#' raises a condition of class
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

.safe_hvp <- function(fn) {
  force(fn)
  function(vector) {
    tryCatch(
      {
        hv <- as.numeric(fn(vector))
        if (length(hv) != length(vector)) {
          stop("the hvp callback length does not match the direction")
        }
        list(ok = TRUE, hv = hv)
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
#' @param use_hssvd_backend Posterior solver: a `GPR_HSSVD_BACKEND_*` value
#'   from [gpr_constants()], passed unchanged, `TRUE` for HSSVD, `FALSE` for
#'   CHOLESKY, or `NULL` for the library default. Any other number is
#'   refused with `GPR_ERR_INVALID_ARG`.
#' @return `model`, invisibly.
#' @export
model_init <- function(model, atoms, max_iter = NULL, report_level = NULL,
                       use_hssvd_backend = NULL) {
  .Call(
    "gpridge_model_init", model, atoms,
    .opt_int(max_iter), .opt_int(report_level), use_hssvd_backend,
    PACKAGE = "gpridge")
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
#' @param bq A `gpr_bq` handle.
#' @param x Numeric coordinates or design matrix.
#' @param y Numeric observations.
#' @param noise_var Numeric observation-noise variances.
#' @return `bq`, invisibly.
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
#' @param bq A `gpr_bq` handle.
#' @param x Numeric coordinates or design matrix.
#' @param y Numeric observations.
#' @param noise_var Numeric observation-noise variances.
#' @param lower Numeric lower corner.
#' @param upper Numeric upper corner.
#' @return `bq`, invisibly.
#' @export
bq_train_bounded <- function(bq, x, y, noise_var, lower, upper) {
  bq_call(bq, "train_bounded", x = as.matrix(x), y = as.numeric(y),
          noise_var = as.numeric(noise_var), lower = as.numeric(lower),
          upper = as.numeric(upper))
  invisible(bq)
}

#' Predict scalar GP means and variances
#' @param bq A `gpr_bq` handle.
#' @param x Numeric coordinates or design matrix.
#' @return The value returned by `gpr_bq_predict_batch_checked`.
#' @export
bq_predict <- function(bq, x) bq_call(bq, "predict", x = as.matrix(x))

#' Integrate the scalar GP over a box
#' @param bq A `gpr_bq` handle.
#' @param lower Numeric lower corner.
#' @param upper Numeric upper corner.
#' @param report Logical; request the full integral report.
#' @return For `report = FALSE`, a list with `mean` and `variance` from
#'   `gpr_bq_integrate_checked`. For `report = TRUE`, a list of the
#'   `gpr_bq_integral_report_t` fields from
#'   `gpr_bq_integrate_report_checked`: `mean`, `variance`, `std_dev`,
#'   `prior_integral_variance`, `explained_variance`,
#'   `mean_shift_variance`, `aleatoric_variance`, `epistemic_variance`,
#'   `hyperparameter_variance`, `loo_calibration_scale`,
#'   `tp_variance_scale`, `condition_number`, `effective_nugget`, and
#'   `quadrature_models`.
#' @export
bq_integrate <- function(bq, lower, upper, report = FALSE) {
  bq_call(bq, if (isTRUE(report)) "integrate_report" else "integrate",
          lower = as.numeric(lower), upper = as.numeric(upper))
}

#' Integrate under a Lebesgue box, a uniform box, or a Gaussian measure
#' @param bq A `gpr_bq` handle.
#' @param kind Integer integration-measure code.
#' @param lower Numeric lower corner.
#' @param upper Numeric upper corner.
#' @param mean Numeric Gaussian mean.
#' @param covariance Numeric Gaussian covariance.
#' @return The value returned by `gpr_bq_integrate_measure_checked`.
#' @export
bq_integrate_measure <- function(bq, kind, lower = numeric(), upper = numeric(),
                                 mean = numeric(), covariance = numeric()) {
  bq_call(bq, "integrate_measure", kind = as.integer(kind),
          lower = as.numeric(lower), upper = as.numeric(upper),
          mean = as.numeric(mean), covariance = as.numeric(covariance))
}

#' Split integral uncertainty by source
#' @param bq A `gpr_bq` handle.
#' @param kind Integer integration-measure code.
#' @param lower Numeric lower corner.
#' @param upper Numeric upper corner.
#' @param mean Numeric Gaussian mean.
#' @param covariance Numeric Gaussian covariance.
#' @return The value returned by `gpr_bq_integrate_uncertainty_checked`.
#' @export
bq_integrate_uncertainty <- function(bq, kind, lower = numeric(),
                                     upper = numeric(), mean = numeric(),
                                     covariance = numeric()) {
  bq_call(bq, "integrate_uncertainty", kind = as.integer(kind),
          lower = as.numeric(lower), upper = as.numeric(upper),
          mean = as.numeric(mean), covariance = as.numeric(covariance))
}

#' Select a Bayes-Sard basis
#' @param bq A `gpr_bq` handle.
#' @param basis Integer Bayes-Sard basis code.
#' @return `bq`, invisibly.
#' @export
bq_set_basis <- function(bq, basis) {
  bq_call(bq, "set_basis", basis = as.integer(basis))
  invisible(bq)
}

#' Free-energy surrogate on collective variables (ABI 1.23)
#'
#' A Gaussian process over a free energy F(s). Point matrices are
#' `n x dimension`, one row per point.
#' @param dimension Number of collective variables.
#' @param model Named overrides of `gpr_model_config_t` fields: `sigma2` and
#'   `jitter_sigma2` add to every F noise variance, `magn_sigma2 > 0` fixes
#'   the signal variance, and `max_iter`, `tol_func`, `tol_sol` and
#'   `report_level` drive the hyperparameter fit.
#' @param config Named overrides of `gpr_fes_config_t` (`kernel`, `ard`).
#' @param grad_noise_var `NULL`, or one variance per collective variable added
#'   to each observed gradient component, in F units squared per variable
#'   unit squared. `NULL` divides `sigma2 + jitter_sigma2` by the squared
#'   spread of the training points along each variable.
#' @return A managed `gpr_fes` handle.
#' @export
fes_create <- function(dimension, model = list(), config = list(),
                       grad_noise_var = NULL) {
  .Call("gpridge_fes_create", as.integer(dimension), model, config,
        if (is.null(grad_noise_var)) NULL else as.numeric(grad_noise_var),
        PACKAGE = "gpridge")
}

#' Defaults of `gpr_fes_config_t` and `gpr_fes_rate_config_t`
#' @export
fes_config_defaults <- function() {
  .Call("gpridge_fes_config_defaults", PACKAGE = "gpridge")
}

#' @rdname fes_config_defaults
#' @export
fes_rate_config_defaults <- function() {
  .Call("gpridge_fes_rate_config_defaults", PACKAGE = "gpridge")
}

#' Dimension and training-point count of a free-energy surrogate
#' @param fes A `gpr_fes` handle.
#' @export
fes_dimension <- function(fes) {
  .Call("gpridge_fes_dimension", fes, PACKAGE = "gpridge")
}

#' @rdname fes_dimension
#' @export
fes_n_observations <- function(fes) {
  .Call("gpridge_fes_n_observations", fes, PACKAGE = "gpridge")
}

#' Noise variances from relative sample weights
#'
#' `reference_variance * max(w) / max(w, min_relative_weight * max(w))`. This
#' treats the variance of each estimate as inversely proportional to its
#' weight and ignores correlation between samples.
#' @export
fes_noise_from_weights <- function(weights, reference_variance,
                                   min_relative_weight) {
  .Call("gpridge_fes_noise_from_weights", as.numeric(weights),
        as.numeric(reference_variance), as.numeric(min_relative_weight),
        PACKAGE = "gpridge")
}

#' Train a free-energy surrogate
#'
#' `grad_F` and `grad_noise_var` (`n x dimension`) and the logical
#' `grad_present` (length `n`) are given together or not at all.
#' @export
fes_train <- function(fes, s, F, F_noise_var = NULL, grad_F = NULL,
                      grad_noise_var = NULL, grad_present = NULL) {
  as_matrix <- function(x) if (is.null(x)) NULL else {
    x <- as.matrix(x)
    storage.mode(x) <- "double"
    x
  }
  .Call("gpridge_fes_train", fes, as_matrix(s), as.numeric(F),
        if (is.null(F_noise_var)) NULL else as.numeric(F_noise_var),
        as_matrix(grad_F), as_matrix(grad_noise_var),
        if (is.null(grad_present)) NULL else as.logical(grad_present),
        PACKAGE = "gpridge")
  invisible(fes)
}

#' Posterior mean, gradient and latent variance of F
#' @return A list with `mean`, and `gradient` (`n x dimension`) and
#'   `variance` when requested, else `NULL`.
#' @export
fes_predict <- function(fes, s, gradient = FALSE, variance = FALSE) {
  s <- as.matrix(s)
  storage.mode(s) <- "double"
  .Call("gpridge_fes_predict", fes, s, isTRUE(gradient), isTRUE(variance),
        PACKAGE = "gpridge")
}

#' Posterior-sampled Kramers rate along a path
#'
#' `reactant` and `product` are 1-based row indices of `path`. `diffusion`
#' is the diagonal of the diffusion tensor, one entry per collective
#' variable. `config` holds overrides of `gpr_fes_rate_config_t`; `beta` is
#' required.
#' @export
fes_rate_path <- function(fes, path, reactant, product, diffusion,
                          config = list()) {
  path <- as.matrix(path)
  storage.mode(path) <- "double"
  .Call("gpridge_fes_rate_path", fes, path, as.integer(reactant),
        as.integer(product), as.double(diffusion), config,
        PACKAGE = "gpridge")
}

#' Enum constants of the gpr_optim C API
#'
#' @return Named integer constants of the C API.
#' @export
gpr_constants <- function() {
  list(
    GPR_C_ABI_MAJOR = 1L,
    GPR_C_ABI_MINOR = 23L,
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
    GPR_ERR_OUT_OF_SUPPORT = -12L,
    GPR_ERR_UNIT_MISMATCH = -13L,
    GPR_ERR_INTERNAL = -99L,
    GPR_OPT_SCG = 0L,
    GPR_OPT_FACTORIZED = 2L,
    GPR_HSSVD_BACKEND_DEFAULT = 0L,
    GPR_HSSVD_BACKEND_HSSVD = 1L,
    GPR_HSSVD_BACKEND_CHOLESKY = 2L,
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
    GPR_NEB_MODEL_NOISE_FLOOR = 2L,
    GPR_ENERGY_UNIT_NATIVE = 0L,
    GPR_ENERGY_UNIT_EV = 1L,
    GPR_ENERGY_UNIT_HARTREE = 2L,
    GPR_ENERGY_UNIT_KCAL_PER_MOL = 3L,
    GPR_ENERGY_UNIT_KJ_PER_MOL = 4L,
    GPR_LENGTH_UNIT_NATIVE = 0L,
    GPR_LENGTH_UNIT_ANGSTROM = 1L,
    GPR_LENGTH_UNIT_BOHR = 2L,
    GPR_LENGTH_UNIT_NANOMETER = 3L,
    GPR_HTST_REFINED = 0L,
    GPR_HTST_MEASURED = 1L,
    GPR_HTST_SURROGATE = 2L,
    GPR_HTST_MINIMUM = 0L,
    GPR_HTST_SADDLE = 1L,
    GPR_HTST_OK = 0L,
    GPR_HTST_NOT_CONVERGED = 1L,
    GPR_HTST_WRONG_INDEX = 2L,
    GPR_HTST_UNAVAILABLE = 3L,
    GPR_HTST_SOURCE_REFINED = 0L,
    GPR_HTST_SOURCE_MEASURED = 1L,
    GPR_HTST_SOURCE_STENCIL = 2L,
    GPR_HTST_SOURCE_SURROGATE = 3L,
    GPR_HTST_SOURCE_CONDITIONED = 4L,
    GPR_HTST_REACTANT = 0L,
    GPR_HTST_TRANSITION = 1L,
    GPR_HTST_PRODUCT = 2L,
    GPR_HTST_OMEGA_EV_ANGSTROM_AMU = 9.82269385e13
  )
}

#' Version components.
#' @return The value returned by `gpr_version_components`.
#' @export
version_components <- function() .Call("gpridge_version_components", PACKAGE = "gpridge")
#' ABI version of the loaded library.
#' @return The value returned by `gpr_abi_version`.
#' @export
abi_version <- function() .Call("gpridge_abi_version", PACKAGE = "gpridge")
#' TRUE when the loaded library implements the requested ABI (same major,
#' library minor at least `minor`). Otherwise raises `gpridge_error`.
#' @param major ABI major version.
#' @param minor ABI minor version.
#' @return `TRUE`.
#' @export
abi_check_version <- function(major, minor) {
  .Call("gpridge_abi_check_version", as.integer(major), as.integer(minor), PACKAGE = "gpridge")
}
#' Thread-local error message from last failing call.
#' @return The value returned by `gpr_last_error`.
#' @export
last_error <- function() .Call("gpridge_last_error", PACKAGE = "gpridge")
#' Copy of the thread-local error message.
#' @param capacity Bytes available for the copy. A non-positive value returns
#'   the length and an empty string.
#' @return A list with `length`, the message length without the terminator,
#'   and `text`, the copied message. `length` at least `capacity` means
#'   `text` was truncated.
#' @export
last_error_copy <- function(capacity = 256L) {
  .Call("gpridge_last_error_copy", as.integer(capacity), PACKAGE = "gpridge")
}
#' Status of the last call on this thread that failed (ABI 1.1), like errno: a
#' constructor that returns NULL leaves its reason here.
#' @return The value returned by `gpr_last_status`.
#' @export
last_status <- function() .Call("gpridge_last_status", PACKAGE = "gpridge")
#' TRUE when the compiled linalg backend requires MPI to be initialised
#' before any GPR call (for example ScaLAPACK).
#' @return A logical.
#' @export
backend_requires_mpi <- function() .Call("gpridge_backend_requires_mpi", PACKAGE = "gpridge")
#' TRUE when MPI_Init has been called on this process (queries
#' MPI_Initialized).
#' @return A logical.
#' @export
mpi_initialized <- function() .Call("gpridge_mpi_initialized", PACKAGE = "gpridge")
#' Returns the MPI rank in MPI_COMM_WORLD on this process, or 0 if MPI is not
#' initialised / not compiled in.
#' @return The value returned by `gpr_mpi_world_rank`.
#' @export
mpi_world_rank <- function() .Call("gpridge_mpi_world_rank", PACKAGE = "gpridge")
#' Returns the MPI size of MPI_COMM_WORLD on this process, or 1 if MPI is not
#' initialised / not compiled in.
#' @return The value returned by `gpr_mpi_world_size`.
#' @export
mpi_world_size <- function() .Call("gpridge_mpi_world_size", PACKAGE = "gpridge")
#' Returns the OpenMP thread budget for this process (omp_get_max_threads).
#' @return The value returned by `gpr_omp_max_threads`.
#' @export
omp_max_threads <- function() .Call("gpridge_omp_max_threads", PACKAGE = "gpridge")
#' Select the distributed factorization: "reproducible" (tile-ordered kernels,
#' the same bits at every rank and thread count; the default) or "library"
#' (ScaLAPACK or SLATE routines with threaded BLAS).
#' @param mode Mode name or integer code.
#' @return `NULL`, invisibly.
#' @export
set_linalg_mode <- function(mode) {
  .Call("gpridge_set_linalg_mode", as.character(mode), PACKAGE = "gpridge")
  invisible(NULL)
}
#' Dense linear-algebra thread count (>= 1).
#' @param threads Thread count.
#' @return `NULL`, invisibly.
#' @export
set_linalg_threads <- function(threads) {
  .Call("gpridge_set_linalg_threads", as.integer(threads), PACKAGE = "gpridge")
  invisible(NULL)
}
#' A true value selects Eigen's factor and triangular solves for the next
#' train.
#' @param enabled Logical switch.
#' @return `NULL`, invisibly.
#' @export
set_library_serial <- function(enabled) {
  .Call("gpridge_set_library_serial", isTRUE(enabled), PACKAGE = "gpridge")
  invisible(NULL)
}
#' Select the product the training matrices use. NULL or "" selects the native
#' backend; "scheme2:fp64[...]" or "scheme2:int8[...]" an in-process Scheme II
#' engine (options :moduli=N :bits=B :provider=mkl|onednn|builtin
#' :library=PATH, :provider=cuda for the device engine); any other string is
#' the path of a library implementing gpr_training_product_*_v1.
#' @param spec Training-product specification.
#' @return `NULL`, invisibly.
#' @export
set_training_product <- function(spec) {
  .Call("gpridge_set_training_product", as.character(spec), PACKAGE = "gpridge")
  invisible(NULL)
}
#' TRUE when a Scheme II engine or a product library is selected.
#' @return A logical.
#' @export
training_product_configured <- function() {
  .Call("gpridge_training_product_configured", PACKAGE = "gpridge")
}
#' Check that the AOTInductor model package at path (a .pt2) runs on this
#' host's CPU before anything loads it.
#' @param path Filesystem path.
#' @return The value returned by `gpr_check_model_package`.
#' @export
check_model_package <- function(path) {
  .Call("gpridge_check_model_package", as.character(path), PACKAGE = "gpridge")
}
#' Zero the train-phase walls. The next train or predict accumulates into a
#' fresh sample.
#' @return `NULL`, invisibly.
#' @export
train_phase_reset <- function() {
  .Call("gpridge_train_phase_reset", PACKAGE = "gpridge")
  invisible(NULL)
}
#' Read the walls accumulated since the last reset.
#' @return The value returned by `gpr_train_phase_read`.
#' @export
train_phase_read <- function() .Call("gpridge_train_phase_read", PACKAGE = "gpridge")
#' Read the leaves that sit beside the five train walls.
#' @return The value returned by `gpr_train_phase_read_leaves`.
#' @export
train_phase_read_leaves <- function() .Call("gpridge_train_phase_read_leaves", PACKAGE = "gpridge")

#' Default atoms configuration.
#' @return The value returned by `gpr_atoms_config_defaults`.
#' @export
atoms_config_defaults <- function() .Call("gpridge_atoms_config_defaults", PACKAGE = "gpridge")
#' Convenience: N identical moving atoms, one pair type.
#' @param n_atoms Number of atoms.
#' @return The value returned by `gpr_atoms_simple`.
#' @export
atoms_simple_config <- function(n_atoms) .Call("gpridge_atoms_simple_config", as.integer(n_atoms), PACKAGE = "gpridge")
#' Library defaults of every gpr_model_config_t field.
#' @return The value returned by `gpr_model_config_defaults`.
#' @export
model_config_defaults <- function() .Call("gpridge_model_config_defaults", PACKAGE = "gpridge")
#' Library defaults of every gpr_dimer_config_t field.
#' @return The value returned by `gpr_dimer_config_defaults`.
#' @export
dimer_config_defaults <- function() .Call("gpridge_dimer_config_defaults", PACKAGE = "gpridge")
#' Library defaults of every gpr_neb_config_t field.
#' @return The value returned by `gpr_neb_config_defaults`.
#' @export
neb_config_defaults <- function() .Call("gpridge_neb_config_defaults", PACKAGE = "gpridge")
#' Library defaults of every gpr_local_band_config_t field (ABI 1.6).
#' @return The value returned by `gpr_local_band_config_defaults`.
#' @export
local_band_config_defaults <- function() .Call("gpridge_local_band_config_defaults", PACKAGE = "gpridge")
#' Library defaults of every gpr_periodic_band_config_t field (ABI 1.7).
#' @return The value returned by `gpr_periodic_band_config_defaults`.
#' @export
periodic_band_config_defaults <- function() .Call("gpridge_periodic_band_config_defaults", PACKAGE = "gpridge")
#' Library defaults of every gpr_minimize_config_t field.
#' @return The value returned by `gpr_minimize_config_defaults`.
#' @export
minimize_config_defaults <- function() .Call("gpridge_minimize_config_defaults", PACKAGE = "gpridge")
#' Library defaults of every gpr_ocineb_config_t field (ABI 1.2).
#' @return The value returned by `gpr_ocineb_config_defaults`.
#' @export
ocineb_config_defaults <- function() .Call("gpridge_ocineb_config_defaults", PACKAGE = "gpridge")

#' Query model type.
#' @param model A `gpr_model` handle.
#' @return The value returned by `gpr_model_type`.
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
#' Predict energy, gradient, and variance in one call.
#' @param model A `gpr_model` handle.
#' @param query Numeric query position.
#' @param checked Whether to use the extent-checked C entry point.
#' @return The value returned by `gpr_model_predict_full`.
#' @export
model_predict_full <- function(model, query, checked = TRUE) {
  .Call("gpridge_model_predict_full", model, as.numeric(query), isTRUE(checked), PACKAGE = "gpridge")
}
#' Batch prediction at multiple query points. var_E_out and var_G_out may be
#' NULL to skip variance.
#' @param model A `gpr_model` handle.
#' @param queries Numeric query positions, one row per query.
#' @param with_variance Logical; include predictive variance.
#' @param checked Whether to use the extent-checked C entry point.
#' @return The value returned by `gpr_model_predict_batch`.
#' @export
model_predict_batch <- function(model, queries, with_variance = TRUE, checked = TRUE) {
  .Call("gpridge_model_predict_batch", model, as.matrix(queries),
        isTRUE(with_variance), isTRUE(checked), PACKAGE = "gpridge")
}
#' Certified energy-variance enclosure [lower, upper] for each query (ABI
#' 1.14).
#' @param model A `gpr_model` handle.
#' @param queries Numeric query positions, one row per query.
#' @param checked Whether to use the extent-checked C entry point.
#' @return The value returned by `gpr_model_predict_energy_variance_interval`.
#' @export
model_predict_energy_variance_interval <- function(model, queries, checked = TRUE) {
  .Call("gpridge_model_predict_energy_variance_interval", model,
        as.matrix(queries), isTRUE(checked), PACKAGE = "gpridge")
}
#' Report the condition-floored noise and certificate gap of a trained model
#' (ABI 1.14).
#' @param model A `gpr_model` handle.
#' @return The value returned by `gpr_model_get_noise_floor_report`.
#' @export
model_noise_floor_report <- function(model) .Call("gpridge_model_noise_floor_report", model, PACKAGE = "gpridge")
#' Dense Hessian of the posterior mean at a query point.
#' @param model A `gpr_model` handle.
#' @param query Numeric query position.
#' @return The value returned by `gpr_model_predict_hessian`.
#' @export
model_predict_hessian <- function(model, query) {
  .Call("gpridge_model_predict_hessian", model, as.numeric(query), PACKAGE = "gpridge")
}
#' One action of the prepared posterior-mean Hessian (ABI 1.8): Hv_out =
#' H(R_query) v.
#' @param model A `gpr_model` handle.
#' @param query Numeric query position.
#' @param direction Numeric Hessian-vector direction.
#' @param checked Whether to use the extent-checked C entry point.
#' @return The value returned by `gpr_model_predict_hessian_action`.
#' @export
model_predict_hessian_action <- function(model, query, direction, checked = TRUE) {
  .Call("gpridge_model_predict_hessian_action", model, as.numeric(query),
        as.numeric(direction), isTRUE(checked), PACKAGE = "gpridge")
}
#' Whether the trained prediction kernel supports a query (ABI 1.12).
#' @param model A `gpr_model` handle.
#' @param query Numeric query position.
#' @param checked Whether to use the extent-checked C entry point.
#' @return The value returned by `gpr_model_prediction_supported`.
#' @export
model_prediction_supported <- function(model, query, checked = TRUE) {
  .Call("gpridge_model_prediction_supported", model, as.numeric(query),
        isTRUE(checked), PACKAGE = "gpridge")
}
#' Factors of one trained energy prediction. energy is the library prediction.
#' @param model A `gpr_model` handle.
#' @param query Numeric query position.
#' @param capacity Buffer capacity.
#' @return The value returned by `gpr_model_prediction_factors`.
#' @export
model_prediction_factors <- function(model, query, capacity = 1024L) {
  .Call("gpridge_model_prediction_factors", model, as.numeric(query),
        as.integer(capacity), PACKAGE = "gpridge")
}
#' Iterations the last train ran, or -1 when the model is missing.
#' @param model A `gpr_model` handle.
#' @return The value returned by `gpr_model_fit_iterations`.
#' @export
model_fit_iterations <- function(model) .Call("gpridge_model_fit_iterations", model, PACKAGE = "gpridge")
#' Restarts the last train needed (ABI 1.15).
#' gpr_model_train_marginal_likelihood_checked restarts once when its first
#' start fails to converge and reports 1; every other train reports 0.
#' @param model A `gpr_model` handle.
#' @return The value returned by `gpr_model_fit_restarts`.
#' @export
model_fit_restarts <- function(model) .Call("gpridge_model_fit_restarts", model, PACKAGE = "gpridge")
#' Why the last train stopped, as a static string. "tolerances", "gradient",
#' "budget" or "numerical" after SCG; "budget" or "library" after another
#' optimiser; "unset" before any train has run; "missing" for a NULL handle.
#' @param model A `gpr_model` handle.
#' @return The value returned by `gpr_model_fit_stop_reason`.
#' @export
model_fit_stop_reason <- function(model) .Call("gpridge_model_fit_stop_reason", model, PACKAGE = "gpridge")
#' Set the random-feature count or turn held-out selection on (ABI 1.9).
#' @param model A `gpr_model` handle.
#' @param n_features Random-feature count.
#' @param force_tol_fraction Force-tolerance fraction used by automatic
#'   selection.
#' @return `model`, invisibly.
#' @export
model_set_rff_features <- function(model, n_features, force_tol_fraction = 0) {
  .Call("gpridge_model_set_rff_features", model, as.integer(n_features),
        as.numeric(force_tol_fraction), PACKAGE = "gpridge")
  invisible(model)
}
#' Copy the stored selection. Before a train this is the empty report.
#' @param model A `gpr_model` handle.
#' @return The value returned by `gpr_model_get_rff_selection`.
#' @export
model_rff_selection <- function(model) .Call("gpridge_model_rff_selection", model, PACKAGE = "gpridge")
#' Enable or disable rigid-motion nullspace deflation on training factorizations (ABI 1.22).
#' @param model A `gpr_model` handle.
#' @param enabled Logical switch.
#' @return `model`, invisibly.
#' @export
model_set_rigid_null_deflation <- function(model, enabled) {
  .Call("gpridge_model_set_rigid_null_deflation", model, as.logical(enabled),
        PACKAGE = "gpridge")
  invisible(model)
}
#' Return whether rigid-motion nullspace deflation is enabled (ABI 1.22).
#' @param model A `gpr_model` handle.
#' @return A logical.
#' @export
model_rigid_null_deflation <- function(model) {
  .Call("gpridge_model_rigid_null_deflation", model, PACKAGE = "gpridge")
}
#' Number of kernel lengthscale parameters.
#' @param model A `gpr_model` handle.
#' @return The value returned by `gpr_model_n_lengthscales`.
#' @export
model_n_lengthscales <- function(model) .Call("gpridge_model_n_lengthscales", model, PACKAGE = "gpridge")
#' Set lengthscale values.
#' @param model A `gpr_model` handle.
#' @param values Numeric values.
#' @return `model`, invisibly.
#' @export
model_set_lengthscales <- function(model, values) {
  .Call("gpridge_model_set_lengthscales", model, as.numeric(values), PACKAGE = "gpridge")
  invisible(model)
}
#' Set signal variance.
#' @param model A `gpr_model` handle.
#' @param value Numeric value.
#' @return `model`, invisibly.
#' @export
model_set_magn_sigma2 <- function(model, value) {
  .Call("gpridge_model_set_magn_sigma2", model, as.numeric(value), PACKAGE = "gpridge")
  invisible(model)
}
#' Get physical output-noise variance (sigma2).
#' @param model A `gpr_model` handle.
#' @return The value returned by `gpr_model_get_sigma2`.
#' @export
model_sigma2 <- function(model) .Call("gpridge_model_sigma2", model, PACKAGE = "gpridge")
#' Set a positive finite physical output-noise variance and refresh a trained
#' model's noise-dependent posterior state.
#' @param model A `gpr_model` handle.
#' @param value Numeric value.
#' @return `model`, invisibly.
#' @export
model_set_sigma2 <- function(model, value) {
  .Call("gpridge_model_set_sigma2", model, as.numeric(value), PACKAGE = "gpridge")
  invisible(model)
}
#' Get the initialized model's numerical diagonal jitter variance.
#' @param model A `gpr_model` handle.
#' @return The value returned by `gpr_model_get_jitter`.
#' @export
model_jitter <- function(model) .Call("gpridge_model_jitter", model, PACKAGE = "gpridge")
#' Select the posterior solver for the next train (ABI 1.19).
#' @param model A `gpr_model` handle.
#' @param enabled Logical switch.
#' @return `model`, invisibly.
#' @export
model_set_hssvd_backend <- function(model, enabled) {
  .Call("gpridge_model_set_hssvd_backend", model, enabled, PACKAGE = "gpridge")
  invisible(model)
}
#' TRUE unless the selected posterior solver is Cholesky (ABI 1.19).
#' @param model A `gpr_model` handle.
#' @return A logical.
#' @export
model_hssvd_backend <- function(model) {
  .Call("gpridge_model_hssvd_backend", model, PACKAGE = "gpridge")
}
#' Get posterior mean weights (alpha vector). Size = n_obs * (1 + n_coords).
#' @param model A `gpr_model` handle.
#' @param capacity Buffer capacity.
#' @return The value returned by `gpr_model_get_alpha`.
#' @export
model_alpha <- function(model, capacity) {
  .Call("gpridge_model_alpha", model, as.integer(capacity), PACKAGE = "gpridge")
}
#' TP-specific: get signal variance prefactor (valid after training).
#' @param model A `gpr_model` handle.
#' @return The value returned by `gpr_model_tp_prefactor`.
#' @export
model_tp_prefactor <- function(model) .Call("gpridge_model_tp_prefactor", model, PACKAGE = "gpridge")

#' Wrap a plain force callback (the gpr_dimer_search signature) as a potential
#' handle (ABI 1.1).
#' @param force Force callback.
#' @return The value returned by `gpr_potential_from_force`.
#' @export
potential_from_force <- function(force) {
  .Call("gpridge_potential_from_force", .safe_force(force), PACKAGE = "gpridge")
}
#' Wrap a C force-with-uncertainty callback as a PotentialWrapper.
#' @param force Force callback.
#' @return The value returned by `gpr_potential_from_force_with_uncertainty`.
#' @export
potential_from_force_with_uncertainty <- function(force) {
  .Call("gpridge_potential_from_force_with_uncertainty", .safe_force(force), PACKAGE = "gpridge")
}
#' Evaluate energy, forces, and the energy-noise RMS.
#' @param pot A potential handle.
#' @param positions Numeric positions.
#' @param atomic_numbers Integer atomic numbers.
#' @param box Numeric cell matrix of length 9.
#' @return A list with `energy`, `forces`, and `energy_noise_rms`.
#' @export
potential_force <- function(pot, positions, atomic_numbers, box = NULL) {
  .Call("gpridge_potential_force", pot, as.numeric(positions),
        as.integer(atomic_numbers), .opt_num(box), PACKAGE = "gpridge")
}
#' Evaluate energy, forces, and both uncertainty channels.
#' @param pot A potential handle.
#' @param positions Numeric positions.
#' @param atomic_numbers Integer atomic numbers.
#' @param box Numeric cell matrix of length 9.
#' @return The value returned by `gpr_potential_force_with_uncertainty`.
#' @export
potential_force_with_uncertainty <- function(pot, positions, atomic_numbers, box = NULL) {
  .Call("gpridge_potential_force_with_uncertainty", pot, as.numeric(positions),
        as.integer(atomic_numbers), .opt_num(box), PACKAGE = "gpridge")
}
#' LEPS collinear potential
#'
#' Wraps `gpr_potential_leps`. `r` is `c(r_AB, r_BC)` and `gradient` is
#' `c(dE/dr_AB, dE/dr_BC)`.
#' @param r Numeric coordinates of length 2.
#' @return A list with `energy` and `gradient` from `gpr_potential_leps`.
#' @export
leps <- function(r) .Call("gpridge_leps", as.numeric(r), PACKAGE = "gpridge")
#' Oracle adapter for the Lennard-Jones potential.
#' @param x Numeric coordinates or design matrix.
#' @param n_atoms Number of atoms.
#' @param epsilon Lennard-Jones energy scale.
#' @param sigma Lennard-Jones length scale.
#' @return A list with `energy` and `gradient`.
#' @export
oracle_lj <- function(x, n_atoms, epsilon = 1, sigma = 1) {
  .Call("gpridge_oracle_lj", as.numeric(x), as.integer(n_atoms),
        as.numeric(epsilon), as.numeric(sigma), PACKAGE = "gpridge")
}
#' Oracle adapter for Muller-Brown.
#' @param xy Numeric coordinates.
#' @return A list with `energy` and `gradient`.
#' @export
oracle_muller_brown <- function(xy) .Call("gpridge_oracle_muller_brown", as.numeric(xy), PACKAGE = "gpridge")
#' Oracle adapter for LEPS.
#' @param r Numeric coordinates.
#' @return A list with `energy` and `gradient`.
#' @export
oracle_leps <- function(r) .Call("gpridge_oracle_leps", as.numeric(r), PACKAGE = "gpridge")

#' Ask the next NEB search on this thread to certify the stopped band (ABI
#' 1.6).
#' @param enable Logical switch.
#' @param step Certificate step.
#' @return `NULL`, invisibly.
#' @export
neb_request_index_certificate <- function(enable, step = 0) {
  .Call("gpridge_neb_request_index_certificate", isTRUE(enable), as.numeric(step), PACKAGE = "gpridge")
  invisible(NULL)
}
#' Select the IDPP initializer for the next NEB search on this thread (ABI
#' 1.16).
#' @param enable Logical switch.
#' @return `NULL`, invisibly.
#' @export
neb_request_sidpp <- function(enable) {
  .Call("gpridge_neb_request_sidpp", isTRUE(enable), PACKAGE = "gpridge")
  invisible(NULL)
}
#' Choose the true-oracle Hessian stencil for the next non-local NEB search
#' on this thread (ABI 1.21).
#'
#' `mode` 0 is full, every Cartesian coordinate, and `mode` 1 is vibrational.
#' Any other value raises `gpridge_error`. The request is consumed by that
#' search. A local or periodic band takes the choice from its band config
#' instead, and still consumes the request.
#' @param mode `0` for the full stencil or `1` for the vibrational stencil.
#' @return `NULL`, invisibly.
#' @export
neb_request_vibrational_stencil <- function(mode) {
  .Call("gpridge_neb_request_vibrational_stencil", as.integer(mode), PACKAGE = "gpridge")
  invisible(NULL)
}
#' gpr_neb_search over a PotentialWrapper. n_coords must be a positive
#' multiple of 3, and atomic_nrs, box, both endpoints and config must be
#' non-NULL.
#' @param pot A potential handle.
#' @param atomic_numbers Integer atomic numbers.
#' @param box Numeric cell matrix of length 9.
#' @param reactant Numeric reactant coordinates.
#' @param product Numeric product coordinates.
#' @param n_images Number of images.
#' @param mode Mode name or integer code.
#' @param max_outer_iter Outer iteration budget.
#' @param conv_tol Force convergence threshold.
#' @param verbose Logical or integer verbosity.
#' @return The value returned by `gpr_neb_search_potential`.
#' @export
neb_search_potential <- function(pot, atomic_numbers, box, reactant, product, n_images,
                                 mode = NULL, max_outer_iter = NULL, conv_tol = NULL,
                                 verbose = NULL) {
  .Call("gpridge_neb_search_potential", pot, as.integer(atomic_numbers),
        as.numeric(box), as.numeric(reactant), as.numeric(product),
        as.integer(n_images), .pick(mode, .neb_modes, "mode"),
        .opt_int(max_outer_iter), .opt_num(conv_tol), .opt_int(verbose), PACKAGE = "gpridge")
}
#' GP-accelerated NEB (ABI 1.2): the band relaxes on a GP surrogate of the
#' oracle and the oracle evaluates the images the acquisition selects.
#' @param oracle Energy and gradient callback.
#' @param atoms A `gpr_atoms` handle.
#' @param reactant Numeric reactant coordinates.
#' @param product Numeric product coordinates.
#' @param n_images Number of images.
#' @param mode Mode name or integer code.
#' @param max_outer_iter Outer iteration budget.
#' @param conv_tol Force convergence threshold.
#' @param verbose Logical or integer verbosity.
#' @return The value returned by `gpr_neb_search_gp`.
#' @export
neb_search_gp <- function(oracle, atoms, reactant, product, n_images,
                          mode = "gp_oie", max_outer_iter = NULL, conv_tol = NULL,
                          verbose = NULL) {
  .Call("gpridge_neb_search_gp", .safe_oracle(oracle), atoms,
        as.numeric(reactant), as.numeric(product), as.integer(n_images),
        .pick(mode, .neb_modes, "mode"), .opt_int(max_outer_iter),
        .opt_num(conv_tol), .opt_int(verbose), PACKAGE = "gpridge")
}
#' gpr_neb_search_gp over a PotentialWrapper handle (ABI 1.2).
#' @param pot A potential handle.
#' @param atoms A `gpr_atoms` handle.
#' @param reactant Numeric reactant coordinates.
#' @param product Numeric product coordinates.
#' @param n_images Number of images.
#' @param box Numeric cell matrix of length 9.
#' @param mode Mode name or integer code.
#' @param max_outer_iter Outer iteration budget.
#' @param conv_tol Force convergence threshold.
#' @param verbose Logical or integer verbosity.
#' @return The value returned by `gpr_neb_search_gp_potential`.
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
#' gpr_neb_search_local over a PotentialWrapper (ABI 1.6).
#' @param pot A potential handle.
#' @param atomic_numbers Integer atomic numbers.
#' @param reactant Numeric reactant coordinates.
#' @param product Numeric product coordinates.
#' @param n_images Number of images.
#' @param box Numeric cell matrix of length 9.
#' @param atoms A `gpr_atoms` handle.
#' @param max_outer_iter Outer iteration budget.
#' @param conv_tol Force convergence threshold.
#' @param verbose Logical or integer verbosity.
#' @param initial_sweep Argument `initial_sweep`.
#' @param inner_max Argument `inner_max`.
#' @param refit_iters Argument `refit_iters`.
#' @return The value returned by `gpr_neb_search_local_potential`.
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
#' gpr_neb_search_periodic over a PotentialWrapper (ABI 1.7).
#' @param pot A potential handle.
#' @param atomic_numbers Integer atomic numbers.
#' @param box Numeric cell matrix of length 9.
#' @param reactant Numeric reactant coordinates.
#' @param product Numeric product coordinates.
#' @param n_images Number of images.
#' @param atoms A `gpr_atoms` handle.
#' @param fmax Force convergence threshold.
#' @param steps Iteration budget.
#' @param verbose Logical or integer verbosity.
#' @param convergence_norm Argument `convergence_norm`.
#' @return The value returned by `gpr_neb_search_periodic_potential`.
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
#' GP-NEB with interleaved dimer bursts on the climbing image (ABI 1.2), the
#' band-to-dimer handover of gprn.
#' @param oracle Energy and gradient callback.
#' @param atoms A `gpr_atoms` handle.
#' @param reactant Numeric reactant coordinates.
#' @param product Numeric product coordinates.
#' @param n_images Number of images.
#' @param mode Mode name or integer code.
#' @param max_outer_iter Outer iteration budget.
#' @param conv_tol Force convergence threshold.
#' @param verbose Logical or integer verbosity.
#' @param use_mmf Argument `use_mmf`.
#' @return The value returned by `gpr_ocineb_search`.
#' @export
ocineb_search <- function(oracle, atoms, reactant, product, n_images,
                          mode = "gp_oie", max_outer_iter = NULL, conv_tol = NULL,
                          verbose = NULL, use_mmf = NULL) {
  .Call("gpridge_ocineb_search", .safe_oracle(oracle), atoms,
        as.numeric(reactant), as.numeric(product), as.integer(n_images),
        .pick(mode, .neb_modes, "mode"), .opt_int(max_outer_iter),
        .opt_num(conv_tol), .opt_int(verbose), .opt_int(use_mmf), PACKAGE = "gpridge")
}
#' GP-accelerated dimer saddle point search.
#' @param force Force callback.
#' @param atoms A `gpr_atoms` handle.
#' @param positions Numeric positions.
#' @param orientation Numeric dimer orientation.
#' @param force_tol Force convergence threshold.
#' @param report_level Integer report level.
#' @return The value returned by `gpr_dimer_search`.
#' @export
dimer_search_raw <- function(force, atoms, positions, orientation,
                             force_tol = NULL, report_level = NULL) {
  .Call("gpridge_dimer_search_raw", .safe_force(force), atoms,
        as.numeric(positions), as.numeric(orientation),
        .opt_num(force_tol), .opt_int(report_level), PACKAGE = "gpridge")
}
#' Same as gpr_dimer_search, but takes a PotentialWrapper handle.
#' @param pot A potential handle.
#' @param atoms A `gpr_atoms` handle.
#' @param positions Numeric positions.
#' @param orientation Numeric dimer orientation.
#' @param force_tol Force convergence threshold.
#' @param report_level Integer report level.
#' @return The value returned by `gpr_dimer_search_potential`.
#' @export
dimer_search_potential <- function(pot, atoms, positions, orientation,
                                   force_tol = NULL, report_level = NULL) {
  .Call("gpridge_dimer_search_potential", pot, atoms,
        as.numeric(positions), as.numeric(orientation),
        .opt_num(force_tol), .opt_int(report_level), PACKAGE = "gpridge")
}
#' Set the inner surrogate L-BFGS step cap for the next gpr_minimize call on
#' this thread (ABI 1.18).
#' @param max_inner_steps Argument `max_inner_steps`.
#' @return `NULL`, invisibly.
#' @export
minimize_request_max_inner_steps <- function(max_inner_steps) {
  .Call("gpridge_minimize_request_max_inner_steps", as.integer(max_inner_steps), PACKAGE = "gpridge")
  invisible(NULL)
}
#' GP-accelerated geometry minimization. The GP-predicted gradient only
#' proposes a stop; converged is set when an actual oracle evaluation at that
#' exact position has gradient norm below conv_tol.
#' @param oracle Energy and gradient callback.
#' @param x_init Argument `x_init`.
#' @param atoms A `gpr_atoms` handle.
#' @param conv_tol Force convergence threshold.
#' @param max_iter Iteration budget.
#' @param max_oracle_calls Argument `max_oracle_calls`.
#' @param verbose Logical or integer verbosity.
#' @return The value returned by `gpr_minimize`.
#' @export
minimize <- function(oracle, x_init, atoms, conv_tol = NULL, max_iter = NULL,
                     max_oracle_calls = NULL, verbose = NULL) {
  .Call("gpridge_minimize", .safe_oracle(oracle), as.numeric(x_init), atoms,
        .opt_num(conv_tol), .opt_int(max_iter), .opt_int(max_oracle_calls),
        .opt_int(verbose), PACKAGE = "gpridge")
}

# Posterior-mean derivatives and harmonic prefactors (ABI 1.20). Points are
# matrices with one point per row; see ?prefactors.

.points <- function(x) {
  if (is.matrix(x)) x else matrix(as.numeric(x), nrow = 1L)
}

#' Defaults of the posterior-derivative options (ABI 1.20).
#' @return The list returned by `gpr_derivative_options_defaults`.
#' @export
derivative_options_defaults <- function() {
  .Call("gpridge_derivative_options_defaults", PACKAGE = "gpridge")
}
#' Posterior-mean Hessians at the rows of `points` (ABI 1.20).
#' @param model A `gpr_model` handle.
#' @param points Numeric matrix with one point per row.
#' @param options A list from `derivative_options_defaults()`, or `NULL`.
#' @param residuals Return the six rigid-generator norms per point.
#' @param checked Use the extent-checked C entry point.
#' @return The value returned by `gpr_model_mean_hessian_batch`.
#' @export
model_mean_hessian_batch <- function(model, points, options = NULL,
                                     residuals = FALSE, checked = TRUE) {
  .Call("gpridge_model_mean_hessian_batch", model, .points(points), options,
        isTRUE(residuals), isTRUE(checked), PACKAGE = "gpridge")
}
#' Posterior-mean Hessian actions for the vectors of each point (ABI 1.20).
#' @param model A `gpr_model` handle.
#' @param points Numeric matrix with one point per row.
#' @param vectors Matrix of vectors, the vectors of each point together.
#' @param options A list from `derivative_options_defaults()`, or `NULL`.
#' @param checked Use the extent-checked C entry point.
#' @return The value returned by `gpr_model_mean_hessian_action_batch`.
#' @export
model_mean_hessian_action_batch <- function(model, points, vectors,
                                            options = NULL, checked = TRUE) {
  .Call("gpridge_model_mean_hessian_action_batch", model, .points(points),
        .points(vectors), options, isTRUE(checked), PACKAGE = "gpridge")
}
#' Posterior covariance of bilinear Hessian forms (ABI 1.20).
#'
#' A probabilistic estimate, never a certificate.
#' @param model A `gpr_model` handle.
#' @param points Numeric matrix with one point per row.
#' @param left Matrix of vectors, the vectors of each point together.
#' @param right Matrix of vectors, the vectors of each point together.
#' @param options A list from `derivative_options_defaults()`, or `NULL`.
#' @param checked Use the extent-checked C entry point.
#' @return The value returned by `gpr_model_hessian_bilinear_covariance`.
#' @export
model_hessian_bilinear_covariance <- function(model, points, left, right,
                                              options = NULL, checked = TRUE) {
  .Call("gpridge_model_hessian_bilinear_covariance", model, .points(points),
        .points(left), .points(right), options, isTRUE(checked),
        PACKAGE = "gpridge")
}
#' Posterior variance of `tr(A dH)` per point (ABI 1.20).
#'
#' A probabilistic estimate, never a certificate.
#' @param model A `gpr_model` handle.
#' @param points Numeric matrix with one point per row.
#' @param matrices List of one symmetric matrix per point.
#' @param options A list from `derivative_options_defaults()`, or `NULL`.
#' @param checked Use the extent-checked C entry point.
#' @return The value returned by `gpr_model_hessian_trace_variance`.
#' @export
model_hessian_trace_variance <- function(model, points, matrices,
                                         options = NULL, checked = TRUE) {
  if (is.matrix(matrices)) matrices <- list(matrices)
  .Call("gpridge_model_hessian_trace_variance", model, .points(points),
        lapply(matrices, function(m) matrix(as.numeric(m), nrow(m), ncol(m))),
        options, isTRUE(checked), PACKAGE = "gpridge")
}
#' Posterior energy and gradient variance at the rows of `points` (ABI 1.20).
#' @param model A `gpr_model` handle.
#' @param points Numeric matrix with one point per row.
#' @param options A list from `derivative_options_defaults()`, or `NULL`.
#' @param checked Use the extent-checked C entry point.
#' @return The value returned by `gpr_model_posterior_variance_batch`.
#' @export
model_posterior_variance_batch <- function(model, points, options = NULL,
                                           checked = TRUE) {
  .Call("gpridge_model_posterior_variance_batch", model, .points(points),
        options, isTRUE(checked), PACKAGE = "gpridge")
}
#' Condition on new rows at fixed hyperparameters and predict (ABI 1.20).
#'
#' A supplied `hessian` or `hvp` is forwarded to
#' `model_condition_fixed_hessian`.
#' @param model A `gpr_model` handle.
#' @param positions Numeric matrix with one point per row.
#' @param energies Oracle energies of the new rows.
#' @param gradients Oracle gradients of the new rows.
#' @param queries Numeric matrix with one point per row.
#' @param options A list from `derivative_options_defaults()`, or `NULL`.
#' @param checked Use the extent-checked C entry point.
#' @param hessian Square numeric matrix at the fixed point, or `NULL`.
#' @param hvp `function(vector)` returning the Hessian-vector product, or `NULL`.
#' @return The value returned by `gpr_model_condition_fixed`.
#' @export
model_condition_fixed <- function(model, positions, energies, gradients,
                                  queries, options = NULL, checked = TRUE,
                                  hessian = NULL, hvp = NULL) {
  if (!is.null(hessian) || !is.null(hvp)) {
    return(model_condition_fixed_hessian(
      model, positions, energies, gradients, queries,
      hessian = hessian, hvp = hvp, options = options, checked = checked
    ))
  }
  .Call("gpridge_model_condition_fixed", model, .points(positions),
        as.numeric(energies), .points(gradients), .points(queries), options,
        isTRUE(checked), PACKAGE = "gpridge")
}
#' Condition on new rows using a supplied Hessian and predict (ABI 1.20).
#' @param model A `gpr_model` handle.
#' @param positions Numeric matrix with one point per row.
#' @param energies Oracle energies of the new rows.
#' @param gradients Oracle gradients of the new rows.
#' @param queries Numeric matrix with one point per row.
#' @param hessian Square numeric matrix at the fixed point, or `NULL`.
#' @param hvp `function(vector)` returning the Hessian-vector product, or `NULL`.
#' @param options A list from `derivative_options_defaults()`, or `NULL`.
#' @param checked Use the extent-checked C entry point.
#' @return The value returned by `gpr_model_condition_fixed_hessian`.
#' @export
model_condition_fixed_hessian <- function(model, positions, energies, gradients,
                                          queries, hessian = NULL, hvp = NULL,
                                          options = NULL, checked = TRUE) {
  h <- if (is.null(hessian)) NULL else as.matrix(hessian) + 0.0
  fn <- if (is.null(hvp)) NULL else .safe_hvp(hvp)
  .Call("gpridge_model_condition_fixed_hessian", model, .points(positions),
        as.numeric(energies), .points(gradients), h, fn, .points(queries),
        options, isTRUE(checked), PACKAGE = "gpridge")
}
#' Defaults of the harmonic-prefactor options (ABI 1.20).
#' @return The list returned by `gpr_htst_options_defaults`.
#' @export
htst_options_defaults <- function() {
  .Call("gpridge_htst_options_defaults", PACKAGE = "gpridge")
}
#' Harmonic-prefactor half from a supplied Hessian (ABI 1.20).
#' @param hessian Square numeric matrix at `x`.
#' @param x Coordinates of the stationary point.
#' @param kind `GPR_HTST_MINIMUM` or `GPR_HTST_SADDLE`.
#' @param options A list from `htst_options_defaults()`, or `NULL`.
#' @param masses One mass per moving atom, or `NULL` for unit masses.
#' @param checked Use the extent-checked C entry point.
#' @return The value returned by `gpr_htst_half_from_hessian`.
#' @export
htst_half_from_hessian <- function(hessian, x, kind, options = NULL,
                                   masses = NULL, checked = TRUE) {
  .Call("gpridge_htst_half_from_hessian", as.matrix(hessian) + 0.0,
        as.numeric(x), as.integer(kind), options, .opt_num(masses),
        isTRUE(checked), PACKAGE = "gpridge")
}
#' Harmonic-prefactor half at a stationary point (ABI 1.20).
#' @param x Coordinates of the stationary point.
#' @param kind `GPR_HTST_MINIMUM` or `GPR_HTST_SADDLE`.
#' @param model A `gpr_model` handle, or `NULL` for a measured half.
#' @param oracle `function(positions)` returning `energy` and `gradient`, or `NULL`.
#' @param options A list from `htst_options_defaults()`, or `NULL`.
#' @param masses One mass per moving atom, or `NULL` for unit masses.
#' @param checked Use the extent-checked C entry point.
#' @return The value returned by `gpr_htst_half`.
#' @export
htst_half <- function(x, kind, model = NULL, oracle = NULL, options = NULL,
                      masses = NULL, checked = TRUE) {
  fn <- if (is.null(oracle)) NULL else .safe_oracle(oracle)
  .Call("gpridge_htst_half", model, fn, as.numeric(x), as.integer(kind),
        options, .opt_num(masses), isTRUE(checked), PACKAGE = "gpridge")
}
#' Combine a minimum half and a saddle half into `ln nu` (ABI 1.20).
#'
#' Fails with status `GPR_ERR_UNIT_MISMATCH` when the halves were computed
#' with different `omega_scale`.
#' @param minimum Prefactor half at the minimum.
#' @param saddle Prefactor half at the saddle.
#' @return The value returned by `gpr_htst_ln_prefactor`.
#' @export
htst_ln_prefactor <- function(minimum, saddle) {
  .Call("gpridge_htst_ln_prefactor", minimum, saddle, PACKAGE = "gpridge")
}
#' Opt later searches on this thread into prefactor halves (ABI 1.20).
#'
#' `NULL` options select the surrogate with `enabled = 1`.
#' @param options A list from `htst_options_defaults()`, or `NULL`.
#' @param masses One mass per moving atom, or `NULL` for unit masses.
#' @return `NULL`, invisibly.
#' @export
request_prefactor <- function(options = NULL, masses = NULL) {
  invisible(.Call("gpridge_request_prefactor", options, .opt_num(masses),
                  PACKAGE = "gpridge"))
}
#' Read a prefactor half from the last search (ABI 1.20).
#' @param point `GPR_HTST_REACTANT`, `GPR_HTST_TRANSITION`, or `GPR_HTST_PRODUCT`.
#' @param n_coords Moving coordinates of the search, to return frequencies.
#' @param checked Use the extent-checked C entry point.
#' @return The value returned by `gpr_search_prefactor`.
#' @export
search_prefactor <- function(point, n_coords = NULL, checked = TRUE) {
  .Call("gpridge_search_prefactor", as.integer(point), .opt_int(n_coords),
        isTRUE(checked), PACKAGE = "gpridge")
}
