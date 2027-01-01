#' Gaussian process saddle searches
#'
#' Calls the installed `libgpridge` C library. The solvers stay in that
#' library. The exported wrappers cover C ABI 2.1. A failed library call
#' raises a condition of class
#' `gpridge_error` (an R error) whose message is `gpr_last_error_message()`
#' and whose `status` and `status_name` elements are the C status.
#'
#' The shared library and `librgpot` have to be visible to the dynamic
#' loader. Put the directory reported by
#' `pkg-config --define-prefix --variable=libdir gpridge` on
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

.positive_atoms <- function(n_atoms) {
  if (length(n_atoms) != 1L || is.na(n_atoms) || !is.finite(n_atoms)) {
    stop("`n_atoms` must be one positive integer", call. = FALSE)
  }
  if (is.numeric(n_atoms) && n_atoms != trunc(n_atoms)) {
    stop("`n_atoms` must be a whole number", call. = FALSE)
  }
  if (n_atoms > .Machine$integer.max / 3) {
    stop("`n_atoms` is too large for 3 * n_atoms coordinates", call. = FALSE)
  }
  n <- as.integer(n_atoms)
  if (is.na(n) || n <= 0L) {
    stop("`n_atoms` must be a positive integer", call. = FALSE)
  }
  n
}

.atomic_numbers <- function(z) {
  z <- as.integer(z)
  if (!length(z) || anyNA(z)) {
    stop("`atomic_numbers` must be non-missing integers", call. = FALSE)
  }
  if (length(z) > .Machine$integer.max %/% 3L) {
    stop("`atomic_numbers` is too long for 3 coordinates per atom", call. = FALSE)
  }
  z
}

.int_vec <- function(x, what) {
  if (is.null(x)) return(NULL)
  x <- as.integer(x)
  if (anyNA(x)) stop("`", what, "` must not contain NA", call. = FALSE)
  x
}

.finite_real <- function(x, what) {
  if (is.null(x)) return(NULL)
  x <- as.numeric(x)
  if (any(!is.finite(x))) stop("`", what, "` must be finite", call. = FALSE)
  x
}

.cell9 <- function(box) {
  if (is.null(box)) return(NULL)
  if (is.matrix(box)) {
    stop(
      "box must be 9 row-major entries, not a matrix; use c(t(box)) when each row is a cell vector",
      call. = FALSE
    )
  }
  box <- as.numeric(box)
  if (length(box) != 9L || any(!is.finite(box))) {
    stop("box must be 9 finite row-major cell entries", call. = FALSE)
  }
  box
}

.noise_rms <- function(x, what) {
  x <- as.numeric(x)
  if (length(x) != 1L || !is.finite(x)) {
    stop(what, " must be one finite number", call. = FALSE)
  }
  x
}

.bq_matrix <- function(x, what) {
  if (is.null(x)) stop("`", what, "` is required", call. = FALSE)
  if (!is.matrix(x)) x <- as.matrix(x)
  storage.mode(x) <- "double"
  x
}

.bq_real <- function(x, what, required = TRUE) {
  if (is.null(x)) {
    if (required) stop("`", what, "` is required", call. = FALSE)
    return(numeric())
  }
  if (is.matrix(x)) {
    storage.mode(x) <- "double"
    as.numeric(x)
  } else {
    as.numeric(x)
  }
}

.bq_int1 <- function(x, what) {
  if (is.null(x) || length(x) != 1L || is.na(x) || !is.finite(x)) {
    stop("`", what, "` must be one non-missing integer", call. = FALSE)
  }
  if (is.numeric(x) && x != trunc(x)) {
    stop("`", what, "` must be a whole number", call. = FALSE)
  }
  out <- as.integer(x)
  if (is.na(out)) stop("`", what, "` must be a whole number", call. = FALSE)
  out
}

.bq_prepare <- function(operation, payload) {
  if (operation %in% c("train", "append", "train_bounded", "predict", "kernel_mean")) {
    payload$x <- .bq_matrix(payload$x, "x")
  }
  if (operation %in% c("integrate_cumulative", "sample_cumulative")) {
    payload$upper_limits <- .bq_matrix(payload$upper_limits, "upper_limits")
  }
  if (operation %in% c("candidate_variance_reduction", "select_batch_candidates")) {
    payload$candidates <- .bq_matrix(payload$candidates, "candidates")
    if (!is.null(payload$noise_var)) payload$noise_var <- as.numeric(payload$noise_var)
  }
  if (operation %in% c("train", "append", "train_bounded")) {
    payload$y <- .bq_real(payload$y, "y")
    payload$noise_var <- .bq_real(payload$noise_var, "noise_var")
  }
  if (operation %in% c(
    "integrate", "integrate_report", "kernel_double_integral", "kernel_mean",
    "candidate_variance_reduction", "select_batch_candidates", "train_bounded"
  )) {
    payload$lower <- .bq_real(payload$lower, "lower")
    payload$upper <- .bq_real(payload$upper, "upper")
  }
  if (operation %in% c("integrate_cumulative", "sample_cumulative")) {
    payload$lower <- .bq_real(payload$lower, "lower")
  }
  if (operation == "set_lengthscales") {
    payload$values <- .bq_real(payload$values, "values")
  }
  if (operation == "set_basis") payload$basis <- .bq_int1(payload$basis, "basis")
  if (operation %in% c("integrate_measure", "integrate_uncertainty")) {
    payload$kind <- .bq_int1(payload$kind, "kind")
    payload$lower <- .bq_real(payload$lower, "lower", required = FALSE)
    payload$upper <- .bq_real(payload$upper, "upper", required = FALSE)
    payload$mean <- .bq_real(payload$mean, "mean", required = FALSE)
    payload$covariance <- .bq_real(payload$covariance, "covariance", required = FALSE)
  }
  if (operation == "sample_cumulative") {
    if (is.null(payload$seed)) payload$seed <- 0
    seed <- as.numeric(payload$seed)
    if (length(seed) != 1L || !is.finite(seed) || seed < 0 ||
        seed > 9007199254740992 || seed != floor(seed)) {
      stop("`seed` must be an integer in [0, 2^53]", call. = FALSE)
    }
    payload$seed <- seed
  }
  payload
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
          res$energy_noise_rms <- .noise_rms(out$energy_noise_rms, "energy_noise_rms")
        }
        if (!is.null(out$force_noise_rms)) {
          res$force_noise_rms <- .noise_rms(out$force_noise_rms, "force_noise_rms")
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
#' @return The `libgpridge` version string.
#' @export
#' @examples
#' gpr_version()
gpr_version <- function() .Call("gpridge_version", PACKAGE = "gpridge")

#' Library version, commit and linked-library versions
#'
#' @return The text of `gpr_build_report`.
#' @export
gpr_build_report <- function() .Call("gpridge_build_report", PACKAGE = "gpridge")

#' Requested kernel-tile threads
#' @export
gpr_tile_threads <- function() .Call("gpridge_tile_threads", PACKAGE = "gpridge")

#' @export
gpr_set_tile_threads <- function(threads) {
  .Call("gpridge_set_tile_threads", as.integer(threads), PACKAGE = "gpridge")
}

#' @export
gpr_neb_request_rgmin_method <- function(name) {
  .Call("gpridge_neb_request_rgmin_method", as.character(name),
        PACKAGE = "gpridge")
}

#' @export
gpr_neb_request_restart <- function(path) {
  .Call("gpridge_neb_request_restart", as.character(path), PACKAGE = "gpridge")
}

#' @export
gpr_potential_from_name <- function(name, parameters = "") {
  .Call("gpridge_potential_from_name", as.character(name),
        as.character(parameters), PACKAGE = "gpridge")
}

#' @export
gpr_model_fit_kept <- function(model) {
  .Call("gpridge_model_fit_kept", model, PACKAGE = "gpridge")
}

#' @export
gpr_minimize_potential <- function(pot, atomic_nrs, box, x_init, atoms,
                                   max_iter = NULL) {
  .Call("gpridge_minimize_potential", pot, as.integer(atomic_nrs),
        as.numeric(box), as.numeric(x_init), atoms, max_iter,
        PACKAGE = "gpridge")
}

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
#' The thread-local text left by the last failing `libgpridge` call.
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

#' Identical moving atoms
#'
#' @param n_atoms Number of atoms, all moving and of one pair type.
#' @return A `gpr_atoms` handle.
#' @export
#' @examples
#' atoms <- atoms_simple(2)
#' atoms_n_moving(atoms)
atoms_simple <- function(n_atoms) {
  .Call("gpridge_atoms_simple", .positive_atoms(n_atoms), PACKAGE = "gpridge")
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
    .positive_atoms(n_atoms),
    .int_vec(frozen, "frozen"),
    .int_vec(types, "types"),
    .int_vec(atomic_numbers, "atomic_numbers"),
    .finite_real(positions, "positions"),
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
#' @return A list with the fit report and fitted lengthscales. The report's
#'   `optimizer_iterations` counts rgmin's SCG steps plus the L-BFGS fallback
#'   steps that finish a stalled rgmin SCG fit.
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
    "gpridge_lj", as.numeric(x), .positive_atoms(n_atoms),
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
#'   `certified`, `prior_observations`, and `outer_iterations`.
#'   `prior_observations` counts rows loaded from a seed and is not part
#'   of `oracle_calls`.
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
    .safe_oracle(oracle), atoms, .cell9(box),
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
  atoms_n_moving(atoms)
  .Call(
    "gpridge_dimer_search",
    .safe_force(force), atoms,
    as.numeric(positions), as.numeric(orientation),
    .opt_num(force_tol), .opt_int(report_level), PACKAGE = "gpridge")
}

#' Training-set defaults for a dimer search (ABI 1.28)
#'
#' The C struct `gpr_training_config_t` from `gpr_training_config_defaults`:
#' no FPS-EMD bound and no row callback.
#'
#' @return A list with `struct_size`, `max_observations`, `retain_rows`, and
#'   `retain_user_data`. The callback fields are `FALSE` when unset.
#' @export
training_config_defaults <- function() {
  .Call("gpridge_training_config_defaults", PACKAGE = "gpridge")
}

#' Dimer search with an FPS-EMD training-set bound (ABI 1.28)
#'
#' Like [dimer_search()], and passes `max_observations` through
#' `gpr_dimer_search_training`. `0` keeps every configuration. The R wrapper
#' does not install a row callback; a C caller sets `retain_rows`.
#'
#' @param force R force function.
#' @param atoms A `gpr_atoms` handle.
#' @param positions,orientation Numeric vectors of equal length.
#' @param max_observations Configurations kept by FPS-EMD. `0` keeps every
#'   configuration.
#' @param force_tol Force convergence threshold (`T_dimer`). `NULL` keeps
#'   the library default.
#' @param report_level `0` silent through `2` verbose, or `NULL`.
#' @return The same list as [dimer_search()].
#' @export
dimer_search_training <- function(force, atoms, positions, orientation,
                                  max_observations = 0, force_tol = NULL,
                                  report_level = NULL) {
  atoms_n_moving(atoms)
  .Call(
    "gpridge_dimer_search_training",
    .safe_force(force), atoms,
    as.numeric(positions), as.numeric(orientation),
    .opt_num(force_tol), .opt_int(report_level),
    as.integer(max_observations), PACKAGE = "gpridge")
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

# One observation noise variance per row of `x`. A length-one vector is
# accepted only when that matrix has one row.
.bq_noise_var <- function(noise_var, n) {
  noise <- as.numeric(noise_var)
  if (length(noise) != n) {
    stop(
      "`noise_var` takes nrow(x) values, one per observation",
      call. = FALSE
    )
  }
  noise
}

#' Invoke a Bayesian quadrature operation
#'
#' This complete low-level surface accepts the operation names `reset`,
#' `dimension`, `n_observations`, `n_lengthscales`, `train`, `append`,
#' `fit_hyperparameters`, `lengthscales`, `set_lengthscales`, and
#' `train_bounded`. It also accepts the signal and noise variance getters
#' and setters, `predict`, kernel integrals, cumulative integrals and
#' samples, candidate selection, and LOO calibration.
#' `fit_hyperparameters` returns a list whose `failed_trials` entry counts the
#' optimizer trial points whose posterior could not be built; a fit in which
#' every trial failed raises `gpridge_error` instead.
#' An operation that builds a posterior (`train`, `train_bounded`, `append`,
#' `fit_hyperparameters`, and on a trained model `set_lengthscales`,
#' `set_magn_sigma2`, `set_extra_sigma2` and `set_basis`) raises
#' `gpridge_error` with `status` `GPR_ERR_CHOLESKY` when
#' the covariance does not factor and `GPR_ERR_OPTIMIZER` when hyperparameter
#' inference fails, and leaves the model unchanged.
#' @param bq A `gpr_bq` handle.
#' @param operation Operation name.
#' @param ... Named payload values.
#' @return The operation result.
#' @export
bq_call <- function(bq, operation, ...) {
  operation <- as.character(operation)
  if (length(operation) != 1L || is.na(operation)) {
    stop("`operation` must be one name", call. = FALSE)
  }
  .Call("gpridge_bq_call", bq, operation, .bq_prepare(operation, list(...)),
        PACKAGE = "gpridge")
}

#' Train a Bayesian quadrature model
#'
#' Fits the scalar GP on `(x, y)` with the given observation noise and
#' installs the posterior. This is the `train` operation of `bq_call()`.
#'
#' @param bq A `gpr_bq` handle.
#' @param x Numeric matrix of training inputs, one row per observation.
#' @param y Numeric training outputs, one per row of `x`.
#' @param noise_var Numeric vector. It takes `nrow(x)` values, one per
#'   observation. Any other length is an error and leaves the model unchanged.
#' @return `bq`, invisibly.
#' @export
bq_train <- function(bq, x, y, noise_var) {
  x <- as.matrix(x)
  bq_call(bq, "train", x = x, y = as.numeric(y),
          noise_var = .bq_noise_var(noise_var, nrow(x)))
  invisible(bq)
}

#' Train a Bayesian quadrature model on an explicit box
#'
#' `lower` and `upper` are finite, `lower < upper` in every coordinate, and
#' every training row lies in the closed box. The stored box is used when
#' length scales are fitted.
#'
#' @param bq A `gpr_bq` handle.
#' @param x Numeric matrix of training inputs, one row per observation.
#' @param y Numeric training outputs, one per row of `x`.
#' @param noise_var Numeric vector. It takes `nrow(x)` values, one per
#'   observation. Any other length is an error and leaves the model unchanged.
#' @param lower,upper Numeric box bounds, one entry per input coordinate.
#' @return `bq`, invisibly.
#' @export
bq_train_bounded <- function(bq, x, y, noise_var, lower, upper) {
  x <- as.matrix(x)
  bq_call(bq, "train_bounded", x = x, y = as.numeric(y),
          noise_var = .bq_noise_var(noise_var, nrow(x)),
          lower = as.numeric(lower), upper = as.numeric(upper))
  invisible(bq)
}

#' Predict scalar GP means and variances
#'
#' @param bq A trained `gpr_bq` handle.
#' @param x Numeric matrix of query inputs, one row per query.
#' @return A list with numeric vectors `mean` and `variance`, one entry per
#'   row of `x`.
#' @export
bq_predict <- function(bq, x) bq_call(bq, "predict", x = as.matrix(x))

#' Integrate the scalar GP over a box
#'
#' Integrates the scalar GP posterior over the axis-aligned box from
#' `lower` to `upper`.
#'
#' @param bq A trained `gpr_bq` handle.
#' @param lower,upper Numeric box bounds, one entry per input coordinate.
#' @param report `TRUE` requests the integral report. `FALSE` returns the
#'   integral mean and variance.
#' @return For `report = FALSE`, a list with `mean` and `variance`. For
#'   `report = TRUE`, the named integral report.
#' @export
bq_integrate <- function(bq, lower, upper, report = FALSE) {
  bq_call(bq, if (isTRUE(report)) "integrate_report" else "integrate",
          lower = as.numeric(lower), upper = as.numeric(upper))
}

#' Integrate under a Lebesgue box, a uniform box, or a Gaussian measure
#'
#' `kind` selects a Lebesgue box (`GPR_BQ_MEASURE_LEBESGUE_BOX`, `0L`), a
#' uniform box (`GPR_BQ_MEASURE_UNIFORM_BOX`, `1L`), or a Gaussian measure
#' (`GPR_BQ_MEASURE_GAUSSIAN`, `2L`).
#'
#' @param bq A trained `gpr_bq` handle.
#' @param kind A `GPR_BQ_MEASURE_*` value from `gpr_constants()`.
#' @param lower,upper Numeric box bounds. Empty for a Gaussian measure.
#' @param mean,covariance Gaussian mean and covariance, column-major.
#'   Empty for a box measure.
#' @return A list with `mean`, `variance`, and `measure_mass`.
#' @export
bq_integrate_measure <- function(bq, kind, lower = numeric(), upper = numeric(),
                                 mean = numeric(), covariance = numeric()) {
  bq_call(bq, "integrate_measure", kind = as.integer(kind),
          lower = as.numeric(lower), upper = as.numeric(upper),
          mean = as.numeric(mean), covariance = as.numeric(covariance))
}

#' Split integral uncertainty by source
#'
#' Uses the same measure argument as `bq_integrate_measure()` and returns
#' the integral uncertainty decomposed by source.
#'
#' @param bq A trained `gpr_bq` handle.
#' @param kind A `GPR_BQ_MEASURE_*` value from `gpr_constants()`.
#' @param lower,upper Numeric box bounds. Empty for a Gaussian measure.
#' @param mean,covariance Gaussian mean and covariance, column-major.
#'   Empty for a box measure.
#' @return A list with `mean`, `variance`, `gp_variance`,
#'   `observation_noise_variance`, `hyperparameter_variance`,
#'   `numerical_abs_tolerance`, `loo_predictive_scale`, `variance_model`,
#'   `measure_mass`, and `quadrature_models`.
#' @export
bq_integrate_uncertainty <- function(bq, kind, lower = numeric(),
                                     upper = numeric(), mean = numeric(),
                                     covariance = numeric()) {
  bq_call(bq, "integrate_uncertainty", kind = as.integer(kind),
          lower = as.numeric(lower), upper = as.numeric(upper),
          mean = as.numeric(mean), covariance = as.numeric(covariance))
}

#' Select a Bayes-Sard basis
#'
#' `basis` is `GPR_BQ_BASIS_FOLLOW_CONFIG` (`-1L`), `GPR_BQ_BASIS_NONE`
#' (`0L`), `GPR_BQ_BASIS_CONSTANT` (`1L`), or `GPR_BQ_BASIS_AFFINE` (`2L`).
#'
#' @param bq A `gpr_bq` handle.
#' @param basis A `GPR_BQ_BASIS_*` value from `gpr_constants()`.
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
#' @return `fes_config_defaults` returns `struct_size`, `kernel`, and `ard`.
#'   `fes_rate_config_defaults` returns `struct_size`, `posterior_samples`,
#'   `seed`, `beta`, `credible_mass`, and `saddle_tolerance`.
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
#' @return `fes_dimension` returns the number of collective variables.
#'   `fes_n_observations` returns the number of training points.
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
#' @param weights,reference_variance,min_relative_weight Relative sample
#'   weights and the noise variance at the largest weight. The smallest weight
#'   used is `min_relative_weight` times the largest.
#' @return Numeric noise variances, one per weight.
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
#' @param fes A `gpr_fes` handle.
#' @param s Numeric matrix with one row per point and one column per
#'   collective variable.
#' @param F,F_noise_var Free energies and their noise variances.
#'   `F_noise_var` may be `NULL`.
#' @param grad_F,grad_noise_var,grad_present Gradients of F and their noise
#'   variances, matrices shaped like `s`, and a logical vector marking the
#'   rows whose gradient is observed. Given together or not at all.
#' @return `fes`, invisibly.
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
#' @param fes A `gpr_fes` handle.
#' @param s Numeric matrix with one row per point and one column per
#'   collective variable.
#' @param gradient,variance Whether to return the mean gradient and the
#'   latent variance.
#' @return A list with `mean`, and `gradient` (`n x dimension`) and
#'   `variance` when requested, else `NULL`.
#' @export
fes_predict <- function(fes, s, gradient = FALSE, variance = FALSE) {
  s <- as.matrix(s)
  storage.mode(s) <- "double"
  .Call("gpridge_fes_predict", fes, s, isTRUE(gradient), isTRUE(variance),
        PACKAGE = "gpridge")
}

#' Scalar surrogate for a noisy oracle (ABI 1.26)
#'
#' A Gaussian process on a parameter vector with one scalar output. Point
#' matrices are `n x dimension`, one row per point.
#' @param dimension Number of coordinates.
#' @param kernel `GPR_BQ_KERNEL_SE`, `GPR_BQ_KERNEL_MATERN32_ISOTROPIC` or
#'   `GPR_BQ_KERNEL_MATERN52_ISOTROPIC` from `gpr_constants()`.
#' @return A managed `gpr_sgp` handle.
#' @export
sgp_create <- function(dimension, kernel = 0L) {
  ext <- .Call("gpridge_sgp_create", as.integer(dimension), as.integer(kernel),
               PACKAGE = "gpridge")
  attr(ext, "dimension") <- as.integer(dimension)
  ext
}

#' Number of rows a scalar surrogate has observed
#'
#' Number of rows a scalar surrogate has observed.
#' @param sgp A `gpr_sgp` handle.
#' @return The number of observed rows.
#' @export
sgp_n_observations <- function(sgp) {
  .Call("gpridge_sgp_n_observations", sgp, PACKAGE = "gpridge")
}

#' Select the kernel of a scalar surrogate
#'
#' Selects the radial shape. The surrogate needs a new `sgp_fit` before a
#' prediction.
#' @param sgp A `gpr_sgp` handle.
#' @param kernel A kernel constant accepted by `sgp_create`.
#' @return `sgp`, invisibly.
#' @export
sgp_set_kernel <- function(sgp, kernel) {
  .Call("gpridge_sgp_set_kernel", sgp, as.integer(kernel), PACKAGE = "gpridge")
  invisible(sgp)
}

#' Select the mean of a scalar surrogate
#'
#' Selects a zero, constant or affine mean. The coefficients are fitted by
#' generalized least squares at each fit.
#' @param sgp A `gpr_sgp` handle.
#' @param basis `GPR_BQ_BASIS_NONE`, `GPR_BQ_BASIS_CONSTANT` or
#'   `GPR_BQ_BASIS_AFFINE`.
#' @return `sgp`, invisibly.
#' @export
sgp_set_mean_basis <- function(sgp, basis) {
  .Call("gpridge_sgp_set_mean_basis", sgp, as.integer(basis),
        PACKAGE = "gpridge")
  invisible(sgp)
}

#' Set the hyperparameters of a scalar surrogate
#'
#' Sets the length scales, the signal variance and the shared noise variance.
#' @param sgp A `gpr_sgp` handle.
#' @param length_scales One positive value, or one per coordinate.
#' @param signal_variance Positive prior variance.
#' @param noise_variance Non-negative shared noise variance. Rows observed
#'   with their own variance ignore it.
#' @return `sgp`, invisibly.
#' @export
sgp_set_hyperparameters <- function(sgp, length_scales, signal_variance = 1,
                                    noise_variance = 1e-8) {
  .Call("gpridge_sgp_set_hyperparameters", sgp, as.numeric(length_scales),
        as.numeric(signal_variance), as.numeric(noise_variance),
        PACKAGE = "gpridge")
  invisible(sgp)
}

#' Hyperparameters of a scalar surrogate
#'
#' Reads the hyperparameters, as set or as the last fit left them.
#' @param sgp A `gpr_sgp` handle.
#' @return A list with `length_scales`, `signal_variance` and
#'   `noise_variance`.
#' @export
sgp_hyperparameters <- function(sgp) {
  .Call("gpridge_sgp_hyperparameters", sgp, attr(sgp, "dimension"),
        PACKAGE = "gpridge")
}

#' Append observed rows to a scalar surrogate
#'
#' Appends rows. Either every row carries a noise variance or none does.
#' @param sgp A `gpr_sgp` handle.
#' @param x Numeric matrix with one row per point.
#' @param y One value per row.
#' @param noise_var `NULL` for rows that share the noise variance, or one
#'   non-negative variance per row.
#' @return `sgp`, invisibly.
#' @export
sgp_observe <- function(sgp, x, y, noise_var = NULL) {
  x <- as.matrix(x)
  storage.mode(x) <- "double"
  .Call("gpridge_sgp_observe", sgp, x, as.numeric(y),
        if (is.null(noise_var)) NULL else as.numeric(noise_var),
        PACKAGE = "gpridge")
  invisible(sgp)
}

#' Condition a scalar surrogate on its rows
#'
#' Conditions the surrogate. With `optimize` the log marginal likelihood is
#' first maximized over the length scales, the signal variance and, without
#' per-row noise, the noise variance.
#' @param sgp A `gpr_sgp` handle.
#' @param optimize Whether to fit the hyperparameters.
#' @param n_starts Starting points of that fit.
#' @return The log marginal likelihood of the conditioned surrogate.
#' @export
sgp_fit <- function(sgp, optimize = FALSE, n_starts = 8L) {
  .Call("gpridge_sgp_fit", sgp, isTRUE(optimize), as.integer(n_starts),
        PACKAGE = "gpridge")
}

#' Predict with a scalar surrogate
#'
#' Mean and standard deviation at query rows.
#' @param sgp A `gpr_sgp` handle.
#' @param x Numeric matrix with one row per query.
#' @param query_noise_var Zero for the latent standard deviation; a
#'   positive value is added to the variance.
#' @return A list with `mean` and `std`.
#' @export
sgp_predict <- function(sgp, x, query_noise_var = 0) {
  x <- as.matrix(x)
  storage.mode(x) <- "double"
  .Call("gpridge_sgp_predict", sgp, x, as.numeric(query_noise_var),
        PACKAGE = "gpridge")
}

#' Score independent observation noise reductions (ABI 1.27)
#'
#' Computes the decrease in latent predictive variance at \code{query} from
#' separately lowering each fitted row's observation noise variance by the
#' corresponding entry of \code{reductions}, reusing the fitted factorization.
#'
#' @param sgp A \code{gpr_sgp} handle.
#' @param query Numeric vector with one value per coordinate.
#' @param reductions Numeric vector with one nonnegative noise variance
#'   reduction per fitted observation.
#' @return Numeric vector of variance decreases, one per observation.
#' @export
sgp_noise_reduction <- function(sgp, query, reductions) {
  .Call("gpridge_sgp_noise_reduction", sgp, as.numeric(query),
        as.numeric(reductions), PACKAGE = "gpridge")
}

#' Molecular surrogate trained on Hessians (ABI 1.30)
#'
#' A Gaussian process for the energy of one molecule that learns energies,
#' gradients and Hessians. Position and gradient matrices are
#' `n x 3 n_atoms`, one row per geometry.
#' @param atom_types One label per atom, such as the atomic number.
#' @return A managed `gpr_hgp` handle.
#' @export
hgp_create <- function(atom_types) {
  .Call("gpridge_hgp_create", as.integer(atom_types), PACKAGE = "gpridge")
}

#' Number of geometries a Hessian surrogate has observed
#'
#' Number of geometries a Hessian surrogate has observed.
#' @param hgp A `gpr_hgp` handle.
#' @return An integer count.
#' @export
hgp_n_observations <- function(hgp) {
  .Call("gpridge_hgp_n_observations", hgp, PACKAGE = "gpridge")
}

#' Hyperparameters of a Hessian surrogate
#'
#' One length scale per pair of atom types, and the signal variance.
#' @param hgp A `gpr_hgp` handle.
#' @return A list with `length_scales` and `signal_variance`.
#' @export
hgp_hyperparameters <- function(hgp) {
  .Call("gpridge_hgp_hyperparameters", hgp, PACKAGE = "gpridge")
}

#' Append geometries to a Hessian surrogate
#'
#' Appends geometries, all with a Hessian or all without.
#' @param hgp A `gpr_hgp` handle.
#' @param positions Numeric matrix with one row per geometry.
#' @param energies One energy per row.
#' @param gradients Matrix of energy gradients, shaped as `positions`.
#' @param hessians `NULL`, or an array `3 n_atoms x 3 n_atoms x n`.
#' @param noise Standard deviations of the energies, gradients and Hessians.
#' @return `hgp`, invisibly.
#' @export
hgp_observe <- function(hgp, positions, energies, gradients, hessians = NULL,
                        noise = c(0, 0, 0)) {
  positions <- as.matrix(positions)
  storage.mode(positions) <- "double"
  gradients <- as.matrix(gradients)
  storage.mode(gradients) <- "double"
  .Call("gpridge_hgp_observe", hgp, positions, as.numeric(energies), gradients,
        if (is.null(hessians)) NULL else as.numeric(hessians),
        as.numeric(noise), PACKAGE = "gpridge")
  invisible(hgp)
}

#' Condition a Hessian surrogate on its geometries
#'
#' Conditions the surrogate, after fitting the length scales with `optimize`.
#' @param hgp A `gpr_hgp` handle.
#' @param optimize Whether to fit the length scales.
#' @return The log marginal likelihood of the conditioned surrogate.
#' @export
hgp_fit <- function(hgp, optimize = TRUE) {
  .Call("gpridge_hgp_fit", hgp, isTRUE(optimize), PACKAGE = "gpridge")
}

#' Predict with a Hessian surrogate
#'
#' Posterior mean of the energy with its first and second derivatives.
#' @param hgp A `gpr_hgp` handle.
#' @param positions Numeric matrix with one row per geometry.
#' @return A list with `energy`, `gradient` (one row per geometry), `hessian`
#'   (an array `3 n_atoms x 3 n_atoms x n`) and `std` of the energy.
#' @export
hgp_predict <- function(hgp, positions) {
  positions <- as.matrix(positions)
  storage.mode(positions) <- "double"
  out <- .Call("gpridge_hgp_predict", hgp, positions, PACKAGE = "gpridge")
  width <- ncol(positions)
  out$gradient <- matrix(out$gradient, ncol = width, byrow = TRUE)
  dim(out$hessian) <- c(width, width, nrow(positions))
  out
}

#' Ask-and-tell parameter search (ABI 1.26)
#'
#' Minimizes a loss over a box. The caller reports evaluated rows and
#' receives the next batch.
#' @param lower Lower bound of each axis.
#' @param upper Upper bound of each axis.
#' @param axis_kind `NULL` for linear axes, or one `GPR_PSEARCH_AXIS_*`
#'   constant per axis.
#' @param kernel A kernel constant accepted by `sgp_create`.
#' @param noisy Whether the loss is noisy: the incumbent is then the
#'   smallest posterior mean.
#' @return A managed `gpr_psearch` handle.
#' @export
psearch_create <- function(lower, upper, axis_kind = NULL, kernel = 0L,
                           noisy = FALSE) {
  ext <- .Call("gpridge_psearch_create", as.numeric(lower), as.numeric(upper),
               if (is.null(axis_kind)) NULL else as.integer(axis_kind),
               as.integer(kernel), isTRUE(noisy), PACKAGE = "gpridge")
  attr(ext, "dimension") <- length(lower)
  ext
}

#' Restrict a search axis to a list of values
#'
#' Replaces the bounds of an axis by a list, such as the divisors of a core
#' count. Call it before the first observation or proposal.
#' @param search A `gpr_psearch` handle.
#' @param axis 1-based axis index.
#' @param values Distinct finite values.
#' @param categorical Whether the values are unordered labels.
#' @return `search`, invisibly.
#' @export
psearch_set_allowed_values <- function(search, axis, values, categorical = FALSE) {
  .Call("gpridge_psearch_set_allowed_values", search, as.integer(axis) - 1L,
        as.numeric(values), isTRUE(categorical), PACKAGE = "gpridge")
  invisible(search)
}

#' Report evaluated rows to a parameter search
#'
#' Reports evaluated rows. A constraint value is feasible at or below zero; a
#' run without a loss holds `NaN` and a positive constraint.
#' @param search A `gpr_psearch` handle.
#' @param x Numeric matrix with one row per evaluated point.
#' @param y One loss per row.
#' @param noise_var `NULL`, or one noise variance per row.
#' @param constraint `NULL`, or one constraint value per row.
#' @return `search`, invisibly.
#' @export
psearch_observe <- function(search, x, y, noise_var = NULL, constraint = NULL) {
  x <- as.matrix(x)
  storage.mode(x) <- "double"
  .Call("gpridge_psearch_observe", search, x, as.numeric(y),
        if (is.null(noise_var)) NULL else as.numeric(noise_var),
        if (is.null(constraint)) NULL else as.numeric(constraint),
        PACKAGE = "gpridge")
  invisible(search)
}

#' Propose the next batch of a parameter search
#'
#' Proposes up to `q` parameter vectors by expected improvement under the
#' constant liar.
#' @param search A `gpr_psearch` handle.
#' @param q Batch size.
#' @return A matrix with one proposed parameter vector per row.
#' @export
psearch_propose <- function(search, q) {
  .Call("gpridge_psearch_propose", search, as.integer(q),
        attr(search, "dimension"), PACKAGE = "gpridge")
}

#' Incumbent of a parameter search
#'
#' The feasible evaluated row with the smallest loss, or with the smallest
#' posterior mean for a noisy search.
#' @param search A `gpr_psearch` handle.
#' @return A list with `x` and `loss`.
#' @export
psearch_best <- function(search) {
  .Call("gpridge_psearch_best", search, attr(search, "dimension"),
        PACKAGE = "gpridge")
}

#' Posterior-sampled Kramers rate along a path
#'
#' `reactant` and `product` are 1-based row indices of `path`. `diffusion`
#' is the diagonal of the diffusion tensor, one entry per collective
#' variable. `config` holds overrides of `gpr_fes_rate_config_t`; `beta` is
#' required.
#' @param fes A `gpr_fes` handle.
#' @param path Numeric matrix with one row per point and one column per
#'   collective variable.
#' @param reactant,product 1-based row indices of `path`.
#' @param diffusion Diagonal of the diffusion tensor, one positive entry per
#'   collective variable in its squared unit per time.
#' @param config Named overrides of `gpr_fes_rate_config_t`
#'   (`posterior_samples`, `seed`, `beta`, `credible_mass`,
#'   `saddle_tolerance`). `beta` is required.
#' @return The fields of `gpr_fes_rate_report_t` as a list.
#' @export
fes_rate_path <- function(fes, path, reactant, product, diffusion,
                          config = list()) {
  path <- as.matrix(path)
  storage.mode(path) <- "double"
  .Call("gpridge_fes_rate_path", fes, path, as.integer(reactant),
        as.integer(product), as.double(diffusion), config,
        PACKAGE = "gpridge")
}

#' Enum constants of the gpridge C API
#'
#' @return A named list of the C enum constants.
#' @export
gpr_constants <- function() {
  list(
    GPR_C_ABI_MAJOR = 2L,
    GPR_C_ABI_MINOR = 1L,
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
    GPR_PSEARCH_AXIS_LINEAR = 0L,
    GPR_PSEARCH_AXIS_LOG = 1L,
    GPR_PSEARCH_AXIS_INTEGER = 2L,
    GPR_UQ_MAP = 0L,
    GPR_UQ_BMA = 1L,
    GPR_UQ_LAPLACE = 2L,
    GPR_UQ_EB = 3L,
    GPR_UQ_SVGD = 4L,
    GPR_UQ_LAPLACE_SLICE = 5L,
    GPR_HOPT_SCG = 0L,
    GPR_HOPT_INLA = 1L,
    GPR_HOPT_MAP_LBFGS = 2L,
    GPR_HOPT_RGMIN_SCG = 3L,
    GPR_HOPT_RGMIN_OPT = 4L,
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

#' Library version components
#'
#' @return A list with integer `major`, `minor`, and `patch`.
#' @export
version_components <- function() .Call("gpridge_version_components", PACKAGE = "gpridge")

#' C ABI version
#'
#' @return A list with integer `major` and `minor`.
#' @export
abi_version <- function() .Call("gpridge_abi_version", PACKAGE = "gpridge")

#' Check a C ABI version
#'
#' @param major ABI major version.
#' @param minor ABI minor version.
#' @return `TRUE` when the loaded library implements that ABI.
#'   A mismatch raises `gpridge_error`.
#' @export
abi_check_version <- function(major, minor) {
  .Call("gpridge_abi_check_version", as.integer(major), as.integer(minor), PACKAGE = "gpridge")
}

#' Last C error record
#'
#' The thread-local text from `gpr_last_error()`.
#'
#' @return A length-one character vector.
#' @export
last_error <- function() .Call("gpridge_last_error", PACKAGE = "gpridge")

#' Copy the last C error
#'
#' @param capacity Buffer size in bytes. A non-positive value reports the
#'   required length and an empty `text`.
#' @return A list with `length` and `text`.
#' @export
last_error_copy <- function(capacity = 256L) {
  .Call("gpridge_last_error_copy", as.integer(capacity), PACKAGE = "gpridge")
}

#' Last C status code
#'
#' @return The integer status from the last `libgpridge` call.
#' @export
last_status <- function() .Call("gpridge_last_status", PACKAGE = "gpridge")

#' Whether the linear algebra backend needs MPI
#'
#' @return `TRUE` when the compiled backend requires MPI.
#' @export
backend_requires_mpi <- function() .Call("gpridge_backend_requires_mpi", PACKAGE = "gpridge")

#' Whether MPI has been initialized
#'
#' @return `TRUE` when `MPI_Init` has been called.
#' @export
mpi_initialized <- function() .Call("gpridge_mpi_initialized", PACKAGE = "gpridge")

#' MPI world rank
#'
#' @return The rank in `MPI_COMM_WORLD`, or `0` when MPI is not in use.
#' @export
mpi_world_rank <- function() .Call("gpridge_mpi_world_rank", PACKAGE = "gpridge")

#' MPI world size
#'
#' @return The size of `MPI_COMM_WORLD`, or `1` when MPI is not in use.
#' @export
mpi_world_size <- function() .Call("gpridge_mpi_world_size", PACKAGE = "gpridge")

#' OpenMP thread count
#'
#' @return The maximum OpenMP threads the library will use.
#' @export
omp_max_threads <- function() .Call("gpridge_omp_max_threads", PACKAGE = "gpridge")

#' Set the dense linear algebra thread count
#'
#' @param threads A positive integer thread count.
#' @return `NULL`, invisibly.
#' @export
set_linalg_threads <- function(threads) {
  .Call("gpridge_set_linalg_threads", as.integer(threads), PACKAGE = "gpridge")
  invisible(NULL)
}

#' Select the training matrix product
#'
#' An empty string selects the native backend. A `scheme2:` specification
#' selects an in-process Scheme II engine. Any other string is the path of
#' a library implementing the training-product ABI. A refused specification
#' leaves the previous selection in place.
#'
#' @param spec Product specification, or `""` for the native backend.
#' @return `NULL`, invisibly.
#' @export
set_training_product <- function(spec) {
  .Call("gpridge_set_training_product", as.character(spec), PACKAGE = "gpridge")
  invisible(NULL)
}

#' Thread-local rgpot potential used as the residual prior mean
#'
#' An empty string clears the choice. A search that builds its own model
#' reads it. The default is empty.
#' @param spec Potential name, or `NAME:key=value` parameters. `""` clears it.
#' @return `NULL`, invisibly.
#' @export
set_prior_mean_potential <- function(spec) {
  .Call("gpridge_set_prior_mean_potential", as.character(spec),
        PACKAGE = "gpridge")
  invisible(NULL)
}

#' Whether a training product was selected
#'
#' @return `TRUE` when a Scheme II engine or a product library is selected.
#' @export
training_product_configured <- function() {
  .Call("gpridge_training_product_configured", PACKAGE = "gpridge")
}

#' Check an AOTInductor model package
#'
#' Checks that the `.pt2` package runs on this host's CPU.
#'
#' @param path Path of the model package.
#' @return `TRUE` when the package runs or names no instruction set.
#'   An unreadable file or a missing instruction set raises `gpridge_error`.
#' @export
check_model_package <- function(path) {
  .Call("gpridge_check_model_package", as.character(path), PACKAGE = "gpridge")
}

#' Reset train-phase timers
#'
#' @return `NULL`, invisibly.
#' @export
train_phase_reset <- function() {
  .Call("gpridge_train_phase_reset", PACKAGE = "gpridge")
  invisible(NULL)
}

#' Read train-phase timers
#'
#' @return A list of seconds: `factor_s`, `solve_s`, `eigen_s`, `kernel_s`,
#'   and `hessian_s`.
#' @export
train_phase_read <- function() .Call("gpridge_train_phase_read", PACKAGE = "gpridge")

#' Read train-phase leaf timers
#'
#' @return A list of seconds: `setup_s`, `descriptor_s`, `posterior_s`,
#'   `subset_s`, `objective_s`, `condition_s`, `cache_s`, `curvature_s`,
#'   `energy_s`, and `schedule_s`.
#' @export
train_phase_read_leaves <- function() .Call("gpridge_train_phase_read_leaves", PACKAGE = "gpridge")

#' Default atoms configuration
#'
#' @return A named list of `gpr_atoms_config_t` fields at their library defaults.
#' @export
atoms_config_defaults <- function() .Call("gpridge_atoms_config_defaults", PACKAGE = "gpridge")

#' Configuration for identical moving atoms
#'
#' @param n_atoms Number of atoms, all moving and of one pair type.
#' @return A named list of `gpr_atoms_config_t` fields for that count.
#' @export
atoms_simple_config <- function(n_atoms) .Call("gpridge_atoms_simple_config", as.integer(n_atoms), PACKAGE = "gpridge")

#' Default model configuration
#'
#' @return A named list of `gpr_model_config_t` fields at their library defaults.
#' @export
model_config_defaults <- function() .Call("gpridge_model_config_defaults", PACKAGE = "gpridge")

#' Default dimer configuration
#'
#' @return A named list of `gpr_dimer_config_t` fields at their library defaults.
#' @export
dimer_config_defaults <- function() .Call("gpridge_dimer_config_defaults", PACKAGE = "gpridge")

#' Default NEB configuration
#'
#' @return A named list of `gpr_neb_config_t` fields at their library defaults.
#' @export
neb_config_defaults <- function() .Call("gpridge_neb_config_defaults", PACKAGE = "gpridge")

#' Default local-band configuration
#'
#' @return A named list of `gpr_local_band_config_t` fields at their library defaults.
#' @export
local_band_config_defaults <- function() .Call("gpridge_local_band_config_defaults", PACKAGE = "gpridge")

#' Default periodic-band configuration
#'
#' @return A named list of `gpr_periodic_band_config_t` fields at their library defaults.
#' @export
periodic_band_config_defaults <- function() .Call("gpridge_periodic_band_config_defaults", PACKAGE = "gpridge")

#' Default minimizer configuration
#'
#' @return A named list of `gpr_minimize_config_t` fields at their library defaults.
#' @export
minimize_config_defaults <- function() .Call("gpridge_minimize_config_defaults", PACKAGE = "gpridge")

#' Default OCINEB configuration
#'
#' @return A named list of `gpr_ocineb_config_t` fields at their library defaults.
#' @export
ocineb_config_defaults <- function() .Call("gpridge_ocineb_config_defaults", PACKAGE = "gpridge")

#' Model type code
#'
#' @param model A `gpr_model` handle.
#' @return The integer model type: `0` for a GP and `1` for a TP.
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

#' Predict energy, gradient, and variances
#'
#' @param model A trained `gpr_model`.
#' @param query Numeric coordinates.
#' @param checked Use the extent-checked C entry point.
#' @return A list with `energy`, `gradient`, `variance`, and
#'   `gradient_variance`.
#' @export
model_predict_full <- function(model, query, checked = TRUE) {
  .Call("gpridge_model_predict_full", model, as.numeric(query), isTRUE(checked), PACKAGE = "gpridge")
}

#' Predict a batch of queries
#'
#' @param model A trained `gpr_model`.
#' @param queries Numeric matrix, one query per row.
#' @param with_variance `TRUE` also returns energy and gradient variances.
#' @param checked Use the extent-checked C entry point.
#' @return A list with `energies`, `gradients`, `variances`, and
#'   `gradient_variances`. The variance entries are `NULL` when
#'   `with_variance` is `FALSE`.
#' @export
model_predict_batch <- function(model, queries, with_variance = TRUE, checked = TRUE) {
  .Call("gpridge_model_predict_batch", model, as.matrix(queries),
        isTRUE(with_variance), isTRUE(checked), PACKAGE = "gpridge")
}

#' Predict energy-variance intervals
#'
#' @param model A trained `gpr_model`.
#' @param queries Numeric matrix, one query per row.
#' @param checked Use the extent-checked C entry point.
#' @return A list with numeric vectors `lower` and `upper`, one entry per
#'   query.
#' @export
model_predict_energy_variance_interval <- function(model, queries, checked = TRUE) {
  .Call("gpridge_model_predict_energy_variance_interval", model,
        as.matrix(queries), isTRUE(checked), PACKAGE = "gpridge")
}

#' Noise-floor report
#'
#' @param model A `gpr_model` handle.
#' @return A list with `sigma2_requested`, `sigma2_floored`,
#'   `certificate_gap`, `sigma2_interval`, `floor_active`, and `certified`.
#' @export
model_noise_floor_report <- function(model) .Call("gpridge_model_noise_floor_report", model, PACKAGE = "gpridge")

#' Predict the mean Hessian
#'
#' @param model A trained `gpr_model`.
#' @param query Numeric coordinates.
#' @param checked Use the extent-checked C entry point.
#' @return A numeric matrix, the Hessian at `query`.
#' @export
model_predict_hessian <- function(model, query, checked = TRUE) {
  .Call("gpridge_model_predict_hessian", model, as.numeric(query),
        isTRUE(checked), PACKAGE = "gpridge")
}

#' Predict a Hessian-vector product
#'
#' @param model A trained `gpr_model`.
#' @param query Numeric coordinates.
#' @param direction Numeric direction, the same length as `query`.
#' @param checked Use the extent-checked C entry point.
#' @return The numeric product of the mean Hessian with `direction`.
#' @export
model_predict_hessian_action <- function(model, query, direction, checked = TRUE) {
  .Call("gpridge_model_predict_hessian_action", model, as.numeric(query),
        as.numeric(direction), isTRUE(checked), PACKAGE = "gpridge")
}

#' Whether a query is inside the kernel support
#'
#' @param model A trained `gpr_model`.
#' @param query Numeric coordinates.
#' @param checked Use the extent-checked C entry point.
#' @return `TRUE` when the query is supported.
#' @export
model_prediction_supported <- function(model, query, checked = TRUE) {
  .Call("gpridge_model_prediction_supported", model, as.numeric(query),
        isTRUE(checked), PACKAGE = "gpridge")
}

#' Prediction factors at a query
#'
#' @param model A trained `gpr_model`.
#' @param query Numeric coordinates.
#' @param capacity Positive length of the factor buffers, in doubles.
#' @return A list with `energy`, `scale`, `mean`, `kstar`, and `weights`.
#' @export
model_prediction_factors <- function(model, query, capacity = 1024L) {
  .Call("gpridge_model_prediction_factors", model, as.numeric(query),
        as.integer(capacity), PACKAGE = "gpridge")
}

#' Iterations of the last fit
#'
#' @param model A `gpr_model` handle.
#' @return rgmin's SCG steps plus the L-BFGS fallback steps that finish a
#'   stalled rgmin SCG fit. After a restarted marginal-likelihood fit the
#'   count covers both passes. An INLA train counts the Newton steps of that
#'   mode search instead. A chemistry-factorized grid that selects a scale
#'   reports zero rgmin steps. An atomic-environment fit reports that
#'   optimizer's steps.
#' @export
model_fit_iterations <- function(model) .Call("gpridge_model_fit_iterations", model, PACKAGE = "gpridge")

#' Restarts of the last fit
#'
#' @param model An initialized `gpr_model`.
#' @return `1` when a marginal-likelihood fit restarted once, otherwise `0`.
#' @export
model_fit_restarts <- function(model) .Call("gpridge_model_fit_restarts", model, PACKAGE = "gpridge")

#' Why the last fit stopped
#'
#' @param model A `gpr_model` handle.
#' @return `"budget"`, `"library"`, `"restored scg point"`,
#'   `"wall-clock limit"`, `"non-finite marginal likelihood"`, `"unset"`,
#'   or `"missing"`. An INLA train uses `"budget"` when its Newton search
#'   uses the step cap without meeting its gradient tolerance, and
#'   `"library"` otherwise: the gradient test stopped it, or it failed
#'   before the cap. A chemistry-factorized grid that selects a scale
#'   reports `"library"`. An atomic-environment fit reports `"budget"` or
#'   `"library"` for that optimizer.
#' @export
model_fit_stop_reason <- function(model) .Call("gpridge_model_fit_stop_reason", model, PACKAGE = "gpridge")

#' Set the random Fourier feature count
#'
#' @param model A `gpr_model` handle.
#' @param n_features Number of random Fourier features.
#' @param force_tol_fraction Fraction of the force tolerance used by the
#'   feature selection.
#' @return `model`, invisibly.
#' @export
model_set_rff_features <- function(model, n_features, force_tol_fraction = 0) {
  .Call("gpridge_model_set_rff_features", model, as.integer(n_features),
        as.numeric(force_tol_fraction), PACKAGE = "gpridge")
  invisible(model)
}

#' Random Fourier feature selection
#'
#' @param model A `gpr_model` handle.
#' @return A named list with `accepted`, `deferred`, `automatic`, `features`,
#'   the fit tolerances, and the gram sizes.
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

#' Set how many observations the hyperparameter fit uses (ABI 1.29)
#'
#' The posterior always uses every observation. A fit on a subset depends on
#' the order of the observations; a fit on every one does not.
#' @param model A `gpr_model` handle.
#' @param rows Largest number of observations in the fit, 0 for every one.
#' @return `model`, invisibly.
#' @export
model_set_fit_rows <- function(model, rows) {
  .Call("gpridge_model_set_fit_rows", model, as.integer(rows),
        PACKAGE = "gpridge")
  invisible(model)
}

#' Rgpot potential used as the residual prior mean of one model
#'
#' An empty string clears it. The model must already be initialised.
#' Combining the spec with the ZBL or Morse prior mean is an error and
#' leaves the previous mean in place.
#' @param model A `gpr_model` handle.
#' @param spec Potential name, or `NAME:key=value` parameters. `""` clears it.
#' @return `model`, invisibly.
#' @export
model_set_prior_mean_potential <- function(model, spec) {
  .Call("gpridge_model_set_prior_mean_potential", model, as.character(spec),
        PACKAGE = "gpridge")
  invisible(model)
}

#' Number of observations the next hyperparameter fit may use (ABI 1.29)
#' @param model A `gpr_model` handle.
#' @return An integer, 0 for every observation.
#' @export
model_fit_rows <- function(model) {
  .Call("gpridge_model_fit_rows", model, PACKAGE = "gpridge")
}

#' Number of kernel length scales
#'
#' @param model A `gpr_model` handle.
#' @return The number of length scales.
#' @export
model_n_lengthscales <- function(model) .Call("gpridge_model_n_lengthscales", model, PACKAGE = "gpridge")

#' Set kernel length scales
#'
#' @param model A `gpr_model` handle.
#' @param values Numeric length scales, one per `model_n_lengthscales()`.
#' @return `model`, invisibly.
#' @export
model_set_lengthscales <- function(model, values) {
  .Call("gpridge_model_set_lengthscales", model, as.numeric(values), PACKAGE = "gpridge")
  invisible(model)
}

#' Set the signal variance
#'
#' @param model A `gpr_model` handle.
#' @param value Positive `magnSigma2`.
#' @return `model`, invisibly.
#' @export
model_set_magn_sigma2 <- function(model, value) {
  .Call("gpridge_model_set_magn_sigma2", model, as.numeric(value), PACKAGE = "gpridge")
  invisible(model)
}

#' Observation noise variance
#'
#' @param model A `gpr_model` handle.
#' @return The noise variance `sigma2`.
#' @export
model_sigma2 <- function(model) .Call("gpridge_model_sigma2", model, PACKAGE = "gpridge")

#' Set the observation noise variance
#'
#' @param model A `gpr_model` handle.
#' @param value Non-negative noise variance.
#' @return `model`, invisibly.
#' @export
model_set_sigma2 <- function(model, value) {
  .Call("gpridge_model_set_sigma2", model, as.numeric(value), PACKAGE = "gpridge")
  invisible(model)
}

#' Kernel jitter
#'
#' @param model A `gpr_model` handle.
#' @return The jitter added to the kernel diagonal.
#' @export
model_jitter <- function(model) .Call("gpridge_model_jitter", model, PACKAGE = "gpridge")

#' Select the posterior solver
#'
#' Passes `enabled` through to `gpr_model_set_hssvd_backend`.
#'
#' @param model A `gpr_model` handle.
#' @param enabled A `GPR_HSSVD_BACKEND_*` value. `0` means the default.
#'   Anything outside `0` through `2` is refused. `TRUE` selects HS-SVD
#'   and `FALSE` selects Cholesky.
#' @return `model`, invisibly.
#' @export
model_set_hssvd_backend <- function(model, enabled) {
  .Call("gpridge_model_set_hssvd_backend", model, enabled, PACKAGE = "gpridge")
  invisible(model)
}

#' Whether the stored solver is not Cholesky
#'
#' @param model A `gpr_model` handle.
#' @return `TRUE` unless the stored backend is `GPR_HSSVD_BACKEND_CHOLESKY`.
#'   `GPR_HSSVD_BACKEND_DEFAULT` (`0`) is not Cholesky, so it reports `TRUE`.
#' @export
model_hssvd_backend <- function(model) {
  .Call("gpridge_model_hssvd_backend", model, PACKAGE = "gpridge")
}

#' Posterior weights
#'
#' @param model A trained `gpr_model`.
#' @param capacity Positive length of the weight buffer, in doubles.
#' @return A numeric vector of posterior weights.
#' @export
model_alpha <- function(model, capacity) {
  .Call("gpridge_model_alpha", model, as.integer(capacity), PACKAGE = "gpridge")
}

#' Student-t prefactor
#'
#' @param model A TP `gpr_model`.
#' @return The numeric prefactor.
#' @export
model_tp_prefactor <- function(model) .Call("gpridge_model_tp_prefactor", model, PACKAGE = "gpridge")

#' Potential from an R force function
#'
#' @param force R force function, as for [dimer_search()].
#' @return A potential handle.
#' @export
potential_from_force <- function(force) {
  .Call("gpridge_potential_from_force", .safe_force(force), PACKAGE = "gpridge")
}

#' Potential from an R force function that reports uncertainty
#'
#' @param force R function of positions and atomic numbers. It returns a
#'   list with numeric `energy`, `forces`, and the uncertainty the
#'   C callback reads.
#' @return A potential handle.
#' @export
potential_from_force_with_uncertainty <- function(force) {
  .Call("gpridge_potential_from_force_with_uncertainty", .safe_force(force), PACKAGE = "gpridge")
}

#' Energy and forces from a potential
#'
#' @param pot A potential handle.
#' @param positions Numeric coordinates, length `3 *` the atom count.
#' @param atomic_numbers Integer atomic numbers.
#' @param box Nine cell entries, row-major, or `NULL`.
#' @return A list with `energy`, `forces`, and `energy_noise_rms`.
#' @export
potential_force <- function(pot, positions, atomic_numbers, box = NULL) {
  .Call("gpridge_potential_force", pot, as.numeric(positions),
        .atomic_numbers(atomic_numbers), .cell9(box), PACKAGE = "gpridge")
}

#' Energy, forces, and uncertainty from a potential
#'
#' @param pot A potential handle.
#' @param positions Numeric coordinates, length `3 *` the atom count.
#' @param atomic_numbers Integer atomic numbers.
#' @param box Nine cell entries, row-major, or `NULL`.
#' @return A list with `energy`, `forces`, `energy_noise_rms`, and
#'   `force_noise_rms`.
#' @export
potential_force_with_uncertainty <- function(pot, positions, atomic_numbers, box = NULL) {
  .Call("gpridge_potential_force_with_uncertainty", pot, as.numeric(positions),
        .atomic_numbers(atomic_numbers), .cell9(box), PACKAGE = "gpridge")
}

#' LEPS potential
#'
#' @param r Numeric coordinates of length 2.
#' @return A list with `energy` and `gradient`.
#' @export
leps <- function(r) .Call("gpridge_leps", as.numeric(r), PACKAGE = "gpridge")

#' Lennard-Jones oracle
#'
#' @param x Numeric coordinates, length `3 * n_atoms`.
#' @param n_atoms Number of atoms.
#' @param epsilon Well depth.
#' @param sigma Zero-crossing distance.
#' @return A list with `energy` and `gradient`.
#' @export
oracle_lj <- function(x, n_atoms, epsilon = 1, sigma = 1) {
  .Call("gpridge_oracle_lj", as.numeric(x), .positive_atoms(n_atoms),
        as.numeric(epsilon), as.numeric(sigma), PACKAGE = "gpridge")
}

#' Muller-Brown oracle
#'
#' @param xy Numeric coordinates of length 2.
#' @return A list with `energy` and `gradient`.
#' @export
oracle_muller_brown <- function(xy) .Call("gpridge_oracle_muller_brown", as.numeric(xy), PACKAGE = "gpridge")

#' LEPS oracle
#'
#' @param r Numeric coordinates of length 2.
#' @return A list with `energy` and `gradient`.
#' @export
oracle_leps <- function(r) .Call("gpridge_oracle_leps", as.numeric(r), PACKAGE = "gpridge")

#' Request an index certificate on the next NEB search
#'
#' @param enable `TRUE` requests the certificate.
#' @param step Certificate step. The default is `0`.
#' @return `NULL`, invisibly.
#' @export
neb_request_index_certificate <- function(enable, step = 0) {
  .Call("gpridge_neb_request_index_certificate", isTRUE(enable), as.numeric(step), PACKAGE = "gpridge")
  invisible(NULL)
}

#' Request SIDPP on the next periodic search
#'
#' @param enable `TRUE` requests SIDPP.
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

#' Nudged elastic band on a potential
#'
#' @param pot A potential handle.
#' @param atomic_numbers Integer atomic numbers.
#' @param box Nine cell entries, row-major.
#' @param reactant,product Numeric endpoints of equal length.
#' @param n_images Intermediate images, not counting the endpoints.
#' @param mode `"standard"`, `"aie"`, `"oie"`, `"gp_aie"`, `"gp_oie"`, or `"gp_local"`. `NULL` keeps the library default.
#' @param max_outer_iter,conv_tol,verbose `NULL` keeps the library default.
#' @return The same list as [neb_search()].
#' @export
neb_search_potential <- function(pot, atomic_numbers, box, reactant, product, n_images,
                                 mode = NULL, max_outer_iter = NULL, conv_tol = NULL,
                                 verbose = NULL) {
  .Call("gpridge_neb_search_potential", pot, .atomic_numbers(atomic_numbers),
        .cell9(box), as.numeric(reactant), as.numeric(product),
        as.integer(n_images), .pick(mode, .neb_modes, "mode"),
        .opt_int(max_outer_iter), .opt_num(conv_tol), .opt_int(verbose), PACKAGE = "gpridge")
}

#' GP-accelerated nudged elastic band
#'
#' @param oracle R function of the positions, as for [neb_search()].
#' @param atoms A `gpr_atoms` handle.
#' @param reactant,product Numeric endpoints of equal length.
#' @param n_images Intermediate images, not counting the endpoints.
#' @param mode A NEB mode. The default is `"gp_oie"`.
#' @param max_outer_iter,conv_tol,verbose `NULL` keeps the library default.
#' @return The same list as [neb_search()].
#' @export
neb_search_gp <- function(oracle, atoms, reactant, product, n_images,
                          mode = "gp_oie", max_outer_iter = NULL, conv_tol = NULL,
                          verbose = NULL) {
  .Call("gpridge_neb_search_gp", .safe_oracle(oracle), atoms,
        as.numeric(reactant), as.numeric(product), as.integer(n_images),
        .pick(mode, .neb_modes, "mode"), .opt_int(max_outer_iter),
        .opt_num(conv_tol), .opt_int(verbose), PACKAGE = "gpridge")
}

#' GP-accelerated band on a potential
#'
#' @param pot A potential handle.
#' @param atoms A `gpr_atoms` handle.
#' @param reactant,product Numeric endpoints of equal length.
#' @param n_images Intermediate images, not counting the endpoints.
#' @param box Nine cell entries, row-major, or `NULL`.
#' @param mode A NEB mode. The default is `"gp_oie"`.
#' @param max_outer_iter,conv_tol,verbose `NULL` keeps the library default.
#' @return The same list as [neb_search()].
#' @export
neb_search_gp_potential <- function(pot, atoms, reactant, product, n_images,
                                    box = NULL, mode = "gp_oie", max_outer_iter = NULL,
                                    conv_tol = NULL, verbose = NULL) {
  .Call("gpridge_neb_search_gp_potential", pot, atoms,
        .cell9(box),
        as.numeric(reactant), as.numeric(product), as.integer(n_images),
        .pick(mode, .neb_modes, "mode"), .opt_int(max_outer_iter),
        .opt_num(conv_tol), .opt_int(verbose), PACKAGE = "gpridge")
}

#' Local band on a potential
#'
#' @param pot A potential handle.
#' @param atomic_numbers Integer atomic numbers, or `NULL`.
#' @param reactant,product Numeric endpoints of equal length.
#' @param n_images Intermediate images, not counting the endpoints.
#' @param box Nine cell entries, row-major, or `NULL`.
#' @param atoms A `gpr_atoms` handle, or `NULL`.
#' @param max_outer_iter,conv_tol,verbose `NULL` keeps the library default.
#' @param initial_sweep,inner_max,refit_iters Fields of `gpr_local_band_config_t`. `NULL` keeps the library default.
#' @return The same list as [neb_search()].
#' @export
neb_search_local_potential <- function(pot, atomic_numbers, reactant, product, n_images,
                                       box = NULL, atoms = NULL,
                                       max_outer_iter = NULL, conv_tol = NULL, verbose = NULL,
                                       initial_sweep = NULL, inner_max = NULL, refit_iters = NULL) {
  .Call("gpridge_neb_local_potential", pot,
        if (is.null(atomic_numbers)) NULL else .atomic_numbers(atomic_numbers),
        .cell9(box), atoms,
        as.numeric(reactant), as.numeric(product), as.integer(n_images),
        .opt_int(max_outer_iter), .opt_num(conv_tol), .opt_int(verbose),
        .opt_int(initial_sweep), .opt_int(inner_max), .opt_int(refit_iters), PACKAGE = "gpridge")
}

#' Periodic band on a potential
#'
#' @param pot A potential handle.
#' @param atomic_numbers Integer atomic numbers, or `NULL`.
#' @param box Nine cell entries, row-major, or `NULL`.
#' @param reactant,product Numeric endpoints, length `3 * n_atoms`.
#' @param n_images Intermediate images, not counting the endpoints.
#' @param atoms A `gpr_atoms` handle, or `NULL`.
#' @param fmax,steps,verbose,convergence_norm Fields of `gpr_periodic_band_config_t`. `convergence_norm` is
#'   `"l2"`, `"linf"`, or `"max_atom"`. `NULL` keeps the library default.
#' @return The same list as [neb_search()].
#' @export
neb_search_periodic_potential <- function(pot, atomic_numbers, box, reactant, product, n_images,
                                          atoms = NULL, fmax = NULL, steps = NULL,
                                          verbose = NULL, convergence_norm = NULL) {
  .Call("gpridge_neb_periodic_potential", pot,
        if (is.null(atomic_numbers)) NULL else .atomic_numbers(atomic_numbers),
        .cell9(box), atoms,
        as.numeric(reactant), as.numeric(product), as.integer(n_images),
        .opt_num(fmax), .opt_int(steps), .opt_int(verbose),
        .pick(convergence_norm, .norms, "convergence_norm"), PACKAGE = "gpridge")
}

#' OCINEB search
#'
#' @param oracle R function of the positions, as for [neb_search()].
#' @param atoms A `gpr_atoms` handle.
#' @param reactant,product Numeric endpoints of equal length.
#' @param n_images Intermediate images, not counting the endpoints.
#' @param mode A NEB mode. The default is `"gp_oie"`.
#' @param max_outer_iter,conv_tol,verbose `NULL` keeps the library default.
#' @param use_mmf MMF bursts. `NULL` keeps the library default.
#' @return The same list as [neb_search()].
#' @export
ocineb_search <- function(oracle, atoms, reactant, product, n_images,
                          mode = "gp_oie", max_outer_iter = NULL, conv_tol = NULL,
                          verbose = NULL, use_mmf = NULL) {
  .Call("gpridge_ocineb_search", .safe_oracle(oracle), atoms,
        as.numeric(reactant), as.numeric(product), as.integer(n_images),
        .pick(mode, .neb_modes, "mode"), .opt_int(max_outer_iter),
        .opt_num(conv_tol), .opt_int(verbose), .opt_int(use_mmf), PACKAGE = "gpridge")
}

#' Dimer search through the raw C entry point
#'
#' @param force R force function, as for [dimer_search()].
#' @param atoms A `gpr_atoms` handle.
#' @param positions,orientation Numeric vectors of equal length.
#' @param force_tol Force convergence threshold. `NULL` keeps the library default.
#' @param report_level `0` silent through `2` verbose, or `NULL`.
#' @return A list with `positions`, `energy`, `orientation`, `curvature`,
#'   `n_force_calls`, and `n_gp_calls`.
#' @export
dimer_search_raw <- function(force, atoms, positions, orientation,
                             force_tol = NULL, report_level = NULL) {
  .Call("gpridge_dimer_search_raw", .safe_force(force), atoms,
        as.numeric(positions), as.numeric(orientation),
        .opt_num(force_tol), .opt_int(report_level), PACKAGE = "gpridge")
}

#' Dimer search on a potential
#'
#' @param pot A potential handle.
#' @param atoms A `gpr_atoms` handle.
#' @param positions,orientation Numeric vectors of equal length.
#' @param force_tol Force convergence threshold. `NULL` keeps the library default.
#' @param report_level `0` silent through `2` verbose, or `NULL`.
#' @return A list with `positions`, `energy`, `orientation`, `curvature`,
#'   `n_force_calls`, and `n_gp_calls`.
#' @export
dimer_search_potential <- function(pot, atoms, positions, orientation,
                                   force_tol = NULL, report_level = NULL) {
  .Call("gpridge_dimer_search_potential", pot, atoms,
        as.numeric(positions), as.numeric(orientation),
        .opt_num(force_tol), .opt_int(report_level), PACKAGE = "gpridge")
}

#' Cap inner steps of the next minimization
#'
#' @param max_inner_steps Positive inner-step budget.
#' @return `NULL`, invisibly.
#' @export
minimize_request_max_inner_steps <- function(max_inner_steps) {
  .Call("gpridge_minimize_request_max_inner_steps", as.integer(max_inner_steps), PACKAGE = "gpridge")
  invisible(NULL)
}

#' Minimize an oracle
#'
#' @param oracle R function of the positions. It returns a list with numeric
#'   `energy` and `gradient`.
#' @param x_init Numeric initial coordinates.
#' @param atoms A `gpr_atoms` handle.
#' @param conv_tol,max_iter,max_oracle_calls,verbose `NULL` keeps the library default.
#' @return A list with `x_final`, `e_final`, `g_final`, `converged`, and
#'   `oracle_calls`.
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
  if (is.matrix(x)) {
    storage.mode(x) <- "double"
    x
  } else {
    matrix(as.numeric(x), nrow = 1L)
  }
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
#' Joint posterior covariance of energies and gradients (ABI 1.27).
#'
#' The symmetric matrix of order `nrow(points) * (1 + ncol(points))` over the
#' energy of every point, then each gradient column. It is the covariance of
#' the latent function, without observation noise or calibration, so its
#' diagonal is not `model_posterior_variance_batch()`.
#' @param model A `gpr_model` handle.
#' @param points Numeric matrix with one point per row.
#' @param options A list from `derivative_options_defaults()`, or `NULL`.
#' @param checked Use the extent-checked C entry point.
#' @return The matrix written by `gpr_model_posterior_covariance_batch`.
#' @export
model_posterior_covariance_batch <- function(model, points, options = NULL,
                                             checked = TRUE) {
  .Call("gpridge_model_posterior_covariance_batch", model, .points(points),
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
