# Optimizer iterations of the five-row Lennard-Jones fit at max_iter = 25: the
# MAP fit, and the marginal-likelihood fit of a model that has taken it or of a
# fresh one. The count is the SCG steps plus the L-BFGS fallback. This fit
# stops with "library".
fit_pins <- function(stop_reason) {
  switch(
    stop_reason,
    library = list(map = 18L, marginal_likelihood = 28L),
    tolerances = list(map = 14L, marginal_likelihood = 18L),
    stop("unpinned fit stop reason: ", stop_reason)
  )
}

test_that("the C error text is the condition message", {
  err <- tryCatch(
    atoms_create(4L, actdist_fro = -1),
    gpridge_error = function(e) e
  )
  expect_s3_class(err, "gpridge_error")
  expect_s3_class(err, "error")
  expect_match(conditionMessage(err), "actdist_fro", fixed = TRUE)
  expect_identical(conditionMessage(err), last_error_message())
  expect_identical(err$status_name, "GPR_ERR_INVALID_ARG")
  expect_identical(err$status_name, status_name(err$status))
})

test_that("length scales of an uninitialised model are an invalid argument", {
  # gpr_model_n_lengthscales is 0 before model_init, and
  # gpr_model_get_lengthscales returns GPR_ERR_INVALID_ARG for that model.
  model <- model_create("gp")
  err <- tryCatch(
    model_lengthscales(model),
    gpridge_error = function(e) e
  )
  expect_s3_class(err, "gpridge_error")
  expect_identical(err$status_name, "GPR_ERR_INVALID_ARG")
  expect_identical(conditionMessage(err), last_error_message())
  expect_identical(err$status_name, status_name(err$status))
})

test_that("use_hssvd_backend reaches the C API as a gpr_hssvd_backend_t", {
  k <- gpr_constants()
  n_obs <- 5L
  positions <- matrix(0, n_obs, 6L)
  energies <- numeric(n_obs)
  gradients <- matrix(0, n_obs, 6L)
  for (i in seq_len(n_obs)) {
    x <- c(0, 0, 0, 1 + 0.12 * (i - 1), 0.04 * (i - 1), 0)
    pot <- lennard_jones(x, 2L)
    positions[i, ] <- x
    energies[i] <- pot$energy
    gradients[i, ] <- pot$gradient
  }
  atoms <- atoms_simple(2L)
  model <- model_create("gp")
  model_init(model, atoms, max_iter = 25L,
             use_hssvd_backend = k$GPR_HSSVD_BACKEND_CHOLESKY)
  expect_false(model_hssvd_backend(model))
  model_train(model, positions, energies, gradients)
  expect_false(model_hssvd_backend(model))
  expect_true(is.finite(model_predict(model, c(0, 0, 0, 1.2, 0.02, 0))$energy))

  for (invalid in list(-1L, 3L, 7L, 3)) {
    err <- tryCatch(
      model_init(model, atoms, use_hssvd_backend = invalid),
      gpridge_error = function(e) e
    )
    expect_s3_class(err, "gpridge_error")
    expect_identical(err$status_name, "GPR_ERR_INVALID_ARG")
    expect_match(conditionMessage(err), "use_hssvd_backend", fixed = TRUE)
    expect_identical(model_n_observations(model), n_obs)
    err <- tryCatch(
      model_set_hssvd_backend(model, invalid),
      gpridge_error = function(e) e
    )
    expect_s3_class(err, "gpridge_error")
    expect_identical(err$status_name, "GPR_ERR_INVALID_ARG")
    expect_false(model_hssvd_backend(model))
  }
  expect_error(model_set_hssvd_backend(model, NA), "NA", fixed = TRUE)
  expect_error(model_set_hssvd_backend(model, 2.5), "whole number", fixed = TRUE)
  expect_error(model_set_hssvd_backend(model, "1"), "whole number", fixed = TRUE)
  expect_error(model_set_hssvd_backend(model, c(1L, 2L)), "single value",
               fixed = TRUE)
  expect_error(model_init(model, atoms, use_hssvd_backend = NA), "NA",
               fixed = TRUE)
  expect_false(model_hssvd_backend(model))

  model_set_hssvd_backend(model, k$GPR_HSSVD_BACKEND_HSSVD)
  expect_true(model_hssvd_backend(model))
  model_set_hssvd_backend(model, 2)
  expect_false(model_hssvd_backend(model))
  model_set_hssvd_backend(model, k$GPR_HSSVD_BACKEND_DEFAULT)
  expect_identical(k$GPR_HSSVD_BACKEND_DEFAULT, 0L)
  expect_true(model_hssvd_backend(model))
  model_init(model, atoms, use_hssvd_backend = FALSE)
  expect_false(model_hssvd_backend(model))
  model_init(model, atoms, use_hssvd_backend = k$GPR_HSSVD_BACKEND_DEFAULT)
  expect_true(model_hssvd_backend(model))
})

test_that("model_config_defaults lists every gpr_model_config_t field", {
  cfg <- model_config_defaults()
  expect_identical(names(cfg), c(
    "sigma2", "jitter_sigma2", "magn_sigma2", "const_sigma2", "prior_mu",
    "prior_nu", "prior_s2", "optim_alg", "max_iter", "tol_func", "tol_sol",
    "report_level", "tp_hyperprior_a", "tp_hyperprior_b",
    "use_zbl_prior_mean", "use_ff_prior_mean", "use_hssvd_backend"
  ))
  expect_identical(cfg$use_hssvd_backend,
                   gpr_constants()$GPR_HSSVD_BACKEND_HSSVD)
})

test_that("a GP mode on a length that is not three times an atom count is the C refusal", {
  err <- tryCatch(
    neb_search(
      function(x) list(energy = 0, gradient = x),
      c(0, 0), c(1, 0), n_images = 1L, mode = "gp_oie"
    ),
    gpridge_error = function(e) e
  )
  expect_s3_class(err, "gpridge_error")
  expect_match(conditionMessage(err), "gpr_neb_search_gp", fixed = TRUE)
  expect_identical(conditionMessage(err), last_error_message())
  expect_identical(err$status_name, "GPR_ERR_INVALID_ARG")
})

test_that("the default GP mode runs when the length names atoms", {
  out <- neb_search(
    function(x) list(energy = sum(x * x) / 2, gradient = x),
    c(0, 0, 0, 0.4, 0, 0),
    c(0, 0, 0, 0.6, 0, 0),
    n_images = 2L,
    max_outer_iter = 3L,
    conv_tol = 1
  )
  expect_type(out, "list")
  expect_true(out$n_images >= 2L)
  expect_true(out$gp_used)
})

test_that("atoms count moving atoms and pair types", {
  simple <- atoms_simple(5L)
  expect_identical(atoms_n_moving(simple), 5L)
  expect_identical(atoms_n_pairtypes(simple), 1L)

  frozen <- atoms_create(
    4L,
    frozen = c(0L, 1L, 0L, 1L),
    types = c(0L, 1L, 0L, 1L),
    atomic_numbers = c(1L, 29L, 1L, 29L)
  )
  expect_identical(atoms_n_moving(frozen), 2L)
  expect_identical(atoms_n_pairtypes(frozen), 3L)
  expect_output(print(frozen), "2 moving")
})

test_that("a GP trained on Lennard-Jones dimers predicts", {
  n_obs <- 4L
  n_coords <- 6L
  positions <- matrix(0, n_obs, n_coords)
  energies <- numeric(n_obs)
  gradients <- matrix(0, n_obs, n_coords)
  for (i in seq_len(n_obs)) {
    x <- numeric(n_coords)
    x[4] <- 1 + 0.15 * (i - 1)
    x[5] <- 0.05 * (i - 1)
    pot <- lennard_jones(x, 2L)
    positions[i, ] <- x
    energies[i] <- pot$energy
    gradients[i, ] <- pot$gradient
  }
  atoms <- atoms_simple(2L)
  model <- model_create("gp")
  model_init(model, atoms, max_iter = 200L, report_level = 0L)
  model_train(model, positions, energies, gradients)
  expect_identical(model_n_observations(model), n_obs)
  expect_gt(length(model_lengthscales(model)), 0L)
  expect_true(is.finite(model_magn_sigma2(model)))

  pred <- model_predict(model, positions[1, ])
  expect_lt(abs(pred$energy - energies[1]), 1e-2)
  expect_length(pred$gradient, n_coords)
  variance <- model_predict_variance(model, positions[1, ])
  expect_gte(variance$variance, 0)
  expect_length(variance$gradient, n_coords)
})

test_that("the Muller-Brown band converges", {
  oracle <- function(x) {
    pot <- muller_brown(x)
    list(energy = pot$energy, gradient = pot$gradient)
  }
  result <- neb_search(
    oracle,
    c(-0.558224, 1.441726),
    c(0.623499, 0.028038),
    n_images = 7L,
    mode = "standard",
    max_outer_iter = 400L,
    conv_tol = 0.5,
    verbose = 0L
  )
  expect_true(result$converged)
  expect_identical(result$n_images, 9L)
  expect_length(result$energies, 9L)
  expect_lt(abs(result$barrier - 106), 12)
  expect_gt(result$oracle_calls, 0)
})

test_that("a local band on a bowl reports its oracle calls", {
  oracle <- function(x) list(energy = 0.5 * sum(x * x), gradient = x)
  result <- neb_search_local(
    oracle,
    c(0.4, 0, 0),
    c(-0.2, 0, 0),
    n_images = 1L,
    max_outer_iter = 2L,
    conv_tol = 1,
    verbose = 0L,
    initial_sweep = 0L,
    inner_max = 1L,
    refit_iters = 0L
  )
  expect_gte(
    result$oracle_calls,
    result$oracle_calls_to_convergence + result$n_certificate_calls
  )
})

test_that("max_energy_image indexes the reported energies", {
  oracle <- function(x) list(energy = 0.5 * sum(x * x), gradient = x)
  result <- neb_search_local(
    oracle,
    c(0.4, 0, 0),
    c(-0.2, 0, 0),
    n_images = 3L,
    max_outer_iter = 2L,
    conv_tol = 1,
    verbose = 0L,
    initial_sweep = 0L,
    inner_max = 1L,
    refit_iters = 0L
  )
  image <- result$max_energy_image
  expect_gte(image, 1L)
  expect_lte(image, result$n_images)
  interior <- result$energies[-c(1L, result$n_images)]
  expect_equal(result$energies[image], max(interior), tolerance = 1e-12)
  expect_equal(
    result$barrier,
    result$energies[image] - result$energies[1],
    tolerance = 1e-12
  )
})

test_that("a periodic band holds the frozen atom and does not certify", {
  n_atoms <- 2L
  reactant <- c(0.4, 0, 0, 0.2, 0, 0)
  product <- c(-0.3, 0, 0, 0.2, 0, 0)
  atoms <- atoms_create(
    n_atoms,
    frozen = c(0L, 1L),
    atomic_numbers = c(1L, 1L)
  )
  oracle <- function(x) list(energy = 0.5 * sum(x * x), gradient = x)
  result <- neb_search_periodic(
    oracle, atoms,
    box = c(8, 0, 0, 0, 8, 0, 0, 0, 8),
    reactant, product,
    n_images = 3L,
    fmax = 0.05,
    steps = 40L,
    verbose = 0L,
    convergence_norm = "l2"
  )
  expect_identical(result$n_certificate_calls, 0)
  expect_false(result$certified)
  expect_length(result$positions, result$n_images)
  for (image in result$positions) {
    expect_identical(image[4:6], product[4:6])
  }
})

test_that("a dimer search converges to the bond maximum", {
  force <- function(positions, atomic_numbers) {
    dx <- positions[4] - positions[1]
    dy <- positions[5] - positions[2]
    dz <- positions[6] - positions[3]
    r <- sqrt(dx * dx + dy * dy + dz * dz)
    d <- r - 3
    energy <- 0.25 * d^4 - 0.5 * d^2
    dE <- d^3 - d
    scale <- -dE / r
    forces <- numeric(length(positions))
    forces[1] <- -scale * dx
    forces[2] <- -scale * dy
    forces[3] <- -scale * dz
    forces[4] <- scale * dx
    forces[5] <- scale * dy
    forces[6] <- scale * dz
    list(energy = energy, forces = forces)
  }
  atoms <- atoms_simple(2L)
  orient <- c(0, 0, -sqrt(0.5), 0, 0, sqrt(0.5))
  result <- dimer_search(
    force, atoms,
    positions = c(0, 0, 0, 0, 0, 3.3),
    orientation = orient,
    force_tol = 1e-3,
    report_level = 0L
  )
  dx <- result$positions[4] - result$positions[1]
  dy <- result$positions[5] - result$positions[2]
  dz <- result$positions[6] - result$positions[3]
  expect_true(result$converged)
  expect_identical(result$stop_name, "force_converged")
  expect_lt(abs(sqrt(dx * dx + dy * dy + dz * dz) - 3), 0.02)
  expect_lt(result$curvature, 0)
  expect_lt(abs(result$energy + result$energy_zero_level), 1e-4)
  expect_gt(result$n_force_calls, 0)
})

test_that("ABI constants match the loaded library, and HVP, support, RFF, uncertainty, certificate and minimize work", {
  consts <- gpr_constants()
  av <- abi_version()
  expect_identical(av$major, 2L)
  expect_identical(consts$GPR_C_ABI_MAJOR, av$major)
  expect_identical(consts$GPR_C_ABI_MINOR, av$minor)
  expect_gte(av$minor, 0L)
  expect_identical(minimize_config_defaults()$n_initial_perturb, 4L)
  expect_null(minimize_request_max_inner_steps(5L))
  expect_error(minimize_request_max_inner_steps(0L), "max_inner_steps")
  expect_identical(consts$GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP, 12L)
  expect_gte(omp_max_threads(), 1L)

  n_obs <- 5L
  n_coords <- 6L
  positions <- matrix(0, n_obs, n_coords)
  energies <- numeric(n_obs)
  gradients <- matrix(0, n_obs, n_coords)
  for (i in seq_len(n_obs)) {
    x <- numeric(n_coords)
    x[4] <- 1 + 0.12 * (i - 1)
    x[5] <- 0.04 * (i - 1)
    pot <- lennard_jones(x, 2L)
    positions[i, ] <- x
    energies[i] <- pot$energy
    gradients[i, ] <- pot$gradient
  }
  atoms <- atoms_simple(2L)
  model <- model_create("gp")
  model_init(model, atoms, max_iter = 25L, report_level = 0L)

  q0 <- c(0, 0, 0, 1.2, 0.02, 0)
  expect_false(model_prediction_supported(model, q0))

  set_linalg_threads(1L)
  train_phase_reset()
  model_train(model, positions, energies, gradients)
  set_linalg_threads(2L)
  # MAP pin for stop reason "library": 18.
  pins <- fit_pins(model_fit_stop_reason(model))
  expect_identical(model_fit_iterations(model), pins$map)
  expect_true(nzchar(model_fit_stop_reason(model)))
  leaves <- train_phase_read_leaves()
  expect_gte(leaves$condition_s, 0)

  expect_true(model_prediction_supported(model, q0))
  expect_false(model_prediction_supported(model, c(0, 0, 0, 20, 0, 0)))

  H <- model_predict_hessian(model, q0)
  v <- c(0.1, -0.2, 0.3, 0.7, -0.4, 0.2)
  hv <- model_predict_hessian_action(model, q0, v)
  expect_lt(max(abs(as.numeric(H %*% v) - hv)), 1e-8)

  pf <- model_prediction_factors(model, q0)
  expect_true(is.finite(pf$energy))
  expect_gt(length(pf$kstar), 0L)
  expect_identical(length(pf$kstar), length(pf$weights))

  iv <- model_predict_energy_variance_interval(model, matrix(q0, nrow = 1L))
  expect_length(iv$lower, 1L)
  expect_lte(iv$lower, iv$upper)
  noise <- model_noise_floor_report(model)
  expect_gte(noise$sigma2_floored, noise$sigma2_requested)
  expect_gte(noise$sigma2_interval, noise$sigma2_floored)

  model_set_rff_features(model, 0L, 0.0)
  sel <- model_rff_selection(model)
  expect_false(sel$automatic)

  model_set_sigma2(model, 1e-4)
  expect_lt(abs(model_sigma2(model) - 1e-4), 1e-12)
  expect_gt(model_jitter(model), 0)
  expect_true(model_hssvd_backend(model))
  model_set_hssvd_backend(model, FALSE)
  expect_false(model_hssvd_backend(model))
  model_set_hssvd_backend(model, TRUE)
  expect_length(model_alpha(model, n_obs * (1L + n_coords)), n_obs * (1L + n_coords))

  expect_false(model_rigid_null_deflation(model))
  if (backend_name() %in% c("scalapack", "slate")) {
    expect_error(model_set_rigid_null_deflation(model, TRUE), "ScaLAPACK|SLATE")
    expect_false(model_rigid_null_deflation(model))
  } else {
    model_set_rigid_null_deflation(model, TRUE)
    expect_true(model_rigid_null_deflation(model))
  }
  model_set_rigid_null_deflation(model, FALSE)
  expect_false(model_rigid_null_deflation(model))

  expect_identical(model_fit_rows(model), 5L)
  model_set_fit_rows(model, 0L)
  expect_error(model_set_fit_rows(model, -1L), "fit rows")
  expect_identical(model_fit_rows(model), 0L)
  model_set_fit_rows(model, 5L)
  expect_identical(model_fit_rows(model), 5L)

  ml_after_train <- model_train_marginal_likelihood(
    model, positions, energies, gradients
  )
  # Marginal-likelihood pin for stop reason "library": 28 (+/- 3 across BLAS).
  expect_lte(
    abs(ml_after_train$optimizer_iterations - pins$marginal_likelihood), 3L
  )
  expect_identical(
    model_fit_iterations(model), ml_after_train$optimizer_iterations
  )
  expect_identical(model_fit_restarts(model), 0L)

  morse_u <- function(pos, z) {
    d <- pos[4:6] - pos[1:3]
    r <- sqrt(sum(d * d))
    ex <- exp(-1.5 * (r - 2.5))
    one_minus <- 1.0 - ex
    energy <- 0.5 * one_minus^2 - 0.5
    de_dr <- 2.0 * 0.5 * 1.5 * one_minus * ex
    inv_r <- if (r > 0) 1.0 / r else 0.0
    f1 <- (de_dr * inv_r) * d
    list(energy = energy, forces = c(f1, -f1),
         energy_noise_rms = 1e-4, force_noise_rms = 2e-4)
  }
  pot <- potential_from_force_with_uncertainty(morse_u)
  res_u <- potential_force_with_uncertainty(pot, c(0, 0, 0, 2.7, 0, 0), c(29L, 29L))
  expect_lt(abs(res_u$energy_noise_rms - 1e-4), 1e-12)
  expect_lt(abs(res_u$force_noise_rms - 2e-4), 1e-12)

  plateau <- dimer_search(
    function(pos, z) list(energy = 0.0, forces = numeric(length(pos))),
    atoms,
    positions = c(0, 0, 0, 2.7, 0, 0),
    orientation = c(0, 0, 0, 1, 0, 0),
    force_tol = 0.1,
    report_level = 0L
  )
  expect_false(plateau$converged)
  expect_identical(plateau$stop_name, "uncertified_force_stop")
  expect_false(plateau$certified)
  expect_gt(plateau$n_certificate_calls, 0)

  min_res <- minimize(
    function(x) oracle_lj(x, 2L),
    c(0, 0, 0, 1.35, 0, 0),
    atoms,
    conv_tol = 1e-2,
    max_oracle_calls = 25L,
    verbose = 0L
  )
  expect_gt(min_res$oracle_calls, 0L)
  expect_lte(min_res$oracle_calls, 25L)
  expect_true(is.finite(min_res$e_final))
})

test_that("ABI 1.13 checked training and calibration entry points work", {
  n_obs <- 5L
  n_coords <- 6L
  positions <- matrix(0, n_obs, n_coords)
  energies <- numeric(n_obs)
  gradients <- matrix(0, n_obs, n_coords)
  for (i in seq_len(n_obs)) {
    positions[i, 4] <- 1 + 0.12 * (i - 1)
    positions[i, 5] <- 0.04 * (i - 1)
    pot <- lennard_jones(positions[i, ], 2L)
    energies[i] <- pot$energy
    gradients[i, ] <- pot$gradient
  }

  model <- model_create("gp")
  model_init(model, atoms_simple(2L), max_iter = 25L, report_level = 0L)
  report <- model_train_marginal_likelihood(
    model, positions, energies, gradients
  )
  expect_gt(report$n_lengthscales, 0L)
  # A never-fitted model: the marginal-likelihood pin for "library" is 28 (+/- 3).
  pins <- fit_pins(model_fit_stop_reason(model))
  expect_lte(abs(report$optimizer_iterations - pins$marginal_likelihood), 3L)
  expect_identical(model_fit_iterations(model), report$optimizer_iterations)
  expect_identical(model_fit_restarts(model), 0L)

  # Fifteen iterations stop the first start short of convergence; the
  # reported iterations then cover both passes.
  restart_model <- model_create("gp")
  model_init(restart_model, atoms_simple(2L), max_iter = 15L, report_level = 0L)
  restart_report <- model_train_marginal_likelihood(
    restart_model, positions, energies, gradients
  )
  expect_identical(model_fit_restarts(restart_model), 1L)
  expect_identical(
    model_fit_iterations(restart_model), restart_report$optimizer_iterations
  )

  held_out <- model_calibrate_forces(
    model, positions[1, , drop = FALSE],
    gradients[1, , drop = FALSE], 0.8
  )
  expect_gt(held_out$components, 0L)
  loo <- model_calibrate_loo(model, 0.8)
  expect_gt(loo$components, 0L)

  model_append_fixed(
    model, positions[1, , drop = FALSE], energies[1],
    gradients[1, , drop = FALSE]
  )
  expect_identical(model_n_observations(model), n_obs + 1L)
})

test_that("callback failures propagate GPR_ERR_ORACLE", {
  consts <- gpr_constants()
  atoms <- atoms_simple(2L)

  err_neb <- tryCatch(
    neb_search(
      function(x) stop("boom in neb"),
      c(0, 0), c(1, 0), n_images = 1L, mode = "standard"
    ),
    gpridge_error = function(e) e,
    error = function(e) e
  )
  expect_s3_class(err_neb, "gpridge_error")
  expect_identical(err_neb$status, consts$GPR_ERR_ORACLE)
  expect_identical(err_neb$status_name, "GPR_ERR_ORACLE")
  expect_match(conditionMessage(err_neb), "boom in neb")

  err_dimer <- tryCatch(
    dimer_search(
      function(pos, z) stop("boom in dimer"),
      atoms,
      positions = c(0, 0, 0, 2.7, 0, 0),
      orientation = c(0, 0, 0, 1, 0, 0)
    ),
    gpridge_error = function(e) e,
    error = function(e) e
  )
  expect_s3_class(err_dimer, "gpridge_error")
  expect_identical(err_dimer$status, consts$GPR_ERR_ORACLE)
  expect_identical(err_dimer$status_name, "GPR_ERR_ORACLE")
  expect_match(conditionMessage(err_dimer), "boom in dimer")

  err_min <- tryCatch(
    minimize(
      function(x) stop("boom in minimize"),
      c(0, 0, 0, 1.35, 0, 0),
      atoms
    ),
    gpridge_error = function(e) e,
    error = function(e) e
  )
  expect_s3_class(err_min, "gpridge_error")
  expect_identical(err_min$status, consts$GPR_ERR_ORACLE)
  expect_identical(err_min$status_name, "GPR_ERR_ORACLE")
  expect_match(conditionMessage(err_min), "boom in minimize")

  pot <- potential_from_force(function(pos, z) stop("boom in pot"))
  err_pot <- tryCatch(
    potential_force(pot, c(0, 0, 0, 2.7, 0, 0), c(29L, 29L)),
    gpridge_error = function(e) e,
    error = function(e) e
  )
  expect_s3_class(err_pot, "gpridge_error")
  expect_identical(err_pot$status, consts$GPR_ERR_ORACLE)
  expect_identical(err_pot$status_name, "GPR_ERR_ORACLE")
  expect_match(conditionMessage(err_pot), "boom in pot")
})

test_that("potential construction keeps its callback on ordinary return", {
  pot <- potential_from_force(function(pos, z) {
    list(energy = sum(pos * pos) / 2, forces = -pos)
  })
  result <- potential_force(
    pot, c(0, 0, 0, 2.7, 0, 0), c(29L, 29L)
  )
  expect_identical(result$energy, 2.7^2 / 2)
  expect_identical(result$forces, c(0, 0, 0, -2.7, 0, 0))
})

# The unwind hooks exist only when configure saw GPRIDGE_TEST_CPPFLAGS with
# -DGPRIDGE_TESTING. A build that asked for them must have them.
skip_unless_unwind_hooks <- function() {
  hooks <- c(
    "gpridge_test_potential_unwind_reset",
    "gpridge_test_potential_unwind_counts",
    "gpridge_test_force_potential_unwind"
  )
  available <- vapply(hooks, is.loaded, logical(1),
                      PACKAGE = "gpridge", type = "Call")
  if (grepl("-DGPRIDGE_TESTING", Sys.getenv("GPRIDGE_TEST_CPPFLAGS"),
            fixed = TRUE)) {
    expect_true(all(available),
                label = "unwind hooks in a GPRIDGE_TESTING build")
  }
  skip_if_not(all(available), "gpridge was built without GPRIDGE_TESTING")
}

test_that("potential construction frees both handles on an R unwind", {
  skip_unless_unwind_hooks()
  .Call("gpridge_test_potential_unwind_reset", PACKAGE = "gpridge")
  expect_error(
    .Call(
      "gpridge_test_force_potential_unwind",
      function(pos, z) list(energy = 0, forces = -pos),
      TRUE,
      PACKAGE = "gpridge"
    ),
    "forced potential wrapper unwind"
  )
  expect_identical(
    .Call("gpridge_test_potential_unwind_counts", PACKAGE = "gpridge"),
    c(1L, 1L)
  )
  gc()
  expect_identical(
    .Call("gpridge_test_potential_unwind_counts", PACKAGE = "gpridge"),
    c(1L, 1L)
  )
})

test_that("an R unwind before the external pointers exist skips non-externalptr handles", {
  skip_unless_unwind_hooks()
  .Call("gpridge_test_potential_unwind_reset", PACKAGE = "gpridge")
  expect_error(
    .Call(
      "gpridge_test_force_potential_unwind",
      function(pos, z) list(energy = 0, forces = -pos),
      FALSE,
      PACKAGE = "gpridge"
    ),
    "forced potential wrapper unwind"
  )
  expect_identical(
    .Call("gpridge_test_potential_unwind_counts", PACKAGE = "gpridge"),
    c(0L, 0L)
  )
  expect_error(
    .Call(
      "gpridge_test_force_potential_unwind",
      function(pos, z) list(energy = 0, forces = -pos),
      NA,
      PACKAGE = "gpridge"
    ),
    "after_external_pointers must be TRUE or FALSE"
  )
})

test_that("a callback error stays GPR_ERR_ORACLE over a later C status", {
  consts <- gpr_constants()
  atoms <- atoms_simple(2L)
  start <- c(0, 0, 0, 2.7, 0, 0)
  end <- c(0, 0, 0, 3.2, 0, 0)
  box <- c(8, 0, 0, 0, 8, 0, 0, 0, 8)

  # The callback's own gpridge call is refused by the C API, which leaves
  # GPR_ERR_INVALID_ARG as the thread's last status. The callback then fails
  # on its third call, after the search has taken its first steps.
  leave_invalid_arg <- function() {
    status <- tryCatch(
      neb_search(
        function(x) list(energy = 0, gradient = x),
        c(0, 0), c(1, 0),
        n_images = 0L, mode = "standard"
      ),
      gpridge_error = function(e) e$status
    )
    if (!identical(status, consts$GPR_ERR_INVALID_ARG)) {
      stop("the refused call did not leave GPR_ERR_INVALID_ARG")
    }
  }
  failing_oracle <- function() {
    n <- 0L
    function(x) {
      n <<- n + 1L
      if (n >= 3L) {
        leave_invalid_arg()
        stop("boom after the first calls")
      }
      list(energy = 0.5 * sum(x * x), gradient = x)
    }
  }
  failing_force <- function() {
    n <- 0L
    function(pos, z) {
      n <<- n + 1L
      if (n >= 3L) {
        leave_invalid_arg()
        stop("boom after the first calls")
      }
      list(energy = 0.5 * sum(pos * pos), forces = -pos)
    }
  }
  expect_oracle_error <- function(expr) {
    err <- tryCatch(expr, gpridge_error = function(e) e)
    expect_s3_class(err, "gpridge_error")
    expect_identical(err$status, consts$GPR_ERR_ORACLE)
    expect_identical(err$status_name, "GPR_ERR_ORACLE")
    expect_match(conditionMessage(err), "boom after the first calls")
  }

  expect_oracle_error(
    neb_search(
      failing_oracle(), c(0, 0, 0), c(1, 0, 0),
      n_images = 3L, mode = "gp_oie", verbose = 0L
    )
  )
  expect_oracle_error(
    neb_search_gp(
      failing_oracle(), atoms, start, end,
      n_images = 3L, verbose = 0L
    )
  )
  expect_oracle_error(
    ocineb_search(
      failing_oracle(), atoms, start, end,
      n_images = 3L, verbose = 0L
    )
  )
  expect_oracle_error(
    neb_search_potential(
      potential_from_force(failing_force()), c(29L, 29L), box, start, end,
      n_images = 3L
    )
  )
  expect_oracle_error(
    neb_search_gp_potential(
      potential_from_force(failing_force()), atoms, start, end,
      n_images = 3L, box = box
    )
  )
})

test_that("nested oracle calls keep the outer callback context", {
  nested_done <- FALSE
  outer_calls <- 0L
  inner <- function(x) {
    if (nested_done) stop("inner oracle escaped its nested search")
    list(energy = 0.5 * sum(x * x), gradient = x)
  }
  outer <- function(x) {
    outer_calls <<- outer_calls + 1L
    if (!nested_done) {
      neb_search(
        inner, c(0, 0), c(1, 0), n_images = 1L, mode = "standard",
        max_outer_iter = 1L, conv_tol = 1, verbose = 0L
      )
      nested_done <<- TRUE
    }
    list(energy = 0.5 * sum(x * x), gradient = x)
  }
  result <- neb_search(
    outer, c(0, 0), c(1, 0), n_images = 1L, mode = "standard",
    max_outer_iter = 1L, conv_tol = 1, verbose = 0L
  )
  expect_type(result, "list")
  expect_gt(outer_calls, 1L)
})

test_that("callback status must be a non-missing logical scalar", {
  namespace <- asNamespace("gpridge")
  original_safe_oracle <- get(".safe_oracle", envir = namespace)
  assignInNamespace(".safe_oracle", function(fn) fn, ns = "gpridge")
  on.exit(
    assignInNamespace(".safe_oracle", original_safe_oracle, ns = "gpridge"),
    add = TRUE
  )
  expect_bad_status <- function(status) {
    err <- tryCatch(
      neb_search(
        function(x) list(ok = status, energy = 0.5 * sum(x * x), gradient = x),
        c(0, 0), c(1, 0), n_images = 1L, mode = "standard",
        max_outer_iter = 1L, conv_tol = 1, verbose = 0L
      ),
      gpridge_error = function(e) e
    )
    expect_s3_class(err, "gpridge_error")
    expect_identical(err$status, gpr_constants()$GPR_ERR_ORACLE)
    expect_match(conditionMessage(err), "exactly one non-missing logical")
  }
  expect_bad_status(logical())
  expect_bad_status(c(TRUE, FALSE))
  expect_bad_status(NA)
  expect_bad_status("yes")
})

test_that("bq_train noise_var is one value per observation", {
  bq <- bq_create(list(dimension = 1L))
  x <- matrix(c(0, 0.5, 1), ncol = 1)
  y <- c(0, 0.25, 1)
  expect_error(bq_train(bq, x, y, 0), "nrow(x)", fixed = TRUE)
  expect_identical(bq_call(bq, "n_observations"), 0L)
  expect_error(bq_train(bq, x, y, c(0, 0)), "nrow(x)", fixed = TRUE)
  expect_identical(bq_call(bq, "n_observations"), 0L)
  expect_error(bq_train(bq, x, y, rep(0, 4)), "nrow(x)", fixed = TRUE)
  expect_identical(bq_call(bq, "n_observations"), 0L)
  bq_train(bq, x, y, rep(0, 3))
  expect_identical(bq_call(bq, "n_observations"), 3L)

  bounded <- bq_create(list(dimension = 1L))
  expect_error(
    bq_train_bounded(bounded, x, y, 1e-8, 0, 1),
    "nrow(x)", fixed = TRUE
  )
  expect_identical(bq_call(bounded, "n_observations"), 0L)
  bq_train_bounded(bounded, x, y, rep(1e-8, 3), 0, 1)
  expect_identical(bq_call(bounded, "n_observations"), 3L)

  single <- bq_create(list(dimension = 1L))
  bq_train(single, matrix(0.3, ncol = 1), 1.5, 0)
  expect_identical(bq_call(single, "n_observations"), 1L)
})

test_that("Bayesian quadrature runs numerically through the R binding", {
  bq <- bq_create()
  x <- matrix(c(0, 0.2, 0.5, 0.75, 1), ncol = 1)
  y <- x[, 1]^2
  noise <- c(1e-6, 2e-6, 4e-6, 8e-6, 16e-6)
  bq_train(bq, x, y, noise)
  integral <- bq_integrate(bq, 0, 1)
  tolerance <- 1e-13
  expect_lt(abs(integral$mean - 0.3357620041489735), tolerance)
  expect_lt(abs(integral$variance - 6.6371206824763728e-5), tolerance)

  limits <- matrix(c(0.2, 0.5, 0.8, 1), ncol = 1)
  draws <- bq_call(
    bq, "sample_cumulative", lower = 0, upper_limits = limits,
    n_draws = 3L, seed = 0x5eed
  )
  expect_identical(dim(draws), c(3L, 4L))
  reference_draws <- matrix(
    c(
      0.011793572578657029, 0.036262934735942817,
      0.17268114691429148, 0.33107283105076507,
      0.0078152101282961579, 0.031999031457987458,
      0.16181680117922043, 0.33719084200326394,
      0.0051005035037447726, 0.036773139046359538,
      0.16950851442775566, 0.32635966793189652
    ),
    nrow = 3L, byrow = TRUE
  )
  expect_lt(max(abs(draws - reference_draws)), tolerance)

  candidates <- matrix(c(0.1, 0.4, 0.9), ncol = 1)
  reductions <- bq_call(
    bq, "candidate_variance_reduction", lower = 0, upper = 1,
    candidates = candidates, noise_var = NULL
  )
  expect_length(reductions, 3L)
  selected <- bq_call(
    bq, "select_batch_candidates", lower = 0, upper = 1,
    candidates = candidates, noise_var = NULL, batch_size = 2L
  )
  expect_length(selected$indices, 2L)

  fit <- bq_call(bq, "fit_hyperparameters", mode = 0L)
  expect_named(
    fit,
    c(
      "objective", "log_determinant", "quadratic", "signal_variance",
      "noise_variance", "n_lengthscales", "optimizer_iterations",
      "failed_trials", "lengthscales"
    )
  )
  calibration <- bq_call(
    bq, "calibrate_loo_scores", lower = 0, upper = 1,
    nominal_probability = 0.9
  )
  expect_named(calibration, c("report", "z_scores"))
  expect_named(
    calibration$report,
    c(
      "components", "nominal_probability", "empirical_coverage",
      "calibrated_coverage", "posterior_variance_scale",
      "calibration_scale", "mean_standardized_residual",
      "rms_standardized_residual", "mean_log_predictive_density"
    )
  )
  expect_length(calibration$z_scores, 5L)
})

# Every gpr_bq_* function is reached through bq_call with a closed-form value.
# One noiseless observation (x0 = 0.3, y = 1.5) of a squared-exponential
# process with signal variance 2 and length scale 0.5 and no mean basis. The
# same constants are pinned in the C, C++, Python, Rust, Julia and Fortran
# tests.
bq_scenario <- function(...) {
  config <- list(dimension = 1L, kernel = 0L, hyper_mode = 0L,
                 magn_sigma2 = 2, lengthscale = 0.5, use_prior_mean = 0L)
  overrides <- list(...)
  config[names(overrides)] <- overrides
  bq <- bq_create(config)
  bq_train(bq, matrix(0.3, ncol = 1), 1.5, 0)
  bq
}

closed_form <- 1e-10

test_that("Bayesian quadrature handle queries and rejected configurations", {
  consts <- gpr_constants()
  bq <- bq_create(list(dimension = 3L, ard = 1L, hyper_mode = 0L))
  expect_identical(bq_call(bq, "dimension"), 3L)
  expect_identical(bq_call(bq, "n_lengthscales"), 3L)
  expect_identical(bq_call(bq, "n_observations"), 0L)
  shared <- bq_create(list(dimension = 3L, ard = 0L, hyper_mode = 0L))
  expect_identical(bq_call(shared, "n_lengthscales"), 1L)
  err <- tryCatch(bq_create(list(dimension = 0L)), error = function(e) e)
  expect_s3_class(err, "gpridge_error")
  expect_identical(err$status, consts$GPR_ERR_INVALID_ARG)
})

test_that("Bayesian quadrature prediction and moments match closed forms", {
  bq <- bq_scenario()
  at_x0 <- bq_predict(bq, matrix(0.3, ncol = 1))
  expect_lt(abs(at_x0$mean - 1.5), closed_form)
  expect_lt(abs(at_x0$variance), closed_form)
  away <- bq_predict(bq, matrix(0.8, ncol = 1))
  expect_lt(abs(away$mean - 0.9097959895689501), closed_form)
  expect_lt(abs(away$variance - 1.2642411176571153), closed_form)
  z <- bq_call(bq, "kernel_mean", lower = 0, upper = 1,
               x = matrix(0.3, ncol = 1))
  expect_lt(abs(z - 1.6167507298728494), closed_form)
  omega <- bq_call(bq, "kernel_double_integral", lower = 0, upper = 1)
  expect_lt(abs(omega - 1.527911309881829), closed_form)
})

test_that("Bayesian quadrature setters and getters keep closed forms", {
  consts <- gpr_constants()
  bq <- bq_scenario()
  expect_identical(bq_call(bq, "magn_sigma2"), 2)
  expect_identical(bq_call(bq, "extra_sigma2"), 0)
  expect_identical(bq_call(bq, "lengthscales"), 0.5)

  bq_call(bq, "set_lengthscales", values = 0.25)
  expect_identical(bq_call(bq, "lengthscales"), 0.25)
  expect_identical(bq_call(bq, "magn_sigma2"), 2)
  expect_lt(abs(bq_predict(bq, matrix(0.8, ncol = 1))$mean -
                0.20300292485491905), closed_form)

  bq_call(bq, "set_magn_sigma2", value = 3)
  expect_identical(bq_call(bq, "magn_sigma2"), 3)
  expect_identical(bq_call(bq, "lengthscales"), 0.25)
  expect_lt(abs(bq_predict(bq, matrix(0.8, ncol = 1))$variance -
                2.9450530833337973), closed_form)

  bq_call(bq, "set_extra_sigma2", value = 0.5)
  expect_identical(bq_call(bq, "extra_sigma2"), 0.5)
  at_x0 <- bq_predict(bq, matrix(0.3, ncol = 1))
  expect_lt(abs(at_x0$mean - 1.2857142857142858), closed_form)
  expect_lt(abs(at_x0$variance - 0.4285714285714284), closed_form)

  for (call in list(
    function() bq_call(bq, "set_lengthscales", values = -1),
    function() bq_call(bq, "set_magn_sigma2", value = 0),
    function() bq_call(bq, "set_extra_sigma2", value = -0.5)
  )) {
    err <- tryCatch(call(), error = function(e) e)
    expect_identical(err$status, consts$GPR_ERR_INVALID_ARG)
  }
  expect_identical(bq_call(bq, "magn_sigma2"), 3)
})

test_that("Bayesian quadrature signal variance keeps trained ARD scales", {
  bq <- bq_create(list(dimension = 2L, ard = 1L, hyper_mode = 1L,
                       magn_sigma2 = 0))
  x <- matrix(c(0.10, 0.15, 0.85, 0.20, 0.30, 0.80,
                0.70, 0.75, 0.50, 0.45, 0.05, 0.60), ncol = 2, byrow = TRUE)
  bq_train(bq, x, sin(6 * x[, 1]) + 0.2 * x[, 2], rep(1e-6, 6))
  trained <- bq_call(bq, "lengthscales")
  expect_gt(abs(trained[1] - trained[2]), 1e-3)
  bq_call(bq, "set_magn_sigma2", value = 2.5)
  expect_identical(bq_call(bq, "lengthscales"), trained)
  signal <- bq_call(bq, "magn_sigma2")
  bq_call(bq, "set_lengthscales", values = trained)
  expect_identical(bq_call(bq, "magn_sigma2"), signal)
})

test_that("Bayesian quadrature reset applies a new configuration", {
  consts <- gpr_constants()
  bq <- bq_scenario()
  expect_identical(bq_call(bq, "n_observations"), 1L)
  bq_call(bq, "reset", dimension = 2L, ard = 1L, hyper_mode = 0L)
  expect_identical(bq_call(bq, "n_observations"), 0L)
  expect_identical(bq_call(bq, "dimension"), 2L)
  expect_identical(bq_call(bq, "n_lengthscales"), 2L)
  err <- tryCatch(bq_integrate(bq, c(0, 0), c(1, 1)), error = function(e) e)
  expect_identical(err$status, consts$GPR_ERR_NOT_TRAINED)
  err <- tryCatch(bq_call(bq, "reset", dimension = 0L), error = function(e) e)
  expect_identical(err$status, consts$GPR_ERR_INVALID_ARG)
  expect_identical(bq_call(bq, "dimension"), 2L)
})

test_that("Bayesian quadrature basis selection round trips", {
  consts <- gpr_constants()
  bq <- bq_scenario()
  expect_identical(bq_call(bq, "get_basis"), -1)
  for (wanted in c(consts$GPR_BQ_BASIS_CONSTANT, consts$GPR_BQ_BASIS_NONE,
                   consts$GPR_BQ_BASIS_FOLLOW_CONFIG)) {
    bq_set_basis(bq, wanted)
    expect_identical(bq_call(bq, "get_basis"), as.numeric(wanted))
  }
  err <- tryCatch(bq_set_basis(bq, consts$GPR_BQ_BASIS_AFFINE),
                  error = function(e) e)
  expect_identical(err$status, consts$GPR_ERR_INVALID_ARG)
  expect_identical(bq_call(bq, "get_basis"), -1)
})

test_that("Bayesian quadrature measures and bases integrate exactly", {
  consts <- gpr_constants()
  bq <- bq_create(list(dimension = 1L, hyper_mode = 0L, magn_sigma2 = 2,
                       lengthscale = 0.5, use_prior_mean = 1L))
  bq_train(bq, matrix(c(0.2, 0.5, 0.8), ncol = 1), rep(3.7, 3), rep(0, 3))
  gaussian <- bq_integrate_measure(
    bq, consts$GPR_BQ_MEASURE_GAUSSIAN, lower = 0, upper = 2, mean = 0.4,
    covariance = 0.09)
  expect_lt(abs(gaussian$mean - 3.7), 1e-12)
  expect_identical(gaussian$measure_mass, 1)
  lebesgue <- bq_integrate_measure(
    bq, consts$GPR_BQ_MEASURE_LEBESGUE_BOX, lower = 0, upper = 2)
  expect_lt(abs(lebesgue$mean - 7.4), 1e-12)
  expect_identical(lebesgue$measure_mass, 2)
  uniform <- bq_integrate_measure(
    bq, consts$GPR_BQ_MEASURE_UNIFORM_BOX, lower = 0, upper = 2)
  expect_lt(abs(uniform$mean - 3.7), 1e-12)
  uncertainty <- bq_integrate_uncertainty(
    bq, consts$GPR_BQ_MEASURE_GAUSSIAN, lower = 0, upper = 2, mean = 0.4,
    covariance = 0.09)
  expect_lt(abs(uncertainty$mean - 3.7), 1e-12)
  expect_identical(uncertainty$measure_mass, 1)

  affine <- bq_create(list(dimension = 1L, hyper_mode = 0L, magn_sigma2 = 2,
                           lengthscale = 0.5, use_prior_mean = 0L))
  bq_set_basis(affine, consts$GPR_BQ_BASIS_AFFINE)
  bq_train(affine, matrix(c(0.1, 0.4, 0.9), ncol = 1), c(1.3, 1.9, 2.9),
           rep(0, 3))
  line <- bq_integrate_measure(
    affine, consts$GPR_BQ_MEASURE_GAUSSIAN, lower = 0, upper = 1, mean = 0.5,
    covariance = 0.04)
  expect_lt(abs(line$mean - 2.1), 1e-12)
})

test_that("Bayesian quadrature append and fit report their results", {
  bq <- bq_create(list(dimension = 1L, hyper_mode = 0L, magn_sigma2 = 1,
                       lengthscale = 0.4, use_prior_mean = 0L))
  bq_train(bq, matrix(c(0, 0.3, 0.6), ncol = 1), c(0, 0.09, 0.36),
           rep(1e-8, 3))
  bq_call(bq, "append", x = matrix(c(0.9, 1), ncol = 1), y = c(0.81, 1),
          noise_var = rep(1e-8, 2), refit = 0L)
  expect_identical(bq_call(bq, "n_observations"), 5L)
  expect_identical(bq_call(bq, "lengthscales"), 0.4)
  expect_lt(abs(bq_predict(bq, matrix(1, ncol = 1))$mean - 1), 1e-5)
  fit <- bq_call(bq, "fit_hyperparameters", mode = 1L)
  expect_identical(fit$n_lengthscales, 1L)
  expect_identical(fit$failed_trials, 0L)
  expect_identical(fit$lengthscales, bq_call(bq, "lengthscales"))
  expect_identical(fit$signal_variance, bq_call(bq, "magn_sigma2"))
  expect_true(is.finite(fit$objective))
})

test_that("Bayesian quadrature batch selection agrees with reductions", {
  bq <- bq_create(list(dimension = 1L, hyper_mode = 0L, magn_sigma2 = 2,
                       lengthscale = 0.5, use_prior_mean = 1L))
  bq_train(bq, matrix(c(0.1, 0.9), ncol = 1), c(0.2, 0.4), rep(1e-6, 2))
  candidates <- matrix(c(0.15, 0.5, 0.52, 0.95), ncol = 1)
  reductions <- bq_call(bq, "candidate_variance_reduction", lower = 0,
                        upper = 1, candidates = candidates, noise_var = NULL)
  selected <- bq_call(bq, "select_batch_candidates", lower = 0, upper = 1,
                      candidates = candidates, noise_var = NULL,
                      batch_size = 2L)
  best <- which.max(reductions) - 1L
  expect_identical(selected$indices[1], best)
  expect_lt(abs(selected$reductions[1] - reductions[best + 1L]), 1e-12)
  expect_false(selected$indices[2] == selected$indices[1])
})

test_that("Bayesian quadrature cumulative and calibration calls run", {
  bq <- bq_create(list(dimension = 1L, hyper_mode = 0L, magn_sigma2 = 2,
                       lengthscale = 0.5, use_prior_mean = 1L))
  bq_train(bq, matrix(c(0, 0.25, 0.5, 0.75, 1), ncol = 1),
           c(-0.6, -0.1, 0.4, 0.9, 1.4), c(0, 1e-4, 2e-4, 1e-4, 0))
  integral <- bq_integrate(bq, 0, 1)
  report <- bq_integrate(bq, 0, 1, report = TRUE)
  expect_identical(report$mean, integral$mean)
  limits <- matrix(c(0.25, 0.75, 1), ncol = 1)
  cumulative <- bq_call(bq, "integrate_cumulative", lower = 0,
                        upper_limits = limits)
  expect_length(cumulative$mean, 3L)
  expect_lt(abs(cumulative$covariance[3, 3] - integral$variance), 1e-10)
  first <- bq_call(bq, "sample_cumulative", lower = 0, upper_limits = limits,
                   n_draws = 4L, seed = 7)
  second <- bq_call(bq, "sample_cumulative", lower = 0, upper_limits = limits,
                    n_draws = 4L, seed = 7)
  expect_identical(first, second)
  summary <- bq_call(bq, "calibrate_loo", lower = 0, upper = 1,
                     nominal_probability = 0.9)
  expect_equal(summary$components, 5)
  scores <- bq_call(bq, "calibrate_loo_scores", lower = 0, upper = 1,
                    nominal_probability = 0.9)
  expect_length(scores$z_scores, 5L)
})

test_that("Bayesian quadrature explicit box is stored and checked", {
  consts <- gpr_constants()
  bq <- bq_create(list(dimension = 1L, hyper_mode = 0L, magn_sigma2 = 2,
                       lengthscale = 0.5, use_prior_mean = 1L))
  bq_train_bounded(bq, matrix(c(0.2, 0.5, 0.8), ncol = 1), rep(3.7, 3),
                   rep(0, 3), 0, 2)
  expect_identical(bq_call(bq, "n_observations"), 3L)
  expect_lt(abs(bq_integrate(bq, 0, 2)$mean - 7.4), 1e-12)
  err <- tryCatch(bq_call(bq, "append", x = matrix(2.5, ncol = 1), y = 3.7,
                          noise_var = 0, refit = FALSE),
                  error = function(e) e)
  expect_identical(err$status, consts$GPR_ERR_INVALID_ARG)
  expect_identical(bq_call(bq, "n_observations"), 3L)
  rm(bq)
  invisible(gc())
})

lj_dimer_model <- function() {
  r_min <- 2^(1 / 6)
  positions <- t(vapply(0:6, function(i) {
    c(0, 0, 0, r_min + 0.03 * (i - 3), 0.01 * i, 0)
  }, numeric(6)))
  pots <- lapply(seq_len(nrow(positions)), function(i) {
    lennard_jones(positions[i, ], 2L)
  })
  model <- model_create("gp")
  model_init(model, atoms_simple(2L), max_iter = 25L, report_level = 0L)
  model_train(model, positions,
              vapply(pots, function(p) p$energy, numeric(1)),
              t(vapply(pots, function(p) p$gradient, numeric(6))))
  list(model = model, r_min = r_min)
}

test_that("posterior-mean derivatives agree with each other", {
  consts <- gpr_constants()
  fit <- lj_dimer_model()
  x0 <- c(0, 0, 0, fit$r_min, 0, 0)
  out <- model_mean_hessian_batch(fit$model, x0, residuals = TRUE)
  h <- out$hessians[[1]]
  expect_equal(dim(h), c(6L, 6L))
  expect_equal(h, t(h), tolerance = 1e-12)
  expect_equal(dim(out$residuals), c(1L, 6L))
  expect_lt(max(out$residuals[1, 1:3]), 1e-9 * max(abs(h)))
  expect_identical(out$report$energy_unit, consts$GPR_ENERGY_UNIT_NATIVE)
  expect_false(out$report$projected)

  v <- c(0.1, -0.2, 0.3, 0.7, -0.4, 0.2)
  for (checked in c(TRUE, FALSE)) {
    hv <- model_mean_hessian_action_batch(fit$model, x0, v, checked = checked)
    expect_equal(as.numeric(hv), as.numeric(h %*% v), tolerance = 1e-12)
  }

  e3 <- c(0, 0, 0, 1, 0, 0)
  cov <- model_hessian_bilinear_covariance(fit$model, x0, e3, e3)
  a <- matrix(0, 6, 6)
  a[4, 4] <- 1
  trace <- model_hessian_trace_variance(fit$model, x0, a)
  expect_equal(cov[[1]][1, 1], trace, tolerance = 1e-10)

  var <- model_posterior_variance_batch(fit$model, x0)
  expect_length(var$energy_variance, 1L)
  expect_equal(dim(var$gradient_variance), c(1L, 6L))
  expect_true(all(var$gradient_variance >= 0))

  joint <- model_posterior_covariance_batch(fit$model, x0)
  expect_equal(dim(joint), c(7L, 7L))
  expect_true(all(is.finite(joint)))
  expect_equal(joint, t(joint))

  strict <- derivative_options_defaults()
  strict$max_energy_std <- 1e-12
  err <- tryCatch(
    model_mean_hessian_batch(fit$model, c(0, 0, 0, 3, 0, 0), strict),
    gpridge_error = function(e) e
  )
  expect_s3_class(err, "gpridge_error")
  expect_identical(err$status, consts$GPR_ERR_OUT_OF_SUPPORT)
  expect_identical(err$status_name, "GPR_ERR_OUT_OF_SUPPORT")

  x1 <- c(0, 0, 0, fit$r_min + 0.12, 0, 0)
  p1 <- lennard_jones(x1, 2L)
  cond <- model_condition_fixed(fit$model, x1, p1$energy, p1$gradient, x0)
  expect_identical(model_n_observations(fit$model), 8L)
  expect_true(cond$report$factor_appended %in% c(0L, 1L))
})

test_that("ln prefactor refuses halves of different omega_scale", {
  consts <- gpr_constants()
  native <- htst_options_defaults()
  native$project_translation <- 0L
  native$project_rotation <- 0L
  scaled <- native
  scaled$omega_scale <- 9.82269385e13
  x <- c(0.2, -0.1, 0.4)
  minimum <- htst_half_from_hessian(diag(c(1, 3, 5)), x,
                                    consts$GPR_HTST_MINIMUM, options = scaled)
  saddle <- htst_half_from_hessian(diag(c(-2, 3, 5)), x,
                                   consts$GPR_HTST_SADDLE, options = native)
  expect_identical(minimum$omega_scale, 9.82269385e13)
  expect_identical(saddle$omega_scale, 1)
  err <- tryCatch(htst_ln_prefactor(minimum, saddle),
                  gpridge_error = function(e) e)
  expect_s3_class(err, "gpridge_error")
  expect_identical(err$status, consts$GPR_ERR_UNIT_MISMATCH)
  expect_identical(err$status_name, "GPR_ERR_UNIT_MISMATCH")
  scaled_saddle <- htst_half_from_hessian(diag(c(-2, 3, 5)), x,
                                          consts$GPR_HTST_SADDLE,
                                          options = scaled)
  expect_equal(htst_ln_prefactor(minimum, scaled_saddle)$ln_nu,
               log(9.82269385e13 / (2 * pi)), tolerance = 1e-12)
})

test_that("harmonic halves match the analytic Lennard-Jones stretch", {
  consts <- gpr_constants()
  fit <- lj_dimer_model()
  x0 <- c(0, 0, 0, fit$r_min, 0, 0)
  calls <- 0L
  oracle <- function(x) {
    calls <<- calls + 1L
    lennard_jones(x, 2L)
  }
  k <- 72 / fit$r_min^2
  analytic <- log(sqrt(2 * k) / (2 * pi))

  h <- model_mean_hessian_batch(fit$model, x0)$hessians[[1]]
  from_h <- htst_half_from_hessian(h, x0, consts$GPR_HTST_MINIMUM)
  expect_identical(from_h$n_modes, 1L)
  expect_identical(from_h$n_projected, 5L)
  expect_length(from_h$frequencies, 6L)

  opts <- htst_options_defaults()
  opts$mode <- consts$GPR_HTST_MEASURED
  measured <- htst_half(x0, consts$GPR_HTST_MINIMUM, oracle = oracle,
                        options = opts)
  expect_identical(measured$oracle_calls, 12L)
  expect_identical(calls, 12L)
  # Central differences with h = 1e-3 on the LJ well: O(h^2) truncation.
  expect_lt(abs(measured$ln_sum - analytic), 1e-4)
  expect_true(measured$measured[1])

  refined <- htst_half(x0, consts$GPR_HTST_MINIMUM, model = fit$model,
                       oracle = oracle, checked = FALSE)
  expect_identical(refined$source, consts$GPR_HTST_SOURCE_REFINED)
  expect_lt(abs(refined$ln_sum - analytic), 1e-3)

  err <- tryCatch(htst_ln_prefactor(measured, refined),
                  gpridge_error = function(e) e)
  expect_identical(err$status, consts$GPR_ERR_INVALID_ARG)

  failing <- tryCatch(
    htst_half(x0, consts$GPR_HTST_MINIMUM, oracle = function(x) stop("boom"),
              options = opts),
    gpridge_error = function(e) e
  )
  expect_identical(failing$status, consts$GPR_ERR_ORACLE)

  # Condition with exact Hessian or HVP callback (and fail-before on asymmetry).
  p0 <- lennard_jones(x0, 2L)
  h_exact <- matrix(0, 6L, 6L)
  h_exact[1, 1] <- k
  h_exact[1, 4] <- -k
  h_exact[4, 1] <- -k
  h_exact[4, 4] <- k
  h_asym <- h_exact
  h_asym[1, 2] <- 1
  n_before <- model_n_observations(fit$model)
  err_asym <- tryCatch(
    model_condition_fixed(fit$model, x0, p0$energy, p0$gradient, x0,
                          hessian = h_asym),
    gpridge_error = function(e) e
  )
  expect_identical(err_asym$status, consts$GPR_ERR_INVALID_ARG)
  expect_identical(model_n_observations(fit$model), n_before)

  model_condition_fixed_hessian(fit$model, x0, p0$energy, p0$gradient, x0,
                                hessian = h_exact)
  expect_identical(model_n_observations(fit$model), n_before + 1L)
  cond_half <- htst_half(x0, consts$GPR_HTST_MINIMUM, model = fit$model)
  expect_identical(cond_half$source, consts$GPR_HTST_SOURCE_CONDITIONED)
  expect_identical(cond_half$oracle_calls, 0L)
  expect_equal(cond_half$ln_sum, analytic, tolerance = 1e-12)

  hvp_err <- tryCatch(
    model_condition_fixed_hessian(fit$model, x0, p0$energy, p0$gradient, x0,
                                  hvp = function(v) stop("boom in hvp")),
    gpridge_error = function(e) e,
    error = function(e) e
  )
  expect_s3_class(hvp_err, "gpridge_error")
  expect_identical(hvp_err$status, consts$GPR_ERR_ORACLE)
  expect_match(conditionMessage(hvp_err), "boom in hvp")

  namespace <- asNamespace("gpridge")
  original_safe_hvp <- get(".safe_hvp", envir = namespace)
  assignInNamespace(".safe_hvp", function(fn) fn, ns = "gpridge")
  on.exit(assignInNamespace(".safe_hvp", original_safe_hvp, ns = "gpridge"),
          add = TRUE)
  expect_bad_hvp_status <- function(status) {
    n_obs <- model_n_observations(fit$model)
    err <- tryCatch(
      model_condition_fixed_hessian(
        fit$model, x0, p0$energy, p0$gradient, x0,
        hvp = function(v) list(ok = status, hv = as.numeric(h_exact %*% v))
      ),
      gpridge_error = function(e) e
    )
    expect_s3_class(err, "gpridge_error")
    expect_identical(err$status, consts$GPR_ERR_ORACLE)
    expect_match(conditionMessage(err), "exactly one non-missing logical")
    expect_identical(model_n_observations(fit$model), n_obs)
  }
  expect_bad_hvp_status(logical())
  expect_bad_hvp_status(c(TRUE, FALSE))
  expect_bad_hvp_status(NA)
  expect_bad_hvp_status("yes")
})

test_that("searches report their halves without extra oracle calls", {
  consts <- gpr_constants()
  request_prefactor()
  on.exit(request_prefactor(list(enabled = 0L)), add = TRUE)
  out <- neb_search(
    function(x) list(energy = sum(x * x) / 2, gradient = x),
    c(0, 0, 0, 0.4, 0, 0),
    c(0, 0, 0, 0.6, 0, 0),
    n_images = 2L,
    max_outer_iter = 3L,
    conv_tol = 1
  )
  for (point in c("reactant", "transition", "product")) {
    half <- out$prefactor[[point]]
    expect_false(is.null(half))
    expect_identical(half$source, consts$GPR_HTST_SOURCE_SURROGATE)
    expect_identical(half$oracle_calls, 0L)
    expect_length(half$frequencies, 6L)
  }
  expect_identical(out$prefactor$transition$kind, consts$GPR_HTST_SADDLE)
  again <- search_prefactor(consts$GPR_HTST_TRANSITION, 6L)
  expect_identical(again$ln_sum, out$prefactor$transition$ln_sum)

  mb <- neb_search(
    function(x) muller_brown(x), c(-0.558224, 1.441726),
    c(0.623499, 0.028038), n_images = 5L, mode = "standard",
    max_outer_iter = 5L, verbose = 0L
  )
  expect_null(mb$prefactor$transition)
  err <- tryCatch(search_prefactor(consts$GPR_HTST_TRANSITION),
                  gpridge_error = function(e) e)
  expect_identical(err$status, consts$GPR_ERR_UNSUPPORTED)

  minimize(function(x) lennard_jones(x, 2L), c(0, 0, 0, 1.2, 0, 0),
           atoms_simple(2L), conv_tol = 1e-3, verbose = 0L)
  half <- search_prefactor(consts$GPR_HTST_REACTANT, 6L, checked = FALSE)
  expect_identical(half$kind, consts$GPR_HTST_MINIMUM)
  expect_identical(half$oracle_calls, 0L)
  err <- tryCatch(search_prefactor(consts$GPR_HTST_TRANSITION),
                  gpridge_error = function(e) e)
  expect_identical(err$status, consts$GPR_ERR_UNSUPPORTED)

  request_prefactor(list(enabled = 0L))
  minimize(function(x) lennard_jones(x, 2L), c(0, 0, 0, 1.2, 0, 0),
           atoms_simple(2L), conv_tol = 1e-3, verbose = 0L)
  err <- tryCatch(search_prefactor(consts$GPR_HTST_REACTANT),
                  gpridge_error = function(e) e)
  expect_identical(err$status, consts$GPR_ERR_UNSUPPORTED)
})

fes_well <- function(s) (s[, 1]^2 - 1)^2 + s[, 2]^2
fes_well_gradient <- function(s) cbind(4 * s[, 1] * (s[, 1]^2 - 1), 2 * s[, 2])
fes_trained_well <- function() {
  s <- as.matrix(expand.grid(seq(-1.5, 1.5, by = 0.5), seq(-1, 1, by = 0.5)))
  fes <- fes_create(2L)
  fes_train(
    fes, s, fes_well(s),
    F_noise_var = rep(1e-6, nrow(s)),
    grad_F = fes_well_gradient(s),
    grad_noise_var = matrix(1e-6, nrow(s), 2),
    grad_present = rep(TRUE, nrow(s))
  )
  fes
}

test_that("the free-energy surrogate predicts the double well", {
  config <- fes_config_defaults()
  expect_identical(config$ard, 0L)
  expect_identical(config$kernel, gpr_constants()$GPR_BQ_KERNEL_SE)
  fes <- fes_trained_well()
  expect_identical(fes_dimension(fes), 2L)
  expect_identical(fes_n_observations(fes), 35L)

  query <- rbind(c(-0.7, 0.2), c(0.3, -0.4))
  prediction <- fes_predict(fes, query, gradient = TRUE, variance = TRUE)
  expect_lt(max(abs(prediction$mean - fes_well(query))), 2e-2)
  expect_identical(dim(prediction$gradient), c(2L, 2L))
  expect_lt(max(abs(prediction$gradient - fes_well_gradient(query))), 5e-2)
  expect_true(all(prediction$variance >= 0 & prediction$variance < 1e-3))
  expect_null(fes_predict(fes, query)$gradient)

  err <- tryCatch(
    fes_train(fes, query, c(1, 2), grad_F = query),
    gpridge_error = function(e) e
  )
  expect_identical(err$status_name, "GPR_ERR_INVALID_ARG")
  expect_identical(fes_n_observations(fes), 35L)
})

test_that("free-energy gradient arrays must have the shape of the points", {
  s <- as.matrix(expand.grid(seq(-1.5, 1.5, by = 0.5), seq(-1, 1, by = 0.5)))
  fes <- fes_trained_well()
  noise <- matrix(1e-6, nrow(s), 2)
  flags <- rep(TRUE, nrow(s))
  # A transposed gradient holds as many entries as the right one.
  expect_error(
    fes_train(fes, s, fes_well(s), grad_F = t(fes_well_gradient(s)),
              grad_noise_var = noise, grad_present = flags),
    "grad_F must be a 35 x 2 matrix"
  )
  expect_error(
    fes_train(fes, s, fes_well(s), grad_F = fes_well_gradient(s),
              grad_noise_var = t(noise), grad_present = flags),
    "grad_noise_var must be a 35 x 2 matrix"
  )
  expect_error(
    fes_train(fes, s, fes_well(s), grad_F = fes_well_gradient(s),
              grad_noise_var = noise, grad_present = c(flags, TRUE)),
    "grad_present must hold one flag per row"
  )
  expect_identical(fes_n_observations(fes), 35L)
})

test_that("the free-energy rate is seeded and needs a saddle", {
  fes <- fes_trained_well()
  defaults <- fes_rate_config_defaults()
  expect_identical(defaults$posterior_samples, 2048L)
  path <- cbind(seq(-1, 1, length.out = 9), 0)
  config <- list(posterior_samples = 256L, seed = 17, beta = 4)
  report <- fes_rate_path(fes, path, 1L, 9L, c(1, 1), config)
  expect_identical(report$samples_requested, 256L)
  expect_gte(report$samples_accepted, 231L)
  expect_lt(abs(report$barrier_mean - 1), 0.05)
  expect_lte(report$rate_lower, report$rate_mean)
  expect_gte(report$rate_upper, report$rate_mean)
  expect_identical(defaults$saddle_tolerance, 1e-6)
  expect_lte(report$saddle_gradient_norm, defaults$saddle_tolerance)
  expect_identical(fes_rate_path(fes, path, 1L, 9L, c(1, 1), config), report)

  uphill <- rbind(c(-1, 0), c(-1, 0.4), c(-1, 0.8))
  err <- tryCatch(
    fes_rate_path(fes, uphill, 1L, 3L, c(1, 1), config),
    gpridge_error = function(e) e
  )
  expect_identical(err$status_name, "GPR_ERR_NOT_CONVERGED")
  err <- tryCatch(
    fes_rate_path(fes, path, 0L, 9L, c(1, 1), config),
    gpridge_error = function(e) e
  )
  expect_identical(err$status_name, "GPR_ERR_INVALID_ARG")
  err <- tryCatch(
    fes_rate_path(fes, path, 1L, 9L, 1, config),
    gpridge_error = function(e) e
  )
  expect_identical(err$status_name, "GPR_ERR_INVALID_ARG")
  anisotropic <- fes_rate_path(fes, path, 1L, 9L, c(3, 0.25), config)
  expect_equal(anisotropic$rate_mean, 3 * report$rate_mean, tolerance = 1e-3)
  expect_equal(fes_noise_from_weights(c(4, 2, 1), 0.01, 0.1),
               c(0.01, 0.02, 0.04))
})

test_that("the free-energy surrogate takes one gradient noise per variable", {
  err <- tryCatch(fes_create(2L, grad_noise_var = c(1e-4, 1e-4, 1e-4)),
                  gpridge_error = function(e) e)
  expect_identical(err$status_name, "GPR_ERR_INVALID_ARG")
  s <- as.matrix(expand.grid(seq(-1.5, 1.5, by = 0.5), seq(-1, 1, by = 0.5)))
  loose <- fes_create(2L, grad_noise_var = c(1e-6, 1e2))
  fes_train(
    loose, s, fes_well(s),
    F_noise_var = rep(1e-6, nrow(s)),
    grad_F = fes_well_gradient(s),
    grad_noise_var = matrix(1e-6, nrow(s), 2),
    grad_present = rep(TRUE, nrow(s))
  )
  query <- rbind(c(0.3, 0.55))
  expect_false(fes_predict(loose, query)$mean ==
                 fes_predict(fes_trained_well(), query)$mean)
})

test_that("the scalar surrogate observes row noise and predicts", {
  consts <- gpr_constants()
  x <- matrix(seq(0, 1, length.out = 12), ncol = 1)
  y <- sin(6 * x[, 1])
  sgp <- sgp_create(1L, consts$GPR_BQ_KERNEL_MATERN52_ISOTROPIC)
  expect_identical(sgp_n_observations(sgp), 0L)
  sgp_set_hyperparameters(sgp, 0.3, 1, 0.5)
  sgp_observe(sgp, x, y, noise_var = rep(1e-6, 12))
  expect_identical(sgp_n_observations(sgp), 12L)
  expect_true(is.finite(sgp_fit(sgp)))
  latent <- sgp_predict(sgp, x[3, , drop = FALSE])
  expect_lt(abs(latent$mean - y[3]), 1e-3)
  noisy <- sgp_predict(sgp, x[3, , drop = FALSE], query_noise_var = 0.04)
  expect_equal(noisy$std^2, latent$std^2 + 0.04, tolerance = 1e-10)
  sgp_set_kernel(sgp, consts$GPR_BQ_KERNEL_SE)
  sgp_set_mean_basis(sgp, consts$GPR_BQ_BASIS_CONSTANT)
  expect_true(is.finite(sgp_fit(sgp, optimize = TRUE, n_starts = 2L)))
  expect_length(sgp_hyperparameters(sgp)$length_scales, 1L)
  err <- tryCatch(sgp_create(1L, consts$GPR_BQ_KERNEL_MATERN32_PRODUCT),
                  gpridge_error = function(e) e)
  expect_identical(err$status, consts$GPR_ERR_UNSUPPORTED)
})

test_that("the parameter search proposes on listed axes", {
  consts <- gpr_constants()
  search <- psearch_create(
    c(0, 1), c(1, 9),
    axis_kind = c(consts$GPR_PSEARCH_AXIS_LINEAR, consts$GPR_PSEARCH_AXIS_INTEGER)
  )
  psearch_set_allowed_values(search, 2L, c(1, 3, 9))
  batch <- psearch_propose(search, 3L)
  expect_identical(dim(batch), c(3L, 2L))
  expect_true(all(batch[, 2] %in% c(1, 3, 9)))
  losses <- batch[, 1] + batch[, 2]
  psearch_observe(search, batch, losses)
  best <- psearch_best(search)
  expect_identical(best$loss, min(losses))
  expect_identical(nrow(psearch_propose(search, 2L)), 2L)
})

test_that("a Hessian surrogate learns energies, gradients and Hessians", {
  # A Morse diatomic along z.
  bond <- function(r) {
    u <- exp(-(r - 1.4))
    slope <- 0.34 * (u - u^2)
    block <- diag(c(slope / r, slope / r, 0.34 * (2 * u^2 - u)))
    list(x = matrix(c(0, 0, 0, 0, 0, r), 1), e = 0.17 * (u^2 - 2 * u),
         g = matrix(c(0, 0, -slope, 0, 0, slope), 1),
         h = rbind(cbind(block, -block), cbind(-block, block)))
  }
  hgp <- hgp_create(c(1L, 1L))
  expect_identical(hgp_n_observations(hgp), 0L)
  for (r in c(1.2, 1.7)) {
    s <- bond(r)
    hgp_observe(hgp, s$x, s$e, s$g, s$h)
  }
  s <- bond(1.45)
  hgp_observe(hgp, s$x, s$e, s$g)
  expect_identical(hgp_n_observations(hgp), 3L)
  expect_true(is.finite(hgp_fit(hgp)))
  expect_length(hgp_hyperparameters(hgp)$length_scales, 1L)
  s <- bond(1.2)
  found <- hgp_predict(hgp, s$x)
  expect_equal(found$gradient, s$g, tolerance = 1e-6)
  expect_equal(found$hessian[, , 1], s$h, tolerance = 1e-4)
  s <- bond(1.55)
  found <- hgp_predict(hgp, s$x)
  expect_lt(abs(found$energy - s$e), 1e-4)
  expect_lt(abs(found$hessian[6, 6, 1] - s$h[6, 6]), 1e-2)
  expect_error(hgp_create(1L))
})
