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

test_that("ABI 1.13 HVP, support, RFF, uncertainty, certificate and minimize work", {
  consts <- gpr_constants()
  expect_identical(consts$GPR_C_ABI_MINOR, 15L)
  expect_identical(consts$GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP, 12L)
  av <- abi_version()
  expect_identical(av$major, 1L)
  expect_gte(av$minor, 12L)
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

  set_library_serial(TRUE)
  train_phase_reset()
  model_train(model, positions, energies, gradients)
  set_library_serial(FALSE)
  map_iters <- model_fit_iterations(model)
  expect_true(map_iters %in% c(18L, 14L))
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
  expect_length(model_alpha(model, n_obs * (1L + n_coords)), n_obs * (1L + n_coords))

  ml_after_train <- model_train_marginal_likelihood(
    model, positions, energies, gradients
  )
  # Rgmin counts SCG steps plus the L-BFGS fallback (MAP 18 -> 28).
  # Builtin SCG reports its own steps (MAP 14 -> 18).
  expected_ml_iters <- if (map_iters == 18L) 28L else 18L
  expect_identical(ml_after_train$optimizer_iterations, expected_ml_iters)
  expect_identical(model_fit_iterations(model), expected_ml_iters)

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

  # A throwaway MAP fit names the optimizer. This model has never been
  # fitted, so its marginal likelihood is the first start: 28 with rgmin
  # (SCG plus the L-BFGS fallback) and 18 with builtin SCG. Re-initializing
  # a model that already holds a fitted output scale is a different start
  # (32 and 22); the C API lifecycle test pins that one.
  probe <- model_create("gp")
  model_init(probe, atoms_simple(2L), max_iter = 25L, report_level = 0L)
  model_train(probe, positions, energies, gradients)
  map_iters <- model_fit_iterations(probe)
  expect_true(map_iters %in% c(18L, 14L))
  expected_fresh_ml <- if (map_iters == 18L) 28L else 18L

  model <- model_create("gp")
  model_init(model, atoms_simple(2L), max_iter = 25L, report_level = 0L)
  report <- model_train_marginal_likelihood(
    model, positions, energies, gradients
  )
  expect_gt(report$n_lengthscales, 0L)
  expect_identical(report$optimizer_iterations, expected_fresh_ml)
  expect_identical(model_fit_iterations(model), report$optimizer_iterations)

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

dimer_row <- function(distance) {
  x <- c(0, 0, 0, distance, 0, 0)
  pot <- lennard_jones(x, 2L)
  list(position = x, energy = pot$energy, gradient = pot$gradient)
}

fitted_dimer_model <- function() {
  rows <- lapply(c(0.95, 1.05, 1.2, 1.4, 1.7), dimer_row)
  model <- model_create("gp")
  model_init(model, atoms_simple(2L), max_iter = 100L, report_level = 0L)
  model_train_marginal_likelihood(
    model,
    do.call(rbind, lapply(rows, `[[`, "position")),
    vapply(rows, `[[`, numeric(1), "energy"),
    do.call(rbind, lapply(rows, `[[`, "gradient"))
  )
  list(model = model, rows = rows)
}

# The fitted hyperparameters, and so the evidence totals, depend on the
# optimizer of the build (rgmin or the compatibility solver). The verdicts, the
# laws of the one-nat budget and the call counts do not, and are what these
# tests assert; the exact totals are pinned per configuration by the C and C++
# tests.
test_that("the evidence gate appends and refits with exact counts", {
  consts <- gpr_constants()
  fit <- fitted_dimer_model()
  model <- fit$model
  rows <- fit$rows
  oracle_calls <- length(rows)
  fitted_lengthscale <- model_lengthscales(model)
  expected_verdict <- c(
    consts$GPR_ROWS_CONSISTENT, consts$GPR_ROWS_CONSISTENT,
    consts$GPR_ROWS_CONTRADICTED
  )
  appends <- 0L
  warm_refits <- 0L
  previous_total <- 0
  for (k in 1:3) {
    row <- dimer_row(c(1.3, 1.5, 0.8)[k])
    oracle_calls <- oracle_calls + 1L
    rows[[length(rows) + 1L]] <- row
    judged <- model_rows_agree(
      model, matrix(row$position, nrow = 1L), row$energy,
      matrix(row$gradient, nrow = 1L)
    )
    expect_identical(judged$verdict, expected_verdict[k])
    expect_identical(
      judged$verdict == consts$GPR_ROWS_CONTRADICTED,
      judged$evidence_nats >= 1
    )
    expect_gte(judged$evidence_nats, previous_total)
    previous_total <- judged$evidence_nats
    expect_identical(model_n_observations(model), length(rows) - 1L)
    if (judged$verdict == consts$GPR_ROWS_CONSISTENT) {
      model_append_fixed(
        model, matrix(row$position, nrow = 1L), row$energy,
        matrix(row$gradient, nrow = 1L)
      )
      appends <- appends + 1L
    } else {
      model_train_warm(
        model,
        do.call(rbind, lapply(rows, `[[`, "position")),
        vapply(rows, `[[`, numeric(1), "energy"),
        do.call(rbind, lapply(rows, `[[`, "gradient"))
      )
      warm_refits <- warm_refits + 1L
      previous_total <- 0
    }
    expect_identical(model_n_observations(model), length(rows))
  }
  expect_identical(appends, 2L)
  expect_identical(warm_refits, 1L)
  expect_identical(oracle_calls, 8L)
  refitted_lengthscale <- model_lengthscales(model)
  expect_true(is.finite(refitted_lengthscale) && refitted_lengthscale > 0)
  expect_gt(abs(refitted_lengthscale - fitted_lengthscale), 1e-3)
})

# Exact forces with an energy a hundred posterior spreads off contradict the
# posterior with exactly (100^2 - 1) / 2 nats, whichever optimizer fitted it.
test_that("the evidence gate judges the energy and refuses a missing one", {
  consts <- gpr_constants()
  fit <- fitted_dimer_model()
  row <- dimer_row(1.3)
  posterior <- model_predict_full(fit$model, row$position)
  expect_gt(posterior$variance, 0)
  judged <- model_rows_agree(
    fit$model, matrix(row$position, nrow = 1L),
    posterior$energy + 100 * sqrt(posterior$variance),
    matrix(posterior$gradient, nrow = 1L)
  )
  expect_identical(judged$verdict, consts$GPR_ROWS_CONTRADICTED)
  expect_equal(judged$evidence_nats, 4999.5, tolerance = 1e-6)
  expect_error(
    model_rows_agree(
      fit$model, matrix(row$position, nrow = 1L), numeric(0),
      matrix(row$gradient, nrow = 1L)
    ),
    "energies"
  )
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
