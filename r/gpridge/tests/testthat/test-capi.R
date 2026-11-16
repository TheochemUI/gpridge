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

test_that("a GP mode on the plain NEB entry is the C refusal", {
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
