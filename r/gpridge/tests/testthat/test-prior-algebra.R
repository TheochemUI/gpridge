# Shared cross-binding fixture: mirrors the C tests in
# tests/gpr/capi/CapiPriorAlgebraTest.cpp (atoms_simple(2), sigma2 = 1e-8,
# library defaults otherwise). The pinned doubles are the C++ reference
# implementation's output captured from the same build.

fixture_positions <- matrix(
  c(0, 0, 0, 1.10, 0, 0,
    0, 0, 0, 1.25, 0, 0),
  nrow = 2, byrow = TRUE
)
fixture_energies <- c(-0.8, -0.95)
fixture_gradients <- matrix(
  c(-1.2, 0, 0, 1.2, 0, 0,
    0.4, 0, 0, -0.4, 0, 0),
  nrow = 2, byrow = TRUE
)
fixture_query <- c(0, 0, 0, 1.18, 0, 0)

fixture_model <- function(prior = NULL) {
  atoms <- atoms_simple(2L)
  model <- model_create("gp")
  model_init(model, atoms, max_iter = 400L, report_level = 0L)
  model_set_sigma2(model, 1e-8)
  if (!is.null(prior)) model_set_prior(model, prior)
  model_train(model, fixture_positions, fixture_energies, fixture_gradients)
  model
}

test_that("the constant prior mean matches the C++ reference", {
  model <- fixture_model(prior_mean_constant(-4.25))
  pred <- model_predict(model, fixture_query)
  expect_equal(pred$energy, -0.87040865435168646, tolerance = 1e-12)
  expect_equal(pred$gradient[1], 1.4084846859597875, tolerance = 1e-12)
  expect_equal(pred$gradient[4], -1.4084846859597875, tolerance = 1e-12)

  far <- model_predict(model, c(0, 0, 0, 50.0, 0, 0))
  expect_equal(far$energy, -4.25, tolerance = 1e-3)
})

test_that("the linear prior mean matches the C++ reference", {
  slope <- c(0.25, -0.4, 0.15, -0.25, 0.4, -0.15)
  intercept <- -2.3
  r_train <- matrix(
    c(0.1, 0.2, -0.3, 0.5, -0.1, 0.4,
      -0.2, 0.3, 0.1, -0.4, 0.2, 0.6,
      0.3, -0.1, 0.2, 0.1, -0.3, 0.2),
    nrow = 3, byrow = TRUE
  )
  e_train <- as.numeric(r_train %*% slope + intercept)
  g_train <- matrix(rep(slope, 3), nrow = 3, byrow = TRUE)

  atoms <- atoms_simple(2L)
  model <- model_create("gp")
  model_init(model, atoms, max_iter = 400L, report_level = 0L)
  model_set_sigma2(model, 1e-8)
  model_set_prior(model, prior_mean_linear(slope, intercept))
  model_train(model, r_train, e_train, g_train)

  query <- c(1.2, -0.8, 0.5, 9.4, -1.1, 0.7)
  pred <- model_predict(model, query)
  expect_equal(pred$energy, -4.5, tolerance = 1e-8)
  expect_equal(pred$gradient, slope, tolerance = 1e-8)
})

test_that("the rgpot prior mean matches the C++ reference", {
  model <- fixture_model(prior_mean_rgpot("lj", 1.0))
  pred <- model_predict(model, fixture_query)
  expect_equal(pred$energy, -0.82280506332880321, tolerance = 1e-12)
  expect_equal(pred$gradient[1], 2.2249136732771033, tolerance = 1e-12)
  expect_equal(pred$gradient[4], -2.2249136732771033, tolerance = 1e-12)
})

test_that("the callback potential prior mean matches the C++ reference", {
  harmonic <- function(positions, atomic_numbers) {
    list(energy = 0.5 * sum(positions * positions), forces = -positions)
  }
  pot <- potential_from_force(harmonic)
  atoms <- atoms_simple(2L)
  model <- fixture_model(prior_mean_potential(pot, atoms, 1.0))
  pred <- model_predict(model, fixture_query)
  expect_equal(pred$energy, -0.86075669406507527, tolerance = 1e-12)
  expect_equal(pred$gradient[1], 3.420814666294528, tolerance = 1e-12)
  expect_equal(pred$gradient[4], -2.2408146662945283, tolerance = 1e-12)
})

test_that("with_kernel composes the prior and the kernel", {
  kernel <- kernel_se(c(0.8, 1.1, 0.8, 1.1, 0.8, 1.1), 1.3)
  prior <- prior_with_kernel(prior_mean_constant(-4.25), kernel)
  model <- fixture_model(prior)
  pred <- model_predict(model, fixture_query)
  # The composed prior kernel is stored on the model; the trained posterior
  # matches the bare constant-mean prior on this fixture.
  expect_equal(pred$energy, -0.87040865435168646, tolerance = 1e-12)
  expect_equal(pred$gradient[1], 1.4084846859597875, tolerance = 1e-12)
  expect_equal(pred$gradient[4], -1.4084846859597875, tolerance = 1e-12)
})

test_that("the multifidelity covariance matches the C++ reference", {
  left <- c(0.3, -0.2)
  right <- c(-0.1, 0.4)
  low <- kernel_se(c(0.8, 1.1), 1.3)
  delta <- kernel_matern52(c(0.8, 1.1), 0.7)
  prior <- prior_multifidelity(0.6, low, delta)

  cov00 <- prior_multifidelity_covariance(prior, 0L, 0L, left, left, 2L)
  cov01 <- prior_multifidelity_covariance(prior, 0L, 1L, left, right, 2L)
  cov11 <- prior_multifidelity_covariance(prior, 1L, 1L, right, right, 2L)
  expect_equal(cov00[1], 1.3, tolerance = 1e-12)
  expect_equal(cov01[1], 0.59320117384984894, tolerance = 1e-12)
  expect_equal(cov11[1], 1.1679999999999999, tolerance = 1e-12)

  # Analytic Kennedy-O'Hagan structure against the kernel algebra.
  k_low_lr <- kernel_covariance(low, left, right, 2L)
  k_low_rr <- kernel_covariance(low, right, right, 2L)
  k_delta_rr <- kernel_covariance(delta, right, right, 2L)
  expect_equal(cov01[1], 0.6 * k_low_lr[1], tolerance = 1e-12)
  expect_equal(cov11[1], 0.36 * k_low_rr[1] + k_delta_rr[1], tolerance = 1e-12)
})

test_that("expert merges match the analytic references", {
  poe <- prior_merge_experts("poe", c(1.0, 3.0), c(0.5, 0.5))
  expect_equal(poe$mean, 2.0, tolerance = 1e-12)
  expect_equal(poe$variance, 0.25, tolerance = 1e-12)

  bcm <- prior_merge_experts("bcm", c(1.0, 3.0), c(0.5, 0.5),
                             prior_mean = 2.0, prior_variance = 1.0)
  expect_equal(bcm$mean, 2.0, tolerance = 1e-12)
  expect_gt(bcm$variance, 0.0)
})

test_that("learned expert weights concentrate on the calibrated expert", {
  targets <- c(1.0, 2.0, 3.0, 4.0)
  cal_means <- c(1.01, 5.0, 1.99, 5.0, 3.02, 5.0, 3.98, 5.0)
  cal_vars <- rep(c(0.02, 0.05), 4)
  weights <- prior_learn_expert_weights(targets, cal_means, cal_vars, 4L, 2L)
  expect_equal(sum(weights), 1.0, tolerance = 1e-12)
  expect_gt(weights[1], 0.85)
})

test_that("prior evaluations are counted separately from the oracle", {
  before <- prior_evaluations()
  model <- fixture_model(prior_mean_rgpot("lj", 1.0))
  # Training evaluates the prior surface once per observation and channel:
  # exactly 6, matching the C and C++ accounting pins.
  expect_equal(prior_evaluations() - before, 6)
  model_predict(model, fixture_query)
  expect_equal(prior_evaluations() - before, 7)
})

test_that("prior handles can be destroyed while the library stays sound", {
  prior <- prior_mean_constant(-4.25)
  composed <- prior_with_kernel(prior, kernel_se(c(0.8, 1.1), 1.3))
  rm(prior, composed)
  gc()
  # The library stays sound after the handles are gone.
  poe <- prior_merge_experts("poe", c(1.0, 3.0), c(0.5, 0.5))
  expect_equal(poe$mean, 2.0, tolerance = 1e-12)
})
