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
WITH_KERNEL_ENERGY <- -0.85619093413502512
WITH_KERNEL_GRADIENT0 <- 1.6728549007147691
WITH_KERNEL_GRADIENT3 <- -1.6786576542746396
SE_KERNEL_ENERGY <- -0.86254988899732377
# SCG stops at 1e-4 in objective and parameter displacement. This remains
# five orders tighter while allowing the final accepted iterate to vary with
# BLAS reduction order.
SCG_PREDICTION_TOLERANCE <- 1e-9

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
  expect_equal(pred$energy, -0.87040865435168646,
               tolerance = SCG_PREDICTION_TOLERANCE)
  expect_equal(pred$gradient[1], 1.4084846859597875,
               tolerance = SCG_PREDICTION_TOLERANCE)
  expect_equal(pred$gradient[4], -1.4084846859597875,
               tolerance = SCG_PREDICTION_TOLERANCE)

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
  expect_equal(pred$energy, -0.82280506332880321,
               tolerance = SCG_PREDICTION_TOLERANCE)
  expect_equal(pred$gradient[1], 2.2249136732771033,
               tolerance = SCG_PREDICTION_TOLERANCE)
  expect_equal(pred$gradient[4], -2.2249136732771033,
               tolerance = SCG_PREDICTION_TOLERANCE)
})

test_that("the callback potential prior mean matches the C++ reference", {
  harmonic <- function(positions, atomic_numbers) {
    list(energy = 0.5 * sum(positions * positions), forces = -positions)
  }
  pot <- potential_from_force(harmonic)
  atoms <- atoms_simple(2L)
  model <- fixture_model(prior_mean_potential(pot, atoms, 1.0))
  pred <- model_predict(model, fixture_query)
  expect_equal(pred$energy, -0.86075693516939045,
               tolerance = SCG_PREDICTION_TOLERANCE)
  expect_equal(pred$gradient[1], 3.4208118768151627,
               tolerance = SCG_PREDICTION_TOLERANCE)
  expect_equal(pred$gradient[4], -2.2408118768151626,
               tolerance = SCG_PREDICTION_TOLERANCE)
})

test_that("with_kernel adds kernel summands to the trained covariance", {
  se <- kernel_se(c(0.8, 1.1, 0.8, 1.1, 0.8, 1.1), 1.3)
  lin <- kernel_linear(rep(0.3, 6))
  with_se <- prior_with_kernel(prior_mean_constant(-4.25), se)
  prior <- prior_with_kernel(with_se, lin)
  pred <- model_predict(fixture_model(prior), fixture_query)
  # The summands move the posterior away from the bare constant-mean value.
  expect_gt(abs(pred$energy - -0.87040865435168646), 1e-3)
  expect_equal(pred$energy, WITH_KERNEL_ENERGY,
               tolerance = SCG_PREDICTION_TOLERANCE)
  expect_equal(pred$gradient[1], WITH_KERNEL_GRADIENT0,
               tolerance = SCG_PREDICTION_TOLERANCE)
  expect_equal(pred$gradient[4], WITH_KERNEL_GRADIENT3,
               tolerance = SCG_PREDICTION_TOLERANCE)

  se_pred <- model_predict(fixture_model(with_se), fixture_query)
  expect_gt(abs(pred$energy - se_pred$energy), 1e-6)
  expect_equal(se_pred$energy, SE_KERNEL_ENERGY,
               tolerance = SCG_PREDICTION_TOLERANCE)
})

test_that("set_prior rejects multi-model priors and merges", {
  atoms <- atoms_simple(2L)
  model <- model_create("gp")
  model_init(model, atoms, max_iter = 400L, report_level = 0L)
  koh <- prior_multifidelity(0.6, kernel_se(c(0.8, 1.1), 1.3),
                             kernel_matern52(c(0.8, 1.1), 0.7))
  expect_error(model_set_prior(model, koh), "multi-fidelity")
  for (name in c("poe", "gpoe", "bcm", "rbcm")) {
    expect_error(model_set_prior_merge(model, name), "expert merges")
  }
  expect_error(model_set_prior_merge(model, "multifidelity-lj"),
               "unknown prior merge")
  expect_error(model_set_prior_merge(model, character(0)), "single string")
  expect_error(model_set_prior_merge(model, NA_character_), "single string")
  expect_silent(model_set_prior_merge(model, "off"))
  expect_error(prior_mean_rgpot(character(0)), "single string")
})

test_that("the multifidelity covariance matches the C++ reference", {
  left <- matrix(c(0.3, -0.2), nrow = 1)
  right <- matrix(c(-0.1, 0.4), nrow = 1)
  low <- kernel_se(c(0.8, 1.1), 1.3)
  delta <- kernel_matern52(c(0.8, 1.1), 0.7)
  prior <- prior_multifidelity(0.6, low, delta)

  cov00 <- prior_multifidelity_covariance(prior, 0L, 0L, left, left)
  cov01 <- prior_multifidelity_covariance(prior, 0L, 1L, left, right)
  cov11 <- prior_multifidelity_covariance(prior, 1L, 1L, right, right)
  expect_equal(cov00[1, 1], 1.3, tolerance = 1e-12)
  expect_equal(cov01[1, 1], 0.59320117384984894, tolerance = 1e-12)
  expect_equal(cov11[1, 1], 1.1679999999999999, tolerance = 1e-12)

  # Analytic Kennedy-O'Hagan structure against the kernel algebra.
  k_low_lr <- kernel_covariance(low, left, right)
  k_low_rr <- kernel_covariance(low, right, right)
  k_delta_rr <- kernel_covariance(delta, right, right)
  expect_equal(cov01[1, 1], 0.6 * k_low_lr[1, 1], tolerance = 1e-12)
  expect_equal(cov11[1, 1], 0.36 * k_low_rr[1, 1] + k_delta_rr[1, 1],
               tolerance = 1e-12)
})

test_that("covariance blocks follow R matrix layout", {
  se <- kernel_se(c(0.8, 1.1), 1.3)
  left <- matrix(c(0.3, -0.2,
                   0.0, 0.5,
                   -0.4, 0.1), nrow = 3, byrow = TRUE)
  right <- matrix(c(-0.1, 0.4,
                    0.2, 0.2), nrow = 2, byrow = TRUE)
  block <- kernel_covariance(se, left, right)
  expect_equal(dim(block), c(3L, 2L))
  for (i in 1:3) {
    for (j in 1:2) {
      d <- (left[i, ] - right[j, ]) / c(0.8, 1.1)
      expect_equal(block[i, j], 1.3 * exp(-0.5 * sum(d * d)),
                   tolerance = 1e-12)
    }
  }
  expect_error(kernel_covariance(se, c(0.3, -0.2), right), "matrix")
  expect_error(kernel_covariance(se, left, matrix(0, 1, 3)), "same columns")
})

test_that("kernel algebra composes through the R wrappers", {
  left <- matrix(c(0.3, -0.2), nrow = 1)
  right <- matrix(c(-0.1, 0.4), nrow = 1)
  se <- kernel_se(c(0.8, 1.1), 1.3)
  k <- kernel_covariance(se, left, right)[1, 1]
  c5 <- kernel_constant(0.5, 2L)
  expect_equal(kernel_covariance(kernel_sum(se, c5), left, right)[1, 1],
               k + 0.5, tolerance = 1e-12)
  expect_equal(kernel_covariance(kernel_product(se, c5), left, right)[1, 1],
               0.5 * k, tolerance = 1e-12)
  expect_equal(kernel_covariance(kernel_scale(2.0, se), left, right)[1, 1],
               2.0 * k, tolerance = 1e-12)
  expect_equal(kernel_covariance(kernel_warp_identity(se), left, right)[1, 1],
               k, tolerance = 1e-12)
  expect_equal(
    kernel_covariance(kernel_change_of_variables_identity(se, 2L, 2L), left,
                      right)[1, 1],
    k, tolerance = 1e-12)

  first <- kernel_active_dims(kernel_se(0.8, 1.3), 0L, 2L)
  expect_equal(kernel_covariance(first, left, right)[1, 1],
               1.3 * exp(-0.5 * (0.4 / 0.8)^2), tolerance = 1e-12)

  swapped <- kernel_invariant_swap(se, 0L, 1L, 2L)
  expect_equal(kernel_covariance(swapped, left, right)[1, 1],
               kernel_covariance(swapped, left[, 2:1, drop = FALSE],
                                 right)[1, 1],
               tolerance = 1e-12)

  periodic <- kernel_periodize(se, matrix(c(0, 0, 0.5, 0), nrow = 2,
                                          byrow = TRUE))
  block <- kernel_covariance(periodic, rbind(left, right), rbind(left, right))
  expect_gte(min(eigen(block, symmetric = TRUE)$values), -1e-12)
  expect_error(kernel_periodize(se, c(0, 0, 0.5)), "matrix")

  atoms <- atoms_simple(2L)
  inverse <- kernel_inverse_distance(kernel_se(1.0, 1.0), atoms)
  pos <- matrix(c(0, 0, 0, 1.1, 0, 0), nrow = 1)
  expect_equal(kernel_covariance(inverse, pos, pos)[1, 1], 1.0,
               tolerance = 1e-12)
  species <- kernel_species_active_dims(kernel_se(1.0, 1.0), atoms, 1L)
  expect_equal(kernel_covariance(species, pos, pos)[1, 1], 1.0,
               tolerance = 1e-12)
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
  cal_means <- matrix(c(1.01, 1.99, 3.02, 3.98, 5.0, 5.0, 5.0, 5.0), nrow = 4)
  cal_vars <- matrix(c(0.02, 0.02, 0.02, 0.02, 0.05, 0.05, 0.05, 0.05),
                     nrow = 4)
  weights <- prior_learn_expert_weights(targets, cal_means, cal_vars)
  expect_equal(sum(weights), 1.0, tolerance = 1e-12)
  expect_gt(weights[1], 0.85)

  # Expert 2 matches the targets; read column-major, the matrix would mix
  # the experts and split the weight.
  means <- matrix(c(50, 50, 50, 50, 0, 100, 0, 100), nrow = 4, ncol = 2)
  vars <- matrix(1, nrow = 4, ncol = 2)
  w <- prior_learn_expert_weights(c(0, 100, 0, 100), means, vars)
  expect_gt(w[2], 0.99)
  expect_error(prior_learn_expert_weights(c(0, 1), means, vars), "targets")
})

test_that("a Kennedy-O'Hagan surface fit reproduces the high data", {
  x_high <- matrix(c(-0.8, -0.6, -0.2, 0.3, 0.1, -0.5, 0.5, 0.2, 0.7, -0.4),
                   ncol = 2, byrow = TRUE)
  e_high <- 1.5 * (x_high %*% c(0.4, -0.3) + 0.1) + 0.2 * x_high[, 1]
  g_high <- matrix(rep(c(1.5 * 0.4 + 0.2, -1.5 * 0.3), 5), ncol = 2,
                   byrow = TRUE)
  koh <- koh_create()
  koh_fit_surface(koh, prior_mean_linear(c(0.4, -0.3), 0.1), x_high,
                  as.numeric(e_high), g_high)
  pred <- koh_predict(koh, x_high)
  expect_equal(pred$mean, as.numeric(e_high), tolerance = 1e-3)
  expect_equal(pred$gradient, g_high, tolerance = 1e-3)
  expect_true(is.finite(koh_rho(koh)))

  x_low <- matrix(seq(-1, 1, length.out = 12), ncol = 2)
  e_low <- as.numeric(x_low %*% c(0.4, -0.3) + 0.1)
  koh2 <- koh_create(discrepancy_kernel = "matern52")
  koh_fit(koh2, x_low, e_low, x_high, as.numeric(e_high))
  expect_equal(koh_predict(koh2, x_high)$mean, as.numeric(e_high),
               tolerance = 1e-2)
})

test_that("a one-model committee reproduces the model", {
  model <- fixture_model(prior_mean_constant(-4.25))
  committee <- committee_create("poe")
  committee_add_model(committee, model)
  merged <- committee_predict(committee, fixture_query)
  expect_equal(merged$energy, -0.87040865435168646,
               tolerance = SCG_PREDICTION_TOLERANCE)
  expect_gt(merged$energy_variance, 0)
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
