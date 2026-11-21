\name{prior_algebra}
\alias{committee_add_model}
\alias{committee_create}
\alias{committee_predict}
\alias{kernel_active_dims}
\alias{kernel_change_of_variables_identity}
\alias{kernel_constant}
\alias{kernel_covariance}
\alias{kernel_invariant_swap}
\alias{kernel_inverse_distance}
\alias{kernel_linear}
\alias{kernel_matern52}
\alias{kernel_periodize}
\alias{kernel_product}
\alias{kernel_scale}
\alias{kernel_se}
\alias{kernel_species_active_dims}
\alias{kernel_sum}
\alias{kernel_warp_identity}
\alias{koh_create}
\alias{koh_fit}
\alias{koh_fit_surface}
\alias{koh_predict}
\alias{koh_rho}
\alias{model_set_prior}
\alias{model_set_prior_merge}
\alias{prior_evaluations}
\alias{prior_learn_expert_weights}
\alias{prior_mean_constant}
\alias{prior_mean_linear}
\alias{prior_mean_potential}
\alias{prior_mean_rgpot}
\alias{prior_merge_experts}
\alias{prior_multifidelity}
\alias{prior_multifidelity_covariance}
\alias{prior_with_kernel}
\title{Composable prior-algebra expressions}
\usage{
kernel_se(lengths, variance)
kernel_matern52(lengths, variance)
kernel_constant(variance, dimension = -1L)
kernel_linear(variances, offset = NULL)
kernel_sum(left, right)
kernel_product(left, right)
kernel_scale(scale, kernel)
kernel_active_dims(kernel, dims, ambient_dim = -1L)
kernel_species_active_dims(kernel, atoms, atomic_number)
kernel_warp_identity(kernel)
kernel_change_of_variables_identity(kernel, n_in, n_feat)
kernel_inverse_distance(kernel, atoms)
kernel_invariant_swap(kernel, i, j, dimension)
kernel_periodize(kernel, shifts)
kernel_covariance(kernel, left, right, lc = -1L, rc = -1L)
prior_mean_constant(value)
prior_mean_linear(slope, intercept)
prior_mean_rgpot(backend, scale = 1.0)
prior_mean_potential(pot, atoms, scale = 1.0)
prior_multifidelity(rho, low_kernel, delta_kernel)
prior_with_kernel(prior, kernel)
model_set_prior(model, prior)
model_set_prior_merge(model, name)
prior_multifidelity_covariance(prior, left_fidelity, right_fidelity,
  left, right, lc = -1L, rc = -1L)
prior_merge_experts(rule, means, variances, beta = NULL, prior_mean = 0,
  prior_variance = 1)
prior_learn_expert_weights(targets, means, variances)
koh_create(low_kernel = "se", discrepancy_kernel = "se", ard = FALSE,
  learn_rho = TRUE, learn_noise = FALSE, rho = 1.0,
  low_noise_var = 1e-08, high_noise_var = 1e-08)
koh_fit(koh, x_low, e_low, x_high, e_high, g_low = NULL,
  g_high = NULL, optimize = TRUE)
koh_fit_surface(koh, prior, x_high, e_high, g_high = NULL,
  atoms = NULL, optimize = TRUE)
koh_predict(koh, queries)
koh_rho(koh)
committee_create(rule = "rbcm", weights = NULL)
committee_add_model(committee, model)
committee_predict(committee, query)
prior_evaluations()
}
\arguments{
\item{lengths}{Numeric kernel lengthscales: one for an isotropic kernel,
otherwise one per coordinate.}
\item{variance}{Signal variance.}
\item{kernel}{A \code{gpr_kernel} handle.}
\item{dimension}{Input dimension, or \code{-1} for any where supported.}
\item{variances}{Nonnegative linear-kernel weights, or expert variances in
\code{prior_merge_experts}.}
\item{offset}{Linear-kernel offsets, or \code{NULL} for zero.}
\item{left, right}{Kernel handles for algebra operations, or numeric matrices
with one point per row for covariance operations.}
\item{dims}{Zero-based selected coordinate indices.}
\item{ambient_dim}{Full input dimension, or \code{-1}.}
\item{atomic_number}{Atomic number selected by a species kernel.}
\item{n_in, n_feat}{Input and feature dimensions for the identity change of
variables.}
\item{i, j}{Zero-based coordinate indices to swap.}
\item{shifts}{Numeric matrix with one periodic shift per row.}
\item{lc, rc}{Observation channels: \code{-1} energy, else the gradient
coordinate index.}
\item{value}{Constant prior mean.}
\item{slope}{Numeric prior slope, one entry per coordinate.}
\item{intercept}{Scalar prior intercept.}
\item{backend}{Canonical rgpot backend name, for example \code{"lj"}.}
\item{scale}{Mean scale factor.}
\item{pot}{A \code{gpr_potential} handle from \code{potential_from_force}.}
\item{atoms}{A \code{gpr_atoms} handle, or \code{NULL} where optional.}
\item{rho}{Autoregressive multifidelity scale.}
\item{low_kernel, delta_kernel}{Low-fidelity and discrepancy kernels.}
\item{prior}{A \code{gpr_prior} handle.}
\item{model}{An initialized \code{gpr_model}.}
\item{name}{A prior-merge name accepted by \code{gpr_model_set_prior_merge}.}
\item{left_fidelity, right_fidelity}{\code{0} low, \code{1} high.}
\item{rule}{One of \code{"poe"}, \code{"gpoe"}, \code{"bcm"}, \code{"rbcm"}.}
\item{means}{Numeric expert means, or a matrix with observations in rows.}
\item{beta}{Numeric expert weights or \code{NULL}.}
\item{prior_mean, prior_variance}{Prior Gaussian for BCM-family rules.}
\item{targets}{Numeric target observations, one per matrix row.}
\item{discrepancy_kernel}{The discrepancy-kernel name, \code{"se"} or
\code{"matern52"}.}
\item{ard}{Use one lengthscale per coordinate.}
\item{learn_rho, learn_noise}{Whether to learn the scale and noise variances.}
\item{low_noise_var, high_noise_var}{Initial low- and high-fidelity noise
variances.}
\item{koh}{A \code{gpr_koh} handle.}
\item{x_low, x_high}{Numeric input matrices with observations in rows.}
\item{e_low, e_high}{Energy vectors, one value per input row.}
\item{g_low, g_high}{Gradient matrices matching the inputs, or \code{NULL}.}
\item{optimize}{Learn hyperparameters before fitting.}
\item{queries}{Numeric query matrix with one point per row.}
\item{weights}{Expert weights, or \code{NULL}.}
\item{committee}{A \code{gpr_committee} handle.}
\item{query}{Numeric configuration vector.}
}
\description{
Prior-mean expressions (\code{prior_mean_constant}, \code{prior_mean_linear},
\code{prior_mean_rgpot}, \code{prior_mean_potential}) compose with
\code{prior_with_kernel} and attach to a model through
\code{model_set_prior}. \code{prior_multifidelity} builds the
Kennedy-O'Hagan autoregressive co-kriging prior whose covariance is queried
by \code{prior_multifidelity_covariance}. \code{prior_merge_experts} merges
Gaussian experts and \code{prior_learn_expert_weights} learns simplex
weights. \code{prior_evaluations} reports the total prior-surface
evaluation count, kept separate from target-oracle calls.
}
\keyword{internal}
