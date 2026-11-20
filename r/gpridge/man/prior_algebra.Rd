\name{prior_algebra}
\alias{kernel_covariance}
\alias{kernel_matern52}
\alias{kernel_se}
\alias{model_set_prior}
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
kernel_covariance(kernel, left, right, n_cols, lc = -1L, rc = -1L)
prior_mean_constant(value)
prior_mean_linear(slope, intercept)
prior_mean_rgpot(backend, scale = 1.0)
prior_mean_potential(pot, atoms, scale = 1.0)
prior_multifidelity(rho, low_kernel, delta_kernel)
prior_with_kernel(prior, kernel)
model_set_prior(model, prior)
prior_multifidelity_covariance(prior, left_fidelity, right_fidelity,
  left, right, n_cols, lc = -1L, rc = -1L)
prior_merge_experts(rule, means, variances, beta = NULL, prior_mean = 0,
  prior_variance = 1)
prior_learn_expert_weights(targets, means, variances, n_obs, n_experts)
prior_evaluations()
}
\arguments{
\item{lengths}{Numeric kernel lengthscales, one per coordinate.}
\item{variance}{Signal variance.}
\item{kernel}{A \code{gpr_kernel} handle.}
\item{left, right}{Numeric coordinate vectors, \code{n * n_cols} long.}
\item{n_cols}{Coordinates per observation.}
\item{lc, rc}{Observation channels: \code{-1} energy, else the gradient
coordinate index.}
\item{value}{Constant prior mean.}
\item{slope}{Numeric prior slope, one entry per coordinate.}
\item{intercept}{Scalar prior intercept.}
\item{backend}{Canonical rgpot backend name, for example \code{"lj"}.}
\item{scale}{Mean scale factor.}
\item{pot}{A \code{gpr_potential} handle from \code{potential_from_force}.}
\item{atoms}{A \code{gpr_atoms} handle.}
\item{rho}{Autoregressive multifidelity scale.}
\item{low_kernel, delta_kernel}{Low-fidelity and discrepancy kernels.}
\item{prior}{A \code{gpr_prior} handle.}
\item{model}{An initialized \code{gpr_model}.}
\item{left_fidelity, right_fidelity}{\code{0} low, \code{1} high.}
\item{rule}{One of \code{"poe"}, \code{"gpoe"}, \code{"bcm"}, \code{"rbcm"}.}
\item{means, variances}{Numeric expert means and variances.}
\item{beta}{Numeric expert weights or \code{NULL}.}
\item{prior_mean, prior_variance}{Prior Gaussian for BCM-family rules.}
\item{targets}{Numeric target observations.}
\item{n_obs, n_experts}{Observation and expert counts.}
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
