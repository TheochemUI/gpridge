\name{fes_surrogate}
\alias{fes_create}
\alias{fes_config_defaults}
\alias{fes_rate_config_defaults}
\alias{fes_dimension}
\alias{fes_n_observations}
\alias{fes_noise_from_weights}
\alias{fes_train}
\alias{fes_predict}
\alias{fes_rate_path}
\title{Free-energy surrogate on collective variables (ABI 1.23)}
\description{
A Gaussian process over a free energy F(s) on collective variables, trained
on free energies with per-point noise variances and optional gradients. It
predicts the posterior mean of F, its gradient and the latent posterior
variance of F, and samples the overdamped Kramers-Langer rate along a path
from joint posterior draws of F and its Hessians.
}
\usage{
fes_create(dimension, model = list(), config = list(),
           grad_noise_var = NULL)
fes_config_defaults()
fes_rate_config_defaults()
fes_dimension(fes)
fes_n_observations(fes)
fes_noise_from_weights(weights, reference_variance, min_relative_weight)
fes_train(fes, s, F, F_noise_var = NULL, grad_F = NULL,
          grad_noise_var = NULL, grad_present = NULL)
fes_predict(fes, s, gradient = FALSE, variance = FALSE)
fes_rate_path(fes, path, reactant, product, diffusion, config = list())
}
\arguments{
\item{dimension}{Number of collective variables.}
\item{model}{Named overrides of \code{gpr_model_config_t} fields.}
\item{config}{Named overrides of \code{gpr_fes_config_t} (\code{kernel},
  \code{ard}) for \code{fes_create}, or of \code{gpr_fes_rate_config_t}
  (\code{posterior_samples}, \code{seed}, \code{beta},
  \code{credible_mass}, \code{saddle_tolerance}) for \code{fes_rate_path}.}
\item{grad_noise_var}{\code{NULL}, or one variance per collective variable
  added to each observed gradient component; \code{NULL} divides
  \code{sigma2 + jitter_sigma2} by the squared spread of the training points
  along each variable.}
\item{fes}{A \code{gpr_fes} handle.}
\item{weights, reference_variance, min_relative_weight}{Relative sample
  weights and the noise variance at the largest weight; the smallest weight
  used is \code{min_relative_weight} times the largest.}
\item{s, path}{Numeric matrices with one row per point and one column per
  collective variable.}
\item{F, F_noise_var}{Free energies and their noise variances.}
\item{grad_F, grad_noise_var, grad_present}{Gradients of F and their noise
  variances (matrices shaped like \code{s}) and a logical vector marking the
  rows whose gradient is observed; given together or not at all.}
\item{gradient, variance}{Whether \code{fes_predict} returns the mean
  gradient and the latent variance.}
\item{reactant, product}{1-based row indices of \code{path}.}
\item{diffusion}{Diagonal of the diffusion tensor, one positive entry per
  collective variable in its squared unit per time.}
}
\value{
\code{fes_create} returns a managed \code{gpr_fes} handle; \code{fes_train}
returns it invisibly. \code{fes_predict} returns a list with \code{mean},
\code{gradient} and \code{variance} (\code{NULL} when not requested).
\code{fes_rate_path} returns the fields of \code{gpr_fes_rate_report_t} as a
list. Failures raise \code{gpridge_error} with the C status.
}
