\name{prefactors}
\alias{prefactors}
\alias{derivative_options_defaults}
\alias{model_mean_hessian_batch}
\alias{model_mean_hessian_action_batch}
\alias{model_hessian_bilinear_covariance}
\alias{model_hessian_trace_variance}
\alias{model_posterior_variance_batch}
\alias{model_condition_fixed}
\alias{model_condition_fixed_hessian}
\alias{htst_options_defaults}
\alias{htst_half_from_hessian}
\alias{htst_half}
\alias{htst_ln_prefactor}
\alias{request_prefactor}
\alias{search_prefactor}
\title{Posterior-mean derivatives and harmonic rate prefactors (ABI 1.20)}
\description{
Exact derivatives of a trained model's posterior mean, their posterior
uncertainty, fixed-hyperparameter conditioning on new oracle rows, and
harmonic transition-state theory (Vineyard) prefactor halves.

Points, vectors and gradients are matrices with one row per point (a
vector is one point). Hessians are returned raw in the model's native
units; \code{project_rigid = 1L} in the options projects rigid
translations and rotations. Unit tags are labels only: nothing is
converted and nothing is mass weighted. With \code{max_energy_std > 0} a
point whose posterior energy standard deviation exceeds it fails with a
\code{gpridge_error} of status \code{GPR_ERR_OUT_OF_SUPPORT}. Variances
are probabilistic estimates, never certificates.

A half is a list with the fields of \code{gpr_htst_half_t} plus
\code{frequencies} and, for oracle halves, \code{measured} flags;
\code{htst_ln_prefactor} combines a minimum and a saddle half into
\eqn{\ln\nu}, and fails with status \code{GPR_ERR_UNIT_MISMATCH} when
their \code{omega_scale} differ. Searches do not compute halves until
\code{request_prefactor} opts this thread in with \code{enabled = 1}.
\code{NULL} options do so and select the surrogate. \code{neb_search}
results then carry the halves as \code{prefactor}, including local and
periodic bands, and \code{search_prefactor} reads the last search. A half
that cannot be formed has status \code{GPR_HTST_UNAVAILABLE}.
}
\usage{
derivative_options_defaults()
model_mean_hessian_batch(model, points, options = NULL, residuals = FALSE,
                         checked = TRUE)
model_mean_hessian_action_batch(model, points, vectors, options = NULL,
                                checked = TRUE)
model_hessian_bilinear_covariance(model, points, left, right, options = NULL,
                                  checked = TRUE)
model_hessian_trace_variance(model, points, matrices, options = NULL,
                             checked = TRUE)
model_posterior_variance_batch(model, points, options = NULL, checked = TRUE)
model_condition_fixed(model, positions, energies, gradients, queries,
                      options = NULL, checked = TRUE, hessian = NULL,
                      hvp = NULL)
model_condition_fixed_hessian(model, positions, energies, gradients, queries,
                              hessian = NULL, hvp = NULL, options = NULL,
                              checked = TRUE)
htst_options_defaults()
htst_half_from_hessian(hessian, x, kind, options = NULL, masses = NULL,
                       checked = TRUE)
htst_half(x, kind, model = NULL, oracle = NULL, options = NULL,
          masses = NULL, checked = TRUE)
htst_ln_prefactor(minimum, saddle)
request_prefactor(options = NULL, masses = NULL)
search_prefactor(point, n_coords = NULL, checked = TRUE)
}
\arguments{
\item{model}{A trained \code{gpr_model} handle (\code{NULL} allowed for a
  measured half).}
\item{points, queries, positions}{Numeric matrix with one point per row.}
\item{vectors, left, right}{Matrix of \code{n_points * k} rows of
  coordinate vectors, the vectors of each point together.}
\item{matrices}{List of one symmetric matrix per point.}
\item{energies, gradients}{Oracle energies and gradients of the new rows.}
\item{options}{A list as returned by \code{derivative_options_defaults()}
  or \code{htst_options_defaults()}, or \code{NULL} for the defaults. For
  \code{request_prefactor}, \code{NULL} instead selects the surrogate with
  \code{enabled = 1}.}
\item{residuals}{Return the six rigid-generator norms per point.}
\item{checked}{Use the extent-checked C entry points.}
\item{hessian}{Square numeric matrix at \code{x} (or at the fixed point
  for \code{model_condition_fixed_hessian}).}
\item{hvp}{Optional \code{function(vector)} returning the Hessian-vector
  product at the fixed point.}
\item{x}{Coordinates of the stationary point.}
\item{kind}{\code{GPR_HTST_MINIMUM} or \code{GPR_HTST_SADDLE}.}
\item{oracle}{\code{function(positions)} returning \code{energy} and
  \code{gradient}.}
\item{masses}{One mass per moving atom, or \code{NULL} for unit masses.}
\item{minimum, saddle}{Halves.}
\item{point}{\code{GPR_HTST_REACTANT}, \code{GPR_HTST_TRANSITION} or
  \code{GPR_HTST_PRODUCT}.}
\item{n_coords}{Moving coordinates of the search, to return frequencies.}
}
