\name{prefactors}
\alias{prefactors}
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
\seealso{
\code{\link{derivative_options_defaults}}
\code{\link{model_mean_hessian_batch}}
\code{\link{model_mean_hessian_action_batch}}
\code{\link{model_hessian_bilinear_covariance}}
\code{\link{model_hessian_trace_variance}}
\code{\link{model_posterior_variance_batch}}
\code{\link{model_condition_fixed}}
\code{\link{model_condition_fixed_hessian}}
\code{\link{htst_options_defaults}}
\code{\link{htst_half_from_hessian}}
\code{\link{htst_half}}
\code{\link{htst_ln_prefactor}}
\code{\link{request_prefactor}}
\code{\link{search_prefactor}}
}
