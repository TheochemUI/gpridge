\name{fes_surrogate}
\alias{fes_surrogate}
\title{Free-energy surrogate on collective variables (ABI 1.23)}
\description{
A Gaussian process over a free energy F(s) on collective variables, trained
on free energies with per-point noise variances and optional gradients. It
predicts the posterior mean of F, its gradient and the latent posterior
variance of F, and samples the overdamped Kramers-Langer rate along a path
from joint posterior draws of F and its Hessians.
}
\seealso{
\code{\link{fes_create}},
\code{\link{fes_config_defaults}},
\code{\link{fes_rate_config_defaults}},
\code{\link{fes_dimension}},
\code{\link{fes_n_observations}},
\code{\link{fes_noise_from_weights}},
\code{\link{fes_train}},
\code{\link{fes_predict}},
\code{\link{fes_rate_path}}
}
