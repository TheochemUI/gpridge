# Hyperparameter estimation

The searches fit one squared-exponential inverse-distance kernel. The same
`GaussianProcessRegression` path serves the band (`gprn`) and the dimer
(`gprd`). `--hyper-estimator` selects that fit. Omitting it leaves the
type-II maximum likelihood fit.

## What the type-II fit does

The published argv names the optimizer: `rgmin:lbfgs` on these cells, with
the classic `gprd_zbl` profile. That profile's objective is the negative
log marginal likelihood, and the kernel carries the profile's own prior
density. The annealed penalty wrapped around the objective is given weight
zero on this profile, so the minimizer is type-II maximum likelihood
(Rasmussen and Williams, *Gaussian Processes for Machine Learning*, ch. 5).

Length scales are optimized in the log coordinate. Their lower endpoint is
the projection floor of the farthest training pair, `lengthscaleProjectionFloor`.
The upper endpoint is unbounded. Inactive coordinates, including lengths
that the rows do not identify, are pinned to the start value.

A fit that does not converge is retried on the full training set, up to
three times when oscillation detection asks for a larger subset. Between
those refits the session conditions new rows at fixed hyperparameters.
`refit_training_revisions_` is 5: the kernel is refit when the training
revision has grown by five, when the kernel is marked dirty, or when it
has never been fit. An unchanged farthest-point subset keeps its last
converged hyperparameters.

## Estimators

`mle`
: The fit above. Default.

`map`
: Weakly informative log-normal priors, locked from the first fit. The
  signal-variance median is the robust energy-and-force anchor of those
  rows. Each length-scale median is the descriptor scale of the same rows
  (the inverse-distance spread, which is the interatomic geometry in the
  kernel's coordinate). The log-variance of each prior is 1. On `gprd_zbl`
  the priors replace the profile density inside the kernel, which is the
  objective the optimizer already minimizes, so they are not added a second
  time. When the likelihood noise is a free parameter it gets its own
  log-normal centered at the configured noise floor, with weight one. When
  the noise is held fixed, that floor is the prior.

`loo`
: Sundararajan and Keerthi leave-one-out predictive log probability. A
  geometry is left out as one block, energy and forces together, because a
  per-row score lets the other channels at the same geometry pin the length
  scales. The production score uses the stable basis of `K + σ²I`. The
  Cholesky form of the same block formula is `choleskyBlockLeaveOneOutScore`.

`loo-force`
: The same block score on the force rows only. The energy row of the held-out
  geometry stays in the conditioning set.

`marginal`
: Slice sampling of the hyperparameters (16 retained draws, 4 burn-in). The
  acquisition and the trust read the average of the predictive mean and the
  law of total variance, not the mode. The draws are cached with the fit.
  rgmin has no Hamiltonian Monte Carlo; the request is in
  `upstream-requests.md`.

`inla`
: The mode is still the point fit. Predictions integrate the conditional
  mean and variance on the axial central-composite grid of Rue, Martino and
  Chopin (JRSS-B, 2009, §6.5): one centre and two nodes on each
  eigendirection of the observed information. Node weights are the Gaussian
  quadrature weights times the posterior ratio at the node. The search reads
  that mixture through the Laplace uncertainty path.

`inla-skew`
: The simplified Laplace correction of Rue, Martino and Chopin (§3.2.3).
  Every term in their location and skewness corrections is proportional to
  the third derivative of the observation log-likelihood. A Gaussian
  energy-force likelihood has that derivative equal to zero, so the latent
  factor is identically one and the axial weights are the `inla` weights.
  The axial residual still reports the hyperparameter skewness `γ³`. It is
  not applied again on top of the node ratio, which already contains it.

`physics`
: While the number of geometries is below `physicsLengthHoldLimit`
  (at least 16, and at least eight per free length), the length scales are
  fixed at the inverse covalent bond length and only the amplitude is fit.
  At the limit the lengths are released to the type-II fit. The threshold
  is the same for every cell.

The production kernel is squared exponential. A Matérn 5/2 derivative of
the same inverse-distance features is not implemented, so the search does
not switch kernel family. `chooseKernelByLeaveOneOut` is the comparison
that switch would use: the lower leave-one-out score wins.

## Why a likelihood gain is not a step change

A length scale that is confidently wrong along a soft mode is usually
wrong because the training set has no displacement along that mode.
Changing the estimator moves the posterior of the hyperparameters the data
do identify. It does not invent the missing direction. The record that
matters is whether the band and the saddle take different steps: oracle
calls, wall time, and whether the certificate is first order. A higher
marginal likelihood with the same steps is not a win.

## Measurement

The campaign is the published argv. For the band that is
`results/gpridge-0.5.0-*/<set>/<cell>/band/gprn.argv.json`, run as written.
The only added flag is `--hyper-estimator` when an estimator is under test.
Birkholz certificates are the saddle stage, `gprd.argv.json` in
`<cell>/saddle/`, which reads the band's observation archive.

The develop reference given for the saddle at seed 42 is Grignard 724 oracle
calls and oxirane 747, both first order. This workspace did not remeasure
those saddles. The unpacked 0.5.0 logs are a different binary: Grignard
saddle 545 calls and oxirane saddle 280 calls, both ending first order.
Those archive counts are not the develop baseline.

No cell was run with this tree. The table is empty. The default estimator
stays `mle` because no measured cell showed fewer oracle calls with a
first-order certificate.

| cell | stage | estimator | oracle calls | wall s | certificate |
| --- | --- | --- | --- | --- | --- |

## References

Bachoc, F. (2013). Cross validation and maximum likelihood estimations of
hyper-parameters of Gaussian processes with model misspecification.
*Computational Statistics & Data Analysis*, 66, 55–69.

Denzel, A., and Kästner, J. (2018). Gaussian process regression for
transition state search. *Journal of Chemical Physics*, 148, 094114.

Garnett, R. (2023). *Bayesian Optimization*. Cambridge University Press.

Karvonen, T., Wynne, G., Tronarp, F., Oates, C., and Särkkä, S. (2020).
Maximum likelihood estimation and uncertainty quantification for Gaussian
process approximation of deterministic functions. *SIAM/ASA Journal on
Uncertainty Quantification*, 8(3), 926–958.

Koistinen, O.-P., Dagbjartsdóttir, F. B., Ásgeirsson, V., Vehtari, A., and
Jónsson, H. (2017). Nudged elastic band calculations accelerated with
Gaussian process regression. *Journal of Chemical Physics*, 147, 152720.

Rasmussen, C. E., and Williams, C. K. I. (2006). *Gaussian Processes for
Machine Learning*, chapter 5. MIT Press.

Rue, H., Martino, S., and Chopin, N. (2009). Approximate Bayesian inference
for latent Gaussian models by using integrated nested Laplace
approximations. *Journal of the Royal Statistical Society: Series B*,
71(2), 319–392.

Sundararajan, S., and Keerthi, S. S. (2001). Predictive approaches for
choosing hyperparameters in Gaussian processes. *Neural Computation*,
13(5), 1103–1118.
