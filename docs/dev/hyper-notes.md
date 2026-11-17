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
The only added flag is `--hyper-estimator`. Birkholz certificates are the
saddle stage, `gprd.argv.json` in `<cell>/saddle/`. The saddle reads the
observation archive written by the band just run. Its `--pos` and `--orient`
are the highest-energy bead of that band and the tangent from the
neighboring beads. `params.bin` is the published file. The force tolerance
in that file is 0.0514221 eV/Å and was not changed. Scratch paths in the
argv are rewritten onto this machine; no other flag is added or removed.
`gprd` does not print `GP/host time`. The saddle `wall s` column is the
process wall clock. A blank GP/host cell means the log has no such line.

The binary is this branch, parent `80eed9493`, built with
`-Dwith_tests=true -Duse_readcon=true -Duse_anneal=enabled
-Duse_highway=enabled -Duse_rgpot_uma=true -Duse_openblas=true
-Duse_capnp=true`. `librgsaddle.so` is the capi build and is opened through
`RGSADDLE_LIBRARY`. The Grignard saddle log contains `Kappa dimer
refinement`, so the kappa dimer ran. `OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` are 1. The argv's own
`--linalg-threads 2` and `--kernel-threads 1` are left as published.

The develop reference given for the saddle at seed 42 is Grignard 724 oracle
calls and oxirane 747, both first order. The unpacked 0.5.0 logs are a
different binary: Grignard saddle 545 calls and oxirane saddle 280 calls,
both ending first order. Neither pair is the baseline below. The baseline
is the `mle` column measured on this binary.

Rows below are only stages whose log has finished. Exit 2 is the driver's
non-success status: `gprn` uses it when the search does not converge, and
`gprd` used it when the Cartesian stencil did not certify a first-order
saddle. An empty cell has not been run to completion on this tree.

| cell | stage | estimator | oracle calls | GP/host s | wall s | exit | certificate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11_grignard | band | mle | 41 to convergence | 90.1683 | 110.5 | 0 | holds, leak 0.0307474, residual 0.108094, tol 0.1 eV/Å |
| 11_grignard | saddle | mle | 760 dimer total |  | 339.0 | 0 | final first_order=1 higher_order=0 (an earlier stencil was first_order=0) |
| 16_oxirane | band | mle | 47 to convergence | 55.7496 | 68.0 | 0 | holds, leak 0.638153, residual 0.116923, tol 0.1 eV/Å |
| 16_oxirane | saddle | mle | 483 dimer total |  | 95.3 | 0 | final first_order=1 higher_order=0 (an earlier stencil was first_order=0) |
| 11_grignard | band | map | 54 on the convergence line | 1852.27 | 1876.3 | 2 | FAILS, leak 0.0282933, residual 8.75901, tol 0.1 eV/Å; Converged: no |
| 11_grignard | saddle | map | 1540 dimer total |  | 31074.6 | 0 | final first_order=1 higher_order=0 (an earlier stencil was first_order=0) |
| 16_oxirane | band | map | 82 to convergence | 251.453 | 276.6 | 0 | holds, leak 0.269872, residual 0.15234, tol 0.1 eV/Å |
| 16_oxirane | saddle | map | 176 dimer total |  | 57.1 | 2 | first_order=0 higher_order=0; Cartesian stencil does not certify a first-order saddle |
| 11_grignard | band | loo | 22 on the convergence line | 31835.6 | 31856.5 | 2 | FAILS, leak 0.0282933, residual 8.75901, tol 0.1 eV/Å; Converged: no |

`map` on the Grignard band spends one inner relaxation on 159698 accepted
steps and does not converge. Against `mle` it uses more band calls on both
cells (54 vs 41, 82 vs 47). The Grignard saddle keeps a final first-order
stencil and uses 1540 dimer calls against 760. The oxirane saddle uses 176
dimer calls against 483 and loses the first-order certificate. The oxirane
band index test logged `Index-1: no`; those 10 calls are not in the 82.
`map` is not a default.

`loo` on the Grignard band makes two hyperparameter refits and one outer
iteration, then stops. The published `--max-wall-seconds` is 899.06582371.
The process elapsed time is 31846.3 s because those fits do not return
inside the cap. The convergence line says 22 calls (endpoints 2, initial
18, outer 2). That is fewer calls than `mle`'s 41, and the band certificate
fails. The Grignard `loo` saddle was stopped before a dimer total; the band
had already failed. `loo` is not a default.

The later four estimators were run with the same argv and an external
`timeout 600` around each process. Exit 124 is that timeout and is a fail.
A timed-out band does not write a seed kernel, and the following saddle
then exits 1 with `Error: archive noise requires a compatible seed kernel
with a positive recorded variance.`

| cell | stage | estimator | oracle calls | GP/host s | wall s | exit | certificate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11_grignard | band | loo-force |  |  | 600.0 | 124 | timeout fail |
| 11_grignard | saddle | loo-force |  |  | 0.4 | 1 | seed kernel missing |
| 16_oxirane | band | loo-force |  |  | 600.0 | 124 | timeout fail |
| 16_oxirane | saddle | loo-force |  |  | 0.2 | 1 | seed kernel missing |
| 11_grignard | band | marginal |  |  | 600.2 | 124 | timeout fail |
| 11_grignard | saddle | marginal |  |  | 0.9 | 1 | seed kernel missing |
| 16_oxirane | band | marginal |  |  | 600.1 | 124 | timeout fail |
| 16_oxirane | saddle | marginal |  |  | 0.2 | 1 | seed kernel missing |
| 11_grignard | band | inla |  |  | 600.1 | 124 | timeout fail |
| 11_grignard | saddle | inla |  |  | 3.7 | 1 | seed kernel missing |
| 16_oxirane | band | inla |  |  | 600.1 | 124 | timeout fail |
| 16_oxirane | saddle | inla |  |  | 3.1 | 1 | seed kernel missing |
| 11_grignard | band | physics | 60 to convergence | 202.68 | 230.5 | 0 | holds, leak 0.275921, residual 0.198021, tol 0.1 eV/Å |
| 11_grignard | saddle | physics | 773 dimer total |  | 360.0 | 0 | final first_order=1 higher_order=0 (an earlier stencil was first_order=0) |
| 16_oxirane | band | physics | 101 to convergence | 234.878 | 256.0 | 0 | holds, leak 0.0029039, residual 0.0163304, tol 0.1 eV/Å |
| 16_oxirane | saddle | physics | 167 dimer total |  | 29.0 | 0 | final first_order=1 higher_order=0 |

`physics` keeps the certificates and uses fewer oxirane saddle calls than
`mle` (167 against 483). It uses more calls on both bands (60 against 41,
101 against 47) and on the Grignard saddle (773 against 760). It does not
beat `mle` on both cells.

### First five outer iterations

Band rows are the `[gp_oie] outer=` line. `calls` is that line's
`oracle_calls`. `Fmax` is `ci_true_Fmax`. `error` is `measured_error`.
An outer with no `[gp_oie]` line is omitted rather than filled in.

| cell | estimator | outer | calls | Fmax | error | ci_oracle |
| --- | --- | --- | --- | --- | --- | --- |
| 11_grignard | mle | 0 | 23 | 5.9076 | 15.7536 | 1 |
| 11_grignard | mle | 2 | 26 | 3.99651 | 10.2225 | 1 |
| 11_grignard | mle | 3 | 27 | 3.48197 | 7.62198 | 1 |
| 11_grignard | mle | 4 | 28 | 7.14276 | 13.6841 | 1 |
| 16_oxirane | mle | 0 | 23 | 7.64412 | 10.4775 | 1 |
| 16_oxirane | mle | 2 | 26 | 3.52595 | 7.26007 | 1 |
| 16_oxirane | mle | 3 | 27 | 3.50934 | 10.7109 | 0 |
| 11_grignard | map | 0 | 21 | 18.6388 | 45.493 | 1 |
| 11_grignard | map | 1 | 33 | 26.2919 | 72.0966 | 1 |
| 11_grignard | map | 3 | 35 | 13.2418 | 37.395 | 0 |
| 11_grignard | map | 4 | 36 | 10.6461 | 29.0239 | 0 |
| 16_oxirane | map | 0 | 21 | 11.0924 | 20.9491 | 1 |
| 16_oxirane | map | 2 | 28 | 8.46271 | 29.5867 | 1 |
| 16_oxirane | map | 3 | 32 | 19.0709 | 40.6284 | 1 |
| 11_grignard | loo | 0 | 22 | 5.657 | 17.1103 | 1 |
| 11_grignard | physics | 0 | 23 | 7.61685 | 18.7895 | 1 |
| 11_grignard | physics | 1 | 24 | 7.08102 | 20.8348 | 1 |
| 11_grignard | physics | 3 | 27 | 2.98757 | 22.9315 | 0 |
| 11_grignard | physics | 4 | 28 | 11.7612 | 26.5956 | 1 |
| 16_oxirane | physics | 0 | 22 | 10.2681 | 19.6146 | 1 |
| 16_oxirane | physics | 2 | 28 | 20.9831 | 31.6099 | 0 |
| 16_oxirane | physics | 3 | 30 | 20.0324 | 39.2054 | 1 |
| 16_oxirane | physics | 4 | 31 | 20.3972 | 51.8573 | 0 |
| 11_grignard | marginal | 0 | 24 | 9.96817 | 26.2007 | 1 |
| 11_grignard | marginal | 2 | 33 | 6.16112 | 13.7648 | 1 |
| 16_oxirane | marginal | 0 | 25 | 8.24754 | 10.3843 | 1 |
| 16_oxirane | marginal | 2 | 28 | 1.67999 | 9.32902 | 0 |
| 16_oxirane | marginal | 3 | 29 | 2.67902 | 6.68614 | 1 |
| 16_oxirane | marginal | 4 | 30 | 5.03874 | 11.695 | 0 |
| 16_oxirane | inla | 0 | 24 | 5.53407 | 9.77579 | 1 |

Grignard `mle` has no `[gp_oie]` line for outer 1. Oxirane `mle` has none
for outers 1 and 4. Grignard `map` has none for outer 2. Oxirane `map` has
none for outers 1 and 4. Grignard `loo` has a `[gp_oie]` line only for
outer 0. Grignard `physics` has none for outer 2. Oxirane `physics` has
none for outer 1. The `marginal` and oxirane `inla` rows above were printed
before the 600 s timeout killed the process; those searches did not finish.
`loo-force` and Grignard `inla` printed no `[gp_oie]` line before the
timeout.

Saddle rows are `Outer relaxation iteration` and the `Current Max is` line
that precedes it. Oxirane `mle` logs only outers 0, 1, and 2 before the
force-tolerance path; the dimer total of 483 counts the later measured
steps as well.

| cell | estimator | outer | calls | current max |
| --- | --- | --- | --- | --- |
| 11_grignard | mle | 0 | 2 | 0.0983752 |
| 11_grignard | mle | 1 | 4 | 0.0993437 |
| 11_grignard | mle | 2 | 6 | 0.133431 |
| 11_grignard | mle | 3 | 8 | 0.101969 |
| 11_grignard | mle | 4 | 10 | 0.103473 |
| 16_oxirane | mle | 0 | 2 | 0.0812404 |
| 16_oxirane | mle | 1 | 3 | 0.117872 |
| 16_oxirane | mle | 2 | 4 | 0.0877136 |
| 11_grignard | map | 0 | 1 | 10.6893 |
| 11_grignard | map | 1 | 2 | 4.61863 |
| 11_grignard | map | 2 | 3 | 2.38541 |
| 11_grignard | map | 3 | 4 | 3.56045 |
| 11_grignard | map | 4 | 5 | 1.51515 |
| 16_oxirane | map | 0 | 2 | 0.080438 |
| 16_oxirane | map | 1 | 3 | 0.191228 |
| 16_oxirane | map | 2 | 4 | 1.13998 |
| 11_grignard | loo | 0 | 6 | 10.6893 |
| 11_grignard | loo | 1 | 7 | 4.22793 |
| 11_grignard | loo | 2 | 8 | 3.55399 |
| 11_grignard | loo | 3 | 9 | 6.67156 |
| 11_grignard | loo | 4 | 10 | 1.76385 |
| 11_grignard | physics | 0 | 2 | 0.0758384 |
| 11_grignard | physics | 1 | 3 | 0.3011 |
| 11_grignard | physics | 2 | 4 | 0.193705 |
| 11_grignard | physics | 3 | 5 | 0.0703471 |
| 11_grignard | physics | 4 | 6 | 0.123251 |

Oxirane `map`, like oxirane `mle`, logs only outers 0, 1, and 2 before the
force-tolerance path. The dimer totals count the later measured steps.

The Grignard `loo` saddle was stopped with no dimer total and no Cartesian
certificate. Its last completed outer line before the stop was outer 24,
`oracle_calls=30`, with `Current Max is 0.324587`. Oxirane `physics` has no
`Outer relaxation iteration` line: the log says final convergence was
obtained at the start with 0 image evaluations, and the dimer total of 167
is the later stencil.

The default estimator stays `mle`. No estimator cut oracle calls on both
cells with the certificate intact. `map` adds band calls on both cells and
loses the oxirane first-order certificate. `loo`, `loo-force`, `marginal`,
and `inla` fail the Grignard or oxirane search by the published cap or by
the 600 s external timeout. `physics` keeps both certificates and still
uses more band calls than `mle` on both cells. The Baker cells and the
rest of the Birkholz band were not started.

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
