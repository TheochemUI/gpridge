# Descriptor metric

The shared hyperparameter fit is `GaussianProcessRegression::optimize`.
Single-ended and double-ended searches both call it. The kernel is the
squared-exponential inverse-distance kernel. Its squared distance is the
ARD form `sum_f (Δq_f / l_{t(f)})^2`. `--descriptor-metric k` adds the
rank-k term

    M = diag(l^{-2}) + U S U^T,    k in {1, 2, 3},

with `U` on the Stiefel manifold and `S` symmetric positive definite. The
default rank is 0, which leaves that distance unchanged.

## What was read

Boumal, *An introduction to optimization on smooth manifolds*, Cambridge
University Press, 2023. The pre-publication text at
https://www.nicolasboumal.net/book/ (ISBN 9781009166157 as printed in that
file) is what was read: retractions (section 3.6), the Stiefel manifold
(section 7.3), positive-definite matrices (section 11.7), and parallel
transport (chapter 10). A retraction maps a tangent step back onto the
manifold. The QR factorization with a positive diagonal, and the polar
factor, are the two Stiefel retractions used here. Parallel transport is
how a tangent vector at one point is moved to the tangent space at the
next point.

Vandereycken, *Low-rank matrix completion by Riemannian optimization*,
arXiv:1209.3834 (extended version, 15 September 2012). Read in full through
the algorithm statement. The completion problem is a least-squares fit on
the observed entries, constrained to a fixed-rank manifold. The search
direction is moved between tangent spaces by vector transport, and a
retraction turns it into a step on the manifold. That is the gate used for
an unmeasured covariance block: a fill is kept only when the observed-channel
mean and variance change by at most `1e-8` relative. An inexact fill of an
observed block is refused. The training matrix already drops derivative
channels that were not measured, so the fit does not insert a completion
into that factor.

Bonnabel and Sepulchre, *Riemannian metric and geometric mean for positive
semidefinite matrices of fixed rank*, SIAM J. Matrix Anal. Appl.,
DOI [10.1137/080731347](https://doi.org/10.1137/080731347). Read as
arXiv:0807.4462v2 and the journal abstract page. The natural metric on the
positive-definite cone is the affine-invariant metric. The factor `S` is
moved with that geometry and with the log-Euclidean exponential
`exp(log(S) + t V)`. The fit uses the log-Euclidean step. Both retractions
are checked to stay positive definite.

Absil, Mahony and Sepulchre, *Optimization algorithms on matrix manifolds*
(Princeton, 2008), was not opened: the author's PDF was not available from
this machine. The retraction and transport statements above are taken from
Boumal and from Vandereycken, not from that book.

## Fit

`U` is initialized from the leading right singular vectors of the centered
inverse-distance features and retracted by QR. `S` starts at `1e-4 I`.
Each accepted step retracts `U` by QR and `S` by the log-Euclidean
exponential, then projects the momentum onto the new tangent spaces
(vector transport by projection on Stiefel; the affine-invariant
congruence on `S`). A step is kept only when `evaluateEnergy` decreases.
If none does, `S` is cleared and the kernel is the ARD kernel again.

The Euclidean gradient of the low-rank extra `δq^T U S U^T δq`, and of its
first and second Cartesian derivatives, is analytic. A finite-difference
check of those differentials is in `DescriptorMetricTest`. The same extra
is added to the squared distance inside `SexpatCF` before `exp(-1/2 d^2)`,
and to the `D1`, `D2` and `D12` fields the derivative blocks already use,
so the energy, energy-force and force-force blocks stay the chain rule of
one kernel. With the metric inactive those additions are skipped.

Length scales the data do not identify (Laplace variance above 1 on the
log length, when that inverse Hessian exists) are replaced by the geometric
mean of `1/sqrt(M_ii)` over the features of that pair type. The posterior
mean of the identified lengths supplies the diagonal of `M` for that
average. The next outer fit reuses `U`, `S` and the transported momentum
when the feature dimension still matches.

`U` is the leading eigenvectors of the observed-gradient outer product in
descriptor space. `S` is a scale along that subspace, accepted when it
lowers the negative log marginal likelihood by more than `sqrt(eps)` times
the magnitude of that evidence. `--descriptor-metric` stays at 0. Rank 3 is
a negative result: once `S` is kept, several Baker cells move by far more
than the run-to-run spread. The C API adds
`gpr_descriptor_metric_options_t` and `gpr_descriptor_metric_t` with
`struct_size` (ABI minor 8 on this tree). Python `set_descriptor_metric` /
`descriptor_metric` and the Fortran `set_descriptor_metric` type-bound
procedure call the same option.
