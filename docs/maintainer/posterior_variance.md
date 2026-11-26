# Stable posterior variance

The cancellation-free implementation is opt-in with
`--stable-posterior-variance`. The default retains the historical reductions
because the stable variance changes search decisions in the 44-cell
determinism gate. Making the option the default waits on an acceptance study
of that gate. No study document is kept in this repository.

Posterior variances must not be evaluated as a binary64 subtraction of two
independently rounded quantities at the prior scale. Near an observed point,

\[
\sigma_*^2 = k_{**} - k_*^\mathsf{T}(K+\Sigma)^{-1}k_*
\]

can be many orders of magnitude smaller than either term. A length-\(n\)
dot product gives the old form an absolute reduction error of order
\(\gamma_n k_{**}\), where
\(\gamma_n=n\varepsilon/(1-n\varepsilon)\). Increasing the training set then
increased the numerical variance floor even though the local posterior was
unchanged.

## Cholesky path

Let \(K+\Sigma=LL^\mathsf{T}\) and \(w=L^{-1}k_*\). The posterior variance is
the square of the final diagonal in the bordered Cholesky factor:

\[
\begin{bmatrix}K+\Sigma&k_*\\k_*^\mathsf{T}&k_{**}\end{bmatrix}
=
\begin{bmatrix}L&0\\w^\mathsf{T}&\ell_*\end{bmatrix}
\begin{bmatrix}L^\mathsf{T}&w\\0&\ell_*\end{bmatrix},
\qquad
\ell_*^2=k_{**}-w^\mathsf{T}w.
\]

`gpr::linalg::borderedCholeskyDiagonal` forms this Schur pivot in one
`ExactSum`: the prior is added exactly, every negative square is added
exactly, and the result is rounded once. Directional actions use the same
accumulator for \(a^\mathsf{T}K_{**}a-\lVert L^{-1}K_*a\rVert^2\).
Thus the reduction contributes at most one binary64 rounding of the local
posterior variance. A joint action over \(q\) query channels has the usual
local \(\gamma_q\sigma_a^2\) bound; \(q\), not the number of training
observations, is the modest dimension factor.

### Negative pivots and the allowance

A pivot that is mathematically zero or tiny can round below zero. A negative
pivot is accepted, and clamped to 0, only down to \(-\epsilon_{\rm rel}k_{**}\);
anything below it, and any NaN or infinity, raises
`gpr::linalg::StableVarianceError`.

A value that follows a rounded Cholesky factor and triangular solve carries
the conditioning of the factor, so \(\epsilon_{\rm rel}\) is not a fixed
number of ulps. With \(m\) the order, \(u=\varepsilon/2\),
\(\gamma_k=ku/(1-ku)\) and
\(\nu=\lVert L\rVert_F\,\lVert L^{-1}\rVert_1\), the substitution
contributes \(a=\gamma_m m\nu\) and the factorization
\(b=\gamma_{m+1}m^2\nu^2\), and

\[
\epsilon_{\rm rel}=\frac{a(2+a)+b}{(1-a-b)^2}+\varepsilon,
\]

which is taken as infinite, so that no negative value is accepted, when
\(a+b\ge1\) or when the bound itself is \(1\) or more: an error as large as
the signal certifies no digit. `acceptStablePosteriorVariance` likewise
refuses to clamp a negative value for any allowance of \(1\) or more.
\(\lVert L^{-1}\rVert_1\) is estimated by Hager's method, and only when an
entry is negative. One helper, `gpr::linalg::requireStableSchurDiagonal`,
applies it. The dense, StdPar, cuSOLVER, Kokkos (resident or host) and
ScaLAPACK backends, the distributed joint covariance and the resident device
posterior all go through it. Sums with no solve behind them (an `ExactSum`
of a closed-form identity) keep the compensated-sum allowance of four
\(\varepsilon\).

### Process scope

The switch is process-global (`configureStablePosteriorVariance`, an atomic
flag read by every model in the process), not a property of one model. Two
models in one process therefore share the setting, and a test that changes it
must restore it. The per-model value is the one cached with each variance
solve, so a change invalidates cached results rather than reusing them.

## Stable-basis path

For a training design \(A=USV^\mathsf{T}\) and query design \(B\),

\[
\operatorname{Var}(B\mid y)
=B(I-VV^\mathsf{T})B^\mathsf{T}
+(BV)\operatorname{diag}\left(
\frac{\sigma^2}{s_i^2+\sigma^2}\right)(BV)^\mathsf{T}.
\]

Every diagonal contribution is nonnegative: unresolved feature-tail energy
plus a noise-damped contribution from each retained mode. For a dual
eigenbasis, \(c_i=u_i^\mathsf{T}k_*/s_i\). A resolved discarded complement
uses its largest discarded signal eigenvalue and contributes nonnegative tail
and damping terms in the same way. A complement below the eigensolver's
backward-error threshold is the null space of the retained model; its
projection residual remains in the unresolved prior tail rather than being
divided by an artificial signal eigenvalue. The mean treats the two
complements the same way: with a resolved complement the observation-space
weights \(\alpha\) already carry \(w_c=1/(\delta+\sigma^2)\) along it, as the
variance does; with a null complement `posteriorMeanWeights` restricts
\(\alpha\) to the retained basis, so a residual that the variance leaves
unresolved is not multiplied by \(1/\sigma^2\) in the mean. The implementation
reorthogonalizes the projected cross covariance once before squaring it and
reduces all terms with `ExactSum`. The exact reduction removes the rounding of
forming the prior minus the squared coordinates; it does not remove the
rounding of the coordinates themselves, which are length-\(n\) products
against the training basis. The variance error of this path is therefore
\(\gamma_n\) times the represented energy, bounded by the prior scale of the
query, and not the local \(\gamma_q\sigma_a^2\) of the bordered Cholesky
path above. A test that compares two stable evaluations should use that
bound and check that it is below the resolution it claims to resolve.

At an observed training row, the equivalent nonnegative identity is

\[
\sigma^2-\sigma^4[(K+\sigma^2I)^{-1}]_{jj}
=\sum_i u_{ji}^2\frac{\sigma^2s_i^2}{s_i^2+\sigma^2}
+\left(1-\sum_i u_{ji}^2\right)
\frac{\sigma^2\delta}{\delta+\sigma^2}.
\]

This form is used for both energy and derivative channels.

## Resolution floor

The old variance floor used \(n\varepsilon s_{\max}^2\), the error scale of
the cancelled dot-product form. The nonnegative/exact-reduction forms only
need one local spectral ulp,

\[
f=\frac{s_{\max}^2-\kappa s_{\min}^2}{\kappa-1},
\qquad \kappa=\varepsilon^{-1},
\]

and use \(\sigma_{\rm eff}^2=\max(\sigma^2,f)\). For a null complement,
\(f=\varepsilon s_{\max}^2/(1-\varepsilon)\). The floor is therefore
independent of the training observation count.

This local floor applies only to the cancellation-free variance operators.
Stable-basis inverse, posterior-mean, log-determinant, and leave-one-out
operators still form an observation-space eigenspace projector. Its
backward-error scale is \(n\varepsilon\), and an inverse can amplify that
projector residual by \(1/\sigma^2\), so those conditioning paths retain the
historical \(\gamma_n s_{\max}^2\) floor. Separating the two floors prevents
the variance from growing with \(n\) without weakening rank-deficient solves.
`StableBasisND::varianceFlooredNoise` returns the local floor and
`conditionFlooredNoise` the conditioning floor; the training-row identity
inverts the same matrix as the inverse diagonal and therefore keeps the
conditioning floor.
