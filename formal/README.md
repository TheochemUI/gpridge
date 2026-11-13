# Machine-checked facts behind gpridge

Lean 4 + Mathlib (`formal/lean`, toolchain v4.35.0) and Rocq 8.18 + Flocq
(`formal/rocq`). Every theorem below builds with no `sorry` or `admit`.
Open items are stated as open; they are not present as unfinished proofs.

## Proved

| Theorem | Statement | C++ it backs |
| --- | --- | --- |
| `expDot_quadratic_nonneg`, `seGram_posSemidef` | For `variance ≥ 0`, the Gram of `variance * exp(-‖x-y‖²/2)` on any finite set in `ℝ^d` is positive semidefinite. The distance is the scaled squared distance used by `gpr::bo::SquaredExponential`. | `gpr::bo::SquaredExponential`, `StationaryKernel::covariance` |
| `pullback_se_quadratic_nonneg` | The same kernel pulled back along any map `φ` stays positive semidefinite. `InverseDistanceDescriptor` is such a map on configurations with positive pair distances: `φ(x)_pair = 1/‖x_i - x_j‖`. | `InverseDistanceDescriptor::compute`, `Sexpat::covarianceBlock` |
| `centralCurvature_error` | If `‖φ'''‖ ≤ M` on `[-h, h]`, then `|(φ(h)-φ(-h))/(2h) - φ'(0)| ≤ M h²/6`. | Measured dimer columns `(G(x+hd)-G(x-hd))/(2h)` in `AtomicDimer`, and `probePairRitz` / `refineWeakModes` |
| `forwardCurvature_expansion` | The one-sided quotient `(φ(h)-φ(0))/h` equals `φ'(0) + φ''(0) h/2` up to an error `≤ M h²/6`. | `Dimer::calculateCurvature`, `AtomicDimer::calculateCurvature` |
| `forwardCurvature_not_controlled_by_third_derivative` | `φ(t)=t²/2` has vanishing third derivative and forward error `h/2`. A third-derivative bound does not make the forward quotient `O(h²)`. | same forward curvature |
| `forwardRichardson_error` | `\|2 c(h) - c(2h) - φ'(0)\| ≤ M h²` on `[0, 2h]`. | `richardsonForwardExtrapolate` |
| `weyl_largest` | For symmetric operators, the largest eigenvalues differ by at most the operator norm of the perturbation. The quadratic forms differ by at most that norm (`op_quad`). | Eigenvalue gaps used by `analyzeMeasuredCurvature` and `StencilIndex` |
| `rankOneUpdate_factor`, `cholesky_unique` | If `L` is lower triangular with positive diagonal, the Givens column loop in `rank_one_update_lower` returns the unique positive-diagonal lower factor of `L Lᵀ + u uᵀ`. Each column uses `r = hypot(Lⱼⱼ, uⱼ)`, `c = Lⱼⱼ/r`, `s = uⱼ/r`, then `Lᵢⱼ ← c Lᵢⱼ + s uᵢ` and `uᵢ ← -s Lᵢⱼ + c uᵢ`. A zero spike leaves `L` unchanged, which is the fast path `vector.isZero`. The routine adds `u uᵀ` only. | `gpr::linalg::rank_one_update_lower` |
| `central_diff_total_error` | In an FLT format, with `2h` representable and the subtraction and quotient in the normal range, the computed `(yp-ym)/(2h)` is within `M h²/6 + ε/h + (\|φ'(0)\| + M h²/6 + ε/h)(2u+u²)` of `φ'(0)`, where `ε` is the oracle noise and `u` is the unit roundoff. The truncation hypothesis is `centralCurvature_error`. | `probePairRitz`, `refineWeakModes`, Cartesian oracle stencil |

## Open

* **Derivative-augmented Gram** (values together with gradients) for the squared exponential, and the same Gram for Matérn `ν = 3/2` and `ν = 5/2`. The value Gram and an arbitrary pullback are proved. The jet Gram, the Matérn scale mixture, and half-integer `ν > 5/2` are not.
* **Weyl for every ordered eigenvalue**, and the Morse-index corollary that a gap around zero on all of them certifies the index. The largest-eigenvalue case and the quadratic-form bound are proved.

## Code bug

`curvatureResolvedByStencil` treated `|measured| > |even residual| / h` as a sign certificate for one central difference. The even residual is the second-derivative term. It does not bound the third-derivative truncation `M h²/6`.

Counterexample, now a regression test: `φ(t) = t - 100 t³` at `h = 0.2` has even residual 0 and central quotient `-3`, while `φ'(0) = +1`. `|φ'''| = 600`, so the error bound is 4 and `|-3|` does not clear it.

`curvatureResolvedByThirdDerivative(measured, third, step)` requires `|measured| > third * step² / 6`. The transverse sign check in `AtomicDimer` no longer skips Richardson refinement on the even residual.
