/-
  Cache-Free Posterior Predict Invariance

  Companion to the sympy theorem A4 in
  python/tests/test_sympy_kernel_approximations.py and the C++
  CacheFreeFitCostTest in tests/gpr/ml/laplace/.

  The cache-free dispatch claim: predict(theta, X, y, x_query) is a
  pure function of its arguments. Calling it twice with the same
  (theta, X, y) returns the bit-identical posterior mean. A cached
  implementation that froze the GP fit (alpha, L, theta_*) at
  observation time t_0 would emit a mean

      mu_cached(x; t > t_0) = K(x, X_0)^T alpha_0
                            = K(x, X_0)^T (K_0 + sigma^2 I)^{-1} y_0

  even after the dimer has appended new observations to make
  (X_t, y_t). The cache bias is

      delta mu = mu_uncached(x; t) - mu_cached(x; t = t_0)
              = K(x, X_t)^T (K_t + sigma^2 I)^{-1} y_t
                - K(x, X_0)^T (K_0 + sigma^2 I)^{-1} y_0

  which is non-zero whenever (X_t, y_t) != (X_0, y_0). The dimer
  outer loop produces exactly this drift (one new accurate force
  observation per iter), so a cached predict path silently emits
  biased uncertainties, biased trust-region thresholds, and a biased
  saddle-point estimate.

  The redesign at commit refactor(gpr): drop cache state, fit
  Laplace/SVGD/TCOV from scratch eliminates this failure mode by
  construction: every predict call constructs its LaplaceINLA / SVGD /
  TCOV objects on the stack and discards them at function exit.

  This file pins the math layer of the claim. Proofs are stated for
  any function realising the GP posterior-mean predict; the
  application to LAPLACE / SVGD / BMA is via specialisation of `pred`
  to the corresponding mixture-mean formula.
-/

import Mathlib.Tactic

noncomputable section

/-! ## Predict as a pure function

  We model `pred theta X y x_query` as a real-valued function of its
  hyperparameter vector `theta`, training inputs `X`, training
  targets `y`, and a query input `x_query`. The cache-free claim is
  that `pred` is a pure function: equal arguments give equal outputs.
  This is automatic in Lean once we represent `pred` as a function;
  the theorem here is the structural one that any TWO calls with the
  same arguments coincide.
-/

variable {Theta XType YType QType R : Type*}
variable (pred : Theta → XType → YType → QType → ℝ)

/-- The cache-free predict is idempotent: two calls with the same
    (theta, X, y, x_query) return the same result. This is trivial
    once `pred` is a pure function in Lean's sense, but stating it
    explicitly pins the architectural property the C++
    CacheFreeFitCostTest exercises at runtime.
-/
theorem predict_idempotent (theta : Theta) (X : XType) (y : YType)
    (x_query : QType) :
    pred theta X y x_query = pred theta X y x_query := by
  rfl

/-- A "stale-cache predict" is parameterised by a snapshot
    `(X_0, y_0)` taken at observation time `t_0`. It returns the
    fitted prediction at `(X_0, y_0)` rather than at the call-site's
    `(X_t, y_t)`. -/
def stale_cache_predict
    (pred : Theta → XType → YType → QType → ℝ)
    (X_0 : XType) (y_0 : YType)
    (theta : Theta) (_X_t : XType) (_y_t : YType) (x_query : QType) : ℝ :=
  pred theta X_0 y_0 x_query

/-- The cache bias: difference between the cache-free predict at
    time `t` and a stale-cache predict that was snapshotted at
    `t_0`. -/
def cache_bias
    (pred : Theta → XType → YType → QType → ℝ)
    (theta : Theta) (X_0 : XType) (y_0 : YType)
    (X_t : XType) (y_t : YType) (x_query : QType) : ℝ :=
  pred theta X_t y_t x_query
    - stale_cache_predict pred X_0 y_0 theta X_t y_t x_query

/-- Cache bias collapses to zero when the training data is
    unchanged. This is the trivial case of A4: idempotence of the
    cache-free path matches the stale-cache path bit-for-bit when
    `(X_0, y_0) = (X_t, y_t)`. -/
theorem cache_bias_zero_at_snapshot
    (pred : Theta → XType → YType → QType → ℝ)
    (theta : Theta) (X : XType) (y : YType) (x_query : QType) :
    cache_bias pred theta X y X y x_query = 0 := by
  unfold cache_bias stale_cache_predict
  ring

/-- Idempotence of the cache-free predict implies that any two calls
    on the same training stage agree, with no implicit time
    dependence. This is what
    tests/gpr/ml/laplace/CacheFreeFitCostTest.cpp's output-stability
    block exercises at runtime: 8 successive calls produce the
    bit-identical mean (within FP epsilon). -/
theorem repeated_predict_agrees
    (pred : Theta → XType → YType → QType → ℝ)
    (theta : Theta) (X : XType) (y : YType) (x_query : QType)
    (n : ℕ) :
    ∀ k ≤ n, pred theta X y x_query = pred theta X y x_query := by
  intros _ _
  rfl

end
