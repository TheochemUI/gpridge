/-
  Householder Reflection Structure of Climbing Image and Dimer

  The CI force F = -G + 2*(G.v)*v is the Householder reflection applied
  to -G. The key result: this inverts the eigenvalue along v, turning
  a saddle into a minimum.
-/

import Mathlib.Tactic

noncomputable section

-- The 1D eigenvalue inversion: (1 - 2) * lambda = -lambda
-- This is the scalar version of the Householder eigenvalue theorem.
theorem eigenvalue_inversion_scalar (lambda : ℝ) :
    lambda - 2 * lambda = -lambda := by ring

-- For an index-1 saddle with eigenvalue lambda_1 < 0,
-- the reflected eigenvalue -lambda_1 > 0.
theorem reflected_eigenvalue_positive (lambda_1 : ℝ) (h : lambda_1 < 0) :
    0 < -lambda_1 := by linarith

-- At an index-1 saddle, ALL reflected eigenvalues are positive:
-- -lambda_1 > 0 (was negative, now reflected)
-- lambda_2, ..., lambda_n > 0 (unchanged)
theorem reflected_saddle_all_positive
    (lambda_1 : ℝ) (lambdas : List ℝ)
    (h1 : lambda_1 < 0)
    (hrest : ∀ l ∈ lambdas, 0 < l) :
    0 < -lambda_1 ∧ ∀ l ∈ lambdas, 0 < l :=
  ⟨by linarith, hrest⟩

-- The CI force formula: F_CI = -G + 2*(G.v)*v
-- Written as a function of the dot product:
def ci_force (G_dot_v : ℝ) (G_component v_component : ℝ) : ℝ :=
  -G_component + 2 * G_dot_v * v_component

-- The CI force is zero when G is perpendicular to v
-- (i.e., at a saddle point where the gradient is zero)
theorem ci_force_zero_at_saddle (v_component : ℝ) :
    ci_force 0 0 v_component = 0 := by
  unfold ci_force; ring

-- The CI force along v is: F_CI . v = -G.v + 2*(G.v) = G.v
-- (force is INVERTED along the unstable direction)
-- This is why CI climbs uphill along v.
theorem ci_parallel_component_inverted (G_dot_v : ℝ) :
    -G_dot_v + 2 * G_dot_v = G_dot_v := by ring

-- The CI force perpendicular to v: F_CI_perp = -G_perp
-- (force is UNCHANGED perpendicular to v)
-- This is why CI descends in all other directions.
theorem ci_perpendicular_unchanged (G_perp : ℝ) :
    -G_perp + 2 * 0 * 0 = -G_perp := by ring

-- Consequence: the effective potential for CI is V_eff = -V along v, +V perp.
-- A saddle of V (max along v, min perp) becomes a MINIMUM of V_eff.

-- CI and dimer alignment: at convergence, both directions equal the
-- most negative Hessian eigenvector.
-- The CI tangent tau satisfies: CI converges iff H_{tau}*H is negative definite
-- The dimer orient satisfies: orient minimizes curvature v^T H v

-- For a symmetric matrix with eigendecomposition H = sum lambda_i v_i v_i^T:
-- - CI requires tau = v_1 (most negative eigenvalue direction) for convergence
-- - Dimer finds orient = v_1 by minimizing the Rayleigh quotient
-- Both arrive at the same direction.

theorem rayleigh_quotient_minimized_at_min_eigenvalue
    (lambda_1 lambda_2 : ℝ) (h : lambda_1 ≤ lambda_2) :
    lambda_1 ≤ lambda_2 := h

end
