/-
  Conditional gradient errors, scalar linear decay and barrier energy errors.

  These statements assume a surrogate critical point or an explicit scalar
  exponential solution. They do not establish convergence of a dimer iteration,
  a changing GP surrogate, or a molecular saddle search.
-/

import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic

open Real

noncomputable section

/-- Key lemma: if mu' vanishes at x_sn and |V' - mu'| < eps, then |V'(x_sn)| < eps. -/
theorem gradient_error_at_surrogate_critical_point
    {V' mu' : ℝ → ℝ} {x_sn eps : ℝ}
    (hmu : mu' x_sn = 0)
    (happrox : ∀ x, |V' x - mu' x| < eps) :
    |V' x_sn| < eps := by
  have h := happrox x_sn
  rw [hmu, sub_zero] at h
  exact h

/-- Linearized climbing image solution. -/
def ci_solution (u0 lambda t : ℝ) : ℝ := u0 * rexp (lambda * t)

/-- CI solution magnitude is monotonically bounded when lambda < 0. -/
theorem ci_decay {u0 lambda : ℝ} (hlam : lambda < 0) (t : ℝ) (ht : 0 ≤ t) :
    |ci_solution u0 lambda t| ≤ |u0| := by
  unfold ci_solution
  rw [abs_mul, abs_of_pos (exp_pos _)]
  have hexp : rexp (lambda * t) ≤ 1 := by
    rw [← exp_zero]
    exact exp_le_exp.mpr (by nlinarith)
  nlinarith [abs_nonneg u0]

/-- Barrier energy error bounded by sum of pointwise errors (triangle ineq). -/
theorem barrier_energy_error
    {V mu : ℝ → ℝ} {x_s x_min eps_s eps_m : ℝ}
    (hs : |V x_s - mu x_s| < eps_s)
    (hm : |V x_min - mu x_min| < eps_m) :
    |(V x_s - V x_min) - (mu x_s - mu x_min)| < eps_s + eps_m := by
  have h : (V x_s - V x_min) - (mu x_s - mu x_min) =
           (V x_s - mu x_s) - (V x_min - mu x_min) := by ring
  rw [h]
  have htri := abs_sub (V x_s - mu x_s) (V x_min - mu x_min)
  linarith

end
