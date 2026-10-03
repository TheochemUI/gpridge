/-
  Two identities of the band Riemannian trust-region step (rgsaddle rtr.rs):
  the trapezoid actual decrease is exact on quadratics, and the boundary
  root of the truncated CG lands on the trust sphere.
  Companion of scripts/derive_rtr_trapezoid_decrease.py.
-/

import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Data.Matrix.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

open Matrix

namespace GprOptim

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Quadratic model `g·x + (1/2) x·Hx`. -/
noncomputable def quadModel (g : n → ℝ) (H : Matrix n n ℝ) (x : n → ℝ) : ℝ :=
  g ⬝ᵥ x + (1 / 2) * (x ⬝ᵥ H.mulVec x)

/-- Its gradient for symmetric `H`. -/
def quadGrad (g : n → ℝ) (H : Matrix n n ℝ) (x : n → ℝ) : n → ℝ :=
  g + H.mulVec x

/-- The trapezoid line integral of the gradient along the step equals the
exact decrease of the quadratic model: the reduction ratio measured this
way is the true ratio whenever the field is conservative. -/
theorem trapezoid_decrease_exact (g : n → ℝ) (H : Matrix n n ℝ)
    (hH : H.transpose = H) (x eta : n → ℝ) :
    quadModel g H x - quadModel g H (x + eta)
      = -(1 / 2) * ((quadGrad g H x + quadGrad g H (x + eta)) ⬝ᵥ eta) := by
  unfold quadModel quadGrad
  have hsym : ∀ a b : n → ℝ, a ⬝ᵥ H.mulVec b = b ⬝ᵥ H.mulVec a := by
    intro a b
    rw [dotProduct_mulVec, ← mulVec_transpose, hH, dotProduct_comm]
  simp only [mulVec_add, dotProduct_add, add_dotProduct]
  rw [dotProduct_comm (H.mulVec x) eta, dotProduct_comm (H.mulVec eta) eta, hsym x eta]
  ring

/-- Boundary root of the truncated CG: with `ee = |η|²`, `ed = η·δ`,
`dd = |δ|² > 0` and `r` the radius, `τ = (-ed + √disc)/dd` puts `η + τδ`
on the trust sphere. -/
theorem boundary_root_on_sphere (ee ed dd r : ℝ) (hdd : 0 < dd)
    (hdisc : 0 ≤ ed ^ 2 - dd * (ee - r ^ 2)) :
    let tau := (-ed + Real.sqrt (ed ^ 2 - dd * (ee - r ^ 2))) / dd
    ee + 2 * tau * ed + tau ^ 2 * dd = r ^ 2 := by
  intro tau
  have hs := Real.sq_sqrt hdisc
  have hdd' : dd ≠ 0 := ne_of_gt hdd
  simp only [tau]
  field_simp
  nlinarith [hs]

end GprOptim
