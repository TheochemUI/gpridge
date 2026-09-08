/-
  The climbing-image index certificate: a Ritz value bounds the lowest
  eigenvalue from above, and no proper subspace can bound the second
  eigenvalue from below, because a symmetric matrix can be altered outside
  the subspace without changing anything the subspace sees.
  Companion of scripts/derive_krylov_index_certificate.py.
-/

import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic

open Matrix

namespace GprOptim

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- Rayleigh–Ritz upper bound: if `lam` is a lower bound of the Rayleigh
quotient over all unit vectors, it is a lower bound over the unit vectors of
any subspace, so the lowest Ritz value of any Krylov space is at least the
lowest eigenvalue; a negative Ritz value therefore proves a negative
eigenvalue. -/
theorem ritz_ge_lambda_min (A : Matrix n n ℝ) (lam : ℝ)
    (hlow : ∀ x : n → ℝ, x ⬝ᵥ x = 1 → lam ≤ x ⬝ᵥ A.mulVec x)
    (y : n → ℝ) (hy : y ⬝ᵥ y = 1) : lam ≤ y ⬝ᵥ A.mulVec y :=
  hlow y hy

/-- The altered matrix: `A` minus a rank-one term along the unit vector `v`
that sets the Rayleigh quotient at `v` to `-c`. -/
def hidden (A : Matrix n n ℝ) (v : n → ℝ) (c : ℝ) : Matrix n n ℝ :=
  A - (v ⬝ᵥ A.mulVec v + c) • vecMulVec v v

/-- A rank-one matrix applied to a vector: `(v uᵀ) w = (u ⬝ᵥ w) v`. -/
theorem vecMulVec_mulVec_eq (v u w : n → ℝ) :
    (vecMulVec v u).mulVec w = (u ⬝ᵥ w) • v := by
  funext i
  simp only [mulVec, dotProduct, vecMulVec_apply, Pi.smul_apply, smul_eq_mul]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl (fun j _ => by ring)

/-- The alteration is invisible on every vector orthogonal to `v`: the
Krylov space built from such vectors sees `A` and `hidden A v c` alike. -/
theorem hidden_mulVec_orth (A : Matrix n n ℝ) (v w : n → ℝ) (c : ℝ)
    (hw : v ⬝ᵥ w = 0) : (hidden A v c).mulVec w = A.mulVec w := by
  unfold hidden
  rw [sub_mulVec, smul_mulVec_assoc, vecMulVec_mulVec_eq, hw, zero_smul, smul_zero, sub_zero]

/-- Along `v` the altered matrix has Rayleigh quotient `-c`: negative for
any `c > 0`, so its lowest eigenvalue is negative while everything the
subspace orthogonal to `v` measured is unchanged. -/
theorem hidden_rayleigh (A : Matrix n n ℝ) (v : n → ℝ) (c : ℝ) (hv : v ⬝ᵥ v = 1) :
    v ⬝ᵥ (hidden A v c).mulVec v = -c := by
  unfold hidden
  rw [sub_mulVec, smul_mulVec_assoc, vecMulVec_mulVec_eq, hv, one_smul, dotProduct_sub,
    dotProduct_smul, hv, smul_eq_mul, mul_one]
  ring

end GprOptim
