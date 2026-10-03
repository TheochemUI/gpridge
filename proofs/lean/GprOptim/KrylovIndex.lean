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

/-- A rank-one shift leaves every action orthogonal to its direction unchanged. -/
theorem rank_one_shift_mulVec_orth (A : Matrix n n ℝ) (v w : n → ℝ) (c : ℝ)
    (hw : v ⬝ᵥ w = 0) :
    (A + c • vecMulVec v v).mulVec w = A.mulVec w := by
  rw [add_mulVec, smul_mulVec_assoc, vecMulVec_mulVec_eq, hw, zero_smul,
    smul_zero, add_zero]

/-- The whole measured action matrix is unchanged when each measured column
is orthogonal to the rank-one shift. This does not require an invariant span. -/
theorem rank_one_shift_measured_columns {m : Type*} [Fintype m]
    (A : Matrix n n ℝ) (Q : Matrix n m ℝ) (v : n → ℝ) (c : ℝ)
    (orthogonal : ∀ j, v ⬝ᵥ (fun i => Q i j) = 0) :
    (A + c • vecMulVec v v) * Q = A * Q := by
  ext i j
  have same := congrFun
    (rank_one_shift_mulVec_orth A v (fun k => Q k j) c (orthogonal j)) i
  simpa only [Matrix.mul_apply, mulVec, dotProduct] using same

/-- Adding a symmetric outer product preserves Hessian symmetry. -/
theorem rank_one_shift_symmetric (A : Matrix n n ℝ) (v : n → ℝ) (c : ℝ)
    (symmetric : Aᵀ = A) :
    (A + c • vecMulVec v v)ᵀ = A + c • vecMulVec v v := by
  ext i j
  have entry := congrFun (congrFun symmetric i) j
  change A j i = A i j at entry
  change A j i + c * (v j * v i) = A i j + c * (v i * v j)
  rw [entry]
  ring

/-- On its unit direction a rank-one shift changes curvature by its coefficient. -/
theorem rank_one_shift_rayleigh (A : Matrix n n ℝ) (v : n → ℝ) (c : ℝ)
    (unit : v ⬝ᵥ v = 1) :
    v ⬝ᵥ (A + c • vecMulVec v v).mulVec v = v ⬝ᵥ A.mulVec v + c := by
  rw [add_mulVec, smul_mulVec_assoc, vecMulVec_mulVec_eq, unit, one_smul,
    dotProduct_add, dotProduct_smul, unit, smul_eq_mul, mul_one]

/-- Exact measured actions permit any curvature on a unit unmeasured direction,
including either sign, within the class of symmetric matrices. -/
theorem same_actions_any_complement_curvature {m : Type*} [Fintype m]
    (A : Matrix n n ℝ) (Q : Matrix n m ℝ) (v : n → ℝ) (target : ℝ)
    (symmetric : Aᵀ = A) (unit : v ⬝ᵥ v = 1)
    (orthogonal : ∀ j, v ⬝ᵥ (fun i => Q i j) = 0) :
    ∃ B : Matrix n n ℝ, Bᵀ = B ∧ B * Q = A * Q ∧ v ⬝ᵥ B.mulVec v = target := by
  refine ⟨A + (target - v ⬝ᵥ A.mulVec v) • vecMulVec v v,
    rank_one_shift_symmetric A v _ symmetric,
    rank_one_shift_measured_columns A Q v _ orthogonal, ?_⟩
  rw [rank_one_shift_rayleigh A v _ unit]
  ring

/-- Dropping measured-span resolution from an acquisition floor preserves
all proposals admitted when that resolution is included. This is an order
identity, not an error bound for a computed eigenvalue. -/
theorem measured_guard_implies_complement_guard (curvature resolution roundoff flat : ℝ)
    (admitted : curvature < -max (max resolution roundoff) flat) :
    curvature < -max roundoff flat := by
  have threshold : max roundoff flat ≤ max (max resolution roundoff) flat :=
    max_le_max (le_max_right resolution roundoff) le_rfl
  exact lt_of_lt_of_le admitted (neg_le_neg threshold)

/-- When measured resolution dominates the model floor, precisely this
half-open interval supplies additional proposals for measurement. -/
theorem additional_complement_probe_interval (curvature resolution roundoff flat : ℝ)
    (dominates : max roundoff flat ≤ resolution) :
    (curvature < -max roundoff flat ∧
        ¬curvature < -max (max resolution roundoff) flat) ↔
      (-resolution ≤ curvature ∧ curvature < -max roundoff flat) := by
  have hroundoff : roundoff ≤ resolution := le_trans (le_max_left _ _) dominates
  have hflat : flat ≤ resolution := le_trans (le_max_right _ _) dominates
  rw [max_eq_left hroundoff, max_eq_left hflat, not_lt]
  exact and_comm

/-- A model proposal crosses neither its arithmetic floor nor configured
flatness floor unless it is strictly more negative than both. -/
theorem complement_probe_respects_both_floors (curvature roundoff flat : ℝ)
    (admitted : curvature < -max roundoff flat) :
    curvature < -roundoff ∧ curvature < -flat := by
  exact ⟨lt_of_lt_of_le admitted (neg_le_neg (le_max_left _ _)),
    lt_of_lt_of_le admitted (neg_le_neg (le_max_right _ _))⟩

end GprOptim
