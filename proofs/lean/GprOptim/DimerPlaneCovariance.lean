import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic

/-! Exact identities used by `Dimer::rotateWithHessian` in
`gpr/dimer/Dimer.cpp` and `subtractStableBasisProjectedCrossCovariance` in
`gpr/ml/gp/Variance.cpp`. The plane bound assumes an orthonormal eigenbasis
and ordered eigenvalues. These theorems do not certify a floating point
implementation, an eigensolver, or global search convergence. -/

namespace GprOptim.DimerPlaneCovariance

noncomputable section

open Matrix BigOperators

variable {n r q m : Type*}
variable [Fintype n] [Fintype r] [Fintype q] [Fintype m]

def dot (s h : n → ℝ) : ℝ := ∑ i, s i * h i

/-- A unit seed's Rayleigh residual is orthogonal to the seed. -/
theorem tangent_orthogonal (s h : n → ℝ) (unit : dot s s = 1) :
    dot s (fun i => h i - dot s h * s i) = 0 := by
  calc
    dot s (fun i => h i - dot s h * s i) = dot s h - dot s h * dot s s := by
      unfold dot
      simp only [mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = 0 := by rw [unit]; ring

def planeForm (a b c x y : ℝ) : ℝ := a * x ^ 2 + 2 * b * x * y + c * y ^ 2

/-- The rotated eigenbasis diagonalizes the Rayleigh quotient in its plane. -/
theorem plane_diagonalization (low high co si x y : ℝ) :
    planeForm (low * co ^ 2 + high * si ^ 2) ((low - high) * co * si)
      (low * si ^ 2 + high * co ^ 2) x y =
      low * (co * x + si * y) ^ 2 + high * (-si * x + co * y) ^ 2 := by
  unfold planeForm
  ring

/-- The lower Ritz vector minimizes curvature among unit vectors in the
plane, assuming the supplied eigenbasis is orthonormal and correctly ordered. -/
theorem lower_ritz_bound (low high co si x y : ℝ) (ordered : low ≤ high)
    (basis_unit : co ^ 2 + si ^ 2 = 1) (vector_unit : x ^ 2 + y ^ 2 = 1) :
    low ≤ planeForm (low * co ^ 2 + high * si ^ 2) ((low - high) * co * si)
      (low * si ^ 2 + high * co ^ 2) x y := by
  have gap :
      planeForm (low * co ^ 2 + high * si ^ 2) ((low - high) * co * si)
        (low * si ^ 2 + high * co ^ 2) x y -
        low * (co ^ 2 + si ^ 2) * (x ^ 2 + y ^ 2) =
        (high - low) * (-si * x + co * y) ^ 2 := by
    unfold planeForm
    ring
  rw [basis_unit, vector_unit] at gap
  have nonnegative := mul_nonneg (sub_nonneg.mpr ordered)
    (sq_nonneg (-si * x + co * y))
  nlinarith

/-- A finite endpoint of a cubic potential differs from the Hessian's
linear gradient model by its quadratic gradient term. -/
theorem endpoint_cubic_correction (h beta : ℝ) :
    (-2 * h + 3 * beta * h ^ 2) - (-2 * h) = 3 * beta * h ^ 2 := by
  ring

/-- Centering a query column commutes with the fixed projection. -/
theorem projection_contrast (P : Matrix r n ℝ) (K0 K1 : Matrix n q ℝ) :
    P * K0 + P * (K1 - K0) = P * K1 := by
  rw [Matrix.mul_sub]
  abel

def residual (P : Matrix r n ℝ) (Q : Matrix n r ℝ) (K : Matrix n q ℝ) :=
  K - Q * (P * K)

/-- Complement residuals preserve contrasts without an orthogonality
assumption on the computed projection factors. -/
theorem residual_contrast (P : Matrix r n ℝ) (Q : Matrix n r ℝ)
    (K0 K1 : Matrix n q ℝ) :
    residual P Q K0 + residual P Q (K1 - K0) = residual P Q K1 := by
  simp only [residual, Matrix.mul_sub]
  abel

/-- Every linear functional retains the cross-point and cross-channel
terms of the range and complement covariance, in arbitrary finite dimensions. -/
theorem covariance_congruence (C : Matrix q q ℝ) (Z : Matrix r q ℝ)
    (D : Matrix r r ℝ) (R : Matrix n q ℝ) (E : Matrix n n ℝ)
    (T : Matrix q m ℝ) :
    Tᵀ * (C - Zᵀ * D * Z - Rᵀ * E * R) * T =
      Tᵀ * C * T - (Z * T)ᵀ * D * (Z * T) - (R * T)ᵀ * E * (R * T) := by
  simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.transpose_mul, Matrix.mul_assoc]

/-- A signed contrast cancels a shared base and its shared rounding error. -/
theorem shared_projection_error_cancels (base contrast error : ℝ) :
    (base + error + contrast) - (base + error) = contrast := by
  ring

/-- A projection error contributes a linear term in the retained weighted
square, regardless of orthogonality of the complement residual. -/
theorem retained_projection_error (d z e : r → ℝ) :
    (∑ i, d i * (z i + e i) ^ 2) - (∑ i, d i * z i ^ 2) =
      ∑ i, d i * (2 * z i * e i + e i ^ 2) := by
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- The complement receives the projected range error and its own
arithmetic error. The identity does not assume an exact stored basis. -/
theorem complement_projection_error (res projected_error arithmetic_error : n → ℝ) :
    (∑ i, (res i - projected_error i + arithmetic_error i) ^ 2) -
        (∑ i, res i ^ 2) =
      ∑ i, (-2 * res i * projected_error i + projected_error i ^ 2 +
        2 * (res i - projected_error i) * arithmetic_error i + arithmetic_error i ^ 2) := by
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

end
end GprOptim.DimerPlaneCovariance
