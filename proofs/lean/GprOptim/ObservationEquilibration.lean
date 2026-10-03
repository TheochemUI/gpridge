import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic

open Matrix

noncomputable section

namespace ObservationEquilibration

variable {n q r : Type*} [Fintype n] [DecidableEq n]

/-- An invertible observation transform is undone on every observation column. -/
theorem undo_rows (W V : Matrix n n ℝ) (B : Matrix n q ℝ)
    (hVW : V * W = 1) : V * (W * B) = B := by
  rw [← Matrix.mul_assoc, hVW, Matrix.one_mul]

/-- Congruent precision transport preserves posterior means and covariance
reductions. Taking B = Y gives the likelihood quadratic form. -/
theorem posterior_invariant (W V Q : Matrix n n ℝ)
    (B : Matrix n q ℝ) (Y : Matrix n r ℝ) (hVW : V * W = 1) :
    (W * B)ᵀ * (Vᵀ * Q * V) * (W * Y) = Bᵀ * Q * Y := by
  calc
    (W * B)ᵀ * (Vᵀ * Q * V) * (W * Y) =
        (V * (W * B))ᵀ * Q * (V * (W * Y)) := by
          simp only [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = Bᵀ * Q * Y := by rw [undo_rows W V B hVW, undo_rows W V Y hVW]

/-- The transported precision is a left inverse of the transported covariance.
No choice of row units changes the exact linear system being solved. -/
theorem precision_left_inverse (W V C Q : Matrix n n ℝ)
    (hVW : V * W = 1) (hWV : W * V = 1) (hQC : Q * C = 1) :
    (Vᵀ * Q * V) * (W * C * Wᵀ) = 1 := by
  calc
    (Vᵀ * Q * V) * (W * C * Wᵀ) =
        Vᵀ * Q * (V * W) * C * Wᵀ := by simp only [Matrix.mul_assoc]
    _ = Vᵀ * (Q * C) * Wᵀ := by rw [hVW]; simp only [Matrix.mul_one, Matrix.mul_assoc]
    _ = (W * V)ᵀ := by rw [hQC]; simp only [Matrix.mul_one, Matrix.transpose_mul]
    _ = 1 := by rw [hWV, Matrix.transpose_one]

/-- The determinant Jacobian is necessary when reporting the physical Gaussian
likelihood, including when the row transform depends on model parameters. -/
theorem determinant_transport (W C : Matrix n n ℝ) :
    (W * C * Wᵀ).det = W.det ^ 2 * C.det := by
  simp only [Matrix.det_mul, Matrix.det_transpose]
  ring

/-- Undoing row units on a Cholesky factor returns a factor of the physical
covariance, so callers can retain their physical triangular solves. -/
theorem physical_factor (W V C L : Matrix n n ℝ) (hVW : V * W = 1)
    (hL : L * Lᵀ = W * C * Wᵀ) :
    (V * L) * (V * L)ᵀ = C := by
  calc
    (V * L) * (V * L)ᵀ = V * (L * Lᵀ) * Vᵀ := by
      simp only [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = (V * W) * C * (V * W)ᵀ := by
      rw [hL]
      simp only [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = C := by rw [hVW]; simp

omit [DecidableEq n] in
/-- Selecting an adjoint row block before multiplication preserves the
same rows of the dense transported likelihood weight. -/
theorem adjoint_rows {m : Type*} [Fintype q]
    (S : Matrix m n ℝ) (B : Matrix n q ℝ) (Q : Matrix q q ℝ) :
    S * (B * Q * Bᵀ) = ((S * B) * Q) * Bᵀ := by
  simp only [Matrix.mul_assoc]

/-- A smooth energy whose amplitude is arbitrarily small. -/
def ripple (eps x : ℝ) : ℝ := eps * Real.sin (x / eps ^ 2)

theorem ripple_amplitude (eps x : ℝ) (heps : 0 < eps) :
    |ripple eps x| ≤ eps := by
  unfold ripple
  rw [abs_mul, abs_of_pos heps]
  nlinarith [Real.abs_sin_le_one (x / eps ^ 2)]

/-- Its force at zero has magnitude 1/eps, despite the small energy amplitude. -/
theorem ripple_derivative_zero (eps : ℝ) (heps : 0 < eps) :
    HasDerivAt (ripple eps) (1 / eps) 0 := by
  have h := (((hasDerivAt_id (0 : ℝ)).div_const (eps ^ 2)).sin).const_mul eps
  convert h using 1
  simp [ripple]
  field_simp
  ring

/-- A constant energy offset provides no force information. -/
theorem energy_offset_derivative (f : ℝ → ℝ) (g x offset : ℝ)
    (h : HasDerivAt f g x) : HasDerivAt (fun z => f z + offset) g x := by
  simpa using h.add_const offset

/-- One nonzero force component has squared RMS A²/d, independently of its peak.
An RMS threshold alone admits a peak that grows with the number of components. -/
theorem single_component_mean_square {d : ℕ} (i : Fin d) (A : ℝ) :
    (∑ j : Fin d, (if j = i then A else 0) ^ 2) / (d : ℝ) = A ^ 2 / d := by
  simp

end ObservationEquilibration

end
