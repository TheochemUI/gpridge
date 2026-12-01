import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Real.Basic

set_option autoImplicit false

open Matrix

namespace RectangularCovariance

variable {n p q : Type*} [Fintype n]

theorem right_precision_action (W P : Matrix n n ℝ)
    (A : Matrix n p ℝ) (B : Matrix n q ℝ) (hP : Wᵀ * W = P) :
    (W * A)ᵀ * (W * B) = Aᵀ * (P * B) := by
  calc
    (W * A)ᵀ * (W * B) = Aᵀ * ((Wᵀ * W) * B) := by
      simp only [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = Aᵀ * (P * B) := by rw [hP]

theorem left_precision_action (P : Matrix n n ℝ)
    (A : Matrix n p ℝ) (B : Matrix n q ℝ) (hP : Pᵀ = P) :
    Aᵀ * (P * B) = (P * A)ᵀ * B := by
  simp only [Matrix.transpose_mul, hP, Matrix.mul_assoc]

end RectangularCovariance
