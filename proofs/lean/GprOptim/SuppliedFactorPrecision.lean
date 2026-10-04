import Mathlib.Data.Matrix.Notation
import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic

set_option autoImplicit false

namespace SuppliedFactorPrecision

open Matrix

/-- A two-sided triangular inverse supplies the precision of its factor. -/
theorem supplied_inverse {n : Type*} [Fintype n] [DecidableEq n]
    (L W : Matrix n n ℝ) (hLW : L * W = 1) (hWL : W * L = 1) :
    (L * Lᵀ) * (Wᵀ * W) = 1 := by
  calc
    (L * Lᵀ) * (Wᵀ * W) = L * ((Lᵀ * Wᵀ) * W) := by
      simp only [Matrix.mul_assoc]
    _ = L * ((W * L)ᵀ * W) := by rw [Matrix.transpose_mul]
    _ = 1 := by rw [hWL]; simp [hLW]

/-- The precision quadratic form equals the whitened Gram matrix. -/
theorem precision_gram {n q : Type*} [Fintype n] [Fintype q]
    (W : Matrix n n ℝ) (K : Matrix n q ℝ) :
    Kᵀ * (Wᵀ * W) * K = (W * K)ᵀ * (W * K) := by
  simp [Matrix.transpose_mul, Matrix.mul_assoc]

def lowerA : Matrix (Fin 3) (Fin 3) ℚ :=
  !![2, 0, 0; 1, 2, 0; -1, 1/2, 4]
def lowerB : Matrix (Fin 3) (Fin 3) ℚ :=
  !![1, 0, 0; 2, 4, 0; 1/2, -1, 2]
def covarianceA : Matrix (Fin 3) (Fin 3) ℚ :=
  !![4, 2, -2; 2, 5, 0; -2, 0, 69/4]
def covarianceB : Matrix (Fin 3) (Fin 3) ℚ :=
  !![1, 2, 1/2; 2, 20, -3; 1/2, -3, 21/4]
def precisionA : Matrix (Fin 3) (Fin 3) ℚ :=
  !![345/1024, -69/512, 5/128; -69/512, 65/256, -1/64; 5/128, -1/64, 1/16]
def precisionB : Matrix (Fin 3) (Fin 3) ℚ :=
  !![3/2, -3/16, -1/4; -3/16, 5/64, 1/16; -1/4, 1/16, 1/4]

theorem first_factor_reconstructs : lowerA * lowerAᵀ = covarianceA := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [lowerA, covarianceA, Matrix.transpose, Matrix.mul_apply, Fin.sum_univ_three]

theorem second_factor_reconstructs : lowerB * lowerBᵀ = covarianceB := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [lowerB, covarianceB, Matrix.transpose, Matrix.mul_apply, Fin.sum_univ_three]

theorem first_precision_identity : covarianceA * precisionA = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [covarianceA, precisionA, Matrix.mul_apply, Matrix.one_apply, Fin.ext_iff, Fin.sum_univ_three]

theorem second_precision_identity : covarianceB * precisionB = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [covarianceB, precisionB, Matrix.mul_apply, Matrix.one_apply, Fin.ext_iff, Fin.sum_univ_three]

theorem covariances_do_not_commute :
    covarianceA * covarianceB ≠ covarianceB * covarianceA := by
  intro h
  have selected := congrArg (fun m : Matrix (Fin 3) (Fin 3) ℚ => m 0 1) h
  norm_num [covarianceA, covarianceB, Matrix.mul_apply, Fin.sum_univ_three] at selected

theorem first_solution : precisionA.mulVec ![-1, -1/2, 65/2] = ![1, -1/2, 2] := by
  funext i
  fin_cases i <;>
    norm_num [precisionA, Matrix.mulVec, dotProduct, Fin.sum_univ_three]

theorem second_solution : precisionB.mulVec ![1, -14, 25/2] = ![1, -1/2, 2] := by
  funext i
  fin_cases i <;>
    norm_num [precisionB, Matrix.mulVec, dotProduct, Fin.sum_univ_three]

theorem stale_precision_changes_solution :
    precisionB.mulVec ![-1, -1/2, 65/2] ≠ ![1, -1/2, 2] := by
  intro h
  have selected := congrFun h 0
  norm_num [precisionB, Matrix.mulVec, dotProduct, Fin.sum_univ_three] at selected

end SuppliedFactorPrecision
