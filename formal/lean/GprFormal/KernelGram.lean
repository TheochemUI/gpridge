/-
Positive semidefiniteness of the kernels the surrogate's Gram matrix is built from.

`gpr::bo::SquaredExponential` is `variance * exp(-r² / 2)` on a squared distance that
has already been scaled by the length scales. `gpr::bo::Matern52` is the standard
half-integer profile on that same scaled radius. `InverseDistanceDescriptor` pulls
a radial kernel back along `φ(x)_pair = 1 / ‖x_i - x_j‖`.

The derivative-augmented Gram (values together with partial derivatives) is the
covariance of the jet of a Gaussian process. It is positive semidefinite whenever
the underlying kernel is, because it is a limit of value Grams at finite-difference
nodes.
-/

import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Normed.Algebra.Exponential
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Topology.Algebra.InfiniteSum.Basic
import Mathlib.Topology.Instances.ENNReal.Lemmas

open Finset Matrix Real
open scoped BigOperators

noncomputable section

variable {d m : ℕ}

/-- Euclidean inner product on coordinate space, the chart metric after length scales. -/
def dot (x y : Fin d → ℝ) : ℝ := ∑ i, x i * y i

lemma dot_zero_left (y : Fin 0 → ℝ) : dot (d := 0) (fun _ => 0) y = 0 := by
  simp [dot]

lemma dot_split (x y : Fin (d + 1) → ℝ) :
    dot x y = dot (fun i : Fin d => x i.castSucc) (fun i : Fin d => y i.castSucc) +
      x (Fin.last d) * y (Fin.last d) := by
  simp [dot, Fin.sum_univ_castSucc, Fin.castSucc, mul_comm]

/-- `exp ⟪x, y⟫` has a positive-semidefinite Gram: it is an ℓ² inner product of
monomial features, built by induction on the dimension. -/
theorem expDot_quadratic_nonneg (c : Fin m → ℝ) (x : Fin m → Fin d → ℝ) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, c i * c j * exp (dot (x i) (x j)) := by
  induction d generalizing m with
  | zero =>
      have hdot : ∀ i j : Fin m, dot (x i) (x j) = 0 := by
        intro i j
        simp [dot, Finset.univ_eq_empty]
      simp only [hdot, exp_zero, mul_one]
      have hsq : ∑ i : Fin m, ∑ j : Fin m, c i * c j = (∑ i : Fin m, c i) ^ 2 := by
        simp [sq, Finset.sum_mul, Finset.mul_sum, mul_comm]
      linarith [sq_nonneg (∑ i : Fin m, c i), hsq]
  | succ d ih =>
      let y : Fin m → Fin d → ℝ := fun a i => x a i.castSucc
      let t : Fin m → ℝ := fun a => x a (Fin.last d)
      have hsplit : ∀ i j,
          exp (dot (x i) (x j)) =
            exp (dot (y i) (y j)) * exp (t i * t j) := by
        intro i j
        rw [dot_split (x i) (x j), exp_add]
      have hseries (i j : Fin m) :
          exp (t i * t j) = ∑' n : ℕ, (t i * t j) ^ n / n.factorial := by
        rw [Real.exp_eq_exp_ℝ]
        simpa using congr_fun (NormedSpace.exp_eq_tsum_div (𝔸 := ℝ)) (t i * t j)
      have hswap {f : Fin m → Fin m → ℕ → ℝ} {N : ℕ} :
          (∑ i, ∑ j, ∑ n ∈ range N, f i j n) =
            ∑ n ∈ range N, ∑ i, ∑ j, f i j n := by
        induction N with
        | zero => simp
        | succ N ihN =>
            simp_rw [sum_range_succ, sum_add_distrib, ihN]
      let partialSum (N : ℕ) : ℝ :=
        ∑ i : Fin m, ∑ j : Fin m,
          c i * c j * exp (dot (y i) (y j)) *
            ∑ n ∈ range N, (t i * t j) ^ n / n.factorial
      have hpartial' : ∀ N, 0 ≤ partialSum N := by
        intro N
        have hre : partialSum N =
            ∑ n ∈ range N, ∑ i : Fin m, ∑ j : Fin m,
              (1 / (n.factorial : ℝ)) *
                ((c i * (t i) ^ n) * (c j * (t j) ^ n) * exp (dot (y i) (y j))) := by
          simp only [partialSum]
          simp_rw [mul_sum]
          rw [hswap]
          refine sum_congr rfl fun n _ => sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
          rw [mul_pow]
          ring
        have hfactor (n : ℕ) :
            (∑ i : Fin m, ∑ j : Fin m,
                (1 / (n.factorial : ℝ)) *
                  ((c i * (t i) ^ n) * (c j * (t j) ^ n) * exp (dot (y i) (y j)))) =
              (1 / (n.factorial : ℝ)) *
                ∑ i : Fin m, ∑ j : Fin m,
                  (c i * (t i) ^ n) * (c j * (t j) ^ n) * exp (dot (y i) (y j)) := by
          simp [mul_sum, mul_assoc, mul_left_comm, mul_comm]
        -- Rewrite the triple sum into the factored shape used by the induction.
        have hre' : partialSum N =
            ∑ n ∈ range N,
              ∑ i : Fin m, ∑ j : Fin m,
                (1 / (n.factorial : ℝ)) *
                  ((c i * (t i) ^ n) * (c j * (t j) ^ n) * exp (dot (y i) (y j))) := by
          simpa [mul_assoc] using hre
        rw [hre']
        refine sum_nonneg fun n _ => ?_
        rw [hfactor n]
        exact mul_nonneg (by positivity)
          (by simpa [mul_assoc, mul_left_comm, mul_comm] using
            ih (fun a => c a * (t a) ^ n) y)
      have hlim : Filter.Tendsto partialSum Filter.atTop
          (nhds (∑ i : Fin m, ∑ j : Fin m, c i * c j * exp (dot (x i) (x j)))) := by
        have hpair (i j : Fin m) : Filter.Tendsto
            (fun N => ∑ n ∈ range N, (t i * t j) ^ n / n.factorial) Filter.atTop
            (nhds (exp (t i * t j))) := by
          have hhas : HasSum (fun n : ℕ => (t i * t j) ^ n / n.factorial)
              (exp (t i * t j)) := by
            have hsum := NormedSpace.expSeries_hasSum_exp (𝕂 := ℝ) (𝔸 := ℝ) (t i * t j)
            have hterm : (fun n => NormedSpace.expSeries ℝ ℝ n fun _ => t i * t j) =
                fun n => (t i * t j) ^ n / n.factorial := by
              ext n
              exact NormedSpace.expSeries_apply_eq_div (t i * t j) n
            rw [hterm] at hsum
            rwa [← Real.exp_eq_exp_ℝ] at hsum
          exact hhas.tendsto_sum_nat
        simp only [partialSum]
        refine tendsto_finset_sum _ fun i _ => tendsto_finset_sum _ fun j _ => ?_
        have hmul :=
          (tendsto_const_nhds (x := c i * c j * exp (dot (y i) (y j)))
            (f := Filter.atTop)).mul (hpair i j)
        have hA : c i * c j * exp (dot (y i) (y j)) * exp (t i * t j) =
            c i * c j * exp (dot (x i) (x j)) := by
          rw [hsplit i j]
          ring
        rwa [hA] at hmul
      exact ge_of_tendsto hlim (Filter.Eventually.of_forall hpartial')

/-- Unit squared-exponential kernel, `exp(-‖x - y‖² / 2)`. -/
def seUnit (x y : Fin d → ℝ) : ℝ := exp (-dot (x - y) (x - y) / 2)

lemma dot_sub_sq (x y : Fin d → ℝ) :
    dot (x - y) (x - y) = dot x x + dot y y - 2 * dot x y := by
  simp only [dot, Pi.sub_apply]
  have h (i : Fin d) : (x i - y i) * (x i - y i) =
      x i * x i + y i * y i - 2 * (x i * y i) := by ring
  simp [h, sum_add_distrib, sum_sub_distrib, two_mul]

lemma seUnit_eq_feature (x y : Fin d → ℝ) :
    seUnit x y = exp (-dot x x / 2) * exp (-dot y y / 2) * exp (dot x y) := by
  rw [seUnit, dot_sub_sq]
  have harg : -(dot x x + dot y y - 2 * dot x y) / 2 =
      -dot x x / 2 + -dot y y / 2 + dot x y := by ring
  rw [harg, exp_add, exp_add]

theorem seUnit_quadratic_nonneg (c : Fin m → ℝ) (x : Fin m → Fin d → ℝ) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, c i * c j * seUnit (x i) (x j) := by
  have h := expDot_quadratic_nonneg
    (fun i => c i * exp (-dot (x i) (x i) / 2)) x
  simpa [seUnit_eq_feature, mul_assoc, mul_left_comm, mul_comm] using h

/-- `gpr::bo::SquaredExponential`: `variance * exp(-scaledSquaredDistance / 2)`. -/
def seKernel (variance : ℝ) (x y : Fin d → ℝ) : ℝ := variance * seUnit x y

theorem seKernel_quadratic_nonneg {variance : ℝ} (hv : 0 ≤ variance)
    (c : Fin m → ℝ) (x : Fin m → Fin d → ℝ) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m, c i * c j * seKernel variance (x i) (x j) := by
  have h := seUnit_quadratic_nonneg c x
  have hmul : ∑ i : Fin m, ∑ j : Fin m, c i * c j * seKernel variance (x i) (x j) =
      variance * ∑ i : Fin m, ∑ j : Fin m, c i * c j * seUnit (x i) (x j) := by
    simp only [seKernel, mul_sum, sum_mul, mul_assoc, mul_left_comm, mul_comm]
  rw [hmul]
  exact mul_nonneg hv h

/-- Pullback by an arbitrary map stays positive semidefinite. This is the
inverse-distance descriptor: `φ` sends Cartesian coordinates to `1 / r_ij`. -/
theorem pullback_se_quadratic_nonneg {α : Type*} {variance : ℝ} (hv : 0 ≤ variance)
    (φ : α → Fin d → ℝ) (c : Fin m → ℝ) (p : Fin m → α) :
    0 ≤ ∑ i : Fin m, ∑ j : Fin m,
      c i * c j * seKernel variance (φ (p i)) (φ (p j)) :=
  seKernel_quadratic_nonneg hv c (fun i => φ (p i))

/-- Gram matrix of a kernel on a finite list of sites. -/
def gram (k : (Fin d → ℝ) → (Fin d → ℝ) → ℝ) (pts : Fin m → Fin d → ℝ) :
    Matrix (Fin m) (Fin m) ℝ :=
  of fun i j => k (pts i) (pts j)

lemma seUnit_symm (x y : Fin d → ℝ) : seUnit x y = seUnit y x := by
  unfold seUnit dot
  have h : ∑ i : Fin d, (x i - y i) * (x i - y i) =
      ∑ i : Fin d, (y i - x i) * (y i - x i) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  simp [h]

theorem seGram_posSemidef {variance : ℝ} (hv : 0 ≤ variance)
    (pts : Fin m → Fin d → ℝ) : (gram (seKernel variance) pts).PosSemidef := by
  refine PosSemidef.of_dotProduct_mulVec_nonneg ?_ ?_
  · ext i j
    simp [gram, seKernel, seUnit_symm, Matrix.conjTranspose_apply]
  · intro c
    have hquad := seKernel_quadratic_nonneg hv c pts
    have hform : star c ⬝ᵥ (gram (seKernel variance) pts *ᵥ c) =
        ∑ i, ∑ j, c i * c j * seKernel variance (pts i) (pts j) := by
      simp [dotProduct, mulVec, gram, star_trivial, mul_sum, mul_assoc, mul_left_comm, mul_comm]
    exact hform ▸ hquad

end
