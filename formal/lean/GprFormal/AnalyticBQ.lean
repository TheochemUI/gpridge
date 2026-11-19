/-
Closed forms behind the derivative and symmetric Bayesian quadrature
(`gpr/bo/KernelEmbedding.cpp`, `gpr/bo/ConservativeFreeEnergyGP.cpp`,
`gpr/bo/FullySymmetricQuadrature.cpp`, `gpr/bo/LatticeBayesianCubature.cpp`).

* Box kernel mean: `d/dx ∫ₐᵇ ψ(s - x) ds = ψ(a - x) - ψ(b - x)` for continuous `ψ`.
* Kernel jets: first and second derivatives of the squared-exponential,
  Matérn-3/2 and Matérn-5/2 factors (away from the origin, where the signed form
  `d · H(|d|)` is differentiable; the origin is a removable point because the
  factors are `C²`).
* Squared-exponential Gaussian kernel mean and its derivative in `x`.
* Conservative free energy: along a `C¹` path the slope of a `C¹` free energy
  integrates to its end-point difference, so the line integral is path independent.
* Orbit weights: the solution of `K w = z` is invariant under every symmetry of
  `K` and `z` (the block structure of fully symmetric quadrature).
* Lattice: characters of `ZMod N` diagonalise circulant matrices (the FFT solve),
  and the flat-prior posterior mean and variance on a lattice.

Not in Mathlib at the pinned revision, hence not proved here (they are certified
numerically by `scripts/derive_bq_derivative_means.py` and
`scripts/verify_matern_mixture.sollya` instead): the error function and `erfcx`
as named functions; the half-line integration-by-parts recurrence for
`∫₀^∞ tᵏ e^{-βt} p(x + t) dt` of the Matérn Gaussian mean; differentiation under
the integral sign for the Gaussian kernel mean (the closed form and its
derivative are proved separately, as are the box mean and its derivative); the
Fourier expansion of the Bernoulli kernel and its positive semidefiniteness; the
second derivative of the Matérn-3/2 factor at `d = 0` (the signed form is
differentiable there but Mathlib has no `|·|`-based `C²` lemma for it).
-/

import Mathlib.Analysis.Calculus.ContDiff.Basic
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Complex.CircleAddChar
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

open MeasureTheory Real

noncomputable section

namespace GprFormal.AnalyticBQ

section BoxMean

open intervalIntegral

/-- The derivative in `x` of the box mean of a kernel factor. -/
theorem box_mean_hasDerivAt (ψ : ℝ → ℝ) (hψ : Continuous ψ) (a b x : ℝ) :
    HasDerivAt (fun x => ∫ s in a..b, ψ (s - x)) (ψ (a - x) - ψ (b - x)) x := by
  have h1 : ∀ x, (∫ s in a..b, ψ (s - x)) = (∫ u in (0:ℝ)..(b - x), ψ u) - ∫ u in (0:ℝ)..(a - x), ψ u := by
    intro x
    rw [intervalIntegral.integral_comp_sub_right (fun s => ψ s) x]
    rw [intervalIntegral.integral_interval_sub_left]
    · exact hψ.intervalIntegrable _ _
    · exact hψ.intervalIntegrable _ _
  simp_rw [h1]
  have hb : HasDerivAt (fun x : ℝ => ∫ u in (0:ℝ)..(b - x), ψ u) (-ψ (b - x)) x := by
    have := (hψ.integral_hasStrictDerivAt 0 (b - x)).hasDerivAt
    have hsub : HasDerivAt (fun x : ℝ => b - x) (-1) x := by simpa using (hasDerivAt_id x).const_sub b
    have hc := HasDerivAt.scomp x this hsub
    simpa [Function.comp_def] using hc
  have ha : HasDerivAt (fun x : ℝ => ∫ u in (0:ℝ)..(a - x), ψ u) (-ψ (a - x)) x := by
    have := (hψ.integral_hasStrictDerivAt 0 (a - x)).hasDerivAt
    have hsub : HasDerivAt (fun x : ℝ => a - x) (-1) x := by simpa using (hasDerivAt_id x).const_sub a
    have hc := HasDerivAt.scomp x this hsub
    simpa [Function.comp_def] using hc
  have := hb.sub ha
  convert this using 1
  ring

end BoxMean

section SquaredExponentialJet

/-- Squared-exponential factor `exp(-d²/(2ℓ²))`. -/
def seFactor (ℓ d : ℝ) : ℝ := Real.exp (-(d ^ 2) / (2 * ℓ ^ 2))

theorem seFactor_hasDerivAt (ℓ d : ℝ) :
    HasDerivAt (seFactor ℓ) (-(d / ℓ ^ 2) * seFactor ℓ d) d := by
  unfold seFactor
  have h : HasDerivAt (fun d : ℝ => -(d ^ 2) / (2 * ℓ ^ 2)) (-(d / ℓ ^ 2)) d := by
    have := ((hasDerivAt_pow 2 d).neg).div_const (2 * ℓ ^ 2)
    convert this using 1
    by_cases hℓ : ℓ = 0
    · simp [hℓ]
    · field_simp
      ring
  have := h.exp
  convert this using 1
  ring

theorem seFactor_second (ℓ d : ℝ) (hℓ : ℓ ≠ 0) :
    HasDerivAt (fun d => -(d / ℓ ^ 2) * seFactor ℓ d)
      ((d ^ 2 - ℓ ^ 2) / ℓ ^ 4 * seFactor ℓ d) d := by
  have h1 : HasDerivAt (fun d : ℝ => -(d / ℓ ^ 2)) (-(1 / ℓ ^ 2)) d := by
    have := ((hasDerivAt_id d).div_const (ℓ ^ 2)).neg
    convert this using 1
    · funext x; simp
  have := h1.mul (seFactor_hasDerivAt ℓ d)
  convert this using 1
  field_simp
  ring

end SquaredExponentialJet

section MaternJets

/-- Composition with `|·|` away from zero: if `G' t = t * H t` then the even
extension `d ↦ G |d|` has derivative `d * H |d|`. -/
theorem even_extension_hasDerivAt (G H : ℝ → ℝ)
    (hG : ∀ t, HasDerivAt G (t * H t) t) (d : ℝ) (hd : d ≠ 0) :
    HasDerivAt (fun d => G |d|) (d * H |d|) d := by
  rcases lt_or_gt_of_ne hd with h | h
  · have hs : (fun d => G |d|) =ᶠ[nhds d] fun d => G (-d) := by
      filter_upwards [Iio_mem_nhds h] with x hx
      simp [abs_of_neg (Set.mem_Iio.mp hx)]
    have hc := (hG (-d)).comp d (hasDerivAt_neg d)
    rw [abs_of_neg h]
    exact HasDerivAt.congr_of_eventuallyEq (hc.congr_deriv (by ring)) hs
  · have hs : (fun d => G |d|) =ᶠ[nhds d] G := by
      filter_upwards [Ioi_mem_nhds h] with x hx
      simp [abs_of_pos (Set.mem_Ioi.mp hx)]
    refine HasDerivAt.congr_of_eventuallyEq ?_ hs
    simpa [abs_of_pos h] using hG d

/-- Derivative of `d ↦ d * H |d|` away from zero. -/
theorem odd_extension_hasDerivAt (H H' : ℝ → ℝ)
    (hH : ∀ t, HasDerivAt H (H' t) t) (d : ℝ) (hd : d ≠ 0) :
    HasDerivAt (fun d => d * H |d|) (H |d| + |d| * H' |d|) d := by
  rcases lt_or_gt_of_ne hd with h | h
  · have hs : (fun d => H |d|) =ᶠ[nhds d] fun d => H (-d) := by
      filter_upwards [Iio_mem_nhds h] with x hx
      simp [abs_of_neg (Set.mem_Iio.mp hx)]
    have hc := (hH (-d)).comp d (hasDerivAt_neg d)
    have habs : HasDerivAt (fun d => H |d|) (-H' (-d)) d :=
      HasDerivAt.congr_of_eventuallyEq (hc.congr_deriv (by ring)) hs
    have := (hasDerivAt_id' d).mul habs
    refine this.congr_deriv ?_
    rw [abs_of_neg h]
    ring
  · have hs : (fun d => H |d|) =ᶠ[nhds d] H := by
      filter_upwards [Ioi_mem_nhds h] with x hx
      simp [abs_of_pos (Set.mem_Ioi.mp hx)]
    have habs : HasDerivAt (fun d => H |d|) (H' d) d :=
      HasDerivAt.congr_of_eventuallyEq (hH d) hs
    have := (hasDerivAt_id' d).mul habs
    refine this.congr_deriv ?_
    rw [abs_of_pos h]
    ring

/-- Matern 3/2 factor `(1 + c|d|) exp(-c|d|)`. -/
def m32Factor (c d : ℝ) : ℝ := (1 + c * |d|) * Real.exp (-(c * |d|))

theorem m32Factor_hasDerivAt (c d : ℝ) (hd : d ≠ 0) :
    HasDerivAt (m32Factor c) (d * (-(c ^ 2) * Real.exp (-(c * |d|)))) d := by
  have hG : ∀ t, HasDerivAt (fun t : ℝ => (1 + c * t) * Real.exp (-(c * t)))
      (t * (-(c ^ 2) * Real.exp (-(c * t)))) t := by
    intro t
    have h1 : HasDerivAt (fun t : ℝ => 1 + c * t) c t := by
      simpa using ((hasDerivAt_id t).const_mul c).const_add 1
    have h2 : HasDerivAt (fun t : ℝ => Real.exp (-(c * t))) (Real.exp (-(c * t)) * (-c)) t := by
      simpa using ((hasDerivAt_id t).const_mul c).neg.exp
    have := h1.mul h2
    convert this using 1
    ring
  exact even_extension_hasDerivAt _ _ hG d hd

theorem m32Factor_second (c d : ℝ) (hd : d ≠ 0) :
    HasDerivAt (fun d => d * (-(c ^ 2) * Real.exp (-(c * |d|))))
      (c ^ 2 * (c * |d| - 1) * Real.exp (-(c * |d|))) d := by
  have hH : ∀ t, HasDerivAt (fun t : ℝ => -(c ^ 2) * Real.exp (-(c * t)))
      (c ^ 3 * Real.exp (-(c * t))) t := by
    intro t
    have h2 : HasDerivAt (fun t : ℝ => Real.exp (-(c * t))) (Real.exp (-(c * t)) * (-c)) t := by
      simpa using ((hasDerivAt_id t).const_mul c).neg.exp
    have := h2.const_mul (-(c ^ 2))
    convert this using 1
    ring
  have := odd_extension_hasDerivAt _ _ hH d hd
  convert this using 1
  ring

/-- Matern 5/2 factor `(1 + c|d| + c²|d|²/3) exp(-c|d|)`. -/
def m52Factor (c d : ℝ) : ℝ :=
  (1 + c * |d| + c ^ 2 * |d| ^ 2 / 3) * Real.exp (-(c * |d|))

theorem m52Factor_hasDerivAt (c d : ℝ) (hd : d ≠ 0) :
    HasDerivAt (m52Factor c)
      (d * (-(c ^ 2 / 3) * (1 + c * |d|) * Real.exp (-(c * |d|)))) d := by
  have hG : ∀ t, HasDerivAt (fun t : ℝ => (1 + c * t + c ^ 2 * t ^ 2 / 3) * Real.exp (-(c * t)))
      (t * (-(c ^ 2 / 3) * (1 + c * t) * Real.exp (-(c * t)))) t := by
    intro t
    have h1 : HasDerivAt (fun t : ℝ => 1 + c * t + c ^ 2 * t ^ 2 / 3)
        (c + c ^ 2 * (2 * t) / 3) t := by
      have a := ((hasDerivAt_id t).const_mul c).const_add 1
      have b := (((hasDerivAt_id t).pow 2).const_mul (c ^ 2)).div_const 3
      have := a.add b
      convert this using 1
      · funext u; simp
      · simp
    have h2 : HasDerivAt (fun t : ℝ => Real.exp (-(c * t))) (Real.exp (-(c * t)) * (-c)) t := by
      simpa using ((hasDerivAt_id t).const_mul c).neg.exp
    have := h1.mul h2
    convert this using 1
    ring
  exact even_extension_hasDerivAt _ _ hG d hd

theorem m52Factor_second (c d : ℝ) (hd : d ≠ 0) :
    HasDerivAt (fun d => d * (-(c ^ 2 / 3) * (1 + c * |d|) * Real.exp (-(c * |d|))))
      (c ^ 2 / 3 * (c ^ 2 * d ^ 2 - c * |d| - 1) * Real.exp (-(c * |d|))) d := by
  have hH : ∀ t, HasDerivAt (fun t : ℝ => -(c ^ 2 / 3) * (1 + c * t) * Real.exp (-(c * t)))
      (c ^ 4 / 3 * t * Real.exp (-(c * t))) t := by
    intro t
    have h1 : HasDerivAt (fun t : ℝ => 1 + c * t) c t := by
      simpa using ((hasDerivAt_id t).const_mul c).const_add 1
    have h2 : HasDerivAt (fun t : ℝ => Real.exp (-(c * t))) (Real.exp (-(c * t)) * (-c)) t := by
      simpa using ((hasDerivAt_id t).const_mul c).neg.exp
    have := (h1.mul h2).const_mul (-(c ^ 2 / 3))
    convert this using 1
    · funext u; simp [mul_assoc]
    · ring
  have := odd_extension_hasDerivAt _ _ hH d hd
  convert this using 1
  have : |d| ^ 2 = d ^ 2 := sq_abs d
  have h2 : |d| * |d| = d ^ 2 := by rw [← sq, this]
  rw [← h2]
  ring

end MaternJets

section GaussianMean

/-- Completing the square for a product of two Gaussians in `s`. -/
theorem gaussian_product_square (ℓ v x μ s : ℝ) (hℓ : 0 < ℓ) (hv : 0 < v) :
    Real.exp (-((s - x) ^ 2) / (2 * ℓ ^ 2)) * Real.exp (-((s - μ) ^ 2) / (2 * v)) =
      Real.exp (-((x - μ) ^ 2) / (2 * (ℓ ^ 2 + v))) *
        Real.exp (-((ℓ ^ 2 + v) / (2 * ℓ ^ 2 * v)) *
          (s - (v * x + ℓ ^ 2 * μ) / (ℓ ^ 2 + v)) ^ 2) := by
  rw [← Real.exp_add, ← Real.exp_add]
  congr 1
  have hs : ℓ ^ 2 + v ≠ 0 := by positivity
  have hℓ2 : ℓ ^ 2 ≠ 0 := by positivity
  have hv' : v ≠ 0 := hv.ne'
  field_simp
  ring

/-- Kernel mean of the squared-exponential factor against a normal density:
`∫ exp(-(s-x)²/(2ℓ²)) N(s; μ, v) ds = ℓ / √(ℓ²+v) · exp(-(x-μ)²/(2(ℓ²+v)))`. -/
theorem se_gaussian_mean (ℓ v x μ : ℝ) (hℓ : 0 < ℓ) (hv : 0 < v) :
    ∫ s : ℝ, Real.exp (-((s - x) ^ 2) / (2 * ℓ ^ 2)) *
        (Real.exp (-((s - μ) ^ 2) / (2 * v)) / Real.sqrt (2 * π * v)) =
      ℓ / Real.sqrt (ℓ ^ 2 + v) * Real.exp (-((x - μ) ^ 2) / (2 * (ℓ ^ 2 + v))) := by
  have hb : 0 < (ℓ ^ 2 + v) / (2 * ℓ ^ 2 * v) := by positivity
  have h1 : ∀ s : ℝ, Real.exp (-((s - x) ^ 2) / (2 * ℓ ^ 2)) *
        (Real.exp (-((s - μ) ^ 2) / (2 * v)) / Real.sqrt (2 * π * v)) =
      (Real.exp (-((x - μ) ^ 2) / (2 * (ℓ ^ 2 + v))) / Real.sqrt (2 * π * v)) *
        Real.exp (-((ℓ ^ 2 + v) / (2 * ℓ ^ 2 * v)) *
          (s - (v * x + ℓ ^ 2 * μ) / (ℓ ^ 2 + v)) ^ 2) := by
    intro s
    rw [← mul_div_assoc, gaussian_product_square ℓ v x μ s hℓ hv]
    ring
  simp_rw [h1]
  rw [integral_const_mul]
  have hg := integral_gaussian ((ℓ ^ 2 + v) / (2 * ℓ ^ 2 * v))
  have hshift : ∫ s : ℝ, Real.exp (-((ℓ ^ 2 + v) / (2 * ℓ ^ 2 * v)) *
        (s - (v * x + ℓ ^ 2 * μ) / (ℓ ^ 2 + v)) ^ 2) =
      Real.sqrt (π / ((ℓ ^ 2 + v) / (2 * ℓ ^ 2 * v))) := by
    rw [← hg]
    exact integral_sub_right_eq_self (fun s : ℝ => Real.exp (-((ℓ ^ 2 + v) / (2 * ℓ ^ 2 * v)) * s ^ 2))
      ((v * x + ℓ ^ 2 * μ) / (ℓ ^ 2 + v))
  rw [hshift]
  have hsq : Real.sqrt (π / ((ℓ ^ 2 + v) / (2 * ℓ ^ 2 * v))) / Real.sqrt (2 * π * v) =
      ℓ / Real.sqrt (ℓ ^ 2 + v) := by
    rw [← Real.sqrt_div (by positivity)]
    have : π / ((ℓ ^ 2 + v) / (2 * ℓ ^ 2 * v)) / (2 * π * v) = ℓ ^ 2 / (ℓ ^ 2 + v) := by
      field_simp
    rw [this, Real.sqrt_div (by positivity), Real.sqrt_sq hℓ.le]
  calc _ = Real.exp (-((x - μ) ^ 2) / (2 * (ℓ ^ 2 + v))) *
          (Real.sqrt (π / ((ℓ ^ 2 + v) / (2 * ℓ ^ 2 * v))) / Real.sqrt (2 * π * v)) := by ring
    _ = _ := by rw [hsq]; ring

/-- The `x`-derivative of the closed form is the covariance of the integral with
a derivative datum. -/
theorem se_gaussian_mean_hasDerivAt (ℓ v μ x : ℝ) :
    HasDerivAt (fun x => ℓ / Real.sqrt (ℓ ^ 2 + v) * Real.exp (-((x - μ) ^ 2) / (2 * (ℓ ^ 2 + v))))
      (-((x - μ) / (ℓ ^ 2 + v)) *
        (ℓ / Real.sqrt (ℓ ^ 2 + v) * Real.exp (-((x - μ) ^ 2) / (2 * (ℓ ^ 2 + v))))) x := by
  have h : HasDerivAt (fun x : ℝ => -((x - μ) ^ 2) / (2 * (ℓ ^ 2 + v)))
      (-((x - μ) / (ℓ ^ 2 + v))) x := by
    have h1 := ((hasDerivAt_id' x).sub_const μ)
    have h2 := (h1.pow 2).neg.div_const (2 * (ℓ ^ 2 + v))
    convert h2 using 1
    by_cases hz : ℓ ^ 2 + v = 0
    · simp [hz]
    · field_simp
      ring
  have := (h.exp).const_mul (ℓ / Real.sqrt (ℓ ^ 2 + v))
  convert this using 1
  ring

end GaussianMean

section Conservative

open intervalIntegral

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- A free-energy surface `A` observed through its gradient has a path-independent
line integral: along a `C¹` path the slope integrates to the difference of `A` at the
endpoints. -/
theorem line_integral_eq_sub (A : E → ℝ) (γ : ℝ → E) (hA : ContDiff ℝ 1 A)
    (hγ : ContDiff ℝ 1 γ) (a b : ℝ) :
    ∫ t in a..b, fderiv ℝ A (γ t) (deriv γ t) = A (γ b) - A (γ a) := by
  have hderiv : ∀ t ∈ Set.uIcc a b, HasDerivAt (fun t => A (γ t))
      (fderiv ℝ A (γ t) (deriv γ t)) t := by
    intro t _
    have h1 : HasFDerivAt A (fderiv ℝ A (γ t)) (γ t) :=
      ((hA.differentiable (by norm_num)) (γ t)).hasFDerivAt
    have h2 : HasDerivAt γ (deriv γ t) t :=
      ((hγ.differentiable (by norm_num)) t).hasDerivAt
    exact h1.comp_hasDerivAt t h2
  have hcont : Continuous fun t => fderiv ℝ A (γ t) (deriv γ t) := by
    have c1 : Continuous fun t => fderiv ℝ A (γ t) :=
      (hA.continuous_fderiv one_ne_zero).comp hγ.continuous
    have c2 : Continuous fun t => deriv γ t := hγ.continuous_deriv le_rfl
    exact c1.clm_apply c2
  exact integral_eq_sub_of_hasDerivAt hderiv (hcont.intervalIntegrable _ _)

/-- Two `C¹` paths with the same endpoints give the same line integral. -/
theorem line_integral_path_independent (A : E → ℝ) (γ₁ γ₂ : ℝ → E)
    (hA : ContDiff ℝ 1 A) (h₁ : ContDiff ℝ 1 γ₁) (h₂ : ContDiff ℝ 1 γ₂)
    (a b : ℝ) (h0 : γ₁ a = γ₂ a) (h1 : γ₁ b = γ₂ b) :
    ∫ t in a..b, fderiv ℝ A (γ₁ t) (deriv γ₁ t) =
      ∫ t in a..b, fderiv ℝ A (γ₂ t) (deriv γ₂ t) := by
  rw [line_integral_eq_sub A γ₁ hA h₁, line_integral_eq_sub A γ₂ hA h₂, h0, h1]

end Conservative

section OrbitWeights

variable {n : ℕ}

/-- If the Gram matrix and the kernel-mean vector are invariant under a
permutation of the nodes, so is the solution of `K w = z`. Hence BQ weights are
constant on orbits of a symmetry group. -/
theorem weights_invariant (K : Matrix (Fin n) (Fin n) ℝ) (z w : Fin n → ℝ)
    (hK : IsUnit K) (σ : Equiv.Perm (Fin n))
    (hKσ : ∀ i j, K (σ i) (σ j) = K i j) (hzσ : ∀ i, z (σ i) = z i)
    (hw : K.mulVec w = z) : ∀ i, w (σ i) = w i := by
  have hcomm : K.mulVec (fun j => w (σ j)) = z := by
    funext i
    have h := congrFun hw (σ i)
    simp only [Matrix.mulVec, dotProduct] at h ⊢
    rw [← hzσ i, ← h]
    calc ∑ x, K i x * w (σ x) = ∑ x, K (σ i) (σ x) * w (σ x) :=
          Finset.sum_congr rfl fun x _ => by rw [hKσ]
      _ = ∑ y, K (σ i) y * w y := Equiv.sum_comp σ (fun y => K (σ i) y * w y)
  have hinj : Function.Injective K.mulVec := Matrix.mulVec_injective_of_isUnit hK
  intro i
  exact congrFun (hinj (hcomm.trans hw.symm)) i

end OrbitWeights

section Circulant

variable {N : ℕ} [NeZero N]

/-- Characters of `ZMod N` are eigenvectors of every circulant matrix
`C i j = c (i - j)`, with eigenvalue `∑ m, c m ψ(-m k)`. The eigenvalues are the DFT of the
first column, which is what `LatticeBayesianCubature` evaluates with the FFT. -/
theorem circulant_eigenvector (c : ZMod N → ℂ) (k : ZMod N) (i : ZMod N) :
    ∑ j : ZMod N, c (i - j) * ZMod.stdAddChar (N := N) (j * k) =
      (∑ m : ZMod N, c m * ZMod.stdAddChar (N := N) (-(m * k))) *
        ZMod.stdAddChar (N := N) (i * k) := by
  rw [Finset.sum_mul]
  refine Fintype.sum_equiv (Equiv.subLeft i) _ _ ?_
  intro j
  simp only [Equiv.subLeft_apply]
  have : (i - j) * k = i * k + -(j * k) := by ring
  rw [mul_assoc, ← AddChar.map_add_eq_mul]
  congr 2
  ring

end Circulant

section FlatPrior

/-- Lattice nodes with a constant row sum `lam` (circulant Gram matrix) and a flat
prior on a constant mean: the posterior mean is the sample mean. `s2` is the signal
variance, `n` the number of nodes and `S` the sum of the data. -/
theorem lattice_flat_prior_mean (s2 n lam S : ℝ) (hn : n ≠ 0) (hlam : lam ≠ 0) :
    s2 * S / lam + (1 - s2 * n / lam) * (S / lam) / (n / lam) = S / n := by
  field_simp
  ring

/-- The matching posterior variance is `lam / n - s2`: the squared worst-case error of
the lattice rule (with `lam = n * (sum over the dual lattice of the Fourier
coefficients) * s2 + noise`). -/
theorem lattice_flat_prior_variance (s2 n lam : ℝ) (hn : n ≠ 0) (hlam : lam ≠ 0) :
    s2 - s2 ^ 2 * n / lam + (1 - s2 * n / lam) ^ 2 / (n / lam) = lam / n - s2 := by
  field_simp
  ring

end FlatPrior
end GprFormal.AnalyticBQ
