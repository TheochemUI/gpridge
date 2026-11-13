/-
Finite-difference curvature estimates with explicit remainders.

`φ` is the directional gradient along a unit mode, `φ t = ⟪∇E(x + t d), d⟫`,
so `deriv φ 0` is the curvature `dᵀ H d`.

* Central quotient `(φ h - φ (-h)) / (2 h)`, the measured rotation stencil
  `(G(x+hd) - G(x-hd)) / (2h)` in `AtomicDimer`. If `|φ'''| ≤ M` on `[-h, h]`
  the error is at most `M h² / 6`.
* Forward quotient `(φ h - φ 0) / h`, used by `Dimer::calculateCurvature` and
  `AtomicDimer::calculateCurvature`. A bound on `φ'''` does not make this
  `O(h²)`: the leading term is `(h / 2) φ''(0)`.
* Forward Richardson value `2 c(h) - c(2h)`, `richardsonForwardExtrapolate`.
  If `|φ'''| ≤ M` on `[0, 2h]` the error is at most `M h²`.
-/

import Mathlib.Analysis.Calculus.ContDiff.Basic
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.IteratedDeriv.Defs
import Mathlib.Analysis.Calculus.TangentCone.Real
import Mathlib.Analysis.Calculus.Taylor
import Mathlib.Topology.Order.OrderClosed

open Set

noncomputable section

private lemma taylor_eval {φ : ℝ → ℝ} {a x : ℝ} {s : Set ℝ}
    (h0 : iteratedDerivWithin 0 φ s a = φ a)
    (h1 : iteratedDerivWithin 1 φ s a = iteratedDeriv 1 φ a)
    (h2 : iteratedDerivWithin 2 φ s a = iteratedDeriv 2 φ a) :
    taylorWithinEval φ 2 s a x =
      φ a + iteratedDeriv 1 φ a * (x - a) + iteratedDeriv 2 φ a * (x - a) ^ 2 / 2 := by
  rw [taylorWithinEval_succ, taylorWithinEval_succ, taylor_within_zero_eval, h1, h2]
  simp only [Nat.factorial_zero, Nat.factorial_one, Nat.cast_one, smul_eq_mul]
  ring

private lemma at_zero {φ : ℝ → ℝ} {h : ℝ} (hh : 0 < h)
    (hφ : ContDiffOn ℝ 3 φ (Icc (-h) h)) {s : Set ℝ} (hs : UniqueDiffOn ℝ s)
    (h0 : (0 : ℝ) ∈ s) {n : ℕ} (hn : n ≤ 3) :
    iteratedDerivWithin n φ s 0 = iteratedDeriv n φ 0 := by
  have hnhds : Icc (-h) h ∈ nhds (0 : ℝ) := Icc_mem_nhds (by linarith) (by linarith)
  exact iteratedDerivWithin_eq_iteratedDeriv hs
    ((hφ.contDiffAt hnhds).of_le (mod_cast hn)) h0

theorem centralCurvature_error {φ : ℝ → ℝ} {M h : ℝ} (hh : 0 < h)
    (hφ : ContDiffOn ℝ 3 φ (Icc (-h) h))
    (hM : ∀ x ∈ Icc (-h) h, |iteratedDeriv 3 φ x| ≤ M) :
    |(φ h - φ (-h)) / (2 * h) - deriv φ 0| ≤ M * h ^ 2 / 6 := by
  rw [← iteratedDeriv_one]
  have hM0 : 0 ≤ M := le_trans (abs_nonneg _) (hM 0 ⟨by linarith, by linarith⟩)
  have hu : uIcc (0 : ℝ) h = Icc 0 h := uIcc_of_le hh.le
  have hun : uIcc (0 : ℝ) (-h) = Icc (-h) 0 := by
    rw [uIcc_comm, uIcc_of_le (by linarith)]
  have hsub : uIcc 0 h ⊆ Icc (-h) h := by rw [hu]; intro x hx; exact ⟨by linarith [hx.1], hx.2⟩
  have hsubn : uIcc 0 (-h) ⊆ Icc (-h) h := by
    rw [hun]; intro x hx; exact ⟨hx.1, by linarith [hx.2]⟩
  obtain ⟨ξ, hξ, hξeq⟩ :=
    taylor_mean_remainder_lagrange_iteratedDeriv (f := φ) (x := h) (x₀ := 0) (n := 2)
      (by linarith) (hφ.mono hsub)
  obtain ⟨η, hη, hηeq⟩ :=
    taylor_mean_remainder_lagrange_iteratedDeriv (f := φ) (x := -h) (x₀ := 0) (n := 2)
      (by linarith) (hφ.mono hsubn)
  have hpos : UniqueDiffOn ℝ (uIcc (0 : ℝ) h) := by
    simpa [hu] using uniqueDiffOn_Icc hh
  have hneg : UniqueDiffOn ℝ (uIcc (0 : ℝ) (-h)) := by
    simpa [hun] using uniqueDiffOn_Icc (by linarith : (-h : ℝ) < 0)
  have hpoly := taylor_eval (φ := φ) (a := 0) (x := h) (s := uIcc 0 h)
    (by simp [iteratedDerivWithin_zero])
    (at_zero hh hφ hpos (by simp) (n := 1) (by decide))
    (at_zero hh hφ hpos (by simp) (n := 2) (by decide))
  have hpolyn := taylor_eval (φ := φ) (a := 0) (x := -h) (s := uIcc 0 (-h))
    (by simp [iteratedDerivWithin_zero])
    (at_zero hh hφ hneg (by rw [hun]; exact ⟨by linarith, le_rfl⟩) (n := 1) (by decide))
    (at_zero hh hφ hneg (by rw [hun]; exact ⟨by linarith, le_rfl⟩) (n := 2) (by decide))
  have hξmem : ξ ∈ Icc (-h) h := by
    rw [uIoo_of_le hh.le] at hξ
    exact ⟨by linarith [hξ.1], by linarith [hξ.2, hh]⟩
  have hηmem : η ∈ Icc (-h) h := by
    rw [show uIoo (0 : ℝ) (-h) = Ioo (-h) 0 by rw [uIoo_comm, uIoo_of_le (by linarith)]] at hη
    exact ⟨by linarith [hη.1], by linarith [hη.2]⟩
  have hξ' : φ h =
      φ 0 + iteratedDeriv 1 φ 0 * h + iteratedDeriv 2 φ 0 * h ^ 2 / 2 +
        iteratedDeriv 3 φ ξ * h ^ 3 / 6 := by
    have hξ' := hξeq
    rw [hpoly] at hξ'
    simp only [sub_zero, Nat.factorial, Nat.cast_ofNat] at hξ'
    linarith
  have hη' : φ (-h) =
      φ 0 - iteratedDeriv 1 φ 0 * h + iteratedDeriv 2 φ 0 * h ^ 2 / 2 -
        iteratedDeriv 3 φ η * h ^ 3 / 6 := by
    have hη' := hηeq
    rw [hpolyn] at hη'
    simp only [sub_zero, Nat.factorial, Nat.cast_ofNat] at hη'
    linarith
  have hdiff : φ h - φ (-h) =
      2 * iteratedDeriv 1 φ 0 * h +
        (iteratedDeriv 3 φ ξ + iteratedDeriv 3 φ η) * h ^ 3 / 6 := by
    linear_combination hξ' - hη'
  have herr : (φ h - φ (-h)) / (2 * h) - iteratedDeriv 1 φ 0 =
      (iteratedDeriv 3 φ ξ + iteratedDeriv 3 φ η) * h ^ 2 / 12 := by
    rw [hdiff]
    field_simp
    ring
  rw [herr]
  have hbound : |iteratedDeriv 3 φ ξ + iteratedDeriv 3 φ η| ≤ 2 * M :=
    calc |iteratedDeriv 3 φ ξ + iteratedDeriv 3 φ η|
        ≤ |iteratedDeriv 3 φ ξ| + |iteratedDeriv 3 φ η| := abs_add_le _ _
      _ ≤ M + M := add_le_add (hM _ hξmem) (hM _ hηmem)
      _ = 2 * M := by ring
  rw [abs_div, abs_mul, abs_of_nonneg (sq_nonneg h), abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 12)]
  calc |iteratedDeriv 3 φ ξ + iteratedDeriv 3 φ η| * h ^ 2 / 12
      ≤ (2 * M) * h ^ 2 / 12 := by gcongr
    _ = M * h ^ 2 / 6 := by ring

theorem forwardCurvature_expansion {φ : ℝ → ℝ} {M h : ℝ} (hh : 0 < h)
    (hφ : ContDiffOn ℝ 3 φ (Icc (-h) h))
    (hM : ∀ x ∈ Icc 0 h, |iteratedDeriv 3 φ x| ≤ M) :
    |(φ h - φ 0) / h - deriv φ 0 - iteratedDeriv 2 φ 0 * h / 2| ≤ M * h ^ 2 / 6 := by
  rw [← iteratedDeriv_one]
  have hu : uIcc (0 : ℝ) h = Icc 0 h := uIcc_of_le hh.le
  have hsub : uIcc 0 h ⊆ Icc (-h) h := by
    rw [hu]; intro x hx; exact ⟨by linarith [hx.1, hh], hx.2⟩
  obtain ⟨ξ, hξ, hξeq⟩ :=
    taylor_mean_remainder_lagrange_iteratedDeriv (f := φ) (x := h) (x₀ := 0) (n := 2)
      (by linarith) (hφ.mono hsub)
  have hs : UniqueDiffOn ℝ (uIcc (0 : ℝ) h) := by
    simpa [hu] using uniqueDiffOn_Icc hh
  have hpoly := taylor_eval (φ := φ) (a := 0) (x := h) (s := uIcc 0 h)
    (by simp [iteratedDerivWithin_zero])
    (at_zero hh hφ hs (by simp) (n := 1) (by decide))
    (at_zero hh hφ hs (by simp) (n := 2) (by decide))
  have hξmem : ξ ∈ Icc 0 h := by
    rw [uIoo_of_le hh.le] at hξ
    exact ⟨hξ.1.le, hξ.2.le⟩
  have hexp : (φ h - φ 0) / h - iteratedDeriv 1 φ 0 - iteratedDeriv 2 φ 0 * h / 2 =
      iteratedDeriv 3 φ ξ * h ^ 2 / 6 := by
    have hξ' := hξeq
    rw [hpoly, sub_zero] at hξ'
    have hfact : ((2 + 1).factorial : ℝ) = 6 := by norm_num
    rw [hfact] at hξ'
    field_simp [hh.ne'] at hξ' ⊢
    linarith
  rw [hexp, abs_div, abs_mul, abs_of_nonneg (sq_nonneg h),
    abs_of_pos (by norm_num : (0 : ℝ) < 6)]
  gcongr
  exact hM ξ hξmem

theorem forwardCurvature_not_controlled_by_third_derivative :
    let φ : ℝ → ℝ := fun t => t ^ 2 / 2
    ContDiff ℝ ⊤ φ ∧ (∀ t, iteratedDeriv 3 φ t = 0) ∧
      (φ 1 - φ 0) / 1 - deriv φ 0 = (1 : ℝ) / 2 := by
  intro φ
  refine ⟨?_, ?_, ?_⟩
  · fun_prop
  · intro t
    have hderiv : deriv φ = fun s => s := by
      ext s
      simp [φ, deriv_div_const, deriv_pow_field]
    have hsecond : deriv (deriv φ) = fun _ => (1 : ℝ) := by
      rw [hderiv]
      ext s
      simp [deriv_id']
    have hthird : deriv (deriv (deriv φ)) = fun _ => (0 : ℝ) := by
      rw [hsecond]
      ext s
      simp [deriv_const']
    rw [iteratedDeriv_succ, iteratedDeriv_succ, iteratedDeriv_succ, iteratedDeriv_zero, hthird]
  · have hderiv : deriv φ 0 = 0 := by simp [φ, deriv_div_const, deriv_pow_field]
    simp [φ, hderiv]

theorem forwardRichardson_error {φ : ℝ → ℝ} {M h : ℝ} (hh : 0 < h)
    (hφ : ContDiffOn ℝ 3 φ (Icc (-(2 * h)) (2 * h)))
    (hM : ∀ x ∈ Icc 0 (2 * h), |iteratedDeriv 3 φ x| ≤ M) :
    |2 * ((φ h - φ 0) / h) - (φ (2 * h) - φ 0) / (2 * h) - deriv φ 0| ≤ M * h ^ 2 := by
  have h2 : 0 < 2 * h := by linarith
  have hsub : Icc (-h) h ⊆ Icc (-(2 * h)) (2 * h) := fun x hx =>
    ⟨by linarith [hx.1, hh], by linarith [hx.2, hh]⟩
  have hsub2 : Icc (-(2 * h)) (2 * h) ⊆ Icc (-(2 * h)) (2 * h) := subset_rfl
  have err_h :=
    forwardCurvature_expansion hh (hφ.mono hsub) fun x hx =>
      hM x ⟨hx.1, by linarith [hx.2, hh]⟩
  have err_2 := forwardCurvature_expansion h2 hφ hM
  set r₁ := (φ h - φ 0) / h - deriv φ 0 - iteratedDeriv 2 φ 0 * h / 2
  set r₂ := (φ (2 * h) - φ 0) / (2 * h) - deriv φ 0 - iteratedDeriv 2 φ 0 * (2 * h) / 2
  have hr₁ : |r₁| ≤ M * h ^ 2 / 6 := err_h
  have hr₂ : |r₂| ≤ M * (2 * h) ^ 2 / 6 := err_2
  have hident :
      2 * ((φ h - φ 0) / h) - (φ (2 * h) - φ 0) / (2 * h) - deriv φ 0 = 2 * r₁ - r₂ := by
    simp only [r₁, r₂]
    ring
  rw [hident]
  have habs : |2 * r₁ - r₂| ≤ 2 * |r₁| + |r₂| := by
    calc |2 * r₁ - r₂| ≤ |2 * r₁| + |-r₂| := abs_add_le _ _
      _ = 2 * |r₁| + |r₂| := by rw [abs_mul, abs_neg, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
  calc |2 * r₁ - r₂| ≤ 2 * |r₁| + |r₂| := habs
    _ ≤ 2 * (M * h ^ 2 / 6) + M * (2 * h) ^ 2 / 6 := by gcongr
    _ = M * h ^ 2 := by ring

end
