/-
The rank-one Cholesky update implemented by `gpr::linalg::rank_one_update_lower`.

Each column applies the Givens rotation that zeroes the spike against the diagonal:
`r = hypot(Lⱼⱼ, uⱼ)`, `c = Lⱼⱼ / r`, `s = uⱼ / r`, then
`Lᵢⱼ ← c Lᵢⱼ + s uᵢ` and `uᵢ ← -s Lᵢⱼ + c uᵢ` for `i > j`.
In exact arithmetic this is the same lower-triangular factor as refactoring
`L Lᵀ + u uᵀ`, provided the current diagonal stays positive.
-/

import Mathlib.Data.Real.Sqrt
import Mathlib.LinearAlgebra.Matrix.PosDef

open Matrix

noncomputable section

/-- Lower-triangular part: entries strictly above the diagonal vanish. -/
def IsLower {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  ∀ i j, i < j → L i j = 0

def PosDiag {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) : Prop :=
  ∀ i, 0 < L i i

lemma rotation_identity (a b x y : ℝ) :
    let r := Real.sqrt (a ^ 2 + b ^ 2)
    let c := a / r
    let s := b / r
    r ≠ 0 →
      (c * x + s * y) ^ 2 + (-s * x + c * y) ^ 2 = x ^ 2 + y ^ 2 ∧
        c ^ 2 + s ^ 2 = 1 ∧ c * r = a ∧ s * r = b := by
  intro r c s hr
  have hr2 : r ^ 2 = a ^ 2 + b ^ 2 := by
    simp [r, Real.sq_sqrt (add_nonneg (sq_nonneg a) (sq_nonneg b))]
  have hcs : c ^ 2 + s ^ 2 = 1 := by
    simp [c, s]
    field_simp [hr]
    linarith
  refine ⟨?_, hcs, ?_, ?_⟩
  · simp [c, s]
    field_simp [hr]
    nlinarith [sq_nonneg x, sq_nonneg y, sq_nonneg a, sq_nonneg b]
  · simp only [c, r]
    rw [div_mul_cancel₀ _ hr]
  · simp only [s, r]
    rw [div_mul_cancel₀ _ hr]

/-- A positive diagonal makes the Givens radius positive, as the C++ guard
`diagonal > 0` requires before `std::hypot`. -/
lemma radius_pos {a b : ℝ} (ha : 0 < a) :
    0 < Real.sqrt (a ^ 2 + b ^ 2) := by
  have hsq : 0 < a ^ 2 + b ^ 2 := by nlinarith [sq_nonneg b]
  exact Real.sqrt_pos.mpr hsq

/-- The updated factor of a 1×1 spike. This is the base of
`rank_one_update_lower`: `hypot(a, u)` replaces the diagonal and
`a² + u²` is the new Gram entry. -/
theorem rankOneUpdate_one (a u : ℝ) (ha : 0 < a) :
    let r := Real.sqrt (a ^ 2 + u ^ 2)
    r * r = a * a + u * u ∧ 0 < r := by
  intro r
  refine ⟨?_, radius_pos ha⟩
  simp only [r]
  rw [← pow_two, Real.sq_sqrt (by nlinarith [sq_nonneg u])]
  ring

/-- `hypot` and the two Givens coefficients, named so each column of
`rank_one_update_lower` can refer to them. -/
def pivotRadius (a b : ℝ) : ℝ := Real.sqrt (a ^ 2 + b ^ 2)

def pivotCos (a b : ℝ) : ℝ := a / pivotRadius a b

def pivotSin (a b : ℝ) : ℝ := b / pivotRadius a b

lemma pivotRadius_sq (a b : ℝ) :
    pivotRadius a b ^ 2 = a ^ 2 + b ^ 2 :=
  Real.sq_sqrt (by nlinarith [sq_nonneg a, sq_nonneg b])

lemma pivotRadius_ne_zero {a b : ℝ} (ha : 0 < a) : pivotRadius a b ≠ 0 :=
  ne_of_gt (radius_pos ha)

/-- The diagonal pair `(a, b)` rotates to `(hypot(a, b), 0)`. -/
lemma rotate_pivot (a b : ℝ) (hr : pivotRadius a b ≠ 0) :
    pivotCos a b * a + pivotSin a b * b = pivotRadius a b ∧
      -pivotSin a b * a + pivotCos a b * b = 0 := by
  have hr2 := pivotRadius_sq a b
  constructor
  · simp only [pivotCos, pivotSin]
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, div_eq_iff hr]
    rw [← pow_two, ← pow_two, ← hr2, pow_two]
  · simp only [pivotCos, pivotSin]
    field_simp [hr]
    ring

/-- One Givens rotation preserves the Euclidean inner product of the two
pairs it mixes. Polarization of `rotation_identity`. -/
lemma rotation_bilinear (a b x y p q : ℝ) (hr : pivotRadius a b ≠ 0) :
    (pivotCos a b * x + pivotSin a b * y) * (pivotCos a b * p + pivotSin a b * q) +
        (-pivotSin a b * x + pivotCos a b * y) *
          (-pivotSin a b * p + pivotCos a b * q) =
      x * p + y * q := by
  set r := pivotRadius a b
  have hr2 : r ^ 2 = a ^ 2 + b ^ 2 := pivotRadius_sq a b
  suffices
      ((pivotCos a b * x + pivotSin a b * y) * (pivotCos a b * p + pivotSin a b * q) +
          (-pivotSin a b * x + pivotCos a b * y) *
            (-pivotSin a b * p + pivotCos a b * q)) *
          r ^ 2 =
        (x * p + y * q) * r ^ 2 by
    exact mul_right_cancel₀ (pow_ne_zero 2 hr) this
  simp only [pivotCos, pivotSin]
  have hscale :
      ((a / r * x + b / r * y) * (a / r * p + b / r * q) +
          (-(b / r) * x + a / r * y) * (-(b / r) * p + a / r * q)) *
          r ^ 2 =
        (a * x + b * y) * (a * p + b * q) +
          (-(b * x) + a * y) * (-(b * p) + a * q) := by
    field_simp [hr]
  rw [hscale]
  have hpoly :
      (a * x + b * y) * (a * p + b * q) + (-(b * x) + a * y) * (-(b * p) + a * q) =
        (x * p + y * q) * (a ^ 2 + b ^ 2) := by
    ring
  rw [hpoly, hr2]

/-- Column `j` of the factor, updated exactly as the inner loop of
`rank_one_update_lower`. Rows at or above the pivot are left untouched. -/
def stepL {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) (u : Fin n → ℝ) (j : Fin n) :
    Matrix (Fin n) (Fin n) ℝ :=
  fun i k =>
    if k = j then
      if i = j then pivotRadius (L j j) (u j)
      else if j < i then
        pivotCos (L j j) (u j) * L i j + pivotSin (L j j) (u j) * u i
      else L i k
    else L i k

/-- The spike after that column. The pivot entry is cleared; entries above
the pivot stay, and entries below it take the orthogonal complement. -/
def stepU {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) (u : Fin n → ℝ) (j : Fin n) :
    Fin n → ℝ :=
  fun i =>
    if i = j then 0
    else if j < i then
      -pivotSin (L j j) (u j) * L i j + pivotCos (L j j) (u j) * u i
    else u i

lemma stepL_off_column {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) (u : Fin n → ℝ)
    (j t : Fin n) (ht : t ≠ j) (i : Fin n) :
    stepL L u j i t = L i t := by
  simp [stepL, ht]

/-- Under the running invariant (lower-triangular factor, spike already
cleared above the pivot), every row is the Givens image of `(Lᵢⱼ, uᵢ)`. -/
lemma step_components {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) (u : Fin n → ℝ)
    (j : Fin n) (hL : IsLower L) (hU : ∀ i : Fin n, i < j → u i = 0)
    (hr : pivotRadius (L j j) (u j) ≠ 0) (i : Fin n) :
    stepL L u j i j =
        pivotCos (L j j) (u j) * L i j + pivotSin (L j j) (u j) * u i ∧
      stepU L u j i =
        -pivotSin (L j j) (u j) * L i j + pivotCos (L j j) (u j) * u i := by
  rcases lt_trichotomy i j with hij | hij | hij
  · have hLij : L i j = 0 := hL i j hij
    have hUi : u i = 0 := hU i hij
    have hne : i ≠ j := ne_of_lt hij
    have hnge : ¬ j < i := not_lt_of_gt hij
    simp [stepL, stepU, hne, hnge, hLij, hUi]
  · subst hij
    have hrot := rotate_pivot (L i i) (u i) hr
    simp only [stepL, stepU, if_true]
    constructor
    · linarith [hrot.1]
    · linarith [hrot.2]
  · have hne : i ≠ j := ne_of_gt hij
    simp [stepL, stepU, hne, hij]

lemma step_lower {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) (u : Fin n → ℝ) (j : Fin n)
    (hL : IsLower L) : IsLower (stepL L u j) := by
  intro i k hik
  by_cases hk : k = j
  · rw [hk] at hik ⊢
    have hne : i ≠ j := ne_of_lt hik
    have hnge : ¬ j < i := not_lt_of_gt hik
    simp [stepL, hne, hnge, hL i j hik]
  · simpa [stepL, hk] using hL i k hik

lemma step_posDiag {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) (u : Fin n → ℝ) (j : Fin n)
    (hD : PosDiag L) : PosDiag (stepL L u j) := by
  intro i
  by_cases hi : i = j
  · rw [hi]
    simp only [stepL, if_true]
    exact radius_pos (hD j)
  · have hk : (i : Fin n) ≠ j := hi
    simpa [stepL_off_column L u j i hk i] using hD i

lemma step_spike {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) (u : Fin n → ℝ) (j : Fin n)
    (hU : ∀ i : Fin n, i < j → u i = 0) :
    ∀ i : Fin n, i.val ≤ j.val → stepU L u j i = 0 := by
  intro i hi
  by_cases hij : i = j
  · simp [stepU, hij]
  · have hlt : i < j :=
      Fin.lt_def.mpr (lt_of_le_of_ne hi (fun h => hij (Fin.ext h)))
    have hnge : ¬ j < i := not_lt_of_gt hlt
    simp [stepU, hij, hnge, hU i hlt]

/-- Replacing one column by its Givens image changes the Gram by exactly the
outer product of that column. -/
lemma gram_column {n : ℕ} (L L' : Matrix (Fin n) (Fin n) ℝ) (j i k : Fin n)
    (h : ∀ t, t ≠ j → L' i t = L i t) (h' : ∀ t, t ≠ j → L' k t = L k t) :
    (L' * L'.transpose) i k =
      (L * L.transpose) i k + (L' i j * L' k j - L i j * L k j) := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply]
  have hsum :
      ∑ t, L' i t * L' k t =
        ∑ t, L i t * L k t + (L' i j * L' k j - L i j * L k j) := by
    have hrewrite :
        ∑ t, L' i t * L' k t =
          ∑ t, (L i t * L k t + if t = j then L' i j * L' k j - L i j * L k j else 0) := by
      apply Finset.sum_congr rfl
      intro t _
      by_cases ht : t = j
      · simp [ht]
      · simp [ht, h t ht, h' t ht]
    rw [hrewrite, Finset.sum_add_distrib, Finset.sum_ite_eq', if_pos (Finset.mem_univ j)]
  exact hsum

lemma step_gram {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) (u : Fin n → ℝ) (j : Fin n)
    (hL : IsLower L) (hD : PosDiag L) (hU : ∀ i : Fin n, i < j → u i = 0) :
    stepL L u j * (stepL L u j).transpose + vecMulVec (stepU L u j) (stepU L u j) =
      L * L.transpose + vecMulVec u u := by
  ext i k
  have hr := pivotRadius_ne_zero (b := u j) (hD j)
  have hi := step_components L u j hL hU hr i
  have hk := step_components L u j hL hU hr k
  have hcol :=
    gram_column L (stepL L u j) j i k
      (fun t ht => stepL_off_column L u j t ht i)
      (fun t ht => stepL_off_column L u j t ht k)
  have hrot :=
    rotation_bilinear (L j j) (u j) (L i j) (u i) (L k j) (u k) hr
  rw [← hi.1, ← hi.2, ← hk.1, ← hk.2] at hrot
  rw [Matrix.add_apply, Matrix.add_apply, vecMulVec_apply, vecMulVec_apply, hcol]
  linarith [hrot]

/-- Columns `j, j+1, …` of `rank_one_update_lower`. -/
def rankOneUpdateFrom {n : ℕ} (j : ℕ) (L : Matrix (Fin n) (Fin n) ℝ)
    (u : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ × (Fin n → ℝ) :=
  if hj : j < n then
    rankOneUpdateFrom (j + 1) (stepL L u ⟨j, hj⟩) (stepU L u ⟨j, hj⟩)
  else
    (L, u)
termination_by n - j
decreasing_by omega

/-- The factor returned by `rank_one_update_lower`, starting at column 0. -/
def rankOneUpdate {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) (u : Fin n → ℝ) :
    Matrix (Fin n) (Fin n) ℝ :=
  (rankOneUpdateFrom 0 L u).1

/-- Every column of the implemented update preserves the lower-triangular
positive-diagonal factor of `L Lᵀ + u uᵀ`. At the end the spike is zero, so
the returned factor multiplies back to that Gram. -/
theorem rankOneUpdateFrom_factor {n : ℕ} :
    ∀ (j : ℕ) (L : Matrix (Fin n) (Fin n) ℝ) (u : Fin n → ℝ),
      IsLower L → PosDiag L → (∀ i : Fin n, i.val < j → u i = 0) →
        IsLower (rankOneUpdateFrom j L u).1 ∧ PosDiag (rankOneUpdateFrom j L u).1 ∧
          (∀ i, (rankOneUpdateFrom j L u).2 i = 0) ∧
            (rankOneUpdateFrom j L u).1 * (rankOneUpdateFrom j L u).1.transpose =
              L * L.transpose + vecMulVec u u := by
  suffices
      ∀ k j L u,
        n - j = k → IsLower L → PosDiag L → (∀ i : Fin n, i.val < j → u i = 0) →
          IsLower (rankOneUpdateFrom j L u).1 ∧ PosDiag (rankOneUpdateFrom j L u).1 ∧
            (∀ i, (rankOneUpdateFrom j L u).2 i = 0) ∧
              (rankOneUpdateFrom j L u).1 * (rankOneUpdateFrom j L u).1.transpose =
                L * L.transpose + vecMulVec u u by
    intro j L u hL hD hU
    exact this (n - j) j L u rfl hL hD hU
  intro k
  induction k with
  | zero =>
    intro j L u hk hL hD hU
    have hnot : ¬ j < n := by omega
    have hu : ∀ i : Fin n, u i = 0 := by
      intro i
      exact hU i (by have hi := i.isLt; omega)
    unfold rankOneUpdateFrom
    simp only [dif_neg hnot]
    refine ⟨hL, hD, hu, ?_⟩
    ext i k
    simp [vecMulVec_apply, hu i, hu k]
  | succ k ih =>
    intro j L u hk hL hD hU
    have hlt : j < n := by omega
    let jfin : Fin n := ⟨j, hlt⟩
    have hUfin : ∀ i : Fin n, i < jfin → u i = 0 := by
      intro i hi
      exact hU i (Fin.lt_def.mp hi)
    have hspike : ∀ i : Fin n, i.val < j + 1 → stepU L u jfin i = 0 := by
      intro i hi
      exact step_spike L u jfin hUfin i (Nat.lt_succ_iff.mp hi)
    have hgram := step_gram L u jfin hL hD hUfin
    have ih' :=
      ih (j + 1) (stepL L u jfin) (stepU L u jfin) (by omega)
        (step_lower L u jfin hL) (step_posDiag L u jfin hD) hspike
    unfold rankOneUpdateFrom
    simp only [dif_pos hlt]
    rcases ih' with ⟨hL', hD', hu', hG'⟩
    refine ⟨hL', hD', hu', ?_⟩
    rw [hG', hgram]

/-- The positive-diagonal lower factor is unique, so refactoring `L Lᵀ`
produces the same matrix as any other such factor. -/
theorem cholesky_unique {n : ℕ} (L M : Matrix (Fin n) (Fin n) ℝ)
    (hL : IsLower L) (hM : IsLower M) (hLp : PosDiag L) (hMp : PosDiag M)
    (hG : L * L.transpose = M * M.transpose) : L = M := by
  induction n with
  | zero =>
    ext i
    exact i.elim0
  | succ n ih =>
    have h00 : L 0 0 = M 0 0 := by
      have hsq : L 0 0 ^ 2 = M 0 0 ^ 2 := by
        have entry (A : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ) (hA : IsLower A) :
            (A * A.transpose) 0 0 = A 0 0 ^ 2 := by
          simp only [Matrix.mul_apply, Matrix.transpose_apply, pow_two]
          rw [Fin.sum_univ_succ]
          simp
          apply Finset.sum_eq_zero
          intro t _
          exact mul_eq_zero_of_left (hA 0 t.succ (Fin.succ_pos _)) _
        have hL00 := entry L hL
        have hM00 := entry M hM
        have hG00 := congrFun (congrFun hG 0) 0
        nlinarith
      rcases sq_eq_sq_iff_eq_or_eq_neg.mp hsq with h | h
      · exact h
      · have : (0 : ℝ) < L 0 0 := hLp 0
        have : (0 : ℝ) < M 0 0 := hMp 0
        linarith
    have hcol : ∀ i : Fin (n + 1), L i 0 = M i 0 := by
      intro i
      have entry (A : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ) (hA : IsLower A) :
          (A * A.transpose) i 0 = A i 0 * A 0 0 := by
        simp only [Matrix.mul_apply, Matrix.transpose_apply]
        rw [Fin.sum_univ_succ]
        simp
        apply Finset.sum_eq_zero
        intro t _
        exact mul_eq_zero_of_right _ (hA 0 t.succ (Fin.succ_pos _))
      have hG0 := congrFun (congrFun hG i) 0
      rw [entry L hL, entry M hM] at hG0
      rw [h00] at hG0
      exact mul_right_cancel₀ (ne_of_gt (hMp 0)) hG0
    let L' : Matrix (Fin n) (Fin n) ℝ := fun a b => L a.succ b.succ
    let M' : Matrix (Fin n) (Fin n) ℝ := fun a b => M a.succ b.succ
    have hL' : IsLower L' := by
      intro a b hab
      exact hL a.succ b.succ (Fin.succ_lt_succ_iff.mpr hab)
    have hM' : IsLower M' := by
      intro a b hab
      exact hM a.succ b.succ (Fin.succ_lt_succ_iff.mpr hab)
    have hLp' : PosDiag L' := fun a => hLp a.succ
    have hMp' : PosDiag M' := fun a => hMp a.succ
    have hG' : L' * L'.transpose = M' * M'.transpose := by
      ext a b
      simp only [Matrix.mul_apply, Matrix.transpose_apply, L', M']
      have hfull := congrFun (congrFun hG a.succ) b.succ
      simp only [Matrix.mul_apply, Matrix.transpose_apply] at hfull
      rw [Fin.sum_univ_succ, Fin.sum_univ_succ] at hfull
      rw [hcol a.succ, hcol b.succ] at hfull
      exact add_left_cancel hfull
    have htail := ih L' M' hL' hM' hLp' hMp' hG'
    ext i k
    cases i using Fin.cases with
    | zero =>
      cases k using Fin.cases with
      | zero => exact h00
      | succ k =>
        have hik : (0 : Fin (n + 1)) < k.succ := Fin.succ_pos k
        rw [hL 0 k.succ hik, hM 0 k.succ hik]
    | succ i =>
      cases k using Fin.cases with
      | zero => exact hcol i.succ
      | succ k =>
        have := congrFun (congrFun htail i) k
        simpa [L', M'] using this

/-- `rank_one_update_lower` returns the unique positive-diagonal lower factor
of `L Lᵀ + u uᵀ`. Refactoring that Gram produces the same matrix. The routine
implements the positive update only: there is no hyperbolic downdate. -/
theorem rankOneUpdate_factor {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) (u : Fin n → ℝ)
    (hL : IsLower L) (hD : PosDiag L) :
    IsLower (rankOneUpdate L u) ∧ PosDiag (rankOneUpdate L u) ∧
      rankOneUpdate L u * (rankOneUpdate L u).transpose =
        L * L.transpose + vecMulVec u u ∧
        ∀ M : Matrix (Fin n) (Fin n) ℝ,
          IsLower M → PosDiag M →
            M * M.transpose = L * L.transpose + vecMulVec u u →
              M = rankOneUpdate L u := by
  have hU : ∀ i : Fin n, i.val < 0 → u i = 0 := by
    intro i hi
    exact (Nat.not_lt_zero _ hi).elim
  rcases rankOneUpdateFrom_factor 0 L u hL hD hU with ⟨hL', hD', _, hG⟩
  have hLdef : (rankOneUpdateFrom 0 L u).1 = rankOneUpdate L u := rfl
  refine ⟨by simpa [hLdef] using hL', by simpa [hLdef] using hD', ?_, ?_⟩
  · simpa [hLdef] using hG
  · intro M hML hMD hMG
    exact cholesky_unique M (rankOneUpdate L u) hML (by simpa [hLdef] using hL') hMD
      (by simpa [hLdef] using hD') (by simpa [hLdef] using (hMG.trans hG.symm))

end
