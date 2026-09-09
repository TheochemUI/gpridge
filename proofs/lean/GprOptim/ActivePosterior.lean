import GprOptim.Posterior

open Matrix

noncomputable section

variable {t s : Type*} [Fintype t] [Fintype s] [DecidableEq t] [DecidableEq s]

/-- Covariance of a retained posterior plus an independent correction,
conditioned on new channels with a positive definite noise covariance. -/
def activeConditionalCovariance
    (Cbb Abb N : Matrix t t ℝ) (Cbx Abx : Matrix t s ℝ)
    (Cxx Axx : Matrix s s ℝ) : Matrix s s ℝ :=
  Cxx + Axx - (Cbx + Abx)ᴴ * (Cbb + Abb + N)⁻¹ * (Cbx + Abx)

/-- Independent covariance components preserve positive semidefiniteness.
The noise may be heteroscedastic or correlated between observation channels. -/
theorem activeConditionalCovariance_posSemidef
    {Cbb Abb N : Matrix t t ℝ} {Cbx Abx : Matrix t s ℝ}
    {Cxx Axx : Matrix s s ℝ}
    (hC : (fromBlocks Cbb Cbx Cbxᴴ Cxx).PosSemidef)
    (hA : (fromBlocks Abb Abx Abxᴴ Axx).PosSemidef)
    (hN : N.PosDef) :
    (activeConditionalCovariance Cbb Abb N Cbx Abx Cxx Axx).PosSemidef := by
  have hlatent :
      (fromBlocks (Cbb + Abb) (Cbx + Abx) (Cbx + Abx)ᴴ (Cxx + Axx)).PosSemidef := by
    have h := hC.add hA
    rw [Matrix.fromBlocks_add] at h
    simpa only [Matrix.conjTranspose_add] using h
  have hbb : (Cbb + Abb).PosSemidef := by
    have h := hlatent.submatrix (Sum.inl : t → t ⊕ s)
    have heq :
        (fromBlocks (Cbb + Abb) (Cbx + Abx) (Cbx + Abx)ᴴ (Cxx + Axx)).submatrix
          Sum.inl Sum.inl = Cbb + Abb := by
      ext i j
      simp [Matrix.submatrix_apply]
    rwa [heq] at h
  have hS : (Cbb + Abb + N).PosDef := by
    rw [add_comm (Cbb + Abb) N]
    exact hN.add_posSemidef hbb
  have hnoisy :
      (fromBlocks (Cbb + Abb + N) (Cbx + Abx) (Cbx + Abx)ᴴ (Cxx + Axx)).PosSemidef := by
    have h := hlatent.add (posSemidef_fromBlocks_corner (s := s) hN.posSemidef)
    rw [Matrix.fromBlocks_add] at h
    simpa using h
  letI : Invertible (Cbb + Abb + N) :=
    (Cbb + Abb + N).invertibleOfIsUnitDet
      (isUnit_iff_ne_zero.mpr hS.det_pos.ne')
  simpa only [activeConditionalCovariance] using
    (Matrix.PosSemidef.fromBlocks₁₁ (A := Cbb + Abb + N)
      (Cbx + Abx) (Cxx + Axx) hS).mp hnoisy

/-- A zero correction reduces to conditioning the retained GP alone. -/
theorem activeConditionalCovariance_zero_correction
    (Cbb N : Matrix t t ℝ) (Cbx : Matrix t s ℝ) (Cxx : Matrix s s ℝ) :
    activeConditionalCovariance Cbb 0 N Cbx 0 Cxx 0 =
      Cxx - Cbxᴴ * (Cbb + N)⁻¹ * Cbx := by
  simp [activeConditionalCovariance]

/-- Conditioning preserves an exact null direction shared by the query
prior and its cross covariance. This theorem concerns real arithmetic. -/
theorem activeConditionalCovariance_null
    (Cbb Abb N : Matrix t t ℝ) (Cbx Abx : Matrix t s ℝ)
    (Cxx Axx : Matrix s s ℝ) (v : s → ℝ)
    (hquery : (Cxx + Axx) *ᵥ v = 0)
    (hcross : (Cbx + Abx) *ᵥ v = 0) :
    activeConditionalCovariance Cbb Abb N Cbx Abx Cxx Axx *ᵥ v = 0 := by
  rw [activeConditionalCovariance, Matrix.sub_mulVec, hquery,
    ← Matrix.mulVec_mulVec, hcross, Matrix.mulVec_zero, sub_self]

end
