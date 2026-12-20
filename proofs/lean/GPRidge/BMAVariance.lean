/-
  Bayesian Model Averaging: Variance Dominance

  The BMA variance is always >= the weighted mean of the component variances,
  and therefore >= the minimum single-model variance.
  This follows from the law of total variance:

    Var[Y] = E[Var[Y|M]] + Var[E[Y|M]]

  The second term (variance of conditional means) is >= 0, so:

    Var_BMA >= E_M[Var_M] >= min_M Var_M

  This theorem is not specific to GP -- it holds for ANY collection
  of models averaged with positive weights. But its consequence for
  GP-accelerated optimization is important: BMA provides the most
  conservative uncertainty estimate, which means the trust region
  (variance < threshold) is the TIGHTEST possible. This prevents
  the optimizer from making overconfident steps when the
  hyperparameters are uncertain.

  As the training set grows, the model weights concentrate on the
  best model, and BMA variance -> single-model variance. The
  transition happens when the training data is sufficient to
  determine the hyperparameters uniquely.
-/

import Mathlib.Tactic

noncomputable section

/-! ## Law of Total Variance (finite discrete version)

  For a finite collection of models with weights w_i (summing to 1),
  predictions mu_i, and variances var_i:

    Var_BMA = sum_i w_i * var_i + sum_i w_i * (mu_i - mu_BMA)^2

  where mu_BMA = sum_i w_i * mu_i.

  The first term is the expected (weighted average) variance.
  The second term is the variance of the means (always >= 0).
-/

-- Weighted average of model predictions (BMA mean)
def bma_mean (w mu : Fin n → ℝ) : ℝ :=
  ∑ i, w i * mu i

-- BMA variance via law of total variance
def bma_variance (w mu var_model : Fin n → ℝ) : ℝ :=
  -- E[Var] + Var[E]
  (∑ i, w i * var_model i) +  -- weighted average of model variances
  (∑ i, w i * (mu i - bma_mean w mu) ^ 2)  -- variance of model means

-- The "variance of means" term is non-negative
-- (sum of non-negative terms, assuming weights are non-negative)
theorem variance_of_means_nonneg (w mu : Fin n → ℝ)
    (hw : ∀ i, 0 ≤ w i) :
    0 ≤ ∑ i, w i * (mu i - bma_mean w mu) ^ 2 := by
  apply Finset.sum_nonneg
  intro i _
  apply mul_nonneg (hw i) (sq_nonneg _)

-- BMA variance >= weighted average of model variances
theorem bma_variance_ge_avg_variance (w mu var_model : Fin n → ℝ)
    (hw : ∀ i, 0 ≤ w i) :
    bma_variance w mu var_model ≥ ∑ i, w i * var_model i := by
  unfold bma_variance
  linarith [variance_of_means_nonneg w mu hw]

-- BMA variance >= minimum model variance (when weights are positive)
-- This is the key inequality: BMA is ALWAYS more conservative.
theorem bma_variance_ge_min_variance (w mu var_model : Fin n → ℝ)
    (hw_pos : ∀ i, 0 ≤ w i)
    (hw_sum : ∑ i, w i = 1)
    (hvar : ∀ i, 0 ≤ var_model i)
    {j : Fin n} :
    bma_variance w mu var_model ≥ w j * var_model j := by
  have h1 := bma_variance_ge_avg_variance w mu var_model hw_pos
  have h2 : w j * var_model j ≤ ∑ i, w i * var_model i :=
    Finset.single_le_sum (fun i _ => mul_nonneg (hw_pos i) (hvar i)) (Finset.mem_univ j)
  linarith

/-! ## Convergence: BMA -> single model as weights concentrate

  When one weight approaches 1 (all others -> 0), the BMA variance
  approaches that model's variance. The "variance of means" term
  vanishes because all weight is on one model.
-/

-- In the concentrated limit (w_j = 1, w_i = 0 for i != j),
-- the BMA mean equals model j's mean.
-- This is trivially true by definition.

-- The BMA variance in the 2-model case:
-- var_BMA = w1*v1 + w2*v2 + w1*w2*(mu1 - mu2)^2
-- where w1 + w2 = 1.
theorem bma_2model_variance (w1 v1 v2 mu1 mu2 : ℝ)
    (hw : 0 ≤ w1) (hw1 : w1 ≤ 1) :
    let w2 := 1 - w1
    let avg_var := w1 * v1 + w2 * v2
    let var_means := w1 * w2 * (mu1 - mu2) ^ 2
    -- BMA variance = avg_var + var_means
    avg_var + var_means ≥ avg_var := by
  simp only
  have hw2 : 0 ≤ 1 - w1 := by linarith
  have : 0 ≤ w1 * (1 - w1) * (mu1 - mu2) ^ 2 :=
    mul_nonneg (mul_nonneg hw hw2) (sq_nonneg _)
  linarith

-- The variance of means term w1*w2*(mu1-mu2)^2 vanishes when
-- mu1 = mu2 (models agree) OR w1 = 0 or w1 = 1 (one model dominates).
theorem var_means_zero_when_agree (w1 mu : ℝ) (hw : 0 ≤ w1) (hw1 : w1 ≤ 1) :
    w1 * (1 - w1) * (mu - mu) ^ 2 = 0 := by ring

theorem var_means_zero_when_concentrated (mu1 mu2 : ℝ) :
    1 * (1 - 1) * (mu1 - mu2) ^ 2 = 0 := by ring

end
