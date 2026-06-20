/-
  GP-OIE CI posterior Bayes risk

  For a fixed climbing-image candidate, the handoff decision uses
  additive pairwise loss: risk(i) is the sum of posterior challenger
  probabilities P(E_j >= E_i). The Bayes action is the image with
  minimal risk.
-/

import Mathlib.Tactic

noncomputable section

namespace GprOptim

def PairwiseBayesRisk3 (p12 p13 : ℝ) : ℝ := p12 + p13

def IsBayesAction3 (risk_i risk_j risk_k : ℝ) : Prop :=
  risk_i ≤ risk_j ∧ risk_i ≤ risk_k

theorem bayes_action3_minimizes_pairwise_risk
    {risk_i risk_j risk_k : ℝ} :
    IsBayesAction3 risk_i risk_j risk_k →
      risk_i = min risk_i (min risk_j risk_k) := by
  intro h
  exact (le_antisymm (le_min (le_refl risk_i) (le_min h.1 h.2))
    (min_le_left risk_i (min risk_j risk_k))).symm

theorem pairwise_risk_shift_invariant
    (p12 p13 shift : ℝ) :
    PairwiseBayesRisk3 (p12 + shift) (p13 - shift) =
      PairwiseBayesRisk3 p12 p13 := by
  unfold PairwiseBayesRisk3
  ring

end GprOptim
