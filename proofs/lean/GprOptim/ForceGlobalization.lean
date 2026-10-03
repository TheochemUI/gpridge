import Mathlib.Tactic

/-!
Physical atom-force convergence and the Euclidean line-search merit have
different size dependence. These algebraic facts describe that distinction;
they make no convergence assertion about a nonconvex saddle search.
-/

namespace GprOptim.ForceGlobalization

open scoped BigOperators

theorem replicated_block_squared_force (n : ℕ) (r : ℝ) :
    (∑ _i : Fin n, r ^ 2) = (n : ℝ) * r ^ 2 := by
  simp

theorem atom_basin_does_not_imply_euclidean_basin
    (t : ℝ) (ht : 0 < t) :
    (3 / 4 : ℝ) * t < t ∧
      (2 * t) ^ 2 < (37 : ℝ) * ((3 / 4 : ℝ) * t) ^ 2 := by
  constructor
  · linarith
  · nlinarith [sq_pos_of_pos ht]

theorem bounded_atom_blocks_bound_total
    {n : ℕ} (q : Fin n → ℝ) (t : ℝ)
    (bounded : ∀ i, q i ≤ t ^ 2) :
    (∑ i, q i) ≤ (n : ℝ) * t ^ 2 := by
  calc
    (∑ i, q i) ≤ ∑ _i : Fin n, t ^ 2 :=
      Finset.sum_le_sum (fun i _ => bounded i)
    _ = (n : ℝ) * t ^ 2 := by simp

theorem reflection_squared_norm_identity
    (g0 g1 v0 v1 : ℝ) :
    (g0 - 2 * (g0 * v0 + g1 * v1) * v0) ^ 2 +
      (g1 - 2 * (g0 * v0 + g1 * v1) * v1) ^ 2 -
      (g0 ^ 2 + g1 ^ 2) =
      4 * (g0 * v0 + g1 * v1) ^ 2 * (v0 ^ 2 + v1 ^ 2 - 1) := by
  ring

theorem reflection_changes_atom_maximum :
    max ((3 - 2 * (3 * (3 / 5 : ℝ)) * (3 / 5)) ^ 2)
        ((0 - 2 * (3 * (3 / 5 : ℝ)) * (4 / 5)) ^ 2) < 3 ^ 2 := by
  norm_num

theorem small_force_allows_two_unstable_modes (t : ℝ) (ht : 0 < t) :
    (t / 4) ^ 2 + (t / 2) ^ 2 < t ^ 2 := by
  nlinarith [sq_pos_of_pos ht]

theorem two_unstable_mode_residual_identity (e a : ℝ) :
    (e * (1 - 2 * a)) ^ 2 + (2 * e * (1 + a)) ^ 2 -
      (e ^ 2 + (2 * e) ^ 2) = 4 * e ^ 2 * a * (1 + 2 * a) := by
  ring

theorem two_unstable_modes_preclude_residual_backtracking
    (e a : ℝ) (he : 0 < e) (ha : 0 < a) :
    e ^ 2 + (2 * e) ^ 2 <
      (e * (1 - 2 * a)) ^ 2 + (2 * e * (1 + a)) ^ 2 := by
  have h := two_unstable_mode_residual_identity e a
  have hp : 0 < 4 * e ^ 2 * a * (1 + 2 * a) := by positivity
  linarith

theorem mixed_direction_positive_rayleigh :
    ((-1 : ℝ) * (-4) ^ 2 + 3 * (-3) ^ 2) / ((-4) ^ 2 + (-3) ^ 2) =
      11 / 25 := by
  norm_num

theorem mixed_direction_residual_identity (e a : ℝ) :
    (e * (1 - 2 * a)) ^ 2 + (e * (4 + 4 * a)) ^ 2 +
      (e * (1 - 9 * a)) ^ 2 - (e ^ 2 + (4 * e) ^ 2 + e ^ 2) =
      e ^ 2 * a * (10 + 101 * a) := by
  ring

theorem mixed_direction_precludes_residual_backtracking
    (e a : ℝ) (he : 0 < e) (ha : 0 < a) :
    e ^ 2 + (4 * e) ^ 2 + e ^ 2 <
      (e * (1 - 2 * a)) ^ 2 + (e * (4 + 4 * a)) ^ 2 +
        (e * (1 - 9 * a)) ^ 2 := by
  have h := mixed_direction_residual_identity e a
  have hp : 0 < e ^ 2 * a * (10 + 101 * a) := by positivity
  linarith

theorem saddle_merit_quadratic_identity
    (g0 g1 g2 s0 s1 s2 l0 l1 l2 : ℝ) :
    g0 * s0 + g1 * s1 + g2 * s2 +
      (l0 * s0 ^ 2 + l1 * s1 ^ 2 + l2 * s2 ^ 2) / 2 -
      2 * g0 * s0 - l0 * s0 ^ 2 =
      -g0 * s0 + g1 * s1 + g2 * s2 +
        (-l0 * s0 ^ 2 + l1 * s1 ^ 2 + l2 * s2 ^ 2) / 2 := by
  ring

theorem mixed_escape_satisfies_saddle_merit (e : ℝ) (he : 0 < e) :
    (-20 + 13 / 2 : ℝ) * e ^ 2 < (-20 / 4 : ℝ) * e ^ 2 := by
  nlinarith [sq_pos_of_pos he]

theorem stable_overshoot_violates_saddle_merit (e : ℝ) (he : 0 < e) :
    0 < (-173 / 10 + 128 : ℝ) * e ^ 2 := by
  nlinarith [sq_pos_of_pos he]

theorem overshoot_eighth_fails_armijo (e : ℝ) (he : 0 < e) :
    (-173 / 40 * (1 / 8) : ℝ) * e ^ 2 <
      (-173 / 10 * (1 / 8) + 128 * (1 / 8) ^ 2 : ℝ) * e ^ 2 := by
  nlinarith [sq_pos_of_pos he]

theorem overshoot_sixteenth_satisfies_armijo (e : ℝ) (he : 0 < e) :
    (-173 / 10 * (1 / 16) + 128 * (1 / 16) ^ 2 : ℝ) * e ^ 2 <
      (-173 / 40 * (1 / 16) : ℝ) * e ^ 2 := by
  nlinarith [sq_pos_of_pos he]

theorem positive_preconditioner_residual_ascent (e : ℝ) (he : 0 < e) :
    0 < (-10 * (-1) * (-91 / 10 : ℝ) + (-1) * 100 * (-8)) * e ^ 2 := by
  nlinarith [sq_pos_of_pos he]

theorem positive_preconditioner_merit_descent (e : ℝ) (he : 0 < e) :
    (10 * (-91 / 10 : ℝ) + (-1) * (-8)) * e ^ 2 < 0 := by
  nlinarith [sq_pos_of_pos he]

theorem reflected_gradient_restart_residual_descent (e : ℝ) (he : 0 < e) :
    ((-10 : ℝ) * (-1) * (-10) + (-1) * 100 * 1) * e ^ 2 < 0 := by
  nlinarith [sq_pos_of_pos he]

theorem curvature_scaled_residual_identity
    (a b c shift g0 g1 g2 : ℝ) :
    g0 * (-a) * (g0 / (a + shift)) +
      g1 * b * (-g1 / (b + shift)) +
      g2 * c * (-g2 / (c + shift)) =
      -(a * g0 ^ 2 / (a + shift) + b * g1 ^ 2 / (b + shift) +
        c * g2 ^ 2 / (c + shift)) := by
  ring

theorem exact_newton_residual_descent
    (g0 g1 g2 s0 s1 s2 l0 l1 l2 : ℝ)
    (h0 : l0 * s0 = -g0) (h1 : l1 * s1 = -g1) (h2 : l2 * s2 = -g2)
    (hg : 0 < g0 ^ 2 + g1 ^ 2 + g2 ^ 2) :
    g0 * l0 * s0 + g1 * l1 * s1 + g2 * l2 * s2 < 0 := by
  have h : g0 * l0 * s0 + g1 * l1 * s1 + g2 * l2 * s2 =
      -(g0 ^ 2 + g1 ^ 2 + g2 ^ 2) := by
    calc
      _ = g0 * (l0 * s0) + g1 * (l1 * s1) + g2 * (l2 * s2) := by ring
      _ = _ := by rw [h0, h1, h2]; ring
  linarith

theorem regularized_force_root_slope
    (l0 l1 l2 g0 g1 g2 shift : ℝ) :
    g0 * l0 * (-l0 * g0 / (l0 ^ 2 + shift)) +
      g1 * l1 * (-l1 * g1 / (l1 ^ 2 + shift)) +
      g2 * l2 * (-l2 * g2 / (l2 ^ 2 + shift)) =
      -(l0 ^ 2 * g0 ^ 2 / (l0 ^ 2 + shift) +
        l1 ^ 2 * g1 ^ 2 / (l1 ^ 2 + shift) +
        l2 ^ 2 * g2 ^ 2 / (l2 ^ 2 + shift)) := by
  ring

end GprOptim.ForceGlobalization
