import Std.Tactic

/- Integer bounds for the product accumulator and uniqueness of the signed
CRT window. These statements do not model the C++ implementation or kernels. -/

set_option maxRecDepth 10000

namespace GprOptim.ProductAccumulator

def moduli : List Nat :=
  [998244353, 985661441, 975175681, 469762049, 167772161,
   1004535809, 2013265921, 1811939329]

def modulus : Nat := moduli.foldl (fun a b => a * b) 1

theorem coprime_moduli : moduli.Pairwise (fun a b => Nat.gcd a b = 1) := by decide

theorem window_bound : 128 * (2^53 - 1)^2 * 2^120 < (2:Nat)^233 := by decide

theorem signed_window_fits : 2 * (2:Nat)^233 < modulus := by decide

theorem accumulator_fits : (2079: Int) - (-2372) < 70 * 64 := by decide

/- Clearing the positive denominator in the rounding certificate's error
factor yields this integer inequality, with 9007199254740992 = 2^53. -/
theorem certification_factor_bound (m : Nat) (hpos : 0 < m)
    (hcount : m ≤ 4294967296) :
    (m - 1) * 9007199254740992 <
      2 * m * (9007199254740992 - 2 * (m - 1)) := by
  have hless : m - 1 < m := by omega
  have hleft := Nat.mul_lt_mul_of_pos_right hless
    (by decide : 0 < 9007199254740992)
  have hscale : 9007199254740992 ≤
      2 * (9007199254740992 - 2 * (m - 1)) := by omega
  have hright := Nat.mul_le_mul_left m hscale
  exact Nat.lt_of_lt_of_le hleft (by
    simpa [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] using hright)

theorem certificate_grid_normal : (-1022 : Int) < 2 * (-400 - 52) := by decide

theorem certificate_partials_finite : (2 * 400 + 32 : Int) < 1024 := by decide

theorem signed_reconstruction_unique (a b : Int)
    (ha : -(2: Int)^233 < a ∧ a < (2: Int)^233)
    (hb : -(2: Int)^233 < b ∧ b < (2: Int)^233)
    (h : a % (modulus : Int) = b % (modulus : Int)) : a = b := by
  have hm : modulus = 277112129075548958954252859929589435566075423687924954693670416171401217 := by decide
  have hp : (2: Int)^233 = 13803492693581127574869511724554050904902217944340773110325048447598592 := by decide
  rw [hm] at h
  rw [hp] at ha hb
  omega

end GprOptim.ProductAccumulator
