import Mathlib

/- Integer bounds for the product accumulator and uniqueness of the signed
CRT window. These statements do not model the C++ implementation or kernels. -/

namespace GprOptim.ProductAccumulator

def moduli : List Nat :=
  [998244353, 985661441, 975175681, 469762049, 167772161,
   1004535809, 2013265921, 1811939329]

def modulus : Nat := moduli.prod

theorem coprime_moduli : moduli.Pairwise Nat.Coprime := by decide

theorem window_bound : 128 * (2^53 - 1)^2 * 2^120 < (2:Nat)^233 := by decide

theorem signed_window_fits : 2 * (2:Nat)^233 < modulus := by decide

theorem accumulator_fits : (2079: Int) - (-2372) < 70 * 64 := by decide

theorem signed_reconstruction_unique (a b : Int)
    (ha : -(2: Int)^233 < a ∧ a < (2: Int)^233)
    (hb : -(2: Int)^233 < b ∧ b < (2: Int)^233)
    (h : a % (modulus : Int) = b % (modulus : Int)) : a = b := by
  norm_num [modulus, moduli] at h ha hb
  omega

end GprOptim.ProductAccumulator
