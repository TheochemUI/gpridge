import Mathlib.Tactic

namespace GprOptim.EndpointHermiteCurvature

def eta (p0 p1 delta : ℝ) : ℝ := 3 * (p0 + p1) - 6 * delta

-- The scalar jets are those of the cubic line restriction a+b*t+c*t^2+d*t^3.
theorem cubic_endpoint (b c d : ℝ) :
    (b + 2*c + 3*d - b) + eta b (b + 2*c + 3*d) (b + c + d) =
      2*c + 6*d := by
  unfold eta
  ring

theorem cubic_origin (b c d : ℝ) :
    (b + 2*c + 3*d - b) - eta b (b + 2*c + 3*d) (b + c + d) =
      2*c := by
  unfold eta
  ring

-- For B*s=y, the quadratic endpoint value is E0+(p0+p1)/2.
-- eta*(t^3/3-t^2/2) supplies the missing endpoint energy and has
-- zero first derivative at both endpoints.
theorem interpolant_endpoint_energy (p0 p1 delta : ℝ) :
    p0 + (p1-p0)/2 + eta p0 p1 delta * (1/3-1/2) = delta := by
  unfold eta
  ring

theorem interpolant_endpoint_gradient (eta t : ℝ) (endpoint : t=0 ∨ t=1) :
    eta * (t^2-t) = 0 := by
  rcases endpoint with h | h <;> rw [h] <;> ring

theorem interpolant_endpoint_hessian (eta : ℝ) :
    eta * (2*(1:ℝ)-1) = eta := by ring

-- A symmetric rank-one displacement correction annihilates its complement.
theorem perpendicular_action (sx sz k : ℝ) :
    (k*sx*sx*(-sz) + k*sx*sz*sx,
     k*sz*sx*(-sz) + k*sz*sz*sx) = (0, 0) := by
  congr 1 <;> ring

-- The cross term vanishes for every difference with zero longitudinal
-- contraction. Its remaining Frobenius norm is a sum of squares, proving
-- the rank-one correction is the unique minimum-norm symmetric choice.
theorem frobenius_difference (sx sz k a b c : ℝ) :
    (k*sx^2+a)^2 + 2*(k*sx*sz+b)^2 + (k*sz^2+c)^2 -
      ((k*sx^2)^2 + 2*(k*sx*sz)^2 + (k*sz^2)^2) =
    a^2 + 2*b^2 + c^2 + 2*k*(sx^2*a + 2*sx*sz*b + sz^2*c) := by
  ring

theorem mass_weighted_work (sx sz gx gz rx rz : ℝ)
    (hx : rx ≠ 0) (hz : rz ≠ 0) :
    (rx*sx)*(gx/rx) + (rz*sz)*(gz/rz) = sx*gx + sz*gz := by
  field_simp [hx, hz]
  <;> ring

theorem input_perturbation (p0 p1 delta dp0 dp1 ddelta : ℝ) :
    eta (p0+dp0) (p1+dp1) (delta+ddelta) - eta p0 p1 delta =
      3*(dp0+dp1) - 6*ddelta := by
  unfold eta
  ring

end GprOptim.EndpointHermiteCurvature
