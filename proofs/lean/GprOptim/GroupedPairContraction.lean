import GprOptim.FactoredChartContraction
import Mathlib.Tactic

/-! Exact finite-sum identities for fixed tied groups of positive lengths.
The entries are real numbers. These statements do not equate floating-point
reduction orders or assert correctness of a compiled kernel. -/

namespace GprOptim.GroupedPair

open Matrix BigOperators

noncomputable section

variable {f t g c d : Type*}
variable [Fintype f] [Fintype t] [Fintype g] [Fintype c] [Fintype d]
variable [DecidableEq g]

/-- A total ownership map assigns each fine contribution to one group. -/
def bucket (owner : t → g) (value : t → ℝ) (group : g) : ℝ :=
  ∑ i, if owner i = group then value i else 0

theorem bucket_total (owner : t → g) (value : t → ℝ) :
    (∑ group, bucket owner value group) = ∑ i, value i := by
  unfold bucket
  rw [Finset.sum_comm]
  simp

theorem bucket_add (owner : t → g) (a b : t → ℝ) (group : g) :
    bucket owner (fun i => a i + b i) group =
      bucket owner a group + bucket owner b group := by
  unfold bucket
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  split_ifs <;> simp

theorem bucket_scale (owner : t → g) (a : t → ℝ) (scale : ℝ) (group : g) :
    bucket owner (fun i => scale * a i) group = scale * bucket owner a group := by
  unfold bucket
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  split_ifs <;> simp

/-- Bucketing by fine type and then by group equals direct group accumulation. -/
theorem bucket_compose [DecidableEq t] (fine : f → t) (owner : t → g) (value : f → ℝ)
    (group : g) :
    bucket owner (bucket fine value) group = bucket (owner ∘ fine) value group := by
  unfold bucket
  have move_indicator (i : t) :
      (if owner i = group then ∑ feature, if fine feature = i then value feature else 0
       else 0) =
      ∑ feature, if fine feature = i then
        (if owner i = group then value feature else 0) else 0 := by
    by_cases h : owner i = group <;> simp [h]
  simp_rw [move_indicator]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro feature _
  simp [Function.comp_apply]

/-- Positive tied lengths produce positive inverse-square weights. -/
theorem inverse_square_positive (length : ℝ) (h : 0 < length) :
    0 < 1 / length ^ 2 := by positivity

/-- Each pair retains its weight when distance contributions are regrouped. -/
theorem grouped_distance (fine : f → t) (owner : t → g)
    (weight : t → ℝ) (delta : f → ℝ) :
    (∑ group, bucket (owner ∘ fine)
      (fun feature => weight (fine feature) * delta feature ^ 2) group) =
      ∑ feature, weight (fine feature) * delta feature ^ 2 :=
  bucket_total _ _

/-- The same partition identity applies to each Cartesian gradient entry. -/
theorem grouped_gradient (fine : f → t) (owner : t → g)
    (weight : t → ℝ) (delta jacobian : f → ℝ) :
    (∑ group, bucket (owner ∘ fine)
      (fun feature => 2 * weight (fine feature) * delta feature * jacobian feature)
      group) =
      ∑ feature, 2 * weight (fine feature) * delta feature * jacobian feature :=
  bucket_total _ _

/-- Each entry of the left/right mixed product has the same partition. -/
theorem grouped_mixed (fine : f → t) (owner : t → g)
    (weight : t → ℝ) (left right : f → ℝ) :
    (∑ group, bucket (owner ∘ fine)
      (fun feature => weight (fine feature) * left feature * right feature) group) =
      ∑ feature, weight (fine feature) * left feature * right feature :=
  bucket_total _ _

/-- Incidence-transpose action on a differential: every member moves by its
leader's increment. Analytic differentiability is a separate hypothesis. -/
theorem tied_directional_differential (owner : t → g) (gradient : t → ℝ)
    (direction : g → ℝ) :
    (∑ i, gradient i * direction (owner i)) =
      ∑ group, bucket owner gradient group * direction group := by
  unfold bucket
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  simp

/-- This is the masked pipeline Jᵀ M, not an assertion that an arbitrary
mask is the derivative of the unrestricted tied objective. -/
theorem masked_tied_differential (owner : t → g) (gradient mask : t → ℝ)
    (direction : g → ℝ) :
    (∑ i, (mask i * gradient i) * direction (owner i)) =
      ∑ group, bucket owner (fun i => mask i * gradient i) group * direction group :=
  tied_directional_differential owner (fun i => mask i * gradient i) direction

/-- A kernel derivative entry is linear in its group's distance, two
Cartesian gradient components and mixed product. -/
def lengthEntry (distanceScale leftScale rightScale mixedScale : ℝ)
    (distance left right mixed : ℝ) : ℝ :=
  distanceScale * distance + leftScale * left + rightScale * right + mixedScale * mixed

theorem grouped_length_entry (owner : t → g) (s l r m : t → ℝ)
    (cs cl cr cm : ℝ) (group : g) :
    bucket owner (fun i => lengthEntry cs cl cr cm (s i) (l i) (r i) (m i)) group =
      lengthEntry cs cl cr cm (bucket owner s group) (bucket owner l group)
        (bucket owner r group) (bucket owner m group) := by
  simp only [lengthEntry, bucket_add, bucket_scale]

/-- The joint tile's four blocks use the same linear group identity. -/
theorem energy_block (kernel distance : ℝ) :
    2 * distance * kernel = lengthEntry (2 * kernel) 0 0 0 distance 0 0 0 := by
  unfold lengthEntry
  ring

theorem energy_gradient_block (kernel h distance groupH : ℝ) :
    2 * distance * (kernel * h) - 2 * kernel * groupH =
      lengthEntry (2 * kernel * h) 0 (-2 * kernel) 0 distance 0 groupH 0 := by
  unfold lengthEntry
  ring

theorem gradient_energy_block (kernel g distance groupG : ℝ) :
    2 * distance * (-kernel * g) + 2 * kernel * groupG =
      lengthEntry (-2 * kernel * g) (2 * kernel) 0 0 distance groupG 0 0 := by
  unfold lengthEntry
  ring

theorem mixed_block (kernel value g h distance groupG groupH groupM : ℝ) :
    2 * distance * value + kernel *
      (2 * groupG * h + 2 * g * groupH - 4 * groupM) =
      lengthEntry (2 * value) (2 * kernel * h) (2 * kernel * g) (-4 * kernel)
        distance groupG groupH groupM := by
  unfold lengthEntry
  ring

/-- Frobenius contraction commutes with grouping, with no symmetry or
positivity requirement on the likelihood weight. -/
theorem grouped_frobenius (owner : t → g) (derivative : t → Matrix c d ℝ)
    (weight : Matrix c d ℝ) (group : g) :
    (∑ row, ∑ col, weight row col *
      bucket owner (fun i => derivative i row col) group) =
      bucket owner (fun i => ∑ row, ∑ col,
        weight row col * derivative i row col) group := by
  unfold bucket
  simp_rw [Finset.mul_sum]
  calc
    (∑ row, ∑ col, ∑ i, weight row col *
      (if owner i = group then derivative i row col else 0)) =
      ∑ row, ∑ i, ∑ col, weight row col *
        (if owner i = group then derivative i row col else 0) := by
          apply Finset.sum_congr rfl
          intro row _
          exact Finset.sum_comm
    _ = ∑ i, ∑ row, ∑ col, weight row col *
        (if owner i = group then derivative i row col else 0) := Finset.sum_comm
    _ = ∑ i, if owner i = group then
        ∑ row, ∑ col, weight row col * derivative i row col else 0 := by
          apply Finset.sum_congr rfl
          intro i _
          by_cases h : owner i = group <;> simp [h]

/-- A quadratic contraction is the Frobenius product with an outer weight. -/
theorem grouped_quadratic (owner : t → g) (derivative : t → Matrix c d ℝ)
    (left : c → ℝ) (right : d → ℝ) (group : g) :
    (∑ row, ∑ col, (left row * right col) *
      bucket owner (fun i => derivative i row col) group) =
      bucket owner (fun i => ∑ row, ∑ col,
        (left row * right col) * derivative i row col) group :=
  grouped_frobenius owner derivative (fun row col => left row * right col) group

/-- Diagonal extraction preserves each group's derivative sum. -/
theorem grouped_diagonal (owner : t → g) (derivative : t → Matrix c c ℝ)
    (group : g) (channel : c) :
    (fun row col => bucket owner (fun i => derivative i row col) group) channel channel =
      bucket owner (fun i => derivative i channel channel) group := rfl

/-- Regrouping errors combine as absolute bounds, including cancellation.
The two assumed bounds must include each actual floating-point operation. -/
theorem reduction_difference_bound (fine grouped exact fineBound groupBound : ℝ)
    (hf : |fine - exact| ≤ fineBound) (hg : |grouped - exact| ≤ groupBound) :
    |grouped - fine| ≤ groupBound + fineBound := by
  calc
    |grouped - fine| = |(grouped - exact) + (exact - fine)| := by ring_nf
    _ ≤ |grouped - exact| + |exact - fine| := abs_add _ _
    _ = |grouped - exact| + |fine - exact| := by rw [abs_sub_comm exact fine]
    _ ≤ groupBound + fineBound := add_le_add hg hf

end
end GprOptim.GroupedPair
