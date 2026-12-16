import Fourier.FiniteExterior

/-!
# Stability of coherent probability rotations

Compare the two columns of the real rotation directly. This avoids inverse
trigonometric derivatives at endpoints. The input can have arbitrary
complex amplitude in both target branches, with all other registers
(including a reference) forming the control index.
-/

noncomputable section
namespace Fourier.ExteriorAngles

open FiniteExterior

/-- Relative accuracy including the exact-zero case. -/
def Rel (e x y : ℝ) := 0 ≤ x ∧ |y - x| ≤ e * x

namespace Rel

variable {x y z w e f : ℝ}

theorem interval (h : Rel e x y) : (1-e)*x ≤ y ∧ y ≤ (1+e)*x := by
  obtain ⟨hl, hu⟩ := abs_le.mp h.2
  constructor <;> linarith

theorem nonneg (h : Rel e x y) (he : e ≤ 1) : 0 ≤ y :=
  (mul_nonneg (sub_nonneg.mpr he) h.1).trans h.interval.1

theorem add (h : Rel e x y) (k : Rel e z w) : Rel e (x+z) (y+w) := by
  refine ⟨add_nonneg h.1 k.1, ?_⟩
  rw [show y+w-(x+z) = y-x+(w-z) by ring, mul_add]
  exact (abs_add_le _ _).trans (add_le_add h.2 k.2)

theorem weaken (h : Rel e x y) (he : e ≤ f) : Rel f x y :=
  ⟨h.1, h.2.trans (mul_le_mul_of_nonneg_right he h.1)⟩

theorem product (h : Rel e x y) (k : Rel f z w) (he : e ≤ 1) (hf : f ≤ 1)
    (he' : 0 ≤ e) (hf' : 0 ≤ f) : Rel (e + f + e*f) (x*z) (y*w) := by
  refine ⟨mul_nonneg h.1 k.1, abs_le.mpr ⟨?_, ?_⟩⟩
  · have hlo := mul_le_mul h.interval.1 k.interval.1
      (mul_nonneg (sub_nonneg.mpr hf) k.1) (h.nonneg he)
    linarith only [hlo, mul_nonneg (mul_nonneg he' hf') (mul_nonneg h.1 k.1)]
  · have hhi := mul_le_mul h.interval.2 k.interval.2 (k.nonneg hf)
      ((h.nonneg he).trans h.interval.2)
    linarith only [hhi]

theorem scale (h : Rel e x y) (hz : 0 ≤ z) : Rel e (x*z) (y*z) := by
  refine ⟨mul_nonneg h.1 hz, ?_⟩
  rw [← sub_mul, abs_mul, abs_of_nonneg hz, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right h.2 hz

theorem root (h : Rel e x y) (he' : e ≤ 1) :
    |Real.sqrt y - Real.sqrt x| ≤ e * Real.sqrt x := by
  have hy := h.nonneg he'
  by_cases hx : x = 0
  · have h0 : y = 0 := by have := h.interval.2; subst x; linarith
    simp [hx, h0]
  have hx' := lt_of_le_of_ne h.1 (Ne.symm hx)
  apply le_of_mul_le_mul_right _ (Real.sqrt_pos.mpr hx')
  calc
    _ ≤ |Real.sqrt y - Real.sqrt x| * (Real.sqrt y + Real.sqrt x) :=
      mul_le_mul_of_nonneg_left (le_add_of_nonneg_left (Real.sqrt_nonneg _)) (abs_nonneg _)
    _ = |y-x| := by
      rw [← abs_of_nonneg (add_nonneg (Real.sqrt_nonneg y) (Real.sqrt_nonneg x)),
        ← abs_mul, mul_comm, ← sq_sub_sq, Real.sq_sqrt hy, Real.sq_sqrt h.1]
    _ ≤ e*x := h.2
    _ = _ := by rw [mul_assoc, ← sq, Real.sq_sqrt h.1]

theorem quotient (h : Rel e x y) (k : Rel e z w) (hz : 0 < z)
    (he : 0 ≤ e) (he' : e ≤ 1/2) : Rel (4*e) (x/z) (y/w) := by
  have hw : z/2 ≤ w := by
    have := k.interval.1
    nlinarith
  have hw' : 0 < w := by linarith
  refine ⟨div_nonneg h.1 hz.le, ?_⟩
  rw [div_sub_div _ _ hw'.ne' hz.ne', abs_div, abs_of_pos (mul_pos hw' hz),
    div_le_iff₀ (mul_pos hw' hz)]
  rw [show y*z-w*x = (y-x)*z + (z-w)*x by ring]
  apply (abs_add_le _ _).trans
  rw [abs_mul, abs_mul, abs_of_pos hz, abs_of_nonneg h.1, abs_sub_comm z w]
  apply (add_le_add (mul_le_mul_of_nonneg_right h.2 hz.le)
    (mul_le_mul_of_nonneg_right k.2 h.1)).trans
  rw [show 4*e*(x/z)*(w*z) = 4*e*x*w by field_simp]
  linarith only [mul_le_mul_of_nonneg_left hw (mul_nonneg he h.1)]

end Rel

/-- The two squared columns have unit total. Both can have a zero entry. -/
structure Split (e x y u v : ℝ) : Prop where
  first : Rel e x u
  second : Rel e y v
  total : x + y = 1
  rounded : u + v = 1

variable (a : Plan)

/-- Nonempty node. A zero child stays exactly zero under the relative bound. -/
theorem tree {x y u v : ℝ} (hx : Rel (a.u/16) x u) (hy : Rel (a.u/16) y v)
    (hp : 0 < x+y) :
    Split (4*a.u) (x/(x+y)) (y/(x+y)) (u/(u+v)) (v/(u+v)) := by
  have hu : 0 ≤ a.u := Fourier.tol_nonneg _
  have hs := a.unit_small
  have h := hx.add hy
  have hpos : 0 < u + v :=
    lt_of_lt_of_le (mul_pos (by linarith) hp) h.interval.1
  refine ⟨(hx.quotient h hp (by positivity) (by linarith)).weaken (by linarith),
    (hy.quotient h hp (by positivity) (by linarith)).weaken (by linarith), ?_, ?_⟩
  · rw [← add_div, div_self hp.ne']
  · rw [← add_div, div_self hpos.ne']

/-- Absolute precision of the public sine constant suffices since
`z₀ ≥ 1/9`. -/
theorem public_factor {z z' : ℝ} (hz : 1/9 ≤ z)
    (h : |z' - z^2| ≤ tol (a.b + 8)) : Rel a.u (z^2) z' := by
  have ht : tol (a.b + 8) = a.u / 256 := by
    unfold Plan.u tol
    rw [pow_add, div_div]; norm_num
  refine ⟨sq_nonneg _, h.trans ?_⟩
  rw [ht, div_eq_mul_one_div]
  exact mul_le_mul_of_nonneg_left (by nlinarith) (tol_nonneg _)

/-- The flag uses three factors before division by the exact squared gap.
The ideal probability is at most one half on the matched rectangles.
This makes the *complement* relatively stable too. -/
theorem flag {z z' x x' y y' gap : ℝ}
    (hz : Rel a.u z z') (hx : Rel (a.u/16) x x') (hy : Rel (a.u/16) y y')
    (hg : 0 ≤ gap) (hp : z*x*y*gap ≤ 1/2) :
    Split (4*a.u) (z*x*y*gap) (1-z*x*y*gap) (z'*x'*y'*gap) (1-z'*x'*y'*gap) := by
  have hu : 0 ≤ a.u := tol_nonneg _
  have hs := a.unit_small
  have h1 : Rel (2*a.u) (z*x) (z'*x') :=
    (hz.product hx (by linarith) (by linarith) hu (by positivity)).weaken (by nlinarith only [hs, hu])
  have h2 : Rel (4*a.u) (z*x*y*gap) (z'*x'*y'*gap) :=
    ((h1.product hy (by linarith) (by linarith) (by positivity) (by positivity)).weaken
      (by nlinarith only [hs, hu])).scale hg
  refine ⟨h2, ⟨by linarith, ?_⟩, by ring, by ring⟩
  rw [sub_sub_sub_cancel_left, abs_sub_comm]
  have hcomp : z*x*y*gap ≤ 1-z*x*y*gap := by linarith only [hp]
  exact h2.2.trans (mul_le_mul_of_nonneg_left hcomp (mul_nonneg (by norm_num) hu))

private theorem root_sq {x y e : ℝ} (hr : Rel e x y) (he : e ≤ 1) :
    (Real.sqrt y - Real.sqrt x)^2 ≤ e^2*x := by
  have h := pow_le_pow_left₀ (abs_nonneg _) (hr.root he) 2
  rw [sq_abs, mul_pow, Real.sq_sqrt hr.1] at h
  exact h

/-- Squared matrix distance for the two real coefficients. -/
theorem Split.distance {x y u v e : ℝ} (h : Split e x y u v) (he : e ≤ 1) :
    (Real.sqrt u - Real.sqrt x)^2 + (Real.sqrt v - Real.sqrt y)^2 ≤ e^2 := by
  apply (add_le_add (root_sq h.first he) (root_sq h.second he)).trans
  rw [← mul_add, h.total, mul_one]

private theorem pair (x y u v : ℝ) (z w : ℂ) :
    ‖((u : ℂ) * z - v * w) - (x * z - y * w)‖^2 +
    ‖((v : ℂ) * z + u * w) - (y * z + x * w)‖^2 =
    ((u-x)^2 + (v-y)^2) * (‖z‖^2 + ‖w‖^2) := by
  simp only [Complex.sq_norm, Complex.normSq_apply, Complex.add_re, Complex.add_im,
    Complex.sub_re, Complex.sub_im, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
    Complex.ofReal_im, zero_mul]
  ring

variable {ι : Type*} [Fintype ι]

abbrev Space (ι : Type*) := EuclideanSpace ℂ (ι × Bool)

def rotate (x y : ι → ℝ) (ψ : Space ι) : Space ι :=
  WithLp.toLp 2 fun i =>
    if i.2 then (Real.sqrt (x i.1) : ℂ) * ψ (i.1,true) - Real.sqrt (y i.1) * ψ (i.1,false)
    else (Real.sqrt (y i.1) : ℂ) * ψ (i.1,true) + Real.sqrt (x i.1) * ψ (i.1,false)

/-- One coherent rotation layer, with control-dependent probabilities.
No factor proportional to the number of labels or reference states appears. -/
theorem coherent {x y u v : ι → ℝ} (ψ : Space ι)
    (h : ∀ i, Split (4*a.u) (x i) (y i) (u i) (v i) ∨
      (ψ (i,true) = 0 ∧ ψ (i,false) = 0)) : dist (rotate u v ψ) (rotate x y ψ) ≤ 4*a.u * ‖ψ‖ := by
  have hu : 0 ≤ a.u := tol_nonneg _
  rw [dist_eq_norm_sub]
  apply le_of_sq_le_sq _ (by positivity)
  rw [mul_pow, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq,
    Fintype.sum_prod_type, Fintype.sum_prod_type, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  rw [Fintype.sum_bool, Fintype.sum_bool]
  simp only [PiLp.sub_apply, rotate, if_true, Bool.false_eq_true, if_false]
  rw [pair]
  rcases h i with hi | ⟨h₁,h₂⟩
  · exact mul_le_mul_of_nonneg_right (hi.distance (by linarith [a.unit_small])) (by positivity)
  · simp [h₁, h₂]

/-- Turn the two-stage estimate into a single promised rotation layer.
The implementation's angle-index error is the only gate approximation
used here. No mass guarantee is required off the ideal input support. -/
def layer (x y u v : ι → ℝ) (V : Space ι ≃ᵢ Space ι) (hzero : V 0 = 0)
    (index : ∀ ψ, dist (V ψ) (rotate u v ψ) ≤ (3 * a.u / 2) * ‖ψ‖) :
    Hybrid.Step (Space ι) where
  promise ψ := ∀ i, Split (4*a.u) (x i) (y i) (u i) (v i) ∨
    (ψ (i,true) = 0 ∧ ψ (i,false) = 0)
  ideal := rotate x y
  physical := V
  physical_zero := hzero
  ideal_norm ψ h := by
    have hs : ‖rotate x y ψ - rotate (fun _ => 0) (fun _ => 0) ψ‖^2 = ‖ψ‖^2 := by
      rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq,
        Fintype.sum_prod_type, Fintype.sum_prod_type]
      apply Finset.sum_congr rfl
      intro i _
      rw [Fintype.sum_bool, Fintype.sum_bool]
      simp only [PiLp.sub_apply, rotate, if_true, Bool.false_eq_true, if_false]
      rw [pair]
      rcases h i with hi | ⟨h₁,h₂⟩
      · rw [Real.sqrt_zero, sub_zero, sub_zero, Real.sq_sqrt hi.first.1,
          Real.sq_sqrt hi.second.1, hi.total, one_mul]
      · simp [h₁, h₂]
    have hz : rotate (fun _ => 0) (fun _ => 0) ψ = 0 := by ext i; simp [rotate]
    rw [hz, sub_zero] at hs
    exact le_antisymm (le_of_sq_le_sq hs.le (norm_nonneg _))
      (le_of_sq_le_sq hs.ge (norm_nonneg _))
  tolerance := 6*a.u + 3*a.u/2
  nonneg := by have : 0 ≤ a.u := tol_nonneg _; positivity
  accuracy ψ h := by
    have hu : 0 ≤ a.u := tol_nonneg _
    apply (dist_triangle _ (rotate u v ψ) _).trans
    apply (add_le_add (index ψ) (coherent a ψ h)).trans
    linarith only [mul_nonneg hu (norm_nonneg ψ)]

end Fourier.ExteriorAngles
