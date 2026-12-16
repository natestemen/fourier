import Fourier.FiniteExterior
import Fourier.Plateau

/-!
# Charges of exterior calls in a recursive frame

The gate charge sums the capacities of all calls. Scratch depends on
their maximum, since the work pool is reused. A mode charge includes
the fixed number of record sorts in the reduction to exterior coordinates.
This module derives a `Local` bill for these operations alone. A frame's
other reversible work, direct bases and suspended registers are separate.
-/

noncomputable section
namespace Fourier.ExteriorRates

open Finset Layout PanelScale FiniteExterior

/-- Uniform prices for the reversible templates and projective words. -/
structure Prices where
  boolean : ℕ
  synth : ℕ
  scratch : ℕ

namespace Prices
variable (c : Prices)

/-- Include a fixed number of bitonic sorts on the coordinate records. -/
def gates (a : Plan) :=
  c.boolean * (a.booleanGates + a.K * a.D ^ 3) + c.synth * a.synthGates
def live (a : Plan) := c.scratch * (a.tape + a.K * a.D ^ 3)
def G := c.boolean * (10^15 + 1) + c.synth * 10^9
def M := c.scratch * (10^13 + 1)

theorem per_call (a : Plan) :
    c.gates a ≤ c.G * a.K * a.D ^ 7 ∧ c.live a ≤ c.M * a.K * a.D ^ 5 := by
  obtain ⟨hg, hs⟩ := a.resources c.boolean c.synth c.scratch
  have h3 (j : ℕ) (hj : 3 ≤ j) : a.K * a.D ^ 3 ≤ a.K * a.D ^ j :=
    Nat.mul_le_mul_left _ (Nat.pow_le_pow_right a.size_pos hj)
  unfold gates G live M
  constructor
  · linarith only [hg, Nat.mul_le_mul_left c.boolean (h3 7 (by decide))]
  · linarith only [hs, Nat.mul_le_mul_left c.scratch (h3 5 (by decide))]

end Prices

/-- Coordinates, modes and the allowance for nested deletion calls. -/
structure Encoding (n p r : ℕ) (a : Plan) : Prop where
  modes : a.K + 1 ≤ 8 * (n + 1)
  coords : a.d ≤ 3 * sizeBits n
  precision : a.r ≤ slotBits n p r + sizeBits n

variable {n p r b N : ℕ}

theorem Encoding.bound {a : Plan} (h : Encoding n p r a) :
    a.D ≤ 8 * (sizeBits n + slotBits n p r) := by
  have hw : width a.K ≤ 3 + ceilLog (n + 1) := by
    apply ceilLog_le_iff.mpr
    rw [pow_add]
    exact h.modes.trans (Nat.mul_le_mul_left 8 (ceilLog_cover _))
  obtain ⟨_, hd, hr⟩ := h
  unfold sizeBits at hd hr ⊢
  unfold Plan.D
  omega

variable {ι κ : Type*}

/-- A collection of calls in any chronological order. The coefficient
accounts for the number of encounters and bands. -/
structure Volume (b N : ℕ) (c : ℝ) (s : Finset ι) (a : ι → Plan) : Prop where
  nonneg : 0 ≤ c
  total : (∑ i ∈ s, ((a i).K : ℝ)) ≤ b * Z b N * c
  peak : ∀ i ∈ s, ((a i).K : ℝ) ≤ Z b N ^ 2 * c

variable {s : Finset ι} {a : ι → Plan} {c d : ℝ}

theorem Volume.add {u : Finset κ} {v : κ → Plan}
    (h : Volume b N c s a) (h' : Volume b N d u v) :
    Volume b N (c+d) (s.disjSum u) (Sum.elim a v) := by
  refine ⟨add_nonneg h.nonneg h'.nonneg, ?_, ?_⟩
  · rw [sum_disjSum, mul_add]
    exact add_le_add h.total h'.total
  · intro i hi
    rcases mem_disjSum.mp hi with ⟨j, hj, rfl⟩ | ⟨j, hj, rfl⟩
    · exact (h.peak j hj).trans (mul_le_mul_of_nonneg_left
        (le_add_of_nonneg_right h'.nonneg) (sq_nonneg _))
    · exact (h'.peak j hj).trans (mul_le_mul_of_nonneg_left
        (le_add_of_nonneg_left h.nonneg) (sq_nonneg _))

/-- Group by encounters, retaining the same scratch allocation on each. -/
theorem Volume.encounters {τ : ι → Type*} {sets : (i : ι) → Finset (τ i)}
    {plans : Sigma τ → Plan} (h : ∀ i ∈ s,
      Volume b N c (sets i) (fun j => plans ⟨i,j⟩))
    (hc : 0 ≤ c) (hd : 1 ≤ d) (hcount : (s.card : ℝ) ≤ d) :
    Volume b N (d * c) (s.sigma sets) plans := by
  have hd' : 0 ≤ d := by linarith
  refine ⟨mul_nonneg hd' hc, ?_, ?_⟩
  · rw [sum_sigma]
    apply le_trans (sum_le_sum fun i hi => (h i hi).total)
    rw [sum_const, nsmul_eq_mul]
    have hz : 0 ≤ Z b N := by unfold Z; positivity
    exact (mul_le_mul_of_nonneg_right hcount (by positivity)).trans_eq (by ring)
  · rintro ⟨i,j⟩ hij
    obtain ⟨hi,hj⟩ := mem_sigma.mp hij
    exact ((h i hi).peak j hj).trans (mul_le_mul_of_nonneg_left
      (le_mul_of_one_le_left hc hd) (sq_nonneg _))

def layoutFactor (b : ℕ) : ℝ := ((t b ^ 4 * J (t b) ^ 2 : ℕ) : ℝ)

/-- The sum and maximum of the actual normalized word schedules give
the gate and scratch fields of the recursive ledger. -/
theorem Volume.localBill (h : Volume b N c s a) (cost : Prices) (kind : Kind)
    (hb : 0 < b) (hN : N ≤ 2*n) (hr : r ≤ b^10)
    (enc : ∀ i ∈ s, Encoding n p r (a i)) {A : ℝ} (hA : 0 ≤ A)
    (hc : c ≤ A * layoutFactor b) :
    Local n p (A * cost.G * 8^7) (A * cost.M * 8^6) ⟨kind,b⟩ N r
      (∑ i ∈ s, cost.gates (a i)) (s.sup (fun i => cost.live (a i))) := by
  let w := sizeBits n + slotBits n p r
  have hw : 1 ≤ w := by unfold w sizeBits; omega
  have hz : 0 ≤ Z b N := by unfold Z; positivity
  refine ⟨hb, hN, hr, ?_, ?_⟩
  · change ((∑ i ∈ s, cost.gates (a i) : ℕ) : ℝ) ≤
      q b * (N : ℝ) ^ (3/10 : ℝ) * _ * localLog n p b r 7
    rw [Nat.cast_sum, ← work hb]
    calc
      _ ≤ ∑ i ∈ s, ((a i).K : ℝ) * (cost.G * ((8 * w : ℕ) : ℝ) ^ 7) := by
        apply sum_le_sum
        intro i hi
        have hg := (cost.per_call (a i)).1.trans
          (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (enc i hi).bound 7))
        apply le_trans (Nat.cast_le.mpr hg)
        unfold w; push_cast; exact le_of_eq (by ring)
      _ = (∑ i ∈ s, ((a i).K : ℝ)) * (cost.G * ((8 * w : ℕ) : ℝ)^7) := (sum_mul ..).symm
      _ ≤ b * Z b N * (A * layoutFactor b) * (cost.G * ((8 * w : ℕ) : ℝ)^7) :=
        mul_le_mul_of_nonneg_right (h.total.trans
          (mul_le_mul_of_nonneg_left hc (by positivity))) (by positivity)
      _ = _ := by unfold localLog layoutFactor w; push_cast; ring
  · change ((s.sup (fun i => cost.live (a i)) : ℕ) : ℝ) ≤
      z b * (N : ℝ) ^ (3/5 : ℝ) * _ * localLog n p b r 6
    rw [← space]
    by_cases hs : s.Nonempty
    · obtain ⟨i, hi, hs'⟩ := exists_mem_eq_sup s hs (fun i => cost.live (a i))
      rw [hs']
      have hw' : (a i).D^5 ≤ (8 * w)^6 :=
        (Nat.pow_le_pow_left (enc i hi).bound _).trans
          (Nat.pow_le_pow_right (by omega) (by decide))
      have hm := (cost.per_call (a i)).2.trans (Nat.mul_le_mul_left _ hw')
      apply le_trans (Nat.cast_le.mpr hm)
      rw [Nat.cast_mul, Nat.cast_mul, Nat.cast_pow]
      apply le_trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
        ((h.peak i hi).trans (mul_le_mul_of_nonneg_left hc (sq_nonneg _)))
        (Nat.cast_nonneg cost.M)) (by positivity))
      exact le_of_eq (by unfold localLog layoutFactor w; push_cast; ring)
    · rw [not_nonempty_iff_eq_empty.mp hs, sup_empty, Nat.bot_eq_zero, Nat.cast_zero]
      exact mul_nonneg (mul_nonneg (sq_nonneg _) (mul_nonneg (mul_nonneg hA
        (Nat.cast_nonneg cost.M)) (by norm_num)))
        (mul_nonneg (Nat.cast_nonneg _) (pow_nonneg (Nat.cast_nonneg _) _))

/-! ## Geometry of a single primary encounter -/

/-- Slab expansion of the two axes of a grid rectangle. -/
theorem dyadic_cells {j k rows cols m w : ℕ} (hjk : j ≤ k) (hm : 1 ≤ m)
    (hr : rows ≤ (2*m + 1) * 2 ^ j) (hc : cols ≤ (2*m + 1) * (w / 2 ^ k)) :
    rows * cols ≤ 9 * m ^ 2 * w := by
  have h1 : 2^j * (w / 2^k) ≤ w :=
    (Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide) hjk)).trans (Nat.mul_div_le _ _)
  calc
    _ ≤ ((2*m + 1) * 2 ^ j) * ((2*m + 1) * (w / 2 ^ k)) := Nat.mul_le_mul hr hc
    _ = (2*m + 1)^2 * (2 ^ j * (w / 2 ^ k)) := by ring
    _ ≤ (3*m)^2 * w := Nat.mul_le_mul (Nat.pow_le_pow_left (by omega) _) h1
    _ = _ := by ring

/-- Full-grid rectangles use the area-`b` open-cell capacity. -/
theorem grid_cells (hb : 0 < b) (hc : 1 ≤ c) (hd : 0 ≤ d)
    (hcard : (s.card : ℝ) ≤ c * b)
    (hm : ∀ i ∈ s, ((a i).K : ℝ) ≤ d * Real.sqrt b) :
    Volume b b (c*d) s a := by
  have hc' : 0 ≤ c := by linarith
  refine ⟨mul_nonneg hc' hd, ?_, ?_⟩
  · rw [grid]
    apply le_trans (sum_le_card_nsmul s _ _ hm)
    rw [nsmul_eq_mul]
    exact (mul_le_mul_of_nonneg_right hcard (by positivity)).trans_eq (by ring)
  · intro i hi
    rw [grid, Real.sq_sqrt (by positivity)]
    have hb' : (1 : ℝ) ≤ b := by exact_mod_cast hb
    have hs : Real.sqrt b ≤ (b : ℝ) := Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith⟩
    refine (hm i hi).trans ?_
    calc
      _ ≤ d * b := mul_le_mul_of_nonneg_left hs hd
      _ ≤ c * (d * b) := le_mul_of_one_le_left (by positivity) hc
      _ = _ := by ring

/-- Two mixed bands. Pay the actual sum of the incident capacities,
even if a very long piece meets many short ones. -/
theorem mixed_cells {u : Finset κ} {plans : ι × κ → Plan}
    (h : 0 < b) (hn : b ≤ N) (hz : Z b N ≤ b)
    (H : ℝ) (hh : 1 ≤ H) (hd : 0 ≤ d) (rlen : ι → ℕ) (clen : κ → ℕ)
    (hr : (s.card : ℝ) ≤ H * Z b N) (hc : (u.card : ℝ) ≤ H * Z b N)
    (hs : (∑ i ∈ s, (rlen i : ℝ)) ≤ H * b)
    (ht : (∑ j ∈ u, (clen j : ℝ)) ≤ H * b)
    (hm : ∀ i ∈ s, ∀ j ∈ u, ((plans (i,j)).K : ℝ) ≤ d * (1 + rlen i + clen j)) :
    Volume b N (3 * H^2 * d) (s ×ˢ u) plans := by
  have hH : 0 ≤ H := by linarith
  have hx := Z_pos h (h.trans_le hn)
  have hb : (1 : ℝ) ≤ b := by exact_mod_cast h
  refine ⟨by positivity, ?_, ?_⟩
  · rw [sum_product]
    apply le_trans (sum_le_sum fun i hi => sum_le_sum fun j hj => hm i hi j hj)
    simp only [← Finset.mul_sum, sum_add_distrib, sum_const, nsmul_eq_mul, mul_one]
    have hsb : (s.card : ℝ) ≤ H * b := hr.trans (mul_le_mul_of_nonneg_left hz hH)
    calc
      _ ≤ d * (H * b * (H * Z b N) + H * Z b N * (H * b) + H * Z b N * (H * b)) := by
        exact mul_le_mul_of_nonneg_left (add_le_add (add_le_add
          (mul_le_mul hsb hc (by positivity) (by positivity))
          (mul_le_mul hc hs (by positivity) (by positivity)))
          (mul_le_mul hr ht (by positivity) (by positivity))) hd
      _ = _ := by ring
  · rintro ⟨i,j⟩ hij
    obtain ⟨hi,hj⟩ := mem_product.mp hij
    apply (hm i hi j hj).trans
    have hi' : (rlen i : ℝ) ≤ H * b :=
      (single_le_sum (f := fun k => (rlen k : ℝ)) (fun _ _ => by positivity) hi).trans hs
    have hj' : (clen j : ℝ) ≤ H * b :=
      (single_le_sum (f := fun k => (clen k : ℝ)) (fun _ _ => by positivity) hj).trans ht
    have h1 : (1 : ℝ) ≤ H * b := hb.trans (le_mul_of_one_le_left (by positivity) hh)
    calc
      _ ≤ d * (H * b + H * b + H * b) := by gcongr
      _ = d * (3 * H * b) := by ring
      _ ≤ d * (3 * H^2 * Z b N ^ 2) := by
        have h2 : H ≤ H^2 := by nlinarith
        have h3 := above hn
        gcongr
      _ = _ := by ring

/-- The two virtual sweeps. The condition on `l` includes upward rounding. -/
theorem virtual_cells {l : ℕ} (hb : 0 < b) (hn : 0 < N)
    (hc : 1 ≤ c) (hd : 0 ≤ d)
    (hl : (l : ℝ) * Real.sqrt N ≤ 2 * Z b N ^ 2) (hl' : 1 ≤ l)
    (hcard : (s.card : ℝ) * Z b N ≤ c * b * l)
    (hm : ∀ i ∈ s, ((a i).K : ℝ) ≤ d * Real.sqrt N) :
    Volume b N (2 * c * d) s a := by
  have hx := Z_pos hb hn
  have hc' : 0 ≤ c := by linarith
  refine ⟨by positivity, ?_, ?_⟩
  · apply le_trans (sum_le_card_nsmul s _ _ hm)
    rw [nsmul_eq_mul]
    apply le_of_mul_le_mul_right _ hx
    calc
      _ = s.card * Z b N * (d * Real.sqrt N) := by ring
      _ ≤ c * b * l * (d * Real.sqrt N) := by gcongr
      _ = c * b * d * (l * Real.sqrt N) := by ring
      _ ≤ c * b * d * (2 * Z b N ^ 2) := by gcongr
      _ = _ := by ring
  · intro i hi
    have hs : Real.sqrt N ≤ 2 * Z b N ^ 2 :=
      (le_mul_of_one_le_left (by positivity) (by exact_mod_cast hl' : (1:ℝ) ≤ l)).trans hl
    calc
      _ ≤ d * Real.sqrt N := hm i hi
      _ ≤ d * (2 * Z b N ^ 2) := by gcongr
      _ ≤ c * (d * (2 * Z b N ^ 2)) := le_mul_of_one_le_left (by positivity) hc
      _ = _ := by ring

/-- Upward rounding of the virtual suffix retains the sweep bound. -/
theorem virtual_length (hb : 0 < b) (hn : 0 < N) :
    1 ≤ ⌈L b N⌉₊ ∧ (⌈L b N⌉₊ : ℝ) * Real.sqrt N ≤ 2 * Z b N ^ 2 := by
  have hx := Z_pos hb hn
  have hN : (1:ℝ) ≤ N := by exact_mod_cast hn
  have hs : Real.sqrt N ≤ Z b N ^ 2 := by
    rw [space, Real.sqrt_eq_rpow]
    have h1 : 1 ≤ z b := Real.one_le_rpow (by exact_mod_cast hb) (by norm_num)
    exact (Real.rpow_le_rpow_of_exponent_le hN (by norm_num : (1/2:ℝ) ≤ 3/5)).trans
      (le_mul_of_one_le_left (by positivity) h1)
  have hr : 0 < Real.sqrt N := by positivity
  have hl : 0 < L b N := by unfold L; positivity
  refine ⟨Nat.ceil_pos.mpr hl, ?_⟩
  apply (mul_le_mul_of_nonneg_right (Nat.ceil_lt_add_one hl.le).le hr.le).trans
  unfold L
  rw [add_mul, div_mul_cancel₀ _ hr.ne', one_mul]
  linarith only [hs]

/-- A secondary exchange uses the uniform corner cap for its two
incident strips. `PanelScale.corners` supplies exactly these two hypotheses. -/
theorem active_cells (hb : 0 < b) (hn : b ≤ N) (hc : 1 ≤ c) (hd : 0 ≤ d)
    (hcard : (s.card : ℝ) ≤ c * b) (left right : ι → ℕ)
    (hl : ∀ i ∈ s, (left i : ℝ) ≤ 3 * Z b N)
    (hr : ∀ i ∈ s, (right i : ℝ) ≤ 3 * Z b N)
    (hm : ∀ i ∈ s, ((a i).K : ℝ) ≤ d * (1 + (left i + 1) + (right i + 1))) :
    Volume b N (9 * c * d) s a := by
  have hx := Z_pos hb (hb.trans_le hn)
  have h1 : 1 ≤ Z b N := by
    have h2 : (1:ℝ) ≤ b := by exact_mod_cast hb
    nlinarith [above hn]
  have hc' : 0 ≤ c := by linarith
  have hcap : ∀ i ∈ s, ((a i).K : ℝ) ≤ d * (9 * Z b N) := by
    intro i hi
    exact (hm i hi).trans (mul_le_mul_of_nonneg_left
      (by linarith only [hl i hi, hr i hi, h1]) hd)
  refine ⟨by positivity, ?_, ?_⟩
  · apply le_trans (sum_le_card_nsmul s _ _ hcap)
    rw [nsmul_eq_mul]
    exact (mul_le_mul_of_nonneg_right hcard (by positivity)).trans_eq (by ring)
  · intro i hi
    calc
      _ ≤ d * (9 * Z b N) := hcap i hi
      _ ≤ d * (9 * Z b N ^ 2) := mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left (by nlinarith) (by norm_num)) hd
      _ ≤ c * (d * (9 * Z b N ^ 2)) := le_mul_of_one_le_left (by positivity) hc
      _ = _ := by ring

/-! ## From the public encounter loops to a local bill -/

/-- All primary encounters use at most `(chunks * t)^2` iterations.
Together with the per-encounter factor `(t J)^2` this gives the exact
logarithmic overhead used by `Fourier.Local`. -/
theorem frame {τ : ι → Type*} {sets : (i : ι) → Finset (τ i)}
    {plans : Sigma τ → Plan} (cost : Prices) (kind : Kind)
    (hb : 0 < b) (sched : Schedule b) (hn : N ≤ 2*n) (hr : r ≤ b^10)
    (hc : 0 ≤ c) (hcount : s.card ≤ (chunks b * t b)^2)
    (vol : ∀ i ∈ s, Volume b N (c * (((t b * J (t b) : ℕ) : ℝ)^2))
      (sets i) (fun j => plans ⟨i,j⟩))
    (enc : ∀ i ∈ s.sigma sets, Encoding n p r (plans i)) :
    Local n p ((4 * (M : ℝ)^2 * c) * cost.G * 8^7) ((4 * (M : ℝ)^2 * c) * cost.M * 8^6)
      ⟨kind,b⟩ N r (∑ i ∈ s.sigma sets, cost.gates (plans i))
      ((s.sigma sets).sup (fun i => cost.live (plans i))) := by
  have hs : s.card ≤ (2 * M * t b)^2 := hcount.trans
    (Nat.pow_le_pow_left (Nat.mul_le_mul_right _ sched.chunk_count) _)
  have h1 : 1 ≤ (2 * M * t b)^2 := by
    have ht : 0 < t b := Nat.lt_of_lt_of_le (by decide) sched.t_min
    have hm : 0 < M := Nat.pow_pos (by decide)
    exact Nat.pow_pos (Nat.mul_pos (Nat.mul_pos (by decide) hm) ht)
  have h' := Volume.encounters vol (mul_nonneg hc (sq_nonneg _))
    (by exact_mod_cast h1 : (1:ℝ) ≤ (((2 * M * t b)^2 : ℕ) : ℝ)) (by exact_mod_cast hs)
  refine h'.localBill cost kind hb hn hr enc (mul_nonneg
    (mul_nonneg (by norm_num) (sq_nonneg _)) hc) ?_
  unfold layoutFactor
  push_cast
  exact le_of_eq (by ring)

/-- Grid specialization with only the public dyadic axis counts and
a per-cell open-boundary capacity hypothesis. All exterior calls are
counted, including masked calls. -/
theorem grid_bill {τ : ι → Type*} {sets : (i : ι) → Finset (τ i)}
    {plans : Sigma τ → Plan} (cost : Prices) (hb : 0 < b) (sched : Schedule b)
    (hn : b ≤ 2*n) (hr : r ≤ b^10) (hd : 0 ≤ d)
    (hcount : s.card ≤ (chunks b * t b)^2)
    (axes : ∀ i ∈ s, ∃ j k rows cols : ℕ, j ≤ k ∧
      rows ≤ (2 * J (t b) + 1) * 2 ^ j ∧
      cols ≤ (2 * J (t b) + 1) * (w b / 2 ^ k) ∧ (sets i).card ≤ rows * cols)
    (modes : ∀ i ∈ s.sigma sets, ((plans i).K : ℝ) ≤ d * Real.sqrt b)
    (enc : ∀ i ∈ s.sigma sets, Encoding n p r (plans i)) :
    Local n p ((4 * (M : ℝ)^2 * (9*d)) * cost.G * 8^7)
      ((4 * (M : ℝ)^2 * (9*d)) * cost.M * 8^6)
      ⟨.grid,b⟩ b r (∑ i ∈ s.sigma sets, cost.gates (plans i))
      ((s.sigma sets).sup (fun i => cost.live (plans i))) := by
  refine frame cost .grid hb sched hn hr (mul_nonneg (by norm_num) hd) hcount ?_ enc
  intro i hi
  obtain ⟨j,k,rows,cols,hjk,hrow,hcol,hcard⟩ := axes i hi
  have ht : 1 ≤ t b := Nat.le_trans (by decide) sched.t_min
  have hj := ht.trans sched.jt
  have htj : 1 ≤ t b * J (t b) := Nat.mul_pos ht hj
  have hbig : 1 ≤ 9 * (t b * J (t b))^2 := Nat.mul_pos (by decide) (Nat.pow_pos htj)
  have hw : w b ≤ b := Nat.div_le_self _ _
  have hx := hcard.trans (dyadic_cells hjk hj hrow hcol)
  have hc : (sets i).card ≤ 9 * (t b * J (t b))^2 * b :=
    hx.trans (Nat.mul_le_mul (Nat.mul_le_mul_left _
      (Nat.pow_le_pow_left (Nat.le_mul_of_pos_left _ ht) _)) hw)
  rw [show 9 * d * (((t b * J (t b) : ℕ) : ℝ)^2) =
    (9 * (((t b * J (t b) : ℕ) : ℝ)^2)) * d by ring]
  exact grid_cells hb (by exact_mod_cast hbig) hd (by exact_mod_cast hc)
    (fun j hj' => modes ⟨i,j⟩ (mem_sigma.mpr ⟨hi,hj'⟩))

end Fourier.ExteriorRates
