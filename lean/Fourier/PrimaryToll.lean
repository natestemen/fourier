import Fourier.PrimaryHitCounts

/-!
# The entire pending register reduces to the transported bit table

The surviving central coefficient has exactly the sign given by the
sum of products of the two band counts in each column. Any discrepancy
in a transported bit makes the whole coefficient zero.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open UnitGrid Young Young.Cut.Panel Edge Finset
variable {g h : Geometry} {r q j : ℕ} {Z : Plan r} {z w : List RectangleSchedule.Cell}
  (s : g.Opposite r q) (t : h.Opposite r q) (x : g.Seam r q j) (y : h.Seam r q j)

def Transit (Z : Plan r) (u : BitTable z) (v : BitTable w) (j q : ℕ) :=
  ∀ l, j ≤ l → l < q → ∀ i : Fin r, booked v ((Z.perm i).val,l) = booked u (i.val,l)

def hitPhase (Z : Plan r) (u : BitTable z) (j q : ℕ) : ℂ :=
  (-1 : ℂ) ^ (∑ l ∈ Ico j q, pairHits Z u l)

theorem transit_next (Z : Plan r) (hj : j < q) :
    Transit Z x.bits y.bits j q ↔
      (∀ i : Fin r, booked y.bits ((Z.perm i).val,j) = booked x.bits (i.val,j)) ∧
      Transit Z (following s hj x).bits (following t hj y).bits (j+1) q := by
  constructor
  · intro h
    refine ⟨h j le_rfl hj,fun l lo up i => ?_⟩
    rw [x.later_hit s hj i.isLt lo up,y.later_hit t hj (Z.perm i).isLt lo up]
    exact h l (by omega) up i
  · rintro ⟨here,later⟩ l lo up i
    rcases lo.eq_or_lt with e|lt
    · subst l; exact here i
    rw [← x.later_hit s hj i.isLt lt up,← y.later_hit t hj (Z.perm i).isLt lt up]
    exact later _ lt up _

theorem phase_next (Z : Plan r) (hj : j < q) :
    hitPhase Z x.bits j q =
      (-1 : ℂ)^crosses (x.bands.physical Z) ((following s hj x).bands.physical Z) *
        hitPhase Z (following s hj x).bits (j+1) q := by
  rw [hitPhase,hitPhase,sum_eq_sum_Ico_succ_bot hj,pow_add,x.pair_hits s Z hj]
  apply congrArg ((-1 : ℂ)^pairHits Z x.bits j * ·)
  apply congrArg ((-1 : ℂ)^·)
  refine sum_congr rfl fun l hl => ?_
  obtain ⟨lo,up⟩ := mem_Ico.mp hl
  have same {a b : ℕ} (hi : b ≤ r) :
      (∑ i ∈ Ico a b, booked x.bits (i,l)) =
        ∑ i ∈ Ico a b, booked (following s hj x).bits (i,l) :=
    sum_congr rfl fun _ h => (x.later_hit s hj ((mem_Ico.mp h).2.trans_le hi) lo up).symm
  exact congrArg₂ (· * ·) (same (Z.bc.trans Z.fit)) (same Z.fit)

variable (e : Exchanged g h Z q)

include e in
theorem toll_eq {j : ℕ} (hj : j ≤ q) (x : g.Seam r q j) (y : h.Seam r q j) :
    toll s t Z x y = if Transit Z x.bits y.bits j q then hitPhase Z x.bits j q else 0 := by
  rcases hj.eq_or_lt with he|lt
  · subst j
    have hz : Transit Z x.bits y.bits q q := fun _ a b _ => (b.not_ge a).elim
    rw [toll,dif_neg (lt_irrefl q),if_pos (e.last_follows x y),if_pos hz]
    simp [hitPhase]
  have ih := toll_eq lt (following s lt x) (following t lt y)
  have next := transit_next s t x y Z lt
  rw [toll,dif_pos lt,ih,if_congr next rfl rfl]
  by_cases right : Transit Z (following s lt x).bits (following t lt y).bits (j+1) q
  · have ok : (following s lt x).bands.Follows (following t lt y).bands Z := by
      by_contra bad
      rw [if_pos right,toll_zero s t _ _ bad] at ih
      exact (pow_ne_zero _ (neg_ne_zero.mpr (one_ne_zero : (1:ℂ) ≠ 0))) ih.symm
    rw [if_pos right,if_congr (Exchanged.test_widths s t x y e lt ok) rfl rfl]
    rw [phase_next s x Z lt]
    split
    · rename_i h; rw [if_pos ⟨h,right⟩]
    · rename_i h; rw [if_neg (fun z => h z.1),zero_mul]
  · rw [if_neg right,mul_zero,if_neg (fun h => right h.2)]
termination_by q-j
decreasing_by omega

end Fourier.RectangleSchedule.Geometry
