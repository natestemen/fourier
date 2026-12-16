import Fourier.PrimaryPlans

/-!
# Number of exterior precisions in a large panel

A slot is counted even when its gates are masked off. Attach each
meeting to its position in the primary traversal so that repeated
widths or repeated capacities cannot merge two slots.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Layout PanelScale Finset
set_option exponentiation.threshold 8192
variable {b N : ℕ}

theorem short_factors (sch : Schedule b) :
    6 * (t b * J (t b)) ≤ b ∧ chunks b * t b ≤ b := by
  have ht : 1 ≤ t b := Nat.le_trans (by decide) sch.t_min
  have hj : 1 ≤ J (t b) := ht.trans sch.jt
  have high := sch.wide
  have mid : t b * J (t b) ≤ J (t b)^2 := by
    rw [sq]
    exact Nat.mul_le_mul_right _ sch.jt
  have small := sch.half
  refine ⟨by omega,?_⟩
  calc
    _ ≤ 2*M*t b := Nat.mul_le_mul_right _ sch.chunk_count
    _ = 2 * t b * M := by ring
    _ ≤ w b * M := Nat.mul_le_mul_right _ (by
      have := Nat.le_mul_of_pos_right (t b) hj
      omega)
    _ ≤ _ := sch.chunk

theorem virtual_count (deep : Deep b N) (m : Task b) (same : m.same (cutWidth b N) = true) :
    virtualSlots m N ≤ 4*b^3 := by
  have line {r : ℕ} (h : r * cutWidth b N ≤ Contents.Reading.count b * ((t b+1)*w b)) :
      r ≤ b^2 := by
    rw [← Nat.mul_assoc] at h
    have ct := (count_factor deep.schedule).trans (short_factors deep.schedule).1
    rw [sq]
    exact (Nat.le_mul_of_pos_right _ deep.cut_pos).trans
      (h.trans (Nat.mul_le_mul ct (Nat.div_le_self _ _)))
  obtain ⟨x,y⟩ := same_caps m deep.schedule deep.cut_pos same
  exact (Nat.mul_le_mul (Nat.mul_le_mul_left 2 (Nat.add_le_add (line x) (line y)))
    deep.steps_le).trans_eq (by ring)

theorem active_count (sch : Schedule b) : activeSlots b ≤ 2*b^3 := by
  have fact := (Nat.le_mul_of_pos_left _ (by decide : 0 < 6)).trans (short_factors sch).1
  have low := sch.small.trans (Nat.div_le_self b M)
  rw [activeSlots,show 2 * J (t b)^2 * t b^2 = 2 * (t b * J (t b))^2 by ring]
  exact (Nat.mul_le_mul (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left fact _)) low).trans_eq (by ring)

theorem jobs_le (deep : Deep b N) (m : Task b) : (jobs m N).card ≤ b^4 := by
  rw [jobs]
  split
  next same =>
    rw [card_disjSum,card_empty,zero_add,card_disjSum,card_univ,card_univ,Fintype.card_fin,
      Fintype.card_fin]
    apply (Nat.add_le_add (virtual_count deep m same) (active_count deep.schedule)).trans
    have big : 6 ≤ b := le_trans (by decide) deep.1.le
    rw [show 4*b^3 + 2*b^3 = 6*b^3 by ring,show b^4 = b*b^3 by ring]
    exact Nat.mul_le_mul_right _ big
  next ne =>
    have sch := deep.schedule
    have line := Nat.mul_le_mul ((count_factor sch).trans (short_factors sch).1) deep.cut_le
    obtain ⟨x,y⟩ := opposite_caps m sch deep.cut_pos deep.cut_square (Bool.eq_false_iff.mpr ne)
    rw [card_disjSum,card_empty,add_zero,card_product,card_univ,card_univ,Fintype.card_fin,
      Fintype.card_fin]
    exact (Nat.mul_le_mul (x.trans line) (y.trans line)).trans_eq (by ring)

abbrev Visit (b N : ℕ) := Σ i : Fin (tasks b).length, Jobs ((tasks b).get i) N
def visits (b N : ℕ) : Finset (Visit b N) :=
  univ.sigma (fun i => jobs ((tasks b).get i) N)

theorem visit_slots (deep : Deep b N) : (visits b N).card ≤ b^6 := by
  rw [visits,card_sigma]
  apply le_trans (sum_le_sum (fun i _ => jobs_le deep ((tasks b).get i)))
  rw [sum_const,card_univ,Fintype.card_fin,task_length,smul_eq_mul]
  exact (Nat.mul_le_mul_right (b^4)
    (Nat.pow_le_pow_left (short_factors deep.schedule).2 2)).trans_eq (by ring)

end Fourier.Primary
