import Fourier.StaircasePortTail

/-!
# Removing the common losses from the two endpoint phases

The negative part of a row change is a bit. Its suffix and the
strict prefix used by the minor shuffle partition the forced set.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Tail
open Finset DiagramWindow

variable {R S : YoungDiagram} (c : Compatible R S)

theorem range_eq : (range (R.card+S.card)).filter (fun j => R.rowLen j = S.rowLen j + 1) =
    univ.image (wireRow c) := by
  ext j
  rw [mem_filter,mem_range,and_iff_right_of_imp (fun h => Nat.lt_of_succ_le (active_bound (tied_active h).2))]
  rw [← tied_iff c j,tiedRows]
  simp

include c in
theorem singleton (i : ℕ) : loss R S i = if R.rowLen i = S.rowLen i + 1 then 1 else 0 := by
  have := (c i).1
  unfold loss
  split <;> omega

theorem count (i : ℕ) :
    losses R S i = #{w : (window c).Forced | i ≤ wireRow c w} := by
  change (∑ j ∈ range (R.card+S.card), if i ≤ j then loss R S j else 0) = _
  calc
    _ = ∑ j ∈ (range (R.card+S.card)).filter (fun j => R.rowLen j = S.rowLen j + 1),
        if i ≤ j then 1 else 0 := by
      rw [sum_filter]
      refine sum_congr rfl fun j _ => ?_
      rw [singleton c]
      split_ifs <;> rfl
    _ = _ := by
      rw [range_eq c,sum_image (wire_injective c).injOn,← sum_filter]
      simp

theorem balance (i : ℕ) : beforeRow c i + losses R S i = Fintype.card (window c).Forced := by
  rw [before_eq,count c,← card_univ]
  simpa only [not_lt] using card_filter_add_card_filter_not
    (s := (univ : Finset (window c).Forced)) (fun w => wireRow c w < i)

theorem next (f : ℕ → ℕ) (n i : ℕ) (inside : i < n) :
    suffix n f i = f i + suffix n f (i+1) := by
  unfold suffix
  rw [show f i = ∑ j ∈ range n, if i = j then f j else 0 by simp [inside],← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  by_cases e : i = j
  · subst j; simp
  · split_ifs <;> omega

theorem tied (w : (window c).Forced) :
    gains R S (wireRow c w) = gains R S (wireRow c w + 1) ∧
    losses R S (wireRow c w) = 1 + losses R S (wireRow c w + 1) := by
  have eq := (wire_spec c w).1
  have inside : wireRow c w < R.card+S.card := active_bound (tied_active eq).2
  unfold gains losses
  rw [next _ _ _ inside,next (loss R S) _ _ inside]
  simp [gain,loss,eq]

theorem free (y : (window c).Y) :
    losses R S (ordinaryRow c y) = losses R S (key c y.val) := by
  have inside : ordinaryRow c y < R.card+S.card := by
    have e := active_bound (key_active c y.val)
    rwa [ordinary_index] at e
  have ne : R.rowLen (ordinaryRow c y) ≠ S.rowLen (ordinaryRow c y) + 1 :=
    fun e => y.property.1 ((marked_iff c false y.val).mpr ⟨_,e,ordinary_index c y⟩)
  unfold losses
  rw [next _ _ _ inside,singleton c,if_neg ne,zero_add,ordinary_index]

theorem free_row (x : (window c).X) :
    losses R S (key c x.val) = losses R S (key c x.val + 1) := by
  let j := key c x.val
  have ne : R.rowLen j ≠ S.rowLen j + 1 :=
    fun e => x.property ((marked_iff c true x.val).mpr ⟨_,e,rfl⟩)
  by_cases inside : j < R.card+S.card
  · unfold losses
    rw [next _ _ j inside,singleton c,if_neg ne,zero_add]
  · unfold losses suffix
    refine sum_congr rfl fun i hi => ?_
    have := mem_range.mp hi
    change (if j ≤ i then _ else _) = (if j+1 ≤ i then _ else _)
    rw [if_neg (by omega),if_neg (by omega)]

end Fourier.Staircase.Port.Tail
