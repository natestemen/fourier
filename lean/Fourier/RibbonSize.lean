import Fourier.RibbonLabels
import Fourier.Plateau

/-!
# Sizes of the ribbon and strip alphabets

Each component starts on a different positive row length of the outer
diagram. The same argument bounds the number of records needed for a
horizontal strip in row form or a vertical strip in column form.
-/

namespace Fourier.DiagramWindow.Ribbon
open Finset Contents YoungDiagram
open scoped Classical

variable {K B : YoungDiagram}

theorem active_card (sub : K ≤ B) : (active K B).card ≤ B.card - K.card := by
  rw [← show (B.cells \ K.cells).card = B.card - K.card from
    card_sdiff_of_subset (cells_subset_iff.mpr sub)]
  refine card_le_card_of_injOn (fun i => (i,K.rowLen i)) ?_ ?_
  · intro i hi
    exact mem_sdiff.mpr ⟨mem_iff_lt_rowLen.mpr ((active_iff K B i).mp hi),
      fun m => (lt_irrefl _) (mem_iff_lt_rowLen.mp m)⟩
  · exact fun _ _ _ _ e => congrArg Prod.fst e

private theorem staircase (D : YoungDiagram) (J : Finset ℕ)
    (drop : ∀ i ∈ J, D.rowLen (i+1) < D.rowLen i) : J.card ≤ Nat.sqrt (2 * D.card) := by
  have total : (∑ i ∈ J, D.rowLen i) ≤ D.card := by
    simp_rw [rowLen_eq_card]
    change (∑ i ∈ J, (D.cells.filter (fun x => x.1 = i)).card) ≤ D.cells.card
    rw [sum_card_fiberwise_eq_card_filter D.cells J Prod.fst]
    exact card_le_card (filter_subset _ _)
  let f := fun i => D.rowLen i - 1
  have lt (i j : ℕ) (hi : i ∈ J) (hj : j ∈ J) (e : i < j) : f j < f i := by
    have := D.rowLen_anti (i+1) j e
    have := drop i hi
    have := drop j hj
    unfold f
    omega
  have inj : Set.InjOn f ↑J := by
    intro i hi j hj eq
    rcases lt_trichotomy i j with l|same|g
    · exact ((lt i j hi hj l).ne eq.symm).elim
    · exact same
    · exact ((lt j i hj hi g).ne eq).elim
  have bound := PanelScale.staircase (J.image f)
  rw [card_image_iff.mpr inj,sum_image inj] at bound
  have sum : (∑ i ∈ J, D.rowLen i) = (∑ i ∈ J, f i) + J.card := by
    rw [← show (∑ _i ∈ J, 1) = J.card by simp,← sum_add_distrib]
    refine sum_congr rfl fun i hi => ?_
    have := drop i hi
    unfold f
    omega
  rw [Nat.le_sqrt']
  omega

theorem horizontal_records (w : Horizontal K B) :
    (active K B).card ≤ min (B.card - K.card) (Nat.sqrt (2 * B.card)) := by
  refine le_min (active_card w.1) (staircase B _ fun i hi => ?_)
  exact ((horizontal_iff.mp w i).2).trans_lt ((active_iff K B i).mp hi)

theorem vertical_records (v : Vertical K B) :
    (active K.transpose B.transpose).card ≤ min (B.card - K.card) (Nat.sqrt (2 * B.card)) := by
  simpa using horizontal_records (Young.TransposeBranch.horizontal v)

theorem component_bound (sub : K ≤ B) :
    Fintype.card (Component K B) ≤ min (B.card - K.card) (Nat.sqrt (2 * B.card)) := by
  rw [Fintype.card_congr (OrderDual.ofDual : Component K B ≃ ↥(starts K B)), Fintype.card_coe]
  refine le_min ((card_le_card sdiff_subset).trans (active_card sub))
    (staircase B _ fun i hi => ?_)
  have a := (active_iff K B i).mp (mem_sdiff.mp hi).1
  have l := not_lt.mp (mt (links_iff K B i).mpr (mem_sdiff.mp hi).2)
  exact l.trans_lt a

theorem dimension {m k h : ℕ} {A : Shape m} {D : Shape (m+k+h)}
    (R : Source .horizontal A D) :
    Fintype.card (Component A.val D.val) ≤ min (h+k) (Nat.sqrt (2 * (m+k+h))) := by
  have b := component_bound (R.property.1.le.trans R.property.2.le)
  rw [D.property,A.property,show m+k+h-m = h+k by omega] at b
  exact b

end Fourier.DiagramWindow.Ribbon
