import Fourier.GridModes
import Fourier.ForcedSign
import Fourier.ForcedWindow
import Fourier.RibbonRuns

/-!
# Forced rows as intervals in the physical boundary order

A forced pair has adjacent keys on the two sides. Both phases can
use the same row prefix sums. Even a very long string of tied rows
introduces only two cuts.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow
open Exterior Exterior.Split Finset Ribbon.Sweep

variable {R S : YoungDiagram} (c : Compatible R S)

abbrev wireRow (i : (window c).Forced) := key c ((window c).wire i)

theorem wire_spec (i : (window c).Forced) :
    R.rowLen (wireRow c i) = S.rowLen (wireRow c i) + 1 ∧
      key c i.val = wireRow c i + 1 := by
  obtain ⟨k,eq,hi,hk⟩ := (key_tie c i.val _).mp ((window c).wire_eq i)
  unfold wireRow
  rw [hk]
  exact ⟨eq,hi⟩

theorem wire_injective : Function.Injective (wireRow c) := by
  intro i j e
  apply Subtype.ext
  apply key_injective c
  rw [(wire_spec c i).2,(wire_spec c j).2,e]

def tiedRows := univ.image fun i => (wireRow c i : ℤ)

theorem tied_iff (i : ℕ) :
    (i : ℤ) ∈ tiedRows c ↔ R.rowLen i = S.rowLen i + 1 := by
  constructor
  · intro hi
    obtain ⟨w,_,e⟩ := mem_image.mp hi
    rw [← Nat.cast_injective (R := ℤ) e]
    exact (wire_spec c w).1
  · intro he
    obtain ⟨a,ha⟩ := exists_key c (tied_active he).2
    let w : (window c).Forced := ⟨a,(marked_iff c false a).mpr ⟨i,he,ha⟩⟩
    refine mem_image.mpr ⟨w,mem_univ _,?_⟩
    exact congrArg Nat.cast (Nat.succ.inj ((wire_spec c w).2.symm.trans ha))

def jumps (D : YoungDiagram) :=
  ((range D.card).filter fun i => D.rowLen (i+1) < D.rowLen i).image
    (fun i : ℕ => (i : ℤ)+1)

theorem jumps_bound (D : YoungDiagram) : (jumps D).card ≤ Nat.sqrt (2*D.card) :=
  card_image_le.trans (Ribbon.staircase D _ (fun _ hi => (mem_filter.mp hi).2))

theorem jump_mem (D : YoungDiagram) (i : ℕ) (h : D.rowLen (i+1) < D.rowLen i) :
    (i : ℤ)+1 ∈ jumps D := by
  refine mem_image.mpr ⟨i,mem_filter.mpr ⟨mem_range.mpr ?_,h⟩,rfl⟩
  exact (Contents.Shape.cell_bounds (⟨D,rfl⟩ : Contents.Shape D.card)
    (i := i) (j := 0) (YoungDiagram.mem_iff_lt_rowLen.mpr (Nat.zero_le _ |>.trans_lt h))).1

theorem jump_cover : starts (tiedRows c) ⊆ insert 0 (jumps R ∪ jumps S) := by
  intro z hz
  obtain ⟨mem,prev⟩ := mem_filter.mp hz
  obtain ⟨w,_,rfl⟩ := mem_image.mp mem
  have eq := (wire_spec c w).1
  generalize wireRow c w = i at eq prev ⊢
  cases i with
  | zero => simp
  | succ i =>
    simp only [Nat.cast_succ,add_sub_cancel_right,tied_iff] at prev
    apply mem_insert_of_mem
    by_cases h : R.rowLen (i+1) < R.rowLen i
    · exact mem_union_left _ (jump_mem R i h)
    have := R.rowLen_anti i (i+1) (Nat.le_succ _)
    have := S.rowLen_anti i (i+1) (Nat.le_succ _)
    exact mem_union_right _ (jump_mem S i (by omega))

theorem tie_bound :
    (cuts (tiedRows c)).card ≤ 2*(1 + Nat.sqrt (2*R.card) + Nat.sqrt (2*S.card)) := by
  have a := (card_le_card (jump_cover c)).trans (card_insert_le _ _)
  have b := (card_union_le (jumps R) (jumps S)).trans
    (Nat.add_le_add (jumps_bound R) (jumps_bound S))
  exact (cuts_bound _).trans (by omega)

end Fourier.DiagramWindow
