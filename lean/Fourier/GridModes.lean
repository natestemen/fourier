import Fourier.StrictWindow
import Fourier.CornerLabels
import Fourier.RibbonSize

/-!
# The square-root capacity is sufficient after forced-wire removal

A retained ordinary input at position i+1 satisfies the strict lower
inequality. If it is also free, the upper inequality forces a genuine
row drop of S. The distinguished star costs exactly one more mode.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow
open SignedWindow.Data Finset

variable {R S : YoungDiagram} (c : Compatible R S)

abbrev window := (nodes c).table.normalized

def windowNodes : (window c).DistinctNodes :=
  ⟨(nodes c).interlaced.boundary.injective,(nodes c).interlaced.inputDistinct⟩

def windowWeights : (window c).FreeWeights :=
  ((nodes c).interlaced.normalizedBoundary.residues (fun _ _ => rfl) (fun _ _ => rfl)).free

theorem ordinary_slot (j : (window c).Y) : 0 < key c j.val := by
  by_contra! h
  have e : j.val = (nodes c).interlaced.star :=
    key_injective c (show key c j.val = 0 from Nat.eq_zero_of_le_zero h)
  exact j.property.2 (by rw [e]; rfl)

def ordinaryRow (j : (window c).Y) := key c j.val - 1

theorem ordinary_index (j : (window c).Y) : key c j.val = ordinaryRow c j + 1 := by
  have := ordinary_slot c j
  unfold ordinaryRow
  omega

theorem ordinary_drop (j : (window c).Y) :
    S.rowLen (ordinaryRow c j + 1) < S.rowLen (ordinaryRow c j) := by
  have a := key_active c j.val
  rw [ordinary_index,Active] at a
  have u := (c (ordinaryRow c j)).1
  have ne : R.rowLen (ordinaryRow c j) ≠ S.rowLen (ordinaryRow c j) + 1 := by
    intro e
    exact j.property.1 ((marked_iff c false j.val).mpr ⟨_,e,ordinary_index c j⟩)
  omega

theorem free_modes :
    Fintype.card (window c).X ≤ Nat.sqrt (2*S.card) + 1 := by
  have inj : Function.Injective (ordinaryRow c) := by
    intro i j e
    exact Subtype.ext (key_injective c (by rw [ordinary_index c i, ordinary_index c j, e]))
  have h := Ribbon.staircase S (univ.image (ordinaryRow c)) (by
    intro k hk
    obtain ⟨j,_,rfl⟩ := mem_image.mp hk
    exact ordinary_drop c j)
  rw [card_image_of_injective _ inj,card_univ] at h
  rw [(window c).free_card (windowNodes c) (windowWeights c)]
  exact Nat.succ_le_succ h

end Fourier.DiagramWindow
