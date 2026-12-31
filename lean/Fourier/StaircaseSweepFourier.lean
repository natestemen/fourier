import Fourier.StaircaseSweepRegions

/-!
# The staircase Fourier identity with compressed mixed cells

There is a separate plan for every complete saved file. Incomplete files
have zero amplitude on the ideal prefix. Thus the two linear maps below
are defined by contracted meetings throughout, with no ordinary sweep on
any exceptional branch.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open Contents Young Strip Cut.Axes Carrier.Circuit

variable {n b : ℕ}

def Complete (m : File n b) : Prop := ∀ p, ∃ a, m p = some a

theorem zero_of_incomplete {m : File n b} (h : ¬ Complete m)
    {X : Type} {d : Bands.Bank.Directions (Key b)}
    {E : Bands.Bank.CutFamily (count (b := b) n) X} {v : X → ℂ}
    (ok : Signed m d E v) : v = 0 := by
  by_contra nz
  apply h
  intro p
  cases eq : m p with
  | none => exact (nz (ok.1 p eq)).elim
  | some a => exact ⟨a,rfl⟩

variable (big : M ≤ b) (fit : n ≤ b) (s : Orientation)

def regions (big : M ≤ b) (fit : n ≤ b) (s : Orientation) : Regions n b s where
  left m := if h : Complete m then (Layout.mk big fit m h).left s else 0
  right m := if h : Complete m then (Layout.mk big fit m h).right s else 0
  first := by
    intro m z ok
    split
    · next h => exact (Layout.mk big fit m h).left_eq s z ok
    · next h => rw [zero_of_incomplete h ok,map_zero,map_zero]
  last := by
    intro m z ok
    split
    · next h => exact (Layout.mk big fit m h).right_eq s z ok
    · next h => rw [zero_of_incomplete h ok,map_zero,map_zero]

/-- The ideal implementation uses both tilings, the intermediate ranked
switch, two final permutation undoings and the bank restoration. -/
theorem compressed_fourier (v : GroupN n → ℂ) :
    (regions big fit s).execute v = put (Contents.Reading.Bank.blank _) (fourier n v) :=
  Regions.correct _ _

end Fourier.Staircase.Sweep
