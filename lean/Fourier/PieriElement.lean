import Fourier.PieriEvent
import Fourier.HorizontalSeed
import Fourier.DetourOverlap

/-!
# The actual cycle matrix element of a signed crossing

An old input moves the distinguished letter past the signed suffix.
A star just appends a letter to that suffix. The tableau of the
earlier prefix is arbitrary. No ordered-path formula is used here.
-/

noncomputable section
namespace Fourier.Young.PieriEvent
open Contents Strip StripSeed PieriDetour PieriMove
open scoped Classical Matrix

variable {s : Orientation} {n m h : ℕ} {a b : Cell}
  {κ : Shape m} {L : Shape (m+1)} {ν : Shape n} {μ : Shape (n+1)}

/-- Moving the old letter past an empty strip is the identity cycle. -/
def oldOverlap (v : Valid s κ.val ν.val) (w : Valid s L.val μ.val)
    (e : Adds κ.val L.val a) (f : Adds ν.val μ.val b) (len : n = m + h) (T : Tableau κ) : ℝ :=
  lifted v len T f ⬝ᵥ ((representation (n+1)).rep μ (cycle ⟨m,by omega⟩)⁻¹ *ᵥ
    vector w (show n + 1 = m + 1 + h by omega) (addLast e.le T))

def starOverlap (v : Valid s κ.val ν.val) (w : Valid s κ.val μ.val)
    (f : Adds ν.val μ.val b) (len : n = m + h) (T : Tableau κ) : ℝ :=
  lifted v len T f ⬝ᵥ vector w (show n + 1 = m + (h+1) by rw [len, Nat.add_assoc]) T

variable (x : PieriEvent s)

abbrev startShape : Shape x.κ.card := ⟨x.κ,rfl⟩
abbrev upperShape : Shape x.ν.card := ⟨x.ν,rfl⟩
abbrev finalShape : Shape (x.ν.card+1) := ⟨x.μ,x.output.card⟩
abbrev nextShape {c : Cell} (ha : x.a = some c) : Shape (x.κ.card+1) :=
  ⟨x.L,(x.old_edge ha).card⟩

theorem length : x.ν.card = x.κ.card + (x.ν.card - x.κ.card) :=
  (Nat.add_sub_of_le (Finset.card_le_card (YoungDiagram.cells_subset_iff.mpr x.src.le))).symm

def overlap (T : Tableau x.startShape) : ℝ :=
  match ha : x.a with
  | none =>
    starOverlap (κ := x.startShape) (ν := x.upperShape) (μ := x.finalShape) x.src
      (show Valid s x.κ x.μ by rw [← x.star_edge ha]; exact x.dst) x.output x.length T
  | some c =>
    oldOverlap (κ := x.startShape) (L := x.nextShape ha) (ν := x.upperShape) (μ := x.finalShape)
      x.src x.dst (x.old_edge ha) x.output x.length T

def element (T : Tableau x.startShape) : ℝ :=
  normalization x.L x.μ / normalization x.κ x.ν * x.overlap T

theorem star_element (T : Tableau x.startShape) (ha : x.a = none) :
    x.element T = x.coeff := by
  have w : Valid s x.κ x.μ := by rw [← x.star_edge ha]; exact x.dst
  have he := StripSeed.star (κ := x.startShape) (ν := x.upperShape) (μ := x.finalShape)
    w x.src.le x.output x.length T
  rw [element, x.star ha]
  unfold overlap
  split
  case h_2 he => simp [ha] at he
  dsimp only at he
  rw [x.star_edge ha]
  refine he.trans ?_
  cases s with
  | horizontal =>
    rw [horizontal_row]
    simp [row,x.star_edge ha]
  | vertical =>
    rw [show (code .vertical x.b : ℝ) = content x.b from rfl, VerticalCoefficient.last]
    simp [row,x.star_edge ha]

theorem old_element {c : Cell} (T : Tableau x.startShape) (ha : x.a = some c) :
    x.element T = normalization x.L x.μ / normalization x.κ x.ν *
      oldOverlap (κ := x.startShape) (ν := x.upperShape) (L := x.nextShape ha) (μ := x.finalShape)
        x.src x.dst (x.old_edge ha) x.output x.length T := by
  unfold element overlap
  split
  · rename_i h
    simp [ha] at h
  · rename_i d hd
    have := Option.some.inj (hd.symm.trans ha)
    subst d
    rfl

theorem detour_element (T : Tableau x.startShape) (miss : ¬x.L ≤ x.ν) :
    x.element T = x.coeff := by
  have ha := x.missing miss
  rw [x.old_element T ha, x.detour miss]
  exact StripSeed.detour (κ := x.startShape) (ν := x.upperShape)
    (L := x.nextShape ha) (μ := x.finalShape) x.src x.dst (x.old_edge ha) x.output x.length T

theorem active_element {c : Cell} (T : Tableau x.startShape)
    (ha : x.a = some c) (incl : x.L ≤ x.ν) : x.element T = x.coeff := by
  have le : x.L.card ≤ x.ν.card := Finset.card_le_card (YoungDiagram.cells_subset_iff.mpr incl)
  have hc := (x.old_edge ha).card
  rw [x.old_element T ha, x.active incl ha]
  have go (k : ℕ) (len : x.ν.card = x.κ.card + k) :
      normalization x.L x.μ / normalization x.κ x.ν *
        oldOverlap (κ := x.startShape) (ν := x.upperShape) (L := x.nextShape ha)
          (μ := x.finalShape) x.src x.dst (x.old_edge ha) x.output len T =
        x.row * x.col c / (content x.b - content c) := by
    cases k with
    | zero => omega
    | succ h =>
      have he := StripSeed.active (κ := x.startShape) (ν := x.upperShape)
        (L := x.nextShape ha) (μ := x.finalShape) x.src x.dst (x.old_edge ha) incl x.output len T
      dsimp only at he
      refine he.trans ?_
      cases s with
      | horizontal => rw [horizontal_row, horizontal_col]; rfl
      | vertical =>
        rw [show (code .vertical x.b : ℝ) = content x.b from rfl,
          show (code .vertical c : ℝ) = content c from rfl,
          VerticalCoefficient.last, VerticalCoefficient.first]
        rfl
  exact go _ x.length

/-- The normalized overlap is independent of every spectator tableau.
All sign, length, separation and support conditions follow from the
two signed strips and the two edges. -/
theorem element_eq (T : Tableau x.startShape) : x.element T = x.coeff := by
  cases ha : x.a with
  | none => exact x.star_element T ha
  | some c =>
    by_cases incl : x.L ≤ x.ν
    · exact x.active_element T ha incl
    · exact x.detour_element T incl

theorem independent (T U : Tableau x.startShape) : x.element T = x.element U :=
  (x.element_eq T).trans (x.element_eq U).symm

end Fourier.Young.PieriEvent
