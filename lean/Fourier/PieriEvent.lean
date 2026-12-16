import Fourier.PieriResidues
import Fourier.VerticalCoefficient

/-!
# A signed Young crossing specified entirely by its four shapes

Each edge is a literal single-box extension except the old edge at a
star. Both cuts carry the given character. Containment of the mixed
pair determines the active case. A failed containment forces both
extensions to add the same cell.
-/

noncomputable section
namespace Fourier.Young
open Contents Strip StripSeed PieriDetour PieriWeights VerticalPhase
open scoped Classical

structure PieriEvent (s : Orientation) where
  κ : YoungDiagram
  L : YoungDiagram
  ν : YoungDiagram
  μ : YoungDiagram
  a : Option Cell
  b : Cell
  input : match a with
    | none => L = κ
    | some c => Adds κ L c
  output : Adds ν μ b
  src : Valid s κ ν
  dst : Valid s L μ

namespace PieriEvent

variable {s : Orientation} (x : PieriEvent s)

theorem old_edge {c : Cell} (h : x.a = some c) : Adds x.κ x.L c := by
  have he := x.input
  rwa [h] at he

theorem star_edge (h : x.a = none) : x.L = x.κ := by
  have he := x.input
  rwa [h] at he

theorem middle (h : x.L ≤ x.ν) : Valid s x.L x.ν :=
  x.dst.sub le_rfl x.output.le h

theorem missing (h : ¬x.L ≤ x.ν) : x.a = some x.b := by
  cases ha : x.a with
  | none => exact (h ((x.star_edge ha).symm ▸ x.src.le)).elim
  | some c =>
    have e := x.old_edge ha
    have hc : c ∉ x.ν.cells := by
      intro hc
      apply h
      apply YoungDiagram.cells_subset_iff.mp
      rw [e.cells]
      exact Finset.insert_subset hc (YoungDiagram.cells_subset_iff.mpr x.src.le)
    have hm : c ∈ x.μ.cells := x.dst.le e.mem
    rw [x.output.cells, Finset.mem_insert] at hm
    exact congrArg some (hm.resolve_right hc)

theorem different (h : x.L ≤ x.ν) {c : Cell} (ha : x.a = some c) : content x.b ≠ content c := by
  cases s with
  | horizontal => exact PieriRatios.distinct (x.old_edge ha) h x.dst x.output
  | vertical =>
    have he := PieriRatios.distinct (TransposeBranch.adds (x.old_edge ha))
      (YoungDiagram.transpose_mono h) (TransposeBranch.horizontal x.dst)
      (TransposeBranch.adds x.output)
    simpa using he

def row : ℝ :=
  match s with
  | .horizontal => rowWeight x.L x.ν x.μ x.b
  | .vertical => VerticalCoefficient.row x.L x.ν x.μ x.b

def col (c : Cell) : ℝ :=
  match s with
  | .horizontal => colWeight x.κ x.L x.ν c
  | .vertical => VerticalCoefficient.col x.κ x.L x.ν c

def coeff : ℝ :=
  match x.a with
  | none => x.row
  | some c => if x.L ≤ x.ν then x.row * x.col c / (content x.b - content c)
    else normalization x.L x.μ / normalization x.κ x.ν * exchanges x.κ x.ν c

theorem star (h : x.a = none) : x.coeff = x.row := by rw [coeff, h]

theorem active (h : x.L ≤ x.ν) {c : Cell} (ha : x.a = some c) :
    x.coeff = x.row * x.col c / (content x.b - content c) := by
  simp only [coeff, ha, if_pos h]

theorem detour (h : ¬x.L ≤ x.ν) : x.coeff = 1 := by
  have ha := x.missing h
  simp only [coeff, ha, if_neg h]
  exact normalized_detour x.src.le (x.old_edge ha) x.output

end PieriEvent
end Fourier.Young

namespace Fourier.Young.PieriEvent
open Contents Strip StripSeed PieriDetour PieriWeights VerticalCoefficient Boundary.Nodes
open scoped Classical
variable (x : PieriEvent .horizontal)

/-- Restore physical coordinates after constructing a vertical crossing
on the transposed paths. -/
def transpose : PieriEvent .vertical where
  κ := x.κ.transpose
  L := x.L.transpose
  ν := x.ν.transpose
  μ := x.μ.transpose
  a := x.a.map Prod.swap
  b := x.b.swap
  input := by
    cases ha : x.a with
    | none => exact congrArg YoungDiagram.transpose (x.star_edge ha)
    | some c => exact TransposeBranch.adds (x.old_edge ha)
  output := TransposeBranch.adds x.output
  src := TransposeBranch.vertical x.src
  dst := TransposeBranch.vertical x.dst

theorem transpose_coeff {α β : Type} [LinearOrder α] [LinearOrder β]
    {d : SignedWindow.Data α β} (v : d.Physical) (i : β) (j : α)
    (hq : v.q i = coord x.b.swap) (hp : v.p j = x.a.map (fun c => coord c.swap))
    (incl : x.L ≤ x.ν) :
    x.transpose.coeff =
      ((v.cutPhase (counts x.L.transpose x.ν.transpose) i j : ℤ) : ℝ) * x.coeff := by
  have sub := YoungDiagram.transpose_mono incl
  cases ha : x.a with
  | none =>
    rw [ha] at hp
    rw [x.star ha, x.transpose.star (by simp [transpose, ha])]
    change VerticalCoefficient.row x.L.transpose x.ν.transpose x.μ.transpose x.b.swap = _
    rw [star_cut v i j sub _ _ hq hp]
    simp [row]
  | some c =>
    rw [ha] at hp
    have he : x.transpose.a = some c.swap := by simp [transpose, ha]
    rw [x.active incl ha, x.transpose.active sub he]
    change VerticalCoefficient.row x.L.transpose x.ν.transpose x.μ.transpose x.b.swap *
      VerticalCoefficient.col x.κ.transpose x.L.transpose x.ν.transpose c.swap /
      (content x.b.swap - content c.swap) = _
    rw [active_cut v i j sub _ _ _ _ hq hp]
    simp [row, col]

end Fourier.Young.PieriEvent
