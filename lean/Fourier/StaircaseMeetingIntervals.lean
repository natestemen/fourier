import Fourier.StaircaseProfileLocalBoxes
import Fourier.StaircasePortCanonical

/-!
# Canonical edge charges from the occupied slots

Grouping a horizontal strip by row gives intervals of height one.
Grouping a vertical strip by column gives intervals of width one.
Both use the same ordered list of active indices as the strip sampler.
The two endpoint diagrams are used in the proof only.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open DiagramWindow Young.StripSeed Profile.LocalRows
open Cauchy.Cuts.Runs.Move FiniteExterior YoungDiagram Finset Strip

variable {D E : YoungDiagram} {a : FiniteExterior.Plan} {b : ℕ}

/-- The extra line for padding has no effect. Clipping the endpoints
keeps the padded addresses inside the area bound even at area zero. -/
def rows (a : FiniteExterior.Plan) (b : ℕ) (F : Finset Contents.Cell) : Edges a := fun i =>
  let j := index F b i.val
  ⟨min j b,min (j+1) b,last F j-first F j⟩

def cols (a : FiniteExterior.Plan) (b : ℕ) (F : Finset Contents.Cell) : Edges a := fun i =>
  let j := index F b i.val
  ⟨first F j,last F j,1⟩

def intervals (a : FiniteExterior.Plan) (b : ℕ) (s : Orientation) (F : Finset Contents.Cell) : Edges a :=
  match s with
  | .horizontal => rows a b F
  | .vertical => cols a b (Profile.LocalRows.changed .vertical F)

private theorem sum_index (cap : E.card ≤ b) (k : ℕ) (v : ℕ)
    (hit : 0 < v → ∃ i : Fin a.K, index (E.cells \ D.cells) b i.val = k) :
    (∑ i : Fin a.K, if index (E.cells \ D.cells) b i.val = k then v else 0) = v := by
  by_cases hv : v = 0
  · simp [hv]
  obtain ⟨i,h⟩ := hit (Nat.pos_of_ne_zero hv)
  rw [sum_eq_single i,if_pos h]
  · intro j _ ne
    rw [if_neg (fun e => ne (Fin.ext ((ordered (A := D) cap).injective (e.trans h.symm))))]
  · simp

theorem horizontal (v : Horizontal D E) (cap : E.card ≤ b)
    (room : Nat.sqrt (2*E.card) ≤ a.K) (bits : b < 2^a.d) :
    Grows a D E (rows a b (E.cells \ D.cells)) := by
  refine ⟨fun i => ⟨min_le_min_right b (Nat.le_succ _),(min_le_right _ _).trans_lt bits⟩,
    RectangleSchedule.Geometry.size_le v.1,fun j => ?_⟩
  have h := (horizontal_iff.mp v j).1
  have eq := sum_index (a := a) (D := D) cap j (E.rowLen j - D.rowLen j)
    (fun nz => cover v room (Nat.sub_pos_iff_lt.mp nz) b)
  suffices p : (∑ i, Cauchy.Cuts.Runs.Move.changed (rows a b (E.cells \ D.cells) i) j) =
      E.rowLen j - D.rowLen j by rw [p,Nat.add_sub_of_le h]
  refine Eq.trans ?_ eq
  refine sum_congr rfl fun i _ => ?_
  let k := index (E.cells \ D.cells) b i.val
  have g : first (E.cells \ D.cells) k = D.rowLen k ∧
      last (E.cells \ D.cells) k = E.rowLen k := positions v cap _
  change (if min k b ≤ j ∧ j < min (k+1) b then
      last (E.cells \ D.cells) k - first (E.cells \ D.cells) k else 0) =
      if k = j then E.rowLen j - D.rowLen j else 0
  rw [g.1,g.2]
  by_cases e : k = j
  · rw [e,if_pos rfl]
    by_cases le : b ≤ j
    · simp [missing cap le]
    · rw [if_pos (by omega)]
  · rw [if_neg e,if_neg (by omega)]

theorem vertical (v : Vertical D E) (cap : E.card ≤ b)
    (room : Nat.sqrt (2*E.card) ≤ a.K) (bits : b < 2^a.d) :
    Grows a D E (cols a b (E.transpose.cells \ D.transpose.cells)) := by
  have vt := Young.TransposeBranch.horizontal v
  have limit : E.transpose.card ≤ b := by rwa [Young.TransposeBranch.card_transpose]
  have full : Nat.sqrt (2*E.transpose.card) ≤ a.K := by rwa [Young.TransposeBranch.card_transpose]
  refine ⟨?_,RectangleSchedule.Geometry.size_le v.1,fun j => ?_⟩
  · intro i
    simp only [cols,(positions vt limit i.val).1,(positions vt limit i.val).2]
    exact ⟨(horizontal_iff.mp vt _).1,
      ((row_bound _ _).trans limit).trans_lt bits⟩
  have h := vertical_iff.mp v j
  have cell (A : YoungDiagram) (k : ℕ) : j < A.transpose.rowLen k ↔ k < A.rowLen j := by
    rw [← mem_iff_lt_rowLen,mem_transpose,Prod.swap_prod_mk,mem_iff_lt_rowLen]
  have eq := sum_index (a := a) (D := D.transpose) limit (D.rowLen j)
    (E.rowLen j - D.rowLen j) (fun nz => cover vt full (j := D.rowLen j) (by
      have := cell D (D.rowLen j)
      have := cell E (D.rowLen j)
      omega) b)
  suffices p : (∑ i, Cauchy.Cuts.Runs.Move.changed (cols a b
      (E.transpose.cells \ D.transpose.cells) i) j) = E.rowLen j - D.rowLen j by
    rw [p,Nat.add_sub_of_le h.1]
  refine Eq.trans ?_ eq
  refine sum_congr rfl fun i _ => ?_
  let k := index (E.transpose.cells \ D.transpose.cells) b i.val
  simp only [Cauchy.Cuts.Runs.Move.changed,cols,(positions vt limit i.val).1,
    (positions vt limit i.val).2]
  have u := cell D k
  have w := cell E k
  unfold k at u w
  split <;> split <;> omega

theorem from_changes {s : Orientation} (v : Valid s D E) (cap : E.card ≤ b)
    (room : Nat.sqrt (2*E.card) ≤ a.K) (bits : b < 2^a.d) :
    Grows a D E (intervals a b s (E.cells \ D.cells)) := by
  cases s with
  | horizontal => exact horizontal v cap room bits
  | vertical =>
    rw [intervals,Profile.LocalRows.changes]
    exact vertical v cap room bits

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
