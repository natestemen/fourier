import Fourier.StaircaseSweepVolume

/-!
# Exact lengths of the lines presented for compression

The manifest is read from the saved diagrams before the sweep. In
particular it is independent of the quantum label on the frontier.
-/

noncomputable section
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid Strip Contents Contents.Reading

variable {n k b : ℕ} {R : Partition n} {a f : Frontier} {cs ds : List RectangleSchedule.Cell}

def widths (d : Orientation) (X : Shape k) :=
  (List.range (lineCount d X)).map (Reading.length d X.val)

theorem widths_sum (d : Orientation) (X : Shape k) : (widths d X).sum = k := by
  have p (j : ℕ) : ((List.range j).map (Reading.length d X.val)).sum = offset d X.val j := by
    induction j with
    | zero => simp [offset]
    | succ j ih => simp [List.range_succ,offset_next,ih]
  exact (p _).trans (line_end _ _)

theorem width_count (d : Orientation) (X : Shape k) : (widths d X).length = lineCount d X := by
  simp [widths]

structure Manifest where
  rows : List ℕ
  cols : List ℕ

def Manifest.info (z : Manifest) : Meeting :=
  ⟨z.rows.sum,z.cols.sum,z.rows.length,z.cols.length⟩

def Tile.manifest (W : Tile n) (A : W.Shapes) (d : Orientation) : Manifest :=
  ⟨widths (sign d false) (A false),widths (sign d true) (A true)⟩

theorem Tile.info (W : Tile n) (A : W.Shapes) (d : Orientation) :
    (W.manifest A d).info = W.meeting A d := by
  simp only [Manifest.info,manifest,widths_sum,width_count]
  rfl

def Plan.manifests (B : Shapes R) (d : Orientation) :
    {a : Frontier} → {cs : List RectangleSchedule.Cell} →
      Plan R f ds a cs → List Manifest
  | _,_,.done _ => []
  | _,_,.next W x y _ _ tail => W.manifest (pairShapes B W x y) d :: tail.manifests B d

theorem Plan.recording (P : Plan R f ds a cs) (B : Shapes R) (d : Orientation) :
    (P.manifests B d).map Manifest.info = P.ledger B d := by
  induction P with
  | done => rfl
  | next _ _ _ _ _ _ ih => rw [manifests,List.map_cons,ledger,Tile.info,ih]

namespace Layout
variable (D : Layout n b)

def early := D.front.manifests D.label .horizontal
def late := D.back.manifests D.label .vertical

theorem entries : (D.early ++ D.late).map Manifest.info = D.ledger := by
  rw [early,late,List.map_append,Plan.recording,Plan.recording,ledger]

private theorem positive {r : ℕ} (d : Orientation) (X : Shape r) (h : 0 < r) :
    0 < lineCount d X := by
  by_contra! he
  have := line_end d X
  rw [Nat.eq_zero_of_le_zero he,show offset d X.val 0 = 0 by simp [offset]] at this
  omega

theorem nonempty (z : Meeting) (h : z ∈ D.ledger) : 0 < z.rows ∧ 0 < z.cols := by
  rw [D.recorded] at h
  obtain ⟨t,_,rfl⟩ := List.mem_map.mp h
  exact ⟨positive _ _ t.1.positive,positive _ _ t.2.positive⟩

end Layout
end Fourier.Staircase.Sweep
