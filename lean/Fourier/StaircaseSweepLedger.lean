import Fourier.StaircaseSweepBandPlan
import Fourier.StaircaseSweepPairs

/-!
# The band plan's chronological list of dimensions

For every pair the ordinary endpoint widths and the shorter dimensions
inside the contracted rectangle come from the exact parameters of the
executed map. The widths are taken before any exterior deletions.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid Young Strip Contents.Reading

variable {n b : ℕ} {R : Partition n} {a f : Frontier} {cs ds : List Cell}

structure Meeting where
  images : ℕ
  domains : ℕ
  rows : ℕ
  cols : ℕ
  deriving DecidableEq

def Meeting.cells (z : Meeting) := z.rows * z.cols
def Meeting.letters (z : Meeting) := z.images + z.domains

def Tile.meeting (W : Tile n) (A : W.Shapes) (d : Orientation) : Meeting :=
  ⟨W.rows.size,W.cols.size,W.runs A d false,W.runs A d true⟩

def Plan.ledger (B : Shapes R) (d : Orientation) :
    {a : Frontier} → {cs : List Cell} → Plan R f ds a cs → List Meeting
  | _,_,.done _ => []
  | _,_,.next W x y _ _ tail => W.meeting (pairShapes B W x y) d :: tail.ledger B d

namespace Layout
variable (D : Layout n b)

abbrev Pieces := D.Piece false × D.Piece true

def trace : {a : Frontier} → {cs : List Cell} → Plan D.coarse f ds a cs → List D.Pieces
  | _,_,.done _ => []
  | _,_,.next _ x y _ _ tail => (x.choose,y.choose) :: trace tail

theorem trace_spans (P : Plan D.coarse f ds a cs) :
    (D.trace P).map (fun t => (t.1.run,t.2.run)) =
      P.frames.map (fun W => (W.rows,W.cols)) := by
  induction P with
  | done => rfl
  | next W x y _ _ tail ih =>
    simp only [trace,Plan.frames,List.map_cons,ih,x.choose_spec.symm,y.choose_spec.symm]

theorem trace_distinct (P : Plan D.coarse f ds a cs) (av : Reachable n a cs) :
    (D.trace P).Nodup :=
  List.Nodup.of_map _ ((D.trace_spans P).symm ▸ P.distinct av)

def measure (d : Orientation) (t : D.Pieces) : Meeting :=
  ⟨t.1.run.size,t.2.run.size,lineCount (sign d false) t.1.shape,
    lineCount (sign d true) t.2.shape⟩

private theorem label_line (d : Orientation) (c : Bool) (X : Run n)
    (h : D.coarse.has c X) :
    lineCount d (D.label c X h) = lineCount d (Piece.shape h.choose) := by
  have result (A : D.Piece c) (e : X = A.run) :
      lineCount d (cast (congrArg (fun U : Run n => Contents.Shape U.size) e.symm) A.shape) =
        lineCount d A.shape := by subst X; rfl
  exact result _ h.choose_spec

theorem trace_ledger (P : Plan D.coarse f ds a cs) (d : Orientation) :
    P.ledger D.label d = (D.trace P).map (D.measure d) := by
  induction P with
  | done => rfl
  | next W x y _ _ tail ih =>
    rw [Plan.ledger,trace,List.map_cons,ih]
    have rx : W.rows.size = (Piece.run x.choose).size := congrArg Run.size x.choose_spec
    have cy : W.cols.size = (Piece.run y.choose).size := congrArg Run.size y.choose_spec
    change Meeting.mk W.rows.size W.cols.size (lineCount _ (D.label false W.rows x))
      (lineCount _ (D.label true W.cols y)) :: _ = _
    rw [D.label_line _ false W.rows x,D.label_line _ true W.cols y,rx,cy]
    rfl

def ledger := D.front.ledger D.label .horizontal ++ D.back.ledger D.label .vertical
def allPieces := D.trace D.front ++ D.trace D.back

def anchor (t : D.Pieces) : Cell := (t.1.run.lo,t.2.run.lo)

theorem trace_anchor (P : Plan D.coarse f ds a cs) (t : D.Pieces) (ht : t ∈ D.trace P) :
    D.anchor t ∈ P.frames.flatMap Frame.cells := by
  have h := List.mem_map_of_mem (f := fun z : D.Pieces => (z.1.run,z.2.run)) ht
  rw [D.trace_spans] at h
  obtain ⟨W,hw,eq⟩ := List.mem_map.mp h
  rw [Prod.mk.injEq] at eq
  refine List.mem_flatMap.mpr ⟨W,hw,(W.mem_cells _ _).mpr ?_⟩
  rw [eq.1,eq.2]
  exact ⟨t.1.starts,t.2.starts⟩

theorem front_cells :
    (D.front.frames.flatMap Frame.cells).Perm D.branch.keys.before :=
  D.front.exact_cells D.branch.keys.all

theorem back_cells :
    (D.back.frames.flatMap Frame.cells).Perm D.branch.keys.after :=
  D.back.exact_cells (by rw [List.append_nil])

theorem unique_pieces : D.allPieces.Nodup := by
  rw [allPieces,List.nodup_append']
  refine ⟨D.trace_distinct _ (.start n),D.trace_distinct _ D.branch.reached,?_⟩
  intro t h g
  have early := D.front_cells.mem_iff.mp (D.trace_anchor _ _ h)
  have late := D.back_cells.mem_iff.mp (D.trace_anchor _ _ g)
  exact List.disjoint_of_nodup_append
    (D.branch.keys.all.nodup_iff.mp (RectangleSchedule.unique n n)) early late

theorem first_key {t : D.Pieces} (ht : t ∈ D.trace D.front) : t.2.band < t.1.band := by
  have h := (List.mem_filter.mp (D.front_cells.mem_iff.mp (D.trace_anchor _ _ ht))).2
  have x : D.branch.keys.row (D.anchor t).1 = t.1.band := t.1.key _ t.1.starts
  have y : D.branch.keys.col (D.anchor t).2 = t.2.band := t.2.key _ t.2.starts
  simpa only [Cut.Keys.first,x,y,decide_eq_true_eq] using h

theorem last_key {t : D.Pieces} (ht : t ∈ D.trace D.back) : t.1.band ≤ t.2.band := by
  have h := (List.mem_filter.mp (D.back_cells.mem_iff.mp (D.trace_anchor _ _ ht))).2
  have x : D.branch.keys.row (D.anchor t).1 = t.1.band := t.1.key _ t.1.starts
  have y : D.branch.keys.col (D.anchor t).2 = t.2.band := t.2.key _ t.2.starts
  simpa [Cut.Keys.first,x,y] using h

def current (t : D.Pieces) :=
  D.measure (if t.2.band < t.1.band then .horizontal else .vertical) t

theorem recorded : D.ledger = D.allPieces.map D.current := by
  rw [ledger,allPieces,List.map_append,trace_ledger,trace_ledger]
  congr 1
  · apply List.map_congr_left
    intro t h
    rw [current,if_pos (D.first_key h)]
  · apply List.map_congr_left
    intro t h
    rw [current,if_neg (not_lt.mpr (D.last_key h))]

end Layout
end Fourier.Staircase.Sweep
