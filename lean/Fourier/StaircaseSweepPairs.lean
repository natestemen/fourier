import Fourier.StaircaseSweepRegions

/-!
# Exact meeting lists of the constructed plans

The two frontiers of a meeting determine its pair of run addresses.
No pair is repeated. Every nonempty pair in the corresponding triangle
is encountered, including the equality line in the second region.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid Strip

variable {n b : ℕ} {a f : Frontier} {cs ds : List Cell}

theorem Plan.distinct {R : Partition n} (P : Plan R f ds a cs) (av : Reachable n a cs) :
    (P.frames.map (fun F => (F.rows,F.cols))).Nodup := by
  induction P with
  | done => simp [Plan.frames]
  | next T x y busy order tail ih =>
    simp only [Plan.frames,List.map_cons,List.nodup_cons]
    refine ⟨?_,ih T.finish⟩
    intro collision
    obtain ⟨W,hW,eq⟩ := List.mem_map.mp collision
    obtain ⟨c,hc⟩ := List.exists_mem_of_ne_nil _ busy
    have same : W.cells = T.cells := by
      rw [Prod.mk.injEq] at eq
      rw [Frame.cells,eq.1,eq.2]
      rfl
    have late : c ∈ tail.frames.flatMap Frame.cells :=
      List.mem_flatMap.mpr ⟨W,hW,same.symm ▸ hc⟩
    have rest := tail.used.mem_iff.mpr (List.mem_append_left ds late)
    exact List.disjoint_of_nodup_append (order.nodup_iff.mp av.distinct) hc rest

namespace Layout
variable (D : Layout n b) (d : Orientation)

/-- Orientations are named by the column sign. -/
def work : List (Frame n) :=
  match d with
  | .horizontal => D.first.frames
  | .vertical => D.last.frames

def cellsAt : List Cell :=
  match d with
  | .horizontal => D.branch.keys.before
  | .vertical => D.branch.keys.after

theorem exactly : ((D.work d).flatMap Frame.cells).Perm (D.cellsAt d) := by
  cases d
  · exact D.last_cells
  · exact D.first_cells

theorem disjoint : ((D.work d).map (fun W => (W.rows,W.cols))).Nodup := by
  cases d
  · exact D.last.distinct D.branch.reached
  · exact D.first.distinct (.start n)

theorem legal {W : Frame n} (hw : W ∈ D.work d) :
    (D.partition d).has false W.rows ∧ (D.partition d).has true W.cols ∧ W.cells ≠ [] := by
  cases d
  · exact D.last.legal hw
  · exact D.first.legal hw

abbrev Pair := D.Address d false × D.Address d true

def identify (W : {W // W ∈ D.work d}) : D.Pair d :=
  ⟨(D.legal d W.property).1.choose,(D.legal d W.property).2.1.choose⟩

def pairs : List (D.Pair d) := (D.work d).attach.map (D.identify d)

theorem positions :
    (D.pairs d).map (fun t => (t.1.run,t.2.run)) =
      (D.work d).map (fun W => (W.rows,W.cols)) := by
  rw [pairs,List.map_map]
  have h (W : {W // W ∈ D.work d}) :
      ((D.identify d W).1.run,(D.identify d W).2.run) = (W.val.rows,W.val.cols) :=
    Prod.ext (D.legal d W.property).1.choose_spec.symm (D.legal d W.property).2.1.choose_spec.symm
  apply Eq.trans (b := (D.work d).attach.map
    ((fun W : Frame n => (W.rows,W.cols)) ∘ Subtype.val))
  · exact List.map_congr_left (fun W _ => h W)
  · rw [← List.map_map,List.attach_map_subtype_val]

theorem pairs_distinct : (D.pairs d).Nodup :=
  List.Nodup.of_map _ ((D.positions d).symm ▸ D.disjoint d)

theorem length_pairs : (D.pairs d).length = (D.work d).length := by simp [pairs]

def meets (t : D.Pair d) : Prop :=
  match d with
  | .horizontal => t.2.band < t.1.band
  | .vertical => t.1.band ≤ t.2.band

theorem cell_iff (t : D.Pair d) {i j : ℕ} (hi : t.1.run.Inside i) (hj : t.2.run.Inside j) :
    (i,j) ∈ D.cellsAt d ↔ D.meets d t := by
  have ex : D.branch.keys.row i = t.1.band := t.1.key i hi
  have ey : D.branch.keys.col j = t.2.band := t.2.key j hj
  have hn := hi.2.trans_le t.1.run.bound
  have hm := hj.2.trans_le t.2.run.bound
  cases d <;> simp [cellsAt,Cut.Keys.after,Cut.Keys.before,mem_cells,hn,hm,Cut.Keys.first,
    ex,ey,meets]

theorem pair_iff (t : D.Pair d) : t ∈ D.pairs d ↔ D.meets d t := by
  constructor
  · intro h
    have mem := List.mem_map_of_mem (f := fun a : D.Pair d => (a.1.run,a.2.run)) h
    rw [D.positions] at mem
    obtain ⟨W,hW,eq⟩ := List.mem_map.mp mem
    obtain ⟨⟨i,j⟩,hit⟩ := List.exists_mem_of_ne_nil _ (D.legal d hW).2.2
    have inside := (W.mem_cells i j).mp hit
    rw [Prod.mk.injEq] at eq
    rw [eq.1,eq.2] at inside
    exact (D.cell_iff d t inside.1 inside.2).mp
      ((D.exactly d).mem_iff.mp (List.mem_flatMap.mpr ⟨W,hW,hit⟩))
  · intro h
    have lo {c : Bool} (A : D.Address d c) : A.run.Inside A.run.lo :=
      ⟨le_rfl,Nat.lt_add_of_pos_right A.positive⟩
    have mem := (D.exactly d).mem_iff.mpr ((D.cell_iff d t (lo t.1) (lo t.2)).mpr h)
    obtain ⟨W,hW,hit⟩ := List.mem_flatMap.mp mem
    let U : {W // W ∈ D.work d} := ⟨W,hW⟩
    obtain ⟨hx,hy⟩ := (W.mem_cells _ _).mp hit
    have x : W.rows = (D.identify d U).1.run := (D.legal d hW).1.choose_spec
    have y : W.cols = (D.identify d U).2.run := (D.legal d hW).2.1.choose_spec
    rw [x] at hx
    rw [y] at hy
    exact List.mem_map.mpr ⟨U,List.mem_attach _ _,
      Prod.ext (Address.unique _ _ _ hx (lo t.1)) (Address.unique _ _ _ hy (lo t.2))⟩

end Layout
end Fourier.Staircase.Sweep
