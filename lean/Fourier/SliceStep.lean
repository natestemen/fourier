import Fourier.SliceEmbed

/-!
# Translation preserves the actual face matrix

The one-cell support test includes all future hits and all vertices
apart from the public middle vertex. Its value and its signed matrix
entry are unchanged by the exterior embedding.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Slice.Place
open Edge Geometry Strip BandKernel Arbitrary
variable {n r q : ℕ} {a b : Frontier} {cs : List Cell} {c : Cell}
    {s : Orientation} (P : Place n r q) (Y : P.Exit s)
    (v : P.Valid) (av : Ready r q a (c::cs)) (bv : Ready r q b cs)
    (x : (P.active Y).Cut a (c::cs)) (y : (P.active Y).Cut b cs)

theorem same_booked :
    booked (P.put Y v av x).bits (P.cell c) = booked x.bits c := by
  have m : P.cell c ∈ P.table (c::cs) := List.mem_cons_self
  rw [booked,dif_pos m,booked,dif_pos List.mem_cons_self]
  exact congrArg (fun b : Bool => if b then 1 else 0) (P.sew_cell Y.bits x.bits List.mem_cons_self)

theorem same_step (fr : P.cell c ∉ P.table cs) :
    Step fr (vertex n (P.cell c)-1) (P.put Y v av x) (P.put Y v bv y) ↔
    Step av.fresh.2.2 (vertex r c-1) x y := by
  have hv := P.at_vertex av.fresh.1
  have pos : 0 < vertex r c := by unfold vertex; have := av.fresh.1;omega
  have tail := P.sew_step Y.bits x.bits av.fresh.2.2 fr
  constructor
  · intro h
    constructor
    · apply P.sew_injective Y.bits
      exact (congrArg Prod.snd tail).symm.trans h.tail
    · intro i hi
      by_cases l : i ≤ r+q
      · rw [← P.value Y v av x l,← P.value Y v bv y l]
        exact h.rest _ (by omega)
      · rw [x.finish _ (by have := av.shuffle.2.2;omega),
          y.finish _ (by have := bv.shuffle.2.2;omega)]
  · intro h
    constructor
    · exact (congrArg Prod.snd tail).trans (congrArg (P.sew Y.bits) h.tail)
    · intro i hi
      change P.stitch Y x i = P.stitch Y y i
      simp only [stitch]
      split
      · exact h.rest _ (by omega)
      · rfl

theorem same_face :
    faceEntry n (P.put Y v av x) (P.put Y v bv y) (P.cell c) = faceEntry r x y c := by
  have hv := P.at_vertex av.fresh.1
  have pos : 0 < vertex r c := by unfold vertex; have := av.fresh.1;omega
  have lt : vertex r c < r+q := by unfold vertex; have := av.fresh.2.1;omega
  rw [faceEntry,face,width,P.same_booked Y v av x,hv,show
    P.pre.length + vertex r c - 1 = P.pre.length + (vertex r c - 1) by omega,
    Nat.add_assoc (P.pre.length) (vertex r c) 1,
    P.value Y v av x (by omega),P.value Y v av x lt.le,
    P.value Y v bv y lt,P.value Y v bv y lt.le]
  rfl

theorem face_matrix (adj : Adjacent r c a b) (nd : (P.frame a).Nodup)
    (fr : P.cell c ∉ P.table cs) :
    stage s (P.lift_adj av.fresh.1 adj) nd fr (Pi.single (P.put Y v av x) 1) (P.put Y v bv y) =
      (splits (P.signs Y) av adj).layer (Pi.single x 1) y := by
  have hv := adj.positions.1
  have hv' := (P.lift_adj av.fresh.1 adj).positions.1
  rw [stage_entry,one_kernel fr (Nat.sub_add_cancel hv')]
  unfold splits
  rw [BandKernel.arbitrary_entry _ _ _ (Nat.sub_add_cancel hv),one_kernel av.fresh.2.2 (Nat.sub_add_cancel hv)]
  exact if_congr (P.same_step Y v av bv x y fr) (P.same_face Y v av bv x y) rfl

end Fourier.RectangleSchedule.UnitGrid.Slice.Place
