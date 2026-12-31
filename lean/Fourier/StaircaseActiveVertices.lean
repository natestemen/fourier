import Fourier.StaircaseExchangeSocketRates

/-!
# The three active vertices of a padded exchange

The projected left and right addresses are consecutive neighbors of
the actual midpoint on both cuts. This also covers a right endpoint
living in the header. The consumed bit is the star occupancy, while
the released bit on the far side of the cell is zero.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open RectangleSchedule RectangleSchedule.UnitGrid.Chunks RectangleSchedule.Geometry RectangleSchedule.Edge CliffordT DiagramWindow

variable {c m q : ℕ} {a b : Frontier} {B : Banks c} {s : Array.Slot}
    {xs : List Array.Slot} {S : Sweep.Site m}

theorem common_sign (S : Sweep.Site m) : S.geom.sign (col 0) = S.geom.sign (col S.cell.2) := by
  obtain ⟨row,col,_⟩ := S.ready.fresh
  have h := (S.signs _ row 0 (by omega)).symm.trans (S.signs _ row _ col)
  exact (show Function.Injective dualSign from by
    intro i j e
    cases i <;> cases j <;> first | rfl | contradiction) h

variable (h : Here B s a b (.cell S))
include h

theorem left_address :
    address B a (pin c s-1) = Spectators.middle S := by
  obtain ⟨l,d,e,ha,_⟩ := h.pos
  rw [(h.aligned ha).1,ha,pin,← e,Nat.add_sub_cancel,left]

theorem right_address :
    address B a (pin c s+1) = Spectators.middle S+2 := by
  obtain ⟨l,d,e,ha,_⟩ := h.pos
  rw [(h.aligned ha).1,ha,pin,← e,right,h.hit.1]
  simp

theorem new_address :
    address B b (pin c s) = Spectators.middle S+1 := by
  obtain ⟨l,d,e,ha,hb⟩ := h.pos
  rw [(h.aligned ha).1,hb,pin,← e,middle_out]

omit h in
theorem old_field {u : Frame} {ys : List Array.Slot} (x : u.Key) {J : Touch c q}
    (pos : J.Matches s xs) :
    record B q m a ys x ∘ J.chosen m =
      Fin.cons (α := fun _ => Bool) (pending B q ys x.bits J.hit)
        (shape m (x.shape (address B a (pin c s)))) := by
  funext j
  cases j using Fin.cases with
  | zero => rw [Function.comp_apply,Touch.bit_at,Touch.bit,record,Fin.append_left,Fin.cons_zero]
  | succ j =>
    rw [Function.comp_apply,Touch.cell_at,Touch.cell,Fin.cons_succ]
    erw [record,Fin.append_right,spine,Binary.field_at,Function.comp_apply,pos.2]

omit h in
def field (m : ℕ) (hit : Bool) (Y : YoungDiagram) : Bits (vertexSize m+1) :=
  Fin.cons (α := fun _ => Bool) hit (shape m Y)

variable (z : S.Live)

omit h in
def old (i : (physicalTile z.val).Source) :=
  field m (decide ((nodes z.val.property).interlaced.star ∈ i.val.val))
    (signedIncoming z.val.property (S.geom.rowSize S.cell z.val.val.bits) i).val

omit h in
def new (i : (physicalTile z.val).Target) :=
  field m false (signedOutgoing z.val.property (S.geom.rowSize S.cell z.val.val.bits) i).val

variable {J : Touch c q} (pos : J.Matches s xs)
include pos

theorem take_in (hits : xs.filterMap (actual B) = S.todo) (i : (physicalTile z.val).Source) :
    record B q m a (s::xs) (S.crossing.incoming ⟨z.val,i⟩) ∘ J.chosen m = old z i := by
  rw [old_field (u := ⟨S.geom,S.src,S.cell::S.todo⟩) _ pos,moves h,
    pending_before h hits z i,if_pos pos.1]
  exact congrArg (fun D => field m _ D)
    (before_middle (S.ready.swapAt S.step) (Spectators.orientation S) S.ready.fresh.2.2 z.val i)

theorem take_out (i : (physicalTile z.val).Target) :
    record B q m b xs (S.crossing.outgoing ⟨z.val,i⟩) ∘ J.chosen m = new z i := by
  rw [old_field (u := ⟨S.geom,S.dst,S.todo⟩) _ pos,new_address h,
    pending_off B _ _ pos.1.symm.le]
  exact congrArg (field m false)
    (after_middle (S.ready.swapAt S.step) (Spectators.orientation S) S.ready.fresh.2.2 z.val i)

omit pos

abbrev side (m : ℕ) := vertexSize m + vertexSize m + 1

def sides (v : Bool) (s : Array.Slot) (e : Bits (vertexSize m)) (x : Bits (file m c q)) :
    Bits (side m) :=
  Fin.cons (α := fun _ => Bool) v (Fin.append (vertexAt (pin c s-1) e x)
    (vertexAt (pin c s+1) e x))

def boundary (z : S.Live) : Bits (side m) :=
  Fin.cons (α := fun _ => Bool) (Port.vertical (S.geom.sign (col S.cell.2))) (Fin.append
    (shape m (z.val.val.shape (Spectators.middle S)))
    (shape m (z.val.val.shape (Spectators.middle S+2))))

omit h in
theorem sides_clear (v : Bool) (s : Array.Slot) (e : Bits (vertexSize m)) (x : Bits (file m c q))
    (xs : List Array.Slot) (pos : 0 < pin c s) :
    sides v s e (clear s xs x) = sides v s e x := by
  unfold sides
  rw [clear_other (i := pin c s-1) (by omega),
    clear_other (i := pin c s+1) (by omega)]

variable (track : Track B q m a (s::xs) (source S))
include track

theorem sides_in (i : (physicalTile z.val).Source) :
    sides (Port.vertical (S.geom.sign (col 0))) s (shape m S.geom.right)
      (record B q m a (s::xs) (S.crossing.incoming ⟨z.val,i⟩)) = boundary z := by
  have pos : 0 < pin c s := by
    obtain ⟨l,_,e,_⟩ := h.pos
    unfold pin
    omega
  have eq (j : ℕ) (ne : j ≠ pin c s) :
      (S.crossing.incoming ⟨z.val,i⟩).shape (address B a j) =
        z.val.val.shape (address B a j) := Function.update_of_ne (fixed h j ne) _ _
  erw [sides,common_sign,vertex_value track,vertex_value track,eq _ (by omega),
    eq _ (by omega),left_address h,right_address h]
  rfl

theorem sides_out (i : (physicalTile z.val).Target) :
    sides (Port.vertical (S.geom.sign (col 0))) s (shape m S.geom.right)
      (record B q m b xs (S.crossing.outgoing ⟨z.val,i⟩)) = boundary z := by
  have pos : 0 < pin c s := by
    obtain ⟨l,_,e,_⟩ := h.pos
    unfold pin
    omega
  have eq (j : ℕ) (ne : j ≠ pin c s) :
      (S.crossing.outgoing ⟨z.val,i⟩).shape (address B b j) =
        z.val.val.shape (address B a j) := by
    rw [← stable h j ne]
    exact Function.update_of_ne (fixed h j ne) _ _
  erw [sides,common_sign,vertex_value (track.advance h),vertex_value (track.advance h),
    eq _ (by omega),eq _ (by omega),left_address h,right_address h]
  rfl

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
