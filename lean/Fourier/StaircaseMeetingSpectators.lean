import Fourier.StaircaseMeetingFields

/-!
# An unchanged spectator register across an actual crossing

Only the bit at the end of the reversed pending array and the two
named run records may differ. The same erased register serves as the
spectator on the two processor calls.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT RectangleSchedule RectangleSchedule.Geometry

variable {b N p t : ℕ} (S : Site b) (R : Shelf (allocation N p t b) b S.rows S.cols)
    (space : S.todo.length < bitReserve b) (z : S.Live)

abbrev input (i : (physicalTile z.val).Source) : S.Input := S.crossing.incoming ⟨z.val,i⟩
abbrev output (i : (physicalTile z.val).Target) : S.Output := S.crossing.outgoing ⟨z.val,i⟩

theorem location {f : Frontier} {e : Edge} (nd : f.Nodup) {j : ℕ} (hit : f[j]? = some e) :
    f.idxOf e = j := by
  obtain ⟨h,rfl⟩ := List.getElem?_eq_some_iff.mp hit
  exact List.get_idxOf nd ⟨j,h⟩

theorem at_in (i : (physicalTile z.val).Source) (j : ℕ) (ne : j ≠ S.middle+1) :
    (input S z i).shape j = z.val.val.shape j := Function.update_of_ne ne _ _

theorem at_out (i : (physicalTile z.val).Target) (j : ℕ) (ne : j ≠ S.middle+1) :
    (output S z i).shape j = z.val.val.shape j := Function.update_of_ne ne _ _

theorem off_index {e : Edge} (hit : e ∈ initial S.rows S.cols) (ne : ¬ incident S.cell e) :
    S.src.idxOf e ≠ S.middle ∧ S.src.idxOf e ≠ S.middle+1 ∧ S.dst.idxOf e = S.src.idxOf e := by
  have h := S.ready.swapAt S.step
  have m : e ∈ S.src := by
    obtain ⟨_,_,u⟩ := S.ready
    exact u.perm.mem_iff.mp hit
  have p := List.getElem?_idxOf m
  have l : S.src.idxOf e ≠ S.middle := fun t => ne (Or.inl (Option.some.inj
    (p.symm.trans ((congrArg (fun k => S.src[k]?) t).trans h.first))))
  have r : S.src.idxOf e ≠ S.middle+1 := fun t => ne (Or.inr (Option.some.inj
    (p.symm.trans ((congrArg (fun k => S.src[k]?) t).trans h.second))))
  exact ⟨l,r,location (S.ready.advance S.step).nodup ((h.rest _ l r).symm.trans p)⟩

def hit (i : (physicalTile z.val).Source) :=
  (expose S.ready.fresh.2.2 (input S z i).bits).1

theorem expose_in (i : (physicalTile z.val).Source) :
    (expose S.ready.fresh.2.2 (input S z i).bits).2 = z.val.val.bits := by
  change (expose S.ready.fresh.2.2 ((expose S.ready.fresh.2.2).symm (_,z.val.val.bits))).2 = _
  rw [Equiv.apply_symm_apply]

theorem outside_in (i : (physicalTile z.val).Source) :
    SameOutside ((window S space).focus R) (R.record (input S z i)) (tag S R z) := by
  apply Window.away
  · intro j miss
    have h : j.val ≠ S.todo.length := fun e => miss (Fin.ext e)
    rw [Store.pending_cons S.ready.fresh.2.2,if_neg h,expose_in]
  · intro e m ne
    change ¬incident S.cell e at ne
    obtain ⟨l,r,_⟩ := off_index S m ne
    rw [if_neg ne,Shelf.blocks,Shelf.blocks,Store.change,Store.change,at_in S z i _ r,
      visible S z _ r,at_in S z i _ (by omega),visible S z _ (by omega)]

theorem outside_out (i : (physicalTile z.val).Target) :
    SameOutside ((window S space).focus R) (R.record (output S z i)) (tag S R z) := by
  apply Window.away
  · intro j _
    rfl
  · intro e m ne
    change ¬incident S.cell e at ne
    obtain ⟨l,r,p⟩ := off_index S m ne
    rw [if_neg ne,Shelf.blocks,Shelf.blocks,p,Store.change,Store.change,at_out S z i _ r,
      visible S z _ r,at_out S z i _ (by omega),visible S z _ (by omega)]

theorem quiet_tag : tag S R z ∘ (window S space).focus R = (fun _ => false) := by
  rw [tag,Window.read]
  have zero : Store.pending (bitReserve b) z.val.val.bits (window S space).pending = false := by
    rw [Store.pending,dif_neg (by simp [window])]
  rw [if_pos (show incident S.cell (.row (window S space).cell.1) from Or.inl rfl),
    if_pos (show incident S.cell (.col (window S space).cell.2) from Or.inr rfl)]
  funext u
  cases u using Fin.addCases with
  | left u => rw [Fin.append_left,zero]
  | right u =>
    rw [Fin.append_right]
    cases u using Fin.addCases <;> simp

def operand (c : Bool) (L U : Finset Cell) : Bits ((window S space).width R) :=
  Fin.append (fun _ : Fin 1 => c)
    (Fin.append (packet (allocation N p t b) (R.full (.row S.cell.1)) b (S.geom.sign (.row S.cell.1)) L)
      (packet (allocation N p t b) (R.full (.col S.cell.2)) b (S.geom.sign (.col S.cell.2)) U))

theorem focus_in (i : (physicalTile z.val).Source) :
    R.record (input S z i) ∘ (window S space).focus R =
      operand S R space (hit S z i) (Store.change (input S z i) S.middle)
        (Store.change (input S z i) (S.middle+1)) := by
  have h := S.ready.swapAt S.step
  rw [Shelf.record,Window.read]
  have e : Store.pending (bitReserve b) (input S z i).bits (window S space).pending = hit S z i := by
    rw [Store.pending_cons S.ready.fresh.2.2,if_pos (show (window S space).pending.val = S.todo.length from rfl)]
    rfl
  have row : S.src.idxOf (.row (window S space).cell.1) = S.middle := location S.ready.nodup h.first
  have col : S.src.idxOf (.col (window S space).cell.2) = S.middle+1 := location S.ready.nodup h.second
  simp only [e,Shelf.blocks,row,col]
  rfl

theorem focus_out (i : (physicalTile z.val).Target) :
    R.record (output S z i) ∘ (window S space).focus R =
      operand S R space false (Store.change (output S z i) (S.middle+1))
        (Store.change (output S z i) S.middle) := by
  have h := S.ready.swapAt S.step
  have nd := (S.ready.advance S.step).nodup
  rw [Shelf.record,Window.read]
  have e : Store.pending (bitReserve b) (output S z i).bits (window S space).pending = false := by
    rw [Store.pending,dif_neg (by simp [window])]
  have row : S.dst.idxOf (.row (window S space).cell.1) = S.middle+1 := location nd h.newSecond
  have col : S.dst.idxOf (.col (window S space).cell.2) = S.middle := location nd h.newFirst
  simp only [e,Shelf.blocks,row,col]
  rfl

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
