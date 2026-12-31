import Fourier.StaircaseExchangeBankBoard

/-!
# The idle inverse reads a public neighbor

An inactive row duplicates its left endpoint before the crossing
and its right endpoint after it. Hence recovering the erased field
on an idle branch requires only wiring. The terminal vertex is
kept in the header when it lies outside the stored file.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule RectangleSchedule.UnitGrid.Chunks CliffordT

variable {m c q : ℕ} {s : Array.Slot} {xs : List Array.Slot} {B : Banks c}
    {a b : Frontier} {u : Frame} {J : Touch c q}

def vertexAt (i : ℕ) (endpoint : Bits (vertexSize m)) (x : Bits (file m c q)) :
    Bits (vertexSize m) :=
  if e : i < 2*c+q then fun j => x (Fin.natAdd (2*c*q) (finProdFinEquiv (⟨i,e⟩,j)))
  else endpoint

def fallback (i : ℕ) (endpoint : Bits (vertexSize m)) (x : Bits (file m c q)) :=
  Fin.cons (α := fun _ => Bool) false (vertexAt i endpoint x)

theorem clear_other {i : ℕ} (ne : i ≠ pin c s) (endpoint : Bits (vertexSize m))
    (x : Bits (file m c q)) :
    vertexAt i endpoint (clear s xs x) = vertexAt i endpoint x := by
  unfold vertexAt
  split
  · funext j
    simp only [clear,Fin.append_right,Binary.field_at,if_neg ne]
  · rfl

theorem vertex_value (track : Track B q m a xs u) (x : u.Key) (i : ℕ) :
    vertexAt i (shape m u.geom.right) (record B q m a xs x) =
      shape m (x.shape (address B a i)) := by
  unfold vertexAt
  split
  · funext j
    simp only [record,Fin.append_right,spine,Binary.field_at,Function.comp_apply]
  · next h =>
    have e : a.length ≤ i := by rw [track.edgeCount];omega
    rw [address,List.take_of_length_le e,track.projected,x.finish _ le_rfl]

theorem selected {ys : List Array.Slot} (x : u.Key) (pos : J.Matches s xs)
    (quiet : pending B q ys x.bits J.hit = false) :
    record B q m a ys x ∘ J.chosen m =
      Fin.cons (α := fun _ => Bool) false (shape m (x.shape (address B a (pin c s)))) := by
  funext j
  cases j using Fin.cases with
  | zero => rw [Function.comp_apply,Touch.bit_at,Touch.bit,record,Fin.append_left,quiet,Fin.cons_zero]
  | succ j =>
    rw [Function.comp_apply,Touch.cell_at,Touch.cell,Fin.cons_succ]
    erw [record,Fin.append_right,spine,Binary.field_at,Function.comp_apply,pos.2]

variable (y : Track B q m a (s::xs) u) (h : Here B s a b (.idle (m := m) u))
    (pos : J.Matches s xs) (x : u.Key)
include y h pos

theorem left_fallback :
    fallback (pin c s-1) (shape m u.geom.right) (clear s xs (record B q m a (s::xs) x)) =
      record B q m a (s::xs) x ∘ J.chosen m := by
  have quiet : pending B q (s::xs) x.bits J.hit = false := by
    rw [pending_idle h]
    exact pending_off B _ _ pos.1.symm.le
  obtain ⟨l,d,e,ha,_⟩ := h.pos
  have eq : address B a (pin c s-1) = address B a (pin c s) := by
    rw [ha,pin,← e,Nat.add_sub_cancel,left,middle_in,h.miss,if_pos rfl,Nat.add_zero]
  rw [selected x pos quiet,fallback,clear_other (by unfold pin;omega),vertex_value y,eq]

theorem right_fallback :
    fallback (pin c s+1) (shape m u.geom.right) (clear s xs (record B q m b xs x)) =
      record B q m b xs x ∘ J.chosen m := by
  have quiet : pending B q xs x.bits J.hit = false := pending_off B _ _ pos.1.symm.le
  obtain ⟨l,d,e,ha,hb⟩ := h.pos
  have eq : address B b (pin c s+1) = address B b (pin c s) := by
    rw [← stable h _ (by omega),ha,hb,pin,← e,right,middle_out,h.miss,if_pos rfl]
  rw [selected x pos quiet,fallback,clear_other (by omega),vertex_value (y.advance h),eq]

end Fourier.Staircase.Exchange.OpenRun.Padding
