import Fourier.StaircaseExchangeBankStep

/-!
# Pending bits at fixed addresses

A public slot has one wire whether or not its row exists. Bit
positions below the current one are unchanged. All higher positions
are zero, so neither compacting nor indexing a variable table is
required during the sweep.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule RectangleSchedule.Geometry CliffordT

variable {c q m : ℕ} (B : Banks c) {xs : List Array.Slot} {s : Array.Slot}
    {cs : List Cell} {d : Cell}

def pick (T : BitTable cs) (s : Array.Slot) : Bool :=
  match actual B s with
  | some k => if h : k ∈ cs then T ⟨k,h⟩ else false
  | none => false

def pending (q : ℕ) (xs : List Array.Slot) (T : BitTable cs) : Bits (2*c*q) := fun i =>
  if h : i.val < xs.reverse.length then pick B T xs.reverse[i.val] else false

theorem pending_inj (len : xs.length ≤ 2*c*q) (hits : xs.filterMap (actual B) = cs) :
    Function.Injective (pending (cs := cs) B q xs) := by
  intro x y eq
  funext k
  obtain ⟨k,hk⟩ := k
  obtain ⟨s,hs,e⟩ := List.mem_filterMap.mp (show k ∈ xs.filterMap (actual B) by rwa [hits])
  obtain ⟨i,hi,rfl⟩ := List.mem_iff_getElem.mp (List.mem_reverse.mpr hs)
  have a := congrFun eq ⟨i,hi.trans_le (by simpa using len)⟩
  simp only [pending,dif_pos hi,pick,e,dif_pos hk] at a
  exact a

theorem pending_off (T : BitTable cs) (i : Fin (2*c*q)) (h : xs.length ≤ i.val) :
    pending B q xs T i = false := by
  rw [pending,dif_neg (by simpa using Nat.not_lt.mpr h)]

theorem new_bit (s : Array.Slot) (T : BitTable cs) (i : Fin (2*c*q)) :
    pending B q (s::xs) T i = if i.val = xs.length then pick B T s else pending B q xs T i := by
  by_cases lt : i.val < xs.reverse.length
  · have h : i.val < (s::xs).reverse.length := by simp at lt ⊢;omega
    rw [pending,dif_pos h,if_neg (by simp at lt;omega),pending,dif_pos lt]
    simp only [List.reverse_cons,List.getElem_append_left lt]
  · by_cases e : i.val = xs.length
    · have h : i.val < (s::xs).reverse.length := by simp [e]
      rw [pending,dif_pos h,if_pos e]
      simp [e]
    · have h : (s::xs).length ≤ i.val := by simp at lt ⊢;omega
      rw [pending_off B T i h,if_neg e,pending_off B T i ((Nat.le_succ _).trans h)]

variable {B} {a b : Frontier} {S : Sweep.Site m}

theorem pending_future (matchCells : xs.filterMap (actual B) = cs)
    (fresh : d ∉ cs) (T : BitTable (d::cs)) :
    pending B q xs T = pending B q xs (expose fresh T).2 := by
  funext i
  unfold pending
  split
  · next h =>
    unfold pick
    cases e : actual B xs.reverse[i.val] with
    | none => rfl
    | some k =>
      have hk : k ∈ cs := matchCells ▸ List.mem_filterMap.mpr
        ⟨_,List.mem_reverse.mp (List.getElem_mem h),e⟩
      simp only [dif_pos hk,dif_pos (List.mem_cons_of_mem d hk)]
      rfl
  · rfl

theorem pending_before (h : Here B s a b (.cell S))
    (hits : xs.filterMap (actual B) = S.todo) (z : S.Live)
    (i : (physicalTile z.val).Source) (k : Fin (2*c*q)) :
    pending B q (s::xs) (S.crossing.incoming ⟨z.val,i⟩).bits k =
      if k.val = xs.length then decide
        ((DiagramWindow.nodes z.val.property).interlaced.star ∈ i.val.val)
      else pending B q xs z.val.val.bits k := by
  let x := S.crossing.incoming ⟨z.val,i⟩
  have e := h.label.symm
  change actual B s = some S.cell at e
  rw [new_bit,pending_future hits S.ready.fresh.2.2]
  have st : pick B x.bits s = decide
      ((DiagramWindow.nodes z.val.property).interlaced.star ∈ i.val.val) := by
    unfold pick
    rw [e]
    simp only [dif_pos List.mem_cons_self]
    apply Bool.eq_iff_iff.mpr
    rw [decide_eq_true_eq]
    exact exposed_star (S.ready.swapAt S.step) (Spectators.orientation S) S.ready.fresh.2.2 _ i
  have tail : (expose S.ready.fresh.2.2 x.bits).2 = z.val.val.bits := by
    let t := Spectators.middle S
    let d := S.geom.rowSize S.cell z.val.val.bits
    let Y := (DiagramWindow.signedIncoming z.val.property d i).val
    exact congrArg Prod.snd ((expose S.ready.fresh.2.2).apply_symm_apply
      (bit (z.val.val.shape t) Y d,z.val.val.bits))
  change (if k.val = xs.length then pick B x.bits s else
    pending B q xs (expose S.ready.fresh.2.2 x.bits).2 k) = _
  rw [st,tail]

theorem pending_idle {u : Frame} (h : Here B s a b (.idle (m := m) u)) (T : BitTable cs) :
    pending B q (s::xs) T = pending B q xs T := by
  funext i
  rw [new_bit]
  split
  · next eq =>
    have e : actual B s = none := h.label.symm
    rw [pending_off B T i eq.symm.le,pick,e]
  · rfl

end Fourier.Staircase.Exchange.OpenRun.Padding
