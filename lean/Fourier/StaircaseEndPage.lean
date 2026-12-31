import Fourier.StaircaseEndInspect

/-!
# Prefix invariant of the coordinate writer

At an intermediate time only the strictly earlier lines and a prefix
of the current line have been written. A move across a line of zero
capacity preserves the whole array.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Stream
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks
open Sweep CliffordT

variable {b : ℕ} {f : Frontier} {g H : Geometry} {cs : List Cell} (x : g.Cut f cs)

def point (x : g.Cut f cs) (i j : ℕ) (a : Store.Address H f) : Cell :=
  if a.1.val < i ∨ a.1.val = i ∧ a.2.val < j then
    Store.position (Store.change x a.1.val) a.2.val
  else (0,0)

def page (H : Geometry) (b : ℕ) (x : g.Cut f cs) (i j : ℕ) : Bits (storeSize b) :=
  Fin.append (Store.pending (bitReserve b) x.bits) (Binary.array b (2*b)
    (fun k : Fin (Store.count H f) => point (H := H) x i j (finSigmaFinEquiv.symm k)))

theorem start :
    page H b x 0 0 = Fin.append (Store.pending (bitReserve b) x.bits)
      (blank (Binary.width b (2*b))) := by
  simp only [page,point,Nat.not_lt_zero,and_false,or_false,if_false]
  apply congrArg (Fin.append _)
  funext i
  obtain ⟨⟨u,v⟩,rfl⟩ := finProdFinEquiv.surjective i
  rw [Binary.array,Binary.field_at]
  have z : Binary.pair b (0,0) = blank _ := by
    funext j
    cases j using Fin.addCases <;> simp only [Binary.pair,Binary.number,Toggle.zero_bits,Fin.append_left,Fin.append_right] <;> rfl
  split <;> rw [z] <;> rfl

theorem finish : page H b x f.length 0 = Reserve.code H b x := by
  have eq (a : Store.Address H f) :
      point x f.length 0 a = Store.position (Store.change x a.1.val) a.2.val :=
    if_pos (Or.inl a.1.isLt)
  simp only [page,eq,Reserve.code]
  rfl

variable (room : Store.count H f ≤ 2*b) (i : Fin f.length) (j : Fin (H.capacity (f.get i)))

theorem next_line : page H b x i.val (H.capacity (f.get i)) = page H b x (i.val+1) 0 := by
  have eq (a : Store.Address H f) :
      point x i.val (H.capacity (f.get i)) a = point x (i.val+1) 0 a := by
    have h : (a.1.val < i.val ∨ a.1.val = i.val ∧ a.2.val < H.capacity (f.get i)) ↔
        (a.1.val < i.val+1 ∨ a.1.val = i.val+1 ∧ a.2.val < 0) := by
      have t (e : a.1.val = i.val) : a.2.val < H.capacity (f.get i) := by
        rw [← Fin.ext e]; exact a.2.isLt
      omega
    simp only [point,h]
  simp only [page,eq]

def destination : Fin (LocalRows.width b) ↪ Fin (storeSize b) where
  toFun := LocalRows.wires room i j
  inj' := by
    intro u v e
    have h := Fin.natAdd_injective (Binary.width b (2*b)) (bitReserve b) e
    exact (Prod.mk.inj (finProdFinEquiv.injective h)).2

theorem content (s t : ℕ) :
    page H b x s t ∘ destination room i j =
      Binary.pair b (point x s t (H := H) ⟨i,j⟩) := by
  funext u
  have ok : (Factor.Sensor.slot room i j).val < Store.count H f :=
    (finSigmaFinEquiv (n := fun k => H.capacity (f.get k)) ⟨i,j⟩).isLt
  change page H b x s t (LocalRows.wires room i j u) = _
  erw [LocalRows.wires,page,Fin.append_right,Binary.array,
    Binary.field_at,dif_pos ok]
  simp only [Factor.Sensor.slot,Fin.val_castLE,Fin.eta,Equiv.symm_apply_apply]

theorem clear : page H b x i.val j.val ∘ destination room i j = blank _ := by
  rw [content,point,if_neg (by simp)]
  funext u
  cases u using Fin.addCases <;> simp only [Binary.pair,Binary.number,Toggle.zero_bits,Fin.append_left,Fin.append_right] <;> rfl

theorem filled : page H b x i.val (j.val+1) ∘ destination room i j =
    Binary.pair b (Store.position (Store.change x i.val) j.val) := by
  rw [content,point,if_pos (by simp)]

theorem quiet :
    SameOutside (destination room i j) (page H b x i.val j.val) (page H b x i.val (j.val+1)) := by
  intro u miss
  change Fin (bitReserve b + Binary.width b (2*b)) at u
  cases u using Fin.addCases with
  | left u => simp only [page,Fin.append_left]
  | right u =>
    obtain ⟨⟨s,t⟩,rfl⟩ := finProdFinEquiv.surjective u
    simp only [page,Fin.append_right,Binary.array,Binary.field_at]
    split
    · next hs =>
      let a : Store.Address H f := finSigmaFinEquiv.symm ⟨s.val,hs⟩
      have ne : a ≠ ⟨i,j⟩ := by
        intro e
        have fwd := congrArg (finSigmaFinEquiv (n := fun k => H.capacity (f.get k))) e
        rw [show a = _ from rfl,Equiv.apply_symm_apply] at fwd
        have he : s = Factor.Sensor.slot room i j := by
          have he := congrArg Fin.val fwd
          exact Fin.ext he
        exact miss ⟨t,by rw [he];rfl⟩
      have n : ¬ (a.1.val = i.val ∧ a.2.val = j.val) := by
        rintro ⟨h,k⟩
        apply ne
        obtain ⟨i',j'⟩ := a
        change i'.val = i.val at h
        obtain rfl : i' = i := Fin.ext h
        rw [show j' = j from Fin.ext k]
      have eq : point x i.val j.val a = point x i.val (j.val+1) a := by
        simp only [point]
        split <;> split <;> first | rfl | omega
      exact congrArg (fun z => Binary.pair b z t) eq
    · rfl

end Fourier.Staircase.Profile.EdgeScan.Stream
