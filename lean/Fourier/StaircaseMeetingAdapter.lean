import Fourier.StaircaseMeetingAxes

/-!
# A single compressed-to-processor adapter for each public crossing

The row and column reservations are public. The address family
ranges over all sectors, hit bits and neighboring shapes meeting
these two reservations. The reverse call interchanges which side of
the middle shape supplies the physical row and column.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT Exchange.OpenRun Exchange.OpenRun.Padding.Active
open Rebuild Young.StripSeed Strip Cauchy.Cuts DiagramWindow

namespace Adapter

variable {α : Type} {a : FiniteExterior.Plan} {u m h k n : ℕ}
    {s : Orientation} {r : Bool} {x : α → Bits n}
    {M E : α → YoungDiagram}

def smallEnd (r : Bool) (M E : YoungDiagram) := if r then E else M
def largeEnd (r : Bool) (M E : YoungDiagram) := if r then M else E

structure Legal (r : Bool) (s : Orientation) (h : ℕ) (M E : YoungDiagram) : Prop where
  strip : Valid s (smallEnd r M E) (largeEnd r M E)
  length : (largeEnd r M E).card - (smallEnd r M E).card ≤ h

def boxes (r : Bool) (M E : YoungDiagram) :=
  (largeEnd r M E).cells \ (smallEnd r M E).cells

variable (B : Setup m a u) (room : Nat.sqrt (2*m) ≤ a.K-1) (price : a.K*a.D^3 ≤ u)
    (mid : ∀ z, (M z).card ≤ m) (cap : ∀ z, (E z).card ≤ m)
    (ok : ∀ z, Legal r s h (M z) (E z))

include room price mid cap ok in
theorem openEdge (nz : 0 < n) (cache : Reads x (cache B M))
    (read : Reads x (fun z => packet a h m s (boxes r (M z) (E z)))) :
    CanWrite u 684 x (fun z => shape m (E z)) := by
  apply CanWrite.follow (v := 651) (w := 33) _ (from_cache B cap)
  cases r with
  | false =>
    exact DeltaRead.neighbor B price room false (fun _ => s) M E nz
      (fun z => (ok z).strip) cap (fun z => (ok z).length)
      (wires_of cache) (wires_of read)
  | true =>
    exact DeltaRead.neighbor B price room true (fun _ => s) E M nz
      (fun z => (ok z).strip) mid (fun z => (ok z).length)
      (wires_of cache) (wires_of read)

include B room mid cap ok in
theorem closeEdge (nz : 0 < n) (y : Reads x (fun z => shape m (M z)))
    (z : Reads x (fun z => shape m (E z))) :
    CanWrite u 3107 x (fun z => packet a h m s (boxes r (M z) (E z))) := by
  have le := room.trans (Nat.sub_le _ _)
  cases r with
  | false => exact rebuild B le nz mid y cap z s (fun i => (ok i).strip) h
  | true => exact rebuild B le nz cap z mid y s (fun i => (ok i).strip) h

variable (F : Layer α m a) (r : Bool) (d : Orientation) (h k : ℕ)

def rowSide (z : α) := if r then F.later z else F.prior z
def colSide (z : α) := if r then F.prior z else F.later z

abbrev Family :=
  {z : α // F.sign z = d ∧
    Legal r (dualSign d) h (F.mid z) (rowSide F r z) ∧
    Legal r d k (F.mid z) (colSide F r z)}

def repr (z : Family F r d h k) :=
  let M := F.mid z.val
  Fin.append (cache B F.mid z.val)
    (Fin.append (fun _ : Fin 1 => F.hit z.val)
      (Fin.append (packet a h m (dualSign d) (boxes r M (rowSide F r z.val)))
        (packet a k m d (boxes r M (colSide F r z.val)))))

theorem rowFit (z : Family F r d h k) : (rowSide F r z.val).card ≤ m := by
  cases r
  · exact F.priorFit z.val
  · exact F.laterFit z.val

theorem colFit (z : Family F r d h k) : (colSide F r z.val).card ≤ m := by
  cases r
  · exact F.laterFit z.val
  · exact F.priorFit z.val

theorem openPair (R : CanWrite u 684 x (fun z => shape m (if r then M z else E z)))
    (C : CanWrite u 684 x (fun z => shape m (if r then E z else M z))) :
    CanWrite u 1368 x (fun z => Fin.append (shape m (E z)) (shape m (M z))) := by
  cases r
  · exact R.append C
  · exact C.append R

theorem repr_pos : 0 < Runs.one a + (1+(length a h+length a k)) :=
  Nat.add_pos_right _ (Nat.add_pos_left (Nat.succ_pos _) _)

set_option maxHeartbeats 800000 in
include room price in
theorem forward :
    CanWrite u 1402 (repr B F r d h k) (F.outer ∘ Subtype.val) := by
  let x := repr B F r d h k
  have refl := self_read x
  unfold x repr at refl
  dsimp only at refl
  have image := refl.left
  have mid : CanWrite u 33 x (fun z => shape m (F.mid z.val)) :=
    (CanWrite.read image).follow (from_cache B (R := fun z : Family F r d h k => F.mid z.val) (fun z => F.midFit z.val))
  have row := openEdge (x := x) (r := r) (s := dualSign d) (h := h)
    (M := fun z => F.mid z.val) (E := fun z => rowSide F r z.val) B room price (fun z => F.midFit z.val) (rowFit F r d h k)
    (fun z => z.property.2.1) (repr_pos h k) image refl.right.right.left
  have col := openEdge (x := x) (r := r) (s := d) (h := k)
    (M := fun z => F.mid z.val) (E := fun z => colSide F r z.val) B room price (fun z => F.midFit z.val) (colFit F r d h k)
    (fun z => z.property.2.2) (repr_pos h k) image refl.right.right.right
  have sign : CanWrite u 1 x (fun z (_ : Fin 1) => Port.vertical (F.sign z.val)) :=
    CanWrite.wires B.library (repr_pos h k) (fun _ =>
      .inr ⟨Port.vertical d,fun z => congrArg _ z.property.1⟩)
  have pair := openPair (M := F.later ∘ Subtype.val) (E := F.prior ∘ Subtype.val) r row col
  exact (sign.cons pair).append ((CanWrite.read refl.right.left).cons mid)


theorem readFields :
    let x := F.outer ∘ (Subtype.val : Family F r d h k → α)
    Reads x (fun z => shape m (F.mid z.val)) ∧
      Reads x (fun z => shape m (rowSide F r z.val)) ∧
      Reads x (fun z => shape m (colSide F r z.val)) ∧
      Reads x (fun z (_ : Fin 1) => F.hit z.val) := by
  intro x
  have p := self_read x
  unfold x Function.comp Layer.outer Layer.body Layer.header Padding.Active.field at p
  have t := p.left.tail
  refine ⟨p.right.tail,?_,?_,fun _ => p.right.head⟩
  · cases r
    · exact t.left
    · exact t.right
  · cases r
    · exact t.right
    · exact t.left

set_option maxHeartbeats 800000 in
include room in
theorem backward :
    CanWrite u 7004 (F.outer ∘ Subtype.val) (repr B F r d h k) := by
  let x := F.outer ∘ (Subtype.val : Family F r d h k → α)
  have nz : 0 < side m + (vertexSize m+1) := Nat.add_pos_right _ (Nat.succ_pos _)
  obtain ⟨p,q,s,l⟩ := readFields F r d h k
  have data := to_cache B (R := fun z : Family F r d h k => F.mid z.val)
    (fun z => F.midFit z.val) p nz
  have row := closeEdge (x := x) (r := r) (s := dualSign d) (h := h)
    (M := fun z => F.mid z.val) (E := fun z => rowSide F r z.val) B room
    (fun z => F.midFit z.val) (rowFit F r d h k) (fun z => z.property.2.1) nz p q
  have col := closeEdge (x := x) (r := r) (s := d) (h := k)
    (M := fun z => F.mid z.val) (E := fun z => colSide F r z.val) B room
    (fun z => F.midFit z.val) (colFit F r d h k) (fun z => z.property.2.2) nz p s
  exact data.append ((CanWrite.read l).append (row.append col))

include price room in
theorem pair (P : Acts B F) :
    CanWrite u 13490 (repr B F r d h k) (F.ready B ∘ Subtype.val) ∧
    CanWrite u 13963 (F.ready B ∘ Subtype.val) (repr B F r d h k) :=
  ⟨(forward B room price F r d h k).follow (P.write.pre Subtype.val),
    ((recover B F P).pre Subtype.val).follow (backward B room F r d h k)⟩

end Adapter
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
