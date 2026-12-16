import Fourier.GridChunks

/-!
# Real subgroup positions for slabs and signed runs

Combine the chunk offset, the public slab label interval and the
within-slab line offset. The resulting ambient permutation is the one
used by both the local extraction and the sign constraint.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Slots
open Geometry Young Strip Contents Contents.Reading Layout Carrier.Circuit

variable {n k h b : ℕ} (U : Slots n k)

def sub (o l : ℕ) (cap : o + l ≤ k) : Slots n l where
  offset := U.offset + o
  fit := by rw [Nat.add_assoc]; exact (Nat.add_le_add_left cap _).trans U.fit

theorem sub_perm (o l : ℕ) (cap : o + l ≤ k) (g : GroupN l) :
    (U.sub o l cap).perm g = U.perm ((StripSeed.band o k l cap).embed g) := by
  induction g using PermLift.induction with
  | one => simp
  | step g i j _ ih =>
    rw [map_mul,map_mul,map_mul,ih]
    congr 1
    rw [perm,Interval.embed_swap,Interval.embed_swap,perm,Interval.embed_swap]
    simp [sub,StripSeed.band,add_assoc]

theorem band_perm {A : Shape k} {B : Shape h} (V : Contents.Band B A)
    (cap : V.offset + h ≤ k) (g : GroupN h) :
    (U.sub V.offset h cap).perm g = U.perm (V.embed g) := by
  rw [sub_perm]
  apply congrArg U.perm
  have he : (StripSeed.band V.offset k h cap).slot = V.slot :=
    funext fun i => Fin.ext (V.pos i).symm
  induction g using PermLift.induction with
  | one => simp
  | step g i j _ ih =>
    rw [map_mul,map_mul,ih,Interval.embed_swap,V.embed_swap,he]

variable (A : Shape k) (sch : Schedule b) (fit : k ≤ w b)
include sch fit
theorem position_order : Monotone (fun j => position A b j 0) := by
  apply monotone_nat_of_le_succ
  intro j
  rw [← position_end A sch fit]
  exact pos_mono A _ (Nat.zero_le _)

theorem slab_bound (p : Tag b) :
    position A b p.1 p.2 + volume A b p.1 p.2 ≤ k := by
  rw [position_next]
  calc
    _ ≤ position A b p.1 (count b) := pos_mono A _ p.2.isLt
    _ = position A b (p.1+1) 0 := position_end A sch fit _
    _ ≤ position A b (t b) 0 := position_order A sch fit p.1.isLt
    _ = _ := position_full A sch fit

def localSlot (sch : Schedule b) (fit : k ≤ w b) (p : Tag b) :
    Slots n (volume A b p.1 p.2) :=
  U.sub (position A b p.1 p.2) (volume A b p.1 p.2) (slab_bound A sch fit p)

theorem local_perm (p : Tag b) (g : GroupN (volume A b p.1 p.2)) :
    (U.localSlot A sch fit p).perm g = U.perm ((Reading.carrier A b p.1 p.2).embed g) :=
  U.band_perm (Reading.carrier A b p.1 p.2) (slab_bound A sch fit p) g

variable {a : Frontier} {cs : List RectangleSchedule.Cell}

theorem local_carrier (p : Tag b) (axis : Axis) (s : Orientation) (av : Ready n n a cs) :
    localAction A (U.carrier axis s av) p = (U.localSlot A sch fit p).carrier axis s av := by
  funext g
  simp only [localAction,Slots.carrier,local_perm]

def lineSlot (sch : Schedule b) (fit : k ≤ w b) (p : Tag b) (d : Orientation) (i : ℕ) :
    Slots n (length d (tile A p).val i) :=
  (U.localSlot A sch fit p).sub (Reading.offset d (tile A p).val i)
    (length d (tile A p).val i) (fits d (tile A p) i)

theorem line_carrier (p : Tag b) (d : Orientation) (i : ℕ)
    (g : GroupN (length d (tile A p).val i))
    (axis : Axis) (s : Orientation) (av : Ready n n a cs) :
    localAction A (U.carrier axis s av) p ((Reading.run d (tile A p) i).embed g) =
      (U.lineSlot A sch fit p d i).carrier axis s av g := by
  rw [local_carrier U A sch fit]
  simp only [Slots.carrier,lineSlot,sub_perm,Reading.run]
  rfl

end Fourier.RectangleSchedule.UnitGrid.Slots
