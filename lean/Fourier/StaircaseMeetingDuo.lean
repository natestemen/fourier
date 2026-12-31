import Fourier.StaircaseMeetingRanked

/-!
# Two simultaneous tableau tapes with a spectator block

The same Boolean conversions work for variable tableau sizes. The
one-line permutation and the exterior address need no arithmetic.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open Exchange.OpenRun.Padding.Active Chunks Strip

variable {α : Type} {n b d u v q h g r l : ℕ}

theorem CanWrite.together {x : α → Bits q} {y : α → Bits h} {a : α → Bits g} {c : α → Bits r}
    (A : CanWrite u v x y) (B : CanWrite u l a c) :
    CanWrite u (v+l) (fun z => Fin.append (x z) (a z)) (fun z => Fin.append (y z) (c z)) := by
  have first : CanWrite u 0 (fun z => Fin.append (x z) (a z)) x := CanWrite.refl.fst
  have last : CanWrite u 0 (fun z => Fin.append (x z) (a z)) a := CanWrite.refl.snd
  simpa only [Nat.zero_add] using ((first.follow A).append (last.follow B))

namespace Diagonal
variable (pos : 0 < b) (large : 2*b < 2^d) (lib : Library (2*b) (d+1) u)
    (ranks : Ranked (2*b) (d+1) u) (a c : Orientation) (x y : α → Table b) (t : α → Bits q)

def coordinate (a c : Orientation) (d : ℕ) (x y : α → Table b) (t : α → Bits q) (z : α) :=
  Fin.append (Fin.append (boxes a d (x z)) (boxes c d (y z))) (t z)

def signed (a c : Orientation) (d : ℕ) (x y : α → Table b) (t : α → Bits q) (z : α) :=
  Fin.append (Fin.append (tape a d (x z)) (tape c d (y z))) (t z)

include pos large lib in
theorem produce : CanWrite u 8 (coordinate a c d x y t) (signed a c d x y t) :=
  (((write a pos large lib).pre x).together ((write c pos large lib).pre y)).together
    (CanWrite.refl (x := t))

include pos large lib ranks in
theorem restore : CanWrite u 20 (signed a c d x y t) (coordinate a c d x y t) :=
  (((read a pos large lib ranks).pre x).together ((read c pos large lib ranks).pre y)).together
    (CanWrite.refl (x := t))

end Diagonal

namespace Outside
open Diagonal RectangleSchedule.Geometry.Inbound Young.Cut.Panel

variable {s : Orientation} (W : Tile n) (fit : n ≤ b)

def rowTable (z : First W s) : Table b :=
  let Y := W.view z.1
  let le : (W.place.active Y).left.card ≤ b :=
    ((W.place.active Y).rank_mono (Nat.zero_le W.cols.size)).trans ((W.top_le Y).trans fit)
  ⟨_,le,_,rowIndex (g := W.place.active Y) z.2 (W.thin Y)⟩

def colTable (z : First W s) : Table b :=
  let Y := W.view z.1
  let le : (W.place.active Y).right.card ≤ b :=
    ((rowRank_mono (W.place.active Y) (Nat.zero_le W.rows.size)).trans_eq
      (W.balance Y).symm).trans ((W.top_le Y).trans fit)
  ⟨_,le,_,colIndex (g := W.place.active Y) z.2 (W.thin Y)⟩

def images (b : ℕ) (z : First W s) :=
  oneLine b (Young.Cut.base (ticket (W.place.signs (W.view z.1)) z.2))

def finalTable (row : Bool) (z : Last W s) : Table b :=
  let Y := W.view z.1
  let out := W.printLabel Y (W.roots Y) z.2
  ⟨_,(W.top_le Y).trans fit,out.1,if row then out.2.1 else out.2.2⟩

def lowBoxes (a : Orientation) (d : ℕ) :=
  coordinate (sign a false) (sign a true) d (rowTable W (s := s) fit) (colTable W fit) (images W b)

def highBoxes (a : Orientation) (d : ℕ) :=
  coordinate (sign a false) (sign a true) d (finalTable W (s := s) fit true) (finalTable W fit false)
    (fun _ => blank (b*sizeBits b))

end Outside
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
