import Fourier.StaircaseSweepTrack

/-!
# Public tape positions for private strip lengths

The whole width of every line is committed before the active sizes are
known. Its last, possibly many, blank slots are never overwritten by
another strip. No gate address uses the current rank.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open RectangleSchedule RectangleSchedule.Geometry Contents Young Young.StripSeed
open Sweep Peel CliffordT

structure Slots (n h : ℕ) (reserved : ℕ → ℕ) where
  part : ∀ i < n, Fin (reserved i) ↪ Fin h
  disjoint : ∀ i j hi hj, i < j → ∀ u v, part i hi u ≠ part j hj v

variable {b n h d : ℕ} {r : ℕ → ℕ} {F : ℕ → YoungDiagram} {g : Geometry}

def shorten (D : YoungDiagram) {E : YoungDiagram} (U : Fill E) : Fill D :=
  if k : ∃ T : Fill D, Extends T U then k.choose else Packet.reference D

theorem shortened {D E : YoungDiagram} {T : Fill D} {U : Fill E}
    (size : D.card ≤ E.card) (extendsTo : Extends T U) :
    shorten D U = T := by
  rw [shorten,dif_pos (show ∃ Z : Fill D, Extends Z U from ⟨T,extendsTo⟩)]
  have claim : ∃ Z : Fill D, Extends Z U := ⟨T,extendsTo⟩
  apply Tableau.ext
  intro i
  exact (claim.choose_spec (i.castLE size) i rfl).symm.trans (extendsTo _ i rfl)

namespace Slots
variable (L : Slots n h r) (C : Track b g F n r)

def index (i : ℕ) (hi : i < n) := Tape.take (L.part i hi) (C.active i hi)

def ink (w : Tape.words h d) : ∀ i, i ≤ n → Fill (F i) → Tape.words h d
  | 0,_,_ => w
  | i+1,hi,U => Tape.write (L.index C i hi) (ink w i (Nat.le_of_succ_le hi) (shorten (F i) U))
      (Diagram.suffix (g.sign (.row i)) (C.len hi) b U)

theorem update (w : Tape.words h d) {i : ℕ} (hi : i < n)
    {T : Fill (F i)} {U : Fill (F (i+1))} (e : Extends T U) :
    L.ink C w (i+1) hi U = Tape.write (L.index C i hi) (L.ink C w i hi.le T)
      (Diagram.suffix (g.sign (.row i)) (C.len hi) b U) := by
  rw [ink,shortened (size_le (C.valid i hi).le) e]

theorem untouched (w : Tape.words h d) {i : ℕ} (hi : i ≤ n) (T : Fill (F i)) (j : Fin h)
    (free : ∀ k (hk : k < i) u, L.index C k (hk.trans_le hi) u ≠ j) :
    L.ink C w i hi T j = w j := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [ink,Tape.untouched]
    · exact ih _ _ (fun k hk => free k (Nat.lt_succ_of_lt hk))
    · rintro ⟨u,e⟩
      exact free i (Nat.lt_succ_self _) u e

def Clear (w : Tape.words h d) := ∀ i (hi : i < n) u, w (L.part i hi u) = fun _ => false

theorem ready {w : Tape.words h d} (ok : L.Clear w) {i : ℕ} (hi : i < n)
    (T : Fill (F i)) (j : Fin (r i)) :
    L.ink C w i hi.le T (L.part i hi j) = fun _ => false := by
  apply (L.untouched C w hi.le T _ ?_).trans (ok i hi j)
  intro k hk u
  exact L.disjoint k i (hk.trans hi) hi hk (u.castLE (C.active k (hk.trans hi))) j

theorem preserve {m : ℕ} {a : ℕ → ℕ} (R : Slots m h a)
    (hdis : ∀ i j hi hj u v, L.part i hi u ≠ R.part j hj v)
    {w : Tape.words h d} (ok : R.Clear w) (T : Fill (F n)) :
    R.Clear (L.ink C w n le_rfl T) := by
  intro j hj v
  apply (L.untouched C w le_rfl T _ ?_).trans (ok j hj v)
  intro i hi u
  exact hdis _ _ hi hj (u.castLE (C.active i hi)) v

end Slots
end Fourier.Staircase.Profile
