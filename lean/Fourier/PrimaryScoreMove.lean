import Fourier.PrimaryColumnParity

/-!
# One virtual column under a stable exchange

The target weight at the moved source assignment is zero for mismatched
old row widths. Otherwise it is the source weight with a single parity,
regardless of all individual positions chosen for the hits.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Equiv
variable {m k r : ℕ} {A B : Series m r} {X Y : Series (m+k) r} {Z : Plan r}
  {b : Mask m k} {f v : Mask m k → ℂ}

theorem score_move (h : X.Follows Y Z) (a : A.Follows B Z) :
    rowScore B Y = rowScore A X := by
  rw [rowScore,← Equiv.prod_comp Z.perm]
  simp only [rowScore,a.lengths,h.lengths]

theorem Scored.exchange (u : Scored A X f) (w : Scored B Y v)
    (h : X.Follows Y Z) (a : A.Follows B Z) (nz : f b ≠ 0) :
    v (move (X.physical Z).perm b) =
      (-1 : ℂ)^crosses (A.physical Z) (X.physical Z) * f b := by
  have s := (u.support b).mp nz
  have m := (w.support _).mpr (s.after h a)
  obtain ⟨p,hp,ep⟩ := u.value _ nz
  obtain ⟨q,hq,eq⟩ := w.value _ m
  rw [eq,ep,score_move h a,names_sign s Z hp hq]
  push_cast
  ring

theorem Scored.mismatch (u : Scored A X f) (w : Scored B Y v)
    (h : X.Follows Y Z) (a : ¬ A.Follows B Z) (nz : f b ≠ 0) :
    v (move (X.physical Z).perm b) = 0 :=
  of_not_not fun ne => a (((u.support b).mp nz).before h ((w.support _).mp ne))

theorem Scored.routed (u : Scored A X f) (w : Scored B Y v)
    (h : X.Follows Y Z) (nz : f b ≠ 0) :
    v (move (X.physical Z).perm b) =
      (if A.Follows B Z then (-1 : ℂ)^crosses (A.physical Z) (X.physical Z) else 0) * f b := by
  split
  · exact u.exchange w h (by assumption) nz
  · rw [zero_mul]
    exact u.mismatch w h (by assumption) nz

end Fourier.Young.Cut.Panel
