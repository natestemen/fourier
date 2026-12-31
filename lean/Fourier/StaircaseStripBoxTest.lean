import Fourier.StaircaseStripBox
import Fourier.StaircaseStripPrefix

/-!
# The two address tests for the corner table

The first test compares signed coordinates against a half-open interval.
The inverse compares one-based row numbers. Both use the same scratch size.
-/

namespace Fourier.Staircase.Peel.Box
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare

variable {n w : ℕ} (z : Fin n) (l h t : Word w n)

def guard : Program n (Test.endAt 0 w) :=
  let f := ripple true (.nil : Program n 0) z w l t
  let a := Nat.zero_le (0+5*w)
  let g := ripple true f.program (lift a z) w (lift a ∘ h) (lift a ∘ t)
  let b := Nat.le_add_right (0+5*w) (5*w)
  (g.program.snoc (.neg g.flag)).snoc (.and (lift b f.flag).castSucc (Fin.last _))

theorem guard_keeps : Keeps (.nil : Program n 0) (guard z l h t) :=
  (((ripple_keeps _ _ _ _ _).trans (ripple_keeps _ _ _ _ _) (Nat.zero_le _)).trans
    (keeps_snoc _ _) (Nat.zero_le _)).trans (keeps_snoc _ _) (Nat.zero_le _)

theorem guarded (x : Bits n) (hz : x z = false) :
    (guard z l h t).values x (Test.flag n 0 w) = true ↔
      value (x ∘ l) < value (x ∘ t) ∧ value (x ∘ t) ≤ value (x ∘ h) := by
  let f := ripple true (.nil : Program n 0) z w l t
  let a := Nat.zero_le (0+5*w)
  let g := ripple true f.program (lift a z) w (lift a ∘ h) (lift a ∘ t)
  let b := Nat.le_add_right (0+5*w) (5*w)
  have keep : Keeps (.nil : Program n 0) f.program := ripple_keeps _ _ _ _ _
  have post : Keeps f.program g.program := ripple_keeps _ _ _ _ _
  have lo : f.program.values x f.flag = decide (value (x ∘ l) < value (x ∘ t)) :=
    borrow_lt (.nil : Program n 0) z l t x hz
  have hi : g.program.values x g.flag = decide (value (x ∘ h) < value (x ∘ t)) :=
    (borrow_lt f.program (lift a z) (lift a ∘ h) (lift a ∘ t) x
      ((keep.use a x _).trans hz)).trans (by rw [keep.read,keep.read]; rfl)
  have eq : (guard z l h t).values x (Test.flag n 0 w) =
      (g.program.values x (lift b f.flag) && !g.program.values x g.flag) := by
    refine (Program.values_new (g.program.snoc (.neg g.flag))
      (.and (lift b f.flag).castSucc (Fin.last _)) x).trans ?_
    exact congrArg₂ (· && ·) (Program.values_old _ _ _ _) (Program.values_new _ _ _)
  rw [eq,post.use,lo,hi]
  simp

theorem equal (x : Bits n) (hz : x z = false) :
    (Test.same (.nil : Program n 0) z l t).values x (Test.flag n 0 w) = true ↔
      value (x ∘ l) = value (x ∘ t) :=
  (Test.correct (.nil : Program n 0) z l t x hz).trans Digit.value_injective.eq_iff.symm

end Fourier.Staircase.Peel.Box
