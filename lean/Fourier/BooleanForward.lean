import Fourier.BooleanExchange

/-!
# Physical forward sort

A sorting network operates directly on the record tape. Its output
ports retain every field. In particular, inactive coordinates may occur
anywhere and may tie live ones without changing the charge multiset.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Frame
open Comparator
variable {n k w d : ℕ} (head : Fin d → Fin w)

def forwardEnd (w d : ℕ) : Net → ℕ → ℕ
  | [],k => k
  | _::s,k => forwardEnd w d s (next k w d)

theorem forward_size (w d : ℕ) (s : Net) (k : ℕ) :
    forwardEnd w d s k = k + s.length*(5*d+6*w) := by
  induction s generalizing k with
  | nil => simp [forwardEnd]
  | cons g s ih => rw [forwardEnd,ih,next,muxEnd,List.length_cons]; ring

theorem forward_ge (w d : ℕ) (s : Net) (k : ℕ) :
    k ≤ forwardEnd w d s k := by rw [forward_size]; omega

def forward : (s : Net) → {k : ℕ} → Frame n k w → Fin (n+k) →
    Frame n (forwardEnd w d s k) w
  | [],_,f,_ => f
  | g::s,k,f,z =>
    forward s (f.compareSwap head g z) (lift (next_ge k w d) z)

variable (s : Net) (f : Frame n k w) (z : Fin (n+k))

theorem forward_keeps : Keeps f.tape (forward head s f z).tape := by
  induction s generalizing k with
  | nil => exact keeps_refl _
  | cons g s ih =>
    exact (f.compare_keeps head g z).trans
      (ih (f.compareSwap head g z) (lift (next_ge k w d) z)) (next_ge _ _ _)

theorem forward_action (x : Bits n) (hz : f.tape.values x z = false) :
    (forward head s f z).bits x = run (key head) s (f.bits x) := by
  induction s generalizing k with
  | nil => rfl
  | cons g s ih =>
    have hy := ((f.compare_keeps head g z).use (next_ge _ _ _) x z).trans hz
    refine (ih _ _ hy).trans ?_
    rw [f.compare_bits _ _ _ x hz,run]

theorem forward_gates (w d h k : ℕ) :
    forwardEnd w d (Comparator.sort h id) k ≤ k + 2^h*h^2*(5*d+6*w) := by
  rw [forward_size]
  exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (sort_price _ _)) _

end Fourier.CliffordT.Boolean.Arithmetic.Frame
