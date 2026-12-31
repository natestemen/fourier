import Fourier.StaircasePortGauge
import Fourier.StaircaseParticleMask

/-!
# Both compressed orientations in the same phase convention

An ordinary mode has one nonnegative integer weight. In the vertical
case the input star also carries the parity of the free degree. The
same degree parity multiplies the input as a whole.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port
open DiagramWindow Exterior Sweep Strip Tail

def vertical : Orientation → Bool
  | .vertical => true
  | .horizontal => false

variable {R S : YoungDiagram} (c : Compatible R S)

def gauge (v : Bool) (k : ℕ) := if v then common c k else (1:ℂ)

theorem gauge_norm (v : Bool) (k : ℕ) : ‖gauge c v k‖ = 1 := by
  cases v <;> simp [gauge,common_norm]

theorem gauge_sq (v : Bool) (k : ℕ) : gauge c v k * gauge c v k = 1 := by
  cases v with
  | false => simp [gauge]
  | true =>
    simp only [gauge,↓reduceIte,common,factor]
    rw [mul_mul_mul_comm,Tail.sq,← mul_pow,Tail.sq,one_pow,one_mul]

def feeIn (v : Bool) (k : ℕ) (y : WithTop (window c).Y) : ℕ :=
  if v then colWeight c k y else beforeRow c (key c (colMap c (.inr y))-1)

def feeOut (v : Bool) (x : (window c).X) : ℕ :=
  if v then rowWeight c x else beforeRow c (key c x.val)

def fee (v : Bool) (k : ℕ) := if v then k else 0

variable {s : Orientation} {R S : YoungDiagram} {h : ℕ}
    (d : Compatible (orient s R) (orient s S)) (le : Tail.fixed d ≤ h)

theorem left_cost (P : (window d).In h) :
    Marks.phaseIn d (decoration d) le P =
      gauge d (vertical s) (residual d h) *
        ((-1 : ℂ)^fee (vertical s) (residual d h) *
          ∏ j, (-1 : ℂ)^feeIn d (vertical s) (residual d h) (word (inSet d le P) j)) := by
  cases s with
  | horizontal =>
    rw [Marks.phaseIn,shuffle,Tail.distribute]
    simp only [vertical,gauge,fee,feeIn,Marks.before,decoration,Bool.false_eq_true,
      ↓reduceIte,pow_zero,Tail.nat,Units.val_one,Int.cast_one,one_mul]
    rfl
  | vertical =>
    have eq : decoration d = some (view d) := by
      simp [decoration,view,Boundary.Nodes.vertical,orient]
    rw [eq,Tail.left]
    simp only [vertical,gauge,fee,feeIn,↓reduceIte,Tail.nat]

theorem right_cost (Q : (window d).Out h) :
    Marks.phaseOut d (decoration d) le Q =
      gauge d (vertical s) (residual d h) *
        ∏ j, (-1 : ℂ)^feeOut d (vertical s) (word (outSet d le Q) j) := by
  cases s with
  | horizontal =>
    rw [Marks.phaseOut,shuffle,Tail.distribute]
    simp only [vertical,gauge,feeOut,Marks.after,decoration,Bool.false_eq_true,
      ↓reduceIte,Tail.nat,Units.val_one,Int.cast_one,one_mul]
    rfl
  | vertical =>
    have eq : decoration d = some (view d) := by
      simp [decoration,view,Boundary.Nodes.vertical,orient]
    rw [eq,Tail.right]
    simp only [vertical,gauge,feeOut,↓reduceIte,Tail.nat]

end Fourier.Staircase.Port
