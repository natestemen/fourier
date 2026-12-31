import Fourier.StaircaseCauchySupport

/-!
# Cancellation on inactive lanes

Hadamards are unconditional. If the execution tag and both enable
wires are zero, the entire middle operation is the identity on the
support of their superposition, and the closing Hadamards cancel.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Fmm.Square.Pulse (atLabel)
variable {n : ℕ} {x : Bits n} {A B : Particle.Op (Bits n)}

def Fixes (x : Bits n) (A : Particle.Op (Bits n)) :=
  ∀ y, A y x = if y = x then 1 else 0

theorem Fixes.mul (a : Fixes x A) (b : Fixes x B) : Fixes x (A*B) := by
  intro y
  simp [Matrix.mul_apply,b _,a _]

theorem Fixes.permute (f : Bits n → Bits n) (e : f x = x) : Fixes x (atLabel f) := by
  intro y
  simp [atLabel,e]

theorem Fixes.turn (i : Fin n) (θ : Bits n → ℝ) (e : θ x = 0) : Fixes x (coin i θ) := by
  intro y
  simp [coin,e,off]

theorem Fixes.cancel (ha : Aᴴ * A = 1) (fixed : ∀ z, A z x ≠ 0 → Fixes z B) :
    Fixes x (Aᴴ * (B*A)) := by
  have eq (v : Bits n) : (B*A) v x = A v x := by
    rw [Matrix.mul_apply,Finset.sum_eq_single v]
    · by_cases h : A v x = 0
      · rw [h,mul_zero]
      · rw [fixed v h v,if_pos rfl,one_mul]
    · intro z _ ne
      by_cases h : A z x = 0
      · rw [h,mul_zero]
      · rw [fixed z h v,if_neg ne.symm,zero_mul]
    · simp
  intro y
  rw [Matrix.mul_apply]
  simp only [eq]
  exact (congrFun (congrFun ha y) x).trans (Matrix.one_apply)

namespace Wires
variable {a : Plan} {h : ℕ} (w : Wires a n) (right : Bool) (R C : Dictionary (h+1) a.d)

structure Idle (x : Bits n) : Prop where
  run : x w.run = false
  enable : x w.enable = false
  zero : x w.zero = false

theorem idle_core (hx : w.Idle x) : Fixes x (w.core right R C) := by
  refine Fixes.mul ?_ (Fixes.mul (Fixes.permute _ ?_) (Fixes.permute _ ?_))
  · apply Fixes.mul
    · have e : ((w.selection right).fields x).enabled = false := by
        cases right
        · exact hx.zero
        · exact hx.enable
      obtain ⟨off,sign⟩ := disabled (a := a) (R := R) (C := C) _ x e
      refine (Fixes.turn _ _ off).mul ?_
      intro y
      by_cases he : y = x
      · simp [phase,he,sign,Particle.sign]
      · rw [phase,Matrix.diagonal_apply_ne _ he,if_neg he]
    · generalize List.finRange (a.d+1) = l
      induction l with
      | nil => exact fun y => Matrix.one_apply
      | cons j l ih =>
        refine (Fixes.turn _ _ ?_).mul ih
        rw [Lane.angle,Command.angle,show ((w.route right).command x).enabled = false from hx.enable]
        simp [Boolean.Arithmetic.Cordic.desired]
  · simp [clean,controlledFlip,hx.enable]
  · simp [guard,Arm.arm,mutate,set_bit,Arm.result,hx.run]

theorem idle_drive (hx : w.Idle x) : Fixes x (w.drive right R C) := by
  apply Fixes.cancel w.H_iso
  intro y hy
  apply w.idle_core right R C
  have e (i : Fin 5) : y (w.status i) = x (w.status i) :=
    w.H_stable (fun _ => w.injective.ne (by simp)) x y hy
  exact ⟨(e 0).trans hx.run,(e 1).trans hx.enable,(e 4).trans hx.zero⟩

end Wires
end Fourier.Staircase.Cauchy
