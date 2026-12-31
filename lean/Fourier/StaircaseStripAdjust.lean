import Fourier.StaircaseStripDelta
import Fourier.StaircaseStripMutation

/-!
# A reversible bank of endpoint changes

The comparison and the payload use the same subtraction. Four passes
through a bank of linear-size Boolean jobs suffice, including cleanup.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Adjust
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare

variable {n d r : ℕ} (P : Sign.Bus n r d)

def scan (after low : Bool) (j : Fin r) := Delta.job P.z (P.hi j) P.next after low

def pass (after low : Bool) :=
  Bank.circuit (c := Delta.size (d+1)) (scan P after low) (fun _ => le_rfl)

def gather (after : Bool) := pass P after false ++ pass P after true

theorem price (after : Bool) :
    (gather P after).length ≤ 2*(r*(30*Delta.size (d+1)+(d+1))) := by
  rw [gather,List.length_append,two_mul]
  exact Nat.add_le_add (Bank.gates _ _) (Bank.gates _ _)

def delta (i : Fin r) (t : ℕ) (j : Fin r) : Bits (d+1) := fun l =>
  if j = i then Digit.binary (d+1) t l ^^ Digit.binary (d+1) (t-1) l else false

structure Ready (after : Bool) (x : Bits n) (i : Fin r) (t : ℕ) : Prop where
  zero : x P.z = false
  src : value (x ∘ P.next) = t
  pos : 0 < t
  match_at : ∀ j, value (x ∘ P.hi j) = (if after then t-1 else t) ↔ j = i

variable {after : Bool} {x : Bits n} {i : Fin r} {t : ℕ} (h : Ready P after x i t)

include h in
theorem one (low : Bool) (j : Fin r) :
    (scan P after low j).program.answer (scan P after low j).output x =
      if j = i then Digit.binary (d+1) (if low then t-1 else t) else fun _ => false := by
  rw [scan,Delta.output _ _ _ x t h.pos h.src h.zero,if_congr (h.match_at j) rfl rfl]

include h in
theorem both :
    Bank.answer (scan P after true) x
      (Bank.answer (scan P after false) x (fun _ _ => false)) = delta (d := d) i t := by
  funext j l
  simp only [Bank.answer,Program.addAnswer,one P h,Bool.false_xor,delta]
  by_cases e : j = i <;> simp [e]

include h in
theorem action :
    eval (gather P after)
      (Mutation.ket (Delta.size (d+1)) x (Mutation.blank (r*(d+1)))) =
      Mutation.ket (Delta.size (d+1)) x (Bank.flatten (delta (d := d) i t)) := by
  have f := Bank.clean (scan P after false) (c := Delta.size (d+1))
    (fun _ => le_rfl) x (fun _ _ => false)
  have g := Bank.clean (scan P after true) (c := Delta.size (d+1)) (fun _ => le_rfl)
    x (Bank.answer (scan P after false) x (fun _ _ => false))
  rw [both P h] at g
  rw [gather,eval_append]
  exact (congrArg (eval (pass P after true)) f).trans g

end Fourier.Staircase.Peel.Adjust
