import Fourier.StaircaseExchangeBankWriter
import Fourier.StaircaseExchangeBankSelect

/-!
# Reversible payload loading, including erasure

The first Boolean computation writes the profile into the processor.
Running the reverse computation backwards clears the old hit and
vertex. Both computations can have clean working bits in the header.
They need only compute classical data on the encountered strings.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open CliffordT Exterior.Batch Staircase.Cauchy

structure Load (m n t c q : ℕ) (J : Touch c q) where
  forward : Writer (Control.front n (t+file m c q))
  backward : Writer (J.target m n t)

namespace Load
variable {m n t c q : ℕ} {J : Touch c q} (A : Load m n t c q J)

def program := A.forward.circuit ++ reverse A.backward.circuit

def size := A.forward.job.size + A.backward.job.size

theorem cost : A.program.length ≤ 30*A.size+n+(vertexSize m+1) := by
  rw [program,List.length_append,reverse_length,size]
  have := A.forward.gates
  have := A.backward.gates
  omega

theorem front (h : Bits t) (y : Bits n) (x : Bits (file m c q)) :
    string h y x ∘ Control.front n (t+file m c q) = y :=
  funext fun i => Fin.append_left _ _ i

theorem away (h : Bits t) (y z : Bits n) (x : Bits (file m c q)) :
    SameOutside (Control.front n (t+file m c q)) (string h y x) (string h z x) := by
  intro i off
  cases i using Fin.addCases with
  | left i => exact False.elim (off ⟨i,rfl⟩)
  | right i => simp only [string,Fin.append_right]

def Computes (s : Array.Slot) (xs : List Array.Slot) (h : Bits t) (x : Bits (file m c q))
    (y : Bits n) :=
  A.forward.Result (string h (fun _ => false) x) y ∧
  A.backward.Result (string h y (clear s xs x)) (x ∘ J.chosen m)

theorem apply {s : Array.Slot} {xs : List Array.Slot} {h : Bits t} {x : Bits (file m c q)}
    {y : Bits n} (pos : J.Matches s xs) (eq : A.Computes s xs h x y) :
    Writes s xs h A.program x y := by
  rw [Writes,program,eval_append,eval_reverse]
  apply (eval A.backward.circuit).symm_apply_eq.mpr
  refine Eq.trans (A.forward.run (y := string h y x) ?_ (front _ _ _) (away _ _ _ _)) ?_
  · rw [front]
    exact eq.1
  · symm
    refine A.backward.run ?_ ?_ (J.fixed pos _ _ _)
    · rw [J.read]
      exact eq.2
    · rw [J.read,J.zero pos]

end Load
end Fourier.Staircase.Exchange.OpenRun.Padding
