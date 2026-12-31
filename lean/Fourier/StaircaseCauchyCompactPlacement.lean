import Fourier.StaircaseCauchyCompactImage

/-!
# Placement of a record-writing oracle

The first q wires hold the particle registers and their workspace.
The answer occupies the next r wires. The tape lies between this
answer and the compact input, which is the final register. The
oracle touches none of the first q wires.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
open CliffordT.Boolean
namespace Place
variable {q r c n : ℕ}

def order (q r c n : ℕ) : Fin (n+c+r) ↪ Fin (q+r+c+n) where
  toFun := Fin.addCases
    (Fin.addCases (Fin.natAdd (q+r+c)) (fun i => (i.natAdd (q+r)).castAdd n))
    (fun i => ((i.natAdd q).castAdd c).castAdd n)
  inj' := by
    intro i j h
    apply Fin.ext
    cases i using Fin.addCases <;> cases j using Fin.addCases
    · rename_i i j
      cases i using Fin.addCases <;> cases j using Fin.addCases <;>
        simp [Fin.ext_iff] at h ⊢ <;> omega
    · rename_i i j
      cases i using Fin.addCases <;> simp [Fin.ext_iff] at h ⊢ <;> omega
    · rename_i i j
      cases j using Fin.addCases <;> simp [Fin.ext_iff] at h ⊢ <;> omega
    · simp [Fin.ext_iff] at h ⊢
      exact h

def stack (z : Bits q) (v : Bits r) (c : ℕ) (x : Bits n) : Bits (q+r+c+n) :=
  Fin.append (Fin.append (Fin.append z v) (fun _ => false)) x

theorem restriction (z : Bits q) (v : Bits r) (c : ℕ) (x : Bits n) :
    stack z v c x ∘ order q r c n = Boolean.layout c x v := by
  funext i
  cases i using Fin.addCases with
  | left i =>
    cases i using Fin.addCases with
    | left i =>
      simp only [Function.comp_apply,order,Function.Embedding.coeFn_mk,Fin.addCases_left,
        stack,Fin.append_right]
      exact (layout_input _ _ i).symm
    | right i =>
      simp only [Function.comp_apply,order,Function.Embedding.coeFn_mk,Fin.addCases_left,
        Fin.addCases_right,stack,Fin.append_left,Fin.append_right]
      exact (layout_zero _ _ _ (by simp) (by simp)).symm
  | right i =>
    simp only [Function.comp_apply,order,Function.Embedding.coeFn_mk,Fin.addCases_right,
      stack,Fin.append_left,Fin.append_right]
    exact (layout_output _ _ _).symm

theorem unchanged (z : Bits q) (v w : Bits r) (c : ℕ) (x : Bits n) :
    SameOutside (order q r c n) (stack z v c x) (stack z w c x) := by
  intro i off
  cases i using Fin.addCases with
  | right i => simp [stack]
  | left i =>
    cases i using Fin.addCases with
    | right i => simp [stack]
    | left i =>
      cases i using Fin.addCases with
      | left i => simp [stack]
      | right i => exact (off ⟨i.natAdd (n+c),by simp [order]⟩).elim

def room (q r c : ℕ) : q ≤ q+r+c := by omega

theorem clean (z : Bits q) (x : Bits n) :
    Fin.append (Source.pad (room q r c) z) x = stack z (fun _ : Fin r => false) c x := by
  have e : Source.pad (room q r c) z =
      Fin.append (Fin.append z (fun _ : Fin r => false)) (fun _ : Fin c => false) := by
    funext i
    cases i using Fin.addCases with
    | right i => simp [Source.pad,show ¬q+r+i.val < q by omega]
    | left i =>
      cases i using Fin.addCases <;> simp [Source.pad]
  exact congrArg (fun p => Fin.append p x) e

variable (q) (J : Job n r)

def prepare : Circuit (q+r+J.size+n) :=
  place (order q r J.size n) (Reversible.lower (J.program.oracle le_rfl J.output))

theorem cost : (prepare q J).length ≤ 30*J.size+r := by
  rw [prepare,place_length]
  exact Program.oracle_gates_le _ _ _

theorem insert (z : Bits q) (x : Bits n) :
    eval (prepare q J) (ket (Fin.append (Source.pad (room q r J.size) z) x)) =
      ket (stack z (J.program.answer J.output x) J.size x) := by
  rw [clean,prepare]
  apply place_basis _ _ _ _ (unchanged _ _ _ _ _)
  rw [restriction,restriction]
  have e : J.program.addAnswer J.output x (fun _ => false) = J.program.answer J.output x :=
    funext fun _ => Bool.false_xor _
  rw [← e]
  exact Program.oracle_basis _ _ _ _ _

end Place
end Compact
end Fourier.Staircase.Cauchy
