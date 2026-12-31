import Fourier.StaircasePermutation

/-!
# Closing a local expansion around a recursive body

Preparation and erasure of the classical controls occur on opposite sides
of the recursive calls. Their circuit sizes, generation times and errors
are added. They have no child allocations of their own.
-/

noncomputable section
namespace Fourier.Staircase
open CliffordT Synthesis Young

variable {m q p R : ℕ} {P : Machine.Program} {spec : Requests m q}
    {x y z x' : Point m q} {cs ds : List Call} {g t j w h u k s : ℕ}

theorem Body.append (lhs : Body P spec p R x y cs g t j w)
    (rhs : Body P spec p R y z ds h u k s) :
    Body P spec p R x z (cs ++ ds) (g+h) (t+u) (j+k) (max w s) := by
  induction lhs with
  | done => simpa using rhs
  | piece job run ok _ ih =>
    rw [Nat.add_assoc,Nat.add_assoc,Nat.add_assoc]
    exact .piece job run ok (ih rhs)
  | invoke req _ ih =>
    rw [List.cons_append,max_assoc]
    exact .invoke req (ih rhs)

theorem Body.wrap {g' t' j' : ℕ}
    (core : Body P spec p R x y cs g t j w)
    (init : Body P spec p R x' x [] h u k 0)
    (last : Body P spec p R y z [] g' t' j' 0) :
    Body P spec p R x' z cs (h+g+g') (u+t+t') (k+j+j') w := by
  simpa using (init.append core).append last

namespace Switch.Bank
variable {a b n N r : ℕ} {K : Routine} {fit : a+b ≤ N} {lo hi : Fin b → Fin r}
    {π : Bits r → GroupN b}
    {req : Requests m (wires n (localBits m p R) r N)}
    {A X Y Z : Point m (wires n (localBits m p R) r N)}
    (f : Frame n (localBits m p R) K fit lo hi π P req X Y)

/-- Only the emitter, generation of switch bits and erasure, and local
prices remain as premises here. No accuracy or time premise concerns
the implementation of any of the four recursive requests. -/
theorem Frame.expansion {rates : Rates}
    (cap : N ≤ n) (big : M ≤ b)
    (init : Body P req p R A X [] h u k 0)
    (last : Body P req p R Y Z [] g t j 0)
    (bill : LocalCost rates m p ⟨.perm,b,N⟩
      (h + bankCost n (localBits m p R) K fit lo hi + g) (u + (f.costIn + f.costOut) + t) s)
    (slots : k+b+j ≤ R) (poly : R ≤ (m+1)^rates.slotDegree) :
    Expansion P rates req p ⟨.perm,b,N⟩ A Z (s + f.peak) := by
  have valid : FitsCalls ⟨.perm,b,N⟩ (permList b N) := by
    refine ⟨permList b N,?_,List.Perm.refl _⟩
    simp [children,Nat.not_lt.mpr big]
  have pos : 1 ≤ b := (by decide : 1 ≤ M).trans big
  exact ⟨_,_,_,_,_,R,_,valid,bill,rfl,by omega,by omega,poly,(f.body cap).wrap init last⟩

end Switch.Bank
end Fourier.Staircase
