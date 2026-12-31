import Fourier.StaircaseCauchyCompactArrays

/-!
# The exact image of the public preparation tape

The two separate rank arrays and the signed pole array occupy the
same positions as in the retained launch record. Every other wire
in the mass workspace is routed to zero.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
open CliffordT.Boolean Fmm.Integer

private def zeros {n : ℕ} (m : ℕ) (x : Bits n) : Bits m :=
  fun i => if h : i.val < n then x ⟨i.val,h⟩ else false

private theorem append_blank {n c r : ℕ} (x : Bits n) :
    Boolean.layout c x (fun _ : Fin r => false) = zeros (n+c+r) x := by
  funext i
  simp [Boolean.layout,zeros]

private theorem blank_bank {n c r k : ℕ} (x : Bits n) :
    Bank.state c x (fun _ : Fin r => fun _ : Fin k => false) =
      zeros (n+c+r*k) x := append_blank x

private theorem zeros_twice {n m : ℕ} (l : ℕ) (x : Bits n) (h : n ≤ m) :
    zeros l (zeros m x) = zeros l x := by
  funext i
  by_cases t : i.val < n
  · simp [zeros,t,t.trans_le h]
  · by_cases u : i.val < m <;> simp [zeros,t,u]

private theorem state_zero {a : Plan} {n k : ℕ} (I : Shared.Input a n k) (H : ℕ)
    (x : Bits n) : MassCircuit.state I H x (fun _ _ => false) =
      zeros (MassCircuit.wires I H) x := by
  rw [MassCircuit.state,blank_bank,MassCircuit.start,blank_bank,cleanTape,append_blank,
    zeros_twice _ _ (show n ≤ n+I.scratch H+0 by omega)]
  exact zeros_twice _ _ (by unfold Final.inputSize; omega)

abbrev Location (a : Plan) := Bool ⊕ Fin (Deck.slots a) × Field a
abbrev rawCount (a : Plan) := Raw.length (guarded a) (Shared.height (guarded a))

def rankOutput (a : Plan) : Fin (Deck.rankBits a) → Location a :=
  (Sum.elim Sum.inl (fun p => .inr (p.2.2.1,.inl (p.1,p.2.1,p.2.2.2)))) ∘
    (Deck.label a).symm

def massOutput (a : Plan) (i : Fin (Deck.massBits a)) : Location a :=
  if h : i.val < rawCount a then
    let p := finProdFinEquiv.symm (show Fin (2^Shared.height (guarded a)*Raw.size (guarded a))
      from ⟨i,h⟩)
    .inr (rawIndex a p.1,.inr p.2)
  else .inl false

def outputs (a : Plan) : Fin (Deck.size a) → Location a :=
  Fin.append (rankOutput a) (massOutput a)

def task (a : Plan) : Job (bits a) (Deck.size a) := (assemble a).job (outputs a)

variable {a : Plan}

theorem ranks_at (x : Bits (bits a)) :
    Sum.elim id ((assemble a).read x) ∘ rankOutput a = Deck.pack (rankData x) := by
  funext i
  obtain ⟨p,rfl⟩ := (Deck.label a).surjective i
  rw [Deck.pack_at,Function.comp_apply,rankOutput,Function.comp_apply,Equiv.symm_apply_apply]
  cases p <;> rfl

theorem poles_at (x : Bits (bits a)) :
    Sum.elim id ((assemble a).read x) ∘ massOutput a =
      zeros (Deck.massBits a) (Raw.initial (guarded a) (Shared.height (guarded a)) (massData x)) := by
  funext i
  rw [Function.comp_apply,massOutput,zeros]
  by_cases h : i.val < rawCount a
  · rw [dif_pos h,dif_pos h]
    rfl
  · rw [dif_neg h,dif_neg h]
    rfl

variable {a : Plan} {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (S : Strict a X Y)

theorem poles :
    Sum.elim id ((assemble a).read (input S)) ∘ massOutput a = Deck.massInput S := by
  rw [poles_at,mass_array,Deck.massInput,Physical.state,state_zero]
  rfl

variable [LinearOrder (Option Y)] (t : Terminal Y)

include t in
theorem ready :
    (task a).program.answer (task a).output (input S) = Deck.initial S := by
  funext i
  rw [task,Sheet.answer,outputs,Deck.initial]
  change Fin (Deck.rankBits a + Deck.massBits a) at i
  cases i using Fin.addCases with
  | left i =>
    rw [Fin.append_left,Fin.append_left,← records S t]
    exact congrFun (ranks_at (input S)) i
  | right i =>
    rw [Fin.append_right,Fin.append_right]
    exact congrFun (poles S) i

end Compact
end Fourier.Staircase.Cauchy
