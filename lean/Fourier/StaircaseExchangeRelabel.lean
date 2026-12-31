import Fourier.StaircaseExchangeBankWriter

/-!
# Reversible relabeling on arbitrary sets of wires

Two legal labels can meet either at a common source (erase then
write) or at a common destination (write then erase). Different
labels need not share the same intermediate bit string. The two
lists of gates are fixed over the entire family.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Writer
open CliffordT Exterior.Batch

variable {n d e : ℕ} {left : Fin d ↪ Fin n} {right : Fin e ↪ Fin n}
    (A : Writer left) (B : Writer right)

def From (u x : Bits n) : Prop :=
  A.Result u (x ∘ left) ∧ u ∘ left = (fun _ => false) ∧ SameOutside left u x

theorem from_at {u x : Bits n} (a : A.From u x) :
    eval A.circuit (ket u) = ket x := A.run a.1 a.2.1 a.2.2

def relabel := reverse A.circuit ++ B.circuit

def exchange := A.circuit ++ reverse B.circuit

theorem relabel_cost :
    (A.relabel B).length ≤ 30*A.job.size + d + (30*B.job.size + e) := by
  rw [relabel,List.length_append,reverse_length]
  exact Nat.add_le_add A.gates B.gates

theorem exchange_cost :
    (A.exchange B).length ≤ 30*A.job.size + d + (30*B.job.size + e) := by
  rw [exchange,List.length_append,reverse_length]
  exact Nat.add_le_add A.gates B.gates

theorem relabel_at {x y u : Bits n} (a : A.From u x) (b : B.From u y) :
    eval (A.relabel B) (ket x) = ket y := by
  rw [relabel,eval_append,eval_reverse,← A.from_at a,LinearIsometryEquiv.symm_apply_apply]
  exact B.from_at b

theorem between {x y u : Bits n} (a : A.From x u) (b : B.From y u) :
    eval (A.exchange B) (ket x) = ket y := by
  rw [exchange,eval_append,eval_reverse,A.from_at a,← B.from_at b,
    LinearIsometryEquiv.symm_apply_apply]

theorem family {ι : Type} [Fintype ι] (x y : ι → Bits n)
    (ok : ∀ i, ∃ u, A.From u (x i) ∧ B.From u (y i)) (v : ι → ℂ) :
    eval (A.relabel B) (∑ i, v i • ket (x i)) = ∑ i, v i • ket (y i) := by
  rw [map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨u,a,b⟩ := ok i
  rw [map_smul,A.relabel_at B a b]

theorem joined {ι : Type} [Fintype ι] (x y : ι → Bits n)
    (ok : ∀ i, ∃ u, A.From (x i) u ∧ B.From (y i) u) (v : ι → ℂ) :
    eval (A.exchange B) (∑ i, v i • ket (x i)) = ∑ i, v i • ket (y i) := by
  rw [map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨u,a,b⟩ := ok i
  rw [map_smul,A.between B a b]

end Fourier.Staircase.Exchange.OpenRun.Padding.Writer
