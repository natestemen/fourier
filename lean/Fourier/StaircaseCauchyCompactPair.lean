import Fourier.StaircaseCauchyCompactPayload

/-!
# Correctness of both rank-exchange records

The rank band precedes the translated coordinate band. Their
two Boolean records give the same XOR word in opposite orders.
At padding the entire word vanishes, including both tags.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
variable {a : Plan} {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (S : Strict a X Y)
variable {I : Type} [Fintype I] [LinearOrder I]
    (same : Fintype.card I = Fintype.card X) (right : Bool)
    (src : I ↪ Bits ((guarded a).d+1))
    (h : ∀ i, Form.eval (input S) ∘ label a right (rank i) = src i)

def side (high : Bool) (i : I) : I ⊕ I := if high then .inr i else .inl i

omit [Fintype I] [LinearOrder I] in
theorem opposite (high : Bool) (i : I) : side (!high) i = (side high i).swap := by
  cases high <;> rfl

include h in
theorem key_at (high : Bool) (i : I) :
    Form.eval (input S) ∘ key a high right (rank i) =
      Star.pair S.cap same right src (side high i) := by
  cases high
  · rfl
  · exact source_read right (rank i) (input S) (src i) (h i)

include h in
theorem rank_at (high diff : Bool) (i : I) :
    Form.eval (input S) ∘ rankField a high right diff (rank i) =
      let pair := Star.pair S.cap same right src
      if diff then Exchange.delta pair (pair (side high i)) else pair (side high i) := by
  let pair := Star.pair S.cap same right src
  have live : (active a false (rank i)).eval (input S) = true := by
    rw [living,decide_eq_true ((rank_below i).trans_eq same)]
  have k (d : Bool) (j : Fin (Antisym.bits a)) :
      (key a d right (rank i) j).eval (input S) = pair (side d i) j :=
    congrFun (key_at S same right src h d i) j
  funext j
  cases diff <;> simp [rankField,live,k,Exchange.delta,Exchange.swap_at,opposite,pair]

theorem rank_off (high right diff : Bool) {j : ℕ} (off : Fintype.card X ≤ j) :
    Form.eval (input S) ∘ rankField a high right diff j = fun _ => false := by
  funext b
  simp [rankField,living,off.not_gt]

end Compact
end Fourier.Staircase.Cauchy
