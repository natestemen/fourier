import Fourier.StaircaseFourierBlock

/-!
# The large Fourier body in chronological order

The six interfaces are the same in the forward circuit and its
adjoint. The saved tableau is live across both calls on the output
indices. Every occurrence of an inverse is charged separately.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Transform
open CliffordT

variable {m p b q g t r w : ℕ} {P : Machine.Program} {spec : Requests m q}
open Young Strip
variable {Q H : ℕ} {R : Type} [Fintype R] {s : Orientation}
    {big : M ≤ b} {A : Address b R q Q} {E : Maps b R s q}

def ends (b : ℕ) := copies (2*Bands.slots b) (pair (2*b) (b/M))
def turns (b : ℕ) := copies (2*Bands.slots b) (batch (2*b) (b/M) (ranks (b/M)))
def fullPerm (b : ℕ) : Call := ⟨.perm,b,2*b⟩

abbrev finalMap (out : EuclideanSpace ℂ (Output b R) →ₗᵢ[ℂ] State Q) :=
  out.comp (Young.unitary (canonical b)).toLinearIsometry

structure Interfaces (A : Address b R q Q) (E : Maps b R s q) (big : M ≤ b)
    (p H : ℕ) (j : Logical m →ₗᵢ[ℂ] Source b R)
    (src : Source b R →ₗᵢ[ℂ] State Q) (dst : EuclideanSpace ℂ (Output b R) →ₗᵢ[ℂ] State Q) where
  save : Block p (src.comp j) ((view A E false false).comp j)
    (ends b) (H*volume m p b) (quota b)
  early : Region A E big false m p
  early_bound : early.word.length ≤ H*volume m p b
  pivot : Block p ((view A E false true).comp j) ((view A E true false).comp j)
    (turns b) (H*volume m p b) (quota b)
  late : Region A E big true m p
  late_bound : late.word.length ≤ H*volume m p b
  domain : Block p ((lastView A E .sorted).comp j) ((lastView A E .first).comp j)
    [fullPerm b] (H*volume m p b) (quota b)
  image : Block p ((lastView A E .first).comp j) ((lastView A E .both).comp j)
    [fullPerm b] (H*volume m p b) (quota b)
  restore : Block p ((lastView A E .both).comp j) ((finalMap dst).comp j)
    (ends b) (H*volume m p b) (quota b)

namespace Interfaces
variable {j : Logical m →ₗᵢ[ℂ] Source b R} {src : Source b R →ₗᵢ[ℂ] State Q}
    {dst : EuclideanSpace ℂ (Output b R) →ₗᵢ[ℂ] State Q}
    (D : Interfaces A E big p H j src dst)

def body : Block p (src.comp j) ((finalMap dst).comp j)
    (fourierOrder b (ranks (b/M))) (7*H*volume m p b) (7*quota b) := by
  let before := (D.save.thenDo (D.early.block j)).thenDo D.pivot
  let after := ((D.late.block j).thenDo D.domain).thenDo D.image
  refine ((before.thenDo after).thenDo D.restore).limit ?_ ?_ ?_
  · simp only [List.append_nil,List.nil_append,List.cons_append,fourierOrder,ends,turns,
      fullPerm,Bands.slots]
    exact .refl _
  · linarith only [D.early_bound,D.late_bound]
  · exact le_of_eq (by ring)

variable {T : Rates} {P : Machine.Program} {req : Requests m Q} {L n : ℕ}
    {i o : Machine.Config}

theorem forward (small : b ≤ m) (space : n ≤ L*storage m p b)
    (rate : 3*((7*H:ℕ):ℝ) ≤ T.gates) (memory : (L:ℝ) ≤ T.space) (degree : 4 ≤ T.slotDegree)
    (trace : Script.Trace P req D.body.code i o t w)
    (time : Bisection.Timely T m p (call b) t) :
    Expansion P T req p (call b) ⟨i,src.comp j⟩ ⟨o,(finalMap dst).comp j⟩ (n+w) :=
  D.body.expand big small (.refl _) le_rfl (Nat.mul_le_mul_right _ (by decide))
    space rate memory degree trace time

theorem backward (small : b ≤ m) (space : n ≤ L*storage m p b)
    (rate : 3*((7*H:ℕ):ℝ) ≤ T.gates) (memory : (L:ℝ) ≤ T.space) (degree : 4 ≤ T.slotDegree)
    (trace : Script.Trace P req D.body.adjoint.code i o t w)
    (time : Bisection.Timely T m p (call b) t) :
    Expansion P T req p (call b) ⟨i,(finalMap dst).comp j⟩ ⟨o,src.comp j⟩ (n+w) :=
  D.body.adjoint.expand big small (.refl _) le_rfl (Nat.mul_le_mul_right _ (by decide))
    space rate memory degree trace time

end Interfaces
end Fourier.Staircase.Transform
