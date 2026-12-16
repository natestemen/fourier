import Fourier.FmmGate
import Fourier.FmmPhase

/-!
# Signed probability rotations with uniform clean error
-/

namespace Fourier.Fmm.SignedGate
open FiniteExterior Real CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic CliffordT.Rotation CliffordT.Synthesis

variable {n k j : ℕ} (a : Plan) (K : Routine) (P : Program n k) (en neg : Fin (n+k))
  (A B : Word (2*j) (n+k))

def charge (k j : ℕ) :=
  30*(k + 2100*(j+a.b+1)^2) + (a.b+1)*(2*K.price a.s+2) + (30*tapeSize k j a.b+1)

theorem enough : k ≤ tapeSize k j a.b := by rw [tape_size]; omega

def phase : Circuit (n+tapeSize k j a.b+1) :=
  Fmm.Phase.word (tape P en A B a.b).program (lift (enough a) neg)

def word : Circuit (n+tapeSize k j a.b+1) :=
  Probability.compile K P en A B a.b a.s ++ phase a P en neg A B

noncomputable section

def idealGate (θ : Bits n → ℝ) : Unitary (n+tapeSize k j a.b+1) :=
  (Fmm.Gate.reference a P en A B θ).trans (eval (phase a P en neg A B))

theorem guarantee (θ : Bits n → ℝ)
    (close : ∀ x, Fmm.Gate.Close a (physical P en A B x) (θ x)) :
    Digit.Block n (tapeSize k j a.b) (word a K P en neg A B)
      (idealGate a P en neg A B θ) (Fmm.Gate.allowance a) (charge a K k j) := by
  have g := Fmm.Gate.compiled a K P en A B θ close
  have h := Fmm.Phase.block (tape P en A B a.b).program (lift (enough a) neg)
  have e := g.chain h
  rw [add_zero] at e
  exact e

theorem action (θ : Bits n → ℝ) (x : Bits n) (ψ : State (n+tapeSize k j a.b+1)) :
    pair (fresh (tapeSize k j a.b) x) (idealGate a P en neg A B θ ψ) =
      (if P.values x neg then (-1:ℂ) else 1) •
        rot (θ x) (pair (fresh (tapeSize k j a.b) x) ψ) := by
  rw [idealGate,LinearIsometryEquiv.trans_apply,phase,Fmm.Phase.fresh_action,
    (tape_keeps P en A B a.b).use,Fmm.Gate.reference_pair]
  split <;> simp

end
end Fourier.Fmm.SignedGate
