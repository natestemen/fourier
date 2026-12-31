import Fourier.StaircasePortDot
import Fourier.StaircaseCauchyCell

/-!
# Retained parity bits of a compressed geometry

There is one orientation bit and one bit per rank in each of the
two compact arrays. The star has zero stored weight. Its dependence
on the degree will be computed from the live mask. The arrays depend
only on the two outside diagrams, so they can be retained across the
change of basis.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Phase
open CliffordT Cauchy DiagramWindow Particle

def oddBit (j : ℕ) := decide (j%2 = 1)

theorem sign_bit (j : ℕ) : sign (oddBit j) = (-1:ℂ)^j := by
  have eq := Nat.mod_add_div j 2
  conv => rhs; rw [← eq,pow_add,pow_mul]
  by_cases h : j%2 = 1
  · simp [sign,oddBit,h]
  · simp [sign,oddBit,show j%2 = 0 by omega]

variable (a : FiniteExterior.Plan)

def room : total a ≤ Compact.work a := by
  apply (space a).trans
  apply le_trans _ (Compact.reserve a)
  exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by decide))

def aux := a.K + a.K + 1
def base := Compact.qubits a + aux a

variable {a} {I : Type} [LinearOrder I] [Fintype I]

def charges (n : ℕ) (cost : I → ℕ) : Bits n := fun j =>
  if h : j.val < Fintype.card I then
    oddBit (cost ((Fintype.orderIsoFinOfCardEq I rfl) ⟨j.val,h⟩))
  else false

theorem charges_at (cost : I → ℕ) (fit : Fintype.card I ≤ a.K) (i : I) :
    charges a.K cost ((Antisym.rank i).castLE fit) = oddBit (cost i) := by
  simp only [charges,Fin.val_castLE,dif_pos (Antisym.rank i).isLt]
  exact congrArg (oddBit ∘ cost) ((Fintype.orderIsoFinOfCardEq I rfl).apply_symm_apply i)

variable {R S : YoungDiagram} (c : Compatible R S) (v : Bool)
    (w : (window c).Placement a)

def pair (a : FiniteExterior.Plan) : Bits (aux a) :=
  Fin.snoc (α := fun _ => Bool) (Fin.append
    (charges a.K (feeIn c v 0)) (charges a.K (feeOut c v))) v

def flat (x : Bits (2^a.height)) : Bits (base a) :=
  Fin.append (Fin.append (seat a (room a) x) (Compact.signed c w)) (pair c v a)

def occupiedRef (a : FiniteExterior.Plan) (i : Fin (2^a.height)) : Fin (base a) :=
  ((pins a (room a) i).castAdd (Compact.bits a)).castAdd (aux a)

def weightRef (a : FiniteExterior.Plan) (out : Bool) (i : Fin a.K) : Fin (base a) :=
  Fin.natAdd (Compact.qubits a) (if out then Fin.natAdd a.K i else i.castAdd a.K).castSucc

def verticalRef (a : FiniteExterior.Plan) : Fin (base a) :=
  Fin.natAdd (Compact.qubits a) (Fin.last (a.K+a.K))

def flagRef (a : FiniteExterior.Plan) (right : Bool) (i : Fin a.K) : Fin (base a) :=
  (Fin.natAdd (Compact.work a) (Compact.position a right i (Fin.last a.d))).castAdd (aux a)

variable (x : Bits (2^a.height))

theorem mask_at (i : Fin (2^a.height)) : flat c v w x (occupiedRef a i) = x i := by
  simp only [flat,occupiedRef,Compact.qubits,Fin.append_left,at_pin]

theorem weight_in (i : WithTop (window c).Y) :
    flat c v w x (weightRef a false ((Antisym.rank i).castLE (input_cap c w))) =
      oddBit (feeIn c v 0 i) := by
  simp only [flat,weightRef,Fin.append_right,pair,Bool.false_eq_true,↓reduceIte,
    Fin.snoc_castSucc,Fin.append_left,charges_at]

theorem weight_out (i : (window c).X) :
    flat c v w x (weightRef a true ((Antisym.rank i).castLE w.size)) = oddBit (feeOut c v i) := by
  simp only [flat,weightRef,Fin.append_right,pair,↓reduceIte,Fin.snoc_castSucc,charges_at]

theorem orientation : flat c v w x (verticalRef a) = v := by
  simp only [flat,verticalRef,Fin.append_right,pair,Fin.snoc_last]

theorem presence (right : Bool) (i : Fin a.K) :
    flat c v w x (flagRef a right i) =
      (Compact.active a right i.val).eval (Compact.signed c w) := by
  simp only [flat,flagRef,Compact.qubits,Fin.append_left,Fin.append_right,Compact.active,Compact.get,
    dif_pos i.isLt,Compact.Form.eval_pin]

end Fourier.Staircase.Port.Phase
