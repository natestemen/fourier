import Fourier.StaircaseCauchyRowSum

/-!
# A single Boolean job for both arrays of phase bits

The mode flags set every absent position to zero, including the
implicit input star. A second view of exactly the same tape reads
input bits first, then output bits, then the orientation itself.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow Compact.Form
open Port.Phase (oddBit)
namespace Rows

def gate (a : Plan) (i : Fin (2*a.K)) : Compact.Form (Fin (bits a) ⊕ Room a) :=
  let live := pin (.inl (coord a i (Fin.last a.d)))
  let hor := plus (.lit true) (.pin (.inl (orientation a)))
  both live (plus (.pin (.inr (extend a i))) (both hor (.pin (.inr (endQuery a)))))

def output (a : Plan) (o : ℕ) (hd : 0 < a.d) : Compact.Sheet (bits a) (Fin (2*a.K)) :=
  (sums a o hd).addInputs.step (Equiv.refl _) (gate a)

theorem final_size (a : Plan) (o : ℕ) (hd : 0 < a.d) :
    (output a o hd).size ≤ (sums a o hd).size + 2*a.K*4 := by
  exact (sums a o hd).addInputs.step_cost (Equiv.refl _) (gate a) 4 (fun _ => le_rfl)

variable {R S : YoungDiagram} (c : Compatible R S) {a : Plan}
    (w : (window c).Placement a) (v : Bool) (T : Table a) {o : ℕ}
    (hd : 0 < a.d)

theorem gap (i : Fin (2*a.K)) (e : input c w v T (coord a i (Fin.last a.d)) = false) :
    (output a o hd).read (input c w v T) i = false := by
  simp only [output,Compact.Sheet.step_read,gate,eval_both,eval_pin,Compact.Sheet.addInputs_read,
    Sum.elim_inl,e,Bool.false_and]

theorem charged (fit : Fits R S a.d o) (h : Covers R S T) (i : Fin (2*a.K)) {q : ℕ}
    (small : q < 2^a.d) (e : input c w v T ∘ coord a i = Rect.code a.d q true) :
    (output a o hd).read (input c w v T) i =
      oddBit (if v then charges T v o q else charges T false o (2^a.d-1) - charges T v o q) := by
  have live : input c w v T (coord a i (Fin.last a.d)) = true := by
    change (input c w v T ∘ coord a i) _ = _
    rw [e]
    simp [Rect.code]
  have low : Compare.value (fun b : Fin a.d => input c w v T (coord a i b.castSucc)) = q := by
    change Compare.value ((input c w v T ∘ coord a i) ∘ Fin.castSucc) = _
    rw [e,Rect.code_low,Digit.binary_value _ _ small]
  simp only [output,Compact.Sheet.step_read,gate,eval_both,eval_pin,eval_plus,eval_lit,
    Compact.Sheet.addInputs_read,Sum.elim_inl,Sum.elim_inr,live,flag,
    value c w v T hd fit h i q low,total c w v T hd fit h,Bool.true_and]
  cases v with
  | false =>
    simp only [Bool.false_eq_true,↓reduceIte,Bool.xor_false,Bool.true_and]
    rw [Bool.xor_comm,minusBit _ _ (monotone a T false o small)]
  | true => simp

end Rows

def job (a : Plan) (o : ℕ) (hd : 0 < a.d) : Job (bits a) (2*a.K) :=
  (Rows.output a o hd).job Sum.inr

def arrange (a : Plan) : Fin (Port.Phase.aux a) → Bool ⊕ Fin (bits a) ⊕ Fin (2*a.K) :=
  Fin.snoc (α := fun _ => Bool ⊕ Fin (bits a) ⊕ Fin (2*a.K))
    (Fin.append (fun i : Fin a.K => .inr (.inr (index a (true,i))))
      (fun i : Fin a.K => .inr (.inr (index a (false,i))))) (.inr (.inl (orientation a)))

def pairJob (a : Plan) (o : ℕ) (hd : 0 < a.d) : Job (bits a) (Port.Phase.aux a) :=
  (Rows.output a o hd).addInputs.job (arrange a)

theorem pair_action (a : Plan) (o : ℕ) (hd : 0 < a.d) (x : Bits (bits a)) :
    (pairJob a o hd).program.answer (pairJob a o hd).output x =
      Fin.snoc (α := fun _ => Bool)
        (Fin.append (fun i : Fin a.K => (Rows.output a o hd).read x (index a (true,i)))
          (fun i : Fin a.K => (Rows.output a o hd).read x (index a (false,i)))) (x (orientation a)) := by
  funext j
  rw [pairJob,Compact.Sheet.answer,Compact.Sheet.addInputs_read]
  change Fin (a.K+a.K+1) at j
  cases j using Fin.lastCases with
  | last => simp [arrange]
  | cast j =>
    cases j using Fin.addCases <;> simp only [arrange,Fin.snoc_castSucc,Fin.append_left,
      Fin.append_right,Sum.elim_inr]

end Cuts
end Fourier.Staircase.Cauchy
