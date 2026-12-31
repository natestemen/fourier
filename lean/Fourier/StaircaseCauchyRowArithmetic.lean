import Fourier.StaircaseCauchyTileWords
import Fourier.StaircasePortProfile

/-!
# One coordinate and one parity bit per interval

Rows are processed by indexed copies of the four ripples. The low
bits of the lengths and endpoints suffice for the parity product.
Comparisons retain the sign of the length difference, so truncated
natural subtraction has the correct effect in each orientation.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow Compact.Form
open Port.Phase (oddBit)

theorem minusBit (x y : ℕ) (h : y ≤ x) : (oddBit x ^^ oddBit y) = oddBit (x-y) := by
  unfold oddBit
  by_cases l : x%2 = 1 <;> by_cases r : y%2 = 1 <;>
    by_cases d : (x-y)%2 = 1 <;> simp [l,r,d] <;> omega

theorem timesBit (x y : ℕ) : (oddBit x && oddBit y) = oddBit (x*y) := by
  unfold oddBit
  rw [Nat.mul_mod]
  rcases Nat.mod_two_eq_zero_or_one x with e|e <;>
    rcases Nat.mod_two_eq_zero_or_one y with f|f <;> rw [e,f] <;> decide

theorem costBit (x y : ℕ) :
    (decide (x < y) && (oddBit x ^^ oddBit y)) = oddBit (y-x) := by
  rcases lt_or_ge x y with e|e
  · rw [decide_eq_true e,Bool.true_and,Bool.xor_comm,minusBit _ _ e.le]
  · simp [e.not_gt,Nat.sub_eq_zero_of_le e,oddBit]

namespace Rows
variable {R S : YoungDiagram} (c : Compatible R S) {a : Plan}
    (w : (window c).Placement a) (v : Bool) (T : Table a) {o : ℕ}

abbrev Keys (a : Plan) := Fin (2*a.K) × Rung.Field a.d

def raw (a : Plan) (o : ℕ) := (Rung.batch (args a o)).compile
  (init a).tape ((init a).env.const false) (2*a.K)

def page (a : Plan) (o : ℕ) : Compact.Sheet (bits a) (Keys a) :=
  let p := raw a o
  let f := Rung.batch (args a o)
  let keep : Keeps (init a).tape p.tape := f.compile_keeps _ _ _
  let r := (init a).env.move p.tape (f.size_ge _) keep
  ⟨_,p.tape,{r with source := fun jk => p.output (jk.1.val,jk.2)}⟩

theorem page_price (a : Plan) (o : ℕ) :
    (page a o).size ≤ 2 + 2*a.K*(20*a.d) := Rung.batch_size (args a o) _

theorem scan (fit : Fits R S a.d o) (h : Covers R S T) (i : Fin (2*a.K)) :
    let u := T i
    Rung.Spec u.lo u.r u.s o (fun x => (page a o).read (input c w v T) (i,x)) := by
  let A := Rung.batch (args a o)
  let X := input c w v T
  let spec (j : ℕ) := let u := T (ordinal a j); Rung.Spec (d := a.d) u.lo u.r u.s o
  have localStep : ∀ j < 2*a.K, ∀ {k} (le : (init a).size ≤ k) (Q : Program (bits a) k),
      Keeps (init a).tape Q → spec j ((A.make j le Q).bits X) := by
    intro j _ k le Q keep
    obtain ⟨lo,hi,_,s⟩ := h.bounded (ordinal a j)
    exact Rung.correct ((known c w v T fit h j).move le keep)
      ((lo.trans hi).trans fit.1) ((Nat.add_le_add_right s o).trans_lt fit.2)
  have e := A.compile_correct (init a).tape ((init a).env.const false)
    X spec localStep i.val i.isLt
  have id : ordinal a i.val = i := by simp only [ordinal,dif_pos i.isLt,Fin.eta]
  dsimp only [spec] at e
  rw [id] at e
  exact e

abbrev Signals (a : Plan) := Fin (bits a) ⊕ Keys a

def parity (a : Plan) (hd : 0 < a.d) (j : Fin (2*a.K)) : Compact.Form (Signals a) :=
  let bit (b : Fin 4) : Compact.Form (Signals a) := pin (.inl (addr a j b ⟨0,hd⟩))
  let test (g : Bool) : Compact.Form (Signals a) := pin (.inr (j,.inr g))
  let width := plus (bit 1) (bit 0)
  let diff := plus (bit 2) (bit 3)
  both width (both (select (pin (.inl (orientation a))) (test false) (test true)) diff)

theorem parity_at (hd : 0 < a.d) (fit : Fits R S a.d o) (h : Covers R S T)
    (i : Fin (2*a.K)) :
    (parity a hd i).eval ((page a o).addInputs.read (input c w v T)) =
      oddBit ((T i).mass v) := by
  obtain ⟨_,lo,hi⟩ := scan c w v T fit h i
  simp only [parity,Compact.Sheet.addInputs_read,eval_both,eval_select,eval_plus,eval_pin,
    Sum.elim_inl,Sum.elim_inr,first_bit,flag,lo,hi]
  change ((oddBit (T i).hi ^^ oddBit (T i).lo) &&
      ((if v then decide ((T i).r < (T i).s) else decide ((T i).s < (T i).r)) &&
        (oddBit (T i).r ^^ oddBit (T i).s))) = _
  rw [Tile.mass,minusBit _ _ (h.bounded i).1,← timesBit]
  cases v
  · rw [if_neg (by decide),Bool.xor_comm,costBit]
    rfl
  · rw [if_pos rfl,costBit]
    rfl

end Rows
end Cuts
end Fourier.Staircase.Cauchy
