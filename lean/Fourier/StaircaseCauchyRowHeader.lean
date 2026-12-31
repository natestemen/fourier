import Fourier.StaircaseCauchyRowArithmetic

/-!
# Sorted prefix records

The last bit of each arithmetic result is its contribution to the
sum. A spare request at the largest grid address returns the total,
allowing the horizontal orientation to use the complementary suffix.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow
open Port.Phase (oddBit)

namespace Rows
variable {R S : YoungDiagram} (c : Compatible R S) {a : Plan}
    (w : (window c).Placement a) (v : Bool) (T : Table a) {o : ℕ}

abbrev Labels (a : Plan) := Fin (2*a.K) × Fin (a.d+1)

def write (a : Plan) (hd : 0 < a.d) (i : Fin (2*a.K)) :
    Fin (a.d+1) → Compact.Form (Signals a) :=
  Fin.snoc (α := fun _ => Compact.Form (Signals a))
    (fun b => .pin (.inr (i,.inl b))) (parity a hd i)

theorem write_cost (a : Plan) (hd : 0 < a.d) (i : Fin (2*a.K)) (j : Fin (a.d+1)) :
    (write a hd i j).gates ≤ 7 := by
  cases j using Fin.lastCases with
  | last =>
    rw [write,Fin.snoc_last]
    exact le_rfl
  | cast j =>
    rw [write,Fin.snoc_castSucc]
    exact Nat.zero_le _

def labels (a : Plan) (o : ℕ) (hd : 0 < a.d) : Compact.Sheet (bits a) (Labels a) :=
  (page a o).addInputs.step finProdFinEquiv (Function.uncurry (write a hd))

theorem labels_price (a : Plan) (o : ℕ) (hd : 0 < a.d) :
    (labels a o hd).size ≤ (2 + 2*a.K*(20*a.d)) + 2*a.K*(a.d+1)*7 := by
  unfold labels
  exact ((page a o).addInputs.step_cost finProdFinEquiv (Function.uncurry (write a hd)) 7
    (fun i => write_cost a hd i.1 i.2)).trans (Nat.add_le_add_right (page_price _ _) _)

theorem key_read (x : Bits (bits a)) (hd : 0 < a.d) (i : Fin (2*a.K)) (b : Fin a.d) :
    (labels a o hd).read x (i,b.castSucc) = (page a o).read x (i,.inl b) := by
  simp only [labels,Compact.Sheet.step_read,Function.uncurry,write,Fin.snoc_castSucc,
    Compact.Form.eval_pin,Compact.Sheet.addInputs_read,Sum.elim_inr]

theorem payload_read (hd : 0 < a.d) (fit : Fits R S a.d o) (h : Covers R S T)
    (i : Fin (2*a.K)) :
    (labels a o hd).read (input c w v T) (i,Fin.last a.d) = oddBit ((T i).mass v) := by
  simp only [labels,Compact.Sheet.step_read,Function.uncurry,write,Fin.snoc_last]
  exact parity_at c w v T hd fit h i

abbrev Room (a : Plan) := Fin (2^Shared.height a)

def extend (a : Plan) (i : Fin (2*a.K)) : Room a := i.castLE (Shared.capacity a).1

theorem extend_inj (a : Plan) : Function.Injective (extend a) :=
  fun _ _ eq => Fin.ext (congrArg (@Fin.val (2^Shared.height a)) eq)

def endQuery (a : Plan) : Room a :=
  ⟨2*a.K, by
    have le : a.K+1 ≤ 2^a.f := Layout.ceilLog_cover _
    rw [Shared.height,pow_succ]
    omega⟩

def coord (a : Plan) (i : Fin (2*a.K)) (b : Fin (a.d+1)) : Fin (bits a) :=
  let u := (index a).symm i
  geom a (Compact.position a u.1 u.2 b)

def bank (a : Plan) (o : ℕ) (hd : 0 < a.d) :
    Gather.Bank (bits a) (labels a o hd).size (Shared.height a) a.d 1 :=
  let s := labels a o hd
  { tape := s.tape
    z := s.env.const false
    one := s.env.const true
    source := fun j b => s.env.source (ordinal a j.val,b.castSucc)
    val := fun j _ => if h : j.val < 2*a.K then s.env.source (⟨j.val,h⟩,Fin.last a.d)
      else s.env.const false
    request := fun i => if hi : i.val < 2*a.K then
      fun b => (coord a ⟨i.val,hi⟩ b.castSucc).castAdd s.size
      else s.env.const ∘ Digit.binary a.d (2^a.d-1) }

variable (hd : 0 < a.d)

theorem source (fit : Fits R S a.d o) (h : Covers R S T) (i : Fin (2*a.K)) :
    Arithmetic.read (bank a o hd).tape ((bank a o hd).source (extend a i)) (input c w v T) =
      (T i).coord o := by
  let x := input c w v T
  have e : (bank a o hd).tape.values x ∘ (bank a o hd).source (extend a i) =
      fun b => (page a o).read x (i,.inl b) := by
    funext b
    change (labels a o hd).read x (ordinal a i.val,b.castSucc) = _
    rw [key_read,ordinal,dif_pos i.isLt,Fin.eta]
  rw [Arithmetic.read,e]
  exact (scan c w v T fit h i).1

theorem amount (fit : Fits R S a.d o) (h : Covers R S T) (i : Fin (2*a.K)) :
    (bank a o hd).tape.values (input c w v T) ((bank a o hd).val (extend a i) 0) =
      oddBit ((T i).mass v) := by
  simp only [bank,extend,Fin.val_castLE,dif_pos i.isLt,Fin.eta]
  exact payload_read c w v T hd fit h i

theorem unused (x : Bits (bits a)) (i : Room a) (hi : i ∉ Set.range (extend a)) :
    (bank a o hd).tape.values x ((bank a o hd).val i 0) = false := by
  have e : ¬ i.val < 2*a.K := fun h => hi ⟨⟨_,h⟩,Fin.ext rfl⟩
  simp only [bank,dif_neg e,Compact.Form.Env.valid]

theorem request (x : Bits (bits a)) (i : Fin (2*a.K)) :
    Arithmetic.read (bank a o hd).tape ((bank a o hd).request (extend a i)) x =
      Compare.value (fun b : Fin a.d => x (coord a i b.castSucc)) := by
  simp only [bank,extend,Fin.val_castLE,dif_pos i.isLt,Fin.eta,Arithmetic.read]
  exact congrArg Compare.value (funext fun _ => Compare.input_value _ _ _)

theorem all_keys (x : Bits (bits a)) :
    Arithmetic.read (bank a o hd).tape ((bank a o hd).request (endQuery a)) x =
      2^a.d-1 := by
  have e : (bank a o hd).tape.values x ∘ (bank a o hd).request (endQuery a) =
      Digit.binary a.d (2^a.d-1) := by
    funext b
    simp only [Function.comp_apply,bank,endQuery,dif_neg (Nat.lt_irrefl _),
      Compact.Form.Env.valid]
  rw [Arithmetic.read,e,Digit.binary_value _ _ (by have := Nat.two_pow_pos a.d; omega)]

end Rows
end Cuts
end Fourier.Staircase.Cauchy
