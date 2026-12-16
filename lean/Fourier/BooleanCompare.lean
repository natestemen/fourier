import Fourier.BooleanOracle

/-!
# A clean linear-size ripple comparator

The incoming borrow selects unsigned < or ≤. Each stage uses three XORs
and one AND, corresponding to a multiplexer that propagates the previous
borrow precisely when the two current bits agree. Both the comparison
and the exact Clifford+T cost are proved for arbitrary widths, including
zero. No assumption is made on the initial answer bit.
-/

namespace Fourier.CliffordT.Boolean.Compare
open Reversible

variable {n w k : ℕ}

/-- Interpret little-endian input bits as an unsigned integer. -/
def value : {w : ℕ} → Bits w → ℕ
  | 0, _ => 0
  | w+1, v => value (fun i : Fin w => v i.castSucc) +
    if v (Fin.last w) then 2^w else 0

theorem value_lt (v : Bits w) : value v < 2^w := by
  induction w with
  | zero => exact Nat.zero_lt_one
  | succ w ih =>
    have := ih (fun i => v i.castSucc)
    rw [value,pow_succ]
    split <;> omega

/-- The borrow from subtracting the low part of b and the incoming bit
from the low part of a. -/
def next (a b z : Bool) : Bool := z ^^ ((a ^^ b) && (b ^^ z))

theorem next_rule (a b z : Bool) : next a b z = if a = b then z else b := by
  cases a <;> cases b <;> cases z <;> rfl

private theorem next_correct (A B L : ℕ) (hA : A < L) (hB : B < L)
    (a b z incoming : Bool) (prev : z = true ↔ A < B + incoming.toNat) :
    next a b z = true ↔
      A + (if a then L else 0) < B + (if b then L else 0) + incoming.toNat := by
  have hi : incoming.toNat ≤ 1 := by cases incoming <;> decide
  rw [next_rule]
  cases a <;> cases b <;> simp [prev] <;> omega

/-- Before the first stage, the borrow is read from an input wire.
Afterwards it is always the last saved result. -/
def last (seed : Fin n) : (k : ℕ) → Fin (n+k)
  | 0 => seed
  | k+1 => Fin.last (n+k)

def stage (p : Program n k) (a b seed : Fin n) : Program n (k+4) :=
  let u := a.castAdd k
  let v := b.castAdd k
  let z := last seed k
  let p₁ := p.snoc (.xor u v)
  let p₂ := p₁.snoc (.xor v.castSucc z.castSucc)
  let p₃ := p₂.snoc (.and (Fin.last (n+k)).castSucc (Fin.last (n+(k+1))))
  p₃.snoc (.xor z.castSucc.castSucc.castSucc (Fin.last (n+(k+2))))

theorem input_value (p : Program n k) (v : Bits n) (i : Fin n) :
    p.values v (i.castAdd k) = v i := by
  induction p with
  | nil => rfl
  | @snoc k p a ih =>
    change (p.snoc a).values v (i.castAdd k).castSucc = _
    rw [Program.values_old,ih]

theorem stage_correct (p : Program n k) (a b seed : Fin n) (v : Bits n) :
    (stage p a b seed).values v (last seed (k+4)) =
      next (v a) (v b) (p.values v (last seed k)) := by
  simp only [stage,last,Program.values_new,Program.values_old,Op.read,input_value,next]

theorem stage_cost (p : Program n k) (a b seed : Fin n) :
    (stage p a b seed).cost = p.cost + 21 := by
  have ne : (Fin.last (n+k)).castSucc ≠ Fin.last (n+(k+1)) := by
    exact (Fin.castSucc_lt_last _).ne
  simp only [stage,Program.cost,Op.cost,if_neg ne]

/-- A ripple on any selected pair of bit strings in the input vector. -/
def ripple (seed : Fin n) : (w : ℕ) → (Fin w → Fin n) → (Fin w → Fin n) →
    Program n (4*w)
  | 0, _, _ => .nil
  | w+1, a, b =>
    stage (ripple seed w (a ∘ Fin.castSucc) (b ∘ Fin.castSucc))
      (a (Fin.last w)) (b (Fin.last w)) seed

theorem ripple_cost (seed : Fin n) (a b : Fin w → Fin n) :
    (ripple seed w a b).cost = 21*w := by
  induction w with
  | zero => rfl
  | succ w ih => rw [ripple,stage_cost,ih,Nat.mul_succ]

theorem ripple_correct (seed : Fin n) (a b : Fin w → Fin n) (v : Bits n) :
    (ripple seed w a b).values v (last seed (4*w)) = true ↔
      value (v ∘ a) < value (v ∘ b) + (v seed).toNat := by
  induction w with
  | zero =>
    change v seed = true ↔ 0 < 0 + (v seed).toNat
    cases v seed <;> decide
  | succ w ih =>
    rw [ripple]
    erw [stage_correct]
    rw [value,value]
    exact next_correct _ _ _ (value_lt _) (value_lt _) _ _ _ _
      (ih (a ∘ Fin.castSucc) (b ∘ Fin.castSucc))

/-- A pair of width-w words followed by one incoming borrow bit. -/
def operands (u v : Bits w) (z : Bool) : Bits (w+w+1) :=
  Fin.snoc (α := fun _ => Bool) (Fin.append u v) z

def left (i : Fin w) : Fin (w+w+1) := (i.castAdd w).castSucc

def right (i : Fin w) : Fin (w+w+1) := (Fin.natAdd w i).castSucc

def program (w : ℕ) : Program (w+w+1) (4*w) :=
  ripple (Fin.last (w+w)) w left right

def output (w : ℕ) : Fin 1 → Fin (w+w+1+4*w) := fun _ => last (Fin.last (w+w)) (4*w)

theorem answer (u v : Bits w) (z : Bool) (i : Fin 1) :
    (program w).answer (output w) (operands u v z) i =
      decide (value u < value v + z.toNat) := by
  have hl : operands u v z ∘ left = u := by
    funext j
    simp [operands,left]
  have hr : operands u v z ∘ right = v := by
    funext j
    simp only [operands,right,Function.comp_apply,Fin.snoc_castSucc,Fin.append_right]
  have hz : operands u v z (Fin.last (w+w)) = z := by simp [operands]
  have h := ripple_correct (Fin.last (w+w)) left right (operands u v z)
  rw [hl,hr,hz] at h
  exact Bool.eq_iff_iff.mpr (h.trans decide_eq_true_iff.symm)

def word (w : ℕ) : List (Reversible (w+w+1+4*w+1)) :=
  (program w).oracle le_rfl (output w)

def circuit (w : ℕ) : Circuit (w+w+1+4*w+1) := lower (word w)

theorem gates (w : ℕ) : (circuit w).length = 42*w+1 := by
  rw [circuit,word,Program.oracle_gates,program,ripple_cost]
  omega

theorem wires (w : ℕ) : w+w+1+4*w+1 = 6*w+2 := by omega

/-- The compiled Boolean oracle, including a full cleanup of 4w tape bits. -/
theorem execute_word (u v : Bits w) (z y : Bool) :
    execute (word w) (layout (4*w) (operands u v z) (fun _ => y)) =
      layout (4*w) (operands u v z) (fun _ => y ^^ decide (value u < value v + z.toNat)) := by
  rw [word,Program.execute_oracle]
  apply congrArg (layout (4*w) (operands u v z))
  funext i
  simp only [Program.addAnswer,answer]

theorem basis (u v : Bits w) (z y : Bool) :
    eval (circuit w) (EuclideanSpace.basisFun _ ℂ
      (layout (4*w) (operands u v z) (fun _ => y))) =
      EuclideanSpace.basisFun _ ℂ (layout (4*w) (operands u v z)
        (fun _ => y ^^ decide (value u < value v + z.toNat))) := by
  rw [circuit,eval_lower_basis,execute_word]

theorem strict (u v : Bits w) (y : Bool) :
    execute (word w) (layout (4*w) (operands u v false) (fun _ => y)) =
      layout (4*w) (operands u v false) (fun _ => y ^^ decide (value u < value v)) := by
  simpa using execute_word u v false y

theorem nonstrict (u v : Bits w) (y : Bool) :
    execute (word w) (layout (4*w) (operands u v true) (fun _ => y)) =
      layout (4*w) (operands u v true) (fun _ => y ^^ decide (value u ≤ value v)) := by
  simpa using execute_word u v true y

end Fourier.CliffordT.Boolean.Compare
