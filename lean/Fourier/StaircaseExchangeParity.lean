import Fourier.BooleanProgram

/-!
# Physical phase for one column of pending matches

The two banks store padded bits for the two adjacent groups. A single
Clifford word accumulates both parities, signs their joint occupation,
and uncomputes the two scratch bits. The input state may be entangled
with unobserved registers. The formula acts on every clean coordinate
of that state and does not require a basis-state promise.
-/

namespace Fourier.Staircase.Exchange.Pending
open CliffordT CliffordT.Reversible

variable {n : ℕ}

abbrev size (n : ℕ) := n+n+2

def entry (d : Bool) (i : Fin n) : Fin (size n) :=
  (if d then i.natAdd n else i.castAdd n).castAdd 2

def checkBit (n : ℕ) (d : Bool) : Fin (size n) :=
  Fin.natAdd (n+n) (if d then (1 : Fin 2) else 0)

theorem apart (n : ℕ) : checkBit n false ≠ checkBit n true := by simp [checkBit]

theorem sep (d e : Bool) (i : Fin n) : entry d i ≠ checkBit n e := by
  simp only [entry,checkBit,ne_eq,Fin.ext_iff,Fin.val_natAdd,Fin.val_castAdd]
  omega

theorem separated (i k : Fin n) : entry false i ≠ entry true k := by
  simp only [entry,if_true,Bool.false_eq_true,if_false,ne_eq,Fin.ext_iff,Fin.val_natAdd,
    Fin.val_castAdd]
  omega

theorem entry_inj (d : Bool) (i k : Fin n) : entry d i = entry d k ↔ i = k := by
  cases d <;> simp [entry]

def pack (a b : Bits n) : Bits (size n) := Fin.append (Fin.append a b) (fun _ => false : Bits 2)

@[simp] theorem check_clean (a b : Bits n) (d : Bool) : pack a b (checkBit n d) = false := by
  simp [pack,checkBit]

@[simp] theorem first_entry (a b : Bits n) (i : Fin n) : pack a b (entry false i) = a i := by
  simp only [pack,entry,Bool.false_eq_true,if_false,Fin.append_left]

@[simp] theorem second_entry (a b : Bits n) (i : Fin n) : pack a b (entry true i) = b i := by
  simp only [pack,entry,if_true,Fin.append_left,Fin.append_right]

theorem pack_inj (a b c d : Bits n) : pack a b = pack c d ↔ a = c ∧ b = d := by
  constructor
  · intro h
    exact ⟨funext fun i => by simpa using congrFun h (entry false i),
      funext fun i => by simpa using congrFun h (entry true i)⟩
  · rintro ⟨rfl,rfl⟩;rfl

def tally (a : Bits n) (xs : List (Fin n)) := (xs.map fun i => (a i).toNat).sum

def accumulate (d : Bool) (xs : List (Fin n)) : List (Reversible (size n)) :=
  xs.map fun i => .cx (entry d i) (checkBit n d) (sep d d i)

theorem accumulate_cost (d : Bool) (xs : List (Fin n)) :
    bill (accumulate d xs) = xs.length := by
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    change 1 + bill (accumulate d xs) = xs.length + 1
    rw [ih,Nat.add_comm]

theorem unchanged (d : Bool) (xs : List (Fin n)) (w : Bits (size n)) {i : Fin (size n)}
    (h : i ≠ checkBit n d) : execute (accumulate d xs) w i = w i := by
  induction xs generalizing w with
  | nil => rfl
  | cons j xs ih =>
    rw [accumulate,List.map_cons,execute_cons,← accumulate,ih,cx_other _ h]

theorem xor_sign (x y : Bool) :
    (-1:ℂ)^(x ^^ y).toNat = (-1:ℂ)^x.toNat * (-1:ℂ)^y.toNat := by
  cases x <;> cases y <;> simp

theorem accumulated (d : Bool) (xs : List (Fin n)) (a : Bits n) (w : Bits (size n))
    (h : ∀ i, w (entry d i) = a i) :
    (-1:ℂ)^(execute (accumulate d xs) w (checkBit n d)).toNat =
      (-1:ℂ)^(w (checkBit n d)).toNat * (-1:ℂ)^tally a xs := by
  induction xs generalizing w with
  | nil => simp [accumulate,tally]
  | cons j xs ih =>
    rw [accumulate,List.map_cons,execute_cons,← accumulate,
      ih _ (fun i => (cx_other _ (sep _ _ _) _).trans (h i)),cx_target,xor_sign,h]
    rw [show tally a (j::xs) = (a j).toNat + tally a xs by simp [tally],pow_add,mul_assoc]

def compute (xs : List (Fin n)) := accumulate false xs ++ accumulate true xs

theorem computed (xs : List (Fin n)) (a b : Bits n) :
    let w := execute (compute xs) (pack a b)
    (-1:ℂ)^((w (checkBit n false)).toNat * (w (checkBit n true)).toNat) =
      (-1:ℂ)^(tally a xs*tally b xs) := by
  dsimp only [compute]
  rw [execute_append,unchanged true _ _ (apart n),pow_mul,
    accumulated false _ a _ (first_entry a b),check_clean,Bool.toNat_false,pow_zero,one_mul,
    ← pow_mul,Nat.mul_comm,pow_mul,
    accumulated true _ b _ (fun i => (unchanged _ _ _ (sep _ _ i)).trans (second_entry a b i)),
    unchanged false _ _ (apart n).symm,check_clean,Bool.toNat_false,pow_zero,one_mul,
    ← pow_mul,Nat.mul_comm]

def joint (l r : Fin n) (h : l ≠ r) : Circuit n :=
  [.phase l .s, .phase r .s, .cx l r h, .phase r .sdg, .cx l r h]

theorem eval_joint (l r : Fin n) (h : l ≠ r) (u : State n) (w : Bits n) :
    eval (joint l r h) u w = (-1:ℂ)^((w l).toNat*(w r).toNat) * u w := by
  simp only [joint,eval_cons,eval_nil,Gate.cx_apply,Gate.phase_apply,controlledFlip_inv h]
  cases a : w l <;> cases b : w r <;>
    simp [controlledFlip,a,b,Phase.value,← mul_assoc,Complex.I_mul_I]

def signColumn (xs : List (Fin n)) : Circuit (size n) :=
  let p := lower (compute xs)
  p ++ joint (checkBit n false) (checkBit n true) (apart n) ++ reverse p

theorem eval_signColumn (xs : List (Fin n)) (u : State (size n)) (a b : Bits n) :
    eval (signColumn xs) u (pack a b) = (-1:ℂ)^(tally a xs*tally b xs) * u (pack a b) := by
  rw [signColumn,eval_append,eval_append,eval_lower_reverse,eval_joint,eval_lower,computed]

theorem cost_signColumn (xs : List (Fin n)) :
    (signColumn xs).length = 4*xs.length+5 := by
  have h : (joint (checkBit n false) (checkBit n true) (apart n)).length = 5 := rfl
  simp only [signColumn,List.length_append,reverse_length,← bill_eq_length,h,compute,bill_append,
    accumulate_cost]
  omega

end Fourier.Staircase.Exchange.Pending
