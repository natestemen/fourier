import Fourier.BooleanCompare

/-!
# Composable Boolean addition and subtraction

A ripple is appended to an arbitrary existing straight-line program.
Its operands and incoming carry are references to any already available
bits. The old tape is preserved, and the result exposes references to
every low digit and the final carry or borrow. The mode is public.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic
open Compare

variable {n k w m l : ℕ}

abbrev Word (w m : ℕ) := Fin w → Fin m

/-- A typed reference to an earlier portion of a tape. -/
def lift (h : k ≤ l) (i : Fin (n+k)) : Fin (n+l) :=
  i.castLE (Nat.add_le_add_left h n)

def read (p : Program n k) (a : Word w (n+k)) (x : Bits n) : ℕ :=
  value (p.values x ∘ a)

def Keeps (p : Program n k) (q : Program n l) : Prop :=
  ∀ x (i : Fin (n+k)) (j : Fin (n+l)), i.val = j.val → q.values x j = p.values x i

theorem Keeps.use {p : Program n k} {q : Program n l} (h : Keeps p q)
    (le : k ≤ l) (x : Bits n) (i : Fin (n+k)) :
    q.values x (lift le i) = p.values x i := h x i _ rfl

theorem Keeps.read {p : Program n k} {q : Program n l} (h : Keeps p q)
    (le : k ≤ l) (x : Bits n) (a : Word w (n+k)) :
    Arithmetic.read q (lift le ∘ a) x = Arithmetic.read p a x :=
  congrArg value (funext fun i => h.use le x (a i))

theorem Keeps.trans {p : Program n k} {q : Program n l} {s : Program n m}
    (h : Keeps p q) (g : Keeps q s) (le : k ≤ l) : Keeps p s := by
  intro x i j eq
  exact (g x (lift le i) j eq).trans (h.use le x i)

theorem keeps_refl (p : Program n k) : Keeps p p :=
  fun _ _ _ h => congrArg _ (Fin.ext h).symm

theorem value_last (v : Bits (w+1)) :
    value v = value (v ∘ Fin.castSucc) + 2^w * (v (Fin.last w)).toNat := by
  rw [value]
  cases v (Fin.last w) <;> simp [Function.comp_def]

/-- The last bit is a carry in addition and a borrow in subtraction. -/
structure Result (n k w : ℕ) where
  program : Program n k
  digits : Word w (n+k)
  flag : Fin (n+k)

def Result.low (r : Result n k w) (x : Bits n) := read r.program r.digits x
def Result.high (r : Result n k w) (x : Bits n) := (r.program.values x r.flag).toNat

/-- Both full-adder and full-subtractor cells need just one AND. -/
def carry (sub a b c : Bool) : Bool :=
  (if sub then c else a) ^^ ((a ^^ b) && ((if sub then b else a) ^^ c))

theorem carry_rule (sub a b c : Bool) :
    let d := (a ^^ b ^^ c).toNat
    let f := (carry sub a b c).toNat
    if sub then a.toNat + 2*f = d + b.toNat + c.toNat
    else d + 2*f = a.toNat + b.toNat + c.toNat := by
  cases sub <;> cases a <;> cases b <;> cases c <;> decide

variable (sub : Bool) (p : Program n k) (a b c : Fin (n+k))

def cell : Result n (k+5) 1 :=
  let u := if sub then b else a
  let v := if sub then c else a
  let p₁ := p.snoc (.xor a b)
  let p₂ := p₁.snoc (.xor u.castSucc c.castSucc)
  let p₃ := p₂.snoc (.and (Fin.last (n+k)).castSucc (Fin.last (n+(k+1))))
  let p₄ := p₃.snoc (.xor (Fin.last (n+k)).castSucc.castSucc c.castSucc.castSucc.castSucc)
  let p₅ := p₄.snoc (.xor (v.castAdd 4) (Fin.last (n+(k+2))).castSucc)
  ⟨p₅,fun _ => (Fin.last (n+(k+3))).castSucc,Fin.last (n+(k+4))⟩

theorem cell_keeps : Keeps p (cell sub p a b c).program := by
  intro x i j hj
  have eq : j = i.castSucc.castSucc.castSucc.castSucc.castSucc := Fin.ext hj.symm
  rw [eq]
  simp only [cell,Program.values_old]

theorem cell_sum (x : Bits n) :
    (cell sub p a b c).program.values x ((cell sub p a b c).digits 0) =
      (p.values x a ^^ p.values x b ^^ p.values x c) := by
  simp only [cell,Program.values_new,Program.values_old,Op.read]

theorem cell_carry (x : Bits n) :
    (cell sub p a b c).program.values x (cell sub p a b c).flag =
      carry sub (p.values x a) (p.values x b) (p.values x c) := by
  have eq (v : Fin (n+k)) : v.castAdd 4 = v.castSucc.castSucc.castSucc.castSucc := rfl
  cases sub <;> simp only [cell,Program.values_new,Program.values_old,Op.read,eq,carry,
    Bool.false_eq_true,if_false,if_true]

theorem cell_cost : (cell sub p a b c).program.cost = p.cost + 23 := by
  have ne : (Fin.last (n+k)).castSucc ≠ Fin.last (n+(k+1)) := (Fin.castSucc_lt_last _).ne
  simp only [cell,Program.cost,Op.cost,if_neg ne]

/-- Each prefix of the ripple includes the original program. -/
def ripple (sub : Bool) (p : Program n k) (c : Fin (n+k)) :
    (w : ℕ) → Word w (n+k) → Word w (n+k) → Result n (k+5*w) w
  | 0, _, _ => ⟨p,Fin.elim0,c⟩
  | w+1, u, v =>
    let r := ripple sub p c w (u ∘ Fin.castSucc) (v ∘ Fin.castSucc)
    let a := lift (Nat.le_add_right k (5*w)) (u (Fin.last w))
    let b := lift (Nat.le_add_right k (5*w)) (v (Fin.last w))
    let s := cell sub r.program a b r.flag
    ⟨s.program,Fin.snoc (α := fun _ => Fin (n+(k+5*w+5)))
      (fun i => (r.digits i).castAdd 5) (s.digits 0),s.flag⟩

variable (u v : Word w (n+k))

theorem ripple_keeps : Keeps p (ripple sub p c w u v).program := by
  induction w with
  | zero => exact keeps_refl p
  | succ w ih =>
    rw [ripple]
    exact (ih _ _).trans (cell_keeps _ _ _ _ _) (Nat.le_add_right _ _)

theorem ripple_cost : (ripple sub p c w u v).program.cost = p.cost + 23*w := by
  induction w with
  | zero => rfl
  | succ w ih =>
    rw [ripple]
    dsimp only
    rw [cell_cost,ih,Nat.mul_succ,Nat.add_assoc]

private theorem digit_value (r : Result n k w) (a b : Fin (n+k)) (x : Bits n) :
    let s := cell sub r.program a b r.flag
    let d := Fin.snoc (α := fun _ => Fin (n+(k+5)))
      (fun i => (r.digits i).castAdd 5) (s.digits 0)
    read s.program d x = r.low x + 2^w *
      (r.program.values x a ^^ r.program.values x b ^^ r.program.values x r.flag).toNat := by
  dsimp only
  rw [read,value_last]
  have he : ((cell sub r.program a b r.flag).program.values x ∘
      Fin.snoc (α := fun _ => Fin (n+(k+5))) (fun i => (r.digits i).castAdd 5)
        ((cell sub r.program a b r.flag).digits 0)) ∘ Fin.castSucc =
      r.program.values x ∘ r.digits := by
    funext i
    rw [Function.comp_apply,Function.comp_apply,Fin.snoc_castSucc]
    exact cell_keeps sub r.program a b r.flag x _ _ rfl
  rw [he,Function.comp_apply,Fin.snoc_last,cell_sum]
  rfl

/-- The full unsigned addition/subtraction equation, with the high
bit retained. This also specifies modular results without overflow
assumptions on the operands. -/
theorem ripple_correct (x : Bits n) :
    let r := ripple sub p c w u v
    if sub then read p u x + 2^w * r.high x =
      r.low x + read p v x + (p.values x c).toNat
    else r.low x + 2^w * r.high x = read p u x + read p v x + (p.values x c).toNat := by
  induction w with
  | zero => cases sub <;> simp [ripple,read,Result.low,Result.high,value]
  | succ w ih =>
    let r := ripple sub p c w (u ∘ Fin.castSucc) (v ∘ Fin.castSucc)
    let a := lift (Nat.le_add_right k (5*w)) (u (Fin.last w))
    let b := lift (Nat.le_add_right k (5*w)) (v (Fin.last w))
    have keep : Keeps p r.program := ripple_keeps sub p c _ _
    have ha : r.program.values x a = p.values x (u (Fin.last w)) := keep.use _ _ _
    have hb : r.program.values x b = p.values x (v (Fin.last w)) := keep.use _ _ _
    have hr := ih (u ∘ Fin.castSucc) (v ∘ Fin.castSucc)
    have hd := digit_value sub r a b x
    have hc := cell_carry sub r.program a b r.flag x
    have hu : read p u x = read p (u ∘ Fin.castSucc) x +
        2^w * (p.values x (u (Fin.last w))).toNat := value_last _
    have hv : read p v x = read p (v ∘ Fin.castSucc) x +
        2^w * (p.values x (v (Fin.last w))).toNat := value_last _
    rw [ha,hb] at hd hc
    have localEq := carry_rule sub (p.values x (u (Fin.last w))) (p.values x (v (Fin.last w)))
      (r.program.values x r.flag)
    let z := (p.values x c).toNat
    let s := cell sub r.program a b r.flag
    let d := Fin.snoc (α := fun _ => Fin (n+(k+5*w+5)))
      (fun i => (r.digits i).castAdd 5) (s.digits 0)
    change if sub then read p u x + 2^(w+1) * (s.program.values x s.flag).toNat =
        read s.program d x + read p v x + z
      else read s.program d x + 2^(w+1) * (s.program.values x s.flag).toNat =
        read p u x + read p v x + z
    change read s.program d x = _ at hd
    change s.program.values x s.flag = _ at hc
    rw [hu,hv,hc,hd,pow_succ]
    simp only [Result.high] at hr
    split at hr
    · next h =>
        rw [if_pos h] at localEq ⊢
        linarith only [hr,congrArg (fun d : ℕ => 2^w*d) localEq]
    · next h =>
        rw [if_neg h] at localEq ⊢
        linarith only [hr,congrArg (fun d : ℕ => 2^w*d) localEq]

theorem ripple_add (x : Bits n) :
    let r := ripple false p c w u v
    r.low x + 2^w * r.high x = read p u x + read p v x + (p.values x c).toNat :=
  ripple_correct false p c u v x

theorem ripple_sub (x : Bits n) :
    let r := ripple true p c w u v
    read p u x + 2^w * r.high x = r.low x + read p v x + (p.values x c).toNat :=
  ripple_correct true p c u v x

theorem ripple_mod (x : Bits n) :
    let r := ripple false p c w u v
    r.low x ≡ read p u x + read p v x + (p.values x c).toNat [MOD 2^w] := by
  dsimp only
  rw [← show _ = read p u x + read p v x + (p.values x c).toNat from ripple_add p c u v x]
  exact Nat.left_modEq_add_iff.mpr (dvd_mul_right _ _)

/-- Output all low bits followed by the high bit. -/
def Result.output (r : Result n k w) : Word (w+1) (n+k) :=
  Fin.snoc (α := fun _ => Fin (n+k)) r.digits r.flag

theorem Result.value_output (r : Result n k w) (x : Bits n) :
    read r.program r.output x = r.low x + 2^w * r.high x := by
  rw [read,value_last]
  have he : (r.program.values x ∘ r.output) ∘ Fin.castSucc =
      r.program.values x ∘ r.digits := by
    funext i
    simp only [output,Function.comp_apply,Fin.snoc_castSucc]
  rw [he,Function.comp_apply,output,Fin.snoc_last]
  rfl

def standalone (sub : Bool) (w : ℕ) : Result (w+w+1) (0+5*w) w :=
  ripple sub .nil (Fin.last (w+w)) w Compare.left Compare.right

def oracle (sub : Bool) (w : ℕ) : Circuit (w+w+1+5*w+(w+1)) :=
  let r := standalone sub w
  Reversible.lower (r.program.oracle (c := 5*w) (by omega) r.output)

theorem oracle_gates : (oracle sub w).length = 47*w+1 := by
  rw [oracle]
  dsimp only [standalone]
  rw [Program.oracle_gates,ripple_cost,Program.cost]
  omega

theorem standalone_correct (sub : Bool) (x y : Bits w) (z : Bool) :
    let r := standalone sub w
    let inp := operands x y z
    if sub then value x + 2^w * r.high inp = r.low inp + value y + z.toNat
    else read r.program r.output inp = value x + value y + z.toNat := by
  have h := ripple_correct sub (Program.nil (n := w+w+1)) (Fin.last (w+w))
    Compare.left Compare.right (operands x y z)
  have hl : operands x y z ∘ Compare.left = x := by
    funext i
    simp [operands,Compare.left]
  have hr : operands x y z ∘ Compare.right = y := by
    funext i
    simp only [operands,Compare.right,Function.comp_apply,Fin.snoc_castSucc,Fin.append_right]
  have hz : operands x y z (Fin.last (w+w)) = z := by simp [operands]
  simp only [read,Program.values,hl,hr,hz] at h
  dsimp only
  rw [Result.value_output]
  exact h

theorem oracle_basis (sub : Bool) (x y : Bits w) (z : Bool) (answer : Bits (w+1)) :
    let r := standalone sub w
    let inp := operands x y z
    eval (oracle sub w) (EuclideanSpace.basisFun _ ℂ (layout (5*w) inp answer)) =
      EuclideanSpace.basisFun _ ℂ
        (layout (5*w) inp (r.program.addAnswer r.output inp answer)) :=
  Program.oracle_basis (standalone sub w).program (by omega) _ _ _

end Fourier.CliffordT.Boolean.Arithmetic
