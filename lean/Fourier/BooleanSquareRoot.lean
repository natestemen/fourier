import Fourier.BooleanDivide

/-!
# Digit-pair square root for reversible fixed-point arithmetic

At each step append two more radicand bits to the remainder. The
successful trial subtracts 4r+1 and appends a one to the current root r.
All intermediate widths are public. Appending 2g zero low bits computes
the exact floor of 2^g times the square root, using the same algorithm.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Root
open Compare

variable {n k j : ℕ}

structure State (n k j : ℕ) where
  tape : Program n k
  root : Word j (n+k)
  rem : Word (2*j) (n+k)

def State.Q (s : State n k j) (x : Bits n) := read s.tape s.root x
def State.R (s : State n k j) (x : Bits n) := read s.tape s.rem x

variable (s : State n k j) (z one lo hi : Fin (n+k))

def candidate : Word (2*(j+1)) (n+k) :=
  let padded := Fin.append s.root (fun _ : Fin j => z) ∘ Fin.cast (show 2*j = j+j by omega)
  push one (push z padded)

theorem candidate_value (x : Bits n) (h0 : s.tape.values x z = false)
    (h1 : s.tape.values x one = true) :
    read s.tape (candidate s z one) x = 4*s.Q x + 1 := by
  rw [candidate]
  erw [read_push,read_push,read_cast,read_append,read_zeros _ _ _ h0,h0,h1]
  unfold State.Q
  simp
  omega

def advance : State n (trialEnd k (2*(j+1))) (j+1) :=
  let u := push lo (push hi s.rem)
  let t := trial s.tape u (candidate s z one) z
  ⟨t.program,push t.flag (lift (trialEnd_ge _ _) ∘ s.root),t.digits⟩

theorem advance_keeps : Keeps s.tape (advance s z one lo hi).tape :=
  trial_keeps _ _ _ _

theorem advance_cost :
    (advance s z one lo hi).tape.cost = s.tape.cost + 42*(2*(j+1))+2 :=
  trial_cost _ _ _ _

theorem advance_correct (x : Bits n) (h0 : s.tape.values x z = false)
    (h1 : s.tape.values x one = true) :
    let C := 4*s.Q x + 1
    let d := (s.tape.values x lo).toNat + 2*(s.tape.values x hi).toNat
    let N := d + 4*s.R x
    let t := advance s z one lo hi
    t.Q x = (if C ≤ N then 1 else 0) + 2*s.Q x ∧
    t.R x = if C ≤ N then N-C else N := by
  let u := push lo (push hi s.rem)
  let t := trial s.tape u (candidate s z one) z
  have keep : Keeps s.tape t.program := trial_keeps _ _ _ _
  have h := trial_correct s.tape u (candidate s z one) z x h0
  have hu : read s.tape u x = (s.tape.values x lo).toNat + 2*(s.tape.values x hi).toNat +
      4*s.R x := by
    unfold u State.R
    rw [read_push,read_push]
    ring
  rw [hu,candidate_value _ _ _ _ h0 h1] at h
  refine ⟨?_,h.2⟩
  change read t.program (push t.flag (lift (trialEnd_ge _ _) ∘ s.root)) x = _
  rw [read_push,keep.read]
  exact congrArg (fun a => a + 2*s.Q x) h.1

private theorem digit (q r d A : ℕ) (hd : d ≤ 3) (eq : q^2 + r = A) (cap : r ≤ 2*q) :
    let T := d + 4*r
    let C := 4*q+1
    let Q := (if C ≤ T then 1 else 0) + 2*q
    let R := if C ≤ T then T-C else T
    Q^2 + R = d + 4*A ∧ R ≤ 2*Q := by
  dsimp only
  split
  · next h =>
      have := Nat.sub_add_cancel h
      constructor
      · nlinarith
      · omega
  · constructor
    · nlinarith
    · omega

def size (k : ℕ) : ℕ → ℕ
  | 0 => k
  | j+1 => trialEnd (size k j) (2*(j+1))

theorem size_ge (k j : ℕ) : k ≤ size k j := by
  induction j with
  | zero => exact le_rfl
  | succ j ih => exact ih.trans (trialEnd_ge _ _)

theorem size_exact (k j : ℕ) : size k j = k + 8*j^2 + 9*j := by
  induction j with
  | zero => simp [size]
  | succ j ih => rw [size,trialEnd,ih]; ring

def root (p : Program n k) (z one : Fin (n+k)) :
    (j : ℕ) → Word (2*j) (n+k) → State n (size k j) j
  | 0, _ => ⟨p,Fin.elim0,Fin.elim0⟩
  | j+1, a =>
    let s := root p z one j (a ∘ Fin.succ ∘ Fin.succ)
    let h := size_ge k j
    advance s (lift h z) (lift h one) (lift h (a 0)) (lift h (a (Fin.succ 0)))

variable (p : Program n k) (a : Word (2*j) (n+k))

theorem keeps : Keeps p (root p z one j a).tape := by
  induction j with
  | zero => exact keeps_refl p
  | succ j ih =>
    rw [root]
    exact (ih _).trans (advance_keeps _ _ _ _ _) (size_ge _ _)

theorem cost : (root p z one j a).tape.cost = p.cost + 42*j^2 + 44*j := by
  induction j with
  | zero => simp [root]; rfl
  | succ j ih =>
    rw [root]
    erw [advance_cost,ih]
    ring

private theorem read_pair (a : Word (2*(j+1)) (n+k)) (x : Bits n) :
    read p a x = (p.values x (a 0)).toNat + 2*(p.values x (a (Fin.succ 0))).toNat +
      4*read p (a ∘ Fin.succ ∘ Fin.succ) x := by
  have hl := value_first (w := 2*j+1) (p.values x ∘ a)
  have hh := value_first (w := 2*j) (p.values x ∘ a ∘ Fin.succ)
  unfold read
  exact hl.trans (by rw [Function.comp_assoc,hh]; simp only [Function.comp_apply,
    Function.comp_assoc]; ring)

theorem invariant (x : Bits n) (h0 : p.values x z = false) (h1 : p.values x one = true) :
    let s := root p z one j a
    s.Q x ^ 2 + s.R x = read p a x ∧ s.R x ≤ 2*s.Q x := by
  induction j with
  | zero => exact ⟨rfl,le_rfl⟩
  | succ j ih =>
    let s := root p z one j (a ∘ Fin.succ ∘ Fin.succ)
    have keep : Keeps p s.tape := keeps z one p _
    let h := size_ge k j
    obtain ⟨eq,cap⟩ := ih (a ∘ Fin.succ ∘ Fin.succ)
    let d := (p.values x (a 0)).toNat + 2*(p.values x (a (Fin.succ 0))).toNat
    have hd : d ≤ 3 := by
      unfold d
      cases p.values x (a 0) <;> cases p.values x (a (Fin.succ 0)) <;> decide
    have hh := digit (s.Q x) (s.R x) d (read p (a ∘ Fin.succ ∘ Fin.succ) x) hd eq cap
    obtain ⟨hq,hr⟩ := advance_correct s (lift h z) (lift h one)
      (lift h (a 0)) (lift h (a (Fin.succ 0))) x
      ((keep.use h x z).trans h0) ((keep.use h x one).trans h1)
    rw [keep.use,keep.use] at hq hr
    dsimp only
    rw [root]
    erw [hq,hr,read_pair]
    exact hh

theorem correct (x : Bits n) (h0 : p.values x z = false) (h1 : p.values x one = true) :
    (root p z one j a).Q x = Nat.sqrt (read p a x) := by
  obtain ⟨eq,cap⟩ := invariant z one p a x h0 h1
  have le := Nat.sqrt_le (read p a x)
  have lt := Nat.lt_succ_sqrt' (read p a x)
  rcases lt_trichotomy ((root p z one j a).Q x) (Nat.sqrt (read p a x)) with h | h | h
  · nlinarith
  · exact h
  · nlinarith

/-- Append zero low pairs by addressing the same fixed zero bit. -/
def expanded (g : ℕ) : Word (2*(j+g)) (n+k) :=
  shift z (2*g) a ∘ Fin.cast (show 2*(j+g) = 2*j+2*g by ring)

theorem scaled (g : ℕ) (x : Bits n) (h0 : p.values x z = false) (h1 : p.values x one = true) :
    (root p z one (j+g) (expanded z a g)).Q x =
      Nat.sqrt (2^(2*g) * read p a x) := by
  rw [correct _ _ _ _ _ h0 h1,expanded,read_cast,read_shift _ _ _ h0]

theorem floor_error (g : ℕ) (x : Bits n) (h0 : p.values x z = false)
    (h1 : p.values x one = true) :
    let r := (root p z one (j+g) (expanded z a g)).Q x
    let target := 2^g * Real.sqrt (read p a x : ℝ)
    (r:ℝ) ≤ target ∧ target < (r:ℝ)+1 := by
  let N := 2^(2*g) * read p a x
  let target := 2^g * Real.sqrt (read p a x : ℝ)
  have sqT : target ^ 2 = (N:ℝ) := by
    unfold target N
    push_cast
    rw [mul_pow,Real.sq_sqrt (by positivity),← pow_mul,mul_comm g 2]
  have le : (N.sqrt:ℝ)^2 ≤ (N:ℝ) := by rw [sq]; exact_mod_cast Nat.sqrt_le _
  have lt : (N:ℝ) < ((N.sqrt:ℝ)+1)^2 := by exact_mod_cast Nat.lt_succ_sqrt' _
  have pos : 0 ≤ target := by unfold target; positivity
  dsimp only
  rw [scaled _ _ _ _ _ _ h0 h1]
  change (N.sqrt:ℝ) ≤ target ∧ target < (N.sqrt:ℝ)+1
  refine ⟨le_of_sq_le_sq (le.trans_eq sqT.symm) pos,?_⟩
  nlinarith

/-- An executable clean oracle. The last two input bits are the
supplied constants zero and one, retained on exit. -/
def input (v : Bits (2*j)) : Bits (2*j+2) :=
  Fin.snoc (α := fun _ => Bool) (Fin.snoc (α := fun _ => Bool) v false) true

def digits (j : ℕ) : Word (2*j) (2*j+2) := fun i => i.castSucc.castSucc

def zeroWire (j : ℕ) : Fin (2*j+2) := (Fin.last (2*j)).castSucc

def standard (j g : ℕ) : State (2*j+2) (size 0 (j+g)) (j+g) :=
  root .nil (zeroWire j) (Fin.last (2*j+1)) (j+g)
    (expanded (zeroWire j) (digits j) g)

theorem standard_correct (g : ℕ) (v : Bits (2*j)) :
    (standard j g).Q (input v) = Nat.sqrt (2^(2*g) * value v) := by
  let p := Program.nil (n := 2*j+2)
  have h0 : p.values (input v) (zeroWire j) = false := by
    simp [p,Program.values,input,zeroWire]
  have h1 : p.values (input v) (Fin.last (2*j+1)) = true := by
    simp [p,Program.values,input]
  have hdigits : read p (digits j) (input v) = value v := by
    apply congrArg value
    funext i
    simp [p,Program.values,input,digits]
  have h := scaled (n := 2*j+2) (k := 0) (zeroWire j) (Fin.last (2*j+1)) p (digits j) g
    (input v) h0 h1
  rw [hdigits] at h
  exact h

def code (j g : ℕ) : List (Reversible (2*j+2+size 0 (j+g)+(j+g))) :=
  (standard j g).tape.oracle le_rfl (standard j g).root

def circuit (j g : ℕ) : Circuit (2*j+2+size 0 (j+g)+(j+g)) := Reversible.lower (code j g)

theorem wires (j g : ℕ) : 2*j+2+size 0 (j+g)+(j+g) =
    2*j+2 + 8*(j+g)^2 + 10*(j+g) := by
  rw [size_exact]
  ring

theorem gates (j g : ℕ) : (circuit j g).length = 84*(j+g)^2 + 89*(j+g) := by
  rw [circuit,code,Program.oracle_gates,standard,cost,Program.cost]
  ring

theorem basis (g : ℕ) (v : Bits (2*j)) (y : Bits (j+g)) :
    let t := standard j g
    eval (circuit j g) (EuclideanSpace.basisFun _ ℂ (layout (size 0 (j+g)) (input v) y)) =
      EuclideanSpace.basisFun _ ℂ
        (layout (size 0 (j+g)) (input v) (t.tape.addAnswer t.root (input v) y)) :=
  Program.oracle_basis _ le_rfl _ _ _

end Fourier.CliffordT.Boolean.Arithmetic.Root
