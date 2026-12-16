import Fourier.BooleanRestore

/-!
# Restoring division and remainder

Read the dividend from its highest bit. Each trial compares the doubled
remainder plus the next bit with the divisor, conditionally subtracts,
and pushes the accepted bit onto the quotient. The remainder width grows
by one at each stage. Even division by zero is a specified reversible
oracle: it returns an all-ones quotient and the original dividend.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic
open Compare

variable {n k w j m : ℕ}

def push (i : Fin m) (a : Word w m) : Word (w+1) m :=
  Fin.cons (α := fun _ => Fin m) i a

theorem value_first (v : Bits (w+1)) :
    value v = (v 0).toNat + 2*value (v ∘ Fin.succ) := by
  rw [value_sum,Fin.sum_univ_succ,value_sum,Finset.mul_sum]
  simp [pow_succ',mul_assoc]

theorem read_push (p : Program n k) (i : Fin (n+k)) (u : Word w (n+k)) (x : Bits n) :
    read p (push i u) x = (p.values x i).toNat + 2*read p u x := by
  rw [read,value_first]
  have eq : (p.values x ∘ push i u) ∘ Fin.succ = p.values x ∘ u := by
    funext l
    simp [push]
  rw [eq,Function.comp_apply,push,Fin.cons_zero]
  rfl

namespace Division

structure State (n k w j : ℕ) where
  tape : Program n k
  quot : Word j (n+k)
  rem : Word (w+j) (n+k)

def State.Q (s : State n k w j) (x : Bits n) := read s.tape s.quot x
def State.R (s : State n k w j) (x : Bits n) := read s.tape s.rem x

variable (s : State n k w j) (b : Word w (n+k)) (z i : Fin (n+k))

/-- One digit of long division, retaining a separate reference to
each already accepted quotient bit. -/
def advance : State n (trialEnd k (w+(j+1))) w (j+1) :=
  let u := push i s.rem
  let v := Fin.append b (fun _ : Fin (j+1) => z)
  let t := trial s.tape u v z
  ⟨t.program, push t.flag (lift (trialEnd_ge _ _) ∘ s.quot), t.digits⟩

theorem advance_keeps : Keeps s.tape (advance s b z i).tape :=
  trial_keeps _ _ _ _

theorem advance_cost :
    (advance s b z i).tape.cost = s.tape.cost + 42*(w+(j+1))+2 :=
  trial_cost _ _ _ _

theorem advance_correct (x : Bits n) (hz : s.tape.values x z = false) :
    let D := read s.tape b x
    let N := (s.tape.values x i).toNat + 2*s.R x
    let t := advance s b z i
    t.Q x = (if D ≤ N then 1 else 0) + 2*s.Q x ∧
    t.R x = if D ≤ N then N-D else N := by
  let u := push i s.rem
  let v := Fin.append b (fun _ : Fin (j+1) => z)
  let d := trial s.tape u v z
  have keep : Keeps s.tape d.program := trial_keeps _ _ _ _
  have h := trial_correct s.tape u v z x hz
  have hu : read s.tape u x = (s.tape.values x i).toNat + 2*s.R x := read_push _ _ _ _
  have hv : read s.tape v x = read s.tape b x := by
    rw [show v = _ from rfl,read_append,read_zeros _ _ _ hz,mul_zero,add_zero]
  rw [hu,hv] at h
  refine ⟨?_,h.2⟩
  change read d.program (push d.flag (lift (trialEnd_ge _ _) ∘ s.quot)) x = _
  rw [read_push,keep.read]
  exact congrArg (fun a => a+2*s.Q x) h.1

private theorem digit (D A Q R y j : ℕ) (hy : y ≤ 1)
    (eq : R + D*Q = A) (cap : if D = 0 then Q+1 = 2^j else R < D) :
    let T := y + 2*R
    let E := (if D ≤ T then 1 else 0) + 2*Q
    let F := if D ≤ T then T-D else T
    F + D*E = y + 2*A ∧ (if D = 0 then E+1 = 2^(j+1) else F < D) := by
  dsimp only
  by_cases d : D = 0
  · subst D
    simp [pow_succ] at eq cap ⊢
    omega
  rw [if_neg d] at cap ⊢
  split
  · next h =>
      have := Nat.sub_add_cancel h
      constructor
      · linarith
      · omega
  · constructor
    · linarith
    · omega

def size (k w : ℕ) : ℕ → ℕ
  | 0 => k
  | j+1 => trialEnd (size k w j) (w+(j+1))

theorem size_ge (k w j : ℕ) : k ≤ size k w j := by
  induction j with
  | zero => exact le_rfl
  | succ j ih => exact ih.trans (trialEnd_ge _ _)

theorem size_le (k w j : ℕ) : size k w j ≤ k+j*(8*(w+j)+1) := by
  induction j with
  | zero => simp [size]
  | succ j ih =>
    rw [size,trialEnd]
    nlinarith

variable (p : Program n k) (a : Word j (n+k))

def divide (p : Program n k) (b : Word w (n+k)) (z : Fin (n+k)) :
    (j : ℕ) → Word j (n+k) → State n (size k w j) w j
  | 0, _ => ⟨p,Fin.elim0,fun _ => z⟩
  | j+1, a =>
    let s := divide p b z j (a ∘ Fin.succ)
    let h := size_ge k w j
    advance s (lift h ∘ b) (lift h z) (lift h (a 0))

theorem keeps : Keeps p (divide p b z j a).tape := by
  induction j with
  | zero => exact keeps_refl p
  | succ j ih =>
    rw [divide]
    exact (ih _).trans (advance_keeps _ _ _ _) (size_ge _ _ _)

theorem cost : (divide p b z j a).tape.cost ≤ p.cost+j*(42*(w+j)+2) := by
  induction j with
  | zero => simp [divide]; exact le_rfl
  | succ j ih =>
    rw [divide]
    erw [advance_cost]
    have := ih (a ∘ Fin.succ)
    nlinarith

theorem invariant (x : Bits n) (hz : p.values x z = false) :
    let s := divide p b z j a
    s.R x + read p b x * s.Q x = read p a x ∧
      (if read p b x = 0 then s.Q x+1 = 2^j else s.R x < read p b x) := by
  induction j with
  | zero =>
    have h : (divide p b z 0 a).R x = 0 := read_zeros p x z hz w
    have e : (divide p b z 0 a).Q x = 0 := rfl
    have g : read p a x = 0 := rfl
    dsimp only
    rw [h,e,g]
    split <;> simp_all
    omega
  | succ j ih =>
    let s := divide p b z j (a ∘ Fin.succ)
    have keep : Keeps p s.tape := keeps b z p _
    let h := size_ge k w j
    obtain ⟨eq,cap⟩ := ih (a ∘ Fin.succ)
    have hy : (p.values x (a 0)).toNat ≤ 1 := by cases p.values x (a 0) <;> decide
    have hd := digit (read p b x) (read p (a ∘ Fin.succ) x) (s.Q x) (s.R x)
      (p.values x (a 0)).toNat j hy eq cap
    obtain ⟨hq,hr⟩ := advance_correct s (lift h ∘ b) (lift h z) (lift h (a 0)) x
      ((keep.use h x z).trans hz)
    rw [keep.read,keep.use] at hq hr
    have ha : read p a x = (p.values x (a 0)).toNat + 2 * read p (a ∘ Fin.succ) x :=
      value_first _
    dsimp only
    rw [divide]
    erw [hq,hr,ha]
    exact hd

theorem correct (x : Bits n) (hz : p.values x z = false) (hb : 0 < read p b x) :
    read p a x / read p b x = (divide p b z j a).Q x ∧
    read p a x % read p b x = (divide p b z j a).R x := by
  have h := invariant b z p a x hz
  dsimp only at h
  rw [if_neg hb.ne'] at h
  exact (Nat.div_mod_unique hb).mpr h

theorem zero_divisor (x : Bits n) (hz : p.values x z = false) (hb : read p b x = 0) :
    (divide p b z j a).Q x + 1 = 2^j ∧ (divide p b z j a).R x = read p a x := by
  have h := invariant b z p a x hz
  dsimp only at h
  rw [if_pos hb,hb,zero_mul,add_zero] at h
  exact h.symm

/-- Quotient in the low j wires and remainder in the high w+j wires. -/
def State.output (t : State n k w j) : Word (j+(w+j)) (n+k) :=
  Fin.append t.quot t.rem

theorem value_output (t : State n k w j) (x : Bits n) :
    read t.tape t.output x = t.Q x + 2^j * t.R x :=
  read_append _ _ _ _

def standard (w : ℕ) : State (w+w+1) (size 0 w w) w w :=
  divide .nil Compare.right (Fin.last (w+w)) w Compare.left

theorem standard_values (u v : Bits w) :
    let t := standard w
    let x := operands u v false
    read t.tape t.output x = (if value v = 0 then 2^w-1 else value u / value v) +
      2^w*(value u % value v) := by
  let x := operands u v false
  let p := Program.nil (n := w+w+1)
  have hA : read p Compare.left x = value u := by
    apply congrArg value
    funext i
    simp [p,x,Program.values,operands,Compare.left]
  have hB : read p Compare.right x = value v := by
    apply congrArg value
    funext i
    simp only [p,x,Program.values,operands,Compare.right,Function.comp_apply,
      Fin.snoc_castSucc,Fin.append_right]
  have hz : p.values x (Fin.last (w+w)) = false := by simp [p,x,Program.values,operands]
  dsimp only
  rw [value_output]
  by_cases hb : value v = 0
  · obtain ⟨hq,hr⟩ := zero_divisor (n := w+w+1) (k := 0) Compare.right (Fin.last (w+w)) p Compare.left x hz (hB.trans hb)
    rw [hA] at hr
    change (standard w).Q (operands u v false) + 1 = _ at hq
    change (standard w).R (operands u v false) = _ at hr
    rw [if_pos hb,hb,Nat.mod_zero,hr]
    omega
  · obtain ⟨hq,hr⟩ := correct (n := w+w+1) (k := 0) Compare.right (Fin.last (w+w)) p Compare.left x hz (by omega)
    rw [hA,hB] at hq hr
    rw [if_neg hb,hq,hr]
    rfl

def code (w : ℕ) : List (Reversible (w+w+1+size 0 w w+(w+(w+w)))) :=
  (standard w).tape.oracle le_rfl (standard w).output

def circuit (w : ℕ) : Circuit (w+w+1+size 0 w w+(w+(w+w))) := Reversible.lower (code w)

theorem wires (w : ℕ) :
    w+w+1+size 0 w w+(w+(w+w)) ≤ 16*w^2+6*w+1 := by
  nlinarith [size_le 0 w w]

theorem gates (w : ℕ) : (circuit w).length ≤ 168*w^2+7*w := by
  rw [circuit,code,Program.oracle_gates]
  have h : (standard w).tape.cost ≤ 0+w*(42*(w+w)+2) := cost _ _ _ _
  nlinarith

theorem basis (u v : Bits w) (y : Bits (w+(w+w))) :
    let t := standard w
    let x := operands u v false
    eval (circuit w) (EuclideanSpace.basisFun _ ℂ (layout (size 0 w w) x y)) =
      EuclideanSpace.basisFun _ ℂ (layout (size 0 w w) x (t.tape.addAnswer t.output x y)) :=
  Program.oracle_basis _ le_rfl _ _ _

end Division
end Fourier.CliffordT.Boolean.Arithmetic
