import Fourier.BooleanRipple

/-!
# Composable unsigned schoolbook multiplication

A masked copy of the multiplicand supplies one partial product. At
step j it is placed above j zero bits and added to a w+j bit running
sum. The adder's final carry becomes the next high bit. Thus no
partial product is truncated and all shifts are wire selections.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic
open Compare

variable {n k w l j : ℕ}

theorem value_sum (v : Bits w) :
    value v = ∑ i : Fin w, 2^i.val * (v i).toNat := by
  induction w with
  | zero => simp [value]
  | succ w ih =>
    rw [value_last,Fin.sum_univ_castSucc,ih]
    rfl

theorem read_zeros (p : Program n k) (x : Bits n) (z : Fin (n+k))
    (hz : p.values x z = false) (w : ℕ) :
    read p (fun _ : Fin w => z) x = 0 := by
  simp [read,value_sum,hz]

theorem read_append (p : Program n k) (x : Bits n)
    (u : Word w (n+k)) (v : Word l (n+k)) :
    read p (Fin.append u v) x = read p u x + 2^w * read p v x := by
  unfold read
  simp only [value_sum,Fin.sum_univ_add,Function.comp_apply,Fin.append_left,
    Fin.append_right,Fin.val_castAdd,Fin.val_natAdd,pow_add,Finset.mul_sum,mul_assoc]

theorem read_cast (p : Program n k) (x : Bits n) (e : w = l) (u : Word l (n+k)) :
    read p (u ∘ Fin.cast e) x = read p u x := by
  subst l
  rfl

/-- Logical left shift, exposed at a width that includes every carry. -/
def shift (z : Fin l) (j : ℕ) (a : Word w l) : Word (w+j) l :=
  Fin.append (fun _ : Fin j => z) a ∘ Fin.cast (Nat.add_comm w j)

theorem read_shift (p : Program n k) (x : Bits n) (z : Fin (n+k))
    (hz : p.values x z = false) (a : Word w (n+k)) (j : ℕ) :
    read p (shift z j a) x = 2^j * read p a x := by
  rw [shift,read_cast,read_append,read_zeros _ _ _ hz,zero_add]

structure Bundle (n k w : ℕ) where
  program : Program n k
  digits : Word w (n+k)

def Bundle.number (r : Bundle n k w) (x : Bits n) := read r.program r.digits x

/-- A word controlled by one Boolean value. Aliasing the control with
an operand bit is allowed. -/
def mask (p : Program n k) (c : Fin (n+k)) :
    (w : ℕ) → Word w (n+k) → Bundle n (k+w) w
  | 0, _ => ⟨p,Fin.elim0⟩
  | w+1, a =>
    let r := mask p c w (a ∘ Fin.castSucc)
    let e := Nat.le_add_right k w
    let q := r.program.snoc (.and (lift e c) (lift e (a (Fin.last w))))
    ⟨q,Fin.snoc (α := fun _ => Fin (n+(k+w+1)))
      (fun i => (r.digits i).castSucc) (Fin.last (n+(k+w)))⟩

variable (p : Program n k) (c z : Fin (n+k)) (a : Word w (n+k))

theorem mask_keeps : Keeps p (mask p c w a).program := by
  induction w with
  | zero => exact keeps_refl p
  | succ w ih =>
    intro x i j eq
    let u := lift (Nat.le_add_right k w) i
    have e : j = u.castSucc := Fin.ext eq.symm
    rw [e,mask]
    dsimp only
    rw [Program.values_old]
    exact ih _ _ _ _ rfl

theorem mask_at (x : Bits n) (i : Fin w) :
    (mask p c w a).program.values x ((mask p c w a).digits i) =
      (p.values x c && p.values x (a i)) := by
  induction w with
  | zero => exact Fin.elim0 i
  | succ w ih =>
    have keep := mask_keeps p c (a ∘ Fin.castSucc)
    rw [mask]
    dsimp only
    cases i using Fin.lastCases with
    | cast i =>
      rw [Fin.snoc_castSucc,Program.values_old]
      exact ih _ i
    | last =>
      rw [Fin.snoc_last,Program.values_new,Op.read,keep.use,keep.use]

theorem mask_correct (x : Bits n) :
    (mask p c w a).number x = read p a x * (p.values x c).toNat := by
  unfold Bundle.number read
  simp only [value_sum,Function.comp_apply,mask_at]
  cases p.values x c <;> simp

theorem mask_cost : (mask p c w a).program.cost ≤ p.cost + 15*w := by
  induction w with
  | zero => exact le_rfl
  | succ w ih =>
    rw [mask]
    dsimp only
    rw [Program.cost,Nat.mul_succ,← Nat.add_assoc p.cost]
    exact Nat.add_le_add (ih _) (Op.cost_le _)

variable (d : Word (w+j) (n+k))

/-- Add the j-th masked row. Return the low digits and the adder
carry as one wider output word. -/
def row (j : ℕ) (d : Word (w+j) (n+k)) : Bundle n (k+w+5*(w+j)) (w+j+1) :=
  let r := mask p c w a
  let h := Nat.le_add_right k w
  let t := ripple false r.program (lift h z) (w+j) (lift h ∘ d) (shift (lift h z) j r.digits)
  ⟨t.program,t.output⟩

theorem row_keeps : Keeps p (row p c z a j d).program :=
  (mask_keeps p c a).trans (ripple_keeps _ _ _ _ _) (Nat.le_add_right _ _)

theorem row_correct (x : Bits n) (hz : p.values x z = false) :
    (row p c z a j d).number x = read p d x + 2^j * (read p a x * (p.values x c).toNat) := by
  let r := mask p c w a
  let h := Nat.le_add_right k w
  let t := ripple false r.program (lift h z) (w+j) (lift h ∘ d) (shift (lift h z) j r.digits)
  have keep : Keeps p r.program := mask_keeps p c a
  have zero : r.program.values x (lift h z) = false := (keep.use h x z).trans hz
  change read t.program t.output x = _
  rw [Result.value_output]
  have add := ripple_add r.program (lift h z) (lift h ∘ d) (shift (lift h z) j r.digits) x
  rw [keep.read h x d,read_shift _ _ _ zero,zero] at add
  have hm : read r.program r.digits x = _ := mask_correct p c a x
  rw [hm] at add
  exact add

theorem row_cost : (row p c z a j d).program.cost ≤ p.cost + 15*w + 23*(w+j) := by
  rw [row]
  dsimp only
  rw [ripple_cost]
  exact Nat.add_le_add_right (mask_cost _ _ _) _

/-- Tape endpoint after all rows, starting at instruction k. -/
def extent (k w : ℕ) : ℕ → ℕ
  | 0 => k
  | j+1 => extent k w j + w + 5*(w+j)

theorem extent_ge (k w j : ℕ) : k ≤ extent k w j := by
  induction j with
  | zero => exact le_rfl
  | succ j ih => rw [extent]; omega

theorem extent_le (k w j : ℕ) : extent k w j ≤ k + j*(w+5*(w+j)) := by
  induction j with
  | zero => simp [extent]
  | succ j ih =>
    rw [extent]
    nlinarith

def multiply (p : Program n k) (z : Fin (n+k)) (a : Word w (n+k)) :
    (j : ℕ) → Word j (n+k) → Bundle n (extent k w j) (w+j)
  | 0, _ => ⟨p,fun _ => z⟩
  | j+1, b =>
    let prev := multiply p z a j (b ∘ Fin.castSucc)
    let h := extent_ge k w j
    row prev.program (lift h (b (Fin.last j))) (lift h z) (lift h ∘ a) j prev.digits

variable (b : Word j (n+k))

theorem multiply_keeps : Keeps p (multiply p z a j b).program := by
  induction j with
  | zero => exact keeps_refl p
  | succ j ih =>
    rw [multiply]
    exact (ih _).trans (row_keeps _ _ _ _ _) (extent_ge _ _ _)

theorem multiply_correct (x : Bits n) (hz : p.values x z = false) :
    (multiply p z a j b).number x = read p a x * read p b x := by
  induction j with
  | zero =>
    rw [multiply,Bundle.number]
    dsimp only
    erw [read_zeros _ _ _ hz (w+0)]
    simp [read,value]
  | succ j ih =>
    let prev := multiply p z a j (b ∘ Fin.castSucc)
    have keep : Keeps p prev.program := multiply_keeps p z a _
    let h := extent_ge k w j
    have hb : read p b x =
        read p (b ∘ Fin.castSucc) x + 2^j * (p.values x (b (Fin.last j))).toNat :=
      value_last _
    have hp : read prev.program prev.digits x = _ := ih (b ∘ Fin.castSucc)
    rw [multiply]
    erw [row_correct prev.program (lift h (b (Fin.last j))) (lift h z) (lift h ∘ a)
      prev.digits x ((keep.use h x z).trans hz),keep.use,keep.read,hp,hb]
    ring

theorem multiply_cost :
    (multiply p z a j b).program.cost ≤ p.cost + j*(15*w + 23*(w+j)) := by
  induction j with
  | zero => simp [multiply]; exact le_rfl
  | succ j ih =>
    rw [multiply]
    apply (row_cost _ _ _ _ _).trans
    have h := ih (b ∘ Fin.castSucc)
    nlinarith

namespace Product

/-- For equal-width inputs the supplied zero is also the seed for
all unoccupied digits. It is never overwritten. -/
def program (w : ℕ) : Bundle (w+w+1) (extent 0 w w) (w+w) :=
  multiply .nil (Fin.last (w+w)) Compare.left w Compare.right

theorem tape (w : ℕ) : extent 0 w w ≤ 11*w^2 := by
  apply (extent_le _ _ _).trans
  exact le_of_eq (by ring)

theorem cost (w : ℕ) : (program w).program.cost ≤ 61*w^2 := by
  unfold program
  apply (multiply_cost _ _ _ _).trans
  rw [Program.cost]
  exact le_of_eq (by ring)

theorem correct (x y : Bits w) :
    (program w).number (operands x y false) = value x * value y := by
  have hz : (Program.nil (n := w+w+1)).values (operands x y false) (Fin.last (w+w)) = false := by
    simp [Program.values,operands]
  have hu : operands x y false ∘ Compare.left = x := by
    funext i
    simp [operands,Compare.left]
  have hv : operands x y false ∘ Compare.right = y := by
    funext i
    simp only [operands,Compare.right,Function.comp_apply,Fin.snoc_castSucc,Fin.append_right]
  rw [program,multiply_correct _ _ _ _ _ hz]
  simp only [read,Program.values,hu,hv]

/-- A fresh product register may be nonzero. Its old contents are
XORed with the exact full 2w-bit product. -/
def code (w : ℕ) : List (Reversible (w+w+1+extent 0 w w+(w+w))) :=
  (program w).program.oracle le_rfl (program w).digits

def circuit (w : ℕ) : Circuit (w+w+1+extent 0 w w+(w+w)) := Reversible.lower (code w)

theorem wires (w : ℕ) : w+w+1+extent 0 w w+(w+w) ≤ 11*w^2+4*w+1 := by
  have := tape w
  omega

theorem gates (w : ℕ) : (circuit w).length ≤ 122*w^2+2*w := by
  rw [circuit,code,Program.oracle_gates]
  have := cost w
  omega

def bits (x y : Bits w) : Bits (w+w) :=
  (program w).program.answer (program w).digits (operands x y false)

theorem value_bits (x y : Bits w) : value (bits x y) = value x * value y :=
  correct x y

theorem basis (x y : Bits w) (v : Bits (w+w)) :
    let init := layout (extent 0 w w) (operands x y false)
    eval (circuit w) (EuclideanSpace.basisFun _ ℂ (init v)) =
      EuclideanSpace.basisFun _ ℂ (init (fun i => v i ^^ bits x y i)) :=
  Program.oracle_basis _ le_rfl _ _ _

end Product
end Fourier.CliffordT.Boolean.Arithmetic
