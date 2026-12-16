import Fourier.BooleanSquareRoot

/-!
# Signed wires and conditional addition

Two's-complement right shifts are wire selections with sign extension.
A controlled add/subtract appends one XOR per operand digit and a full
ripple, using the same control as carry-in. Its residue is specified for
all inputs. In-range signed results are exact, including negative floor
shifts and amounts exceeding the word width.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Signed
open Compare

variable {m n k w l : ℕ}

def val (v : Bits (w+1)) : ℤ :=
  (value (v ∘ Fin.castSucc) : ℤ) - 2^w * (v (Fin.last w)).toNat

def Fits (w : ℕ) (t : ℤ) : Prop := -(2:ℤ)^w ≤ t ∧ t < (2:ℤ)^w

theorem range (v : Bits (w+1)) : Fits w (val v) := by
  have h : (value (v ∘ Fin.castSucc) : ℤ) < 2^w := by exact_mod_cast value_lt _
  unfold val Fits
  cases v (Fin.last w) <;> simp <;> omega

theorem sign (v : Bits (w+1)) : v (Fin.last w) = true ↔ val v < 0 := by
  have h : (value (v ∘ Fin.castSucc) : ℤ) < 2^w := by exact_mod_cast value_lt _
  unfold val
  cases v (Fin.last w) <;> simp
  omega

theorem code (v : Bits (w+1)) :
    val v = (value v:ℤ) - 2^(w+1) * (v (Fin.last w)).toNat := by
  rw [val,value_last]
  push_cast
  rw [pow_succ]
  ring

theorem residue (v : Bits (w+1)) :
    val v ≡ (value v:ℤ) [ZMOD 2^(w+1)] := by
  rw [code,Int.modEq_iff_dvd,sub_sub_cancel]
  exact dvd_mul_right _ _

theorem unique {a b : ℤ} (ha : Fits w a) (hb : Fits w b)
    (e : a ≡ b [ZMOD 2^(w+1)]) : a = b := by
  have hh := e.add (Int.ModEq.refl ((2:ℤ)^w))
  unfold Int.ModEq at hh
  unfold Fits at ha hb
  rw [pow_succ,Int.emod_eq_of_lt (by omega) (by omega),Int.emod_eq_of_lt (by omega) (by omega)] at hh
  exact add_right_cancel hh

/-- Shift an arbitrary wire word by one and replicate its sign. -/
def rightOne (a : Word (w+1) m) : Word (w+1) m :=
  Fin.snoc (α := fun _ => Fin m) (a ∘ Fin.succ) (a (Fin.last w))

def right (a : Word (w+1) m) : ℕ → Word (w+1) m
  | 0 => a
  | d+1 => rightOne (right a d)

theorem rightOne_val (v : Bits m) (a : Word (w+1) m) :
    val (v ∘ rightOne a) = val (v ∘ a) / 2 := by
  have h : (v ∘ rightOne a) ∘ Fin.castSucc = (v ∘ a) ∘ Fin.succ := by
    funext i
    simp [rightOne]
  have ht : (v ∘ rightOne a) (Fin.last w) = (v ∘ a) (Fin.last w) := by
    simp [rightOne]
  have eq : val (v ∘ a) = ((v ∘ a) 0).toNat + 2 * val (v ∘ rightOne a) := by
    rw [code,value_first,val,h,ht,pow_succ]
    push_cast
    ring
  rw [eq]
  cases (v ∘ a) 0 <;> simp only [Bool.toNat_false,Bool.toNat_true,Nat.cast_zero,Nat.cast_one] <;>
    omega

theorem right_val (v : Bits m) (a : Word (w+1) m) (d : ℕ) :
    val (v ∘ right a d) = val (v ∘ a) / 2^d := by
  induction d with
  | zero => simp [right]
  | succ d ih =>
    rw [right,rightOne_val,ih,Int.ediv_ediv_of_nonneg (by positivity),pow_succ]

/-- Extract an ordinary signed integer from a word of references. -/
def get (p : Program n k) (a : Word (w+1) (n+k)) (x : Bits n) : ℤ :=
  val (p.values x ∘ a)

theorem kept {p : Program n k} {q : Program n l} (h : Keeps p q)
    (le : k ≤ l) (x : Bits n) (a : Word (w+1) (n+k)) :
    get q (lift le ∘ a) x = get p a x :=
  congrArg val (funext fun i => h.use le x (a i))

theorem shift (p : Program n k) (a : Word (w+1) (n+k)) (x : Bits n) (d : ℕ) :
    get p (right a d) x = get p a x / 2^d := right_val _ _ _

def toggle (p : Program n k) (c : Fin (n+k)) :
    (l : ℕ) → Word l (n+k) → Bundle n (k+l) l
  | 0, _ => ⟨p,Fin.elim0⟩
  | l+1, a =>
    let r := toggle p c l (a ∘ Fin.castSucc)
    let h := Nat.le_add_right k l
    let q := r.program.snoc (.xor (lift h c) (lift h (a (Fin.last l))))
    ⟨q,Fin.snoc (α := fun _ => Fin (n+(k+l+1)))
      (fun i => (r.digits i).castSucc) (Fin.last (n+(k+l)))⟩

variable (p : Program n k) (c : Fin (n+k)) (a : Word l (n+k))

theorem toggle_keeps : Keeps p (toggle p c l a).program := by
  induction l with
  | zero => exact keeps_refl p
  | succ l ih =>
    rw [toggle]
    exact (ih _).trans (keeps_snoc _ _) (Nat.le_add_right _ _)

theorem toggle_cost : (toggle p c l a).program.cost = p.cost + 2*l := by
  induction l with
  | zero => rfl
  | succ l ih =>
    rw [toggle]
    dsimp only
    rw [Program.cost,ih,Nat.mul_succ,Nat.add_assoc]
    rfl

theorem toggle_at (x : Bits n) (i : Fin l) :
    (toggle p c l a).program.values x ((toggle p c l a).digits i) =
      (p.values x c ^^ p.values x (a i)) := by
  induction l with
  | zero => exact Fin.elim0 i
  | succ l ih =>
    have keep := toggle_keeps p c (a ∘ Fin.castSucc)
    rw [toggle]
    dsimp only
    cases i using Fin.lastCases with
    | cast i =>
      rw [Fin.snoc_castSucc,Program.values_old]
      exact ih _ i
    | last => rw [Fin.snoc_last,Program.values_new,Op.read,keep.use,keep.use]

theorem complement (v : Bits l) :
    value (fun i => !(v i)) + value v + 1 = 2^l := by
  induction l with
  | zero => rfl
  | succ l ih =>
    rw [value_last,value_last v,pow_succ]
    have h := ih (v ∘ Fin.castSucc)
    simp only [Function.comp_def] at h ⊢
    cases v (Fin.last l) <;> simp <;> omega

theorem toggle_read (x : Bits n) :
    let r := toggle p c l a
    if p.values x c then r.number x + read p a x + 1 = 2^l
    else r.number x = read p a x := by
  have f := funext (toggle_at p c a x)
  dsimp only [Bundle.number,read,Function.comp_def]
  rw [f]
  cases p.values x c
  · simp
  · simp only [Bool.true_xor,if_true]
    exact complement _

def endpoint (k l : ℕ) := k+l+5*l

theorem endpoint_ge (k l : ℕ) : k ≤ endpoint k l := by unfold endpoint; omega

variable (u v : Word (w+1) (n+k))

/-- False chooses addition and true chooses subtraction. -/
def update : Result n (endpoint k (w+1)) (w+1) :=
  let t := toggle p c (w+1) v
  let h := Nat.le_add_right k (w+1)
  ripple false t.program (lift h c) (w+1) (lift h ∘ u) t.digits

theorem update_keeps : Keeps p (update p c u v).program :=
  (toggle_keeps p c v).trans (ripple_keeps _ _ _ _ _) (Nat.le_add_right _ _)

theorem update_cost : (update p c u v).program.cost = p.cost + 25*(w+1) := by
  unfold update
  dsimp only
  erw [ripple_cost,toggle_cost]
  omega

def addOrSub (negative : Bool) (a b : ℤ) : ℤ := if negative then a-b else a+b

def resultValue (r : Result n k (w+1)) (x : Bits n) := get r.program r.digits x

private theorem raw_update (x : Bits n) :
    ((update p c u v).low x : ℤ) ≡
      addOrSub (p.values x c) (read p u x) (read p v x) [ZMOD 2^(w+1)] := by
  let t := toggle p c (w+1) v
  let h := Nat.le_add_right k (w+1)
  have keep : Keeps p t.program := toggle_keeps p c v
  have hm := ripple_mod t.program (lift h c) (lift h ∘ u) t.digits x
  dsimp only at hm
  rw [keep.read,keep.use] at hm
  have hs := Int.natCast_modEq_iff.mpr hm
  push_cast at hs
  apply hs.trans
  have ht := toggle_read p c v x
  change if p.values x c then read t.program t.digits x + read p v x + 1 = 2^(w+1)
    else read t.program t.digits x = read p v x at ht
  cases e : p.values x c
  · rw [e,if_neg (by decide : ¬false = true)] at ht
    simp [addOrSub,ht]
  · rw [e,if_pos rfl] at ht
    have hi : (read t.program t.digits x:ℤ) + read p v x + 1 = 2^(w+1) := by exact_mod_cast ht
    rw [addOrSub,if_pos rfl,Int.modEq_iff_dvd]
    refine ⟨-1,?_⟩
    simp only [Bool.toNat_true,Nat.cast_one]
    linarith

theorem update_mod (x : Bits n) :
    resultValue (update p c u v) x ≡
      addOrSub (p.values x c) (get p u x) (get p v x) [ZMOD 2^(w+1)] := by
  have hx : get p u x ≡ (read p u x:ℤ) [ZMOD 2^(w+1)] := residue _
  have hy : get p v x ≡ (read p v x:ℤ) [ZMOD 2^(w+1)] := residue _
  refine (residue _).trans ((raw_update p c u v x).trans ?_)
  unfold addOrSub
  split
  · exact hx.symm.sub hy.symm
  · exact hx.symm.add hy.symm

theorem update_correct (x : Bits n) (safe : Fits w (addOrSub (p.values x c) (get p u x) (get p v x))) :
    resultValue (update p c u v) x = addOrSub (p.values x c) (get p u x) (get p v x) :=
  unique (range _) safe (update_mod _ _ _ _ _)

end Fourier.CliffordT.Boolean.Arithmetic.Signed
