import Fourier.DigitWiring
import Fourier.FactorialDigits

/-!
# Exact bisection counts for one padded factorial digit

The public slot and the digit width are fixed. The group size is a
quantum input word. The digit is local to its group, so ranks are
zero based before any deterministic offset is applied.
-/

namespace Fourier.CliffordT.Digit
open Boolean Boolean.Arithmetic Boolean.Arithmetic.Cordic Boolean.Compare

variable {n m k w : ℕ}

structure Request (n m : ℕ) where
  digit : Fin m ↪ Fin n
  limit : Word m n
  disjoint : ∀ i j, limit i ≠ digit j
  position : Fin (2^m)

namespace Request

variable (q : Request n m)

def groupSize (x : Bits n) := value (x ∘ q.limit)
def range (x : Bits n) := Factorial.radix (q.groupSize x) q.position
def rank (x : Bits n) := value (x ∘ q.digit)

theorem range_pos (x : Bits n) : 0 < q.range x := Factorial.radix_pos _ _
theorem range_le (x : Bits n) : q.range x ≤ 2^m := Factorial.radix_le _ _

theorem range_update (x : Bits n) (i : Fin m) (z : Bool) :
    q.range (Function.update x (q.digit i) z) = q.range x := by
  have e : Function.update x (q.digit i) z ∘ q.limit = x ∘ q.limit :=
    funext fun j => Function.update_of_ne (q.disjoint j i) _ _
  simp only [range,groupSize,e]

theorem range_flip (x : Bits n) (i : Fin m) : q.range (flip (q.digit i) x) = q.range x := by
  have e : flip (q.digit i) x ∘ q.limit = x ∘ q.limit :=
    funext fun j => flip_other (q.disjoint j i) x
  simp only [range,groupSize,e]

/-- Prefix with the low positions cleared, including the chosen bit. -/
def high (i : Fin m) (x : Bits n) : Bits m := fun j =>
  if i < j then x (q.digit j) else false

def start (i : Fin m) (x : Bits n) := value (q.high i x)

theorem start_update (i : Fin m) (x : Bits n) (z : Bool) :
    q.start i (Function.update x (q.digit i) z) = q.start i x := by
  apply congrArg value
  funext j
  unfold high
  split
  · next h => exact Function.update_of_ne (q.digit.injective.ne h.ne') _ _
  · rfl

def total (i : Fin m) (x : Bits n) := min (q.range x - q.start i x) (2^(i.val+1))
def first (i : Fin m) (x : Bits n) := min (q.total i x) (2^i.val)

theorem total_update (i : Fin m) (x : Bits n) (z : Bool) :
    q.total i (Function.update x (q.digit i) z) = q.total i x := by
  rw [total,total,range_update,start_update]

theorem first_update (i : Fin m) (x : Bits n) (z : Bool) :
    q.first i (Function.update x (q.digit i) z) = q.first i x := by
  rw [first,first,total_update]

end Request

/-- Saturating subtraction. Negative lengths are empty ranges. -/
def difference (p : Program n k) (z : Fin (n+k)) (A B : Word w (n+k)) :
    Bundle n (smallEnd k w) w :=
  let t := ripple true p z w A B
  let h := Nat.le_add_right k (5*w)
  selectWord t.program t.flag w (fun _ => lift h z) t.digits

theorem difference_keeps (p : Program n k) (z : Fin (n+k)) (A B : Word w (n+k)) :
    Keeps p (difference p z A B).program :=
  (ripple_keeps _ _ _ _ _).trans (select_keeps _ _ _ _) (Nat.le_add_right _ _)

theorem difference_correct (p : Program n k) (z : Fin (n+k)) (A B : Word w (n+k))
    (x : Bits n) (hz : p.values x z = false) :
    (difference p z A B).number x = read p A x - read p B x := by
  let t := ripple true p z w A B
  let h := Nat.le_add_right k (5*w)
  have keep : Keeps p t.program := ripple_keeps _ _ _ _ _
  have eq : read p A x + 2^w*(t.program.values x t.flag).toNat =
      read t.program t.digits x + read p B x + (p.values x z).toNat := ripple_sub p z A B x
  rw [hz] at eq
  have e := select_read t.program t.flag (fun _ => lift h z) t.digits x
  rw [read_zeros _ _ _ ((keep.use h x z).trans hz)] at e
  refine e.trans ?_
  have ht : t.program.values x t.flag = true ↔ read p A x < read p B x :=
    borrow_zero _ _ _ _ _ hz
  cases hflag : t.program.values x t.flag
  · simp [hflag] at eq
    simp
    omega
  · have := ht.mp hflag
    simp
    omega

def width (m : ℕ) := 2*(m+1)

theorem width_gt (m : ℕ) : 2^m < (2:ℕ)^width m :=
  pow_lt_pow_right₀ (by decide) (by unfold width; omega)

/-- The remaining wires of the unsigned word are zero. -/
def pad (z : Fin k) (a : Word m k) : Word (width m) k :=
  Fin.append a (fun _ : Fin (m+2) => z) ∘ Fin.cast (by unfold width; omega)

theorem pad_read (p : Program n k) (z : Fin (n+k)) (a : Word m (n+k))
    (x : Bits n) (hz : p.values x z = false) : read p (pad z a) x = read p a x := by
  rw [pad,read_cast,read_append,read_zeros _ _ _ hz,mul_zero,add_zero]

def radixEnd (m : ℕ) := condEnd 2 (width m) (width m)
def deltaEnd (m : ℕ) := smallEnd (radixEnd m) (width m)
def massEnd (m : ℕ) := smallEnd (deltaEnd m) (width m)
def countEnd (m : ℕ) := smallEnd (massEnd m) (width m)

theorem count_size (m : ℕ) : countEnd m = 2+64*(m+1) := by
  unfold countEnd massEnd deltaEnd radixEnd smallEnd condEnd width
  omega

namespace Request

variable (q : Request n m) (i : Fin m)

/-- Two constants are manufactured from the public slot's physical
target bit. The XOR cancels it on every input. -/
def init : Program n 2 := seed .nil (q.digit i)

def radixTape : Bundle n (radixEnd m) (width m) :=
  let z := zeroRef n
  let o := oneRef n
  let f := literal z o (width m)
  conditional (q.init i) z (f q.position.val) (pad z (fun j => (q.limit j).castAdd 2))
    (f (q.position.val+1)) (f 1)

theorem init_keeps : Keeps (q.init i) (q.radixTape i).program := conditional_keeps _ _ _ _ _ _

theorem radix_correct (x : Bits n) : (q.radixTape i).number x = q.range x := by
  have h0 : (q.init i).values x (zeroRef n) = false := seed_zero _ _ _
  have h1 : (q.init i).values x (oneRef n) = true := seed_one _ _ _
  have he : read (q.init i) (fun j => (q.limit j).castAdd 2) x = q.groupSize x :=
    congrArg value (funext fun j => input_value _ _ _)
  have hp : q.position.val+1 < 2^width m := lt_of_le_of_lt q.position.isLt (width_gt m)
  have hv : q.position.val < 2^width m := by omega
  have hq : 1 < 2^width m := by omega
  unfold radixTape
  dsimp only
  erw [conditional_correct,pad_read _ _ _ _ h0,he,h0,read_literal _ _ _ _ h0 h1 _ _ hv,
    read_literal _ _ _ _ h0 h1 _ _ hp,read_literal _ _ _ _ h0 h1 _ _ hq]
  simp [range,Factorial.radix]

def highWord : Word m (n+2) := fun j =>
  if i < j then (q.digit j).castAdd 2 else zeroRef n

theorem high_read (x : Bits n) : read (q.init i) (q.highWord i) x = q.start i x := by
  apply congrArg value
  funext j
  simp only [Function.comp_apply,highWord,high]
  split
  · exact input_value _ _ _
  · exact seed_zero _ _ _

def deltaTape : Bundle n (deltaEnd m) (width m) :=
  let t := q.radixTape i
  let h := cond_ge 2 (width m) (width m)
  difference t.program (lift h (zeroRef n)) t.digits (lift h ∘ pad (zeroRef n) (q.highWord i))

theorem delta_keeps : Keeps (q.init i) (q.deltaTape i).program :=
  (q.init_keeps i).trans (difference_keeps _ _ _ _) (cond_ge _ _ _)

theorem delta_correct (x : Bits n) : (q.deltaTape i).number x = q.range x - q.start i x := by
  let t := q.radixTape i
  let h := cond_ge 2 (width m) (width m)
  have keep : Keeps (q.init i) t.program := q.init_keeps i
  have hz : (q.init i).values x (zeroRef n) = false := seed_zero _ _ _
  have hc : read t.program t.digits x = q.range x := q.radix_correct i x
  have e := difference_correct t.program (lift h (zeroRef n)) t.digits
    (lift h ∘ pad (zeroRef n) (q.highWord i)) x ((keep.use h x _).trans hz)
  rw [keep.read,pad_read _ _ _ _ hz,high_read,hc] at e
  exact e

def throughDelta (m : ℕ) : 2 ≤ deltaEnd m :=
  (cond_ge 2 (width m) (width m)).trans (small_ge _ _)

def throughMass (m : ℕ) : 2 ≤ massEnd m := (throughDelta m).trans (small_ge _ _)

def throughCount (m : ℕ) : 2 ≤ countEnd m := (throughMass m).trans (small_ge _ _)

def massTape : Bundle n (massEnd m) (width m) :=
  let d := q.deltaTape i
  let z := lift (throughDelta m) (zeroRef n)
  let o := lift (throughDelta m) (oneRef n)
  smaller d.program z d.digits (literal z o (width m) (2^(i.val+1)))

theorem mass_keeps : Keeps (q.init i) (q.massTape i).program :=
  (q.delta_keeps i).trans (smaller_keeps _ _ _ _) (throughDelta m)

theorem mass_correct (x : Bits n) : (q.massTape i).number x = q.total i x := by
  let d := q.deltaTape i
  let z := lift (throughDelta m) (zeroRef n)
  let o := lift (throughDelta m) (oneRef n)
  have keep : Keeps (q.init i) d.program := q.delta_keeps i
  have h0 : d.program.values x z = false := (keep.use _ _ _).trans (seed_zero _ _ _)
  have h1 : d.program.values x o = true := (keep.use _ _ _).trans (seed_one _ _ _)
  have e := smaller_correct d.program z d.digits (literal z o (width m) (2^(i.val+1))) x h0
  have hd : read d.program d.digits x = q.range x - q.start i x := q.delta_correct i x
  have cap : 2^(i.val+1) < (2:ℕ)^width m :=
    (Nat.pow_le_pow_right (by decide : (0:ℕ) < 2) i.isLt).trans_lt (width_gt _)
  rw [read_literal _ _ _ _ h0 h1 _ _ cap,hd] at e
  exact e

def leftTape : Bundle n (countEnd m) (width m) :=
  let d := q.massTape i
  let z := lift (throughMass m) (zeroRef n)
  let o := lift (throughMass m) (oneRef n)
  smaller d.program z d.digits (literal z o (width m) (2^i.val))

def denominator : Word (width m) (n+countEnd m) :=
  lift (small_ge (massEnd m) (width m)) ∘ (q.massTape i).digits

def enable (n m : ℕ) : Fin (n+countEnd m) := lift (throughCount m) (oneRef n)

theorem count_keeps : Keeps (q.massTape i).program (q.leftTape i).program := smaller_keeps _ _ _ _

theorem enabled (x : Bits n) : (q.leftTape i).program.values x (enable n m) = true := by
  have h : Keeps (q.init i) (q.leftTape i).program :=
    (q.mass_keeps i).trans (q.count_keeps i) (throughMass _)
  exact (h.use _ _ _).trans (seed_one _ _ _)

theorem denominator_correct (x : Bits n) :
    read (q.leftTape i).program (q.denominator i) x = q.total i x :=
  ((q.count_keeps i).read _ x (q.massTape i).digits).trans (q.mass_correct i x)

theorem left_correct (x : Bits n) : (q.leftTape i).number x = q.first i x := by
  let d := q.massTape i
  let z := lift (throughMass m) (zeroRef n)
  let o := lift (throughMass m) (oneRef n)
  have keep : Keeps (q.init i) d.program := q.mass_keeps i
  have h0 : d.program.values x z = false := (keep.use _ _ _).trans (seed_zero _ _ _)
  have h1 : d.program.values x o = true := (keep.use _ _ _).trans (seed_one _ _ _)
  have e := smaller_correct d.program z d.digits (literal z o (width m) (2^i.val)) x h0
  have hd : read d.program d.digits x = q.total i x := q.mass_correct i x
  have cap : 2^i.val < (2:ℕ)^width m :=
    (Nat.pow_le_pow_right (by decide : (0:ℕ) < 2) i.isLt.le).trans_lt (width_gt _)
  rw [read_literal _ _ _ _ h0 h1 _ _ cap,hd] at e
  exact e

noncomputable def theta (x : Bits n) := desired true (q.first i x) (q.total i x)

theorem physical_eq (x : Bits n) :
    physical (j := m+1) (q.leftTape i).program (enable n m) (q.leftTape i).digits
      (q.denominator i) x = q.theta i x := by
  have el : read (q.leftTape i).program (q.leftTape i).digits x = q.first i x :=
    q.left_correct i x
  rw [physical,enabled]
  exact congrArg₂ (desired true) el (q.denominator_correct i x)

theorem theta_update (x : Bits n) (z : Bool) :
    q.theta i (Function.update x (q.digit i) z) = q.theta i x := by
  rw [theta,theta,total_update,first_update]

end Request

end Fourier.CliffordT.Digit
