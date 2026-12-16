import Fourier.CordicPrepare

/-!
# Exact saturation and round-to-nearest on an arithmetic tape

The quantizer clips the signed numerator before rounding. It retains
the half-way value by rounding ties up. The result always fits in b+1
unsigned bits, including the upper endpoint 2^b.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Signed Compare

variable {n k w l m : ℕ} (p : Program n k) (z one : Fin (n+k))

/-- Reusable unsigned comparison, including a possible incoming borrow. -/
theorem borrow (a b : Word w (n+k)) (x : Bits n) :
    let s := ripple true p z w a b
    s.program.values x s.flag = true ↔ read p a x < read p b x + (p.values x z).toNat := by
  let s := ripple true p z w a b
  have eq : read p a x + 2^w * (s.program.values x s.flag).toNat =
      s.low x + read p b x + (p.values x z).toNat := ripple_sub p z a b x
  have hs : s.low x < 2^w := value_lt _
  change s.program.values x s.flag = true ↔ _
  cases h : s.program.values x s.flag <;> simp [h] at eq ⊢ <;> omega

theorem borrow_zero (a b : Word w (n+k)) (x : Bits n) (h0 : p.values x z = false) :
    let s := ripple true p z w a b
    s.program.values x s.flag = true ↔ read p a x < read p b x := by
  simpa [h0] using borrow p z a b x

def smallEnd (k w : ℕ) := k + 5*w + 3*w

theorem small_ge (k w : ℕ) : k ≤ smallEnd k w := by unfold smallEnd; omega

def smaller (a b : Word w (n+k)) : Bundle n (smallEnd k w) w :=
  let r := ripple true p z w a b
  let h := Nat.le_add_right k (5*w)
  selectWord r.program r.flag w (lift h ∘ a) (lift h ∘ b)

theorem smaller_keeps (a b : Word w (n+k)) : Keeps p (smaller p z a b).program :=
  (ripple_keeps _ _ _ _ _).trans (select_keeps _ _ _ _) (Nat.le_add_right _ _)

theorem smaller_cost (a b : Word w (n+k)) :
    (smaller p z a b).program.cost = p.cost + 42*w := by
  unfold smaller
  dsimp only
  erw [select_cost,ripple_cost]
  omega

theorem smaller_correct (a b : Word w (n+k)) (x : Bits n) (h0 : p.values x z = false) :
    (smaller p z a b).number x = min (read p a x) (read p b x) := by
  let r := ripple true p z w a b
  let h := Nat.le_add_right k (5*w)
  have keep : Keeps p r.program := ripple_keeps _ _ _ _ _
  have e : r.program.values x r.flag = true ↔ read p a x < read p b x :=
    borrow_zero _ _ _ _ _ h0
  have E := select_read r.program r.flag (lift h ∘ a) (lift h ∘ b) x
  rw [keep.read,keep.read] at E
  refine E.trans ?_
  split
  · next t => exact (min_eq_left (e.mp t).le).symm
  · next t => exact (min_eq_right (not_lt.mp (mt e.mpr t))).symm

variable (a : Word (w+1) (n+k))

def nonnegative : Bundle n (k+3*(w+1)) (w+1) :=
  selectWord p (a (Fin.last w)) (w+1) (fun _ => z) a

theorem nonnegative_keeps : Keeps p (nonnegative p z a).program := select_keeps _ _ _ _

theorem nonnegative_correct (x : Bits n) (h0 : p.values x z = false) :
    (nonnegative p z a).number x = (get p a x).toNat := by
  have e : p.values x (a (Fin.last w)) = true ↔ get p a x < 0 := sign (p.values x ∘ a)
  rw [nonnegative,select_read,read_zeros _ _ _ h0]
  split
  · next t => exact (Int.toNat_of_nonpos (e.mp t).le).symm
  · next t =>
      have h : (p.values x ∘ a) (Fin.last w) = false := Bool.eq_false_iff.mpr t
      rw [Signed.get,Signed.code,h]
      simp [read]

def clipEnd (k w : ℕ) := smallEnd (k+3*(w+1)) (w+1)

theorem clip_ge (k w : ℕ) : k ≤ clipEnd k w :=
  (Nat.le_add_right _ _).trans (small_ge _ _)

def clip (M : ℕ) : Bundle n (clipEnd k w) (w+1) :=
  let t := nonnegative p z a
  let h := Nat.le_add_right k (3*(w+1))
  smaller t.program (lift h z) t.digits (literal (lift h z) (lift h one) (w+1) M)

theorem clip_keeps (M : ℕ) : Keeps p (clip p z one a M).program :=
  (nonnegative_keeps _ _ _).trans (smaller_keeps _ _ _ _) (Nat.le_add_right _ _)

theorem clip_cost (M : ℕ) :
    (clip p z one a M).program.cost = p.cost + 61*(w+1) := by
  unfold clip nonnegative
  dsimp only
  erw [smaller_cost,select_cost]
  omega

theorem clip_correct (x : Bits n) (h0 : p.values x z = false) (h1 : p.values x one = true)
    (M : ℕ) (hM : M < 2^(w+1)) :
    (clip p z one a M).number x = min (get p a x).toNat M := by
  let t := nonnegative p z a
  let h := Nat.le_add_right k (3*(w+1))
  have keep : Keeps p t.program := nonnegative_keeps p z a
  have z' := (keep.use h x z).trans h0
  have o' := (keep.use h x one).trans h1
  have e := smaller_correct t.program (lift h z) t.digits
    (literal (lift h z) (lift h one) (w+1) M) x z'
  rw [read_literal _ _ _ _ z' o' _ _ hM] at e
  exact e.trans (congrArg (fun i => min i M) (nonnegative_correct p z a x h0))

/-- A logical right shift removes its low positions without gates. -/
def drop (m w : ℕ) : (l : ℕ) → Word (w+l) m → Word w m
  | 0, a => a
  | l+1, a => drop m w l (a ∘ Fin.succ)

theorem read_drop (x : Bits n) (a : Word (w+l) (n+k)) :
    read p (drop (n+k) w l a) x = read p a x / 2^l := by
  induction l with
  | zero => simp [drop]
  | succ l ih =>
    have e : read p a x = (p.values x (a 0)).toNat + 2 * read p (a ∘ Fin.succ) x :=
      value_first _
    have half : read p a x / 2 = read p (a ∘ Fin.succ) x := by
      rw [e]
      cases p.values x (a 0) <;> simp
      omega
    rw [drop,ih,← half,Nat.div_div_eq_div_mul,pow_succ']

theorem top_zero (x : Bits n) (u : Word (w+1) (n+k)) (h : read p u x < 2^w) :
    read p (u ∘ Fin.castSucc) x = read p u x := by
  have e : read p u x = read p (u ∘ Fin.castSucc) x + 2^w*(p.values x (u (Fin.last w))).toNat :=
    value_last _
  cases hi : p.values x (u (Fin.last w)) <;> simp [hi] at e <;> omega

/-- The public guard width is u+1, so g = b+u+1. -/
def index (b u : ℕ) (y : ℤ) : ℕ :=
  (min y.toNat (2^(b+u+1)) + 2^u) / 2^(u+1)

theorem index_le (b u : ℕ) (y : ℤ) : index b u y ≤ 2^b := by
  apply Nat.le_of_lt_succ
  rw [index,Nat.div_lt_iff_lt_mul (by positivity),Nat.succ_mul,← pow_add]
  rw [show b+(u+1) = b+u+1 by omega,pow_succ _ u]
  have : 0 < (2:ℕ)^u := by positivity
  omega

def quantEnd (k g : ℕ) := clipEnd k (g+2) + 5*(g+2+1)

theorem quant_ge (k g : ℕ) : k ≤ quantEnd k g :=
  (clip_ge _ _).trans (Nat.le_add_right _ _)

variable (b u : ℕ) (a : Word (b+u+1+2+1) (n+k))

def bumped : Result n (quantEnd k (b+u+1)) (b+u+1+2+1) :=
  let g := b+u+1
  let t := clip p z one a (2^g)
  let h := clip_ge k (g+2)
  ripple false t.program (lift h z) (g+2+1) t.digits
    (literal (lift h z) (lift h one) (g+2+1) (2^u))

theorem bumped_keeps : Keeps p (bumped p z one b u a).program :=
  (clip_keeps _ _ _ _ _).trans (ripple_keeps _ _ _ _ _) (clip_ge _ _)

theorem bumped_correct (x : Bits n) (h0 : p.values x z = false) (h1 : p.values x one = true) :
    (bumped p z one b u a).low x = min (get p a x).toNat (2^(b+u+1)) + 2^u := by
  let g := b+u+1
  let t := clip p z one a (2^g)
  let h := clip_ge k (g+2)
  have keep : Keeps p t.program := clip_keeps p z one a _
  have z' := (keep.use h x z).trans h0
  have o' := (keep.use h x one).trans h1
  have lg : 2^u ≤ (2:ℕ)^g := pow_le_pow_right₀ (by decide) (by unfold g; omega)
  have lim : (2:ℕ)^g + 2^u < 2^(g+2+1) := by
    rw [pow_succ _ (g+2),pow_add _ g 2]
    have : 0 < (2:ℕ)^g := by positivity
    norm_num
    omega
  have lm : (2:ℕ)^g < 2^(g+2+1) := lt_of_le_of_lt (Nat.le_add_right _ _) lim
  have lu : (2:ℕ)^u < 2^(g+2+1) := lt_of_le_of_lt (Nat.le_add_left _ _) lim
  have eq := ripple_add t.program (lift h z) t.digits
    (literal (lift h z) (lift h one) (g+2+1) (2^u)) x
  have et : read t.program t.digits x = min (get p a x).toNat (2^g) :=
    clip_correct p z one a x h0 h1 _ lm
  dsimp only at eq
  rw [read_literal _ _ _ _ z' o' _ _ lu,z',et] at eq
  let q := bumped p z one b u a
  change q.low x + 2^(g+2+1) * (q.program.values x q.flag).toNat =
    min (get p a x).toNat (2^g) + 2^u + Bool.toNat false at eq
  change q.low x = min (get p a x).toNat (2^g) + 2^u
  cases e : q.program.values x q.flag <;> simp [e] at eq <;> omega

def quotient : Word (b+1+2) (n+quantEnd k (b+u+1)) :=
  drop _ (b+1+2) (u+1) ((bumped p z one b u a).digits ∘ Fin.cast (by omega))

def quantize : Bundle n (quantEnd k (b+u+1)) (b+1) :=
  ⟨(bumped p z one b u a).program,
    quotient p z one b u a ∘ Fin.castSucc ∘ Fin.castSucc⟩

theorem quantize_keeps : Keeps p (quantize p z one b u a).program := bumped_keeps _ _ _ _ _ _

theorem quantize_cost :
    (quantize p z one b u a).program.cost = p.cost + 84*(b+u+1+2+1) := by
  unfold quantize bumped
  dsimp only
  erw [ripple_cost,clip_cost]
  omega

theorem quantize_correct (x : Bits n) (h0 : p.values x z = false) (h1 : p.values x one = true) :
    (quantize p z one b u a).number x = index b u (get p a x) := by
  let q := bumped p z one b u a
  let f := quotient p z one b u a
  have e : read q.program f x = index b u (get p a x) := by
    unfold f quotient
    rw [read_drop,read_cast]
    exact congrArg (fun t => t / 2^(u+1)) (bumped_correct p z one b u a x h0 h1)
  have hb : read q.program f x ≤ 2^b := e.trans_le (index_le _ _ _)
  have hp : 0 < (2:ℕ)^b := by positivity
  have e₁ := top_zero q.program x f (by rw [pow_succ,pow_succ]; omega)
  have e₂ := top_zero q.program x (f ∘ Fin.castSucc) (by rw [e₁,pow_succ]; omega)
  exact e₂.trans (e₁.trans e)

end Fourier.CliffordT.Boolean.Arithmetic.Cordic
