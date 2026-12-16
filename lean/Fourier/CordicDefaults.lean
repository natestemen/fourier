import Fourier.CordicClamp

/-!
# Exact defaults for integer probability rotations

A disabled or invalid call produces index zero. A zero numerator with
positive denominator produces the exact endpoint 2^b. All comparisons
and multiplexers are ordinary Boolean operations on the same tape.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Compare

variable {n k w l b : ℕ} (p : Program n k) (z one enable : Fin (n+k))
  (A B : Word w (n+k)) (u v : Word l (n+k))

def condEnd (k w l : ℕ) := k + 5*w + 3*l

theorem cond_ge (k w l : ℕ) : k ≤ condEnd k w l := by unfold condEnd; omega

def conditional : Bundle n (condEnd k w l) l :=
  let d := ripple true p z w A B
  let h := Nat.le_add_right k (5*w)
  selectWord d.program d.flag l (lift h ∘ u) (lift h ∘ v)

theorem conditional_keeps : Keeps p (conditional p z A B u v).program :=
  (ripple_keeps _ _ _ _ _).trans (select_keeps _ _ _ _) (Nat.le_add_right _ _)

theorem conditional_cost :
    (conditional p z A B u v).program.cost = p.cost + 23*w + 19*l := by
  unfold conditional
  dsimp only
  erw [select_cost,ripple_cost]

theorem conditional_correct (x : Bits n) :
    (conditional p z A B u v).number x =
      if read p A x < read p B x + (p.values x z).toNat then read p u x else read p v x := by
  let d := ripple true p z w A B
  let h := Nat.le_add_right k (5*w)
  have keep : Keeps p d.program := ripple_keeps _ _ _ _ _
  have e : d.program.values x d.flag = true ↔ read p A x < read p B x + (p.values x z).toNat :=
    borrow _ _ _ _ _
  have E := select_read d.program d.flag (lift h ∘ u) (lift h ∘ v) x
  rw [keep.read,keep.read] at E
  refine E.trans ?_
  simp only [e]

def resolved (b : ℕ) (en : Bool) (A B raw : ℕ) : ℕ :=
  if en then if A < B then if A = 0 then 2^b else raw else 0 else 0

def atZero (raw : Word (b+1) (n+k)) : Bundle n (condEnd k w (b+1)) (b+1) :=
  conditional p one A (fun _ => z) (literal z one (b+1) (2^b)) raw

def onValid (raw : Word (b+1) (n+k)) :
    Bundle n (condEnd (condEnd k w (b+1)) w (b+1)) (b+1) :=
  let r := atZero p z one A raw
  let h := cond_ge k w (b+1)
  conditional r.program (lift h z) (lift h ∘ A) (lift h ∘ B) r.digits (fun _ => lift h z)

def endSize (k w b : ℕ) := condEnd (condEnd k w (b+1)) w (b+1) + 3*(b+1)

theorem end_ge (k w b : ℕ) : k ≤ endSize k w b :=
  ((cond_ge k w (b+1)).trans (cond_ge _ w (b+1))).trans (Nat.le_add_right _ _)

variable (raw : Word (b+1) (n+k))

def defaults : Bundle n (endSize k w b) (b+1) :=
  let s := onValid p z one A B raw
  let h := (cond_ge k w (b+1)).trans (cond_ge _ w (b+1))
  selectWord s.program (lift h enable) (b+1) s.digits (fun _ => lift h z)

theorem atZero_keeps : Keeps p (atZero p z one A raw).program := conditional_keeps _ _ _ _ _ _

theorem onValid_keeps : Keeps p (onValid p z one A B raw).program :=
  (atZero_keeps _ _ _ _ _).trans (conditional_keeps _ _ _ _ _ _) (cond_ge _ _ _)

theorem defaults_keeps : Keeps p (defaults p z one enable A B raw).program :=
  (onValid_keeps _ _ _ _ _ _).trans (select_keeps _ _ _ _)
    ((cond_ge _ _ _).trans (cond_ge _ _ _))

theorem defaults_cost :
    (defaults p z one enable A B raw).program.cost = p.cost + 46*w + 57*(b+1) := by
  unfold defaults onValid atZero
  dsimp only
  erw [select_cost,conditional_cost,conditional_cost]
  omega

variable (x : Bits n) (h0 : p.values x z = false) (h1 : p.values x one = true)

include h0 h1 in
theorem atZero_correct :
    (atZero p z one A raw).number x =
      if read p A x = 0 then 2^b else read p raw x := by
  have h : (2:ℕ)^b < 2^(b+1) := by
    rw [pow_succ]
    have : 0 < (2:ℕ)^b := by positivity
    omega
  rw [atZero,conditional_correct,read_zeros _ _ _ h0,h1,read_literal _ _ _ _ h0 h1 _ _ h]
  simp

include h0 h1 in
theorem onValid_correct :
    (onValid p z one A B raw).number x =
      if read p A x < read p B x then if read p A x = 0 then 2^b else read p raw x else 0 := by
  let r := atZero p z one A raw
  let h := cond_ge k w (b+1)
  have keep : Keeps p r.program := atZero_keeps p z one A raw
  have hz := (keep.use h x z).trans h0
  have et : read r.program r.digits x = if read p A x = 0 then 2^b else read p raw x :=
    atZero_correct p z one A raw x h0 h1
  have e := conditional_correct r.program (lift h z) (lift h ∘ A) (lift h ∘ B)
    r.digits (fun _ => lift h z) x
  rw [keep.read,keep.read,hz,et,read_zeros _ _ _ hz,Bool.toNat_false,Nat.add_zero (read p B x)] at e
  exact e

include h0 h1 in
theorem defaults_correct :
    (defaults p z one enable A B raw).number x =
      resolved b (p.values x enable) (read p A x) (read p B x) (read p raw x) := by
  let s := onValid p z one A B raw
  let h := (cond_ge k w (b+1)).trans (cond_ge _ w (b+1))
  have keep : Keeps p s.program := onValid_keeps p z one A B raw
  have hz := (keep.use h x z).trans h0
  have et : read s.program s.digits x =
      if read p A x < read p B x then if read p A x = 0 then 2^b else read p raw x else 0 :=
    onValid_correct p z one A B raw x h0 h1
  have e := select_read s.program (lift h enable) s.digits (fun _ => lift h z) x
  rw [keep.use,et,read_zeros _ _ _ hz] at e
  exact e

end Fourier.CliffordT.Boolean.Arithmetic.Cordic
