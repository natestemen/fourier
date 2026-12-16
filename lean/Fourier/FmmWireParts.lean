import Fourier.FmmLookup
import Fourier.FmmOperands

/-!
# Bit slicing and the FMM header adder

The box number is the high slice of a coordinate. Its remainder and
parity are also projections. Adding the public bias to a box number
fits in three extra bits. The source and request headers have exactly
the fields needed by the many-to-many physical lookup.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic
open Compare
variable {n k m d t q w : ℕ}

def lowPart (a : Word (t+q) m) : Word t m := a ∘ Fin.castAdd q
def highPart (a : Word (t+q) m) : Word q m := a ∘ Fin.natAdd t

theorem split_read (P : Program n k) (x : Bits n) (a : Word (t+q) (n+k)) :
    read P a x = read P (lowPart a) x + 2^t * read P (highPart a) x := by
  rw [←read_append]
  have he : Fin.append (lowPart a) (highPart a) = a := by
    funext i
    cases i using Fin.addCases <;> simp [lowPart,highPart]
  rw [he]

theorem low_read (P : Program n k) (x : Bits n) (a : Word (t+q) (n+k)) :
    read P (lowPart a) x = read P a x % 2^t := by
  conv_rhs => rw [split_read P x a,Nat.add_mul_mod_self_left,Nat.mod_eq_of_lt
    (show read P (lowPart a) x < 2^t from value_lt _)]

theorem high_read (P : Program n k) (x : Bits n) (a : Word (t+q) (n+k)) :
    read P (highPart a) x = read P a x / 2^t := by
  conv_rhs => rw [split_read P x a,Nat.add_mul_div_left _ _ (by positivity),
    Nat.div_eq_of_lt (show read P (lowPart a) x < 2^t from value_lt _),zero_add]

def chopped (a : Word d m) (le : t ≤ d) : Word (t+(d-t)) m :=
  a ∘ Fin.cast (Nat.add_sub_of_le le)

theorem chopped_low (P : Program n k) (x : Bits n) (a : Word d (n+k)) (le : t ≤ d) :
    read P (lowPart (chopped a le)) x = read P a x % 2^t := by
  rw [low_read,chopped,read_cast]

theorem chopped_high (P : Program n k) (x : Bits n) (a : Word d (n+k)) (le : t ≤ d) :
    read P (highPart (chopped a le)) x = read P a x / 2^t := by
  rw [high_read,chopped,read_cast]

theorem first_read (P : Program n k) (x : Bits n) (a : Word (d+1) (n+k)) :
    (P.values x (a 0)).toNat = read P a x % 2 := by
  rw [read,value_first,Nat.add_mul_mod_self_left,Function.comp_apply]
  cases P.values x (a 0) <;> rfl

theorem ripple_exact (P : Program n k) (x : Bits n) (z : Fin (n+k))
    (u v : Word w (n+k)) (hz : P.values x z = false)
    (bound : read P u x + read P v x < 2^w) :
    (ripple false P z w u v).low x = read P u x + read P v x := by
  have h := ripple_mod P z u v x
  rw [hz,Bool.toNat_false,add_zero] at h
  exact h.eq_of_lt_of_lt (value_lt _) bound

end Fourier.CliffordT.Boolean.Arithmetic

namespace Fourier.Fmm.Shared
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic Operands
variable {n k d : ℕ} (b : Band d) (P : Program n k) (z one : Fin (n+k))
  (a : Word d (n+k))

def biased (c : ℕ) : Result n (k+5*(d+3)) (d+3) :=
  let u := pad z (highPart (chopped a b.1.isLt.le)) (show d-b.1.val ≤ d+3 by omega)
  ripple false P z (d+3) u (literal z one (d+3) c)

theorem biased_keeps (c : ℕ) : Keeps P (biased b P z one a c).program :=
  ripple_keeps _ _ _ _ _

theorem biased_correct {c : ℕ} (hc : c ≤ 6)
    (x : Bits n) (hz : P.values x z = false) (ho : P.values x one = true) :
    (biased b P z one a c).low x = b.index (read P a x) + c := by
  let u := pad z (highPart (chopped a b.1.isLt.le)) (show d-b.1.val ≤ d+3 by omega)
  have low : read P u x = b.index (read P a x) := by
    rw [show u = _ from rfl,pad_read _ _ _ _ _ hz,chopped_high]
    rfl
  have h : b.index (read P a x) ≤ read P a x := Nat.div_le_self _ _
  have ht : read P a x < 2^d := Compare.value_lt _
  have cap : b.index (read P a x) + c < 2^(d+3) := by rw [pow_add]; omega
  have q := read_literal P z one x hz ho (d+3) c (by omega)
  exact (ripple_exact P x z u _ hz (by rw [low,q]; exact cap)).trans (by rw [low,q])

def headerEnd (k d : ℕ) := k+5*(d+3)+5*(d+3)+1

theorem header_ge (k d : ℕ) : k ≤ headerEnd k d := by unfold headerEnd; omega

structure Header (n k d : ℕ) where
  tape : Program n k
  source : Word (d+4+1) (n+k)
  target : Word (d+4+1) (n+k)

def headers : Header n (headerEnd k d) d :=
  let s := biased b P z one a 3
  let h := Nat.le_add_right k (5*(d+3))
  let t := biased b s.program (lift h z) (lift h one) (lift h ∘ a) b.bump
  let e := Nat.le_add_right (k+5*(d+3)) (5*(d+3))
  let low := t.digits 0
  let q := t.program.snoc (.neg low)
  let zero := (lift (h.trans e) z).castSucc
  let reject := if b.offset = 3 then Fin.last _ else
      if b.offset = -3 then low.castSucc else zero
  ⟨q,push zero (push zero (fun i => (lift e (s.digits i)).castSucc)),
    push (lift (h.trans e) one).castSucc (push reject (fun i => (t.digits i).castSucc))⟩


private theorem parity_rule (bit : Bool) (m : ℕ)
    (e : bit.toNat = (b.index m + b.bump) % 2) :
    (if b.offset = 3 then (!bit).toNat else if b.offset = -3 then bit.toNat else 0)
      = b.reject m := by
  unfold Band.bump at e
  unfold Band.reject
  rcases b.offset_set with h|h|h|h <;> cases bit <;> simp [h] at e ⊢ <;> omega

theorem headers_keeps : Keeps P (headers b P z one a).tape := by
  let s := biased b P z one a 3
  let h := Nat.le_add_right k (5*(d+3))
  let t := biased b s.program (lift h z) (lift h one) (lift h ∘ a) b.bump
  have k₁ : Keeps P s.program := biased_keeps _ _ _ _ _ _
  have k₂ : Keeps s.program t.program := biased_keeps _ _ _ _ _ _
  exact (k₁.trans k₂ h).trans (keeps_snoc _ (.neg (t.digits 0))) (by omega)

theorem headers_correct (x : Bits n) (hz : P.values x z = false) (ho : P.values x one = true) :
    let r := headers b P z one a
    read r.tape r.source x = 2*b.sourceKey (read P a x) ∧
    read r.tape r.target x = 1+2*b.requestKey (read P a x) := by
  let s := biased b P z one a 3
  let h := Nat.le_add_right k (5*(d+3))
  let t := biased b s.program (lift h z) (lift h one) (lift h ∘ a) b.bump
  let e := Nat.le_add_right (k+5*(d+3)) (5*(d+3))
  let low := t.digits 0
  let q := t.program.snoc (.neg low)
  let zero := (lift (h.trans e) z).castSucc
  let reject := if b.offset = 3 then Fin.last (n+(k+5*(d+3)+5*(d+3))) else
      if b.offset = -3 then low.castSucc else zero
  have k₁ : Keeps P s.program := biased_keeps _ _ _ _ _ _
  have k₂ : Keeps s.program t.program := biased_keeps _ _ _ _ _ _
  have k₃ : Keeps t.program q := keeps_snoc _ _
  have k₄ : Keeps P q := headers_keeps b P z one a
  have hz' : q.values x zero = false := (k₄ x z zero rfl).trans hz
  have ho' : q.values x (lift (h.trans e) one).castSucc = true := (k₄ x one _ rfl).trans ho
  have sVal : read q (fun i => (lift e (s.digits i)).castSucc) x = b.index (read P a x) + 3 := by
    refine Eq.trans ?_ (biased_correct b P z one a (by decide : 3 ≤ 6) x hz ho)
    exact congrArg Compare.value (funext fun i => (k₂.trans k₃ e) x (s.digits i) _ rfl)
  have tVal : read t.program t.digits x = b.index (read P a x) + b.bump := by
    refine (biased_correct b s.program (lift h z) (lift h one) (lift h ∘ a) b.bump_le x
      ((k₁.use h x z).trans hz) ((k₁.use h x one).trans ho)).trans ?_
    rw [k₁.read]
  have tVal' : read q (fun i => (t.digits i).castSucc) x = b.index (read P a x) + b.bump :=
    Eq.trans (congrArg Compare.value (funext fun i => k₃ x (t.digits i) _ rfl)) tVal
  have hb : (t.program.values x low).toNat = (b.index (read P a x) + b.bump) % 2 :=
    (first_read t.program x t.digits).trans (congrArg (· % 2) tVal)
  have hrej : (q.values x reject).toNat = b.reject (read P a x) := by
    rw [←parity_rule b _ _ hb]
    have hn : q.values x (Fin.last (n+(k+5*(d+3)+5*(d+3)))) = !(t.program.values x low) := by
      exact Program.values_new t.program (.neg low) x
    have he : q.values x low.castSucc = t.program.values x low := k₃ x low _ rfl
    simp only [reject,apply_ite (q.values x),apply_ite Bool.toNat,hn,he,hz',Bool.toNat_false]
  change read q (push zero (push zero (fun i => (lift e (s.digits i)).castSucc))) x = _ ∧
    read q (push (lift (h.trans e) one).castSucc (push reject (fun i => (t.digits i).castSucc))) x = _
  rw [read_push,read_push,read_push,read_push,hz',ho',hrej,sVal,tVal',
    Band.sourceKey,Band.requestKey]
  simp [add_comm]

end Fourier.Fmm.Shared
